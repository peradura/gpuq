#!/usr/bin/env python3
"""gpuq: cooperative, self-policing GPU queue for shared Linux servers.

There is no central daemon. Every `gpuq run` wrapper watches the GPU itself,
publishes its own state into a shared folder, and follows the same rules:

  * normal jobs      run in FIFO order and are never interrupted.
  * preemptible jobs run only while the GPU is idle and step aside for
                     normal jobs and for processes that do not use gpuq.
  * unregistered GPU processes are treated as normal and never signalled.

A wrapper only ever signals its own child, so no root is needed.
See DESIGN.md for the rules in full.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import getpass
import glob
import json
import os
import random
import signal
import socket
import subprocess
import sys
import time

ACTIVE = ("waiting", "running", "yielding", "suspended")
OCCUPYING = ("running", "yielding")
RESUME_EXIT_CODE = 75  # child says "checkpoint saved, run me again"

DEFAULTS = {
    "poll_sec": 5,
    "stale_sec": 30,  # heartbeat older than this: the job is treated as gone
    "sm_threshold": 10,  # sm% at or above this counts as "computing"
    "yield_after_sec": 30,  # outside compute sustained this long: yield
    "idle_before_start_sec": 120,  # idle time before a preemptible job first starts
    "resume_after_sec": 300,  # idle time before a suspended job resumes
    "grace_sec": 120,  # time the job gets to checkpoint after the yield signal
    "term_sec": 30,  # SIGTERM to SIGKILL
    "normal_wait_preempt_sec": 180,  # a normal job waits this long for preemptibles to leave
}


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def log(msg):
    print(f"[gpuq] {msg}", file=sys.stderr, flush=True)


def root_dir():
    return os.environ.get("GPUQ_ROOT", "/srv/gpuq")


def load_config(root):
    cfg = dict(DEFAULTS)
    try:
        with open(os.path.join(root, "config.json")) as f:
            cfg.update(json.load(f))
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as e:
        log(f"warning: ignoring unreadable config.json ({e})")
    extra = os.environ.get("GPUQ_CONFIG_JSON")
    if extra:
        cfg.update(json.loads(extra))
    return cfg


def parse_mem(text):
    """'8G', '8000M', '8GiB' -> MiB."""
    t = text.strip().lower().replace("ib", "").rstrip("b")
    mult = 1
    if t.endswith("g"):
        mult, t = 1024, t[:-1]
    elif t.endswith("m"):
        t = t[:-1]
    return int(float(t) * mult)


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_stat(pid):
    """(ppid, pgid, sid) from /proc, or None when the process is not visible."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            rest = f.read().rsplit(")", 1)[1].split()
        return int(rest[1]), int(rest[2]), int(rest[3])
    except (OSError, IndexError, ValueError):
        return None


def belongs_to(pid, root_pid):
    """True if pid is root_pid, in its session, or one of its descendants."""
    cur = pid
    for _ in range(64):
        if cur == root_pid:
            return True
        st = read_stat(cur)
        if st is None:
            return False
        ppid, _pgid, sid = st
        if sid == root_pid:
            return True
        if ppid <= 1:
            return False
        cur = ppid
    return False


def pid_user(pid):
    try:
        import pwd

        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("Uid:"):
                    return pwd.getpwuid(int(line.split()[1])).pw_name
    except (OSError, KeyError, ValueError, ImportError):
        pass
    return "?"


# --------------------------------------------------------------------------
# GPU backends: all return plain dicts
#   gpu : index, uuid, name, mem_total_mb, mem_used_mb, util
#   proc: pid, mem_mb, sm   (sm is None when per-process data is unavailable)
# --------------------------------------------------------------------------
class FakeBackend:
    """Reads GPUs and processes from a folder. Used by the tests."""

    name = "fake"

    def __init__(self, folder):
        self.folder = folder

    def procs(self, index):
        res = []
        for path in glob.glob(os.path.join(self.folder, "procs", "*.json")):
            try:
                with open(path) as f:
                    p = json.load(f)
            except (OSError, ValueError):
                continue
            if p.get("gpu") != index:
                continue
            if not p.get("fake") and not pid_alive(p["pid"]):
                continue
            res.append({"pid": p["pid"], "mem_mb": p.get("mem_mb", 0), "sm": p.get("sm")})
        return res

    def gpus(self):
        with open(os.path.join(self.folder, "gpus.json")) as f:
            spec = json.load(f)
        out = []
        for g in spec:
            procs = self.procs(g["index"])
            out.append(
                {
                    "index": g["index"],
                    "uuid": g["uuid"],
                    "name": g.get("name", "FakeGPU"),
                    "mem_total_mb": g["mem_total_mb"],
                    "mem_used_mb": sum(p["mem_mb"] for p in procs),
                    "util": max([p["sm"] or 0 for p in procs], default=0),
                }
            )
        return out


class NvmlBackend:
    name = "pynvml"

    def __init__(self):
        import pynvml

        self.n = pynvml
        pynvml.nvmlInit()

    @staticmethod
    def _s(v):
        return v.decode() if isinstance(v, bytes) else v

    def gpus(self):
        n, out = self.n, []
        for i in range(n.nvmlDeviceGetCount()):
            h = n.nvmlDeviceGetHandleByIndex(i)
            mem = n.nvmlDeviceGetMemoryInfo(h)
            try:
                util = n.nvmlDeviceGetUtilizationRates(h).gpu
            except n.NVMLError:
                util = None
            out.append(
                {
                    "index": i,
                    "uuid": self._s(n.nvmlDeviceGetUUID(h)),
                    "name": self._s(n.nvmlDeviceGetName(h)),
                    "mem_total_mb": mem.total // 2**20,
                    "mem_used_mb": mem.used // 2**20,
                    "util": util,
                }
            )
        return out

    def procs(self, index, window_sec=10):
        n = self.n
        h = n.nvmlDeviceGetHandleByIndex(index)
        try:
            plist = n.nvmlDeviceGetComputeRunningProcesses(h)
        except n.NVMLError:
            plist = []
        sm, sm_ok = {}, True
        try:
            since = int((time.time() - window_sec) * 1e6)
            for s in n.nvmlDeviceGetProcessUtilization(h, since):
                sm[s.pid] = max(sm.get(s.pid, 0), s.smUtil)
        except n.NVMLError as e:
            # NOT_FOUND means "no samples in the window", i.e. nothing computed.
            not_found = getattr(n, "NVML_ERROR_NOT_FOUND", 6)
            sm_ok = getattr(e, "value", None) == not_found
        res = []
        for p in plist:
            mem = (p.usedGpuMemory or 0) // 2**20
            res.append({"pid": p.pid, "mem_mb": mem, "sm": sm.get(p.pid, 0) if sm_ok else None})
        return res


class SmiBackend:
    """Fallback that shells out to nvidia-smi (no Python dependency)."""

    name = "nvidia-smi"

    @staticmethod
    def _q(args):
        return subprocess.run(
            ["nvidia-smi"] + args, capture_output=True, text=True, timeout=30, check=True
        ).stdout

    def gpus(self):
        out = []
        q = "index,uuid,name,memory.total,memory.used,utilization.gpu"
        for line in self._q([f"--query-gpu={q}", "--format=csv,noheader,nounits"]).splitlines():
            c = [x.strip() for x in line.split(",")]
            if len(c) < 6:
                continue
            out.append(
                {
                    "index": int(c[0]),
                    "uuid": c[1],
                    "name": c[2],
                    "mem_total_mb": int(c[3]),
                    "mem_used_mb": int(c[4]),
                    "util": int(c[5]) if c[5].isdigit() else None,
                }
            )
        return out

    def procs(self, index):
        uuid = next((g["uuid"] for g in self.gpus() if g["index"] == index), None)
        mem = {}
        q = "gpu_uuid,pid,used_memory"
        for line in self._q([f"--query-compute-apps={q}", "--format=csv,noheader,nounits"]).splitlines():
            c = [x.strip() for x in line.split(",")]
            if len(c) >= 3 and c[0] == uuid and c[1].isdigit():
                mem[int(c[1])] = int(c[2]) if c[2].isdigit() else 0
        sm = None
        try:
            sm = {}
            for line in self._q(["pmon", "-c", "1", "-s", "u", "-i", str(index)]).splitlines():
                c = line.split()
                if line.startswith("#") or len(c) < 4 or not c[1].isdigit():
                    continue
                sm[int(c[1])] = int(c[3]) if c[3].isdigit() else 0
        except (subprocess.SubprocessError, OSError):
            sm = None
        return [
            {"pid": pid, "mem_mb": m, "sm": (sm.get(pid, 0) if sm is not None else None)}
            for pid, m in mem.items()
        ]


def make_backend():
    fake = os.environ.get("GPUQ_FAKE_NVML")
    if fake:
        return FakeBackend(fake)
    try:
        return NvmlBackend()
    except Exception:
        return SmiBackend()


# --------------------------------------------------------------------------
# shared state: one JSON file per job, one flock file per GPU
# --------------------------------------------------------------------------
class Store:
    def __init__(self, root):
        self.root = root
        self.jobs_dir = os.path.join(root, "jobs")
        self.locks_dir = os.path.join(root, "locks")

    def job_path(self, jid):
        return os.path.join(self.jobs_dir, f"{jid}.json")

    def cancel_path(self, jid):
        return os.path.join(self.jobs_dir, f"{jid}.cancel")

    def write(self, job):
        tmp = os.path.join(self.jobs_dir, f".{job['id']}.{os.getpid()}.tmp")
        with open(tmp, "w") as f:
            json.dump(job, f)
        os.chmod(tmp, 0o644)
        os.replace(tmp, self.job_path(job["id"]))

    def load_all(self):
        jobs = []
        for path in glob.glob(os.path.join(self.jobs_dir, "*.json")):
            try:
                with open(path) as f:
                    job = json.load(f)
                # The file owner is the only trustworthy identity.
                job["uid"] = os.stat(path).st_uid
                jobs.append(job)
            except (OSError, ValueError):
                continue
        return jobs

    def cancel_requested(self, job):
        try:
            return os.stat(self.cancel_path(job["id"])).st_uid == os.getuid()
        except OSError:
            return False

    @contextlib.contextmanager
    def gpu_lock(self, uuid):
        path = os.path.join(self.locks_dir, f"{uuid}.lock")
        try:
            fd = os.open(path, os.O_RDWR)
        except FileNotFoundError:
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
            with contextlib.suppress(OSError):
                os.fchmod(fd, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


def is_fresh(job, cfg, now):
    return job.get("state") in ACTIVE and now - job.get("heartbeat", 0) <= cfg["stale_sec"]


def gpu_view(jobs, gpu_uuid, cfg, now):
    """Live jobs on one GPU, oldest submission first."""
    view = [j for j in jobs if j.get("gpu_uuid") == gpu_uuid and is_fresh(j, cfg, now)]
    return sorted(view, key=lambda j: j["submit_ns"])


def registered_pids(view):
    pids = set()
    for j in view:
        if j["state"] in OCCUPYING:
            pids.update(j.get("gpu_pids", []))
            if j.get("child_pid"):
                pids.add(j["child_pid"])
    return pids


# --------------------------------------------------------------------------
# the rules (pure functions, so they can be tested without a GPU)
# --------------------------------------------------------------------------
def outside_busy(outside, gpu, registered_running, cfg):
    """Is a process that does not use gpuq computing right now?"""
    if not outside:
        return False
    thr = cfg["sm_threshold"]
    if any(p["sm"] is not None and p["sm"] >= thr for p in outside):
        return True
    if any(p["sm"] is None for p in outside):
        # No per-process numbers. Device utilisation is a fair proxy only
        # while no registered job is running; otherwise stay on the safe side.
        if registered_running:
            return True
        return (gpu.get("util") or 0) >= thr
    return False


def normal_can_start(job, view, gpu, outside, now, cfg):
    waiting = [j for j in view if j["klass"] == "normal" and j["state"] in ("waiting", "suspended")]
    if not waiting or waiting[0]["id"] != job["id"]:
        ahead = sum(1 for j in waiting if j["submit_ns"] < job["submit_ns"])
        return False, f"{ahead} normal job(s) ahead in the queue"
    pre = [j for j in view if j["klass"] == "preemptible" and j["state"] in OCCUPYING]
    if pre and now - job["submit_wall"] < cfg["normal_wait_preempt_sec"]:
        return False, "waiting for preemptible job(s) to checkpoint and leave"
    used = sum(p["mem_mb"] for p in outside)
    used += sum(j.get("mem_used_mb", 0) for j in pre)
    used += sum(
        max(j["mem_mb"], j.get("mem_used_mb", 0))
        for j in view
        if j["klass"] == "normal" and j["state"] in OCCUPYING
    )
    if used + job["mem_mb"] > gpu["mem_total_mb"]:
        return False, f"not enough memory ({used} MiB in use, need {job['mem_mb']} MiB)"
    return True, ""


def preempt_can_start(job, view, gpu, outside, idle_for, cfg):
    if any(j["klass"] == "normal" for j in view):
        return False, "normal job(s) waiting or running"
    others = [j for j in view if j["klass"] == "preemptible" and j["id"] != job["id"]]
    if any(j["state"] in OCCUPYING for j in others):
        return False, "another preemptible job is running"
    queue = [j for j in view if j["klass"] == "preemptible" and j["state"] in ("waiting", "suspended")]
    if queue and queue[0]["id"] != job["id"]:
        return False, "another preemptible job is ahead in the queue"
    need = cfg["resume_after_sec"] if job["state"] == "suspended" else cfg["idle_before_start_sec"]
    if idle_for < need:
        return False, f"GPU idle for {idle_for:.0f}s, need {need}s"
    used = sum(p["mem_mb"] for p in outside)
    if used + job["mem_mb"] > gpu["mem_total_mb"]:
        return False, f"not enough memory ({used} MiB in use, need {job['mem_mb']} MiB)"
    return True, ""


def preempt_should_yield(job, view, busy_for, cfg):
    waiting = [j for j in view if j["klass"] == "normal" and j["state"] in ("waiting", "suspended")]
    if waiting:
        w = waiting[0]
        return f"normal job {w['id'][-8:]} ({w['user']}) is waiting"
    if busy_for >= cfg["yield_after_sec"]:
        return f"a process outside gpuq has been computing for {busy_for:.0f}s"
    return None


# --------------------------------------------------------------------------
# the wrapper
# --------------------------------------------------------------------------
class Runner:
    def __init__(self, store, backend, cfg, job, gpu):
        self.store, self.be, self.cfg, self.job, self.gpu = store, backend, cfg, job, gpu
        self.child = None
        self.stop_requested = False
        self.busy_since = None
        self.idle_since = None
        self.yield_deadline = None
        self.kill_deadline = None
        self.last_reason = None

    def _on_signal(self, signum, _frame):
        self.stop_requested = True

    def note(self, reason):
        if reason != self.last_reason:
            self.last_reason = reason
            self.job["reason"] = reason
            if reason:
                log(reason)

    def start_child(self):
        j = self.job
        env = dict(os.environ)
        env.update(
            CUDA_VISIBLE_DEVICES=j["gpu_uuid"],
            GPUQ_JOB_ID=j["id"],
            GPUQ_GPU_INDEX=str(j["gpu_index"]),
            GPUQ_MEM_MB=str(j["mem_mb"]),
            GPUQ_RESTARTS=str(j["restarts"]),
            GPUQ_PREEMPTIBLE="1" if j["klass"] == "preemptible" else "0",
        )
        # Own session: the job survives a closed terminal only as long as the
        # wrapper does, and we can signal the whole tree when we must.
        self.child = subprocess.Popen(
            j["cmd"], cwd=j["cwd"], env=env, stdin=subprocess.DEVNULL, start_new_session=True
        )
        j.update(state="running", child_pid=self.child.pid, started_at=time.time())
        self.yield_deadline = self.kill_deadline = None
        verb = "resuming" if j["restarts"] else "starting"
        self.note(f"{verb} on GPU {j['gpu_index']} (pid {self.child.pid})")

    def signal_group(self, sig):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.child.pid, sig)

    def request_yield(self, reason):
        j = self.job
        self.note(f"yielding: {reason}")
        # Only the main process gets the yield signal. Helper processes such as
        # DataLoader workers would simply die from an unhandled SIGUSR1.
        with contextlib.suppress(ProcessLookupError):
            os.kill(self.child.pid, getattr(signal, "SIG" + j["yield_signal"]))
        j["state"] = "yielding"
        j["yields"] = j.get("yields", 0) + 1
        self.yield_deadline = time.time() + self.cfg["grace_sec"]

    def escalate(self, now):
        if self.kill_deadline is None and now >= self.yield_deadline:
            log("grace period over, sending SIGTERM")
            self.signal_group(signal.SIGTERM)
            self.kill_deadline = now + self.cfg["term_sec"]
        elif self.kill_deadline is not None and now >= self.kill_deadline:
            log("still alive, sending SIGKILL")
            self.signal_group(signal.SIGKILL)

    def stop_child(self):
        if self.child is None or self.child.poll() is not None:
            return
        self.signal_group(signal.SIGTERM)
        try:
            self.child.wait(self.cfg["term_sec"])
        except subprocess.TimeoutExpired:
            self.signal_group(signal.SIGKILL)
            self.child.wait()

    def finish(self, state, code):
        self.job.update(state=state, exit_code=code, gpu_pids=[], mem_used_mb=0, finished_at=time.time())
        self.store.write(self.job)
        with contextlib.suppress(OSError):
            os.unlink(self.store.cancel_path(self.job["id"]))
        return code

    def loop(self):
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, self._on_signal)
        j, cfg = self.job, self.cfg
        while True:
            now = time.time()
            if self.stop_requested or self.store.cancel_requested(j):
                log("cancelled")
                self.stop_child()
                return self.finish("cancelled", 130)

            gpu = next((g for g in self.be.gpus() if g["uuid"] == j["gpu_uuid"]), self.gpu)
            procs = self.be.procs(j["gpu_index"])
            own = []
            if self.child is not None and self.child.poll() is None:
                own = [p for p in procs if belongs_to(p["pid"], self.child.pid)]
            j["gpu_pids"] = [p["pid"] for p in own]
            j["mem_used_mb"] = sum(p["mem_mb"] for p in own)

            with self.store.gpu_lock(j["gpu_uuid"]):
                view = [x for x in gpu_view(self.store.load_all(), j["gpu_uuid"], cfg, now) if x["id"] != j["id"]]
                registered = registered_pids(view) | set(j["gpu_pids"])
                outside = [p for p in procs if p["pid"] not in registered]
                running = bool(own) or any(x["state"] in OCCUPYING for x in view)
                if outside_busy(outside, gpu, running, cfg):
                    self.idle_since, self.busy_since = None, self.busy_since or now
                else:
                    self.busy_since, self.idle_since = None, self.idle_since or now
                busy_for = now - self.busy_since if self.busy_since else 0
                idle_for = now - self.idle_since if self.idle_since else 0

                # 1. Did the child end?
                if self.child is not None and self.child.poll() is not None:
                    code, was_yielding = self.child.returncode, j["state"] == "yielding"
                    self.child = None
                    j.update(child_pid=None, gpu_pids=[], mem_used_mb=0)
                    if code == 0:
                        self.note("finished")
                        return self.finish("done", 0)
                    if code == RESUME_EXIT_CODE or was_yielding:
                        j["state"], j["restarts"] = "suspended", j["restarts"] + 1
                        self.note("suspended, waiting for the GPU to become free again")
                    else:
                        self.note(f"failed with exit code {code}")
                        return self.finish("failed", code if code > 0 else 1)

                # 2. Apply the rules. `full` includes this job so that queue
                #    position is computed the same way by every wrapper.
                full = sorted(view + [j], key=lambda x: x["submit_ns"])
                if j["state"] in ("waiting", "suspended"):
                    if j["klass"] == "normal":
                        ok, why = normal_can_start(j, full, gpu, outside, now, cfg)
                    else:
                        ok, why = preempt_can_start(j, full, gpu, outside, idle_for, cfg)
                    if ok:
                        self.start_child()
                    else:
                        self.note(f"waiting: {why}")
                elif j["state"] == "running" and j["klass"] == "preemptible":
                    reason = preempt_should_yield(j, full, busy_for, cfg)
                    if reason:
                        self.request_yield(reason)
                elif j["state"] == "yielding":
                    self.escalate(now)

                j["heartbeat"] = now
                self.store.write(j)

            time.sleep(cfg["poll_sec"] * random.uniform(0.9, 1.1))


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------
def pick_gpu(arg, gpus, jobs, cfg):
    if arg != "auto":
        for g in gpus:
            if str(g["index"]) == arg or g["uuid"] == arg:
                return g
        sys.exit(f"gpuq: no such GPU: {arg}")
    now = time.time()

    def load(g):
        n = len(gpu_view(jobs, g["uuid"], cfg, now))
        return (n, g["mem_used_mb"] - g["mem_total_mb"])

    return min(gpus, key=load)


def cmd_run(a):
    root = root_dir()
    cfg, store, be = load_config(root), Store(root), make_backend()
    if not os.path.isdir(store.jobs_dir):
        sys.exit(f"gpuq: {root} is not set up. Ask an admin to run `gpuq init`.")
    gpus = be.gpus()
    if not gpus:
        sys.exit("gpuq: no GPU found")
    gpu = pick_gpu(a.gpu, gpus, store.load_all(), cfg)
    mem_mb = parse_mem(a.mem) if a.mem else gpu["mem_total_mb"]
    if mem_mb > gpu["mem_total_mb"]:
        sys.exit(f"gpuq: --mem is larger than the GPU ({gpu['mem_total_mb']} MiB)")
    user = getpass.getuser()
    jid = f"{time.strftime('%m%d-%H%M%S')}-{user}-{random.randrange(16**4):04x}"
    job = {
        "id": jid,
        "name": a.name or os.path.basename(a.cmd[0]),
        "user": user,
        "host": socket.gethostname(),
        "cmd": a.cmd,
        "cwd": os.getcwd(),
        "gpu_index": gpu["index"],
        "gpu_uuid": gpu["uuid"],
        "mem_mb": mem_mb,
        "klass": "preemptible" if a.preemptible else "normal",
        "yield_signal": a.yield_signal,
        "state": "waiting",
        "submit_ns": time.time_ns(),
        "submit_wall": time.time(),
        "heartbeat": time.time(),
        "wrapper_pid": os.getpid(),
        "child_pid": None,
        "gpu_pids": [],
        "mem_used_mb": 0,
        "restarts": 0,
        "reason": "",
    }
    store.write(job)
    log(f"job {jid} ({job['klass']}, {mem_mb} MiB) queued on GPU {gpu['index']}")
    return Runner(store, be, cfg, job, gpu).loop()


def fmt_age(sec):
    sec = int(sec)
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m"
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m"


def cmd_status(a):
    root = root_dir()
    cfg, store, be = load_config(root), Store(root), make_backend()
    jobs, now = store.load_all(), time.time()
    report = []
    for g in be.gpus():
        view = gpu_view(jobs, g["uuid"], cfg, now)
        procs = be.procs(g["index"])
        reg = registered_pids(view)
        outside = [dict(p, user=pid_user(p["pid"])) for p in procs if p["pid"] not in reg]
        report.append({"gpu": g, "jobs": view, "outside": outside})
    if a.json:
        print(json.dumps(report, indent=2))
        return 0
    for r in report:
        g = r["gpu"]
        util = "?" if g["util"] is None else f"{g['util']}%"
        print(f"GPU {g['index']}  {g['name']}  {g['mem_used_mb']}/{g['mem_total_mb']} MiB  util {util}")
        if r["jobs"]:
            print(f"  {'JOB':<28} {'USER':<10} {'CLASS':<12} {'STATE':<10} {'MEM':>8} {'AGE':>7}  NOTE")
        for j in r["jobs"]:
            print(
                f"  {j['id']:<28} {j['user']:<10} {j['klass']:<12} {j['state']:<10} "
                f"{j['mem_mb']:>7}M {fmt_age(now - j['submit_wall']):>7}  {j.get('reason', '')}"
            )
        for p in r["outside"]:
            sm = "?" if p["sm"] is None else f"{p['sm']}%"
            print(f"  outside gpuq: pid {p['pid']} ({p['user']})  {p['mem_mb']} MiB  sm {sm}")
        if not r["jobs"] and not r["outside"]:
            print("  idle")
    return 0


def own_job(store, prefix):
    mine = [
        j
        for j in store.load_all()
        if j["uid"] == os.getuid() and j["state"] in ACTIVE and (prefix in j["id"] or prefix == j["name"])
    ]
    if len(mine) != 1:
        sys.exit(f"gpuq: '{prefix}' matches {len(mine)} of your jobs")
    return mine[0]


def cmd_cancel(a):
    store = Store(root_dir())
    job = own_job(store, a.job)
    with open(store.cancel_path(job["id"]), "w"):
        pass
    print(f"cancel requested for {job['id']}")
    return 0


def cmd_prune(_a):
    root = root_dir()
    cfg, store, now, n = load_config(root), Store(root), time.time(), 0
    for j in store.load_all():
        if j["uid"] == os.getuid() and not is_fresh(j, cfg, now):
            with contextlib.suppress(OSError):
                os.unlink(store.job_path(j["id"]))
                n += 1
    print(f"removed {n} finished or stale job file(s)")
    return 0


def cmd_init(a):
    root = a.root or root_dir()
    store = Store(root)
    os.makedirs(root, exist_ok=True)
    os.chmod(root, 0o755)
    for d in (store.jobs_dir, store.locks_dir):
        os.makedirs(d, exist_ok=True)
        os.chmod(d, 0o1777)  # sticky: everyone may add files, only owners remove them
    cfg_path = os.path.join(root, "config.json")
    if not os.path.exists(cfg_path):
        with open(cfg_path, "w") as f:
            json.dump(DEFAULTS, f, indent=2)
        os.chmod(cfg_path, 0o644)
    for g in make_backend().gpus():
        path = os.path.join(store.locks_dir, f"{g['uuid']}.lock")
        with open(path, "a"):
            pass
        os.chmod(path, 0o666)
    print(f"gpuq root ready at {root}")
    return 0


def cmd_doctor(_a):
    root = root_dir()
    store, ok = Store(root), True

    def check(good, text, hint=""):
        nonlocal ok
        ok = ok and good
        print(f"[{'ok' if good else '!!'}] {text}" + (f"\n     {hint}" if hint and not good else ""))

    be = make_backend()
    try:
        gpus = be.gpus()
        check(bool(gpus), f"GPU backend '{be.name}' sees {len(gpus)} GPU(s)")
    except Exception as e:
        gpus = []
        check(False, f"GPU backend '{be.name}' failed: {e}")
    for d in (store.jobs_dir, store.locks_dir):
        good = os.path.isdir(d) and os.access(d, os.W_OK) and bool(os.stat(d).st_mode & 0o1000)
        check(good, f"{d} is writable and sticky", "ask an admin to run `gpuq init`")
    for g in gpus:
        try:
            procs = be.procs(g["index"])
            per_proc = all(p["sm"] is not None for p in procs)
            note = "" if per_proc else " (no per-process sm%, falling back to device utilisation)"
            print(f"[ok] GPU {g['index']} {g['name']}: {len(procs)} process(es){note}")
        except Exception as e:
            check(False, f"GPU {g['index']}: cannot list processes: {e}")
    hide = False
    with contextlib.suppress(OSError):
        with open("/proc/mounts") as f:
            for line in f:
                c = line.split()
                if len(c) > 3 and c[1] == "/proc" and "hidepid=" in c[3]:
                    hide = not any(o in ("hidepid=0", "hidepid=off") for o in c[3].split(","))
    print(
        "[--] /proc hides other users' processes (hidepid): "
        + ("yes, owners of outside processes will show as '?'" if hide else "no")
    )
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gpuq", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="queue a command and run it when the rules allow")
    p.add_argument("--gpu", default="auto", help="GPU index or UUID (default: auto)")
    p.add_argument("--mem", help="GPU memory the job needs, e.g. 20G (default: the whole GPU)")
    p.add_argument("--preemptible", action="store_true", help="run only on idle time and yield on demand")
    p.add_argument("--yield-signal", default="USR1", choices=["USR1", "USR2", "TERM", "INT"])
    p.add_argument("--name")
    p.add_argument("cmd", nargs=argparse.REMAINDER, help="-- command to run")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("status", help="show GPUs, jobs and processes outside gpuq")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("cancel", help="cancel one of your jobs")
    p.add_argument("job", help="job id, a unique part of it, or the job name")
    p.set_defaults(fn=cmd_cancel)

    sub.add_parser("prune", help="remove your finished job files").set_defaults(fn=cmd_prune)
    sub.add_parser("doctor", help="check that this server is set up").set_defaults(fn=cmd_doctor)

    p = sub.add_parser("init", help="(admin, once per server) create the shared folder")
    p.add_argument("root", nargs="?")
    p.set_defaults(fn=cmd_init)

    a = ap.parse_args(argv)
    if a.command == "run":
        if a.cmd and a.cmd[0] == "--":
            a.cmd = a.cmd[1:]
        if not a.cmd:
            ap.error("run: give the command after --")
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
