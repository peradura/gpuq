#!/usr/bin/env python3
"""End-to-end scenarios against the fake GPU backend. No GPU needed.

    python3 tests/test_scenarios.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GPUQ = os.path.join(HERE, "..", "gpuq.py")
DEMO = os.path.join(HERE, "..", "examples", "train_demo.py")
FAST = {
    "poll_sec": 0.2, "stale_sec": 3, "yield_after_sec": 1, "idle_before_start_sec": 1,
    "resume_after_sec": 1.5, "grace_sec": 5, "term_sec": 2, "normal_wait_preempt_sec": 10,
}


class Env:
    def __init__(self):
        self.tmp = tempfile.mkdtemp(prefix="gpuq-test-")
        self.root, self.fake = os.path.join(self.tmp, "root"), os.path.join(self.tmp, "fake")
        os.makedirs(os.path.join(self.fake, "procs"))
        with open(os.path.join(self.fake, "gpus.json"), "w") as f:
            json.dump([{"index": 0, "uuid": "GPU-fake-0", "mem_total_mb": 48000}], f)
        self.env = dict(os.environ, GPUQ_ROOT=self.root, GPUQ_FAKE_NVML=self.fake,
                        GPUQ_CONFIG_JSON=json.dumps(FAST))
        subprocess.run([sys.executable, GPUQ, "init"], env=self.env, check=True, stdout=subprocess.DEVNULL)
        self.procs = []

    def submit(self, name, steps, *flags, mem="10G"):
        ckpt = os.path.join(self.tmp, f"{name}.ckpt")
        cmd = [sys.executable, GPUQ, "run", "--gpu", "0", "--mem", mem, "--name", name, *flags,
               "--", sys.executable, DEMO, ckpt, str(steps), "0.1"]
        p = subprocess.Popen(cmd, env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.procs.append(p)
        return p

    def job(self, name):
        for fn in os.listdir(os.path.join(self.root, "jobs")):
            if fn.endswith(".json"):
                try:
                    with open(os.path.join(self.root, "jobs", fn)) as f:
                        j = json.load(f)
                except ValueError:
                    continue
                if j["name"] == name:
                    return j
        return None

    def state(self, name):
        j = self.job(name)
        return j["state"] if j else None

    def step(self, name):
        with open(os.path.join(self.tmp, f"{name}.ckpt")) as f:
            return json.load(f)["step"]

    def outside(self, on, sm=80, mem_mb=5000):
        path = os.path.join(self.fake, "procs", "outside.json")
        if on:
            with open(path, "w") as f:
                json.dump({"gpu": 0, "pid": 999999, "mem_mb": mem_mb, "sm": sm, "fake": True}, f)
        elif os.path.exists(path):
            os.unlink(path)

    def wait(self, what, pred, timeout=15, watch=None):
        end = time.time() + timeout
        while time.time() < end:
            if watch:
                watch()
            if pred():
                return
            time.sleep(0.05)
        raise AssertionError(f"timed out waiting for: {what}")

    def close(self):
        for p in self.procs:
            if p.poll() is None:
                p.terminate()
        for p in self.procs:
            p.wait()
        shutil.rmtree(self.tmp, ignore_errors=True)


def test_yields_to_outside_process(e):
    p = e.submit("p1", 40, "--preemptible")
    e.wait("p1 running", lambda: e.state("p1") == "running")
    time.sleep(1)
    e.outside(True)
    e.wait("p1 suspended", lambda: e.state("p1") == "suspended")
    saved = e.step("p1")
    assert 0 < saved < 40, saved
    time.sleep(2.5)
    assert e.state("p1") == "suspended", "must stay suspended while the outside process computes"
    e.outside(False)
    e.wait("p1 resumed", lambda: e.state("p1") == "running")
    assert e.job("p1")["restarts"] == 1
    assert p.wait(20) == 0
    assert e.state("p1") == "done" and e.step("p1") == 40


def test_idle_outside_process_is_ignored(e):
    e.outside(True, sm=0)  # holds memory, computes nothing (an idle notebook)
    p = e.submit("p1", 20, "--preemptible")
    e.wait("p1 running", lambda: e.state("p1") == "running")
    assert p.wait(20) == 0
    assert e.job("p1")["restarts"] == 0


def test_normal_job_has_priority(e):
    p = e.submit("p1", 60, "--preemptible")
    e.wait("p1 running", lambda: e.state("p1") == "running")
    time.sleep(0.5)
    n = e.submit("n1", 15)
    overlap = []

    def watch():
        if e.state("p1") == "running" and e.state("n1") == "running":
            overlap.append(1)

    e.wait("n1 running", lambda: e.state("n1") == "running", watch=watch)
    assert e.state("p1") == "suspended"
    assert n.wait(20) == 0
    e.wait("p1 resumed", lambda: e.state("p1") == "running", watch=watch)
    assert p.wait(30) == 0 and e.step("p1") == 60
    assert not overlap, "preemptible and normal ran at the same time"


def test_two_preemptibles_never_livelock(e):
    a, b = e.submit("pa", 25, "--preemptible"), e.submit("pb", 25, "--preemptible")
    both, seen_running = [], set()

    def watch():
        sa, sb = e.state("pa"), e.state("pb")
        if sa == "running":
            seen_running.add("pa")
        if sb == "running":
            seen_running.add("pb")
        if sa in ("running", "yielding") and sb in ("running", "yielding"):
            both.append((sa, sb))

    e.wait("one running", lambda: seen_running, watch=watch)
    time.sleep(0.8)
    e.outside(True)
    e.wait("all suspended", lambda: "running" not in (e.state("pa"), e.state("pb"))
           and "yielding" not in (e.state("pa"), e.state("pb")), watch=watch)
    e.outside(False)
    e.wait("both done", lambda: e.state("pa") == "done" and e.state("pb") == "done", timeout=40, watch=watch)
    assert a.wait(5) == 0 and b.wait(5) == 0
    assert not both, f"two preemptible jobs occupied the GPU together: {both[:3]}"
    assert e.step("pa") == 25 and e.step("pb") == 25


def test_normal_jobs_run_fifo_and_share_memory(e):
    e.submit("n1", 25, mem="30G")
    e.wait("n1 running", lambda: e.state("n1") == "running")
    e.submit("n2", 5, mem="30G")  # does not fit next to n1
    e.wait("n2 queued", lambda: e.state("n2") == "waiting")
    e.submit("n3", 5, mem="10G")  # would fit, but must not jump the queue
    time.sleep(1.5)
    assert e.state("n2") == "waiting" and e.state("n3") == "waiting"
    e.wait("n2 running", lambda: e.state("n2") == "running", timeout=20)
    e.wait("n3 running or done", lambda: e.state("n3") in ("running", "done"), timeout=20)
    e.wait("all done", lambda: all(e.state(n) == "done" for n in ("n1", "n2", "n3")), timeout=20)


def test_cancel_and_failure(e):
    p = e.submit("p1", 500, "--preemptible")
    e.wait("p1 running", lambda: e.state("p1") == "running")
    subprocess.run([sys.executable, GPUQ, "cancel", e.job("p1")["id"]], env=e.env, check=True,
                   stdout=subprocess.DEVNULL)
    assert p.wait(10) == 130 and e.state("p1") == "cancelled"
    bad = subprocess.run([sys.executable, GPUQ, "run", "--gpu", "0", "--mem", "1G", "--name", "bad",
                          "--", sys.executable, "-c", "import sys; sys.exit(3)"],
                         env=e.env, stderr=subprocess.DEVNULL)
    assert bad.returncode == 3 and e.state("bad") == "failed"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    only = sys.argv[1:]
    failed = 0
    for t in tests:
        if only and not any(o in t.__name__ for o in only):
            continue
        e = Env()
        t0 = time.time()
        try:
            t(e)
            print(f"PASS {t.__name__} ({time.time() - t0:.1f}s)")
        except Exception as ex:
            failed += 1
            print(f"FAIL {t.__name__}: {ex!r}")
            for fn in sorted(os.listdir(os.path.join(e.root, "jobs"))):
                if fn.endswith(".json"):
                    j = json.load(open(os.path.join(e.root, "jobs", fn)))
                    print("    ", j["name"], j["state"], j.get("reason"))
        finally:
            e.close()
    sys.exit(1 if failed else 0)
