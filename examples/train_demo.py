#!/usr/bin/env python3
"""Stand-in for a training script: counts steps and checkpoints on request.

    gpuq run --preemptible --mem 10G -- python examples/train_demo.py ckpt.json 100 0.1
"""
import atexit
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import gpuq_ckpt  # noqa: E402

ckpt_path, total = sys.argv[1], int(sys.argv[2])
step_sec = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1

gpuq_ckpt.install()

# Under the fake backend there is no real GPU, so announce ourselves as a
# GPU process the same way the tests announce "outside" processes.
fake = os.environ.get("GPUQ_FAKE_NVML")
if fake:
    me = os.path.join(fake, "procs", f"{os.getpid()}.json")
    with open(me, "w") as f:
        json.dump({"gpu": int(os.environ["GPUQ_GPU_INDEX"]), "pid": os.getpid(), "mem_mb": 1000, "sm": 90}, f)
    atexit.register(lambda: os.path.exists(me) and os.unlink(me))


def save(step):
    tmp = ckpt_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"step": step}, f)
    os.replace(tmp, ckpt_path)


step = 0
if os.path.exists(ckpt_path):
    with open(ckpt_path) as f:
        step = json.load(f)["step"]
    print(f"resumed from step {step} (restart #{gpuq_ckpt.restarts()})", flush=True)

while step < total:
    time.sleep(step_sec)  # one "training step"
    step += 1
    if gpuq_ckpt.should_stop():
        save(step)
        print(f"checkpoint saved at step {step}, stepping aside", flush=True)
        gpuq_ckpt.exit_for_resume()

save(step)
print(f"done at step {step}", flush=True)
