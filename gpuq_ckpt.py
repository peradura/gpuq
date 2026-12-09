"""Tiny helper for jobs submitted with `gpuq run --preemptible`.

    import gpuq_ckpt
    gpuq_ckpt.install()
    for step in range(start_step, total_steps):
        train_one_step()
        if gpuq_ckpt.should_stop():
            save_checkpoint()
            gpuq_ckpt.exit_for_resume()

gpuq sends SIGUSR1 to the main process when the job has to step aside.
Exiting with code 75 tells gpuq "checkpoint saved, run me again later".
Exit code 0 always means "the job is complete".
"""
import os
import signal
import sys

RESUME_EXIT_CODE = 75
_stop = False


def _handler(_signum, _frame):
    global _stop
    _stop = True


def install(signals=(signal.SIGUSR1, signal.SIGTERM)):
    """Call once in the main process, before training starts."""
    for s in signals:
        signal.signal(s, _handler)


def should_stop():
    """True once gpuq has asked this job to step aside."""
    return _stop


def exit_for_resume():
    sys.exit(RESUME_EXIT_CODE)


def restarts():
    """How many times this job has been resumed (0 on the first run)."""
    return int(os.environ.get("GPUQ_RESTARTS", "0"))


def is_preemptible():
    return os.environ.get("GPUQ_PREEMPTIBLE") == "1"


def apply_torch_memory_limit(device=0):
    """Soft-limit this process to the memory requested with --mem (PyTorch only)."""
    mem_mb = os.environ.get("GPUQ_MEM_MB")
    if not mem_mb:
        return
    import torch

    total = torch.cuda.get_device_properties(device).total_memory
    fraction = min(1.0, int(mem_mb) * 2**20 / total)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
