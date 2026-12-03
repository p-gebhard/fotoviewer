"""Serializes the GPU-heavy background jobs (indexing, import, AI restoration).

Running them at the same time would make them compete for GPU memory; the AI tools
would then fall back to the much slower CPU. Instead, a job that finds the GPU busy
reports the phase "waiting" and starts as soon as the other job is done.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager

WAITING_PHASE = "waiting"


@contextmanager
def exclusive_gpu(lock: threading.Lock | None, status: dict) -> Iterator[None]:
    """Holds lock for the duration of the block; status["phase"] is "waiting" while it
    is held by another job. A lock of None disables the coordination (CLI, tests)."""
    if lock is None:
        yield
        return
    if not lock.acquire(blocking=False):
        status["phase"] = WAITING_PHASE
        lock.acquire()
    try:
        yield
    finally:
        lock.release()
