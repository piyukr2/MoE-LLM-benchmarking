"""Shared timing/memory measurement utilities, per the spec's measurement rules:
warm up before timing, synchronize CUDA around timed regions, measure peak
allocated memory, and state how it was measured."""

import json
import time
from contextlib import contextmanager
from pathlib import Path

import torch


@contextmanager
def cuda_timer(device: str):
    """Yields nothing; on exit, synchronizes CUDA (if applicable) so elapsed
    time includes all queued GPU work. Use `start = time.perf_counter()`
    before entering and compute elapsed after the `with` block exits."""
    if device == "cuda":
        torch.cuda.synchronize()
    yield
    if device == "cuda":
        torch.cuda.synchronize()


def reset_peak_memory(device: str):
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()


def get_peak_memory_mb(device: str) -> float:
    """Peak allocated (not reserved) CUDA memory in MB since the last reset.
    Returns 0.0 on CPU (no equivalent tracked here)."""
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0


def append_jsonl(path: str, row: dict):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(row) + "\n")


class StepTimer:
    """Measures wall-clock time for repeated short timed regions (training
    steps, generation steps), synchronizing CUDA around each measurement."""

    def __init__(self, device: str):
        self.device = device
        self._start = None

    def start(self):
        if self.device == "cuda":
            torch.cuda.synchronize()
        self._start = time.perf_counter()

    def stop(self) -> float:
        if self.device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - self._start
