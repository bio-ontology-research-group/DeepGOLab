"""Job-local epoch checkpoints for recipe runs. No state is shared across invocations."""

from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import count
from pathlib import Path

import torch

_active = ContextVar("deepgolab_checkpoints", default=None)


@contextmanager
def checkpoints(directory: Path, fingerprint: str):
    directory.mkdir(exist_ok=True, parents=True)
    token = _active.set((directory, fingerprint, count()))
    try:
        yield
    finally:
        _active.reset(token)


class EpochState:
    def __init__(self, net, opt, sched, scaler, cfg, device):
        self.path = None
        self.last = None
        active = _active.get()
        if active is not None:
            directory, fingerprint, counter = active
            self.path = directory / f"fit-{next(counter)}.pt"
            self.signature = (fingerprint, cfg.model_dump(), device.type)
            self.device = device
            self.items = {"net": net, "opt": opt, "sched": sched, "scaler": scaler}

    def load(self):
        if self.path is None or not self.path.exists():
            return None
        state = torch.load(self.path, weights_only=True, map_location="cpu")
        if state["signature"] != self.signature:
            raise ValueError("Checkpoint recipe, benchmark, code or device changed")
        for key, obj in self.items.items():
            if obj is not None:
                obj.load_state_dict(state[key])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"], self.device)
        torch.set_rng_state(state["cpu"])
        return state["selection"]

    def save(self, *selection, final=False):
        if self.path is None:
            return
        if not final and self.last is not None and time.monotonic() - self.last < 240:
            return
        self.last = time.monotonic()
        state = {key: obj.state_dict() for key, obj in self.items.items() if obj is not None}
        state.update(signature=self.signature, selection=selection, cpu=torch.get_rng_state())
        if self.device.type == "cuda":
            state["cuda"] = torch.cuda.get_rng_state(self.device)
        pending = self.path.with_suffix(".partial")
        torch.save(state, pending)
        pending.replace(self.path)
