"""The AV-map and the AR-map of MapNLA: two linear maps between Qwen2.5-VL-7B and the NLA's model (Qwen2.5-7B).

The maps were fitted in closed form (ridge regression on unit-length activation pairs of 12,534 Visual Genome
region descriptions) by the MapNLA release. This module only loads and applies them.
"""
from pathlib import Path

import numpy as np
import torch

from .config import LAYER, MAPS, WIDTH


def unit(a):
    a = np.asarray(a, np.float64)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


class AVMap:
    """z = v W^T + b on the unit VLM vector v: the VLM's activation in the NLA's space."""

    def __init__(self, W, b):
        self.W, self.b = np.asarray(W, np.float32), np.asarray(b, np.float32)
        self._t = {}

    @classmethod
    def unaligned(cls, d_in=WIDTH, d_out=WIDTH):
        """The baseline: the VLM vector fed to the NLA unchanged (identity map)."""
        W = np.zeros((d_out, d_in), np.float32); n = min(d_in, d_out); W[:n, :n] = np.eye(n)
        return cls(W, np.zeros(d_out))

    @classmethod
    def load(cls, path: Path | None = None):
        z = np.load(path or MAPS / f"av_L{LAYER}.npz")
        return cls(z["W"], z["b"])

    def __call__(self, v: torch.Tensor) -> torch.Tensor:
        if v.device not in self._t:
            self._t[v.device] = tuple(torch.as_tensor(x, device=v.device) for x in (self.W, self.b))
        W, b = self._t[v.device]
        return v @ W.T + b


class ARMap:
    """h = (unit(a) - xm) W + ym: an AR reconstruction back in the VLM's activation space."""

    def __init__(self, W, xm, ym):
        self.W, self.xm, self.ym = (np.asarray(x, np.float32) for x in (W, xm, ym))

    @classmethod
    def load(cls, path: Path | None = None):
        z = np.load(path or MAPS / f"ar_L{LAYER}.npz")
        return cls(z["W"], z["xm"], z["ym"])

    def __call__(self, A, device="cuda") -> np.ndarray:
        T = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=device)
        p = T(A); p = p / p.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        with torch.no_grad():
            return ((p - T(self.xm)) @ T(self.W) + T(self.ym)).float().cpu().numpy()
