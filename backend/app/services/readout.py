"""HW4 read-out of one drawn region: the two probes' classes and the NLA's words for the same layer-20 activation.

The model server (scripts/model_server.py, /explain) runs Qwen2.5-VL-7B once, pools the tokens under the box, and
returns MapNLA's explanation, the unaligned NLA's explanation (baseline), the pooled vector and the tokens. This module
classifies the vector with the HW2 MLP and the tokens with the HW3 attention probe, so all four outputs describe one
activation. /steer edits the explanation and asks the VLM again; see the model server for the method.
"""
from __future__ import annotations

import base64
import importlib.util
from functools import lru_cache
from pathlib import Path

import httpx

from ..config import get_settings
from . import classifier

Key = tuple[str, str, tuple[float, float, float, float]]
_cache: dict[Key, dict] = {}
MAX_TEXT = 2000


class ProbeUnavailable(RuntimeError):
    pass


def key_for(sample_id: str, condition: str, box: dict) -> Key:
    return (sample_id, condition, tuple(round(float(box[k]), 4) for k in ("x", "y", "w", "h")))


def cached(key: Key) -> dict | None:
    return _cache.get(key)


def _post(url: str, path: str, image_path: str | Path, box: dict, **extra) -> dict:
    b64 = base64.standard_b64encode(Path(image_path).read_bytes()).decode("ascii")
    r = httpx.post(f"{url}{path}", json={"image": b64, "box": {k: float(box[k]) for k in ("x", "y", "w", "h")}, **extra}, timeout=300)
    r.raise_for_status()
    return r.json()


def fetch_explain(image_path: str | Path, box: dict, url: str) -> dict:
    return _post(url, "/explain", image_path, box)


def fetch_steer(image_path: str | Path, box: dict, url: str, explanation: str, edited: str, alpha: float) -> dict:
    return _post(url, "/steer", image_path, box, explanation=explanation, edited=edited, alpha=alpha)


@lru_cache(maxsize=1)
def _hw3_probe():
    """The HW3 1-head attention-pooling probe (hw3/results/best_attn1.pt) and the 20 class names."""
    try:
        import torch
    except ImportError as e:
        raise ProbeUnavailable("torch is not installed in the backend environment") from e
    s = get_settings()
    ckpt_path = s.hw3_probe
    if not ckpt_path.exists():
        raise ProbeUnavailable(f"no HW3 probe at {ckpt_path}; run hw3/train_hw3.py")
    spec = importlib.util.spec_from_file_location("vr_attention_probe", s.hw3_probe.parents[2] / "hw3" / "attention_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ck = torch.load(ckpt_path, map_location="cpu")
    c = ck["config"]
    probe = mod.RegionProbe(c["d"], c["n_classes"], c["pooling"], c["heads"], c["key_dim"], tuple(c["hidden"]), c["activation"], c["dropout"])
    probe.load_state_dict(ck["state_dict"])
    probe.eval()
    return probe


def hw3_predict(tokens_b64: str, shape: list[int], k: int = 3) -> list[dict]:
    """Top-k classes of the HW3 attention probe over the float16 tokens under the box."""
    import numpy as np
    import torch

    probe = _hw3_probe()
    t = torch.tensor(np.frombuffer(base64.b64decode(tokens_b64), dtype=np.float16).reshape(shape).astype(np.float32))
    with torch.no_grad():
        p = torch.softmax(probe(t, torch.zeros(len(t), dtype=torch.long), 1), dim=1)[0]
    classes = classifier.info()["classes"]
    top = p.topk(k)
    return [{"label": classes[i], "prob": round(float(v), 4)} for v, i in zip(top.values.tolist(), top.indices.tolist())]


@lru_cache(maxsize=1)
def _avmap():
    """MapNLA's AV-map (W, b) as float32, or None when the file is missing."""
    import numpy as np

    path = get_settings().avmap
    if not path.exists():
        return None
    z = np.load(path)
    return z["W"].astype(np.float32), z["b"].astype(np.float32)


def nla_view(vector: list[float], preview: int = 256) -> dict | None:
    """The stages of MapNLA for the "Visualize the NLA" view: the unit activation before and after the AV-map.

    Both previews are unit-length vectors averaged in `preview` equal chunks, so the browser draws two small grids
    on the same scale. The map is the one the model server applies (hw4/mapnla/maps.py): z = unit(v) W^T + b.
    """
    import numpy as np

    m = _avmap()
    v = np.asarray(vector, np.float32)
    norm = float(np.linalg.norm(v)) if v.ndim == 1 else 0.0
    if m is None or norm == 0.0 or v.shape[0] != m[0].shape[1]:
        return None
    u = v / norm
    z = u @ m[0].T + m[1]
    zn = max(float(np.linalg.norm(z)), 1e-12)
    k = max(1, len(u) // preview)

    def chunks(a):
        return [round(float(x), 5) for x in a[: k * (len(a) // k)].reshape(-1, k).mean(1)]

    return {"input": {"dim": int(len(u)), "norm": round(norm, 2), "chunk": k, "preview": chunks(u)},
            "mapped": {"dim": int(len(z)), "norm": round(zn, 3), "cosine": round(float(u @ z) / zn, 4), "preview": chunks(z / zn)}}


def readout(raw: dict) -> dict:
    """The browser's view of an /explain answer: both explanations, both probes' top 3 and the map's stages (no vectors)."""
    probes: dict[str, list[dict] | str] = {}
    try:
        probes["hw2"] = classifier.predict(raw["vector"], k=3)
    except classifier.ClassifierUnavailable as e:
        probes["hw2"] = f"unavailable: {e}"
    try:
        probes["hw3"] = hw3_predict(raw["tokens_b64"], raw["tokens_shape"])
    except (ProbeUnavailable, KeyError, ValueError) as e:
        probes["hw3"] = f"unavailable: {e}"
    return {"mapnla": raw.get("mapnla", ""), "unaligned": raw.get("unaligned", ""), "probes": probes,
            "n_tokens": raw.get("n_tokens"), "seconds": raw.get("seconds"), "model": raw.get("model", ""),
            "stages": nla_view(raw["vector"]) if "vector" in raw else None}


def store(key: Key, value: dict) -> dict:
    _cache[key] = value
    return value
