#!/usr/bin/env python
"""HW4 step 3 (CPU): the two probe baselines on the 1,000 test regions.

HW2: the MLP on the mean-pooled layer-20 vector (backend/model/mlp.pt, 3584 -> 512 -> 20).
HW3: the 1-head attention-pooling probe with one hidden layer (hw3/results/best_attn1.pt, the HW3 checkpoint that
was saved), on every layer-20 token under the box (tokens.npy from hw3/extract_tokens.py).
As a check, the HW3 predictions are compared with the per-region correctness HW3 stored for that probe.
Output: hw4/results/probe_preds.json (top-5 classes with probabilities, per region and probe)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "hw3"))


def top5(p: torch.Tensor) -> list[dict]:
    v, i = p.topk(5)
    return [{"c": int(c), "p": round(float(x), 4)} for x, c in zip(v.tolist(), i.tolist())]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", default="/scratch/rbc5xp/visual-readout")
    a = ap.parse_args()
    from attention_probe import RegionProbe
    from model import load_checkpoint

    test = json.load(open(ROOT / "hw4/results/test_set.json"))["regions"]
    ks = np.array([r["k"] for r in test])
    z = np.load(ROOT / "data/raw/regions20.npz")
    X = torch.tensor(z["X"][ks].astype(np.float32))

    mlp, _ = load_checkpoint(ROOT / "backend/model/mlp.pt")
    with torch.no_grad():
        p_hw2 = torch.softmax(mlp(X), 1)

    ck = torch.load(ROOT / "hw3/results/best_attn1.pt", map_location="cpu")
    c = ck["config"]
    probe = RegionProbe(c["d"], c["n_classes"], c["pooling"], c["heads"], c["key_dim"], tuple(c["hidden"]), c["activation"], c["dropout"])
    probe.load_state_dict(ck["state_dict"]); probe.eval()
    tok = np.load(Path(a.tokens) / "tokens.npy", mmap_mode="r")
    off = np.load(Path(a.tokens) / "index.npz")["offsets"]
    P = []
    with torch.no_grad():
        for k in ks:
            t = torch.tensor(np.asarray(tok[off[k]:off[k + 1]], np.float32))
            P.append(torch.softmax(probe(t, torch.zeros(len(t), dtype=torch.long), 1), 1)[0])
    p_hw3 = torch.stack(P)

    y = np.array([r["label"] for r in test])
    acc = {n: float((p.argmax(1).numpy() == y).mean()) for n, p in (("hw2_mlp", p_hw2), ("hw3_attn", p_hw3))}
    # check: agreement with the correctness HW3 stored for this probe (3 seeds, test split order)
    test_order = {int(k): i for i, k in enumerate(np.flatnonzero(z["split"] == 2))}
    stored = np.load(ROOT / "hw3/results/arm_2_correct.npz")["correct"][:, [test_order[int(k)] for k in ks]]
    mine = (p_hw3.argmax(1).numpy() == y).astype(np.int8)
    agree = [float((s == mine).mean()) for s in stored]
    out = {"accuracy": acc, "hw3_agreement_with_stored_seeds": agree,
           "hw2_mlp": [top5(p) for p in p_hw2], "hw3_attn": [top5(p) for p in p_hw3], "ids": ks.tolist()}
    json.dump(out, open(ROOT / "hw4/results/probe_preds.json", "w"))
    print("accuracy on the 1,000:", acc, "| HW3 correctness agreement with stored seeds:", [round(x, 3) for x in agree])


if __name__ == "__main__":
    main()
