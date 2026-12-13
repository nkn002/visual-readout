#!/usr/bin/env python
"""HW4 step 1: the common test set on which the HW2/HW3 probes and the NLA read-outs are compared.

Start from the HW2/HW3 test split (4,957 regions, split by image). Drop every region on an image whose region
descriptions fitted MapNLA's maps (the 12,534 training and 1,386 validation descriptions), so neither the probes
nor the maps saw anything from a test image. Then draw 1,000 regions in proportion to the 20 classes (seed 0).

Inputs:  data/raw/regions20.npz (training/prepare_data.py), hw4/maps/fit_images.json (image ids of the map's
         fitting descriptions), the region boxes in $NLA_ROOT/results/data/vgreg_meta.jsonl.
Output:  hw4/results/test_set.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NLA_ROOT = Path(os.environ.get("NLA_ROOT", "/standard/AikyamLab/khai/nla"))


def proportional(counts: np.ndarray, n: int) -> np.ndarray:
    """Per-class sample sizes in proportion to `counts`, summing to n (largest remainder)."""
    exact = counts / counts.sum() * n
    take = np.floor(exact).astype(int)
    for c in np.argsort(-(exact - take))[: n - take.sum()]:
        take[c] += 1
    return take


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    z = np.load(ROOT / "data/raw/regions20.npz")
    classes = json.load(open(ROOT / "backend/model/classes.json"))["classes"]
    fit_images = set(json.load(open(ROOT / "hw4/maps/fit_images.json"))["image_ids"])
    meta = [json.loads(line) for line in open(NLA_ROOT / "results/data/vgreg_meta.jsonl")]

    test = np.flatnonzero(z["split"] == 2)
    clean = np.array([k for k in test if int(z["image_id"][k]) not in fit_images])
    y = z["y"][clean]
    take = proportional(np.bincount(y, minlength=len(classes)), a.n)
    rng = np.random.default_rng(a.seed)
    chosen = np.sort(np.concatenate([rng.choice(clean[y == c], take[c], replace=False) for c in range(len(classes))]))

    rows = []
    for k in chosen:
        m = meta[int(z["row"][k])]
        assert m["image_id"] == int(z["image_id"][k]) and m["phrase"] == str(z["phrase"][k])
        rows.append({"k": int(k), "row": int(z["row"][k]), "image_id": int(m["image_id"]), "box": m["box"],
                     "phrase": m["phrase"], "label": int(z["y"][k]), "class": classes[int(z["y"][k])]})
    out = ROOT / "hw4/results/test_set.json"
    json.dump({"n_test_split": int(len(test)), "n_after_dropping_fit_images": int(len(clean)),
               "n_images": len({r["image_id"] for r in rows}), "per_class": take.tolist(), "classes": classes,
               "seed": a.seed, "regions": rows}, open(out, "w"), indent=1)
    print(f"test split {len(test)} -> {len(clean)} after dropping map-fitting images -> {len(rows)} sampled "
          f"on {len({r['image_id'] for r in rows})} images; per class {take.min()}-{take.max()} -> {out}")


if __name__ == "__main__":
    main()
