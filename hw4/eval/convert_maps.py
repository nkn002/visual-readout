#!/usr/bin/env python
"""HW4 setup: copy MapNLA's fitted Qwen2.5-VL-7B maps into hw4/maps as float16, and record the fitting images.

The maps (av_L20, ar_L20) come from the MapNLA release's end-to-end run (scripts/fit_maps.py qwen2.5-vl-7b).
float16 halves the files to 25.7 MB each; hw4/eval/explain_test.py --check-maps compares explanations from the
float16 and float32 maps. fit_images.json lists the Visual Genome images whose descriptions fitted the maps.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="/scratch/rbc5xp/nla/mapnla_work/e2e_out_3090/maps/qwen2.5-vl-7b")
    ap.add_argument("--regions", default="/standard/AikyamLab/khai/nla/mapnla/data/vg_regions.jsonl")
    a = ap.parse_args()
    out = ROOT / "hw4/maps"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("av_L20", "ar_L20"):
        z = np.load(Path(a.src) / f"{name}.npz")
        arrays = {k: (z[k].astype(np.float16) if z[k].ndim else z[k]) for k in z.files}
        np.savez(out / f"{name}.npz", **arrays)
        print(name, {k: (v.shape, v.dtype) for k, v in arrays.items()}, f"lambda {float(z['lam'])}")
    regions = [json.loads(line) for line in open(a.regions)]
    fit = sorted({r["image_id"] for r in regions if r["train"] >= 0 or r["val"] >= 0})
    json.dump({"source": "MapNLA vg_regions.jsonl, train (12,534) and val (1,386) descriptions", "image_ids": fit},
              open(out / "fit_images.json", "w"))
    print(f"{len(fit)} fitting images -> {out / 'fit_images.json'}")


if __name__ == "__main__":
    main()
