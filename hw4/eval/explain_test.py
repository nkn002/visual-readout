#!/usr/bin/env python
"""HW4 step 2 (GPU): explanations of the 1,000 test regions by the unaligned NLA (baseline) and by MapNLA.

Each region's input is its stored HW2 vector: Qwen2.5-VL-7B's layer-20 activation (hidden_states[21]) mean-pooled
under the box, with the prompt "Describe this image.". The HW2 and HW3 probes read the same activation, so every
method in the comparison sees the same input. The AV decodes greedily (170 new tokens), as in the MapNLA release.

With --check-maps, the first 64 regions are also explained with the float32 maps, to test the float16 copies.
Output: hw4/results/explanations.json
    /home/rbc5xp/.conda/envs/nnedit/bin/python hw4/eval/explain_test.py --check-maps
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "hw4"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-maps", action="store_true")
    ap.add_argument("--fp32-map", default="/scratch/rbc5xp/nla/mapnla_work/e2e_out_3090/maps/qwen2.5-vl-7b/av_L20.npz")
    ap.add_argument("--limit", type=int, default=0, help="only the first N regions (smoke test)")
    a = ap.parse_args()

    import torch
    from mapnla.config import EXPLAIN_BATCH
    from mapnla.maps import AVMap
    from mapnla.nla import NLA

    test = json.load(open(ROOT / "hw4/results/test_set.json"))["regions"]
    if a.limit:
        test = test[: a.limit]
    X = np.load(ROOT / "data/raw/regions20.npz")["X"][[r["k"] for r in test]].astype(np.float32)
    nla = NLA().load(ar=False)
    out = {"gpu": torch.cuda.get_device_name(0), "ids": [r["k"] for r in test]}
    for name, m in (("mapnla", AVMap.load()), ("unaligned", AVMap.unaligned())):
        t0 = time.time()
        out[name] = nla.explain(X, m, batch=EXPLAIN_BATCH)
        out[f"seconds_{name}"] = round(time.time() - t0, 1)
        print(f"{name}: {len(X)} explanations in {out[f'seconds_{name}']} s", flush=True)
    if a.check_maps:
        n = min(64, len(X))
        e32 = nla.explain(X[:n], AVMap.load(Path(a.fp32_map)), batch=EXPLAIN_BATCH)
        same = sum(x == y for x, y in zip(e32, out["mapnla"][:n]))
        out["fp16_check"] = {"n": n, "identical": same, "fp32": e32}
        print(f"float16 vs float32 maps: {same}/{n} explanations identical", flush=True)
    path = ROOT / "hw4/results" / ("explanations.json" if not a.limit else "explanations_smoke.json")
    json.dump(out, open(path, "w"), indent=1)
    print("->", path)


if __name__ == "__main__":
    main()
