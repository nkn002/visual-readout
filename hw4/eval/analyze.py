#!/usr/bin/env python
"""HW4 step 5 (CPU): the numbers of the HW4 evaluation, from the files of steps 1-4.

  class accuracy   20-way accuracy of the HW2 MLP, the HW3 attention probe, MapNLA and the unaligned NLA on the same
                   1,000 regions; an explanation that names no class counts as wrong. 95% paired bootstrap intervals
                   (10,000 resamples of regions, seed 0) for MapNLA minus each probe.
  beyond class     per method, from the claims judge: the share of regions with at least one claim more specific
                   than the class that is true inside the box, the mean number of such claims, and how often a
                   beyond-class claim is true in the box, true elsewhere in the photo, or false.
Output: hw4/results/summary.json, and a text report on stdout.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "hw4/results"
METHODS = ("mapnla", "unaligned")


def boot(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 0) -> list[float]:
    """95% paired bootstrap interval of mean(a) - mean(b) over regions."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    d = a[idx].mean(1) - b[idx].mean(1)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def boot1(a: np.ndarray, n: int = 10000, seed: int = 0) -> list[float]:
    """95% bootstrap interval of mean(a) over regions."""
    m = a[np.random.default_rng(seed).integers(0, len(a), size=(n, len(a)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def load_jsonl(path: Path) -> dict[tuple[int, str], dict]:
    out = {}
    for line in open(path):
        d = json.loads(line)
        if "error" not in d:
            out[(d["k"], d["method"])] = d
    return out


def main() -> None:
    T = json.load(open(R / "test_set.json"))
    regions, classes = T["regions"], T["classes"]
    ks = [r["k"] for r in regions]
    y = np.array([r["label"] for r in regions])
    P = json.load(open(R / "probe_preds.json"))
    assert P["ids"] == ks
    correct = {"hw2_mlp": np.array([p[0]["c"] for p in P["hw2_mlp"]]) == y,
               "hw3_attn": np.array([p[0]["c"] for p in P["hw3_attn"]]) == y}
    summary: dict = {"n_regions": len(ks), "n_images": T["n_images"]}

    C = load_jsonl(R / "judge_class.jsonl")
    for m in METHODS:
        pred = [C.get((k, m), {}).get("category") for k in ks]
        correct[m] = np.array([p == classes[t] for p, t in zip(pred, y)])
        summary[f"{m}_class_none"] = float(np.mean([p == "none" for p in pred]))
        summary[f"{m}_class_missing"] = int(sum(p is None for p in pred))
    summary["accuracy"] = {m: float(c.mean()) for m, c in correct.items()}
    summary["accuracy_ci"] = {m: boot1(c.astype(float)) for m, c in correct.items()}
    summary["accuracy_ci_mapnla_minus"] = {p: boot(correct["mapnla"].astype(float), correct[p].astype(float)) for p in ("hw2_mlp", "hw3_attn", "unaligned")}
    summary["accuracy_by_class"] = {c: {m: float(correct[m][y == i].mean()) for m in correct} for i, c in enumerate(classes)}

    L = load_jsonl(R / "judge_claims.jsonl")
    beyond: dict = {}
    for m in METHODS:
        rows = [L.get((k, m)) for k in ks]
        have = [r for r in rows if r is not None]
        sup = Counter((c["specificity"], c["support"]) for r in have for c in r["claims"])
        n_true = np.array([sum(c["specificity"] == "beyond_class" and c["support"] == "in_region" for c in r["claims"]) if r else 0 for r in rows])
        n_any = np.array([len(r["claims"]) if r else 0 for r in rows])
        b_tot = sum(v for (s, _), v in sup.items() if s == "beyond_class")
        beyond[m] = {
            "n_graded": len(have),
            "mean_claims": float(n_any.mean()),
            "share_regions_with_true_beyond_claim": float((n_true > 0).mean()),
            "share_regions_with_true_beyond_claim_ci": boot1((n_true > 0).astype(float)),
            "mean_true_beyond_claims": float(n_true.mean()),
            "beyond_claims": int(b_tot),
            "beyond_support_share": {s: (sup[("beyond_class", s)] / b_tot if b_tot else 0.0) for s in ("in_region", "elsewhere_in_image", "false", "unsure")},
            "class_level_claims": int(sum(v for (s, _), v in sup.items() if s == "class_level")),
            "share_with_true_beyond_when_hw3_correct": float((n_true[correct["hw3_attn"]] > 0).mean()),
            "share_with_true_beyond_when_hw3_wrong": float((n_true[~correct["hw3_attn"]] > 0).mean()),
            "per_region_true_beyond": n_true.tolist(),
        }
    summary["beyond_class"] = beyond
    a, b = beyond["mapnla"]["per_region_true_beyond"], beyond["unaligned"]["per_region_true_beyond"]
    summary["beyond_ci_mapnla_minus_unaligned_share"] = boot((np.array(a) > 0).astype(float), (np.array(b) > 0).astype(float))
    json.dump(summary, open(R / "summary.json", "w"), indent=1)

    print(f"{len(ks)} regions on {T['n_images']} images")
    print("20-way accuracy:", {m: round(v * 100, 1) for m, v in summary["accuracy"].items()})
    for p, ci in summary["accuracy_ci_mapnla_minus"].items():
        print(f"  MapNLA - {p}: {100 * (correct['mapnla'].mean() - correct[p].mean()):+.1f} pts, 95% CI [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]")
    print("explanations naming no class:", {m: round(summary[f"{m}_class_none"] * 100, 1) for m in METHODS})
    for m in METHODS:
        bm = beyond[m]
        print(f"{m}: {bm['n_graded']} graded, {bm['mean_claims']:.1f} claims/region; regions with >=1 true beyond-class claim "
              f"{100 * bm['share_regions_with_true_beyond_claim']:.1f}% (mean {bm['mean_true_beyond_claims']:.2f}); beyond-class claims "
              + ", ".join(f"{s} {100 * v:.1f}%" for s, v in bm["beyond_support_share"].items()))
        print(f"   when HW3 is right: {100 * bm['share_with_true_beyond_when_hw3_correct']:.1f}%; when HW3 is wrong: {100 * bm['share_with_true_beyond_when_hw3_wrong']:.1f}%")
    ci = summary["beyond_ci_mapnla_minus_unaligned_share"]
    print(f"  share with a true beyond-class claim, MapNLA - unaligned: 95% CI [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}] pts")


if __name__ == "__main__":
    main()
