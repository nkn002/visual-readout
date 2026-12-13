#!/usr/bin/env python
"""HW4 check (API): do the float16 maps in hw4/maps name the same class as the release's float32 maps?

Greedy decoding turns tiny input differences into different words, so the two explanations of a region are rarely
identical text (the MapNLA release saw the same across GPU types). This check asks the class judge of judge.py about
the float32 explanations of the first 64 test regions (explain_test.py --check-maps) and compares the classes with the
ones it gave the float16 explanations. Run after `judge.py --task class`.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import anthropic

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge import grade  # noqa: E402


async def run() -> None:
    E = json.load(open(ROOT / "hw4/results/explanations.json"))
    test = {r["k"]: r for r in json.load(open(ROOT / "hw4/results/test_set.json"))["regions"]}
    chk = E["fp16_check"]
    ks = E["ids"][: chk["n"]]
    fp16 = {}
    for line in open(ROOT / "hw4/results/judge_class.jsonl"):
        d = json.loads(line)
        if d["method"] == "mapnla" and "category" in d:
            fp16[d["k"]] = d["category"]
    sem = asyncio.Semaphore(16)
    async with anthropic.AsyncAnthropic(max_retries=8) as client:
        res = await asyncio.gather(*[grade(client, sem, "class", test[k], "mapnla_fp32", t) for k, t in zip(ks, chk["fp32"])])
    fp32 = {d["k"]: d.get("category") for d in res}
    same = sum(fp32[k] == fp16.get(k) for k in ks)
    truth = {k: test[k]["class"] for k in ks}
    out = {"n": len(ks), "identical_text": chk["identical"], "same_class": same,
           "correct_fp16": sum(fp16.get(k) == truth[k] for k in ks), "correct_fp32": sum(fp32[k] == truth[k] for k in ks), "fp32_classes": fp32}
    json.dump(out, open(ROOT / "hw4/results/check_maps.json", "w"), indent=1)
    print(f"float16 vs float32 maps on {len(ks)} regions: identical text {chk['identical']}, same judged class {same}; "
          f"correct {out['correct_fp16']} (float16) vs {out['correct_fp32']} (float32)")


if __name__ == "__main__":
    asyncio.run(run())
