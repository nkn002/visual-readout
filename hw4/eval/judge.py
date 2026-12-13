#!/usr/bin/env python
"""HW4 step 4 (API): Claude Haiku 5.5 grades the explanations of the 1,000 test regions.

Two tasks, each for the unaligned NLA (baseline) and MapNLA:
  class    (text only) Which of the 20 probe classes does the explanation name as the region's object, or none?
           This puts the explanations on the probes' 20-way task, so all four methods get one accuracy.
  claims   (image + explanation) The judge sees the photo with the region boxed in red and the region enlarged.
           It lists the explanation's claims about visual content and labels each one:
             specificity  class_level (says no more than the class name) | beyond_class (a finer object name,
                          color, material, pattern, count, part, action, relation or scene detail)
             support      in_region | elsewhere_in_image | false | unsure
           A probe outputs only a class, so it has no beyond_class claims by construction.
Results are appended to hw4/results/judge_<task>.jsonl, one line per (region, method); reruns skip done lines.
    /home/rbc5xp/.conda/envs/nnedit/bin/python hw4/eval/judge.py --task class
    /home/rbc5xp/.conda/envs/nnedit/bin/python hw4/eval/judge.py --task claims
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
from pathlib import Path
from typing import Literal

import anthropic
from PIL import Image, ImageDraw
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
NLA_ROOT = Path(os.environ.get("NLA_ROOT", "/standard/AikyamLab/khai/nla"))
VG_IMAGES = Path(os.environ.get("VG_IMAGES", NLA_ROOT / "results/data/vg_images"))
MODEL = "claude-haiku-5-5"
METHODS = ("mapnla", "unaligned")
CLASSES = json.load(open(ROOT / "backend/model/classes.json"))["classes"]

CLASS_PROMPT = """A tool read a vision-language model's internal activation for one region of a photo and wrote the explanation below. Explanations from this tool often describe the activation as if it were text (a document format, a phrase, the next token); the words inside quotes usually carry the content.

Explanation:
<explanation>
{explanation}
</explanation>

Which ONE of these 20 categories best names the main object or stuff the explanation says the region contains?
{classes}

Answer "none" if the explanation names no object or stuff from any of these categories."""

CLAIMS_PROMPT = """The first image is a photo with one region outlined in red. The second image shows that region enlarged.
A tool read a vision-language model's internal activation for this region and wrote the explanation below. Explanations from this tool often describe the activation as if it were text (a document format, a phrase, the next token); the words inside quotes usually carry the visual content.

The region's category is: {label}

Explanation:
<explanation>
{explanation}
</explanation>

List every claim the explanation makes about visual content: objects, people, animals, colors, materials, patterns, counts, sizes, body parts, actions, poses, clothing, relations between things, and the scene or setting. Skip statements only about text format, genre, writing style or which token comes next, unless they name visual content. Merge repeated claims; at most 12 claims.

For each claim give:
- claim: a short paraphrase (at most 12 words)
- specificity: "class_level" if it says no more than the category "{label}" already says (for example "a vehicle", or "an animal"); "beyond_class" if it adds anything more specific (a finer object name such as "bus" or "giraffe", or a color, material, pattern, count, part, action, relation or scene detail)
- support: "in_region" if the claim is true of what is inside the red box; "elsewhere_in_image" if it is false for the region but true of something else in the photo; "false" if nothing in the photo matches it; "unsure" if the photo cannot settle it"""


class ClassAnswer(BaseModel):
    category: Literal[tuple(CLASSES + ["none"])]  # type: ignore[valid-type]


class Claim(BaseModel):
    claim: str
    specificity: Literal["class_level", "beyond_class"]
    support: Literal["in_region", "elsewhere_in_image", "false", "unsure"]


class ClaimsAnswer(BaseModel):
    claims: list[Claim]


def vg_path(image_id: int) -> Path:
    for part in ("VG_100K", "VG_100K_2"):
        p = VG_IMAGES / part / f"{image_id}.jpg"
        if p.exists():
            return p
    raise FileNotFoundError(f"Visual Genome image {image_id} under {VG_IMAGES}")


def jpeg_b64(im: Image.Image) -> str:
    buf = io.BytesIO(); im.convert("RGB").save(buf, format="JPEG", quality=88)
    return base64.standard_b64encode(buf.getvalue()).decode()


def region_images(image_id: int, box) -> tuple[str, str]:
    """(photo with the box in red, at most 1024 px; the box enlarged to at least 320 px on its short side)."""
    im = Image.open(vg_path(image_id)).convert("RGB"); x, y, w, h = box
    marked = im.copy(); lw = max(3, int(0.006 * max(im.size)))
    ImageDraw.Draw(marked).rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=lw)
    marked.thumbnail((1024, 1024))
    crop = im.crop((max(0, x), max(0, y), min(im.width, x + w), min(im.height, y + h)))
    s = 320 / max(1, min(crop.size))
    if s > 1:
        crop = crop.resize((round(crop.width * s), round(crop.height * s)), Image.LANCZOS)
    crop.thumbnail((768, 768))
    return jpeg_b64(marked), jpeg_b64(crop)


async def grade(client, sem, task: str, region: dict, method: str, explanation: str) -> dict:
    row = {"k": region["k"], "method": method}
    async with sem:
        if task == "class":
            content = [{"type": "text", "text": CLASS_PROMPT.format(explanation=explanation, classes="\n".join(f"- {c}" for c in CLASSES))}]
            schema = ClassAnswer
        else:  # image preparation runs in a thread so it does not block the other requests
            a, b = await asyncio.to_thread(region_images, region["image_id"], region["box"])
            content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": a}},
                       {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b}},
                       {"type": "text", "text": CLAIMS_PROMPT.format(explanation=explanation, label=region["class"])}]
            schema = ClaimsAnswer
        try:
            r = await client.messages.parse(model=MODEL, max_tokens=8000, output_config={"effort": "medium"},
                                            messages=[{"role": "user", "content": content}], output_format=schema)
        except anthropic.BadRequestError as e:
            return {**row, "error": f"bad request: {e.message}"}
        except anthropic.APIStatusError as e:
            return {**row, "error": f"status {e.status_code}: {e.message}"}
        except anthropic.APIConnectionError as e:
            return {**row, "error": f"connection: {e}"}
    if r.stop_reason == "refusal" or r.parsed_output is None:
        return {**row, "error": f"stop_reason {r.stop_reason}"}
    return {**row, **r.parsed_output.model_dump(), "usage": [r.usage.input_tokens, r.usage.output_tokens]}


async def main_async(a) -> None:
    test = {r["k"]: r for r in json.load(open(ROOT / "hw4/results/test_set.json"))["regions"]}
    E = json.load(open(ROOT / "hw4/results/explanations.json"))
    out = ROOT / f"hw4/results/judge_{a.task}.jsonl"
    done = set()
    if out.exists():
        for line in open(out):
            d = json.loads(line)
            if "error" not in d:
                done.add((d["k"], d["method"]))
    jobs = [(test[k], m, E[m][i]) for m in METHODS for i, k in enumerate(E["ids"]) if (k, m) not in done]
    if a.limit:
        jobs = jobs[: a.limit]
    print(f"{a.task}: {len(done)} done, {len(jobs)} to grade with {MODEL}", flush=True)
    sem = asyncio.Semaphore(a.concurrency)
    async with anthropic.AsyncAnthropic(max_retries=8) as client:
        tasks = [asyncio.create_task(grade(client, sem, a.task, r, m, e)) for r, m, e in jobs]
        n_err = 0
        with open(out, "a") as f:
            for i, t in enumerate(asyncio.as_completed(tasks), 1):
                d = await t
                n_err += "error" in d
                f.write(json.dumps(d) + "\n"); f.flush()
                if i % 100 == 0 or i == len(tasks):
                    print(f"  {i}/{len(tasks)} graded, {n_err} errors", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=("class", "claims"), required=True)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
