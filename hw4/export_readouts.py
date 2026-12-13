#!/usr/bin/env python
"""HW4: precompute the read-out of every sample's default region, in each image condition, for the static site.

For each of the 12 samples and its 4 images (original, content swap, context swap, blanked box), Qwen2.5-VL-7B reads
the image with "Describe this image."; the tokens under the dataset box at hidden_states[21] feed the HW2 MLP (their
mean), the HW3 attention probe (all of them) and the frozen NLA through MapNLA's AV-map and without a map. This is the
model server's /explain, run in one pass so it fits a 24 GB GPU: the VLM leaves the GPU before the NLA loads.
Output: data/sample/readouts.json ({sample id: {condition: read-out}}), copied to the site by scan.py.
    /home/rbc5xp/.conda/envs/nnedit/bin/python hw4/export_readouts.py
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "hw4"), str(ROOT / "scripts"), str(ROOT / "training"), str(ROOT / "hw3")]


def top3(p: torch.Tensor, classes: list[str]) -> list[dict]:
    v, i = p.topk(3)
    return [{"label": classes[c], "prob": round(float(x), 4)} for x, c in zip(v.tolist(), i.tolist())]


def main() -> None:
    from attention_probe import RegionProbe
    from mapnla.config import PROMPT, VLM
    from mapnla.maps import AVMap
    from mapnla.nla import NLA
    from model import load_checkpoint
    from model_server import BOX_TO_TOKENS
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    data = ROOT / "data/sample"
    samples = json.load(open(data / "manifest.json"))["datasets"][0]["samples"]
    truth = {k: v.get("true_class") for k, v in json.load(open(data / "predictions.json")).items()}
    classes = json.load(open(ROOT / "backend/model/classes.json"))["classes"]

    proc = AutoProcessor.from_pretrained(VLM)
    vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(VLM, dtype=torch.bfloat16, device_map="cuda").eval()
    jobs, toks = [], []
    for s in samples:
        for cond, rel in s["images"].items():
            im = Image.open(data / rel).convert("RGB")
            t = proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": PROMPT}]}],
                                         tokenize=False, add_generation_prompt=True)
            inp = proc(text=[t], images=[im], return_tensors="pt").to("cuda")
            with torch.no_grad():
                h = vlm(**inp, output_hidden_states=True).hidden_states[21][0]
            T = h[inp.input_ids[0] == vlm.config.image_token_id].float()
            idx, _ = BOX_TO_TOKENS(s["box"], inp.image_grid_thw[0].tolist(), im.size)
            toks.append(T[torch.as_tensor(idx, device=T.device)].cpu())
            jobs.append((s["id"], cond))
    del vlm; gc.collect(); torch.cuda.empty_cache()

    mlp, _ = load_checkpoint(ROOT / "backend/model/mlp.pt")
    ck = torch.load(ROOT / "hw3/results/best_attn1.pt", map_location="cpu"); c = ck["config"]
    probe = RegionProbe(c["d"], c["n_classes"], c["pooling"], c["heads"], c["key_dim"], tuple(c["hidden"]), c["activation"], c["dropout"])
    probe.load_state_dict(ck["state_dict"]); probe.eval()
    V = np.stack([t.mean(0).numpy() for t in toks])
    with torch.no_grad():
        p2 = torch.softmax(mlp(torch.tensor(V)), 1)
        p3 = [torch.softmax(probe(t, torch.zeros(len(t), dtype=torch.long), 1), 1)[0] for t in toks]

    nla = NLA().load(ar=False)
    E = {name: nla.explain(V, m, batch=16) for name, m in (("mapnla", AVMap.load()), ("unaligned", AVMap.unaligned()))}
    out: dict = {}
    for n, (sid, cond) in enumerate(jobs):
        out.setdefault(sid, {})[cond] = {"mapnla": E["mapnla"][n], "unaligned": E["unaligned"][n], "n_tokens": len(toks[n]),
                                         "probes": {"hw2": top3(p2[n], classes), "hw3": top3(p3[n], classes)}, "true_class": truth.get(sid)}
        print(f"{sid} {cond:12s} HW3 {out[sid][cond]['probes']['hw3'][0]['label']:24s} MapNLA: {E['mapnla'][n][:110]}", flush=True)
    (data / "readouts.json").write_text(json.dumps(out, indent=1))
    print("->", data / "readouts.json")


if __name__ == "__main__":
    main()
