"""The frozen NLA (natural language autoencoder) of Qwen2.5-7B, layer 20: the AV turns an activation into an
explanation, and the AR turns an explanation back into an activation. Copied from the MapNLA release.
"""
import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import MAX_NEW_TOKENS, NLA_AR, NLA_AV
from .nla_inference import NLACritic, load_nla_config, normalize_activation


def av_prompt(tok, cfg):
    """Token ids of the released AV prompt and the position of its single injection slot."""
    ids = tok.apply_chat_template([{"role": "user", "content": cfg.actor_prompt_template.format(injection_char=cfg.injection_char)}],
                                  tokenize=True, add_generation_prompt=True)
    if not isinstance(ids, list):                        # newer transformers return a BatchEncoding
        ids = list(ids["input_ids"])
    mid, left, right = cfg.injection_token_id, cfg.injection_left_neighbor_id, cfg.injection_right_neighbor_id
    p = ids.index(mid)
    assert ids[p - 1] == left and ids[p + 1] == right, "unexpected tokens around the injection slot"
    return ids, p


class NLA:
    """The AV loads on the first explain() call and the AR on the first reconstruct() call, unless load() is called."""

    def __init__(self, av_device: str = "cuda", ar_device: str = "cuda"):
        self.av, self.critic = None, None
        self.av_device, self.ar_device = av_device, ar_device

    def load(self, av=True, ar=True):
        if av and self.av is None:
            self._load_av()
        if ar and self.critic is None:
            self.critic = NLACritic(snapshot_download(NLA_AR), device=self.ar_device, dtype=torch.bfloat16)
        return self

    def _load_av(self):
        path = snapshot_download(NLA_AV)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.cfg = load_nla_config(path, self.tok)
        self.av = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map=self.av_device).eval()
        ids, self.slot = av_prompt(self.tok, self.cfg)
        self.prompt = self.av.get_input_embeddings()(torch.tensor(ids, device=self.av_device)).to(torch.bfloat16)

    @torch.no_grad()
    def explain(self, vectors, avmap, batch=64, max_new_tokens=MAX_NEW_TOKENS):
        """Greedy explanations of VLM activations: unit-normalize, apply the AV-map, inject at the AV's slot."""
        if self.av is None:
            self._load_av()
        v = torch.as_tensor(np.atleast_2d(np.asarray(vectors, np.float32)), device=self.av_device)
        z = avmap(v / v.norm(dim=1, keepdim=True)); out = []
        for s in range(0, len(z), batch):
            zb = z[s:s + batch]; emb = self.prompt.unsqueeze(0).repeat(len(zb), 1, 1)
            emb[:, self.slot] = normalize_activation(zb, self.cfg.injection_scale).to(torch.bfloat16)
            g = self.av.generate(inputs_embeds=emb, attention_mask=torch.ones(emb.shape[:2], dtype=torch.long, device=self.av_device),
                                 do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=self.tok.eos_token_id)
            out += [t.replace("<explanation>", "").replace("</explanation>", "").replace("\n", " ").strip()
                    for t in self.tok.batch_decode(g, skip_special_tokens=True)]
        return out

    @torch.no_grad()
    def reconstruct(self, texts, batch=24):
        """AR outputs [n, d] (float64): the value head at the last token of the AR prompt, right padding."""
        if self.critic is None:
            self.load(av=False)
        c, tok = self.critic, self.critic.tokenizer
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"; prompts = [c.template.format(explanation=t) for t in texts]; out = []
        for s in range(0, len(prompts), batch):
            enc = tok(prompts[s:s + batch], return_tensors="pt", padding=True, add_special_tokens=True)
            ids, att = enc.input_ids.to(c.device), enc.attention_mask.to(c.device)
            h = c.backbone.model(ids, attention_mask=att, use_cache=False).last_hidden_state
            out.append(c.value_head(h[torch.arange(len(h), device=h.device), att.sum(1) - 1]).float().cpu().numpy())
        return np.concatenate(out).astype(np.float64)
