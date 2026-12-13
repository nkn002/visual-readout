"""Steering Qwen2.5-VL-7B with an edited explanation (MapNLA release, Sec. 4.2.3).

The AR reconstructs the original and the edited explanation, the AR-map takes both into the VLM's layer-20 space,
and their normalized difference u is the direction. During the prompt pass, every image-token activation h at the
output of decoder layer 20 receives alpha * ||h|| * u. The VLM then answers QUESTION about the red box.
"""
import numpy as np
import torch
from PIL import Image, ImageDraw

from .config import ANSWER_TOKENS, LAYER, QUESTION
from .maps import unit


def boxed(im: Image.Image, box) -> Image.Image:
    """The image with the region drawn as a red rectangle, as the VLM sees it when asked about the region."""
    im = im.copy(); x, y, w, h = box; lw = max(3, int(0.006 * max(im.size)))
    ImageDraw.Draw(im).rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=lw)
    return im


def direction(nla, armap, text: str, edited: str) -> np.ndarray:
    """Unit direction in the VLM's layer-20 space from the original explanation to the edited one."""
    A = nla.reconstruct([text, edited]).astype(np.float32)
    H = np.asarray(armap(A, device=nla.ar_device), np.float32)
    return unit(H[1] - H[0]).astype(np.float32)


class Steerer:
    """Adds alpha * ||h|| * u to the image tokens of one Qwen2.5-VL forward pass at the output of decoder layer LAYER."""

    def __init__(self, model, proc, layer: int = LAYER):
        self.model, self.proc, self.state = model, proc, None
        model.model.language_model.layers[layer].register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if self.state is None or h.shape[1] == 1:          # only the prompt pass, never the decoding steps
            return
        pos, u, alpha = self.state
        hb = h[0, pos]
        h[0, pos] = hb + alpha * hb.norm(dim=-1, keepdim=True) * u.to(hb.dtype)

    @torch.no_grad()
    def ask(self, image: Image.Image, u=None, alpha: float = 0.0, question: str = QUESTION) -> str:
        """Greedy answer to `question` about `image`; with u, the image tokens are steered along u at strength alpha."""
        t = self.proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}],
                                          tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[t], images=[image], return_tensors="pt").to(self.model.device)
        if u is not None and alpha:
            pos = torch.nonzero(inp["input_ids"][0] == self.model.config.image_token_id)[:, 0]
            self.state = (pos, torch.as_tensor(np.asarray(u, np.float32), device=self.model.device), float(alpha))
        try:
            g = self.model.generate(**inp, do_sample=False, max_new_tokens=ANSWER_TOKENS)
        finally:
            self.state = None
        return self.proc.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
