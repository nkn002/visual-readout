"""Settings of the MapNLA read-out for Qwen2.5-VL-7B, copied from the MapNLA release (Qwen2.5-VL-7B donor only).

Layer L is the output of decoder layer L, i.e. hidden_states[L + 1]. The HW2 and HW3 probes read hidden_states[21],
so they and MapNLA read the same activation at layer 20.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAPS = HERE.parent / "maps"                                   # av_L20.npz and ar_L20.npz, float16

VLM = "Qwen/Qwen2.5-VL-7B-Instruct"
NLA_AV = "kitft/nla-qwen2.5-7b-L20-av"                         # activation verbalizer: vector -> explanation
NLA_AR = "kitft/nla-qwen2.5-7b-L20-ar"                         # activation reconstructor: explanation -> vector
LAYER = 20                                                    # aligned layer of Qwen2.5-VL-7B
WIDTH = 3584

PROMPT = "Describe this image."                               # prompt of every region activation
QUESTION = "What is the object inside the red box? Answer with one or two words."
MAX_NEW_TOKENS = 170                                          # explanation length (greedy)
ANSWER_TOKENS = 8                                             # VLM answer length (greedy)
EXPLAIN_BATCH = 64
