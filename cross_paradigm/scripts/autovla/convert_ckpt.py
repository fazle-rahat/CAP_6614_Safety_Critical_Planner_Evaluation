"""Convert the released AutoVLA Lightning checkpoint (AutoVLA_PDMS_89.ckpt) to a Hugging Face Qwen2.5-VL folder
that vLLM / transformers load directly.

AutoVLA (models/autovla.py) = Qwen2.5-VL-3B-Instruct + <action_i> tokens appended to the tokenizer
(ActionTokenizer: one per codebook entry, ids from action_start_id = 151665) + resize_token_embeddings(len(tok)).
The Lightning state_dict holds that model under "autovla.vlm." (and, for GRPO checkpoints, possibly a frozen
reference copy, which is dropped). Weights are written with their original key names; vLLM's Qwen2.5-VL loader
maps old and new transformers key layouts itself.

Run in envs/vllm:  python convert_ckpt.py --ckpt AutoVLA_PDMS_89.ckpt --base qwen25vl3b_base \
                       --codebook agent_vocab.pkl --out autovla_hf
"""
import argparse
import json
import pickle
import shutil
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--base", required=True, help="Qwen2.5-VL-3B-Instruct config/tokenizer/processor files")
ap.add_argument("--codebook", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

ck = torch.load(args.ckpt, map_location="cpu", mmap=True, weights_only=False)
sd = ck["state_dict"]
print("top-level prefixes:", Counter(k.split(".")[0] for k in sd))
print("second-level prefixes:", Counter(".".join(k.split(".")[:3]) for k in sd).most_common(8))

prefix = next(p for p in ("autovla.vlm.", "drivevla.vlm.", "vlm.") if any(k.startswith(p) for k in sd))
w = {k[len(prefix):]: v.to(torch.bfloat16).contiguous() for k, v in sd.items() if k.startswith(prefix)}
print(f"kept {len(w)} tensors under '{prefix}', dropped {len(sd) - len(w)}")
if any(".lora_" in k for k in w):
    raise SystemExit("checkpoint still has LoRA adapters -- merge them first")

# tokenizer with AutoVLA's action tokens, exactly as ActionTokenizer adds them
code_book = pickle.load(open(args.codebook, "rb"))["token_all"]["veh"]
n_act = len(code_book)
tok = AutoTokenizer.from_pretrained(args.base)
n_base = len(tok)
tok.add_tokens([f"<action_{i}>" for i in range(n_act)], special_tokens=False)
assert tok.convert_tokens_to_ids("<action_0>") == 151665, tok.convert_tokens_to_ids("<action_0>")
emb_key = next(k for k in w if k.endswith("embed_tokens.weight"))
n_rows = w[emb_key].shape[0]
print(f"tokenizer {n_base} + {n_act} action tokens = {len(tok)}; checkpoint embedding rows {n_rows} ({emb_key})")
assert n_rows == len(tok), "tokenizer size != checkpoint embedding rows"

cfg = json.load(open(Path(args.base) / "config.json"))
cfg["vocab_size"] = n_rows
if "text_config" in cfg:
    cfg["text_config"]["vocab_size"] = n_rows
cfg["tie_word_embeddings"] = not any(k.endswith("lm_head.weight") for k in w)
json.dump(cfg, open(out / "config.json", "w"), indent=2)

# shard to ~4 GB files + index
shards, cur, size = [], {}, 0
for k in sorted(w):
    nb = w[k].numel() * 2
    if cur and size + nb > 4e9:
        shards.append(cur); cur, size = {}, 0
    cur[k] = w[k]; size += nb
shards.append(cur)
index = {"metadata": {"total_size": sum(v.numel() * 2 for v in w.values())}, "weight_map": {}}
for i, s in enumerate(shards):
    name = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
    save_file(s, out / name, metadata={"format": "pt"})
    index["weight_map"].update({k: name for k in s})
json.dump(index, open(out / "model.safetensors.index.json", "w"), indent=2)

tok.save_pretrained(out)
for f in ("preprocessor_config.json", "chat_template.json", "generation_config.json"):
    if (Path(args.base) / f).exists():
        shutil.copy(Path(args.base) / f, out / f)
print(f"wrote {len(shards)} shards to {out}; tie_word_embeddings={cfg['tie_word_embeddings']}")
