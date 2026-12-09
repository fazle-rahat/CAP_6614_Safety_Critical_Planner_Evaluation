"""Reference check for generate.py: run AutoVLA's own inference path (transformers processor + generate, as in
models/autovla.py AutoVLA.predict, but greedy) on the first --limit scenes and compare with vLLM's greedy output.

  python hf_check.py --inputs inputs_navtest.jsonl --model autovla_hf --codebook agent_vocab.pkl \
      --vllm gen_check.jsonl --limit 10
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from autovla_common import ACTION_START_ID, ActionDecoder, build_messages  # noqa: E402
from qwen_vl_utils import process_vision_info  # noqa: E402
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--codebook", required=True)
ap.add_argument("--vllm", required=True)
ap.add_argument("--limit", type=int, default=10)
args = ap.parse_args()

vl = {r["token"]: r for r in map(json.loads, open(args.vllm))}
scenes = [s for s in map(json.loads, open(args.inputs)) if s["token"] in vl][: args.limit]
processor = AutoProcessor.from_pretrained(args.model)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
model.eval()
dec = ActionDecoder(args.codebook)

same_tok, dists = 0, []
for s in scenes:
    msgs = build_messages(s)
    _, videos = process_vision_info(msgs)
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, add_vision_id=True)
    inp = processor(text=[text], images=None, videos=videos, padding=True, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inp, max_length=2048, do_sample=False)
    ids = out[0][inp.input_ids.shape[1]:].tolist()
    hf_act = [t for t in ids if t >= ACTION_START_ID]
    hf_traj = dec.decode(ids)
    v = vl[s["token"]]["greedy"]
    v_traj = np.array(v["traj"])
    n = min(len(hf_traj), len(v_traj), 8)
    d = float(np.linalg.norm(hf_traj[:n, :2] - v_traj[:n, :2], axis=1).mean()) if n else float("nan")
    dists.append(d)
    same = len(hf_act) == v["n_act"] and np.allclose(hf_traj[:n], v_traj[:n], atol=1e-3)
    same_tok += same
    print(f"{s['token']}  prompt_len hf={inp.input_ids.shape[1]} vllm={vl[s['token']]['prompt_len']}  "
          f"n_act hf={len(hf_act)} vllm={v['n_act']}  mean L2 {d:.3f} m  identical={same}")
print(f"identical trajectories: {same_tok}/{len(scenes)}; mean L2 {np.nanmean(dists):.3f} m")
