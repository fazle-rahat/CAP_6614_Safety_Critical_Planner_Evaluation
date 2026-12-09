"""AutoVLA trajectories with vLLM: one greedy decode (AutoVLA's native inference samples at T=0.01, i.e. greedy)
plus N samples at T=0.9 (AutoVLA's GRPO sampling temperature), each with the raw-model log-probs used to rank them.

Output, one line per scene:
  token, prompt_len,
  greedy:  {traj (T,3), n_act, n_gen, lp_full, lp_act, finish, text}
  samples: [{traj, n_act, n_gen, lp_full, lp_act, finish}]   (no text, to keep files small)
lp_full = summed log-prob of every generated token (CoT + actions); lp_act = of the action tokens only.

Run in the separate vLLM environment (requirements/vllm-env.txt, which includes qwen_vl_utils):
  python generate.py --inputs inputs_navtest.jsonl --model autovla_hf --codebook agent_vocab.pkl \
      --out gen_navtest.s0.jsonl --n 20 [--shard 0 --nshards 8] [--tokens subset.txt] [--limit 20]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from autovla_common import ACTION_START_ID, ActionDecoder, build_messages  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--codebook", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=20, help="samples per scene (0 = greedy only)")
ap.add_argument("--temperature", type=float, default=0.9)
ap.add_argument("--max-tokens", type=int, default=1200)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--tokens", default=None, help="optional file with one token per line (subset)")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--chunk", type=int, default=128)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--eager", action="store_true", help="enforce_eager: no torch.compile / CUDA graphs")
args = ap.parse_args()

import faulthandler  # noqa: E402
faulthandler.dump_traceback_later(600, repeat=True)   # stack dump every 10 min, to diagnose hangs

from qwen_vl_utils import process_vision_info  # noqa: E402
from transformers import AutoProcessor  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

scenes = [json.loads(l) for l in open(args.inputs)]
if args.tokens:
    keep = set(open(args.tokens).read().split())
    scenes = [s for s in scenes if s["token"] in keep]
scenes = scenes[args.shard::args.nshards]
done = set()
if Path(args.out).exists():                      # resume after preemption / requeue
    done = {json.loads(l)["token"] for l in open(args.out)}
scenes = [s for s in scenes if s["token"] not in done]
if args.limit:
    scenes = scenes[: args.limit]
print(f"{len(scenes)} scenes to do ({len(done)} already in {args.out})", flush=True)

processor = AutoProcessor.from_pretrained(args.model)
decoder = ActionDecoder(args.codebook)
llm = LLM(model=args.model, limit_mm_per_prompt={"video": 3, "image": 0}, max_model_len=4096,
          gpu_memory_utilization=0.85, seed=args.seed, dtype="bfloat16", enforce_eager=args.eager)
sp_greedy = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, logprobs=0)
sp_sample = SamplingParams(n=args.n, temperature=args.temperature, top_p=1.0, top_k=-1,
                           max_tokens=args.max_tokens, logprobs=0, seed=args.seed) if args.n else None


def make_input(scene):
    msgs = build_messages(scene)
    _, videos, vkw = process_vision_info(msgs, return_video_kwargs=True)
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, add_vision_id=True)
    return {"prompt": text, "multi_modal_data": {"video": videos}, "mm_processor_kwargs": {"fps": 2.0}}


def summarize(o, with_text=False):
    ids = list(o.token_ids)
    lps = [next(iter(d.values())).logprob if d else 0.0 for d in (o.logprobs or [])]
    act = [i for i, t in enumerate(ids) if t >= ACTION_START_ID]
    traj = decoder.decode(ids)
    r = {"traj": np.round(traj, 5).tolist(), "n_act": len(act), "n_gen": len(ids),
         "lp_full": float(sum(lps)), "lp_act": float(sum(lps[i] for i in act)), "finish": o.finish_reason}
    if with_text:
        r["text"] = processor.tokenizer.decode([t for t in ids if t < ACTION_START_ID])
    return r


t0 = time.time()
with open(args.out, "a") as fh:
    for c in range(0, len(scenes), args.chunk):
        chunk = scenes[c: c + args.chunk]
        inputs = [make_input(s) for s in chunk]
        greedy = llm.generate(inputs, sp_greedy, use_tqdm=False)
        sampled = llm.generate(inputs, sp_sample, use_tqdm=False) if sp_sample else [None] * len(chunk)
        for s, g, smp in zip(chunk, greedy, sampled):
            fh.write(json.dumps({
                "token": s["token"],
                "prompt_len": len(g.prompt_token_ids),
                "greedy": summarize(g.outputs[0], with_text=True),
                "samples": [summarize(o) for o in smp.outputs] if smp else [],
            }) + "\n")
        fh.flush()
        n = c + len(chunk)
        print(f"{n}/{len(scenes)} scenes  {(time.time() - t0) / n:.2f} s/scene", flush=True)
print("done", flush=True)
