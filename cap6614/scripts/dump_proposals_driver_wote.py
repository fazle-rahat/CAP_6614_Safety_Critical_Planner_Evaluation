"""Run the devkit's run_pdm_score.py with WoTE unchanged, and also save and score all 256 candidates per scene.

WoTE builds 256 candidates (k-means anchors + predicted offsets), rolls each through its latent BEV world model,
scores them with reward heads (imitation + NC/DAC/EP/TTC/comfort) combined in weighted_reward_calculation, and
returns the argmax (WoTE_model.forward_test). Output records use the same JSONL schema as the Drive-JEPA candidate dumps:
"pred_pdms" holds the selection score (WoTE's final_rewards, a log-space cost, higher = better) and "pred_sub"
the per-metric predicted rewards [im, NC, DAC, EP, TTC, C].
Each worker process writes its own file: $PROP_OUT/props_<pid>.jsonl
"""
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import navsim.planning.script.run_pdm_score as R
from navsim.common.dataclasses import Trajectory
from wote_pkg.WoTE.WoTE_agent import WoTEAgent
from wote_pkg.WoTE.WoTE_model import WoTEModel

OUT = Path(os.environ["PROP_OUT"])
OUT.mkdir(parents=True, exist_ok=True)
_fh = None
_last = {}

_orig_forward = WoTEAgent.forward
_orig_weighted = WoTEModel.weighted_reward_calculation
_orig_pdm_score = R.pdm_score


def _weighted(self, im_rewards, sim_rewards):
    _last["pred_sub"] = torch.stack([im_rewards[0]] + [s[0].squeeze(-1) for s in sim_rewards], -1)
    return _orig_weighted(self, im_rewards, sim_rewards)


def _forward(self, features, targets=None):
    out = _orig_forward(self, features, targets)
    if self.is_eval:
        _last.update(
            proposals=out["all_trajectory"].float().cpu().numpy(),          # (256, 8, 3)
            pred_pdms=out["final_rewards"][0].float().cpu().numpy(),        # (256,) argmax -> selected
        )
        _last["pred_sub"] = _last["pred_sub"].float().cpu().numpy()        # (256, 6)
    return out


def _pdm_score(metric_cache, model_trajectory, future_sampling, simulator, scorer):
    global _fh
    result = _orig_pdm_score(metric_cache, model_trajectory, future_sampling, simulator, scorer)
    if _fh is None:
        _fh = (OUT / f"props_{os.getpid()}.jsonl").open("a")
    token = Path(metric_cache.file_path).parent.name   # .../<log>/unknown/<token>/metric_cache.pkl
    props = _last["proposals"]
    sel_idx = int(np.argmax(_last["pred_pdms"]))
    assert np.allclose(props[sel_idx], model_trajectory.poses, atol=1e-4), token
    true_scores = []
    for p in props:
        try:
            r = _orig_pdm_score(metric_cache, Trajectory(p.astype(np.float32)), future_sampling, simulator, scorer)
            true_scores.append(asdict(r))
        except Exception as e:  # keep the scene; mark the proposal
            true_scores.append({"error": repr(e)})
    _fh.write(json.dumps({
        "token": token,
        "selected_idx": sel_idx,
        "selected_result": asdict(result),
        "proposals": props.tolist(),
        "pred_sub": _last["pred_sub"].tolist(),
        "pred_pdms": _last["pred_pdms"].tolist(),
        "true": true_scores,
    }) + "\n")
    _fh.flush()
    return result


WoTEAgent.forward = _forward
WoTEModel.weighted_reward_calculation = _weighted
R.pdm_score = _pdm_score

if __name__ == "__main__":
    R.main()
