"""Run the devkit's run_pdm_score.py unchanged for one agent, and also dump and score its proposals.

Agent-agnostic version of CAP_6614_project/scripts/dump_proposals_driver{,_wote}.py. The selected trajectory
is scored exactly as in the official loop (result CSV unchanged); in addition, per scene we save
  proposals  (K, 8, 3)  every candidate the agent generated
  own_score  (K,)       the agent's own selection score (argmax == executed trajectory, gate G2)
  own_sub    (K, M)     the agent's per-metric predictions, if it has them
  scored_idx (T,)       candidates simulator-scored: the agent's own top-T (all if TOPK=0)
  true       (T,)       devkit PDM sub-scores of those candidates (same metric cache and scorer)

Env: AGENT = drivejepa | wote | diffusiondrive | replay,  PROP_OUT = output dir,  TOPK = number of own-top candidates to score (0 = all).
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

AGENT = os.environ["AGENT"]
TOPK = int(os.environ.get("TOPK", "0"))
OUT = Path(os.environ["PROP_OUT"])
OUT.mkdir(parents=True, exist_ok=True)
_fh = None
_last = {}

if AGENT == "drivejepa":
    from navsim.agents.drive_jepa_perception_based.drive_jepa_agent import DriveJEPAAgent

    _orig_forward = DriveJEPAAgent.forward

    def _forward(self, features):
        out = _orig_forward(self, features)
        sig = torch.sigmoid(out["pred_logit"])
        if out["pred_logit2"] is not None:
            sig = (sig + torch.sigmoid(out["pred_logit2"])) / 2
        _last.clear()
        _last.update(
            proposals=out["proposals"][0].float().cpu().numpy(),     # (32, 8, 3)
            own_sub=sig[0].float().cpu().numpy(),                    # (32, M); last column = predicted PDMS
            own_score=out["pdm_score"][0].float().cpu().numpy(),     # (32,) argmax -> selected
        )
        return out

    DriveJEPAAgent.forward = _forward

elif AGENT == "wote":
    from wote_pkg.WoTE.WoTE_agent import WoTEAgent
    from wote_pkg.WoTE.WoTE_model import WoTEModel

    _orig_forward = WoTEAgent.forward
    _orig_weighted = WoTEModel.weighted_reward_calculation

    def _weighted(self, im_rewards, sim_rewards):
        _last["own_sub"] = torch.stack([im_rewards[0]] + [s[0].squeeze(-1) for s in sim_rewards], -1)
        return _orig_weighted(self, im_rewards, sim_rewards)

    def _forward(self, features, targets=None):
        out = _orig_forward(self, features, targets)
        if self.is_eval:
            _last.update(
                proposals=out["all_trajectory"].float().cpu().numpy(),      # (256, 8, 3)
                own_score=out["final_rewards"][0].float().cpu().numpy(),    # (256,) argmax -> selected
            )
            _last["own_sub"] = _last["own_sub"].float().cpu().numpy()      # (256, 6) [im, NC, DAC, EP, TTC, C]
        return out

    WoTEAgent.forward = _forward
    WoTEModel.weighted_reward_calculation = _weighted

elif AGENT == "diffusiondrive":
    from dd_pkg.diffusiondrive.transfuser_agent import TransfuserAgent

    _orig_forward = TransfuserAgent.forward

    def _forward(self, features, targets=None):
        out = _orig_forward(self, features, targets)
        if not self.training:
            cls = out["all_cls"][0].float().cpu().numpy()                   # (20,) confidence logits
            _last.update(
                proposals=out["all_trajectory"][0].float().cpu().numpy(),   # (20, 8, 3) denoised modes
                own_score=cls,                                              # argmax -> selected
                own_sub=cls[:, None],
            )
        return out

    TransfuserAgent.forward = _forward

elif AGENT == "replay":
    # precomputed proposals (e.g. AutoVLA via vLLM); the agent says which one it executes (greedy decode)
    from replay_pkg.replay_agent import ReplayAgent

    _orig_compute = ReplayAgent.compute_trajectory

    def _compute(self, agent_input, scene):
        traj = _orig_compute(self, agent_input, scene)
        _last.clear()
        _last.update(proposals=self.last["proposals"], own_score=self.last["own_score"],
                     own_sub=self.last["own_score"][:, None], chosen=self.last["chosen"])
        return traj

    ReplayAgent.compute_trajectory = _compute

else:
    raise ValueError(f"unknown AGENT={AGENT}")

_orig_pdm_score = R.pdm_score


def _pdm_score(metric_cache, model_trajectory, future_sampling, simulator, scorer):
    global _fh
    result = _orig_pdm_score(metric_cache, model_trajectory, future_sampling, simulator, scorer)
    if _fh is None:
        _fh = (OUT / f"props_{os.getpid()}.jsonl").open("a")
    token = Path(metric_cache.file_path).parent.name   # .../<log>/unknown/<token>/metric_cache.pkl
    props, own = _last["proposals"], _last["own_score"]
    order = np.argsort(-own, kind="stable")
    sel_idx = int(_last.get("chosen", order[0]))      # executed proposal: own argmax unless the agent says otherwise
    g2 = bool(np.allclose(props[sel_idx], model_trajectory.poses, atol=1e-4))
    scored = order if TOPK <= 0 else order[:TOPK]
    if sel_idx not in scored:
        scored = np.append(scored, sel_idx)
    true_scores = []
    for i in scored:
        try:
            r = _orig_pdm_score(metric_cache, Trajectory(props[i].astype(np.float32)), future_sampling, simulator, scorer)
            true_scores.append(asdict(r))
        except Exception as e:  # keep the scene; mark the proposal
            true_scores.append({"error": repr(e)})
    _fh.write(json.dumps({
        "token": token,
        "selected_idx": sel_idx,
        "g2_selected_matches_executed": g2,
        "selected_result": asdict(result),
        "proposals": np.round(props, 4).tolist(),
        "own_score": own.tolist(),
        "own_sub": _last["own_sub"].tolist(),
        "scored_idx": scored.tolist(),
        "true": true_scores,
    }) + "\n")
    _fh.flush()
    return result


R.pdm_score = _pdm_score

if __name__ == "__main__":
    R.main()
