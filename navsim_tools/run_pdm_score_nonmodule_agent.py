"""Run Drive-JEPA's run_pdm_score.py with agents that are not real nn.Modules (e.g. HumanAgent).

Drive-JEPA's fork calls agent.eval() / moves modules to GPU, which crashes for agents whose
__init__ never ran nn.Module.__init__. Patch instantiate() to initialise that state.
"""
import sys
import torch
import navsim.planning.script.run_pdm_score as R

_orig = R.instantiate
def _instantiate(cfg, *a, **k):
    obj = _orig(cfg, *a, **k)
    if isinstance(obj, torch.nn.Module) and "_modules" not in obj.__dict__:
        torch.nn.Module.__init__(obj)
    return obj
R.instantiate = _instantiate

if __name__ == "__main__":
    R.main()
