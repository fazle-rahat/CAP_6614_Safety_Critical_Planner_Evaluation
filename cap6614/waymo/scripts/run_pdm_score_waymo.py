"""NAVSIM's run_pdm_score.py (unchanged) on the converted Waymo scenes.

Loads waymo_patch (Waymo map names / 3-camera logs) and the non-nn.Module agent fix used for navtest
(NAVSIM_Drive_JEPA/scripts/run_pdm_score_nonmodule_agent.py), then runs the normal Hydra entry point.
Set OPENSCENE_DATA_ROOT to waymo/data/perception_val and pass train_test_split=waymo_val and
metric_cache_path=waymo/data/metric_cache_waymo_val.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import waymo_patch  # noqa: E402,F401
import torch  # noqa: E402
import navsim.planning.script.run_pdm_score as R  # noqa: E402

_orig = R.instantiate


def _instantiate(cfg, *a, **k):
    obj = _orig(cfg, *a, **k)
    if isinstance(obj, torch.nn.Module) and "_modules" not in obj.__dict__:
        torch.nn.Module.__init__(obj)
    return obj


R.instantiate = _instantiate

if __name__ == "__main__":
    R.main()
