"""Cross_paradigm/scripts/dump_driver.py (unchanged) on Waymo: loads waymo_patch first, then runs it.
Same outputs as on navtest: official per-scene CSV + every candidate dumped and scored with the same scorer."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import waymo_patch  # noqa: E402,F401

# Repository paths: env.sh sets CAP_ROOT / XP_ROOT; the defaults follow this repository's layout.
import os as _os
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[3]
CAP_ROOT = _Path(_os.environ.get("CAP_ROOT", _REPO / "cap6614"))
XP_ROOT = _Path(_os.environ.get("XP_ROOT", _REPO / "cross_paradigm"))


def latest_csv(d):
    """Newest NAVSIM result CSV (timestamped name) in run directory d."""
    return sorted(_Path(d).glob("2*.csv"))[-1]


sys.argv[0] = str(XP_ROOT / "scripts/dump_driver.py")
runpy.run_path(sys.argv[0], run_name="__main__")
