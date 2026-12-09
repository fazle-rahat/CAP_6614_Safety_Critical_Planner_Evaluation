"""WoTE (github.com/liyingyanUCAS/WoTE @ 298957c) agent + TransFuser backbone, re-homed so they run inside the
Drive-JEPA NAVSIM v1.1 devkit and are scored by the same PDM scorer / metric cache as Drive-JEPA.
Changes vs upstream: import paths (navsim.agents.{WoTE,transfuser} -> wote_pkg.*), SensorConfig.build_tfu_sensors
(absent from the v1.1 devkit) inlined, asset paths in WoTE/configs/default.py. Model code is unchanged."""
