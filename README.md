<div align="center">

# Safety-Critical Evaluation of Driving Planners

**Where do released end-to-end driving planners fail when the scene gets dangerous, and why?**

[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.12-3776AB?logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-planners-EE4C2C?logo=pytorch&logoColor=white)](#installation)
[![NAVSIM](https://img.shields.io/badge/benchmark-NAVSIM%20v1.1-0E5394)](https://github.com/autonomousvision/navsim)
[![Waymo](https://img.shields.io/badge/transfer-Waymo%20Open%20v1.4.3-1A9E77)](#running-the-waymo-transfer)
[![Planners](https://img.shields.io/badge/planners-Drive--JEPA%20%C2%B7%20WoTE%20%C2%B7%20DiffusionDrive%20%C2%B7%20AutoVLA-8E44AD)](#data-checkpoints-and-devkit)
[![Reproduced](https://img.shields.io/badge/report%20tables-reproduced%20exactly-2EA44F)](#configuration-seeds-and-determinism)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

CAP 6614 (Fall 2026) · Team 11 · Md Thamed Bin Zaman Chowdhury, Fazle Rahat, Hafijur Rahman, Omar Faruque Siyam

<img src="docs/figures/study_design.png" width="92%" alt="Study design: planner-independent scene mining, four planners, every candidate scored, proposal vs selection attribution, matched controls">

</div>

The project asks where released end-to-end driving planners fail on safety-critical scenes. A CPU-only **scene miner**
flags critical scenes from logged tracks alone, using time-to-collision, post-encroachment time, required braking
(DRAC) and minimum clearance. The thresholds come from published studies and were frozen before any planner result
was seen. Four released planners (Drive-JEPA, WoTE, DiffusionDrive and AutoVLA) are scored with one NAVSIM scorer.
Every candidate trajectory they generate is rescored too, so each unsafe output can be traced to the **generator**
(no safe candidate existed) or the **selector** (a safe candidate was ranked lower). Critical scenes are then compared
with matched ordinary scenes from the same city and intersection type, at similar speed and traffic density.

The repository reproduces two reports:

1. **navtest study**: *Safety-Critical Scenes Expose Selection Failures in Released Autonomous-Driving Planners*
   (all 12,146 NAVSIM navtest scenes; Sections 4–5 and Appendices A–B).
2. **Waymo transfer**: *Safety-Critical Scenes on the Waymo Open Dataset: Results and Qualitative Appendix*
   (Waymo Perception v1.4.3 validation, converted to NAVSIM format and evaluated zero-shot; Section 6 and
   Appendices C–D).

No model is trained. All four planners run from their authors' released checkpoints.

---

## Key findings

> **The planners usually *generate* a safe trajectory on critical scenes, then *pick* a riskier one.**
> On the 302 moderate-tier navtest scenes, 127 of 142 strict failures (89 %) are selection failures, and in 69 % of
> them the executed trajectory follows the same path as the safe one but drives farther.

<table>
<tr>
<td width="50%" valign="top">

**1 · Critical scenes cost every planner.** PDMS on the frozen tiers minus the rest of navtest; the logged human
driver does *not* drop.

<img src="docs/figures/navtest_tiers.png" alt="PDMS drop on critical tiers">

</td>
<td width="50%" valign="top">

**2 · The selector errs more on critical scenes.** Share of scenes where a safe candidate existed but was not chosen:
roughly doubles on critical scenes (+7 to +8 points).

<img src="docs/figures/selector_error.png" alt="Selector error on common vs critical scenes">

</td>
</tr>
<tr>
<td width="50%" valign="top">

**3 · Like-for-like, safety still drops.** Each critical scene against 3 matched ordinary scenes (city, junction,
speed, density). Longitudinal conflicts (TTC, DRAC) hurt most: −15 to −30 points.

<img src="docs/figures/matched_control.png" alt="Matched-control safe-rate change">

</td>
<td width="50%" valign="top">

**4 · The error is speed, not path.** Executed vs best-ranked safe candidate for all 127 selection failures:
same path, median +1.4 m farther over 4 s.

<img src="docs/figures/selection_pairs.png" alt="Executed vs safe candidate">

</td>
</tr>
<tr>
<td width="50%" valign="top">

**5 · Zero-shot on Waymo, every planner loses ground.** Strict safe-scene rate and PDMS, navtest vs 5,255
human-feasible Waymo scenes.

<img src="docs/figures/waymo_transfer.png" alt="navtest to Waymo transfer">

</td>
<td width="50%" valign="top">

**6 · What the miner cannot see.** Waymo scene types where planners fail without any flagged interaction, e.g.
waiting in a queue behind a stationary lead.

<img src="docs/figures/waymo_scene_types.png" alt="Waymo scene types missed by the miner">

</td>
</tr>
</table>

<details>
<summary><b>A rendered case from the qualitative audit</b> (rule-based sample, seed 0)</summary>
<br>

Drive-JEPA on a narrow Boston street, 6 m/s, cyclist and pedestrians by a parked truck. The executed trajectory
(red) fails TTC; its own second-ranked candidate (blue, dashed) follows the same path, stops earlier and scores
PDMS 1.00. Green is the logged human.

<img src="docs/figures/case_drivejepa_selection_failure.png" alt="Drive-JEPA selection failure case">

Camera images and maps: nuPlan / OpenScene, CC BY-NC-SA 4.0.
</details>

---

## Contents

- [Key findings](#key-findings)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Data, checkpoints and devkit](#data-checkpoints-and-devkit)
- [Running the navtest study](#running-the-navtest-study)
- [Running the Waymo transfer](#running-the-waymo-transfer)
- [Expected outputs and results](#expected-outputs-and-results)
- [Configuration, seeds and determinism](#configuration-seeds-and-determinism)
- [What we wrote and what we reused](#what-we-wrote-and-what-we-reused)
- [Citations](#citations)

---

## Repository layout

```
env.sh                     paths and environment variables; source it before anything else
requirements.txt           analysis environment (statistics + figures)
requirements/              exact versions of the two GPU environments (drive-jepa, vllm)
devkit_patch/              patch + Hydra configs for the Drive-JEPA NAVSIM v1.1 devkit (apply.sh)
navsim_tools/              small devkit helpers: GPU health check, PDMS summary, human-agent runner
docs/figures/              README figures (rendered by cap6614/figures/*.py and qualitative_audit.py)

cap6614/
  scripts/                 scene miner (criticality*.py), map context, tier/matched evaluation (tier_eval.py),
                           navtest qualitative audit, WoTE all-candidate dump, LiDAR subset download
  data/criticality/        frozen navtest scene labels (included, see its README)
  wote_pkg/                WoTE planner, re-homed to run in the v1.1 devkit
  waymo/scripts/           Waymo -> NAVSIM converter, virtual cameras, map + metric cache, miner on Waymo,
                           planner runs, analyses, qualitative renders
  waymo/protos_src/        the Waymo .proto files needed by the converter (compiled copies in waymo/scripts)
  figures/                 figure scripts (navtest Figures 1-9, Waymo Figures W1-W8)

cross_paradigm/
  scripts/                 planner runs that dump and score every candidate (dump_driver.py), collection into
                           .npz, navtest statistics (v2_eval, proposal_metrics, matched_control*), AutoVLA
  pkgs/dd_pkg/             DiffusionDrive, re-homed to run in the v1.1 devkit
  pkgs/replay_pkg/         agent that replays precomputed trajectories (used for AutoVLA)
```

Run outputs go to `cap6614/results/`, `cap6614/waymo/{data,dumps,results}/` and
`cross_paradigm/{results,dumps}/`. They are git-ignored.

All job scripts (`*.sbatch`) are SLURM scripts. Submit them **from the repository root after `source env.sh`**:
they read `$REPO_ROOT` from the submitting shell and write logs to `logs/`. Without SLURM, run them with `bash`;
GPU stages then need one GPU on the machine.

## Installation

Three Python environments are used, because the planners pin conflicting versions.

**1. `drive-jepa` (GPU; all NAVSIM scoring, scene mining, Drive-JEPA / WoTE / DiffusionDrive, Waymo conversion).**
Python 3.9, CUDA 12.1, torch 2.1.0, mmcv-full 1.7.2, NAVSIM v1.1 (Drive-JEPA fork):

```bash
conda create -n drive-jepa python=3.9 && conda activate drive-jepa
conda install -c "nvidia/label/cuda-12.1.0" cuda-toolkit
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121
pip install mmcv-full==1.7.2 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html   # or build from source
git clone https://github.com/linhanwang/Drive-JEPA.git && cd Drive-JEPA && git checkout e21f474
pip install -r requirements.txt && pip install -e navsim_v1
pip install diffusers==0.31.0 protobuf==4.25.3          # DiffusionDrive; Waymo protos
```

`requirements/drive-jepa-env.txt` lists every package version of the environment we used.

**2. `vllm` (GPU; AutoVLA generation only).** Python 3.12 with `vllm==0.29.0`, `transformers==5.17.0` and
`qwen-vl-utils==0.0.14`. `requirements/vllm-env.txt` lists the exact versions. AutoVLA's own code is not included
(see [AutoVLA](#autovla) below).

**3. Analysis (CPU).** Python 3.12 with `pip install -r requirements.txt`. Use it for the statistics and figures:
it is the environment our numbers were produced with.

Then edit the four lines at the top of `env.sh` (data root, devkit path, the two environments) and run:

```bash
source env.sh
bash devkit_patch/apply.sh      # MSDA fix for H100 + agent/split configs, copied into the devkit
```

**H100 note.** mmcv 1.7.2's prebuilt deformable-attention kernel has no sm_90 build. On H100 it silently returns
zeros, and Drive-JEPA drops from 93.7 to about 56 PDMS. With the patch, `env.sh` sets
`DRIVE_JEPA_MSDA_PYTORCH=1`, which switches to mmcv's PyTorch implementation. The Drive-JEPA job aborts if this is
not set.

## Data, checkpoints and devkit

Everything below goes under `$NAVSIM_ROOT` (set in `env.sh`), except the WoTE assets (`$WOTE_ASSETS`, default
`cap6614/WoTE_assets/`) and the DiffusionDrive / AutoVLA assets (`cross_paradigm/assets/`).

| What | How | Where |
|---|---|---|
| nuPlan maps, OpenScene navtest logs and camera blobs | `bash download/download_maps.sh` and `download_test.sh` from the Drive-JEPA repo (NAVSIM layout, see the [NAVSIM install guide](https://github.com/autonomousvision/navsim/blob/main/docs/install.md)) | `$NAVSIM_ROOT/dataset/{maps,navsim_logs/test,sensor_blobs/test}` |
| navtest LiDAR (WoTE and DiffusionDrive read only the current-frame sweep) | `bash cap6614/scripts/stream_lidar_subset.sh`: builds the file list (`lidar_patterns.py`) and extracts only those 12,146 sweeps from the 32 OpenScene LiDAR shards | `.../sensor_blobs/test/<log>/MergedPointCloud/` |
| Drive-JEPA checkpoint + navtest metric cache | `huggingface-cli download LinhanWang/Drive-JEPA --repo-type dataset --local-dir $NAVSIM_EXP_ROOT/Drive-JEPA-cache`, then untar `metric_cache.tar` and fix the paths in `metric_cache/metadata/*.csv` (Drive-JEPA README) | `$NAVSIM_EXP_ROOT/Drive-JEPA-cache/` |
| WoTE checkpoint, ResNet-34, anchors, PDM-score targets | Google Drive folder in the [WoTE README](https://github.com/liyingyanUCAS/WoTE) | `$WOTE_ASSETS/{epoch=29-step=19950.ckpt,resnet34.pth,extra_data/planning_vb/}` |
| DiffusionDrive checkpoint, backbone, 20 anchors | [DiffusionDrive README](https://github.com/hustvl/DiffusionDrive) | `cross_paradigm/assets/diffusiondrive/` |
| AutoVLA checkpoint, action codebook, base VLM | AutoVLA README (`AutoVLA_PDMS_89.ckpt`, `agent_vocab.pkl`), `Qwen/Qwen2.5-VL-3B-Instruct` | `cross_paradigm/assets/autovla/` |
| Waymo Open Dataset Perception v1.4.3, validation (202 segments) | Accept the Waymo licence, then use the Google Cloud CLI (see the Waymo section) | streamed; converted output in `cap6614/waymo/data/perception_val/` |

The full navtest camera data is large. The study needs only CAM_F0/L0/R0 (all planners) and the current-frame
LiDAR (WoTE, DiffusionDrive).

## Running the navtest study

All steps start from the repository root with `source env.sh`. CPU steps take minutes. Each GPU planner run takes
about 15 minutes (WoTE) to a few hours (Drive-JEPA with candidate scoring) on one H100.

### Step 1: mine the critical scenes (CPU, no planner involved)

The frozen labels are already in `cap6614/data/criticality/`. To regenerate them:

```bash
sbatch cap6614/scripts/criticality_v2_features.sbatch      # navtest_features_v2.csv (~1 min on 32 cores)
cd cap6614 && python scripts/criticality_v2_tiers.py \
    --features data/criticality/navtest_features_v2.csv --labels-out data/criticality/navtest_tiers_v2.csv \
    --grid-out results/v2_grid_counts.csv && cd ..        # strict / moderate / lenient = 136 / 302 / 636
python cap6614/scripts/scene_context.py --out cap6614/data/criticality/navtest_context.csv   # city, intersection
python cap6614/scripts/criticality.py --out cap6614/data/criticality/navtest_features.csv          # earlier features
python cap6614/scripts/criticality_v1_labels.py --features cap6614/data/criticality/navtest_features.csv \
    --out cap6614/data/criticality/navtest_criticality.csv   # earlier 295-scene set (pool exclusion, navtest_critical)
```

The thresholds live in `criticality_v2_tiers.py` (`CRIT`), with their published sources in
`data/criticality/threshold_sources.csv`.

### Step 2: run the planners and score every candidate (GPU)

`dump_driver.py` runs the devkit's `run_pdm_score.py` unchanged. It also captures every candidate trajectory with
the planner's own score and scores each candidate with the same PDM scorer and metric cache.

```bash
AGENT=drivejepa      sbatch cross_paradigm/scripts/navtest_dump.sbatch   # 32 candidates
AGENT=wote           sbatch cross_paradigm/scripts/navtest_dump.sbatch   # WoTE's own top 32 of 256 (TOPK=32)
AGENT=diffusiondrive sbatch cross_paradigm/scripts/navtest_dump.sbatch   # 20 modes
sbatch cross_paradigm/scripts/human_navtest.sbatch                       # logged human trajectory (reference)
# WoTE all-256-candidate checks used in the Limitations section
AGENT=wote TOPK=0 SPLIT=navtest_sub2k EXP=wote_navtest_sub2k_all256 sbatch cross_paradigm/scripts/navtest_dump.sbatch
sbatch cap6614/scripts/eval_wote.sbatch                                  # 256 candidates on navtest_critical

for e in drivejepa_navtest wote_navtest diffusiondrive_navtest wote_navtest_sub2k_all256; do
  python cross_paradigm/scripts/collect.py --exp $e                      # -> cross_paradigm/dumps/<exp>.npz
done
```

<a name="autovla"></a>**AutoVLA (one trajectory, greedy).** AutoVLA's prompt and action decoder are under an academic
licence that forbids redistribution. Build `cross_paradigm/scripts/autovla/autovla_common.py` from your own AutoVLA
clone first; the placeholder file documents the four names it must define. Then:

```bash
python cross_paradigm/scripts/autovla/convert_ckpt.py --ckpt .../AutoVLA_PDMS_89.ckpt \
    --base .../Qwen2.5-VL-3B-Instruct --codebook .../agent_vocab.pkl --out cross_paradigm/assets/autovla/autovla_hf
python cross_paradigm/scripts/autovla/build_inputs.py --split navtest \
    --out cross_paradigm/results/autovla/inputs_navtest.jsonl
N=0 sbatch --array=0-7 cross_paradigm/scripts/autovla/gen.sbatch          # vLLM, greedy only
GLOB="gen_navtest.s*of8.jsonl" EXP=autovla_navtest_greedy sbatch cross_paradigm/scripts/autovla/score.sbatch
```

### Step 3: statistics (CPU, analysis environment)

```bash
cd cross_paradigm/scripts
python v2_eval.py              # tiers vs rest, single-criterion sweep, max-yield search  -> results/v2_eval/
python proposal_metrics.py     # strict attribution, coverage, selector error, equal-K  -> results/proposal_metrics/
python matched_control.py      # matched ordinary scenes, moderate tier + families      -> results/matched_control/
python matched_control_bins.py # matched results for every tier and disjoint band      -> results/matched_control_bins/
cd ../../cap6614/scripts
python qualitative_audit.py    # rule-based case sample + renders (needs the devkit env) -> cap6614/results/qualitative_audit/
```

### Step 4: figures

```bash
cd cap6614/figures
for f in plot_study_design.py plot_study_design_visual.py plot_tiers.py plot_attribution.py plot_matched.py plot_audit.py; do
  python $f; done                                         # -> cap6614/figures/figures/fig*.png|pdf
```

## Running the Waymo transfer

The four planners run zero-shot with unchanged checkpoints, scorer, miner and thresholds.

```bash
# 1. list and convert the 202 validation segments (streamed: download, convert, delete), 2 Hz NAVSIM layout
mkdir -p cap6614/waymo/data
gcloud storage ls "gs://waymo_open_dataset_v_1_4_3/individual_files/validation/*.tfrecord" | sort \
    > cap6614/waymo/data/val_segments.txt
sbatch cap6614/waymo/scripts/convert_val.sbatch          # array of 8; GCLOUD=<path to gcloud> if not on PATH
sbatch cap6614/waymo/scripts/virtual_cams.sbatch         # nuPlan-geometry CAM_F0/L0/R0 from Waymo FRONT/FRONT_LEFT/FRONT_RIGHT
python cap6614/waymo/scripts/check_conversion.py cap6614/waymo/data/perception_val --out cap6614/waymo/results/check  # optional

# 2. scene miner (frozen code and thresholds), map context, metric cache + waymo_val split
sbatch cap6614/waymo/scripts/mine_waymo.sbatch           # waymo_val_features_v2.csv, waymo_val_tiers_v2.csv
python cap6614/waymo/scripts/waymo_context.py            # waymo_val_context.csv
sbatch cap6614/waymo/scripts/metric_cache.sbatch

# 3. planners (all candidates scored), human and constant-velocity references
for a in drivejepa wote diffusiondrive; do AGENT=$a sbatch cap6614/waymo/scripts/waymo_dump.sbatch; done
AGENT=human_agent EXP=human_waymo_val_map2 sbatch cap6614/waymo/scripts/score_agent.sbatch
AGENT=constant_velocity_agent EXP=cv_waymo_val sbatch cap6614/waymo/scripts/score_agent.sbatch
for e in drivejepa_waymo_val wote_waymo_val diffusiondrive_waymo_val; do
  OPENSCENE_DATA_ROOT=$CAP_ROOT/waymo/data/perception_val \
    python cap6614/waymo/scripts/collect_waymo.py --exp $e --split waymo_val; done   # -> cap6614/waymo/dumps/
# AutoVLA: inputs with OPENSCENE_DATA_ROOT pointing at the converted data, then greedy generation and replay
OPENSCENE_DATA_ROOT=$CAP_ROOT/waymo/data/perception_val python cross_paradigm/scripts/autovla/build_inputs.py \
    --split waymo_val --out cap6614/waymo/results/autovla/inputs_waymo_val.jsonl
SPLIT=waymo_val N=0 sbatch --array=0-7 cap6614/waymo/scripts/autovla_gen_waymo.sbatch
python cross_paradigm/scripts/autovla/to_replay.py --glob "cap6614/waymo/results/autovla/gen_waymo_val.s*of8.jsonl" \
    --out cap6614/waymo/results/autovla/replay_autovla_waymo_val_greedy.npz
AGENT=replay REPLAY=$CAP_ROOT/waymo/results/autovla/replay_autovla_waymo_val_greedy.npz EXP=autovla_waymo_val_greedy \
    sbatch cap6614/waymo/scripts/waymo_dump.sbatch

# 4. analyses (CPU)
python cap6614/waymo/scripts/make_universes.py           # human-feasible (5,255) and NAVSIM-curated (1,076) universes
python cap6614/waymo/scripts/headline_metrics.py         # Figure W1
sbatch cap6614/waymo/scripts/eval_all.sbatch             # candidate summary + critical-set evaluation
sbatch cap6614/scripts/tier_eval_waymo.sbatch            # matched controls: Tables W2-W4, Figure W5, Section 6.5 check
sbatch cap6614/waymo/scripts/diag_missed_failures.sbatch # scene types the miner cannot see (Figure W6, Table W5)
sbatch cap6614/waymo/scripts/paper_waymo.sbatch          # Section 6 tables + Appendix C renders
cd cap6614/figures && python plot_waymo.py               # Figures W1-W8 -> figures/waymo_v2/
```

## Expected outputs and results

Values from the reports. Every CPU stage of this repository was re-run against our planner outputs and matched
them; see [determinism](#configuration-seeds-and-determinism).

### navtest (12,146 scenes)

| Paper item | Produced by | Output | Expected |
|---|---|---|---|
| Official PDMS | `navtest_dump.sbatch`, `score.sbatch` | `cross_paradigm/results/<exp>/*.csv` | Drive-JEPA 93.69, WoTE 88.22, DiffusionDrive 88.10, AutoVLA 86.07, human 94.55 |
| Tiers (Table 2) | `criticality_v2_tiers.py` | `navtest_tiers_v2.csv` | strict / moderate / lenient = 136 / 302 / 636 |
| Fig. 2, Fig. 3 (unmatched) | `v2_eval.py` | `results/v2_eval/{tiers,sweep}.csv` | moderate ΔPDMS −2.9 / −3.8 / −3.1 / −1.3 |
| Table 4, Fig. 4–5 (attribution) | `proposal_metrics.py` | `results/proposal_metrics/task1_*.csv`, `task2_*.csv` | failures 40 / 48 / 54; selection 39 / 44 / 44; coverage 99.7 / 98.7 / 96.7 % |
| Fig. 6, matched table | `matched_control.py` | `results/matched_control/matched_results.csv` | strict safe-rate change −7.2 / −8.2 / −8.1 / −7.1 points; 291 of 302 matched |
| Tables 5–6 | `matched_control_bins.py` | `results/matched_control_bins/matched_results.csv` | e.g. Moderate − strict band: −8.6 / −10.2 / −12.9 / −11.5 |
| Fig. 7, Section 5.4 | `v2_eval.py` | `results/v2_eval/maxyield_*.csv` | 1,230 scenes, mean ΔPDMS −2.6 |
| Fig. 8–9, Appendix A | `qualitative_audit.py` | `cap6614/results/qualitative_audit/` | 127 selection failures; 93 % same path, 69 % go farther (median +1.4 m) |

### Waymo (5,415 scored scenes; 5,255 human-feasible)

| Paper item | Produced by | Output | Expected |
|---|---|---|---|
| Fig. W1 | `headline_metrics.py` | `waymo/results/headline_metrics.csv` | strict safe rate navtest → Waymo: 94.6 → 90.3, 91.9 → 82.3, 91.4 → 84.7, 89.6 → 75.6 |
| Tiers | `mine_waymo.py` | `waymo_val_tiers_v2.csv` | 118 / 171 / 275 human-feasible scenes |
| Fig. W2–W4, Table W1, Section 6.6 | `paper_waymo_results.py` | `waymo/results/paper_v2/{tiers,sweep,attribution,maxyield}.csv` | moderate failures 16 / 25 / 23, selection 16 / 21 / 22 |
| Tables W2–W4, Fig. W5 | `tier_eval.py` | `waymo/results/matched/waymo_hf{,_speed}/` | moderate matched safe-rate change −3.7 / −1.5 / −3.7 / −12.2 (153 matched) |
| Fig. W6, Table W5, Section 6.5 | `diag_missed_failures.py`, `make_universes.py`, `tier_eval.py` | `waymo/results/diag/`, `waymo/results/matched/waymo_navsim_curated/` | queue scenes strict-safe 75.6 / 23.2 / 13.8 / 11.9 %; curated universe 1,076 scenes |
| Fig. W7–W8, Appendix C | `paper_waymo_results.py`, `waymo_qualitative_audit.py` | `paper_v2/{failures,selection_pairs}.csv`, `paper_v2/qualitative/` | 59 selection failures; 90 % same path, 71 % farther (median +1.8 m) |

## Configuration, seeds and determinism

* **Checkpoints:** Drive-JEPA perception-based ViT-L (`agent.config.latent=False`), WoTE `epoch=29-step=19950`,
  DiffusionDrive `navsim_88p1_PDMS`, AutoVLA `PDMS_89` with greedy decoding.
* **Scorer:** NAVSIM v1.1 PDM scorer from the Drive-JEPA devkit, one metric cache for all planners.
* **Frozen miner:** thresholds in `criticality_v2_tiers.py`, frozen 25 November 2026 (`data/criticality/FREEZE_v2.md`
  holds the hashes). The miner never reads planner output.
* **Statistics:** 95 % confidence intervals from 2,000 bootstrap resamples of whole logs (navtest) or segments
  (Waymo), `numpy.random.default_rng(0)`. Matched controls: k = 3 per critical scene, exact match on city and
  intersection status, nearest on ego speed and log(1 + moving agents within 20 m), caliper 0.25 pooled SD, without
  replacement.
* **Determinism checks** (re-runs of this repository's code against the planner outputs behind the reports):
  * Scene features, tiers, context and both Waymo universes: identical values. Row order can differ, because miner
    workers finish in any order.
  * Statistics tables: identical in the analysis environment.
  * Under numpy 1.24 (the devkit environment), the max-yield search breaks two exact ties between equal-yield
    threshold sets differently. This changes one held-out check slightly; every other table is identical.
* **Planner stochasticity:** DiffusionDrive samples diffusion noise at inference, so about 20 % of per-scene scores
  differ from the authors' released per-scene scores (navtest PDMS 88.10 in our run; 88.1 published). Drive-JEPA, WoTE and greedy AutoVLA are
  deterministic up to GPU floating point.

## What we wrote and what we reused

Ours: the scene miner and its threshold table, the candidate dump-and-score drivers, the collection and attribution
code, the matched-control and bootstrap statistics, the qualitative audits, the Waymo → NAVSIM converter, virtual
cameras, Waymo map and metric cache, the AutoVLA vLLM port (excluding the AutoVLA code itself), the replay agent and
all figure scripts.

Reused, with changes listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md):
* NAVSIM v1.1 / Drive-JEPA devkit (Apache-2.0; patched via `devkit_patch/`)
* WoTE (Apache-2.0; `cap6614/wote_pkg/`)
* DiffusionDrive (MIT; `cross_paradigm/pkgs/dd_pkg/`)
* Waymo Open Dataset protos (Apache-2.0)
* AutoVLA: not redistributed

## Citations

* Dauner et al. *NAVSIM: Data-Driven Non-Reactive Autonomous Vehicle Simulation and Benchmarking.* NeurIPS 2024.
  https://github.com/autonomousvision/navsim
* Wang et al. *Drive-JEPA: Video JEPA Meets Multimodal Trajectory Distillation for End-to-End Driving.*
  arXiv:2601.22032, 2026. https://github.com/linhanwang/Drive-JEPA
* Li et al. *End-to-End Driving with Online Trajectory Evaluation via BEV World Model (WoTE).* ICCV 2025.
  https://github.com/liyingyanUCAS/WoTE
* Liao et al. *DiffusionDrive: Truncated Diffusion Model for End-to-End Autonomous Driving.* CVPR 2025.
  https://github.com/hustvl/DiffusionDrive
* Zhou et al. *AutoVLA: A Vision-Language-Action Model for End-to-End Autonomous Driving with Adaptive Reasoning and
  Reinforcement Fine-Tuning.* NeurIPS 2025. https://github.com/ucla-mobility/AutoVLA
* Caesar et al. *nuPlan: A Closed-Loop ML-Based Planning Benchmark for Autonomous Vehicles.* 2021.
* Sun et al. *Scalability in Perception for Autonomous Driving: Waymo Open Dataset.* CVPR 2020.

The full reference list for the surrogate safety measures and thresholds is in the reports and in
`cap6614/data/criticality/threshold_sources.csv`.
