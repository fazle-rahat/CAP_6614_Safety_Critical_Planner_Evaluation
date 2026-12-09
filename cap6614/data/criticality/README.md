# navtest scene labels (included)

These files are the planner-independent scene labels used by every navtest analysis in the paper. They come only
from the logged object tracks, the logged ego trajectory and the map, never from a planner output. They are
included so that the analyses can be rerun without re-mining. Each one can be regenerated with the command in the
last column (CPU only, about 1–2 minutes on 32 cores for the features; see the main README).

| File | Rows | Content | Regenerate with |
|---|---|---|---|
| `threshold_sources.csv` | 26 | Every published threshold considered, with its source, and the value chosen for each tier. | Hand-written; frozen 25 Nov 2026 |
| `navtest_features_v2.csv` | 12,146 | Per scene: minimum TTC (`ttc3_min`, with relation and class), PET (`pet_min`), DRAC (`drac_max`), minimum pedestrian, moving-cyclist and side-vehicle gaps, human braking and lateral acceleration (context only), ego speed `speed0`, moving agents within 20 m `n_dyn_20m`, driving command. | `scripts/criticality_v2_features.py` |
| `navtest_tiers_v2.csv` | 12,146 | Boolean flags per criterion and tier (`<tier>_<criterion>`) and the nested tiers `strict` (136), `moderate` (302), `lenient` (636). | `scripts/criticality_v2_tiers.py` |
| `navtest_context.csv` | 12,146 | Map context for matching: `city`, `in_intersection`, `near_crosswalk`. | `scripts/scene_context.py` |
| `navtest_criticality.csv` | 12,146 | The earlier single-tier criticality set (295 scenes, column `critical`). The analyses use it only to keep those scenes out of the "ordinary" pool, and to define the `navtest_critical` split for the all-256-candidate WoTE check. | `scripts/criticality.py` (features), then `scripts/criticality_v1_labels.py` |

`FREEZE_v2.md` records the freeze time and the SHA-256 hashes of the threshold table, the features, the tiers and
the two miner scripts. The miner scripts in this repository are byte-identical to the frozen ones, and so are
`threshold_sources.csv` and the two CSVs. A re-run reproduces the same values; because worker processes finish in
any order, the row order of a regenerated file can differ, and so can its hash.

The labels are derived from nuPlan/OpenScene data (CC BY-NC-SA 4.0); the same terms apply to these files.
