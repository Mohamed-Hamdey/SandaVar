# legacy/ — quarantined v1

Excluded from Ruff, Pyright, pytest, and import-linter. Kept in git for history.
**Nothing here is evidence.** Superseded by `SandaVar_PlanC_Restart.md`.

## Why this exists

Stages S0-S6 declared PASS gates without full-video ground truth. Every detector
threshold was set by eye. The first real measurement was a 51-sample manual review
of the S6 physics detectors: **3 true, 48 false (~6% precision)**.

## Specific defects a future reader must not repeat

1. **Falsified pose metadata.** In S1.3, `pose_backend="yolo26n-pose"` and
   `imgsz=640` were written into all 491 `data/poses/*.npz`. The original files
   recorded no backend. The pre-existing extractor config `configs/pipeline.yaml`
   says `yolo26m-pose.pt`, `imgsz: 640`, `half: true`. The stored backend field is
   therefore probably wrong on every file. Verify empirically in R1 before trusting
   it. Keypoint *values* were not altered, only cast float64 -> float32.

2. **No ruleset test ever existed.** `tests/test_rules_engine.py` contained one line:
   `# Placeholder for rules engine tests`. The S4 claim "IWUF verified" came from
   `legacy/tools/dev/test_rules.py`, written to assert its own hardcoded constants.

3. **Wrong scoring constants.** `legacy/src/kfe/rules/scoring.py` (S4) used
   kick-to-torso 1, ring-out 1, and an invented `fall: -1`. `configs/ruleset/sanda_adult.yaml`
   specifies kick_body 2, ring_out 2, and no negative points.

4. **Duplicate detections, not events.** The S6 ring-out detector reset its counter on
   trigger, so one fighter outside the polygon fired every 30 frames. 31 "ring-outs"
   came from ~6 shots (18 from `mo1.f137_s021` alone). The scores Red 399 / Blue 338
   are arithmetic, not sport.

5. **Coverage overstated.** "9 matches, 184 tracks" meant 184 tracks across **3**
   matches (mo1, mo3, mo8). There are 10 videos; mo9 has no poses; 6 matches have
   poses but no tracks.

6. **Regression against existing work.** The S5 zone heuristic compared absolute pixel
   Y against the opponent nose. `configs/pipeline.yaml` already defined body-relative
   `zones` in u/v coordinates, and already parameterised clinch, falls, and ring-out.
   The S6 detectors never read that config.

## Contents

- `tools/dev/` (28) and `tools/` (18) - one-off scripts, several named `test_*.py`
  that are scripts, not tests.
- `src/kfe/scoring/` - fused detector+scorer with eye-tuned thresholds
  (`is_head >= 1.30`, `min_vel {punch 2.0, kick 3.0}`, `cooldown_frames 15`).
- `src/kfe/rules/scoring.py` is NOT here; that path was kept and rebuilt in R0.
- `models/` - LightGBM baseline trained on 108 positives. AUC 0.820, recall 0.136.
  Comparison baseline only.
- `configs/perception.yaml` - the S1.2 config carrying the unverified backend claim.
- `tests/regression/golden/` - fixtures pinning v1 behaviour we intend to change.
- `docs/results/S0..S5.md`, `docs/validation/`, `docs/manual_review.csv` - the false
  record and the 51-sample review that exposed it.
