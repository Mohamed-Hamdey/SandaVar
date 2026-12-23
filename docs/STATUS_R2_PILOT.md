# SandaVar - Status at R2

Date: 2026-12-23
Branch: `restart`  |  Tag: `legacy-v1`  |  R0 commit: `3a29a1f`
Phase: R2 pilot complete. Manual annotation campaign for mo4-mo10 starting.
Supersedes S0-S6. See `legacy/README.md` for why the old record is not evidence.

---

## 1. Gate status

| Stage | Status | Basis |
| --- | --- | --- |
| R0 triage | PASS | pytest 53, ruff clean, import-linter 2/2, backups confirmed by user |
| R1 media | PARTIAL | probes + proxies + pose audit done; three items unresolved (sec.4) |
| R2 pilot | DONE | 3 matches, 390 events, tool built and exporting valid canonical JSONL |
| R3 campaign | NOT STARTED | mo4-mo10, manual, ~2 days estimated by annotator |

---

## 2. Verified facts

### Media (measured by `kfe media probe`)
- 10 videos, total 5702.83 s = **95.05 min**. Earlier "87.3 min" omitted mo9.
- Frame rates: **25.0 x6, 30.0 x2, 29.97 x1 (mo9, NTSC), 60.0 x1 (mo2)**. Four rates, not three.
- Resolutions: 1920x1080, **1906x1080 (mo10)**, **1262x720 (mo2)**.
- Codecs: 9 AV1 + 1 H.264 (mo1). No audio in any file.
- Packet count equals round(duration x fps) on all 10. No VFR signal.
- `nb_frames` absent in every container; counts are **packet** counts, not decode counts.

### Proxies
- All 10 rebuilt as H.264 720p, `-g 8`, CRF 22, no audio.
- Packet counts match originals exactly on all 10.
- mo10 proxy is **1270x720** (scaled from 1906x1080). Any pixel-space calibration for
  mo10 must be rescaled. mo1/mo3/mo8 scale cleanly 1920 -> 1280.

### Pose cache (measured by `kfe perception audit`)
- 491 shot files across 9 matches, plus `mo9.f399.npz` added in R1.
- Pose-covered footage **4718.8 s = 78.65 min** (measured before mo9 was added).
- `fps`, `width`, `height` in every .npz **match the measured video**. The poses came
  from these exact files. Ring homography pixel space is therefore consistent.
- Person slots are **variable, 1 to 21**. Not padded to 8.
  - 7 files have <2 slots: mo2_s000, mo2_s009, mo3_s160, mo4_s115, mo5_s077, mo6_s090, mo7_s070
  - 310 files have >8 slots (referee, coaches, crowd). Only 4 files have exactly 2.
- 5 files have `frame_max == video_frames` (one past valid range), all terminal shots:
  mo3_s160, mo4_s115, mo5_s077, mo6_s090, mo7_s070.

### Shot alignment (measured by `kfe perception align`)
- 491/491 pose files joined to `shots.csv`. 339 shots have no pose file.
- Boundary convention histogram: **start+1,end+1: 448 | start+1,end+2: 38 | start+1,end+0: 5**.
  Pose frames are offset **+1** from the nominal half-open shot range. Dominant but not
  universal. **Not yet normalised in any importer.**

### Backend verification
- Re-extracted `mo1.f137_s001` with `yolo26m-pose.pt`, imgsz 640.
- Mean keypoint difference vs stored cache: **156.72 px**. Max: **856.51 px**.
- Stored cache is NOT yolo26m. Config was corrected to `yolo26n-pose.pt`.
- Caveat: comparison used person index 0 only, and detection order is not guaranteed
  stable across models. The magnitude (156 px) is far beyond ordering noise, so the
  conclusion holds, but the exact number is not a clean measurement.

### Pilot labels
- mo1.f137: 139 | mo2.f398: 136 | mo3.f399: 115. **Total 390 events.**
- ~4 hours of annotation for 3 matches (~1.3 h/match).
- Distribution: kick_landed 99, kick_blocked 69, kick_missed 66, punch_landed 44,
  punch_blocked 32, punch_missed 25, fall 25, ring_out 21, takedown 9.

### Kaggle experiments (all on the pilot only)
| Run | Features | Result |
| --- | --- | --- |
| 9-class + background | 5 static, person 0 | Every event class P/R/F1 = **0.00**. Predicted background only. |
| 9-class + background | 9 static + velocity, person 0 | Same collapse. Best iteration 2. |
| Binary action/bg | 5, person 0 | AUC **0.633**, then **0.580** on a rerun. |
| Binary action/bg | 2 (height, max limb velocity over persons 0-1) | AUC **0.651**, action P 0.50 / R 0.76 / F1 0.61 |

Split was leave-one-match-out: train mo1+mo2, validate mo3. Validation had **89 positives**.

---

## 3. Decisions

| Decision | Rationale |
| --- | --- |
| Keep `yolo26n`, correct the config | 156 px mismatch proves the cache is not `m`. Re-extracting 491 files costs days for an unproven gain. |
| Abandon 9-class model for now | ~30 examples per class and single-frame features. The model minimises loss by always predicting background. More labels alone will not fix a feature problem. |
| Keep binary model as a **diagnostic**, not a product | AUC 0.65 on 2 features and 89 val positives is weak and unstable across runs. It proves signal exists; it is not a deployable detector. |
| **Skip AI suggestions; annotate mo4-mo10 fully manually** | At 50% precision the suggestion list would inject noise into the only ground truth we have. Annotator chose 2 days of clean labelling over faster corrupted labelling. Correct call. |
| Freeze the pilot as a held-out reference | mo1/mo2/mo3 are now the tuning set. Final evaluation must include matches never used to tune anything. |

---

## 4. Open items (NOT verified - do not treat as done)

1. **mo9 schema divergence.** `mo9.f399.npz` was written by a one-off script with a
   `valid` array and possibly `xywh` boxes, while the other 491 use `xyxy` and no
   `valid`. It is also a whole-match file, not per-shot. **It will break any loader
   that assumes the shot schema.** Must be reconciled before R4.
2. **mo9 frame gap.** Saved 13708 frames vs 13992 packets (284 missing). Frames with
   zero detections were skipped, so the `frames` array is non-contiguous. Never verified
   against the video. I called this "acceptable" earlier without evidence.
3. **+1 frame convention.** Measured but not normalised. Needs an explicit decision in
   the importer, plus clamping for the 5 terminal files.
4. **Decode frame counts.** Only packet counts were measured. The R1 gate asks for
   original-vs-proxy frame equality; that needs `--decode` on a sample.
5. **Negative sampling was unsound.** Negatives were random frames, which can contain
   real unlabelled events. This injects label noise and depresses precision. Any future
   training must exclude a window around every labelled event.
6. **No identity layer.** Every experiment used person index 0, or max over 0-1. With
   1-21 slots and 310 crowded files, this is not a fighter attribution. This is the
   single largest known cause of the multiclass collapse.
7. **Time-saving estimate retracted.** I claimed "~70% faster" for assisted labelling.
   That was never measured. Ignore it.
8. `both_fall_later_faller` and `proactive_fall_not_up_in_3s` are vision-class in the
   ruleset but unscored by the engine. Beneficiary of the former is ambiguous vs
   Art. 21.2.3. Needs a coach ruling.
9. `GatesCfg.cooldown_sec = 0.5` is an unconstrained default in code, disagreeing with
   `PipelineConfig.cooldown_sec` 0.4 and ruleset `engine.cooldown_seconds` 0.4.

---

## 5. What remains in Plan C

### R3 - Annotation campaign (in progress, manual)
- [ ] Annotate mo4, mo5, mo6, mo7, mo8, mo9, mo10 with `python -m kfe.app.annotate`
- [ ] Export canonical JSONL for each
- [ ] Validate all 10 files: schema, duplicate event_id, t == frame/fps
- [ ] Freeze the match-level split BEFORE looking at any results

### R4 - Perception v2
- [ ] Reconcile mo9 to the shot schema (open item 1)
- [ ] Normalise the +1 convention and clamp terminal frames (open items 2, 3)
- [ ] Identity: resolve red/blue across 1-21 person slots, exclude referee and crowd
- [ ] Identity audit on matches NOT used to tune it (Plan C sec.6.3)
- [ ] Interaction features: wrist-to-opponent distance, contact geometry

### R5/R6 - Detection and rules
- [ ] Re-train with identity + interaction + temporal context, sound negatives
- [ ] Evaluate on held-out matches only
- [ ] Wire detector output to `kfe.rules.scoring.RulesEngine`
- [ ] Clinch handling (`no_score_when: strike_during_clinch`)
- [ ] Resolve open item 8 with a coach

### R7 - Live HUD (last task, by request)
- [ ] OpenCV overlay: score, events, skeletons
- [ ] Latency budget

---

## 6. Resumption checklist

When annotation is finished:
1. Count events across all canonical files
python -c "import json,pathlib; fs=sorted(pathlib.Path('data/annotations/canonical').glob('*.jsonl')); [print(f.stem, sum(1 for _ in f.open())) for f in fs]; print('TOTAL', sum(sum(1 for _ in f.open()) for f in fs))"
2. Gate must still be green
ruff check . ; lint-imports ; pytest -q
3. Re-run the media/pose audits so the numbers in this doc are refreshed
python -m kfe.app.cli media probe
python -m kfe.app.cli perception audit
python -m kfe.app.cli perception align
Then, in order: fix open items 1-3 (mo9 schema, frame gap, +1 convention), build the
identity layer, and only then re-train. Do not re-train before identity exists - the
pilot already showed that person-index-0 features cannot separate the classes.

---

## 7. Assets

| Asset | Path |
| --- | --- |
| Annotator | `src/kfe/app/annotate.py` (`python -m kfe.app.annotate`) |
| Ontology | `configs/ontology/v1.yaml` (9 instant events, mirror keys) |
| Ruleset | `configs/ruleset/sanda_adult.yaml` (IWUF 2024, per-article) |
| Rules engine | `src/kfe/rules/scoring.py` (reads YAML, 31 assertions) |
| Pilot labels | `data/annotations/canonical/{mo1.f137,mo2.f398,mo3.f399}.jsonl` |
| Proxies | `data/proxies/*.mp4` (10) |
| Poses | `data/poses/*.npz` (491 shots + mo9 whole-match) |
| Audits | `data/media/probe.{csv,md}`, `data/perception/{pose_audit,alignment}.csv` |
| Binary diagnostic | `sanda_binary_action_detector_v1.pkl` (2 features; not a product) |
| Legacy seeds | `legacy/data/candidates.json` (175 old judgments, suggestions only) |

---

# R2 ADDENDUM - Actor convention settled

## What was wrong

`configs/ontology/v1.yaml` declared `takedown: actor: taker`. The annotator
actually used it for the both-down case with `side` = the FIRST faller. `fall`
was declared `actor: faller` and used for the 2-point throw, again with `side`
= the faller. The engine read the ruleset keys literally and therefore awarded
points to the wrong fighter.

## The convention (verified, not assumed)

For all three physics classes, `side` records the fighter who went DOWN or LEFT.
Points go to the OPPONENT.

| annotation cls | side records | ruleset key | pts | credited |
| --- | --- | --- | --- | --- |
| fall | the faller | takedown | 2 | opponent |
| takedown | the FIRST faller | both_fall_later_faller | 1 | opponent |
| ring_out | the leaver | ring_out | 2 | opponent |

Strikes: `side` = attacker, credited to `side`. Unchanged.

Evidence: four contact sheets at F-15/F/F+15/F+30 reviewed by the annotator,
who confirmed every direction was inverted from the engine's assumption.
Corroborated by `takedown/fall within 1s: 0` - the two classes are mutually
exclusive outcomes, so they never co-occur. Under the file's declared semantics
with the macro active, ~17 pairs would exist.

## Decision: fix the engine, not the labels

The 674 labels are **byte-identical**. They record what the human observed.
Flipping `side` would have destroyed that observation and made the mapping
unauditable. The annotation vocabulary is what was seen; the ruleset vocabulary
is what scores; the bridge lives in the engine, explicit and tested.

## Measured after the fix

| match | fall | takedown | ring_out |
| --- | --- | --- | --- |
| mo1.f137 | 16 | 0 | 24 |
| mo2.f398 | 12 | 1 | 4 |
| mo3.f399 | 22 | 8 | 14 |
| mo4.f399 | 6 | 6 | 0 |
| mo5.f399 | 2 | 2 | 4 |
| total | 58 | 17 | 46 |

121 points, red 60 / blue 61.

**These are not fight scores.** All 121 come from the 69 physics events. The
605 strikes contribute ZERO because every label has `zone: null`. Pass 2 has
not run. Do not quote red 60 / blue 61 as a result.

## Changes

- `src/kfe/rules/scoring.py`: explicit actor mapping, docstring states the
  convention. `both_fall_later_faller` now scored (was excluded in R0).
- `tests/test_rules_engine.py`: rewritten. 89 tests pass. Three R0 assertions
  encoded the wrong assumption and were corrected, not suppressed.
- `configs/ontology/v1.yaml`: actor doc corrected, dead `macros` removed (it
  would have emitted both labels on the SAME side), `zone_keys` moved off
  Q/W/E to H/T/G/N, segment keys moved off C/A to B/V, stale `reserved_keys`
  cleaned. **Mirror keys untouched** - mo6-mo10 workflow is unchanged.
- `tools/dev/verify_backend.py` quarantined to `legacy/tools/dev/` (Plan C
  sec.8 forbids scripts outside the package; this was my violation).

## Retractions

1. I proposed flipping `side` during migration. Withdrawn - it would have
   destroyed the recorded observation.
2. I reported contact sheet 2 as "standing" when the answer was "ground", and
   declared "matches your convention perfectly" on that misreading. False
   confirmation.
3. I flagged the fall/takedown count asymmetry (mo1: 8/0, mo4: 3/6) as
   labelling inconsistency. It was a naming mismatch. The labelling was
   consistent throughout.
4. In R0 I excluded `both_fall_later_faller` claiming the YAML comment read
   backwards against Art. 21.2.3. Two independent sources agree with the YAML.
   My suspicion was unfounded.

## Still open (unchanged, none block annotation)

- 79 of 674 labels sit in shots with no pose file. Flag `exclude_from_dataset`,
  do not delete. Some may be replay duplicates - the mo1 frame 8079 ring_out
  appears twice at the identical frame.
- Zone pass: 605 strikes unscored until zones are assigned.
- 6 near-duplicate punches 0.16-0.36s apart. Plausible combinations; review.
- mo9 schema divergence and 284-frame gap (open items 1-2 above).
- +1 frame convention measured, not normalised.
- Decode frame counts not yet measured.

## State

5 of 10 matches labelled, 674 events, 56.74 of 95.05 minutes. Remaining:
mo6, mo7, mo8, mo9, mo10 = 38.31 min, ~4 hours at the observed pace.
Gate: ruff 0, import-linter 2/2 (39 files, 21 deps), pytest 89 passed.


## Resolved: outcome-ratio variation is fight-driven, not drift

At 6 matches (766 events) I flagged a possible annotation drift because blocked
share fell across three annotation batches. Withdrawn.

Per-match blocked share: mo1 41.2, mo2 27.6, mo3 19.1, mo4 28.0, mo5 14.8,
mo6 16.9. Two reversals - not monotonic. The apparent trend was an artifact of
batch grouping. mo4 (batch 2) exceeds mo3 (batch 1).

The annotator reviewed mo6 in full at 0.5x speed and confirmed the ratios are
real: the opponent was weak. mo6 kick_landed:kick_blocked = 5.40 is genuine.
No re-annotation required.

Consequence for evaluation: match profiles differ sharply (mo1 41.2% blocked,
0 takedowns, 12 ring-outs; mo6 16.9% blocked, 6 takedowns). Report PER-MATCH
metrics, not pooled only, and design splits that spread profiles rather than
concentrating them.
