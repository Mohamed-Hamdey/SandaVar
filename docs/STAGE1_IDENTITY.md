# STAGE 1 - Identity subsystem stabilization

Status: tasks 1.1 and 1.2 COMPLETE. Tasks 1.3-1.6 OPEN. Stage not finished.

## Bugs fixed in src/kfe/scene/tracker.py

### B1 - unmatched-current fallback destroyed a valid detection

    for j in range(n_curr):
        if j not in matched_curr:
            result[curr_labels_map[j]] = curr_fighters[j]   # blind write

Trace (max_dist=80): prev_red@x100, prev_blue@x300; curr_blue@x105, curr_red@x800.
Costs: red->red 10.75, red->blue 0.30, blue->red 8.25, blue->blue 4.44.
Hungarian picks the cross pairing (8.55 < 15.19). Only red->blue passes the 1.5
threshold, so result["red"] = curr_blue. The unmatched loop then overwrites
result["red"] = curr_red and result["blue"] stays None. A valid detection is lost.

### B2 - carry-forward was never implemented

self.prev_red = result["red"] stored None whenever a slot was empty, so nothing
existed to carry. max_misses=15 incremented counters but could never bridge a gap.

### Design after fix

Colour is authoritative: when select_fighters fills both slots, accept as-is.
Position (IoU + torso distance) only flags conflicts. Missing slots are filled
from previous detections within max_misses, marked carried_red / carried_blue.

## Tests

tests/unit/test_tracker.py - 10 tests. Load-bearing invariant: the tracker must
never lose a detection select_fighters already made. Includes the exact B1
crossover-collision regression and carry-forward expiry.

## MEASURED RESULT - detection did not improve

Protocol: 148 labels (72 physics + 76 strike control), lean_m40 =
head_abstain_floor 0.10, aspect_min_ratio 0.30, aspect_min_height 60,
ring_margin_px 40.

| group | FRESH_BOTH | one_stale | both_stale | incomplete | sel_both |
| --- | --- | --- | --- | --- | --- |
| PHYS:fall | 8 (42%) | 10 (53%) | 0 | 1 (5%) | 8 |
| PHYS:ring_out | 8 (44%) | 6 (33%) | 1 (6%) | 3 (17%) | 8 |
| PHYS:takedown | 4 (11%) | 20 (57%) | 4 (11%) | 7 (20%) | 4 |
| CTRL | 49 (64%) | 24 (32%) | 0 | 3 (4%) | 49 |

FRESH_BOTH equals sel_both in every row. The tracker no longer destroys
detections (B1 fixed) and adds no fresh detections (by design).

RETRACTION: an intermediate measurement reported takedown 80% and CTRL 96%
"with tracker". That was carry-forward of poses up to 15 frames (0.6 s) old.
Real detection capability is unchanged: takedown 11%, CTRL 64%.

## Valid uses of carry-forward

| use | valid |
| --- | --- |
| identity map (which person index is red/blue) | YES - identity persists |
| feature extraction (pose at the event frame) | NO - a 0.6 s-old skeleton is the wrong body configuration |

## Consequence: Stage 2 reprioritized

At the 20 one_stale takedown frames the missing fighter IS in frame (P>=4 at
every failing frame, measured earlier). select_fighters rejected them; the pose
exists. Therefore:

TASK 2.1 (new, highest value): re-associate a missing slot against the FULL
current person pool - including candidates select_fighters rejected - using the
carried box position. Take that person's CURRENT pose with the propagated
identity. Mark as reassociated, distinct from carried.

This reinstates the Hungarian matcher over the full pool rather than only over
colour-accepted candidates. Ceiling if it works:

| group | now fresh | ceiling |
| --- | --- | --- |
| fall | 8/19 (42%) | 18/19 (95%) |
| ring_out | 8/18 (44%) | 15/18 (83%) |
| takedown | 4/35 (11%) | 28/35 (80%) |
| CTRL | 49/76 (64%) | 73/76 (96%) |

## Open Stage 1 tasks

- 1.3 unit tests for select_fighters (referee rejection, colour dominance, size/pair)
- 1.4 promote tools/identity_audit.py into the package; fix the dead missing-ring warning
- 1.5 extend TEST_MATCHES beyond mo1/mo3/mo8; make config selectable
- 1.6 precision gate: Y/N/X audit on changed assignments

## Corrections log

- continuity_conflict fired 0 times in all configs. It requires cross-pairing
  IoU >= 0.3 for BOTH fighters, which almost never occurs. Useless as an audit
  sampler. Task 1.6 should oversample one_stale / both_stale frames instead.
- The 80%/96% coverage headline is withdrawn (see retraction above).
- Fixed RUF059 in src/kfe/app/zone.py (unused unpacked h).