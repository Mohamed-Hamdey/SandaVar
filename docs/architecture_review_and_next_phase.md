
KungfuEyes Architecture Review & Next Phase Plan

Date: December 22, 2026
Author: Tech Lead
Status: Post-S4 review; planning S5+

1. Current Architecture Assessment


1.1 Strengths

1. Layered architecture enforced: import-linter prevents upward dependencies; core remains pure.
2. Core contracts frozen: Track, Event, Candidate, and Ontology are stable and well-typed.
3. Canonical ontology hash: Prevents silent data/model mismatches.
4. Perception cache complete: 184 tracks with metadata and 3 calibrated matches.
5. Rules engine operational: IWUF scoring works correctly.
6. End-to-end pipeline working: Video-to-score flow demonstrated.

1.2 Weaknesses

1. Legacy modules not refactored: pose/, io/, ingest/, scene/, features/, scoring/, ui/, and report/ still use legacy patterns.
2. Zone prediction missing: All events default to hardcoded zone='torso', preventing 2-point head kicks.
3. Low model recall: A recall of 0.136 means most true strikes are missed.
4. Incomplete ontology coverage: Only punch_landed and kick_landed are detected (no takedowns, ring-outs, or falls).
5. Incomplete ring calibration: 6 of 9 matches remain uncalibrated, blocking spatial and ring-out metrics.
6. No sequence modeling: Features rely on single-frame and windowed statistics rather than temporal models (1D-CNN, LSTM).

1.3 Technical Debt

1. Legacy Candidate schema mismatch: Legacy modules reference shot_id, match_id, t_peak, t_contact, limb, and technique instead of video_id, t, frame, cls, and zone.
2. Hardcoded zones: zone='torso' is hardcoded in the demo script instead of being predicted or read from labels.
3. Missing zone classifier: Requires either a multi-task head or a dedicated zone classification model.
4. Missing takedown and ring-out detectors: Neither physics-based nor ML-based detection is implemented.
5. Missing HUD overlay: Video score rendering is currently deferred.

2. Gap Analysis


2.1 Data Gaps


Gap    Impact    Priority    Effort
Only 108 positive samples
    Low recall (0.136)    High    High (requires additional labeling)
6/9 matches uncalibrated
    No ring coordinates    Medium    Medium (manual corner annotation)
Zone not predicted
    No 2-point head kicks    High    Medium (multi-task model)
Takedowns/ring-outs undetected
    Incomplete ontology    Medium    High (new features/models)


2.2 Model Gaps


Gap    Impact    Priority    Effort
Single-frame/windowed features
    Misses temporal dynamics    Medium    Medium (sequence models)
No multi-task learning
    Separate models per task    Medium    High (architecture update)
Low recall (0.136)
    Misses majority of strikes    High    High (more data and feature engineering)
No uncertainty estimation
    Cannot flag low-confidence events    Low    Medium (calibration/Bayesian methods)


2.3 Product Gaps


Gap    Impact    Priority    Effort
No HUD overlay
    Limits visual product demos    High (Deferred)    Medium (OpenCV rendering)
No real-time inference
    Batch processing only    Medium    High (pipeline optimization)
No match replay
    Cannot review frame-level scoring    Medium    Medium (video rendering)
No judge UI
    No interactive review system    Low    High (frontend development)


3. Next Phase Roadmap


3.1 Stage S5: Zone Prediction (Priority: High)

Goal: Classify target zones (head, torso, thigh) to enable 2-point head kicks.
Approach:
1. Option A — Multi-task model: Extend LightGBM to jointly predict (strike_type, zone).
    • Pros: Single model with shared feature representations.
    • Cons: More complex training pipeline; requires aligned zone labels.
2. Option B — Separate zone classifier: Train a standalone classifier specifically for strike zones.
    • Pros: Simpler training; allows zone-specific feature sets.
    • Cons: Two models to maintain and potential error propagation.
Recommendation: Proceed with Option A (multi-task) once zone labels are verified.
Dependencies:
• Audit data/candidates.json and legacy datasets to confirm whether zone annotations exist.
Deliverables:
• Trained zone prediction model
• Updated demo script supporting zone-aware IWUF scoring
• Gate report detailing zone classification accuracy
Timeline: 1–2 weeks

3.2 Stage S6: Takedown & Ring-Out Detection (Priority: Medium)

Goal: Expand ontology coverage to detect takedowns and ring-outs.
Approach:
1. Takedown detection: Physics-based heuristics (fighter proximity + rapid vertical velocity drop) or ML classification.
2. Ring-out detection: Spatial boundary checks against the calibrated ring polygon.
Dependencies:
• Ring calibration completed for all 9 matches (currently 3/9).
• Audit of legacy datasets for takedown and ring-out ground truth labels.
Deliverables:
• Takedown detector (physics or ML-based)
• Position-based ring-out detector
• Updated rules engine supporting takedown and ring-out points
• Gate report with precision/recall metrics
Timeline: 2–3 weeks

3.3 Stage S7: Sequence Modeling (Priority: Medium)

Goal: Improve strike recall by capturing temporal motion patterns.
Approach:
1. 1D-CNN on windowed features: Learn local temporal patterns efficiently.
2. LSTM on raw keypoints: Model long-range sequential dependencies.
3. Transformer on keypoints: Self-attention across temporal frames.
Recommendation: Start with 1D-CNN as the fastest, lowest-overhead baseline on limited data.
Dependencies:
• Expanded labeled dataset (beyond the current 108 positive samples).
• GPU compute access for training.
Deliverables:
• Trained sequence model (1D-CNN)
• Benchmark comparison against the LightGBM baseline
• Gate report demonstrating recall gains
Timeline: 2–3 weeks

3.4 Stage S8: HUD Overlay (Priority: High — Deferred to Final Phase)

Goal: Render live scores, keypoints, and detected events onto match video.
Approach:
1. OpenCV renderer: Overlay scores, strike zones, and pose keypoints frame-by-frame.
2. Match replay export: Generate annotated full-match review videos.
Dependencies:
• Verified scoring accuracy from S5 and S6.
Deliverables:
• OpenCV HUD rendering module
• Annotated demo match video
• Gate report on rendering FPS and visual clarity
Timeline: 1–2 weeks
Note: Deferred until after core modeling milestones (S5–S7, S9) are complete.

3.5 Stage S9: Judge Model Training (Priority: Medium)

Goal: Replace physics-based candidate generation with a learned end-to-end judge model.
Approach:
1. Learned candidate proposal: Replace rigid physics thresholds with a learned event detector.
2. Full judge pipeline: Video -> Pose -> Sequence Features -> Judge Model -> Events -> IWUF Scores.
Dependencies:
• Expanded labeled dataset (target 500+ positive samples).
• Temporal feature representations from S7.
Deliverables:
• End-to-end judge model
• Benchmark comparison against the physics-candidate baseline
• Gate report validating production readiness
Timeline: 3–4 weeks

3.6 Stage S10: Product Demo (Priority: High — Deferred to Final Phase)

Goal: Deliver an interactive end-to-end demonstration using real match footage.
Approach:
1. Match execution: Run the full pipeline on real competition footage.
2. Interactive playback: Support pause, rewind, and frame-level event inspection.
Dependencies:
• Completion of S5–S9, including the HUD overlay (S8).
Deliverables:
• Interactive demo script
• Recorded walkthrough video
• Stakeholder presentation deck
Timeline: 1–2 weeks

4. Recommended Execution Order


4.1 Immediate (Next 2 Weeks)

1. Execute S5 (Zone Prediction): Audit legacy labels for zone metadata and train the multi-task model.
2. Finish Ring Calibration: Complete manual corner annotations for the remaining 6 matches.

4.2 Short-Term (Months 1–2)

3. Execute S6 (Takedown & Ring-Out Detection): Implement spatial ring-out checks and takedown detection.
4. Execute S7 (Sequence Modeling): Train and evaluate the 1D-CNN model on windowed pose sequences.

4.3 Long-Term (Months 3–4)

5. Execute S9 (Judge Model Training): Train the learned candidate and scoring model on expanded data.
6. Execute S8 & S10 (HUD Overlay & Product Demo): Build the OpenCV overlay and final interactive demo.

5. Risk Assessment


5.1 High Risk

• Small positive sample size (108 strikes): Recall will remain bottlenecked without additional ground truth.
    • Mitigation: Prioritize active learning on high-uncertainty predictions, temporal data augmentation, and targeted labeling.
• Missing zone labels in legacy data: Could block supervised zone classification.
    • Mitigation: Use keypoint height heuristics (ankle/wrist relative to head/hip keypoints) for weak supervision if manual labels are absent.

5.2 Medium Risk

• Manual ring calibration overhead: Annotating 6 remaining matches manually is slow.
    • Mitigation: Use semi-automated corner detection or homography tracking where camera angles are static.
• Overfitting in deep sequence models: 1D-CNNs/LSTMs can overfit small tabular/pose datasets.
    • Mitigation: Apply dropout, weight decay, and keep architectures lightweight until sample count exceeds 500 positives.

5.3 Low Risk

• HUD rendering & demo assembly: OpenCV overlays and pipeline integration use well-established tooling.

6. Resource Requirements

• Data: Expand from 108 to 500+ positive strike samples; verify or add zone, takedown, and ring-out labels.
• Compute: Single GPU instance for S7 (1D-CNN) and S9 (Judge Model); ~1–2 GB local storage for cached poses, tracks, and features (currently ~900 MB).
• Estimated Duration: 10–16 weeks (~2.5–4 months) total across S5–S10.

7. Stage Gate Success Criteria


Stage    Target Metrics
S5: Zone Prediction
    Zone accuracy > 70%; 2-point head kicks active in scoring; F1 gain > +0.05
S6: Takedown & Ring-Out
    Takedown recall > 50%; ring-out recall > 80%; ontology coverage > 80%
S7: Sequence Modeling
    Recall > 0.236 (+0.10 over 0.136 baseline); AUC > 0.870 (+0.05 over 0.820 baseline)
S9: Judge Model
    AUC > 0.90; Recall > 0.50; F1 > 0.40
S8 & S10: HUD & Demo
    Rendering speed > 25 FPS; accurate real-time event display and playback controls


8. Conclusion

The core architecture and IWUF rules engine are functionally complete, providing a reliable foundation. Moving forward, closing the recall gap (0.136) and expanding ontology coverage beyond basic punches and kicks are the highest-leverage priorities.
Immediate Next Step: Begin Stage S5 (Zone Prediction) by auditing data/candidates.json for zone labels while completing ring calibration for the remaining 6 matches.
End of architecture review.
