"""S3.2: Train enhanced LightGBM with 20 features (12 static + 8 temporal)."""
import numpy as np
import json
from pathlib import Path
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, roc_auc_score

# 1. Load data
cands = np.load("data/candidates/physics_candidates.npy")
static_feats = np.load("data/features/strike_features.npy")
temporal_feats = np.load("data/features/temporal_features.npy")

print(f"Candidates: {len(cands)}")
print(f"Static features: {len(static_feats)}")
print(f"Temporal features: {len(temporal_feats)}")

# 2. Build feature dictionaries
static_dict = {}
for f in static_feats:
    key = (str(f['shot_id']), int(f['frame_idx']), str(f['side']), str(f['strike_type']))
    static_dict[key] = f['features']

temporal_dict = {}
for f in temporal_feats:
    key = (str(f['shot_id']), int(f['frame_idx']), str(f['side']), str(f['strike_type']))
    temporal_dict[key] = f['features']

# 3. Match legacy labels to build targets
with open("data/candidates.json") as f:
    legacy = json.load(f)

FRAME_TOLERANCE = 15
positive_keys = set()

for label in legacy:
    shot_id = label['shot_id']
    t_contact = label['t_contact']
    technique = label['technique']
    side = label['side']
    
    track_path = Path("data/tracks") / f"{shot_id}.npz"
    if not track_path.exists():
        continue
    
    with np.load(track_path) as z:
        fps = float(z['fps'])
    
    target_frame = int(t_contact * fps)
    
    for i, c in enumerate(cands):
        if str(c['shot_id']) == shot_id and str(c['side']) == side and str(c['strike_type']) == technique:
            dist = abs(int(c['frame_idx']) - target_frame)
            if dist <= FRAME_TOLERANCE:
                key = (str(c['shot_id']), int(c['frame_idx']), str(c['side']), str(c['strike_type']))
                positive_keys.add(key)
                break

# 4. Merge features and build X, y
X, y = [], []
for key, s_feat in static_dict.items():
    if key in temporal_dict:
        t_feat = temporal_dict[key]
        # Concatenate: 12 static + 8 temporal = 20 features
        combined = np.concatenate([s_feat, t_feat])
        X.append(combined)
        y.append(1 if key in positive_keys else 0)

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)

print(f"\nMerged samples: {len(X)} (pos={y.sum()}, neg={len(y)-y.sum()})")

# 5. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 6. Train LightGBM (identical params to baseline for fair comparison)
train_data = lgb.Dataset(X_train, label=y_train)
params = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'verbose': -1
}

model = lgb.train(params, train_data, num_boost_round=100)

# 7. Evaluate
y_pred_proba = model.predict(X_test)
auc = roc_auc_score(y_test, y_pred_proba)
print(f"\nAUC: {auc:.3f}")

precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]

print(f"Best threshold: {best_threshold:.3f}")
print(f"  Precision: {precision[best_idx]:.3f}")
print(f"  Recall: {recall[best_idx]:.3f}")
print(f"  F1: {f1_scores[best_idx]:.3f}")

# Confusion matrix
y_pred_optimal = (y_pred_proba > best_threshold).astype(int)
tp = ((y_pred_optimal == 1) & (y_test == 1)).sum()
fp = ((y_pred_optimal == 1) & (y_test == 0)).sum()
fn = ((y_pred_optimal == 0) & (y_test == 1)).sum()
tn = ((y_pred_optimal == 0) & (y_test == 0)).sum()

print(f"\nConfusion matrix:")
print(f"  TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}")

# 8. Save
Path("models").mkdir(exist_ok=True)
model.save_model("models/strike_classifier_v2.txt")
with open("models/threshold_v2.txt", "w") as f:
    f.write(f"{best_threshold:.6f}")

# Feature importance (20 features)
importance = model.feature_importance(importance_type='gain')
feature_names = [
    'wrist_ext', 'elbow_ext', 'ankle_ext', 'knee_ext',
    'torso_rot_vel', 'hip_rot_vel', 'dist_to_opp', 'lean_angle',
    'vert_vel', 'horiz_vel', 'arm_angle', 'leg_angle',
    'wrist_vel_peak', 'wrist_vel_accel', 'ankle_vel_peak', 'ankle_vel_accel',
    'torso_rot_peak', 'dist_delta', 'arm_angle_var', 'leg_angle_var'
]

print(f"\nTop 5 features (by gain):")
sorted_idx = np.argsort(importance)[::-1][:5]
for i in sorted_idx:
    print(f"  {feature_names[i]}: {importance[i]:.1f}")

print(f"\nSaved: models/strike_classifier_v2.txt, models/threshold_v2.txt")
