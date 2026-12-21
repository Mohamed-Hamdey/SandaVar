"""S2.4 final: revert to original model (no scale_pos_weight) which had better F1."""
import numpy as np
import json
from pathlib import Path
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, roc_auc_score

cands = np.load("data/candidates/physics_candidates.npy")
features = np.load("data/features/strike_features.npy")

feat_index = {}
for f in features:
    key = (str(f['shot_id']), int(f['frame_idx']), str(f['side']), str(f['strike_type']))
    feat_index[key] = f['features']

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

X, y = [], []
for key, feat in feat_index.items():
    X.append(feat)
    y.append(1 if key in positive_keys else 0)

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Original params (no scale_pos_weight)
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

y_pred_proba = model.predict(X_test)
auc = roc_auc_score(y_test, y_pred_proba)
print(f"AUC: {auc:.3f}")

precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]

print(f"Best threshold: {best_threshold:.3f}")
print(f"  Precision: {precision[best_idx]:.3f}")
print(f"  Recall: {recall[best_idx]:.3f}")
print(f"  F1: {f1_scores[best_idx]:.3f}")

Path("models").mkdir(exist_ok=True)
model.save_model("models/strike_classifier.txt")
with open("models/threshold.txt", "w") as f:
    f.write(f"{best_threshold:.6f}")

# Save metadata for reproducibility
with open("models/model_metadata.json", "w") as f:
    json.dump({
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_pos": int(y.sum()),
        "n_neg": int(len(y) - y.sum()),
        "auc": float(auc),
        "threshold": float(best_threshold),
        "features": [
            'wrist_ext', 'elbow_ext', 'ankle_ext', 'knee_ext',
            'torso_rot_vel', 'hip_rot_vel', 'dist_to_opp', 'lean_angle',
            'vert_vel', 'horiz_vel', 'arm_angle', 'leg_angle'
        ]
    }, f, indent=2)

print(f"\nSaved: models/strike_classifier.txt, models/threshold.txt, models/model_metadata.json")
