#!/usr/bin/env python3
"""
Solana Meme Trader - Model Trainer

Trains 4 binary XGBoost classifiers on 98-feature token data:
  - p2x:  Probability of 2x gain within 6 hours
  - p5x:  Probability of 5x gain within 6 hours
  - p10x: Probability of 10x gain within 6 hours
  - pRug: Probability of rug pull (90%+ price drop)

Training Pipeline:
  1. Load verified training samples from data/training/training_data.json
  2. Feature engineering: log-transform, clipping, ratio normalization
  3. RobustScaler normalization (resistant to outlier tokens)
  4. XGBoost with conservative hyperparameters (max_depth=4, lr=0.05)
  5. Platt scaling calibration (CalibratedClassifierCV)
  6. 5-fold stratified cross-validation
  7. Save models + scaler + preprocessing config to data/models/

Output:
  data/models/p2x_xgboost.pkl   (calibrated model)
  data/models/p5x_xgboost.pkl
  data/models/p10x_xgboost.pkl
  data/models/pRug_xgboost.pkl
  data/models/scaler.pkl         (fitted RobustScaler)
  data/models/preprocess_config.json
"""

import json
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import RobustScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, brier_score_loss)
import xgboost as xgb
import joblib
from pathlib import Path

print("\n=== Solana Meme Trader - Model Training v2 ===\n")

# Load training data
data_file = Path(__file__).parent.parent.parent.parent / 'data' / 'training' / 'training_data.json'
with open(data_file, 'r') as f:
    data = json.load(f)

samples = data['samples']
print(f"Loaded {len(samples)} samples")

# Extract features and labels
X_raw = []
y_2x = []
y_5x = []
y_10x = []
y_rug = []

for sample in samples:
    fv = sample['featureVector']
    # Pad old 93-feature vectors to 98 (zeros for Twitter + dev history features)
    if len(fv) == 93:
        fv = fv + [0.0] * 5  # slots 93-97: twitter_mentions/engagement/velocity, dev_launches, dev_success
    elif len(fv) != 98:
        print(f"  Skipping sample {sample.get('mint', '?')} with {len(fv)} features")
        continue
    X_raw.append(fv)
    label = sample['label']
    y_2x.append(1 if label['p2x'] else 0)
    y_5x.append(1 if label['p5x'] else 0)
    y_10x.append(1 if label['p10x'] else 0)
    y_rug.append(1 if label['pRug'] else 0)

X_raw = np.array(X_raw, dtype=np.float64)
y_2x = np.array(y_2x)
y_5x = np.array(y_5x)
y_10x = np.array(y_10x)
y_rug = np.array(y_rug)

print(f"Feature matrix: {X_raw.shape}")
print(f"\nClass distribution:")
print(f"  2x winners: {y_2x.sum():4d} ({100*y_2x.mean():.1f}%)")
print(f"  5x winners: {y_5x.sum():4d} ({100*y_5x.mean():.1f}%)")
print(f"  10x winners: {y_10x.sum():4d} ({100*y_10x.mean():.1f}%)")
print(f"  Rugs:        {y_rug.sum():4d} ({100*y_rug.mean():.1f}%)")

# ============================================================
# FEATURE ENGINEERING: Clip extreme values, log-transform
# ============================================================
print(f"\nFeature preprocessing...")

X = X_raw.copy()

# Log-transform highly skewed features (volumes, mcap, fdv, liquidity, price)
LOG_FEATURES = [0, 1, 2, 15, 16, 17, 18, 19]  # volume_5m/1h/24h, mcap, fdv, liq, price_usd/native
for idx in LOG_FEATURES:
    X[:, idx] = np.log1p(np.abs(X[:, idx]))

# Clip price change percentages to [-500, 500] to prevent extreme outliers
CLIP_FEATURES = [20, 21, 22, 23, 25]  # price_change_5m/1h/24h, rugcheck_score, volatility
for idx in CLIP_FEATURES:
    X[:, idx] = np.clip(X[:, idx], -500, 500)

# Cap ratio features at reasonable bounds
RATIO_FEATURES = [3, 4, 7, 12, 33, 34]  # vol_ratio, vol_momentum, buy_sell_ratio, avg_buy, liq/mcap, vol/liq
for idx in RATIO_FEATURES:
    X[:, idx] = np.clip(X[:, idx], 0, 100)

# Normalize rugcheck score (already 0-1 in slot 24, raw in slot 23)
# Slot 23: clip raw score to [0, 100000]
X[:, 23] = np.clip(X[:, 23], 0, 100000)

# Remove constant features (all zeros) from influencing training
# But keep them in the feature vector for schema compatibility
constant_mask = X.std(axis=0) == 0
n_constant = constant_mask.sum()
print(f"  Constant features (all same value): {n_constant}")
print(f"  Active features: {98 - n_constant}")

# ============================================================
# NORMALIZE with RobustScaler (resistant to outliers)
# ============================================================
print(f"  Using RobustScaler (median/IQR based)...")
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)

# After scaling, clip any remaining extreme values
X_scaled = np.clip(X_scaled, -10, 10)

# ============================================================
# TRAIN MODELS
# ============================================================
models_dir = Path(__file__).parent.parent.parent.parent / 'data' / 'models'
models_dir.mkdir(parents=True, exist_ok=True)

results = {}

for name, y_target in [('p2x', y_2x), ('p5x', y_5x), ('p10x', y_10x), ('pRug', y_rug)]:
    print(f"\n--- Training {name} model ---")
    pos_count = y_target.sum()
    neg_count = len(y_target) - pos_count

    if pos_count < 5:
        print(f"  SKIP: Only {pos_count} positive samples (need >= 5)")
        # Save a dummy model that always predicts the majority class
        continue

    # Calculate class weight - be more aggressive for rare winners
    pos_weight = neg_count / pos_count if pos_count > 0 else 1
    # For p2x/p5x/p10x models, boost the weight to catch more winners
    if name in ['p2x', 'p5x', 'p10x']:
        pos_weight = min(pos_weight * 1.5, 20.0)  # 50% boost, cap at 20
    else:
        pos_weight = min(pos_weight, 10.0)  # Keep rug model conservative
    print(f"  Positive: {pos_count}, Negative: {neg_count}, scale_pos_weight: {pos_weight:.1f}")

    # Split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_target, test_size=0.2, random_state=42, stratify=y_target
    )

    # XGBoost with balanced hyperparameters - less conservative on winners
    base_model = xgb.XGBClassifier(
        max_depth=5,              # Increased from 4 - allow more complex patterns
        learning_rate=0.08,       # Increased from 0.05 - faster learning
        n_estimators=200,         # Increased from 150 - more trees
        min_child_weight=3,       # Decreased from 5 - allow splits on smaller groups (catch rare winners)
        subsample=0.8,            # Increased from 0.7 - use more data
        colsample_bytree=0.7,     # Increased from 0.6 - use more features
        reg_alpha=0.05,           # Reduced L1 - less aggressive regularization
        reg_lambda=0.5,           # Reduced L2 - less aggressive regularization
        random_state=42,
        scale_pos_weight=pos_weight,
        eval_metric='logloss'
    )

    # Train with early stopping
    base_model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )

    # Calibrate probabilities using Platt scaling
    # This ensures predicted probabilities match actual frequencies
    print(f"  Calibrating probabilities...")
    calibrated_model = CalibratedClassifierCV(base_model, cv=3, method='sigmoid')
    calibrated_model.fit(X_train, y_train)

    # Evaluate
    y_pred = calibrated_model.predict(X_test)
    y_proba = calibrated_model.predict_proba(X_test)[:, 1]
    accuracy = accuracy_score(y_test, y_pred)

    print(f"  Accuracy: {accuracy:.3f}")

    if len(np.unique(y_test)) > 1:
        auc = roc_auc_score(y_test, y_proba)
        brier = brier_score_loss(y_test, y_proba)
        print(f"  AUC-ROC: {auc:.3f}")
        print(f"  Brier Score: {brier:.3f} (lower=better calibrated)")

        # Check calibration: do predicted probabilities match reality?
        bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
        print(f"  Calibration check:")
        for i in range(len(bins)-1):
            mask = (y_proba >= bins[i]) & (y_proba < bins[i+1])
            if mask.sum() > 0:
                actual = y_test[mask].mean()
                predicted = y_proba[mask].mean()
                print(f"    Pred {bins[i]:.1f}-{bins[i+1]:.1f}: n={mask.sum():3d}, actual={actual:.2f}, predicted={predicted:.2f}")
    else:
        auc = 0
        brier = 1
        print(f"  (Only one class in test set)")

    print(classification_report(y_test, y_pred, zero_division=0, target_names=['Negative', 'Positive']))

    cm = confusion_matrix(y_test, y_pred)
    print(f"  Confusion Matrix:\n  {cm}")

    # Cross-validation score
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(base_model, X_scaled, y_target, cv=cv, scoring='accuracy')
    print(f"  5-fold CV: {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")

    # Feature importance (top 10)
    importances = base_model.feature_importances_
    top_idx = np.argsort(importances)[::-1][:10]
    print(f"  Top 10 features: {list(top_idx)} (importance: {[f'{importances[i]:.3f}' for i in top_idx]})")

    # Save calibrated model
    model_path = models_dir / f'{name}_xgboost.pkl'
    joblib.dump(calibrated_model, model_path)
    print(f"  Saved to {model_path}")

    results[name] = {'accuracy': accuracy, 'auc': auc, 'brier': brier}

# Save scaler
scaler_path = models_dir / 'scaler.pkl'
joblib.dump(scaler, scaler_path)
print(f"\nSaved scaler to {scaler_path}")

# Save preprocessing config so predict script applies same transforms
preprocess_config = {
    'log_features': LOG_FEATURES,
    'clip_features': CLIP_FEATURES,
    'clip_range': [-500, 500],
    'ratio_features': RATIO_FEATURES,
    'ratio_range': [0, 100],
    'post_scale_clip': [-10, 10],
    'scaler_type': 'RobustScaler'
}
config_path = models_dir / 'preprocess_config.json'
with open(config_path, 'w') as f:
    json.dump(preprocess_config, f, indent=2)
print(f"Saved preprocessing config to {config_path}")

print(f"\n=== Training Complete ===")
for name, r in results.items():
    print(f"  {name}: acc={r['accuracy']:.3f} auc={r['auc']:.3f} brier={r['brier']:.3f}")
