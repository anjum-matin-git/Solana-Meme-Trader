#!/usr/bin/env python3
"""
Solana Meme Trader - ML Predictor

Takes a 98-feature vector via stdin and returns calibrated predictions.
Applies the same preprocessing pipeline as training:
  1. Log-transform skewed features (volume, mcap, prices)
  2. Clip extreme values (price changes, ratios)
  3. RobustScaler normalization (using fitted scaler from training)
  4. Post-scale clipping to [-10, 10]
  5. Predict probabilities with 4 calibrated XGBoost models
  6. Compute composite score (0-100) and grade (A-F)

Usage:
  echo '{"features": [...98 floats...]}' | python3 predictor.py

Output (JSON):
  {"p2x": 0.73, "p5x": 0.41, "p10x": 0.18, "pRug": 0.12,
   "score": 67.3, "grade": "B"}
"""

import json
import sys
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import joblib
from pathlib import Path

# Load models and config - relative to project root
# __file__ = src/ml/inference/predictor.py → 4 levels up to project root
project_root = Path(__file__).parent.parent.parent.parent
models_dir = project_root / 'data' / 'models'

# Load 98-feature models
models = {
    'p2x': joblib.load(models_dir / 'p2x_xgboost.pkl'),
    'p5x': joblib.load(models_dir / 'p5x_xgboost.pkl'),
    'p10x': joblib.load(models_dir / 'p10x_xgboost.pkl'),
    'pRug': joblib.load(models_dir / 'pRug_xgboost.pkl')
}
scaler = joblib.load(models_dir / 'scaler.pkl')
expected_features = 98

# Load preprocessing config
config_path = models_dir / 'preprocess_config.json'
if config_path.exists():
    with open(config_path) as f:
        config = json.load(f)
else:
    config = None

# Read input
input_data = json.load(sys.stdin)
features = input_data['features']

# Validate
if len(features) != expected_features:
    print(json.dumps({"error": f"Expected {expected_features} features, got {len(features)}"}))
    sys.exit(1)

# Convert to array
X = np.array([features], dtype=np.float64)

# Apply same preprocessing as training
if config:
    # Log-transform
    for idx in config['log_features']:
        X[0, idx] = np.log1p(np.abs(X[0, idx]))

    # Clip price changes
    clip_lo, clip_hi = config['clip_range']
    for idx in config['clip_features']:
        X[0, idx] = np.clip(X[0, idx], clip_lo, clip_hi)

    # Clip ratios
    ratio_lo, ratio_hi = config['ratio_range']
    for idx in config['ratio_features']:
        X[0, idx] = np.clip(X[0, idx], ratio_lo, ratio_hi)

    # Clip rugcheck raw score
    X[0, 23] = np.clip(X[0, 23], 0, 100000)

# Normalize with fitted scaler
X_scaled = scaler.transform(X)

# Clip post-scale
if config:
    ps_lo, ps_hi = config['post_scale_clip']
    X_scaled = np.clip(X_scaled, ps_lo, ps_hi)

# Predict probabilities
predictions = {}
for name, model in models.items():
    prob = float(model.predict_proba(X_scaled)[0][1])
    predictions[name] = prob

# Calculate score (0-100) using probability-weighted scoring
# Each probability is 0-1, so raw score is in [-35, 65] range
raw = (
    predictions['p2x'] * 30 +
    predictions['p5x'] * 20 +
    predictions['p10x'] * 15 -
    predictions['pRug'] * 40
)
# Map from [-40, 65] range to [0, 100]
score = max(0, min(100, (raw + 40) / 1.05))

# Grade based on score
if score >= 80:
    grade = 'A'
elif score >= 65:
    grade = 'B'
elif score >= 50:
    grade = 'C'
elif score >= 35:
    grade = 'D'
else:
    grade = 'F'

predictions['score'] = score
predictions['grade'] = grade

# Output JSON
print(json.dumps(predictions))
