#!/usr/bin/env python3
"""
Solana Meme Trader - Feature Normalizer (Python)

Professional feature normalization using scikit-learn
Supports multiple scaling strategies based on feature schema:
- Log scale: for skewed distributions (volume, prices, counts)
- Z-score (StandardScaler): for symmetric distributions
- Min-Max: for bounded features (percentages, scores)
- None: for binary features and reserved slots
"""

import json
import numpy as np
import pickle
from pathlib import Path
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureNormalizer(BaseEstimator, TransformerMixin):
    """
    Multi-strategy feature normalizer based on feature schema
    """

    def __init__(self, schema_path='ml/feature_schema.json'):
        self.schema_path = schema_path
        self.schema = None
        self.scalers = {}
        self.feature_indices = {}
        self.fitted = False

    def _load_schema(self):
        """Load feature schema from JS file"""
        # Since we have a JS file, we'll create a simplified Python version
        # Or parse the JS file (but for now, let's define it directly)
        self.schema = {
            'totalFeatures': 98,
            'version': '4.1.0',
            'byScale': {
                'log': list(range(0, 3)) + list(range(5, 7)) + [8, 9, 10, 12, 15, 16, 17, 18, 19, 26, 28, 39, 40, 41, 42, 44, 45, 54, 55, 58, 59, 64, 93, 94],  # Added Twitter mentions (93) and engagement (94) as log
                'zscore': [3, 4, 7, 11, 20, 21, 22, 23, 24, 25, 32, 33, 34, 50, 56, 60, 61, 62, 95, 96, 97],  # Added Twitter velocity (95), dev_launches (96), dev_success (97) as zscore
                'minmax': [27, 29, 30, 31, 35, 36, 37, 49, 57, 63, 65, 66, 69],
                'none': list(range(13, 15)) + [38, 43, 46, 47, 48, 51, 52, 53, 67, 68, 70, 71] + list(range(72, 93))
            }
        }

        # Group features by scaling type
        self.feature_indices = {
            'log': self.schema['byScale']['log'],
            'zscore': self.schema['byScale']['zscore'],
            'minmax': self.schema['byScale']['minmax'],
            'none': self.schema['byScale']['none']
        }

    def fit(self, X, y=None):
        """
        Fit normalizers on training data

        Parameters:
        -----------
        X : array-like, shape (n_samples, 98)
            Training feature vectors

        Returns:
        --------
        self
        """
        print(f"\n📊 Fitting feature normalizer on {len(X)} samples...")

        if self.schema is None:
            self._load_schema()

        X = np.array(X)
        if X.shape[1] != self.schema['totalFeatures']:
            raise ValueError(f"Expected {self.schema['totalFeatures']} features, got {X.shape[1]}")

        # Fit log scaler (custom - log transform)
        if self.feature_indices['log']:
            print(f"   Fitting log scaler for {len(self.feature_indices['log'])} features...")
            # Log scale doesn't need fitting, we'll apply log(|x| + 1) * sign(x)
            self.scalers['log'] = 'log_transform'

        # Fit z-score scaler (StandardScaler)
        if self.feature_indices['zscore']:
            print(f"   Fitting z-score scaler for {len(self.feature_indices['zscore'])} features...")
            X_zscore = X[:, self.feature_indices['zscore']]
            self.scalers['zscore'] = StandardScaler()
            self.scalers['zscore'].fit(X_zscore)

        # Fit min-max scaler
        if self.feature_indices['minmax']:
            print(f"   Fitting min-max scaler for {len(self.feature_indices['minmax'])} features...")
            X_minmax = X[:, self.feature_indices['minmax']]
            self.scalers['minmax'] = MinMaxScaler()
            self.scalers['minmax'].fit(X_minmax)

        # No scaling for 'none' features
        self.scalers['none'] = 'no_transform'

        self.fitted = True
        print("✅ Feature normalizer fitted successfully")
        self._print_stats(X)

        return self

    def transform(self, X):
        """
        Transform features using fitted scalers

        Parameters:
        -----------
        X : array-like, shape (n_samples, 98)
            Feature vectors to normalize

        Returns:
        --------
        X_normalized : ndarray, shape (n_samples, 98)
            Normalized feature vectors
        """
        if not self.fitted:
            raise ValueError("Normalizer must be fitted before transforming")

        X = np.array(X)
        if X.shape[1] != self.schema['totalFeatures']:
            raise ValueError(f"Expected {self.schema['totalFeatures']} features, got {X.shape[1]}")

        X_normalized = X.copy()

        # Apply log transform
        if self.feature_indices['log']:
            log_indices = self.feature_indices['log']
            X_log = X[:, log_indices]
            # Log transform: log(|x| + 1) * sign(x)
            X_normalized[:, log_indices] = np.log(np.abs(X_log) + 1) * np.sign(X_log)

        # Apply z-score normalization
        if self.feature_indices['zscore']:
            zscore_indices = self.feature_indices['zscore']
            X_zscore = X[:, zscore_indices]
            X_normalized[:, zscore_indices] = self.scalers['zscore'].transform(X_zscore)

        # Apply min-max normalization
        if self.feature_indices['minmax']:
            minmax_indices = self.feature_indices['minmax']
            X_minmax = X[:, minmax_indices]
            X_normalized[:, minmax_indices] = self.scalers['minmax'].transform(X_minmax)

        # 'none' features remain unchanged

        return X_normalized

    def fit_transform(self, X, y=None):
        """Fit and transform in one step"""
        return self.fit(X, y).transform(X)

    def inverse_transform(self, X_normalized):
        """
        Reverse normalization (denormalize)

        Parameters:
        -----------
        X_normalized : array-like, shape (n_samples, 98)
            Normalized feature vectors

        Returns:
        --------
        X_original : ndarray, shape (n_samples, 98)
            Original-scale feature vectors
        """
        if not self.fitted:
            raise ValueError("Normalizer must be fitted before inverse transforming")

        X_normalized = np.array(X_normalized)
        X_original = X_normalized.copy()

        # Reverse log transform
        if self.feature_indices['log']:
            log_indices = self.feature_indices['log']
            X_log = X_normalized[:, log_indices]
            # Reverse: exp(|x|) - 1, preserving sign
            X_original[:, log_indices] = (np.exp(np.abs(X_log)) - 1) * np.sign(X_log)

        # Reverse z-score normalization
        if self.feature_indices['zscore']:
            zscore_indices = self.feature_indices['zscore']
            X_zscore = X_normalized[:, zscore_indices]
            X_original[:, zscore_indices] = self.scalers['zscore'].inverse_transform(X_zscore)

        # Reverse min-max normalization
        if self.feature_indices['minmax']:
            minmax_indices = self.feature_indices['minmax']
            X_minmax = X_normalized[:, minmax_indices]
            X_original[:, minmax_indices] = self.scalers['minmax'].inverse_transform(X_minmax)

        return X_original

    def save(self, filepath):
        """
        Save normalizer to file

        Parameters:
        -----------
        filepath : str
            Path to save normalizer
        """
        if not self.fitted:
            raise ValueError("Cannot save unfitted normalizer")

        save_data = {
            'version': self.schema['version'],
            'totalFeatures': self.schema['totalFeatures'],
            'scalers': self.scalers,
            'feature_indices': self.feature_indices,
            'fitted': self.fitted
        }

        with open(filepath, 'wb') as f:
            pickle.dump(save_data, f)

        print(f"\n💾 Normalizer saved to: {filepath}")

    def load(self, filepath):
        """
        Load normalizer from file

        Parameters:
        -----------
        filepath : str
            Path to load normalizer from

        Returns:
        --------
        self
        """
        with open(filepath, 'rb') as f:
            save_data = pickle.load(f)

        self.schema = {
            'version': save_data['version'],
            'totalFeatures': save_data['totalFeatures'],
            'byScale': {}  # Not needed after loading
        }
        self.scalers = save_data['scalers']
        self.feature_indices = save_data['feature_indices']
        self.fitted = save_data['fitted']

        print(f"\n✅ Normalizer loaded from: {filepath}")
        print(f"   Features: {self.schema['totalFeatures']}")
        print(f"   Version: {self.schema['version']}")

        return self

    def _print_stats(self, X):
        """Print normalization statistics"""
        print("\n📊 Normalization Statistics:")
        print("─" * 80)

        # Z-score stats
        if 'zscore' in self.scalers and self.scalers['zscore'] != 'no_transform':
            scaler = self.scalers['zscore']
            print(f"Z-Score Features ({len(self.feature_indices['zscore'])}):")
            print(f"   Sample means: {scaler.mean_[:5]} ...")
            print(f"   Sample stds:  {scaler.scale_[:5]} ...")

        # Min-Max stats
        if 'minmax' in self.scalers and self.scalers['minmax'] != 'no_transform':
            scaler = self.scalers['minmax']
            print(f"\nMin-Max Features ({len(self.feature_indices['minmax'])}):")
            print(f"   Data mins: {scaler.data_min_[:5]} ...")
            print(f"   Data maxs: {scaler.data_max_[:5]} ...")

        print("─" * 80)


def load_training_data(filepath):
    """
    Load training data from JSON file

    Parameters:
    -----------
    filepath : str
        Path to training data file

    Returns:
    --------
    X : ndarray
        Feature vectors
    y : dict
        Labels (p2x, p5x, p10x, pRug)
    metadata : list
        Sample metadata
    """
    print(f"\n📂 Loading training data from: {filepath}")

    with open(filepath, 'r') as f:
        data = json.load(f)

    # Handle different data formats
    if isinstance(data, dict):
        if 'samples' in data:
            samples = data['samples']
        elif 'results' in data:
            samples = data['results']
        else:
            raise ValueError("Unknown data format")
    else:
        samples = data

    print(f"   Found {len(samples)} samples")

    # Extract features and labels
    X = []
    y = {'p2x': [], 'p5x': [], 'p10x': [], 'pRug': []}
    metadata = []

    for sample in samples:
        # Get feature vector
        features = sample.get('featureVector') or sample.get('features')
        if features is None or len(features) != 98:
            continue

        # Get labels
        label = sample.get('label', {})

        X.append(features)
        y['p2x'].append(1 if label.get('p2x') else 0)
        y['p5x'].append(1 if label.get('p5x') else 0)
        y['p10x'].append(1 if label.get('p10x') else 0)
        y['pRug'].append(1 if label.get('pRug') else 0)

        metadata.append({
            'mint': sample.get('mint'),
            'ticker': sample.get('ticker'),
            'chain': sample.get('chain')
        })

    X = np.array(X)
    for key in y:
        y[key] = np.array(y[key])

    print(f"✅ Loaded {len(X)} valid samples with 98 features")
    print(f"   Class distribution:")
    print(f"      p2x:  {y['p2x'].sum()} positive ({y['p2x'].mean()*100:.1f}%)")
    print(f"      p5x:  {y['p5x'].sum()} positive ({y['p5x'].mean()*100:.1f}%)")
    print(f"      p10x: {y['p10x'].sum()} positive ({y['p10x'].mean()*100:.1f}%)")
    print(f"      pRug: {y['pRug'].sum()} positive ({y['pRug'].mean()*100:.1f}%)")

    return X, y, metadata


# Example usage
if __name__ == '__main__':
    print("Feature Normalizer - Example Usage")
    print("=" * 80)

    # Create normalizer
    normalizer = FeatureNormalizer()

    # Mock data for testing
    np.random.seed(42)
    X_train = np.random.randn(100, 98) * 50 + 100
    X_test = np.random.randn(20, 98) * 50 + 100

    # Fit on training data
    normalizer.fit(X_train)

    # Transform
    X_train_normalized = normalizer.transform(X_train)
    X_test_normalized = normalizer.transform(X_test)

    print(f"\n📝 Example Transformation:")
    print(f"Original features (first 5):  {X_train[0, :5]}")
    print(f"Normalized features (first 5): {X_train_normalized[0, :5]}")

    # Save normalizer
    save_path = Path(__file__).parent / 'models' / 'normalizer.pkl'
    save_path.parent.mkdir(exist_ok=True)
    normalizer.save(str(save_path))

    # Test loading
    normalizer2 = FeatureNormalizer()
    normalizer2.load(str(save_path))

    # Verify
    X_test_normalized2 = normalizer2.transform(X_test)
    assert np.allclose(X_test_normalized, X_test_normalized2), "Normalization mismatch after loading!"

    print("\n✅ Example complete! Normalizer works correctly.")
