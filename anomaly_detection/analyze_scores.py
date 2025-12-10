"""Quick analysis of score distributions."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from simple_detector import SimpleAnomalyDetector, ScrewDataset
from torch.utils.data import DataLoader
import numpy as np

# Load model
model_path = Path(__file__).parent / "saved_models" / "simple_anomaly_detector.pkl"
detector = SimpleAnomalyDetector()
detector.load(str(model_path))

print(f"\nThreshold: {detector.raw_threshold:.4f}")

# Analyze test scores
data_path = Path(__file__).parent.parent / "Data" / "screw"
test_dataset = ScrewDataset(data_path, split="test")

good_scores = []
bad_scores = []

for img_path, label, is_anomaly in test_dataset.samples:
    result = detector.predict(str(img_path))
    if label == "good":
        good_scores.append(result["raw_score"])
    else:
        bad_scores.append(result["raw_score"])

good_scores = np.array(good_scores)
bad_scores = np.array(bad_scores)

print(f"\nGood samples ({len(good_scores)}):")
print(f"  Min: {good_scores.min():.4f}")
print(f"  Max: {good_scores.max():.4f}")
print(f"  Mean: {good_scores.mean():.4f}")
print(f"  Std: {good_scores.std():.4f}")

print(f"\nBad samples ({len(bad_scores)}):")
print(f"  Min: {bad_scores.min():.4f}")
print(f"  Max: {bad_scores.max():.4f}")
print(f"  Mean: {bad_scores.mean():.4f}")
print(f"  Std: {bad_scores.std():.4f}")

print(f"\nOverlap analysis:")
print(f"  # Good above threshold: {np.sum(good_scores > detector.raw_threshold)}")
print(f"  # Bad below threshold: {np.sum(bad_scores <= detector.raw_threshold)}")

# Suggest optimal threshold
optimal_threshold = (good_scores.max() + bad_scores.min()) / 2
print(f"\nSuggested threshold: {optimal_threshold:.4f}")
