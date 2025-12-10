"""Full evaluation of improved detector."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from improved_detector import ImprovedAnomalyDetector, AugmentedScrewDataset
from tqdm import tqdm

def main():
    model_path = Path(__file__).parent / "saved_models" / "improved_anomaly_detector.pkl"
    detector = ImprovedAnomalyDetector(backbone="resnet50")
    detector.load(str(model_path))
    
    data_path = Path(__file__).parent.parent / "Data" / "screw"
    test_dataset = AugmentedScrewDataset(data_path, split="test", augment=False)
    
    correct = 0
    total = 0
    results_by_category = {}
    
    for img_path, label, is_anomaly in test_dataset.samples:
        result = detector.predict(str(img_path))
        pred_is_anomaly = result["is_anomaly"]
        
        if pred_is_anomaly == is_anomaly:
            correct += 1
        total += 1
        
        if label not in results_by_category:
            results_by_category[label] = {"correct": 0, "total": 0, "scores": []}
        results_by_category[label]["total"] += 1
        results_by_category[label]["scores"].append(result["raw_score"])
        if pred_is_anomaly == is_anomaly:
            results_by_category[label]["correct"] += 1
    
    accuracy = correct / total
    
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Overall Accuracy: {accuracy:.4f} ({correct}/{total})")
    print(f"Threshold: {detector.raw_threshold:.4f}")
    
    print("\nPer-category:")
    import numpy as np
    for cat in ["good", "manipulated_front", "scratch_head", "scratch_neck", "thread_side", "thread_top"]:
        if cat in results_by_category:
            data = results_by_category[cat]
            cat_acc = data["correct"] / data["total"]
            scores = np.array(data["scores"])
            status = "Normal" if cat == "good" else "Anomaly"
            print(f"  {cat:20s} ({status:7s}): {cat_acc:.4f} ({data['correct']:2d}/{data['total']:2d}) | scores: {scores.min():.2f} - {scores.max():.2f} (mean: {scores.mean():.2f})")

if __name__ == "__main__":
    main()
