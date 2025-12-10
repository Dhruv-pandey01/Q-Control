"""Full evaluation with file output."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from improved_detector import ImprovedAnomalyDetector, AugmentedScrewDataset
import numpy as np

def main():
    model_path = Path(__file__).parent / "saved_models" / "improved_anomaly_detector.pkl"
    detector = ImprovedAnomalyDetector(backbone="resnet50")
    detector.load(str(model_path))
    
    data_path = Path(__file__).parent.parent / "Data" / "screw"
    test_dataset = AugmentedScrewDataset(data_path, split="test", augment=False)
    
    results_by_category = {}
    
    for img_path, label, is_anomaly in test_dataset.samples:
        result = detector.predict(str(img_path))
        pred_is_anomaly = result["is_anomaly"]
        
        if label not in results_by_category:
            results_by_category[label] = {"correct": 0, "total": 0, "scores": []}
        results_by_category[label]["total"] += 1
        results_by_category[label]["scores"].append(result["raw_score"])
        if pred_is_anomaly == is_anomaly:
            results_by_category[label]["correct"] += 1
    
    # Write to file
    with open(Path(__file__).parent / "eval_results.txt", "w") as f:
        f.write("="*70 + "\n")
        f.write("IMPROVED DETECTOR EVALUATION RESULTS\n")
        f.write("="*70 + "\n\n")
        f.write(f"Threshold: {detector.raw_threshold:.4f}\n\n")
        
        total_correct = sum(d["correct"] for d in results_by_category.values())
        total = sum(d["total"] for d in results_by_category.values())
        f.write(f"Overall Accuracy: {total_correct/total:.4f} ({total_correct}/{total})\n\n")
        
        f.write("Per-category results:\n")
        for cat in ["good", "manipulated_front", "scratch_head", "scratch_neck", "thread_side", "thread_top"]:
            if cat in results_by_category:
                data = results_by_category[cat]
                cat_acc = data["correct"] / data["total"]
                scores = np.array(data["scores"])
                status = "Normal" if cat == "good" else "Anomaly"
                f.write(f"  {cat:20s} ({status:7s}): {cat_acc:.4f} ({data['correct']:2d}/{data['total']:2d})\n")
                f.write(f"    Scores: min={scores.min():.2f}, max={scores.max():.2f}, mean={scores.mean():.2f}\n")
        
        # External images
        f.write("\n" + "="*70 + "\n")
        f.write("EXTERNAL IMAGES TEST\n")
        f.write("="*70 + "\n\n")
        
        data_dir = Path(__file__).parent.parent / "Data"
        for img in sorted(data_dir.glob("*.jpg")):
            result = detector.predict(str(img))
            pred = result["prediction"].upper()
            score = result["raw_score"]
            f.write(f"  {img.name}: {pred} (score: {score:.2f})\n")
    
    print("Results written to eval_results.txt")

if __name__ == "__main__":
    main()
