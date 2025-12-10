"""
Test the improved detector with all images.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from improved_detector import ImprovedAnomalyDetector, AugmentedScrewDataset
from tqdm import tqdm

def main():
    print("\n" + "=" * 70)
    print("  IMPROVED DETECTOR TESTING")
    print("=" * 70)
    
    # Load model
    model_path = Path(__file__).parent / "saved_models" / "improved_anomaly_detector.pkl"
    detector = ImprovedAnomalyDetector(backbone="resnet50")
    detector.load(str(model_path))
    
    # Test on MVTec test set
    print("\n1. Testing on MVTec test set:")
    data_path = Path(__file__).parent.parent / "Data" / "screw"
    test_dataset = AugmentedScrewDataset(data_path, split="test", augment=False)
    
    correct = 0
    total = 0
    results_by_category = {}
    
    for img_path, label, is_anomaly in tqdm(test_dataset.samples, desc="Testing"):
        result = detector.predict(str(img_path))
        pred_is_anomaly = result["is_anomaly"]
        
        if pred_is_anomaly == is_anomaly:
            correct += 1
        total += 1
        
        if label not in results_by_category:
            results_by_category[label] = {"correct": 0, "total": 0}
        results_by_category[label]["total"] += 1
        if pred_is_anomaly == is_anomaly:
            results_by_category[label]["correct"] += 1
    
    accuracy = correct / total
    print(f"\n   Overall Accuracy: {accuracy:.4f} ({correct}/{total})")
    
    print("\n   Per-category accuracy:")
    for cat, data in results_by_category.items():
        cat_acc = data["correct"] / data["total"]
        status = "Normal" if cat == "good" else "Anomaly"
        print(f"     {cat:20s} ({status:7s}): {cat_acc:.4f} ({data['correct']}/{data['total']})")
    
    # Test on external images
    print("\n" + "=" * 70)
    print("2. Testing on EXTERNAL images (from Data folder):")
    print("=" * 70)
    
    data_dir = Path(__file__).parent.parent / "Data"
    external_count = 0
    
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]:
        for img_path in sorted(data_dir.glob(ext)):
            result = detector.predict(str(img_path))
            status = "DEFECT" if result["is_anomaly"] else "GOOD"
            print(f"\n   Image: {img_path.name}")
            print(f"   Result: {status}")
            print(f"   Raw Score: {result['raw_score']:.4f}")
            print(f"   Threshold: {result['threshold']:.4f}")
            print(f"   Normalized Score: {result['anomaly_score']:.4f}")
            external_count += 1
    
    if external_count == 0:
        print("   No external images found in Data folder.")
    
    # Test on some MVTec images for comparison
    print("\n" + "=" * 70)
    print("3. Sample predictions from MVTec dataset:")
    print("=" * 70)
    
    # Test a few good images
    good_path = data_path / "test" / "good"
    print("\n   GOOD test samples:")
    for img_path in list(good_path.glob("*.png"))[:3]:
        result = detector.predict(str(img_path))
        status = "DEFECT" if result["is_anomaly"] else "GOOD"
        print(f"     {img_path.name}: {status} (score: {result['raw_score']:.4f})")
    
    # Test a few anomaly images
    scratch_path = data_path / "test" / "scratch_head"
    print("\n   SCRATCH_HEAD test samples:")
    for img_path in list(scratch_path.glob("*.png"))[:3]:
        result = detector.predict(str(img_path))
        status = "DEFECT" if result["is_anomaly"] else "GOOD"
        print(f"     {img_path.name}: {status} (score: {result['raw_score']:.4f})")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
