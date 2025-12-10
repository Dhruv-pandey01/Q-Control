"""Quick test of the improved detector."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from improved_detector import ImprovedAnomalyDetector

def main():
    model_path = Path(__file__).parent / "saved_models" / "improved_anomaly_detector.pkl"
    detector = ImprovedAnomalyDetector(backbone="resnet50")
    detector.load(str(model_path))
    
    print("\n" + "="*60)
    print("EXTERNAL IMAGES (from Data folder):")
    print("="*60)
    
    data_dir = Path(__file__).parent.parent / "Data"
    for img in sorted(data_dir.glob("*.jpg")):
        result = detector.predict(str(img))
        pred = result["prediction"].upper()
        score = result["raw_score"]
        threshold = result["threshold"]
        print(f"  {img.name[:40]:40s}: {pred:6s} (score: {score:.2f}, threshold: {threshold:.2f})")
    
    print("\n" + "="*60)
    print("MVTEC GOOD IMAGES:")
    print("="*60)
    
    good_dir = data_dir / "screw" / "test" / "good"
    for img in list(good_dir.glob("*.png"))[:5]:
        result = detector.predict(str(img))
        pred = result["prediction"].upper()
        score = result["raw_score"]
        print(f"  {img.name}: {pred:6s} (score: {score:.2f})")
    
    print("\n" + "="*60)
    print("MVTEC ANOMALY IMAGES (scratch_head):")
    print("="*60)
    
    anomaly_dir = data_dir / "screw" / "test" / "scratch_head"
    for img in list(anomaly_dir.glob("*.png"))[:5]:
        result = detector.predict(str(img))
        pred = result["prediction"].upper()
        score = result["raw_score"]
        print(f"  {img.name}: {pred:6s} (score: {score:.2f})")
    
    print("\nThreshold:", detector.raw_threshold)

if __name__ == "__main__":
    main()
