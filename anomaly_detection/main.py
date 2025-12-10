"""
Main entry point for the Screw Anomaly Detection project.
Provides CLI interface for training, evaluation, and inference.
"""

import sys
import os
from pathlib import Path
import argparse

# Add the anomaly_detection directory to path
sys.path.insert(0, str(Path(__file__).parent))


def train(args):
    """Run model training."""
    print("\n" + "=" * 60)
    print("  SCREW ANOMALY DETECTION - TRAINING")
    print("=" * 60 + "\n")
    
    from simple_detector import train_and_save
    model_path = train_and_save()
    
    print(f"\nModel saved at: {model_path}")
    return model_path


def evaluate(args):
    """Run model evaluation."""
    print("\n" + "=" * 60)
    print("  SCREW ANOMALY DETECTION - EVALUATION")
    print("=" * 60 + "\n")
    
    from simple_detector import SimpleAnomalyDetector, ScrewDataset
    from tqdm import tqdm
    
    # Load model
    model_path = Path(__file__).parent / "saved_models" / "simple_anomaly_detector.pkl"
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first: python main.py train")
        return None
    
    detector = SimpleAnomalyDetector()
    detector.load(str(model_path))
    
    # Load test data
    data_path = Path(__file__).parent.parent / "Data" / "screw"
    test_dataset = ScrewDataset(data_path, split="test")
    
    print(f"Test samples: {len(test_dataset)}")
    
    # Evaluate
    correct = 0
    total = 0
    results_by_category = {}
    
    for img_path, label, is_anomaly in tqdm(test_dataset.samples, desc="Evaluating"):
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
    
    print(f"\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"\nOverall Accuracy: {accuracy:.4f} ({correct}/{total})")
    
    print("\nPer-category accuracy:")
    for cat, data in results_by_category.items():
        cat_acc = data["correct"] / data["total"]
        status = "Normal" if cat == "good" else "Anomaly"
        print(f"  {cat:20s} ({status:7s}): {cat_acc:.4f} ({data['correct']}/{data['total']})")
    
    return {"accuracy": accuracy, "by_category": results_by_category}


def predict(args):
    """Run prediction on a single image."""
    print("\n" + "=" * 60)
    print("  SCREW ANOMALY DETECTION - PREDICTION")
    print("=" * 60 + "\n")
    
    from simple_detector import SimpleAnomalyDetector
    
    # Validate image path
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Error: Image not found at {image_path}")
        return None
    
    # Load model
    model_path = Path(__file__).parent / "saved_models" / "simple_anomaly_detector.pkl"
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first: python main.py train")
        return None
    
    detector = SimpleAnomalyDetector()
    detector.load(str(model_path))
    
    # Set threshold if provided
    if args.threshold:
        detector.threshold = args.threshold
    
    # Run prediction
    result = detector.predict(str(image_path))
    
    # Display result
    print(f"\nImage: {image_path.name}")
    print(f"Prediction: {result['prediction'].upper()}")
    print(f"Anomaly Score: {result['anomaly_score']:.4f}")
    print(f"Threshold: {result['threshold']:.4f}")
    
    if result['is_anomaly']:
        print("\n[!] ANOMALY DETECTED - This screw may be defective!")
    else:
        print("\n[OK] NORMAL - This screw appears to be good.")
    
    return result


def run_app(args):
    """Run the Streamlit web application."""
    print("\n" + "=" * 60)
    print("  SCREW ANOMALY DETECTION - WEB APP")
    print("=" * 60 + "\n")
    
    app_path = Path(__file__).parent / "views" / "streamlit_app.py"
    
    print(f"Starting Streamlit app...")
    print(f"App file: {app_path}")
    print(f"\nOpen your browser at: http://localhost:8501")
    print("\nPress Ctrl+C to stop the server.\n")
    
    os.system(f"streamlit run {app_path} --server.headless true")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Screw Anomaly Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py train                    # Train the model
  python main.py evaluate                 # Evaluate on test set  
  python main.py predict image.png        # Predict single image
  python main.py app                      # Run web interface
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train the anomaly detection model")
    
    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate the trained model")
    
    # Predict command
    predict_parser = subparsers.add_parser("predict", help="Predict anomaly for an image")
    predict_parser.add_argument("image", type=str, help="Path to the image")
    predict_parser.add_argument("--threshold", type=float, default=None, help="Anomaly threshold (0-1)")
    
    # App command
    app_parser = subparsers.add_parser("app", help="Run the Streamlit web application")
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    if args.command == "train":
        train(args)
    elif args.command == "evaluate":
        evaluate(args)
    elif args.command == "predict":
        predict(args)
    elif args.command == "app":
        run_app(args)


if __name__ == "__main__":
    main()
