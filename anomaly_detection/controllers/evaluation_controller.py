"""
Evaluation controller for anomaly detection model.
Handles model evaluation and metrics computation.
"""

import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime
import json

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)

sys.path.append(str(Path(__file__).parent.parent))
from models import ScrewDataModule, AnomalyModelManager
from config import inference_config, data_config


class EvaluationController:
    """
    Controller for model evaluation operations.
    Computes metrics and generates evaluation reports.
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the evaluation controller.
        
        Args:
            model_path: Path to the trained model
        """
        self.data_module = ScrewDataModule()
        self.model_manager = AnomalyModelManager()
        self._results = None
        
        if model_path:
            self.model_manager.load_model(model_path)
    
    def load_model(self, model_path: Optional[str] = None) -> None:
        """Load a trained model."""
        self.model_manager.load_model(model_path)
    
    def evaluate(self, save_results: bool = True) -> Dict[str, Any]:
        """
        Evaluate the model on the test set.
        
        Args:
            save_results: Whether to save results to disk
            
        Returns:
            Evaluation results dictionary
        """
        print("=" * 50)
        print("ANOMALY DETECTION EVALUATION")
        print("=" * 50)
        
        start_time = datetime.now()
        
        # Get test dataset
        test_dataset = self.data_module.get_test_dataset()
        print(f"\nTest samples: {len(test_dataset)}")
        
        # Collect predictions
        predictions = []
        ground_truths = []
        scores = []
        category_results = {}
        
        for category in data_config.anomaly_categories:
            category_results[category] = {
                "total": 0,
                "correct": 0,
                "predictions": [],
                "ground_truths": [],
            }
        
        print("\nRunning predictions...")
        for i, sample in enumerate(test_dataset.samples):
            if (i + 1) % 20 == 0:
                print(f"  Processed {i + 1}/{len(test_dataset.samples)}")
            
            try:
                result = self.model_manager.predict_single(
                    str(sample.image_path),
                    return_visualization=False,
                )
                
                pred_is_anomaly = result["is_anomaly"]
                true_is_anomaly = sample.is_anomaly
                
                predictions.append(1 if pred_is_anomaly else 0)
                ground_truths.append(1 if true_is_anomaly else 0)
                scores.append(result["anomaly_score"])
                
                # Track by category
                category = sample.label
                category_results[category]["total"] += 1
                category_results[category]["predictions"].append(pred_is_anomaly)
                category_results[category]["ground_truths"].append(true_is_anomaly)
                if pred_is_anomaly == true_is_anomaly:
                    category_results[category]["correct"] += 1
                    
            except Exception as e:
                print(f"Error processing {sample.image_path}: {e}")
                continue
        
        # Compute metrics
        predictions = np.array(predictions)
        ground_truths = np.array(ground_truths)
        scores = np.array(scores)
        
        metrics = self._compute_metrics(predictions, ground_truths, scores)
        
        # Compute per-category metrics
        category_metrics = {}
        for category, data in category_results.items():
            if data["total"] > 0:
                accuracy = data["correct"] / data["total"]
                category_metrics[category] = {
                    "total": data["total"],
                    "correct": data["correct"],
                    "accuracy": accuracy,
                }
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        # Compile results
        self._results = {
            "status": "success",
            "model_name": self.model_manager.model_name,
            "threshold": self.model_manager.get_threshold(),
            "overall_metrics": metrics,
            "category_metrics": category_metrics,
            "duration_seconds": duration,
            "timestamp": datetime.now().isoformat(),
        }
        
        # Print summary
        self._print_summary()
        
        # Save results
        if save_results:
            self._save_results()
        
        return self._results
    
    def _compute_metrics(
        self,
        predictions: np.ndarray,
        ground_truths: np.ndarray,
        scores: np.ndarray,
    ) -> Dict[str, Any]:
        """Compute evaluation metrics."""
        metrics = {
            "accuracy": float(accuracy_score(ground_truths, predictions)),
            "precision": float(precision_score(ground_truths, predictions, zero_division=0)),
            "recall": float(recall_score(ground_truths, predictions, zero_division=0)),
            "f1_score": float(f1_score(ground_truths, predictions, zero_division=0)),
        }
        
        # ROC AUC (only if both classes present)
        if len(np.unique(ground_truths)) > 1:
            metrics["roc_auc"] = float(roc_auc_score(ground_truths, scores))
        else:
            metrics["roc_auc"] = None
        
        # Confusion matrix
        cm = confusion_matrix(ground_truths, predictions)
        metrics["confusion_matrix"] = cm.tolist()
        
        # True/False positives/negatives
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics["true_negatives"] = int(tn)
            metrics["false_positives"] = int(fp)
            metrics["false_negatives"] = int(fn)
            metrics["true_positives"] = int(tp)
        
        # Classification report
        metrics["classification_report"] = classification_report(
            ground_truths,
            predictions,
            target_names=["good", "anomaly"],
            output_dict=True,
        )
        
        return metrics
    
    def _print_summary(self) -> None:
        """Print evaluation summary."""
        if self._results is None:
            return
        
        metrics = self._results["overall_metrics"]
        category_metrics = self._results["category_metrics"]
        
        print("\n" + "=" * 50)
        print("EVALUATION RESULTS")
        print("=" * 50)
        
        print(f"\nOverall Metrics:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1 Score:  {metrics['f1_score']:.4f}")
        if metrics['roc_auc']:
            print(f"  ROC AUC:   {metrics['roc_auc']:.4f}")
        
        print(f"\nConfusion Matrix:")
        cm = np.array(metrics['confusion_matrix'])
        print(f"  TN: {cm[0,0]:3d}  FP: {cm[0,1]:3d}")
        print(f"  FN: {cm[1,0]:3d}  TP: {cm[1,1]:3d}")
        
        print(f"\nPer-Category Accuracy:")
        for category, data in category_metrics.items():
            status = "Normal" if category == "good" else "Anomaly"
            print(f"  {category:20s} ({status:7s}): {data['accuracy']:.4f} ({data['correct']}/{data['total']})")
        
        print("\n" + "=" * 50)
    
    def _save_results(self) -> str:
        """Save evaluation results to disk."""
        if self._results is None:
            return ""
        
        results_path = inference_config.predictions_dir / "evaluation_results.json"
        
        # Convert numpy types for JSON serialization
        results_copy = self._results.copy()
        
        with open(results_path, "w") as f:
            json.dump(results_copy, f, indent=2, default=str)
        
        print(f"\nResults saved to: {results_path}")
        return str(results_path)
    
    def get_results(self) -> Optional[Dict[str, Any]]:
        """Get the last evaluation results."""
        return self._results


def run_evaluation(model_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Standalone function to run evaluation.
    
    Args:
        model_path: Path to the trained model
        
    Returns:
        Evaluation results
    """
    controller = EvaluationController()
    controller.load_model(model_path)
    return controller.evaluate(save_results=True)


if __name__ == "__main__":
    run_evaluation()
