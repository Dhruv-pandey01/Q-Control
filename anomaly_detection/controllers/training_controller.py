"""
Training controller for anomaly detection model.
Orchestrates the training pipeline.
"""

import sys
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent))
from models import ScrewDataModule, AnomalyModelManager
from config import model_config, training_config


class TrainingController:
    """
    Controller for model training operations.
    Manages the training pipeline from data loading to model saving.
    """
    
    def __init__(self):
        """Initialize the training controller."""
        self.data_module = ScrewDataModule()
        self.model_manager = AnomalyModelManager()
        self._training_history = []
    
    def train(
        self,
        model_name: Optional[str] = None,
        backbone: Optional[str] = None,
        save_model: bool = True,
    ) -> Dict[str, Any]:
        """
        Train the anomaly detection model.
        
        Args:
            model_name: Override default model name
            backbone: Override default backbone
            save_model: Whether to save the trained model
            
        Returns:
            Training results dictionary
        """
        start_time = datetime.now()
        
        # Update model configuration if provided
        if model_name:
            self.model_manager.model_name = model_name
        if backbone:
            self.model_manager.backbone = backbone
        
        # Get data module for Anomalib
        print("=" * 50)
        print("ANOMALY DETECTION TRAINING PIPELINE")
        print("=" * 50)
        print(f"\nModel: {self.model_manager.model_name}")
        print(f"Backbone: {self.model_manager.backbone}")
        print(f"Started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Display dataset info
        sample_counts = self.data_module.get_sample_counts()
        print(f"\nDataset Summary:")
        print(f"  Training samples: {sample_counts['train_total']}")
        print(f"  Test samples: {sample_counts['test_total']}")
        
        # Get Anomalib datamodule
        print("\nPreparing data module...")
        anomalib_dm = self.data_module.get_anomalib_datamodule()
        
        # Train the model
        print("\nStarting training...")
        training_metrics = self.model_manager.train(anomalib_dm)
        
        # Save the model
        if save_model:
            model_path = self.model_manager.save_model()
            training_metrics["model_path"] = model_path
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        # Compile results
        results = {
            "status": "success",
            "model_name": self.model_manager.model_name,
            "backbone": self.model_manager.backbone,
            "training_metrics": training_metrics,
            "dataset_info": sample_counts,
            "duration_seconds": duration,
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
        }
        
        self._training_history.append(results)
        
        print("\n" + "=" * 50)
        print("TRAINING COMPLETED")
        print("=" * 50)
        print(f"Duration: {duration:.2f} seconds")
        if save_model:
            print(f"Model saved to: {model_path}")
        
        return results
    
    def get_training_history(self) -> list:
        """Get history of training runs."""
        return self._training_history
    
    def get_data_summary(self) -> Dict[str, Any]:
        """Get summary of the dataset."""
        return self.data_module.get_sample_counts()


def run_training():
    """Standalone function to run training."""
    controller = TrainingController()
    results = controller.train(save_model=True)
    return results


if __name__ == "__main__":
    run_training()
