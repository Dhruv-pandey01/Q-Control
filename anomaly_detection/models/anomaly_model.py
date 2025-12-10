"""
Anomaly detection model management.
Handles model creation, training, saving, and loading using Anomalib.
"""

import os
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import json

import torch
import numpy as np
from PIL import Image

from anomalib.models import Patchcore, Padim, EfficientAd
from anomalib.engine import Engine
from anomalib.deploy import ExportType

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import model_config, training_config, inference_config


class AnomalyModelManager:
    """
    Manages anomaly detection models.
    Provides interface for model creation, training, evaluation, and inference.
    """
    
    MODEL_CLASSES = {
        "Patchcore": Patchcore,
        "Padim": Padim,
        "EfficientAd": EfficientAd,
    }
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        backbone: Optional[str] = None,
        save_dir: Optional[Path] = None,
    ):
        """
        Initialize the model manager.
        
        Args:
            model_name: Name of the model to use
            backbone: Backbone network for feature extraction
            save_dir: Directory to save trained models
        """
        self.model_name = model_name or model_config.model_name
        self.backbone = backbone or model_config.backbone
        self.save_dir = save_dir or model_config.save_dir
        
        self._model = None
        self._engine = None
        self._is_trained = False
        self._threshold = inference_config.threshold
        
        # Ensure save directory exists
        os.makedirs(self.save_dir, exist_ok=True)
    
    def _create_model(self):
        """Create a new model instance."""
        if self.model_name not in self.MODEL_CLASSES:
            raise ValueError(
                f"Unknown model: {self.model_name}. "
                f"Available: {list(self.MODEL_CLASSES.keys())}"
            )
        
        model_class = self.MODEL_CLASSES[self.model_name]
        
        # Model-specific configurations
        if self.model_name == "Patchcore":
            self._model = model_class(
                backbone=self.backbone,
                layers=model_config.layers_to_extract,
                coreset_sampling_ratio=model_config.coreset_sampling_ratio,
                num_neighbors=model_config.num_neighbors,
            )
        elif self.model_name == "Padim":
            self._model = model_class(
                backbone=self.backbone,
                layers=model_config.layers_to_extract,
            )
        elif self.model_name == "EfficientAd":
            self._model = model_class()
        else:
            self._model = model_class(backbone=self.backbone)
        
        return self._model
    
    def _create_engine(self) -> Engine:
        """Create the Anomalib engine for training/inference."""
        if self._engine is None:
            import sys
            # Disable checkpointing on Windows to avoid symlink privilege issues
            enable_checkpointing = sys.platform != 'win32'
            
            self._engine = Engine(
                accelerator=training_config.accelerator,
                devices=training_config.devices,
                max_epochs=training_config.max_epochs,
                default_root_dir=str(training_config.log_dir),
                enable_checkpointing=enable_checkpointing,
            )
        return self._engine
    
    def get_model(self):
        """Get or create the model."""
        if self._model is None:
            self._create_model()
        return self._model
    
    def train(self, datamodule) -> Dict[str, Any]:
        """
        Train the model on the provided data.
        
        Args:
            datamodule: Anomalib-compatible data module
            
        Returns:
            Training metrics dictionary
        """
        model = self.get_model()
        engine = self._create_engine()
        
        print(f"Training {self.model_name} model...")
        print(f"Backbone: {self.backbone}")
        print(f"Device: {training_config.accelerator}")
        
        # Train the model
        engine.fit(model=model, datamodule=datamodule)
        
        self._is_trained = True
        
        # Get training results
        metrics = {
            "model_name": self.model_name,
            "backbone": self.backbone,
            "status": "trained",
        }
        
        return metrics
    
    def evaluate(self, datamodule) -> Dict[str, Any]:
        """
        Evaluate the model on test data.
        
        Args:
            datamodule: Anomalib-compatible data module
            
        Returns:
            Evaluation metrics dictionary
        """
        if not self._is_trained and self._model is None:
            raise RuntimeError("Model must be trained or loaded before evaluation")
        
        model = self.get_model()
        engine = self._create_engine()
        
        print("Evaluating model on test set...")
        
        # Run evaluation
        results = engine.test(model=model, datamodule=datamodule)
        
        metrics = {
            "model_name": self.model_name,
            "test_results": results[0] if results else {},
        }
        
        return metrics
    
    def predict_single(
        self,
        image_path: str,
        return_visualization: bool = True,
    ) -> Dict[str, Any]:
        """
        Predict anomaly for a single image.
        
        Args:
            image_path: Path to the image
            return_visualization: Whether to return anomaly heatmap
            
        Returns:
            Prediction results dictionary
        """
        if not self._is_trained and self._model is None:
            raise RuntimeError("Model must be trained or loaded before prediction")
        
        from anomalib.data.utils import read_image
        from torchvision import transforms
        
        model = self.get_model()
        model.eval()
        
        # Determine device
        device = next(model.parameters()).device if hasattr(model, 'parameters') else torch.device('cpu')
        
        # Load and preprocess image
        image = Image.open(image_path).convert("RGB")
        original_size = image.size
        
        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])
        
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Run inference
        with torch.no_grad():
            predictions = model(image_tensor)
        
        # Extract results
        anomaly_score = predictions["pred_scores"].item() if "pred_scores" in predictions else 0.0
        anomaly_map = predictions.get("anomaly_maps", None)
        
        # Determine prediction
        is_anomaly = anomaly_score > self._threshold
        prediction = "bad" if is_anomaly else "good"
        
        result = {
            "image_path": str(image_path),
            "prediction": prediction,
            "is_anomaly": is_anomaly,
            "anomaly_score": float(anomaly_score),
            "threshold": self._threshold,
        }
        
        if return_visualization and anomaly_map is not None:
            # Convert anomaly map to numpy array
            anomaly_map_np = anomaly_map.cpu().numpy().squeeze()
            result["anomaly_map"] = anomaly_map_np
        
        return result
    
    def save_model(self, filename: Optional[str] = None) -> str:
        """
        Save the trained model.
        
        Args:
            filename: Optional custom filename
            
        Returns:
            Path to the saved model
        """
        if self._model is None:
            raise RuntimeError("No model to save")
        
        filename = filename or model_config.model_filename
        save_path = self.save_dir / f"{filename}.pt"
        
        # Save model state
        torch.save({
            "model_state_dict": self._model.state_dict(),
            "model_name": self.model_name,
            "backbone": self.backbone,
            "threshold": self._threshold,
            "config": {
                "layers": model_config.layers_to_extract,
                "coreset_sampling_ratio": model_config.coreset_sampling_ratio,
                "num_neighbors": model_config.num_neighbors,
            }
        }, save_path)
        
        print(f"Model saved to: {save_path}")
        
        # Also save metadata
        metadata_path = self.save_dir / f"{filename}_metadata.json"
        metadata = {
            "model_name": self.model_name,
            "backbone": self.backbone,
            "threshold": self._threshold,
            "model_path": str(save_path),
        }
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        
        return str(save_path)
    
    def load_model(self, model_path: Optional[str] = None) -> None:
        """
        Load a trained model from disk.
        
        Args:
            model_path: Path to the saved model
        """
        if model_path is None:
            model_path = self.save_dir / f"{model_config.model_filename}.pt"
        
        model_path = Path(model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        print(f"Loading model from: {model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location="cpu")
        
        # Update configuration
        self.model_name = checkpoint.get("model_name", self.model_name)
        self.backbone = checkpoint.get("backbone", self.backbone)
        self._threshold = checkpoint.get("threshold", self._threshold)
        
        # Create and load model
        self._create_model()
        self._model.load_state_dict(checkpoint["model_state_dict"])
        self._is_trained = True
        
        print(f"Model loaded successfully: {self.model_name}")
    
    def get_threshold(self) -> float:
        """Get the current anomaly threshold."""
        return self._threshold
    
    def set_threshold(self, threshold: float) -> None:
        """Set the anomaly threshold."""
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")
        self._threshold = threshold
    
    @property
    def is_trained(self) -> bool:
        """Check if model is trained."""
        return self._is_trained
