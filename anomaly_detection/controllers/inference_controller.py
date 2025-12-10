"""
Inference controller for anomaly detection.
Handles single image predictions and batch inference.
"""

import sys
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).parent.parent))
from models import AnomalyModelManager
from config import inference_config, model_config


class InferenceController:
    """
    Controller for inference operations.
    Provides interface for single and batch predictions.
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the inference controller.
        
        Args:
            model_path: Path to the trained model (optional, uses default if not provided)
        """
        self.model_manager = AnomalyModelManager()
        self._model_loaded = False
        
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, model_path: Optional[str] = None) -> None:
        """
        Load a trained model.
        
        Args:
            model_path: Path to the model file
        """
        self.model_manager.load_model(model_path)
        self._model_loaded = True
        print(f"Model loaded successfully")
    
    def predict(
        self,
        image_input: Union[str, Path, np.ndarray, Image.Image],
        return_visualization: bool = True,
    ) -> Dict[str, Any]:
        """
        Predict anomaly for a single image.
        
        Args:
            image_input: Image path, numpy array, or PIL Image
            return_visualization: Whether to return anomaly heatmap
            
        Returns:
            Prediction results dictionary with keys:
                - prediction: 'good' or 'bad'
                - is_anomaly: boolean
                - anomaly_score: float
                - anomaly_map: numpy array (if return_visualization=True)
        """
        if not self._model_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Handle different input types
        if isinstance(image_input, (str, Path)):
            image_path = str(image_input)
        elif isinstance(image_input, np.ndarray):
            # Save temporary image
            temp_path = inference_config.predictions_dir / "temp_input.png"
            Image.fromarray(image_input).save(temp_path)
            image_path = str(temp_path)
        elif isinstance(image_input, Image.Image):
            temp_path = inference_config.predictions_dir / "temp_input.png"
            image_input.save(temp_path)
            image_path = str(temp_path)
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")
        
        # Run prediction
        result = self.model_manager.predict_single(
            image_path=image_path,
            return_visualization=return_visualization,
        )
        
        return result
    
    def predict_batch(
        self,
        image_paths: List[Union[str, Path]],
        return_visualization: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Predict anomalies for multiple images.
        
        Args:
            image_paths: List of image paths
            return_visualization: Whether to return anomaly heatmaps
            
        Returns:
            List of prediction results
        """
        if not self._model_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        results = []
        for i, path in enumerate(image_paths):
            print(f"Processing {i+1}/{len(image_paths)}: {Path(path).name}")
            result = self.predict(path, return_visualization)
            results.append(result)
        
        return results
    
    def get_prediction_label(
        self,
        image_input: Union[str, Path, np.ndarray, Image.Image],
    ) -> str:
        """
        Simple prediction returning just the label.
        
        Args:
            image_input: Image input (path, array, or PIL Image)
            
        Returns:
            'good' or 'bad'
        """
        result = self.predict(image_input, return_visualization=False)
        return result["prediction"]
    
    def set_threshold(self, threshold: float) -> None:
        """
        Set the anomaly detection threshold.
        
        Args:
            threshold: Threshold value (0-1)
        """
        self.model_manager.set_threshold(threshold)
    
    def get_threshold(self) -> float:
        """Get current threshold."""
        return self.model_manager.get_threshold()
    
    @property
    def is_model_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model_loaded


def predict_image(image_path: str) -> str:
    """
    Standalone function to predict anomaly for an image.
    
    Args:
        image_path: Path to the image
        
    Returns:
        'good' or 'bad'
    """
    controller = InferenceController()
    controller.load_model()
    return controller.get_prediction_label(image_path)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        result = predict_image(image_path)
        print(f"Prediction: {result}")
    else:
        print("Usage: python inference_controller.py <image_path>")
