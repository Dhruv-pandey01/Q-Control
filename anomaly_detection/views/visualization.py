"""
Visualization helper for anomaly detection results.
Provides functions for creating visualizations of predictions and anomaly maps.
"""

import sys
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm

sys.path.append(str(Path(__file__).parent.parent))
from config import inference_config


class VisualizationHelper:
    """
    Helper class for creating visualizations.
    Generates anomaly heatmaps, comparison images, and result displays.
    """
    
    # Color scheme
    GOOD_COLOR = "#22c55e"  # Green
    BAD_COLOR = "#ef4444"   # Red
    
    def __init__(self, output_dir: Optional[Path] = None):
        """
        Initialize visualization helper.
        
        Args:
            output_dir: Directory to save visualizations
        """
        self.output_dir = output_dir or inference_config.predictions_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def create_anomaly_heatmap(
        self,
        original_image: np.ndarray,
        anomaly_map: np.ndarray,
        overlay_alpha: float = 0.5,
    ) -> np.ndarray:
        """
        Create an anomaly heatmap overlay on the original image.
        
        Args:
            original_image: Original image as numpy array
            anomaly_map: Anomaly map as numpy array
            overlay_alpha: Transparency of the overlay
            
        Returns:
            Composite image with anomaly heatmap overlay
        """
        # Normalize anomaly map to 0-1
        if anomaly_map.max() > anomaly_map.min():
            anomaly_map_norm = (anomaly_map - anomaly_map.min()) / (anomaly_map.max() - anomaly_map.min())
        else:
            anomaly_map_norm = np.zeros_like(anomaly_map)
        
        # Resize anomaly map to match image size if needed
        if anomaly_map_norm.shape[:2] != original_image.shape[:2]:
            from PIL import Image as PILImage
            anomaly_pil = PILImage.fromarray((anomaly_map_norm * 255).astype(np.uint8))
            anomaly_pil = anomaly_pil.resize(
                (original_image.shape[1], original_image.shape[0]),
                PILImage.BILINEAR
            )
            anomaly_map_norm = np.array(anomaly_pil) / 255.0
        
        # Apply colormap (hot)
        heatmap = cm.hot(anomaly_map_norm)[:, :, :3]  # RGB only
        heatmap = (heatmap * 255).astype(np.uint8)
        
        # Ensure original image is RGB
        if len(original_image.shape) == 2:
            original_image = np.stack([original_image] * 3, axis=-1)
        elif original_image.shape[-1] == 4:
            original_image = original_image[:, :, :3]
        
        # Blend images
        composite = (
            original_image.astype(np.float32) * (1 - overlay_alpha) +
            heatmap.astype(np.float32) * overlay_alpha
        ).astype(np.uint8)
        
        return composite
    
    def create_prediction_visualization(
        self,
        image_path: str,
        prediction_result: Dict[str, Any],
        save_path: Optional[str] = None,
    ) -> np.ndarray:
        """
        Create a complete visualization for a prediction result.
        
        Args:
            image_path: Path to the original image
            prediction_result: Prediction result dictionary
            save_path: Optional path to save the visualization
            
        Returns:
            Visualization image as numpy array
        """
        # Load original image
        original = np.array(Image.open(image_path).convert("RGB"))
        
        # Create figure
        has_anomaly_map = "anomaly_map" in prediction_result and prediction_result["anomaly_map"] is not None
        ncols = 3 if has_anomaly_map else 2
        
        fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 6))
        
        # Original image
        axes[0].imshow(original)
        axes[0].set_title("Original Image", fontsize=14, fontweight="bold")
        axes[0].axis("off")
        
        # Prediction label
        prediction = prediction_result["prediction"]
        score = prediction_result["anomaly_score"]
        color = self.BAD_COLOR if prediction == "bad" else self.GOOD_COLOR
        
        # Create prediction display
        axes[1].set_facecolor("#1a1a2e")
        axes[1].text(
            0.5, 0.6,
            prediction.upper(),
            ha="center", va="center",
            fontsize=48, fontweight="bold",
            color=color,
            transform=axes[1].transAxes,
        )
        axes[1].text(
            0.5, 0.35,
            f"Score: {score:.4f}",
            ha="center", va="center",
            fontsize=20,
            color="white",
            transform=axes[1].transAxes,
        )
        axes[1].text(
            0.5, 0.2,
            f"Threshold: {prediction_result['threshold']:.4f}",
            ha="center", va="center",
            fontsize=14,
            color="#888888",
            transform=axes[1].transAxes,
        )
        axes[1].set_title("Prediction", fontsize=14, fontweight="bold")
        axes[1].axis("off")
        
        # Anomaly heatmap
        if has_anomaly_map:
            heatmap = self.create_anomaly_heatmap(
                original,
                prediction_result["anomaly_map"],
            )
            axes[2].imshow(heatmap)
            axes[2].set_title("Anomaly Localization", fontsize=14, fontweight="bold")
            axes[2].axis("off")
        
        plt.tight_layout()
        
        # Convert to numpy array
        fig.canvas.draw()
        visualization = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        visualization = visualization.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        
        # Save if path provided
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
            print(f"Visualization saved to: {save_path}")
        
        plt.close(fig)
        
        return visualization
    
    def create_batch_visualization(
        self,
        results: List[Dict[str, Any]],
        save_path: Optional[str] = None,
        max_images: int = 16,
    ) -> np.ndarray:
        """
        Create a grid visualization for batch predictions.
        
        Args:
            results: List of prediction results
            save_path: Optional path to save the visualization
            max_images: Maximum number of images to show
            
        Returns:
            Grid visualization as numpy array
        """
        n_images = min(len(results), max_images)
        ncols = 4
        nrows = (n_images + ncols - 1) // ncols
        
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
        axes = axes.flatten() if n_images > 1 else [axes]
        
        for i in range(len(axes)):
            if i < n_images:
                result = results[i]
                image = np.array(Image.open(result["image_path"]).convert("RGB"))
                
                axes[i].imshow(image)
                
                prediction = result["prediction"]
                score = result["anomaly_score"]
                color = self.BAD_COLOR if prediction == "bad" else self.GOOD_COLOR
                
                axes[i].set_title(
                    f"{prediction.upper()} ({score:.3f})",
                    fontsize=12,
                    fontweight="bold",
                    color=color,
                )
            axes[i].axis("off")
        
        plt.tight_layout()
        
        # Convert to numpy array
        fig.canvas.draw()
        visualization = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        visualization = visualization.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Batch visualization saved to: {save_path}")
        
        plt.close(fig)
        
        return visualization
    
    def create_metrics_visualization(
        self,
        metrics: Dict[str, Any],
        save_path: Optional[str] = None,
    ) -> np.ndarray:
        """
        Create visualization for evaluation metrics.
        
        Args:
            metrics: Metrics dictionary from evaluation
            save_path: Optional path to save the visualization
            
        Returns:
            Metrics visualization as numpy array
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Metrics bar chart
        overall = metrics["overall_metrics"]
        metric_names = ["Accuracy", "Precision", "Recall", "F1 Score"]
        metric_values = [
            overall["accuracy"],
            overall["precision"],
            overall["recall"],
            overall["f1_score"],
        ]
        
        colors = ["#3b82f6", "#8b5cf6", "#ec4899", "#f97316"]
        bars = axes[0].bar(metric_names, metric_values, color=colors)
        axes[0].set_ylim(0, 1)
        axes[0].set_ylabel("Score", fontsize=12)
        axes[0].set_title("Overall Metrics", fontsize=14, fontweight="bold")
        
        # Add value labels
        for bar, value in zip(bars, metric_values):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{value:.3f}",
                ha="center",
                fontsize=11,
                fontweight="bold",
            )
        
        # Confusion matrix
        cm = np.array(overall["confusion_matrix"])
        im = axes[1].imshow(cm, cmap="Blues")
        
        # Add labels
        axes[1].set_xticks([0, 1])
        axes[1].set_yticks([0, 1])
        axes[1].set_xticklabels(["Good", "Anomaly"])
        axes[1].set_yticklabels(["Good", "Anomaly"])
        axes[1].set_xlabel("Predicted", fontsize=12)
        axes[1].set_ylabel("Actual", fontsize=12)
        axes[1].set_title("Confusion Matrix", fontsize=14, fontweight="bold")
        
        # Add values to cells
        for i in range(2):
            for j in range(2):
                text_color = "white" if cm[i, j] > cm.max() / 2 else "black"
                axes[1].text(j, i, str(cm[i, j]), ha="center", va="center",
                           fontsize=20, fontweight="bold", color=text_color)
        
        plt.colorbar(im, ax=axes[1])
        plt.tight_layout()
        
        # Convert to numpy array
        fig.canvas.draw()
        visualization = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        visualization = visualization.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Metrics visualization saved to: {save_path}")
        
        plt.close(fig)
        
        return visualization
