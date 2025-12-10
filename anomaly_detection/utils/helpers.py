"""
Utility helper functions for the anomaly detection project.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from PIL import Image
import numpy as np


def get_image_paths(
    directory: Union[str, Path],
    extensions: tuple = (".png", ".jpg", ".jpeg"),
    recursive: bool = False,
) -> List[Path]:
    """
    Get all image paths from a directory.
    
    Args:
        directory: Directory to search
        extensions: Tuple of valid extensions
        recursive: Whether to search recursively
        
    Returns:
        List of image paths
    """
    directory = Path(directory)
    if not directory.exists():
        return []
    
    paths = []
    
    if recursive:
        for ext in extensions:
            paths.extend(directory.rglob(f"*{ext}"))
    else:
        for ext in extensions:
            paths.extend(directory.glob(f"*{ext}"))
    
    return sorted(paths)


def validate_image_path(path: Union[str, Path]) -> bool:
    """
    Validate that a path points to a valid image.
    
    Args:
        path: Path to validate
        
    Returns:
        True if valid image, False otherwise
    """
    path = Path(path)
    
    if not path.exists():
        return False
    
    if not path.is_file():
        return False
    
    valid_extensions = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
    if path.suffix.lower() not in valid_extensions:
        return False
    
    # Try to open the image
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def format_prediction_result(result: Dict[str, Any]) -> str:
    """
    Format a prediction result for display.
    
    Args:
        result: Prediction result dictionary
        
    Returns:
        Formatted string
    """
    prediction = result.get("prediction", "unknown")
    score = result.get("anomaly_score", 0.0)
    threshold = result.get("threshold", 0.5)
    
    lines = [
        f"Prediction: {prediction.upper()}",
        f"Anomaly Score: {score:.4f}",
        f"Threshold: {threshold:.4f}",
    ]
    
    if result.get("is_anomaly"):
        lines.append("Status: ANOMALY DETECTED")
    else:
        lines.append("Status: NORMAL")
    
    return "\n".join(lines)


def load_image_as_array(
    path: Union[str, Path],
    target_size: Optional[tuple] = None,
) -> np.ndarray:
    """
    Load an image as a numpy array.
    
    Args:
        path: Path to the image
        target_size: Optional (width, height) to resize to
        
    Returns:
        Image as numpy array
    """
    image = Image.open(path).convert("RGB")
    
    if target_size:
        image = image.resize(target_size, Image.LANCZOS)
    
    return np.array(image)


def create_side_by_side(
    image1: np.ndarray,
    image2: np.ndarray,
    gap: int = 10,
) -> np.ndarray:
    """
    Create a side-by-side comparison of two images.
    
    Args:
        image1: First image
        image2: Second image
        gap: Gap between images
        
    Returns:
        Combined image
    """
    h1, w1 = image1.shape[:2]
    h2, w2 = image2.shape[:2]
    
    # Match heights
    max_h = max(h1, h2)
    if h1 != max_h:
        ratio = max_h / h1
        new_w = int(w1 * ratio)
        image1 = np.array(
            Image.fromarray(image1).resize((new_w, max_h), Image.LANCZOS)
        )
        w1 = new_w
    if h2 != max_h:
        ratio = max_h / h2
        new_w = int(w2 * ratio)
        image2 = np.array(
            Image.fromarray(image2).resize((new_w, max_h), Image.LANCZOS)
        )
        w2 = new_w
    
    # Create combined image
    combined_w = w1 + gap + w2
    combined = np.ones((max_h, combined_w, 3), dtype=np.uint8) * 255
    
    combined[:, :w1] = image1
    combined[:, w1 + gap:] = image2
    
    return combined
