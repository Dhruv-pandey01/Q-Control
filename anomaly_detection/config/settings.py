"""
Configuration settings for the anomaly detection project.
Contains all paths, model parameters, and training configurations.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Tuple, List

# Base paths
BASE_DIR = Path(__file__).parent.parent.parent
DATA_DIR = BASE_DIR / "Data" / "screw"
MODEL_DIR = BASE_DIR / "anomaly_detection" / "saved_models"
RESULTS_DIR = BASE_DIR / "anomaly_detection" / "results"


@dataclass
class DataConfig:
    """Data configuration settings."""
    root_path: Path = DATA_DIR
    train_path: Path = field(default_factory=lambda: DATA_DIR / "train" / "good")
    test_path: Path = field(default_factory=lambda: DATA_DIR / "test")
    ground_truth_path: Path = field(default_factory=lambda: DATA_DIR / "ground_truth")
    image_extensions: Tuple[str, ...] = (".png", ".jpg", ".jpeg")
    image_size: Tuple[int, int] = (256, 256)
    
    # Anomaly categories in test set
    anomaly_categories: List[str] = field(default_factory=lambda: [
        "good",
        "manipulated_front",
        "scratch_head",
        "scratch_neck",
        "thread_side",
        "thread_top"
    ])


@dataclass
class ModelConfig:
    """Model configuration settings."""
    model_name: str = "Patchcore"  # Options: Patchcore, Padim, EfficientAd
    backbone: str = "wide_resnet50_2"  # Feature extractor backbone
    layers_to_extract: List[str] = field(default_factory=lambda: ["layer2", "layer3"])
    
    # PatchCore specific
    coreset_sampling_ratio: float = 0.1
    num_neighbors: int = 9
    
    # Model save path
    save_dir: Path = MODEL_DIR
    model_filename: str = "patchcore_screw_model"


@dataclass
class TrainingConfig:
    """Training configuration settings."""
    batch_size: int = 32
    num_workers: int = 4
    accelerator: str = "auto"  # auto, cpu, gpu, tpu
    devices: int = 1
    max_epochs: int = 1  # PatchCore doesn't need multiple epochs
    precision: str = "32"
    
    # Callbacks
    early_stopping_patience: int = 3
    
    # Logging
    log_dir: Path = field(default_factory=lambda: RESULTS_DIR / "logs")


@dataclass
class InferenceConfig:
    """Inference configuration settings."""
    threshold: float = 0.5  # Anomaly score threshold
    visualize: bool = True
    save_predictions: bool = True
    predictions_dir: Path = field(default_factory=lambda: RESULTS_DIR / "predictions")


# Create default instances
data_config = DataConfig()
model_config = ModelConfig()
training_config = TrainingConfig()
inference_config = InferenceConfig()

# Ensure directories exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(training_config.log_dir, exist_ok=True)
os.makedirs(inference_config.predictions_dir, exist_ok=True)
