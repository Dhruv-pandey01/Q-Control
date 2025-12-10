"""
Data model for handling screw dataset.
Provides data loading, preprocessing, and sample management.
"""

import os
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import data_config, training_config


@dataclass
class ScrewSample:
    """Represents a single screw image sample."""
    image_path: Path
    label: str  # 'good' or anomaly category name
    is_anomaly: bool
    image: Optional[np.ndarray] = None
    anomaly_score: Optional[float] = None
    prediction: Optional[str] = None
    anomaly_map: Optional[np.ndarray] = None
    
    def load_image(self) -> np.ndarray:
        """Load the image from disk."""
        if self.image is None:
            self.image = np.array(Image.open(self.image_path).convert("RGB"))
        return self.image
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert sample to dictionary."""
        return {
            "image_path": str(self.image_path),
            "label": self.label,
            "is_anomaly": self.is_anomaly,
            "anomaly_score": self.anomaly_score,
            "prediction": self.prediction,
        }


class ScrewDataset(Dataset):
    """Custom PyTorch Dataset for screw images."""
    
    def __init__(
        self,
        root_path: Path,
        split: str = "train",
        transform: Optional[transforms.Compose] = None,
    ):
        """
        Initialize the dataset.
        
        Args:
            root_path: Root path to the screw dataset
            split: 'train' or 'test'
            transform: Optional image transformations
        """
        self.root_path = Path(root_path)
        self.split = split
        self.transform = transform or self._default_transform()
        self.samples: List[ScrewSample] = []
        
        self._load_samples()
    
    def _default_transform(self) -> transforms.Compose:
        """Get default image transformations."""
        return transforms.Compose([
            transforms.Resize(data_config.image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])
    
    def _load_samples(self) -> None:
        """Load all samples from the dataset."""
        if self.split == "train":
            # Training: only good images
            train_good_path = self.root_path / "train" / "good"
            self._add_samples_from_dir(train_good_path, "good", is_anomaly=False)
        else:
            # Testing: all categories
            test_path = self.root_path / "test"
            for category in data_config.anomaly_categories:
                category_path = test_path / category
                if category_path.exists():
                    is_anomaly = category != "good"
                    self._add_samples_from_dir(category_path, category, is_anomaly)
    
    def _add_samples_from_dir(
        self,
        dir_path: Path,
        label: str,
        is_anomaly: bool
    ) -> None:
        """Add samples from a directory."""
        if not dir_path.exists():
            return
            
        for ext in data_config.image_extensions:
            for img_path in sorted(dir_path.glob(f"*{ext}")):
                sample = ScrewSample(
                    image_path=img_path,
                    label=label,
                    is_anomaly=is_anomaly,
                )
                self.samples.append(sample)
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        """Get a sample by index."""
        sample = self.samples[idx]
        image = Image.open(sample.image_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
        
        label = 1 if sample.is_anomaly else 0
        return image, label, str(sample.image_path)
    
    def get_sample(self, idx: int) -> ScrewSample:
        """Get the raw sample object."""
        return self.samples[idx]


class ScrewDataModule:
    """
    Data module for managing screw dataset loading and preprocessing.
    Provides interface to Anomalib's MVTec data format.
    """
    
    def __init__(
        self,
        root_path: Optional[Path] = None,
        batch_size: Optional[int] = None,
        num_workers: Optional[int] = None,
        image_size: Optional[Tuple[int, int]] = None,
    ):
        """
        Initialize the data module.
        
        Args:
            root_path: Path to the dataset root
            batch_size: Batch size for data loaders
            num_workers: Number of workers for data loading
            image_size: Target image size (height, width)
        """
        self.root_path = root_path or data_config.root_path.parent
        self.batch_size = batch_size or training_config.batch_size
        self.num_workers = num_workers or training_config.num_workers
        self.image_size = image_size or data_config.image_size
        
        self._datamodule = None
        self._train_dataset = None
        self._test_dataset = None
    
    def get_anomalib_datamodule(self):
        """
        Get Anomalib-compatible MVTec datamodule.
        This is the primary interface for training with Anomalib.
        """
        if self._datamodule is None:
            try:
                # Try Anomalib 2.x API first (MVTecAD)
                from anomalib.data import MVTecAD
                
                self._datamodule = MVTecAD(
                    root=str(self.root_path),
                    category="screw",
                    train_batch_size=self.batch_size,
                    eval_batch_size=self.batch_size,
                    num_workers=self.num_workers,
                )
            except ImportError:
                # Fall back to older API
                from anomalib.data import MVTec
                
                self._datamodule = MVTec(
                    root=str(self.root_path),
                    category="screw",
                    train_batch_size=self.batch_size,
                    eval_batch_size=self.batch_size,
                    num_workers=self.num_workers,
                )
            
            self._datamodule.setup()
        
        return self._datamodule

    
    def get_train_dataset(self) -> ScrewDataset:
        """Get the training dataset."""
        if self._train_dataset is None:
            self._train_dataset = ScrewDataset(
                root_path=self.root_path / "screw",
                split="train"
            )
        return self._train_dataset
    
    def get_test_dataset(self) -> ScrewDataset:
        """Get the test dataset."""
        if self._test_dataset is None:
            self._test_dataset = ScrewDataset(
                root_path=self.root_path / "screw",
                split="test"
            )
        return self._test_dataset
    
    def get_train_loader(self) -> DataLoader:
        """Get training data loader."""
        dataset = self.get_train_dataset()
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )
    
    def get_test_loader(self) -> DataLoader:
        """Get test data loader."""
        dataset = self.get_test_dataset()
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
    
    def get_sample_counts(self) -> Dict[str, int]:
        """Get sample counts for train and test sets."""
        train_dataset = self.get_train_dataset()
        test_dataset = self.get_test_dataset()
        
        counts = {
            "train_total": len(train_dataset),
            "test_total": len(test_dataset),
        }
        
        # Count by category in test set
        for category in data_config.anomaly_categories:
            count = sum(
                1 for s in test_dataset.samples if s.label == category
            )
            counts[f"test_{category}"] = count
        
        return counts
    
    def get_category_samples(self, category: str, split: str = "test") -> List[ScrewSample]:
        """Get all samples for a specific category."""
        dataset = self.get_test_dataset() if split == "test" else self.get_train_dataset()
        return [s for s in dataset.samples if s.label == category]
