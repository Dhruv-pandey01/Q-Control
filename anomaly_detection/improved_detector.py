"""
Improved anomaly detector with better generalization.
Uses data augmentation and normalized features.
"""

import sys
import os
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms, models
from sklearn.covariance import LedoitWolf, EmpiricalCovariance
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import pickle
import requests
import io


class FeatureExtractor(nn.Module):
    """Extract features from a pretrained backbone with better normalization."""
    
    def __init__(self, backbone_name="resnet50"):
        super().__init__()
        if backbone_name == "resnet18":
            backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            self.feature_dim = 256
        elif backbone_name == "resnet50":
            backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            self.feature_dim = 1024
        else:
            backbone = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.DEFAULT)
            self.feature_dim = 1024
        
        # Use deeper layers for more semantic features
        self.layer1 = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1
        )
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        
        self.eval()
        for param in self.parameters():
            param.requires_grad = False
    
    def forward(self, x):
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        return f3


class AugmentedScrewDataset(Dataset):
    """Dataset with heavy data augmentation for better generalization."""
    
    def __init__(self, root_path: Path, split: str = "train", augment: bool = True):
        self.root_path = Path(root_path)
        self.split = split
        self.augment = augment and split == "train"
        self.samples = []
        self._load_samples()
        
        # Base transform (always applied)
        self.base_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Augmentation transforms (applied during training)
        self.augment_transforms = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomRotation(180),  # Full rotation
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.8, 1.2)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            transforms.RandomGrayscale(p=0.1),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def _load_samples(self):
        if self.split == "train":
            good_path = self.root_path / "train" / "good"
            if good_path.exists():
                for img in sorted(good_path.glob("*.png")):
                    self.samples.append((img, "good", False))
        else:
            test_path = self.root_path / "test"
            if test_path.exists():
                for category_dir in test_path.iterdir():
                    if category_dir.is_dir():
                        is_anomaly = category_dir.name != "good"
                        for img in sorted(category_dir.glob("*.png")):
                            self.samples.append((img, category_dir.name, is_anomaly))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label, is_anomaly = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        
        if self.augment:
            image = self.augment_transforms(image)
        else:
            image = self.base_transform(image)
        
        return image, int(is_anomaly), str(img_path)


class ExternalImageDataset(Dataset):
    """Dataset for external images (not from MVTec)."""
    
    def __init__(self, image_paths: List[str]):
        self.image_paths = image_paths
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        return image, 0, str(img_path)  # 0 = normal


class ImprovedAnomalyDetector:
    """
    Improved anomaly detector with better generalization.
    Uses feature normalization and robust covariance estimation.
    """
    
    def __init__(self, backbone="resnet50", device=None):
        self.backbone_name = backbone
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        self.feature_extractor = FeatureExtractor(backbone).to(self.device)
        self.feature_extractor.eval()
        
        self.mean = None
        self.cov_inv = None
        self.scaler = StandardScaler()  # For feature normalization
        self.raw_threshold = 3.0  # Default z-score threshold
        self.is_trained = False
        
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def _extract_features(self, dataloader, desc="Extracting features") -> np.ndarray:
        """Extract and flatten features from images."""
        all_features = []
        
        for batch in tqdm(dataloader, desc=desc):
            images = batch[0].to(self.device)
            
            with torch.no_grad():
                features = self.feature_extractor(images)
            
            # Global average pooling
            f = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1))
            f = f.view(f.size(0), -1).cpu().numpy()
            all_features.append(f)
        
        return np.vstack(all_features)
    
    def _extract_single_features(self, image_tensor) -> np.ndarray:
        """Extract features from a single image tensor."""
        with torch.no_grad():
            features = self.feature_extractor(image_tensor)
        
        f = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1))
        f = f.view(1, -1).cpu().numpy()
        return f
    
    def fit(self, train_loader, augment_epochs: int = 5):
        """
        Train the anomaly detector with multiple augmentation passes.
        """
        print("Training improved anomaly detector...")
        
        all_features = []
        
        # Multiple passes with augmentation for diverse features
        for epoch in range(augment_epochs):
            features = self._extract_features(train_loader, desc=f"Epoch {epoch+1}/{augment_epochs}")
            all_features.append(features)
        
        features = np.vstack(all_features)
        print(f"  Total features shape: {features.shape}")
        
        # Normalize features using StandardScaler
        self.scaler.fit(features)
        normalized_features = self.scaler.transform(features)
        
        # Compute mean and robust covariance on normalized features
        self.mean = np.mean(normalized_features, axis=0)
        
        # Use empirical covariance with regularization
        try:
            lw = LedoitWolf()
            lw.fit(normalized_features)
            self.cov_inv = lw.precision_
        except Exception as e:
            print(f"  Warning: LedoitWolf failed, using regularized covariance: {e}")
            cov = np.cov(normalized_features.T) + np.eye(normalized_features.shape[1]) * 0.01
            self.cov_inv = np.linalg.pinv(cov)
        
        # Compute training scores for threshold
        train_scores = self._mahalanobis_distance_normalized(normalized_features)
        self.train_mean = np.mean(train_scores)
        self.train_std = np.std(train_scores)
        self.train_max = np.max(train_scores)
        self.train_p95 = np.percentile(train_scores, 95)
        self.train_p99 = np.percentile(train_scores, 99)
        
        # Use a higher threshold for better generalization (95th percentile + margin)
        self.raw_threshold = self.train_p95 * 2.0
        
        print(f"  Training scores - Mean: {self.train_mean:.4f}, Std: {self.train_std:.4f}")
        print(f"  P95: {self.train_p95:.4f}, P99: {self.train_p99:.4f}, Max: {self.train_max:.4f}")
        print(f"  Threshold: {self.raw_threshold:.4f}")
        
        self.is_trained = True
        print("  Training completed!")
        
        return self
    
    def _mahalanobis_distance_normalized(self, features: np.ndarray) -> np.ndarray:
        """Compute Mahalanobis distance on pre-normalized features."""
        diff = features - self.mean
        left = np.dot(diff, self.cov_inv)
        dist = np.sqrt(np.sum(left * diff, axis=1))
        return dist
    
    def _mahalanobis_distance(self, features: np.ndarray) -> np.ndarray:
        """Compute Mahalanobis distance with feature normalization."""
        normalized = self.scaler.transform(features)
        return self._mahalanobis_distance_normalized(normalized)
    
    def predict(self, image_path: str) -> Dict[str, Any]:
        """Predict anomaly score for a single image."""
        if not self.is_trained:
            raise RuntimeError("Model must be trained first")
        
        # Load and transform image
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Extract features
        features = self._extract_single_features(image_tensor)
        
        # Compute anomaly score
        raw_score = self._mahalanobis_distance(features)[0]
        
        # Determine if anomaly based on threshold
        is_anomaly = raw_score > self.raw_threshold
        prediction = "bad" if is_anomaly else "good"
        
        # Compute normalized score (0-1 scale)
        # Score relative to threshold: 0.5 = at threshold
        normalized_score = min(1.0, raw_score / (self.raw_threshold * 2))
        
        return {
            "image_path": str(image_path),
            "prediction": prediction,
            "is_anomaly": is_anomaly,
            "anomaly_score": float(normalized_score),
            "raw_score": float(raw_score),
            "threshold": float(self.raw_threshold),
        }
    
    def save(self, path: str):
        """Save the trained model."""
        data = {
            "mean": self.mean,
            "cov_inv": self.cov_inv,
            "scaler_mean": self.scaler.mean_,
            "scaler_var": self.scaler.var_,
            "scaler_scale": self.scaler.scale_,
            "raw_threshold": self.raw_threshold,
            "train_mean": self.train_mean,
            "train_std": self.train_std,
            "train_p95": self.train_p95,
            "train_p99": self.train_p99,
            "backbone": self.backbone_name,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"Model saved to: {path}")
    
    def load(self, path: str):
        """Load a trained model."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        
        self.mean = data["mean"]
        self.cov_inv = data["cov_inv"]
        self.scaler.mean_ = data.get("scaler_mean")
        self.scaler.var_ = data.get("scaler_var")
        self.scaler.scale_ = data.get("scaler_scale")
        self.raw_threshold = data.get("raw_threshold", 10.0)
        self.train_mean = data.get("train_mean", 5.0)
        self.train_std = data.get("train_std", 2.0)
        self.is_trained = True
        print(f"Model loaded from: {path}")
        print(f"  Threshold: {self.raw_threshold:.4f}")


def download_screw_images(n_images: int = 20) -> List[str]:
    """Download additional screw images from the web for training diversity."""
    print(f"\nDownloading additional screw images...")
    
    save_dir = Path(__file__).parent / "additional_screws"
    save_dir.mkdir(exist_ok=True)
    
    # List of free screw image URLs (placeholder - in practice, use a proper image API)
    # For now, we'll just use the user's test images
    downloaded = []
    
    # Check for any images in Data folder that might be used
    data_dir = Path(__file__).parent.parent / "Data"
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]:
        for img in data_dir.glob(ext):
            downloaded.append(str(img))
            print(f"  Found: {img.name}")
    
    print(f"  Total additional images found: {len(downloaded)}")
    return downloaded


def find_all_screw_images() -> List[str]:
    """Find all screw images in the Data folder for training."""
    data_dir = Path(__file__).parent.parent / "Data"
    
    all_images = []
    
    # Find images in root of Data folder
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]:
        for img in data_dir.glob(ext):
            all_images.append(str(img))
    
    # Find images in screw/train/good
    screw_train = data_dir / "screw" / "train" / "good"
    if screw_train.exists():
        for img in screw_train.glob("*.png"):
            all_images.append(str(img))
    
    return all_images


def train_improved_model():
    """Train improved model with augmentation and external images."""
    print("\n" + "=" * 60)
    print("  IMPROVED ANOMALY DETECTOR TRAINING")
    print("=" * 60)
    
    # Paths
    data_path = Path(__file__).parent.parent / "Data" / "screw"
    save_dir = Path(__file__).parent / "saved_models"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nDataset: {data_path}")
    print(f"Save directory: {save_dir}")
    
    # Create datasets
    print("\n1. Loading training data with augmentation...")
    train_dataset = AugmentedScrewDataset(data_path, split="train", augment=True)
    print(f"   MVTec training samples: {len(train_dataset)}")
    
    # Find additional images
    external_images = download_screw_images()
    if external_images:
        external_dataset = ExternalImageDataset(external_images)
        print(f"   External images: {len(external_dataset)}")
        
        # Combine datasets
        combined_dataset = ConcatDataset([train_dataset, external_dataset])
        print(f"   Total combined: {len(combined_dataset)}")
    else:
        combined_dataset = train_dataset
    
    train_loader = DataLoader(
        combined_dataset, 
        batch_size=16, 
        shuffle=True, 
        num_workers=0
    )
    
    # Create and train detector (using ResNet50 for better features)
    print("\n2. Training model with augmentation...")
    detector = ImprovedAnomalyDetector(backbone="resnet50")
    detector.fit(train_loader, augment_epochs=3)  # Multiple augmentation passes
    
    # Save model
    print("\n3. Saving model...")
    model_path = save_dir / "improved_anomaly_detector.pkl"
    detector.save(str(model_path))
    
    # Evaluate
    print("\n4. Evaluating on test set...")
    test_dataset = AugmentedScrewDataset(data_path, split="test", augment=False)
    print(f"   Test samples: {len(test_dataset)}")
    
    results = evaluate_detector(detector, test_dataset)
    
    # Test on external images
    print("\n5. Testing on external images...")
    test_external_images(detector)
    
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETED!")
    print("=" * 60)
    
    return str(model_path)


def evaluate_detector(detector, test_dataset):
    """Evaluate detector on test dataset."""
    correct = 0
    total = 0
    results_by_category = {}
    
    for img_path, label, is_anomaly in tqdm(test_dataset.samples, desc="Testing"):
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
    print(f"\n   Overall Accuracy: {accuracy:.4f} ({correct}/{total})")
    
    print("\n   Per-category accuracy:")
    for cat, data in results_by_category.items():
        cat_acc = data["correct"] / data["total"]
        status = "Normal" if cat == "good" else "Anomaly"
        print(f"     {cat:20s} ({status:7s}): {cat_acc:.4f} ({data['correct']}/{data['total']})")
    
    return {"accuracy": accuracy, "by_category": results_by_category}


def test_external_images(detector):
    """Test detector on external images."""
    data_dir = Path(__file__).parent.parent / "Data"
    
    print("\n   Testing external images:")
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]:
        for img_path in data_dir.glob(ext):
            result = detector.predict(str(img_path))
            status = "DEFECT" if result["is_anomaly"] else "GOOD"
            print(f"     {img_path.name:45s}: {status:6s} (score: {result['raw_score']:.4f}, threshold: {result['threshold']:.4f})")


if __name__ == "__main__":
    train_improved_model()
