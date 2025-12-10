"""
Standalone anomaly detection using feature extraction approach.
This avoids all Lightning issues on Windows.
"""

import sys
import os
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.covariance import LedoitWolf
from scipy.ndimage import gaussian_filter
from tqdm import tqdm
import pickle


class FeatureExtractor(nn.Module):
    """Extract features from a pretrained backbone."""
    
    def __init__(self, backbone_name="resnet18"):
        super().__init__()
        if backbone_name == "resnet18":
            backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        else:
            backbone = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.DEFAULT)
        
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
        return [f1, f2, f3]


class SimpleAnomalyDetector:
    """Simple anomaly detector using Mahalanobis distance."""
    
    def __init__(self, backbone="resnet18", device=None):
        self.backbone_name = backbone
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_extractor = FeatureExtractor(backbone).to(self.device)
        self.feature_extractor.eval()
        
        self.mean = None
        self.cov_inv = None
        self.threshold = 0.5
        self.is_trained = False
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def _extract_features(self, dataloader) -> np.ndarray:
        """Extract and flatten features from images."""
        all_features = []
        
        for batch in tqdm(dataloader, desc="Extracting features"):
            images = batch[0].to(self.device)
            
            with torch.no_grad():
                features = self.feature_extractor(images)
            
            # Use average pooled features from layer3
            f = features[2]  # layer3 features
            f = torch.nn.functional.adaptive_avg_pool2d(f, (1, 1))
            f = f.view(f.size(0), -1).cpu().numpy()
            all_features.append(f)
        
        return np.vstack(all_features)
    
    def fit(self, train_loader):
        """Train the anomaly detector on normal samples."""
        print("Training anomaly detector...")
        
        # Extract features from training data
        features = self._extract_features(train_loader)
        print(f"  Extracted features shape: {features.shape}")
        
        # Compute mean and covariance
        self.mean = np.mean(features, axis=0)
        
        # Use Ledoit-Wolf shrinkage for stable covariance estimation
        lw = LedoitWolf()
        lw.fit(features)
        self.cov_inv = lw.precision_
        
        # Compute scores on training data to set adaptive threshold
        train_scores = self._mahalanobis_distance(features)
        self.train_mean = np.mean(train_scores)
        self.train_std = np.std(train_scores)
        self.train_max = np.max(train_scores)
        
        # Use 99th percentile + margin for better generalization
        self.train_p99 = np.percentile(train_scores, 99)
        
        # Set threshold above 99th percentile with margin for test distribution shift
        self.raw_threshold = self.train_p99 * 1.4  # 40% margin - balanced threshold
        
        print(f"  Training scores - Mean: {self.train_mean:.4f}, Max: {self.train_max:.4f}, P99: {self.train_p99:.4f}")
        print(f"  Adaptive threshold: {self.raw_threshold:.4f}")
        
        self.is_trained = True
        print("  Training completed!")
        
        return self
    
    def _mahalanobis_distance(self, features: np.ndarray) -> np.ndarray:
        """Compute Mahalanobis distance."""
        diff = features - self.mean
        left = np.dot(diff, self.cov_inv)
        dist = np.sqrt(np.sum(left * diff, axis=1))
        return dist
    
    def predict(self, image_path: str) -> Dict[str, Any]:
        """Predict anomaly score for a single image."""
        if not self.is_trained:
            raise RuntimeError("Model must be trained first")
        
        # Load and transform image
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Extract features
        with torch.no_grad():
            features = self.feature_extractor(image_tensor)
        
        f = features[2]
        f = torch.nn.functional.adaptive_avg_pool2d(f, (1, 1))
        f = f.view(1, -1).cpu().numpy()
        
        # Compute anomaly score (Mahalanobis distance)
        raw_score = self._mahalanobis_distance(f)[0]
        
        # Use adaptive threshold based on training data
        is_anomaly = raw_score > self.raw_threshold
        prediction = "bad" if is_anomaly else "good"
        
        # Normalize score for display (0-1 scale based on threshold)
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
            "raw_threshold": self.raw_threshold,
            "train_mean": self.train_mean,
            "train_std": self.train_std,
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
        self.raw_threshold = data.get("raw_threshold", 50.0)
        self.train_mean = data.get("train_mean", 20.0)
        self.train_std = data.get("train_std", 10.0)
        self.is_trained = True
        print(f"Model loaded from: {path}")


class ScrewDataset(Dataset):
    """Dataset for screw images."""
    
    def __init__(self, root_path: Path, split: str = "train", transform=None):
        self.root_path = Path(root_path)
        self.split = split
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.samples = []
        self._load_samples()
    
    def _load_samples(self):
        if self.split == "train":
            good_path = self.root_path / "train" / "good"
            for img in sorted(good_path.glob("*.png")):
                self.samples.append((img, "good", False))
        else:
            test_path = self.root_path / "test"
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
        if self.transform:
            image = self.transform(image)
        return image, int(is_anomaly), str(img_path)


def train_and_save():
    """Train the model and save it."""
    print("\n" + "=" * 60)
    print("  SIMPLE ANOMALY DETECTOR TRAINING")
    print("=" * 60)
    
    # Paths
    data_path = Path(__file__).parent.parent / "Data" / "screw"
    save_dir = Path(__file__).parent / "saved_models"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nDataset: {data_path}")
    print(f"Save directory: {save_dir}")
    
    # Create dataset and dataloader
    print("\n1. Loading training data...")
    train_dataset = ScrewDataset(data_path, split="train")
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False, num_workers=0)
    print(f"   Training samples: {len(train_dataset)}")
    
    # Create and train detector
    print("\n2. Training model...")
    detector = SimpleAnomalyDetector(backbone="resnet18")
    detector.fit(train_loader)
    
    # Save model
    print("\n3. Saving model...")
    model_path = save_dir / "simple_anomaly_detector.pkl"
    detector.save(str(model_path))
    
    # Evaluate on test set
    print("\n4. Evaluating on test set...")
    test_dataset = ScrewDataset(data_path, split="test")
    print(f"   Test samples: {len(test_dataset)}")
    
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
    
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETED!")
    print("=" * 60)
    
    return str(model_path)


if __name__ == "__main__":
    train_and_save()
