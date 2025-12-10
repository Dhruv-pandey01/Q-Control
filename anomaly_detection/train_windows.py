"""
Simplified training script for Windows compatibility.
Avoids symlink issues by using custom training loop.
"""

import sys
import os
from pathlib import Path

# Disable symlink creation in Lightning
os.environ['PL_FAULT_TOLERANT_TRAINING'] = '0'

sys.path.insert(0, str(Path(__file__).parent))

import torch
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm


def create_dataloader(root_path, batch_size=8):
    """Create a simple dataloader for training images."""
    from models.data_model import ScrewDataset
    
    train_dataset = ScrewDataset(
        root_path=root_path / "screw",
        split="train"
    )
    
    return DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )


def train_patchcore_simple(save_path="./saved_models"):
    """
    Train PatchCore model using a simplified approach.
    This avoids Lightning's symlink issues on Windows.
    """
    print("\n" + "=" * 60)
    print("  PATCHCORE TRAINING (Windows Compatible)")
    print("=" * 60)
    
    from anomalib.models import Patchcore
    from anomalib.data import MVTecAD
    
    # Paths
    root_path = Path(__file__).parent.parent / "Data"
    save_dir = Path(__file__).parent / "saved_models"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nDataset path: {root_path}")
    print(f"Save directory: {save_dir}")
    
    # Create model with adjusted parameters for small dataset
    print("\n1. Creating PatchCore model...")
    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        coreset_sampling_ratio=0.01,  # Smaller ratio for small dataset
        num_neighbors=9,
    )
    print("   Model created successfully!")
    
    # Create datamodule
    print("\n2. Loading dataset...")
    datamodule = MVTecAD(
        root=str(root_path),
        category="screw",
        train_batch_size=32,
        eval_batch_size=32,
        num_workers=0,
    )
    datamodule.setup()
    print(f"   Train samples: {len(datamodule.train_dataloader().dataset)}")
    print(f"   Test samples: {len(datamodule.test_dataloader().dataset)}")
    
    # Use Lightning Trainer with minimal settings
    print("\n3. Training model...")
    from lightning.pytorch import Trainer
    from lightning.pytorch.callbacks import TQDMProgressBar
    
    # Create trainer with minimal settings to avoid symlink issues
    trainer = Trainer(
        accelerator="auto",
        devices=1,
        max_epochs=1,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=True,
        logger=False,  # Disable logging to avoid directory issues
        default_root_dir=str(save_dir),
    )
    
    # Fit the model
    trainer.fit(model=model, datamodule=datamodule)
    print("   Training completed!")
    
    # Save the model manually
    print("\n4. Saving model...")
    model_path = save_dir / "patchcore_screw_model.pt"
    
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_name": "Patchcore",
        "backbone": "wide_resnet50_2",
        "threshold": 0.5,
        "config": {
            "layers": ["layer2", "layer3"],
            "coreset_sampling_ratio": 0.1,
            "num_neighbors": 9,
        }
    }, model_path)
    
    print(f"   Model saved to: {model_path}")
    
    # Test the model
    print("\n5. Testing model...")
    trainer.test(model=model, datamodule=datamodule)
    
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    
    return model_path


if __name__ == "__main__":
    try:
        model_path = train_patchcore_simple()
        print(f"\nModel saved at: {model_path}")
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
