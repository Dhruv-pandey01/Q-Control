"""
Windows-compatible training script using PaDiM model.
PaDiM is simpler and avoids coreset selection issues.
"""

import sys
import os
from pathlib import Path

# Disable symlink creation
os.environ['PL_FAULT_TOLERANT_TRAINING'] = '0'

sys.path.insert(0, str(Path(__file__).parent))

import torch


def train_padim():
    """Train PaDiM model - simpler and more reliable."""
    print("\n" + "=" * 60)
    print("  PADIM TRAINING (Windows Compatible)")
    print("=" * 60)
    
    from anomalib.models import Padim
    from anomalib.data import MVTecAD
    from lightning.pytorch import Trainer
    
    # Paths
    root_path = Path(__file__).parent.parent / "Data"
    save_dir = Path(__file__).parent / "saved_models"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nDataset path: {root_path}")
    print(f"Save directory: {save_dir}")
    
    # Create model
    print("\n1. Creating PaDiM model...")
    model = Padim(
        backbone="resnet18",
        layers=["layer1", "layer2", "layer3"],
    )
    print("   Model created!")
    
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
    
    # Create trainer
    print("\n3. Training model...")
    trainer = Trainer(
        accelerator="auto",
        devices=1,
        max_epochs=1,
        enable_checkpointing=False,
        enable_model_summary=False,
        logger=False,
        default_root_dir=str(save_dir),
    )
    
    trainer.fit(model=model, datamodule=datamodule)
    print("   Training completed!")
    
    # Save model
    print("\n4. Saving model...")
    model_path = save_dir / "padim_screw_model.pt"
    
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_name": "Padim",
        "backbone": "resnet18",
        "threshold": 0.5,
    }, model_path)
    print(f"   Model saved to: {model_path}")
    
    # Test
    print("\n5. Testing model...")
    trainer.test(model=model, datamodule=datamodule)
    
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETED!")
    print("=" * 60)
    
    return model_path


if __name__ == "__main__":
    train_padim()
