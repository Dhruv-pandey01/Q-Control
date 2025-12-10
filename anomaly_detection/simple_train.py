"""
Simple training script for testing.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

def main():
    print("Starting simple training test...")
    
    # Test imports
    print("1. Testing imports...")
    try:
        from anomalib.data import MVTecAD
        from anomalib import TaskType
        from anomalib.models import Patchcore
        from anomalib.engine import Engine
        print("   Imports OK")
    except ImportError as e:
        print(f"   Import error: {e}")
        return
    
    # Test data module creation
    print("2. Testing data module...")
    try:
        root_path = Path(__file__).parent.parent / "Data"
        print(f"   Root path: {root_path}")
        
        datamodule = MVTecAD(
            root=str(root_path),
            category="screw",
            train_batch_size=8,
            eval_batch_size=8,
            num_workers=0,  # Use 0 to avoid multiprocessing issues
        )
        datamodule.setup()
        print("   Data module OK")
    except Exception as e:
        print(f"   Data module error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Test model creation
    print("3. Testing model creation...")
    try:
        model = Patchcore(
            backbone="wide_resnet50_2",
            layers=["layer2", "layer3"],
            coreset_sampling_ratio=0.1,
            num_neighbors=9,
        )
        print("   Model OK")
    except Exception as e:
        print(f"   Model error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Test engine creation
    print("4. Testing engine...")
    try:
        # Disable checkpointing to avoid Windows symlink issues
        engine = Engine(
            accelerator="auto",
            devices=1,
            max_epochs=1,
            enable_checkpointing=False,
            default_root_dir="./results",
        )
        print("   Engine OK")
    except Exception as e:
        print(f"   Engine error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Run training
    print("5. Starting training...")
    try:
        engine.fit(model=model, datamodule=datamodule)
        print("   Training completed!")
    except Exception as e:
        print(f"   Training error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\nAll tests passed!")


if __name__ == "__main__":
    main()
