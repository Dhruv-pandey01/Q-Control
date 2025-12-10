"""
Test script to verify all components of the anomaly detection project.
"""

import sys
import os
from pathlib import Path

# Fix Windows console encoding
if sys.platform == 'win32':
    os.environ['PYTHONIOENCODING'] = 'utf-8'

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

def test_config():
    """Test configuration module."""
    print("\n" + "=" * 50)
    print("TEST 1: Configuration")
    print("=" * 50)
    
    try:
        from config import data_config, model_config, training_config, inference_config
        print("[OK] Config imported successfully")
        print(f"   Data path: {data_config.root_path}")
        print(f"   Model: {model_config.model_name}")
        print(f"   Backbone: {model_config.backbone}")
        print(f"   Batch size: {training_config.batch_size}")
        return True
    except Exception as e:
        print(f"[FAIL] Config test failed: {e}")
        return False


def test_data_module():
    """Test data module."""
    print("\n" + "=" * 50)
    print("TEST 2: Data Module")
    print("=" * 50)
    
    try:
        from models import ScrewDataModule
        dm = ScrewDataModule()
        counts = dm.get_sample_counts()
        print("[OK] Data module loaded successfully")
        print(f"   Train samples: {counts['train_total']}")
        print(f"   Test samples: {counts['test_total']}")
        
        # Test dataset loading
        train_ds = dm.get_train_dataset()
        test_ds = dm.get_test_dataset()
        print(f"   Train dataset size: {len(train_ds)}")
        print(f"   Test dataset size: {len(test_ds)}")
        return True
    except Exception as e:
        print(f"[FAIL] Data module test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_utils():
    """Test utility functions."""
    print("\n" + "=" * 50)
    print("TEST 3: Utilities")
    print("=" * 50)
    
    try:
        from utils import get_image_paths, validate_image_path
        from config import data_config
        
        # Test get_image_paths
        train_path = data_config.train_path
        images = get_image_paths(train_path)
        print("[OK] Utils imported successfully")
        print(f"   Found {len(images)} training images")
        
        # Test validate_image_path
        if images:
            valid = validate_image_path(images[0])
            print(f"   Image validation: {'[OK] Valid' if valid else '[FAIL] Invalid'}")
        return True
    except Exception as e:
        print(f"[FAIL] Utils test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_visualization():
    """Test visualization module."""
    print("\n" + "=" * 50)
    print("TEST 4: Visualization")
    print("=" * 50)
    
    try:
        from views import VisualizationHelper
        viz = VisualizationHelper()
        print("[OK] Visualization helper created successfully")
        print(f"   Output directory: {viz.output_dir}")
        return True
    except Exception as e:
        print(f"[FAIL] Visualization test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_controllers():
    """Test controller imports."""
    print("\n" + "=" * 50)
    print("TEST 5: Controllers")
    print("=" * 50)
    
    try:
        from controllers import TrainingController, EvaluationController, InferenceController
        
        # Test TrainingController
        tc = TrainingController()
        summary = tc.get_data_summary()
        print("[OK] TrainingController created successfully")
        print(f"   Data summary available: {bool(summary)}")
        
        # Test InferenceController
        ic = InferenceController()
        print("[OK] InferenceController created successfully")
        print(f"   Model loaded: {ic.is_model_loaded}")
        
        # Test EvaluationController
        ec = EvaluationController()
        print("[OK] EvaluationController created successfully")
        
        return True
    except Exception as e:
        print(f"[FAIL] Controllers test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_creation():
    """Test model creation (without training)."""
    print("\n" + "=" * 50)
    print("TEST 6: Model Creation")
    print("=" * 50)
    
    try:
        from models import AnomalyModelManager
        
        manager = AnomalyModelManager()
        model = manager.get_model()
        print("[OK] Model created successfully")
        print(f"   Model name: {manager.model_name}")
        print(f"   Backbone: {manager.backbone}")
        print(f"   Model type: {type(model).__name__}")
        return True
    except Exception as e:
        print(f"[FAIL] Model creation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("  ANOMALY DETECTION PROJECT - COMPONENT TESTS")
    print("=" * 60)
    
    results = []
    
    results.append(("Config", test_config()))
    results.append(("Data Module", test_data_module()))
    results.append(("Utils", test_utils()))
    results.append(("Visualization", test_visualization()))
    results.append(("Controllers", test_controllers()))
    results.append(("Model Creation", test_model_creation()))
    
    # Summary
    print("\n" + "=" * 60)
    print("  TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for _, r in results if r)
    total = len(results)
    
    for name, result in results:
        status = "[OK] PASSED" if result else "[FAIL] FAILED"
        print(f"  {name}: {status}")
    
    print(f"\n  Total: {passed}/{total} tests passed")
    print("=" * 60)
    
    return all(r for _, r in results)


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
