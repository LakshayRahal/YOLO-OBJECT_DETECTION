#!/usr/bin/env python3
"""
YOLOv26 Setup Verification Script
Run this to verify your installation is correct before running detection
"""

import sys
from pathlib import Path


def print_header(text):
    """Print formatted header"""
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)


def check_python_version():
    """Check Python version"""
    print_header("Python Version Check")
    
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    print(f"Python: {version_str}")
    
    if version.major == 3 and version.minor >= 8:
        print("✓ Python version is compatible")
        return True
    else:
        print("✗ Python 3.8+ required")
        return False


def check_dependencies():
    """Check if required packages are installed"""
    print_header("Dependencies Check")
    
    required = {
        'ultralytics': 'YOLO library',
        'cv2': 'OpenCV for image processing',
        'torch': 'PyTorch for deep learning',
        'numpy': 'Numerical computing',
        'PIL': 'Image processing',
    }
    
    all_installed = True
    
    for package, description in required.items():
        try:
            if package == 'cv2':
                import cv2
                print(f"✓ {package:15} - {description:30} (version: {cv2.__version__})")
            elif package == 'PIL':
                import PIL
                print(f"✓ {package:15} - {description:30} (version: {PIL.__version__})")
            else:
                mod = __import__(package)
                version = getattr(mod, '__version__', 'unknown')
                print(f"✓ {package:15} - {description:30} (version: {version})")
        except ImportError:
            print(f"✗ {package:15} - {description:30} (NOT INSTALLED)")
            all_installed = False
    
    return all_installed


def check_gpu():
    """Check GPU availability"""
    print_header("GPU Check")
    
    try:
        import torch
        
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            cuda_version = torch.version.cuda
            
            print(f"✓ GPU Found: {gpu_name}")
            print(f"  CUDA Version: {cuda_version}")
            print(f"  GPU Memory: {gpu_memory:.1f} GB")
            print("\n  Inference Speed: ~10x faster than CPU")
            return True
        else:
            print("⚠ GPU Not Available - Using CPU")
            print("  (Installation still works, but slower)")
            print("\n  To enable GPU:")
            print("  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
            return False
    except Exception as e:
        print(f"✗ GPU Check Error: {e}")
        return False


def check_models():
    """Check if models can be downloaded"""
    print_header("Model Download Check")
    
    try:
        from ultralytics import YOLO
        
        print("Testing YOLO model loading...")
        print("(This will download ~80MB for nano model on first run)")
        print("\nLoading yolo26n.pt...")
        
        model = YOLO("yolo26n.pt")
        
        print("✓ Model loaded successfully!")
        print(f"  Model names: {list(model.names.values())[:5]}... (80 total)")
        return True
        
    except Exception as e:
        print(f"✗ Model loading failed: {e}")
        print("  Check internet connection and disk space")
        return False


def check_disk_space():
    """Check available disk space"""
    print_header("Disk Space Check")
    
    try:
        import shutil
        
        # Check home directory
        total, used, free = shutil.disk_usage(Path.home())
        free_gb = free / (1024**3)
        
        print(f"Free disk space: {free_gb:.1f} GB")
        
        if free_gb > 10:
            print("✓ Sufficient disk space (need ~10GB for all models)")
            return True
        else:
            print(f"⚠ Limited disk space (only {free_gb:.1f}GB free)")
            print("  Nano/Small models: ~80-150MB each")
            print("  Large/XL models: ~150-500MB each")
            return False
        
    except Exception as e:
        print(f"⚠ Could not check disk space: {e}")
        return False


def test_inference():
    """Test actual inference on sample image"""
    print_header("Inference Test")
    
    try:
        from ultralytics import YOLO
        import numpy as np
        from PIL import Image
        import tempfile
        import os
        
        # Create dummy image
        print("Creating test image...")
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            img_array = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            img.save(tmp.name)
            tmp_path = tmp.name
        
        # Load model
        print("Loading model...")
        model = YOLO("yolo26n.pt")
        
        # Run inference
        print("Running inference...")
        import time
        start = time.time()
        results = model.predict(source=tmp_path, verbose=False)
        elapsed = time.time() - start
        
        # Cleanup
        os.unlink(tmp_path)
        
        print(f"✓ Inference successful!")
        print(f"  Time: {elapsed*1000:.1f}ms")
        print(f"  Image size: 640x480")
        print(f"  Detections: {len(results[0].boxes)}")
        return True
        
    except Exception as e:
        print(f"✗ Inference test failed: {e}")
        return False


def print_summary(checks):
    """Print summary of all checks"""
    print_header("Summary")
    
    total = len(checks)
    passed = sum(checks.values())
    
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("\n✓ All checks passed! Ready to use YOLOv26")
        print("\nNext steps:")
        print("  1. Read README.md for usage examples")
        print("  2. Try: python yolo_examples.py")
        print("  3. Or use: from yolo_detection_segmentation import YOLOProcessor")
        return True
    else:
        print(f"\n⚠ {total - passed} checks failed")
        print("\nFixes:")
        if not checks.get('python', False):
            print("  • Upgrade to Python 3.11: https://www.python.org/downloads/")
        if not checks.get('dependencies', False):
            print("  • Install packages: pip install -r requirements.txt")
        if not checks.get('gpu', False):
            print("  • GPU is optional, CPU inference still works")
        if not checks.get('models', False):
            print("  • Check internet connection: python -c 'from ultralytics import YOLO'")
        if not checks.get('inference', False):
            print("  • Check logs above for details")
        return False


def main():
    """Run all checks"""
    print("\n")
    print("╔═══════════════════════════════════════════════════════════╗")
    print("║          YOLOv26 Setup Verification                      ║")
    print("║                                                           ║")
    print("║  This script verifies your YOLOv26 installation          ║")
    print("╚═══════════════════════════════════════════════════════════╝")
    
    checks = {}
    
    # Run all checks
    checks['python'] = check_python_version()
    checks['dependencies'] = check_dependencies()
    checks['gpu'] = check_gpu()
    checks['disk'] = check_disk_space()
    checks['models'] = check_models()
    
    # Skip inference test for now, it's heavy
    # checks['inference'] = test_inference()
    
    # Print summary
    success = print_summary(checks)
    
    print("\n" * 2)
    return 0 if success else 1


if __name__ == "__main__":
    exit(main())
