#!/usr/bin/env python3
"""
Setup script for Real-time Object Detection and Tracking System
"""

import subprocess
import sys
import os
from pathlib import Path

# Fix for PyTorch 2.6+ weights_only security feature
try:
    import torch
    import ultralytics.nn.tasks
    safe_classes = [
        ultralytics.nn.tasks.DetectionModel,
        torch.nn.modules.container.Sequential,
        torch.nn.modules.conv.Conv2d,
        torch.nn.modules.batchnorm.BatchNorm2d,
        torch.nn.modules.activation.SiLU,
        torch.nn.modules.activation.ReLU,
        torch.nn.modules.pooling.MaxPool2d,
        torch.nn.modules.upsampling.Upsample,
    ]
    torch.serialization.add_safe_globals(safe_classes)
except (ImportError, AttributeError):
    pass

def install_requirements():
    """Install required packages."""
    print("📦 Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False

def download_yolo_model():
    """Download YOLOv8 model."""
    print("🤖 Downloading YOLOv8 model...")
    try:
        from ultralytics import YOLO
        model = YOLO('yolov8n.pt')
        print("✅ YOLOv8 model downloaded successfully")
        return True
    except Exception as e:
        print(f"❌ Failed to download YOLOv8 model: {e}")
        return False

def create_directories():
    """Create necessary directories."""
    print("📁 Creating directories...")
    directories = ['output', 'logs', 'examples']
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
    print("✅ Directories created successfully")

def main():
    """Main setup function."""
    print("🚀 Setting up Real-time Object Detection and Tracking System")
    print("=" * 60)
    
    # Install requirements
    if not install_requirements():
        return False
    
    # Create directories
    create_directories()
    
    # Download YOLO model
    if not download_yolo_model():
        return False
    
    print("\n🎉 Setup completed successfully!")
    print("\n📖 Quick Start Guide:")
    print("1. Run webcam demo: python main.py")
    print("2. Run with video file: python main.py --source path/to/video.mp4")
    print("3. Enable tracking: python main.py --track")
    print("4. Try examples: python examples/webcam_demo.py")
    
    return True

if __name__ == "__main__":
    main()
