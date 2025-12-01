#!/usr/bin/env python3
"""
Webcam Demo Script
Simple demonstration of real-time object detection using webcam
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from object_detector import ObjectDetector
from video_processor import VideoProcessor
from utils import setup_logging

def main():
    """Run webcam demo."""
    print("🎥 Webcam Object Detection Demo")
    print("=" * 40)
    print("Press 'q' to quit, 's' to save screenshot")
    print("=" * 40)
    
    # Setup logging
    setup_logging(log_level="INFO")
    
    try:
        # Initialize detector with default settings
        detector = ObjectDetector(
            model_path='yolov8n.pt',
            confidence_threshold=0.5,
            iou_threshold=0.45
        )
        
        # Initialize video processor
        processor = VideoProcessor(
            source='0',  # Webcam
            detector=detector,
            save_output=False
        )
        
        # Start processing
        processor.process()
        
    except KeyboardInterrupt:
        print("\n⏹️  Demo stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
