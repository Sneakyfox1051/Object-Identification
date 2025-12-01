#!/usr/bin/env python3
"""
Real-time Object Detection and Tracking System | 2025
Developed using Python, OpenCV, and YOLOv8

This system provides:
- Real-time object detection using YOLOv8
- Object tracking across frames
- Custom dataset support
- Live video stream processing
- Bounding box visualization
"""

import cv2
import numpy as np
import argparse
import time
from pathlib import Path
from object_detector import ObjectDetector
from object_tracker import ObjectTracker
from video_processor import VideoProcessor
from utils import setup_logging, create_output_directory

def main():
    """Main function to run the object detection and tracking system."""
    parser = argparse.ArgumentParser(description='Real-time Object Detection and Tracking System')
    parser.add_argument('--source', type=str, default='0', 
                       help='Video source (0 for webcam, path for video file)')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                       help='YOLO model path or name')
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='Confidence threshold for detections')
    parser.add_argument('--iou', type=float, default=0.45,
                       help='IoU threshold for NMS')
    parser.add_argument('--track', action='store_true',
                       help='Enable object tracking')
    parser.add_argument('--save', action='store_true',
                       help='Save output video')
    parser.add_argument('--output', type=str, default='output',
                       help='Output directory for saved files')
    
    args = parser.parse_args()
    
    # Setup logging and output directory
    setup_logging()
    output_dir = create_output_directory(args.output)
    
    print("🚀 Starting Real-time Object Detection and Tracking System")
    print("=" * 60)
    
    try:
        # Initialize components
        detector = ObjectDetector(
            model_path=args.model,
            confidence_threshold=args.confidence,
            iou_threshold=args.iou
        )
        
        tracker = ObjectTracker() if args.track else None
        
        # Initialize video processor
        processor = VideoProcessor(
            source=args.source,
            detector=detector,
            tracker=tracker,
            save_output=args.save,
            output_dir=output_dir
        )
        
        # Start processing
        processor.process()
        
    except KeyboardInterrupt:
        print("\n⏹️  Processing stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        print("🏁 System shutdown complete")

if __name__ == "__main__":
    main()
