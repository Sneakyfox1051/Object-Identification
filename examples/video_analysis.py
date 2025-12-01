#!/usr/bin/env python3
"""
Video Analysis Script
Analyze video files and save detection results
"""

import sys
import os
import argparse
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from object_detector import ObjectDetector
from object_tracker import ObjectTracker
from video_processor import VideoProcessor
from utils import setup_logging, save_detection_results

def main():
    """Run video analysis."""
    parser = argparse.ArgumentParser(description='Video Analysis with Object Detection')
    parser.add_argument('--video', type=str, required=True,
                       help='Path to input video file')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                       help='YOLO model path')
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='Confidence threshold')
    parser.add_argument('--track', action='store_true',
                       help='Enable object tracking')
    parser.add_argument('--save', action='store_true',
                       help='Save output video')
    parser.add_argument('--output', type=str, default='analysis_output',
                       help='Output directory')
    
    args = parser.parse_args()
    
    print("🎬 Video Analysis with Object Detection")
    print("=" * 50)
    print(f"Video: {args.video}")
    print(f"Model: {args.model}")
    print(f"Confidence: {args.confidence}")
    print(f"Tracking: {'Enabled' if args.track else 'Disabled'}")
    print(f"Save Output: {'Yes' if args.save else 'No'}")
    print("=" * 50)
    
    # Setup logging
    setup_logging(log_level="INFO")
    
    try:
        # Initialize detector
        detector = ObjectDetector(
            model_path=args.model,
            confidence_threshold=args.confidence
        )
        
        # Initialize tracker if requested
        tracker = ObjectTracker() if args.track else None
        
        # Initialize video processor
        processor = VideoProcessor(
            source=args.video,
            detector=detector,
            tracker=tracker,
            save_output=args.save,
            output_dir=args.output
        )
        
        # Start processing
        processor.process()
        
    except KeyboardInterrupt:
        print("\n⏹️  Analysis stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
