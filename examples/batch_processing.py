#!/usr/bin/env python3
"""
Batch Processing Script
Process multiple videos in batch mode
"""

import sys
import os
import argparse
from pathlib import Path
import time
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from object_detector import ObjectDetector
from object_tracker import ObjectTracker
from video_processor import VideoProcessor
from utils import setup_logging, create_output_directory

def process_video(video_path: str, detector: ObjectDetector, 
                 tracker: ObjectTracker, output_dir: Path, 
                 save_output: bool = True) -> bool:
    """Process a single video file."""
    try:
        print(f"🎬 Processing: {video_path}")
        
        # Create output subdirectory for this video
        video_name = Path(video_path).stem
        video_output_dir = output_dir / video_name
        video_output_dir.mkdir(exist_ok=True)
        
        # Initialize video processor
        processor = VideoProcessor(
            source=video_path,
            detector=detector,
            tracker=tracker,
            save_output=save_output,
            output_dir=str(video_output_dir)
        )
        
        # Process video
        processor.process()
        
        print(f"✅ Completed: {video_path}")
        return True
        
    except Exception as e:
        print(f"❌ Error processing {video_path}: {e}")
        return False

def main():
    """Run batch processing."""
    parser = argparse.ArgumentParser(description='Batch Video Processing')
    parser.add_argument('--input-dir', type=str, required=True,
                       help='Directory containing input videos')
    parser.add_argument('--output-dir', type=str, default='batch_output',
                       help='Output directory for processed videos')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                       help='YOLO model path')
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='Confidence threshold')
    parser.add_argument('--track', action='store_true',
                       help='Enable object tracking')
    parser.add_argument('--extensions', nargs='+', 
                       default=['.mp4', '.avi', '.mov', '.mkv'],
                       help='Video file extensions to process')
    
    args = parser.parse_args()
    
    print("📁 Batch Video Processing")
    print("=" * 50)
    print(f"Input Directory: {args.input_dir}")
    print(f"Output Directory: {args.output_dir}")
    print(f"Model: {args.model}")
    print(f"Confidence: {args.confidence}")
    print(f"Tracking: {'Enabled' if args.track else 'Disabled'}")
    print(f"Extensions: {args.extensions}")
    print("=" * 50)
    
    # Setup logging
    setup_logging(log_level="INFO")
    
    # Create output directory
    output_dir = create_output_directory(args.output_dir)
    
    # Find video files
    input_path = Path(args.input_dir)
    if not input_path.exists():
        print(f"❌ Input directory does not exist: {args.input_dir}")
        return
    
    video_files = []
    for ext in args.extensions:
        video_files.extend(input_path.glob(f"*{ext}"))
        video_files.extend(input_path.glob(f"*{ext.upper()}"))
    
    if not video_files:
        print(f"❌ No video files found in {args.input_dir}")
        return
    
    print(f"📹 Found {len(video_files)} video files to process")
    
    try:
        # Initialize detector and tracker
        detector = ObjectDetector(
            model_path=args.model,
            confidence_threshold=args.confidence
        )
        
        tracker = ObjectTracker() if args.track else None
        
        # Process each video
        successful = 0
        failed = 0
        start_time = time.time()
        
        for i, video_path in enumerate(video_files, 1):
            print(f"\n[{i}/{len(video_files)}] Processing: {video_path.name}")
            
            if process_video(str(video_path), detector, tracker, output_dir, True):
                successful += 1
            else:
                failed += 1
        
        # Print summary
        elapsed_time = time.time() - start_time
        print(f"\n📊 Batch Processing Summary")
        print("=" * 30)
        print(f"Total videos: {len(video_files)}")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")
        print(f"Total time: {elapsed_time:.2f} seconds")
        print(f"Average time per video: {elapsed_time/len(video_files):.2f} seconds")
        print(f"Output directory: {output_dir}")
        
    except KeyboardInterrupt:
        print("\n⏹️  Batch processing stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
