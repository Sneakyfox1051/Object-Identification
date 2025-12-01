#!/usr/bin/env python3
"""
Video File Object Detection Script
Process video files for object detection and tracking
"""

import cv2
import numpy as np
import argparse
import time
from pathlib import Path
from object_detector import ObjectDetector
from object_tracker import ObjectTracker
from utils import setup_logging, create_output_directory

def process_video(video_path, model_path='yolov8n.pt', confidence=0.5, 
                 enable_tracking=False, save_output=True, output_dir="video_output"):
    """
    Process a video file for object detection and tracking.
    
    Args:
        video_path: Path to input video file
        model_path: YOLO model path
        confidence: Confidence threshold
        enable_tracking: Enable object tracking
        save_output: Save processed video
        output_dir: Output directory
    """
    
    print("🎬 Video Object Detection and Tracking")
    print("=" * 50)
    print(f"Video: {video_path}")
    print(f"Model: {model_path}")
    print(f"Confidence: {confidence}")
    print(f"Tracking: {'Enabled' if enable_tracking else 'Disabled'}")
    print(f"Save Output: {'Yes' if save_output else 'No'}")
    print("=" * 50)
    
    # Setup logging
    setup_logging()
    
    # Create output directory
    if save_output:
        output_path = create_output_directory(output_dir)
    else:
        output_path = None
    
    try:
        # Initialize detector
        print("🤖 Loading YOLO model...")
        detector = ObjectDetector(
            model_path=model_path,
            confidence_threshold=confidence,
            iou_threshold=0.45
        )
        print("✅ Model loaded successfully")
        
        # Initialize tracker if enabled
        tracker = None
        if enable_tracking:
            print("🎯 Initializing object tracker...")
            tracker = ObjectTracker(tracker_type='CSRT')
            print("✅ Tracker initialized")
        
        # Open video file
        print(f"📹 Opening video: {video_path}")
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"❌ Error: Could not open video file {video_path}")
            return False
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📊 Video Properties:")
        print(f"   Resolution: {width}x{height}")
        print(f"   FPS: {fps}")
        print(f"   Total Frames: {total_frames}")
        print(f"   Duration: {total_frames/fps:.2f} seconds")
        
        # Setup video writer if saving output
        writer = None
        if save_output and output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            output_video_path = output_path / f"detected_{Path(video_path).stem}.mp4"
            writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
            print(f"💾 Output will be saved to: {output_video_path}")
        
        # Process video
        print("\n🎥 Starting video processing...")
        print("Press 'q' to quit, 's' to save screenshot, 'p' to pause")
        
        frame_count = 0
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("📹 End of video reached")
                break
            
            # Perform detection
            detections = detector.detect(frame)
            
            # Update tracking if enabled
            if tracker:
                tracked_objects = tracker.update(frame, detections)
                display_objects = tracked_objects
            else:
                display_objects = detections
            
            # Draw detections
            frame = draw_detections(frame, display_objects)
            
            # Draw info panel
            frame = draw_info_panel(frame, frame_count, fps, len(display_objects), 
                                  tracker.get_object_count() if tracker else 0)
            
            # Save frame if writer is available
            if writer:
                writer.write(frame)
            
            # Display frame
            cv2.imshow('Video Object Detection & Tracking', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("⏹️  Processing stopped by user")
                break
            elif key == ord('s'):
                # Save screenshot
                if output_path:
                    screenshot_path = output_path / f"screenshot_{frame_count}.jpg"
                    cv2.imwrite(str(screenshot_path), frame)
                    print(f"📸 Screenshot saved: {screenshot_path}")
            elif key == ord('p'):
                # Pause
                print("⏸️  Paused. Press any key to continue...")
                cv2.waitKey(0)
            
            frame_count += 1
            
            # Show progress
            if frame_count % 30 == 0:  # Every 30 frames
                progress = (frame_count / total_frames) * 100
                print(f"📊 Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)")
        
        # Calculate final statistics
        elapsed_time = time.time() - start_time
        avg_fps = frame_count / elapsed_time if elapsed_time > 0 else 0
        
        print(f"\n📊 Processing Complete!")
        print(f"   Frames processed: {frame_count}")
        print(f"   Total time: {elapsed_time:.2f} seconds")
        print(f"   Average FPS: {avg_fps:.2f}")
        print(f"   Detection speed: {elapsed_time/frame_count*1000:.1f} ms per frame")
        
        if save_output and output_path:
            print(f"   Output saved to: {output_path}")
        
        return True
        
    except KeyboardInterrupt:
        print("\n⏹️  Processing interrupted by user")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False
    finally:
        # Cleanup
        if cap:
            cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

def draw_detections(frame, detections):
    """Draw bounding boxes and labels on frame."""
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 0, 128), (255, 165, 0)
    ]
    
    for i, detection in enumerate(detections):
        x1, y1, x2, y2 = detection['bbox']
        confidence = detection['confidence']
        class_name = detection['class_name']
        
        # Get color for this detection
        color = colors[i % len(colors)]
        
        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Prepare label
        label = f"{class_name}: {confidence:.2f}"
        if 'object_id' in detection:
            label = f"ID:{detection['object_id']} {label}"
        
        # Draw label background
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                     (x1 + label_size[0], y1), color, -1)
        
        # Draw label text
        cv2.putText(frame, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return frame

def draw_info_panel(frame, frame_count, fps, detection_count, tracked_count):
    """Draw information panel on frame."""
    # Create info panel
    panel_height = 80
    panel = np.zeros((panel_height, frame.shape[1], 3), dtype=np.uint8)
    panel[:] = (0, 0, 0)  # Black background
    
    # Add text information
    info_text = [
        f"Frame: {frame_count}",
        f"FPS: {fps}",
        f"Detections: {detection_count}",
        f"Tracked: {tracked_count}"
    ]
    
    for i, text in enumerate(info_text):
        y_pos = 20 + i * 15
        cv2.putText(panel, text, (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Combine panel with frame
    result = np.vstack([panel, frame])
    return result

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Video Object Detection and Tracking')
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
    parser.add_argument('--output', type=str, default='video_output',
                       help='Output directory')
    
    args = parser.parse_args()
    
    # Check if video file exists
    if not Path(args.video).exists():
        print(f"❌ Error: Video file not found: {args.video}")
        return
    
    # Process video
    success = process_video(
        video_path=args.video,
        model_path=args.model,
        confidence=args.confidence,
        enable_tracking=args.track,
        save_output=args.save,
        output_dir=args.output
    )
    
    if success:
        print("🎉 Video processing completed successfully!")
    else:
        print("❌ Video processing failed!")

if __name__ == "__main__":
    main()
