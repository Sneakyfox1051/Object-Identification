#!/usr/bin/env python3
"""
Simple test script for video object detection
"""

import cv2
import numpy as np
from object_detector import ObjectDetector
from utils import setup_logging

def create_test_video():
    """Create a simple test video with moving objects."""
    print("🎬 Creating test video...")
    
    # Video properties
    width, height = 640, 480
    fps = 30
    duration = 10  # seconds
    total_frames = fps * duration
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('test_video.mp4', fourcc, fps, (width, height))
    
    for frame_num in range(total_frames):
        # Create frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (50, 50, 50)  # Dark gray background
        
        # Add moving rectangles (simulating objects)
        t = frame_num / fps
        
        # Moving rectangle 1 (red)
        x1 = int(50 + 200 * np.sin(t * 0.5))
        y1 = int(100 + 50 * np.cos(t * 0.3))
        cv2.rectangle(frame, (x1, y1), (x1 + 80, y1 + 60), (0, 0, 255), -1)
        cv2.putText(frame, "Object 1", (x1, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Moving rectangle 2 (green)
        x2 = int(300 + 150 * np.cos(t * 0.4))
        y2 = int(200 + 80 * np.sin(t * 0.6))
        cv2.rectangle(frame, (x2, y2), (x2 + 100, y2 + 80), (0, 255, 0), -1)
        cv2.putText(frame, "Object 2", (x2, y2 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Moving circle (blue)
        x3 = int(400 + 100 * np.sin(t * 0.8))
        y3 = int(150 + 100 * np.cos(t * 0.2))
        cv2.circle(frame, (x3, y3), 40, (255, 0, 0), -1)
        cv2.putText(frame, "Object 3", (x3 - 30, y3 - 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Add frame counter
        cv2.putText(frame, f"Frame: {frame_num}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Time: {t:.1f}s", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        out.write(frame)
    
    out.release()
    print("✅ Test video created: test_video.mp4")
    return 'test_video.mp4'

def test_detection_on_video(video_path):
    """Test object detection on video."""
    print(f"🔍 Testing detection on: {video_path}")
    
    # Setup logging
    setup_logging()
    
    # Initialize detector
    detector = ObjectDetector(
        model_path='yolov8n.pt',
        confidence_threshold=0.3,  # Lower threshold for better detection
        iou_threshold=0.45
    )
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Could not open video: {video_path}")
        return
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"📊 Video: {width}x{height} @ {fps} FPS")
    print("Press 'q' to quit, 's' to save screenshot")
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect objects
        detections = detector.detect(frame)
        
        # Draw detections
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            confidence = detection['confidence']
            class_name = detection['class_name']
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            cv2.putText(frame, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Add frame info
        cv2.putText(frame, f"Frame: {frame_count}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Detections: {len(detections)}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show frame
        cv2.imshow('Object Detection Test', frame)
        
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite(f'screenshot_{frame_count}.jpg', frame)
            print(f"📸 Screenshot saved: screenshot_{frame_count}.jpg")
        
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()
    print(f"✅ Processed {frame_count} frames")

def main():
    """Main function."""
    print("🎯 Video Object Detection Test")
    print("=" * 40)
    
    # Create test video
    video_path = create_test_video()
    
    # Test detection
    test_detection_on_video(video_path)
    
    print("\n🎉 Test completed!")
    print("\n📖 Next steps:")
    print("1. Use your own video: python video_detection.py --video your_video.mp4")
    print("2. Enable tracking: python video_detection.py --video your_video.mp4 --track")
    print("3. Save output: python video_detection.py --video your_video.mp4 --save")

if __name__ == "__main__":
    main()
