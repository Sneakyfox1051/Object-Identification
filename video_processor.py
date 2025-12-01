"""
Video Processing Module
Handles video input, processing, and output
"""

import cv2
import numpy as np
import time
from typing import Optional, Tuple
import logging
from pathlib import Path
from object_detector import ObjectDetector
from object_tracker import ObjectTracker

class VideoProcessor:
    """Main video processing class for real-time object detection and tracking."""
    
    def __init__(self, source: str, detector: ObjectDetector, 
                 tracker: Optional[ObjectTracker] = None,
                 save_output: bool = False,
                 output_dir: str = "output"):
        """
        Initialize video processor.
        
        Args:
            source: Video source (0 for webcam, path for video file)
            detector: Object detector instance
            tracker: Object tracker instance (optional)
            save_output: Whether to save output video
            output_dir: Output directory for saved files
        """
        self.source = source
        self.detector = detector
        self.tracker = tracker
        self.save_output = save_output
        self.output_dir = Path(output_dir)
        
        # Video capture
        self.cap = None
        self.video_writer = None
        
        # Processing statistics
        self.frame_count = 0
        self.fps = 0
        self.start_time = time.time()
        
        # Colors for different classes
        self.colors = self._generate_colors()
        
        logging.info(f"VideoProcessor initialized with source: {source}")
        logging.info(f"Tracking enabled: {tracker is not None}")
        logging.info(f"Save output: {save_output}")
    
    def _generate_colors(self) -> dict:
        """Generate distinct colors for different object classes."""
        np.random.seed(42)
        colors = {}
        class_names = self.detector.get_class_names()
        
        for class_id in class_names.keys():
            colors[class_id] = tuple(map(int, np.random.randint(0, 255, 3)))
        
        return colors
    
    def _initialize_capture(self) -> bool:
        """Initialize video capture from source."""
        try:
            if self.source.isdigit():
                # Webcam
                self.cap = cv2.VideoCapture(int(self.source))
                logging.info(f"Initialized webcam capture: {self.source}")
            else:
                # Video file
                self.cap = cv2.VideoCapture(self.source)
                logging.info(f"Initialized video file capture: {self.source}")
            
            if not self.cap.isOpened():
                logging.error(f"Failed to open video source: {self.source}")
                return False
            
            # Get video properties
            self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
            
            logging.info(f"Video properties: {self.width}x{self.height} @ {self.fps} FPS")
            return True
            
        except Exception as e:
            logging.error(f"Error initializing capture: {e}")
            return False
    
    def _initialize_writer(self) -> bool:
        """Initialize video writer for saving output."""
        if not self.save_output:
            return True
        
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            
            # Define codec and create VideoWriter
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            output_path = self.output_dir / f"output_{int(time.time())}.mp4"
            
            self.video_writer = cv2.VideoWriter(
                str(output_path),
                fourcc,
                self.fps,
                (self.width, self.height)
            )
            
            if not self.video_writer.isOpened():
                logging.error("Failed to initialize video writer")
                return False
            
            logging.info(f"Video writer initialized: {output_path}")
            return True
            
        except Exception as e:
            logging.error(f"Error initializing video writer: {e}")
            return False
    
    def _draw_detections(self, frame: np.ndarray, detections: list) -> np.ndarray:
        """Draw bounding boxes and labels on frame."""
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            confidence = detection['confidence']
            class_name = detection['class_name']
            class_id = detection['class_id']
            
            # Get color for this class
            color = self.colors.get(class_id, (0, 255, 0))
            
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
    
    def _draw_info_panel(self, frame: np.ndarray) -> np.ndarray:
        """Draw information panel on frame."""
        # Calculate current FPS
        current_time = time.time()
        if self.frame_count > 0:
            elapsed_time = current_time - self.start_time
            current_fps = self.frame_count / elapsed_time
        else:
            current_fps = 0
        
        # Draw info panel
        panel_height = 100
        panel = np.zeros((panel_height, frame.shape[1], 3), dtype=np.uint8)
        panel[:] = (0, 0, 0)  # Black background
        
        # Add text information
        info_text = [
            f"FPS: {current_fps:.1f}",
            f"Frame: {self.frame_count}",
            f"Detections: {len(self.detector.get_class_names())} classes available"
        ]
        
        if self.tracker:
            tracked_count = self.tracker.get_object_count()
            info_text.append(f"Tracked Objects: {tracked_count}")
        
        for i, text in enumerate(info_text):
            y_pos = 25 + i * 20
            cv2.putText(panel, text, (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Combine panel with frame
        result = np.vstack([panel, frame])
        return result
    
    def process(self):
        """Main processing loop."""
        # Initialize video capture
        if not self._initialize_capture():
            return
        
        # Initialize video writer if needed
        if not self._initialize_writer():
            return
        
        print("🎥 Starting video processing...")
        print("Press 'q' to quit, 's' to save screenshot, 'r' to reset tracking")
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    logging.warning("Failed to read frame")
                    break
                
                # Perform detection
                detections = self.detector.detect(frame)
                
                # Update tracking if enabled
                if self.tracker:
                    tracked_objects = self.tracker.update(frame, detections)
                    # Use tracked objects for display
                    display_objects = tracked_objects
                else:
                    display_objects = detections
                
                # Draw detections/tracking results
                frame = self._draw_detections(frame, display_objects)
                
                # Draw information panel
                frame = self._draw_info_panel(frame)
                
                # Save frame if writer is available
                if self.video_writer:
                    self.video_writer.write(frame)
                
                # Display frame
                cv2.imshow('Real-time Object Detection & Tracking', frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save screenshot
                    screenshot_path = self.output_dir / f"screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(str(screenshot_path), frame)
                    print(f"📸 Screenshot saved: {screenshot_path}")
                elif key == ord('r') and self.tracker:
                    # Reset tracking
                    self.tracker.reset()
                    print("🔄 Tracking reset")
                
                self.frame_count += 1
                
        except KeyboardInterrupt:
            logging.info("Processing interrupted by user")
        except Exception as e:
            logging.error(f"Processing error: {e}")
        finally:
            self._cleanup()
    
    def _cleanup(self):
        """Clean up resources."""
        if self.cap:
            self.cap.release()
        if self.video_writer:
            self.video_writer.release()
        cv2.destroyAllWindows()
        
        # Print final statistics
        elapsed_time = time.time() - self.start_time
        avg_fps = self.frame_count / elapsed_time if elapsed_time > 0 else 0
        
        print(f"\n📊 Processing Statistics:")
        print(f"   Total frames processed: {self.frame_count}")
        print(f"   Total time: {elapsed_time:.2f} seconds")
        print(f"   Average FPS: {avg_fps:.2f}")
        
        if self.save_output:
            print(f"   Output saved to: {self.output_dir}")
        
        logging.info("Video processing cleanup completed")
