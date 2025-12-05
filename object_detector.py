"""
Object Detection Module using YOLOv8
Handles model loading, inference, and post-processing
"""

# Import torch patch first (before any other imports that use torch.load)
try:
    import torch_patch
except ImportError:
    pass

import cv2
import numpy as np
import torch
from typing import List, Tuple, Dict, Any
import logging

from ultralytics import YOLO

class ObjectDetector:
    """YOLOv8-based object detector with customizable parameters."""
    
    def __init__(self, model_path: str = 'yolov8n.pt', 
                 confidence_threshold: float = 0.5,
                 iou_threshold: float = 0.45,
                 device: str = 'auto'):
        """
        Initialize the object detector.
        
        Args:
            model_path: Path to YOLO model or model name
            confidence_threshold: Minimum confidence for detections
            iou_threshold: IoU threshold for NMS
            device: Device to run inference on ('cpu', 'cuda', 'auto')
        """
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = self._get_device(device)
        
        # Load YOLO model
        self.model = self._load_model(model_path)
        
        # COCO class names (YOLOv8 default)
        self.class_names = self.model.names
        
        logging.info(f"ObjectDetector initialized with model: {model_path}")
        logging.info(f"Device: {self.device}")
        logging.info(f"Confidence threshold: {confidence_threshold}")
        logging.info(f"IoU threshold: {iou_threshold}")
    
    def _get_device(self, device: str) -> str:
        """Determine the best available device."""
        if device == 'auto':
            if torch.cuda.is_available():
                return 'cuda'
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return 'mps'
            else:
                return 'cpu'
        return device
    
    def _load_model(self, model_path: str) -> YOLO:
        """Load YOLO model with error handling."""
        try:
            model = YOLO(model_path)
            logging.info(f"Successfully loaded model: {model_path}")
            return model
        except Exception as e:
            logging.error(f"Failed to load model {model_path}: {e}")
            # Fallback to default model
            logging.info("Loading default YOLOv8n model...")
            try:
                return YOLO('yolov8n.pt')
            except Exception as e2:
                logging.error(f"Failed to load default model: {e2}")
                raise
    
    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Perform object detection on a single frame.
        
        Args:
            frame: Input image frame (BGR format)
            
        Returns:
            List of detection dictionaries with keys:
            - bbox: [x1, y1, x2, y2] bounding box coordinates
            - confidence: Detection confidence score
            - class_id: Class ID
            - class_name: Class name
        """
        try:
            # Run inference
            results = self.model(
                frame,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                device=self.device,
                verbose=False
            )
            
            detections = []
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Extract box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        
                        # Extract confidence and class
                        confidence = box.conf[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())
                        class_name = self.class_names[class_id]
                        
                        detection = {
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'confidence': float(confidence),
                            'class_id': class_id,
                            'class_name': class_name
                        }
                        detections.append(detection)
            
            return detections
            
        except Exception as e:
            logging.error(f"Detection error: {e}")
            return []
    
    def get_class_names(self) -> Dict[int, str]:
        """Get class ID to name mapping."""
        return self.class_names
    
    def update_thresholds(self, confidence: float = None, iou: float = None):
        """Update detection thresholds."""
        if confidence is not None:
            self.confidence_threshold = confidence
        if iou is not None:
            self.iou_threshold = iou
        logging.info(f"Updated thresholds - Confidence: {self.confidence_threshold}, IoU: {self.iou_threshold}")
