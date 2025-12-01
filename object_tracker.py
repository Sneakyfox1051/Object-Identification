"""
Object Tracking Module
Implements tracking using OpenCV's tracking algorithms
"""

import cv2
import numpy as np
from typing import List, Dict, Any, Tuple
import logging
from collections import defaultdict
import time

class ObjectTracker:
    """Multi-object tracker using OpenCV tracking algorithms."""
    
    def __init__(self, tracker_type: str = 'CSRT', max_disappeared: int = 30):
        """
        Initialize the object tracker.
        
        Args:
            tracker_type: Type of tracker ('CSRT', 'KCF', 'MOSSE', 'MIL')
            max_disappeared: Maximum frames an object can be missing
        """
        self.tracker_type = tracker_type
        self.max_disappeared = max_disappeared
        self.trackers = {}
        self.tracked_objects = {}
        self.next_object_id = 0
        self.disappeared = defaultdict(int)
        
        # Available tracker types - try different OpenCV versions
        self.tracker_factory = {}
        
        # Try different OpenCV tracker creation methods
        try:
            # Newer OpenCV versions
            if hasattr(cv2, 'legacy'):
                self.tracker_factory = {
                    'CSRT': cv2.legacy.TrackerCSRT_create,
                    'KCF': cv2.legacy.TrackerKCF_create,
                    'MOSSE': cv2.legacy.TrackerMOSSE_create,
                    'MIL': cv2.legacy.TrackerMIL_create
                }
            # Older OpenCV versions
            elif hasattr(cv2, 'TrackerCSRT_create'):
                self.tracker_factory = {
                    'CSRT': cv2.TrackerCSRT_create,
                    'KCF': cv2.TrackerKCF_create,
                    'MOSSE': cv2.TrackerMOSSE_create,
                    'MIL': cv2.TrackerMIL_create
                }
            # Very new OpenCV versions
            elif hasattr(cv2, 'TrackerCSRT'):
                self.tracker_factory = {
                    'CSRT': cv2.TrackerCSRT.create,
                    'KCF': cv2.TrackerKCF.create,
                    'MOSSE': cv2.TrackerMOSSE.create,
                    'MIL': cv2.TrackerMIL.create
                }
            else:
                # Fallback - disable tracking
                logging.warning("OpenCV trackers not available. Tracking will be disabled.")
                self.tracker_factory = {}
        except Exception as e:
            logging.warning(f"Could not initialize trackers: {e}. Tracking will be disabled.")
            self.tracker_factory = {}
        
        logging.info(f"ObjectTracker initialized with {tracker_type} tracker")
        logging.info(f"Max disappeared frames: {max_disappeared}")
    
    def update(self, frame: np.ndarray, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Update tracking with new detections.
        
        Args:
            frame: Current frame
            detections: List of new detections
            
        Returns:
            List of tracked objects with tracking information
        """
        tracked_objects = []
        
        # If no trackers are available, just return detections with IDs
        if not self.tracker_factory or self.tracker_type not in self.tracker_factory:
            # Clear existing tracked objects and add new detections
            self.tracked_objects.clear()
            self.trackers.clear()
            self.disappeared.clear()
            self.next_object_id = 0
            
            for detection in detections:
                object_id = self.next_object_id
                self.next_object_id += 1
                
                tracked_objects.append({
                    'bbox': detection['bbox'],
                    'class_name': detection['class_name'],
                    'confidence': detection['confidence'],
                    'object_id': object_id,
                    'tracking_confidence': 1.0
                })
            
            return tracked_objects
        
        # Convert detections to format expected by tracker
        detection_boxes = []
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            detection_boxes.append((x1, y1, x2 - x1, y2 - y1))
        
        # Update existing trackers
        for object_id, tracker in list(self.trackers.items()):
            try:
                success, bbox = tracker.update(frame)
                
                if success:
                    # Update tracked object
                    x, y, w, h = bbox
                    self.tracked_objects[object_id] = {
                        'bbox': [int(x), int(y), int(x + w), int(y + h)],
                        'class_name': self.tracked_objects.get(object_id, {}).get('class_name', 'Unknown'),
                        'confidence': self.tracked_objects.get(object_id, {}).get('confidence', 0.0),
                        'object_id': object_id,
                        'tracking_confidence': 1.0
                    }
                    self.disappeared[object_id] = 0
                else:
                    self.disappeared[object_id] += 1
                    
                    # Remove tracker if object disappeared for too long
                    if self.disappeared[object_id] > self.max_disappeared:
                        self._remove_tracker(object_id)
            except Exception as e:
                logging.warning(f"Error updating tracker {object_id}: {e}")
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self._remove_tracker(object_id)
        
        # Create new trackers for unmatched detections
        self._create_new_trackers(frame, detections)
        
        # Return all currently tracked objects
        for obj in self.tracked_objects.values():
            tracked_objects.append(obj)
        
        return tracked_objects
    
    def _create_new_trackers(self, frame: np.ndarray, detections: List[Dict[str, Any]]):
        """Create new trackers for detections that don't match existing objects."""
        # If no trackers are available, just add detections as new objects
        if not self.tracker_factory or self.tracker_type not in self.tracker_factory:
            for detection in detections:
                if not self._is_overlapping_with_tracked(detection['bbox']):
                    object_id = self.next_object_id
                    self.next_object_id += 1
                    
                    self.tracked_objects[object_id] = {
                        'bbox': detection['bbox'],
                        'class_name': detection['class_name'],
                        'confidence': detection['confidence'],
                        'object_id': object_id,
                        'tracking_confidence': 1.0
                    }
                    self.disappeared[object_id] = 0
            return
        
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            bbox = (x1, y1, x2 - x1, y2 - y1)
            
            # Check if this detection overlaps with existing tracked objects
            if not self._is_overlapping_with_tracked(bbox):
                # Create new tracker
                try:
                    tracker = self.tracker_factory[self.tracker_type]()
                    success = tracker.init(frame, bbox)
                    
                    if success:
                        object_id = self.next_object_id
                        self.next_object_id += 1
                        
                        self.trackers[object_id] = tracker
                        self.tracked_objects[object_id] = {
                            'bbox': detection['bbox'],
                            'class_name': detection['class_name'],
                            'confidence': detection['confidence'],
                            'object_id': object_id,
                            'tracking_confidence': 1.0
                        }
                        self.disappeared[object_id] = 0
                        
                        logging.debug(f"Created new tracker for object {object_id}: {detection['class_name']}")
                except Exception as e:
                    logging.warning(f"Failed to create tracker: {e}")
                    # Fallback: add as simple tracked object
                    object_id = self.next_object_id
                    self.next_object_id += 1
                    
                    self.tracked_objects[object_id] = {
                        'bbox': detection['bbox'],
                        'class_name': detection['class_name'],
                        'confidence': detection['confidence'],
                        'object_id': object_id,
                        'tracking_confidence': 1.0
                    }
                    self.disappeared[object_id] = 0
    
    def _is_overlapping_with_tracked(self, bbox: Tuple[int, int, int, int], 
                                   threshold: float = 0.3) -> bool:
        """Check if a bounding box overlaps with any tracked object."""
        x1, y1, w, h = bbox
        x2, y2 = x1 + w, y1 + h
        
        for tracked_obj in self.tracked_objects.values():
            tx1, ty1, tx2, ty2 = tracked_obj['bbox']
            
            # Calculate IoU
            intersection_area = max(0, min(x2, tx2) - max(x1, tx1)) * max(0, min(y2, ty2) - max(y1, ty1))
            union_area = w * h + (tx2 - tx1) * (ty2 - ty1) - intersection_area
            
            if union_area > 0:
                iou = intersection_area / union_area
                if iou > threshold:
                    return True
        
        return False
    
    def _remove_tracker(self, object_id: int):
        """Remove a tracker and its associated data."""
        if object_id in self.trackers:
            del self.trackers[object_id]
        if object_id in self.tracked_objects:
            del self.tracked_objects[object_id]
        if object_id in self.disappeared:
            del self.disappeared[object_id]
        
        logging.debug(f"Removed tracker for object {object_id}")
    
    def get_tracked_objects(self) -> List[Dict[str, Any]]:
        """Get all currently tracked objects."""
        return list(self.tracked_objects.values())
    
    def get_object_count(self) -> int:
        """Get the number of currently tracked objects."""
        return len(self.tracked_objects)
    
    def reset(self):
        """Reset all trackers and tracking data."""
        self.trackers.clear()
        self.tracked_objects.clear()
        self.disappeared.clear()
        self.next_object_id = 0
        logging.info("Tracker reset")
