"""
Utility functions for the Object Detection and Tracking System
"""

import logging
import os
from pathlib import Path
from datetime import datetime
import json

def setup_logging(log_level: str = "INFO", log_file: str = None):
    """
    Setup logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional log file path
    """
    # Create logs directory
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    # Configure logging
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    handlers = [logging.StreamHandler()]
    
    if log_file is None:
        log_file = log_dir / f"detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    else:
        log_file = Path(log_file)
    
    handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=handlers
    )
    
    logging.info(f"Logging initialized - Level: {log_level}, File: {log_file}")

def create_output_directory(base_dir: str = "output") -> Path:
    """
    Create output directory with timestamp.
    
    Args:
        base_dir: Base directory name
        
    Returns:
        Path to created directory
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(base_dir) / f"run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logging.info(f"Output directory created: {output_dir}")
    return output_dir

def save_detection_results(detections: list, output_path: str):
    """
    Save detection results to JSON file.
    
    Args:
        detections: List of detection dictionaries
        output_path: Path to save JSON file
    """
    try:
        with open(output_path, 'w') as f:
            json.dump(detections, f, indent=2)
        logging.info(f"Detection results saved to: {output_path}")
    except Exception as e:
        logging.error(f"Failed to save detection results: {e}")

def load_detection_results(input_path: str) -> list:
    """
    Load detection results from JSON file.
    
    Args:
        input_path: Path to JSON file
        
    Returns:
        List of detection dictionaries
    """
    try:
        with open(input_path, 'r') as f:
            detections = json.load(f)
        logging.info(f"Detection results loaded from: {input_path}")
        return detections
    except Exception as e:
        logging.error(f"Failed to load detection results: {e}")
        return []

def calculate_iou(box1: list, box2: list) -> float:
    """
    Calculate Intersection over Union (IoU) of two bounding boxes.
    
    Args:
        box1: [x1, y1, x2, y2] first bounding box
        box2: [x1, y1, x2, y2] second bounding box
        
    Returns:
        IoU value between 0 and 1
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Calculate intersection area
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    intersection_area = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Calculate union area
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = area1 + area2 - intersection_area
    
    if union_area == 0:
        return 0.0
    
    return intersection_area / union_area

def format_time(seconds: float) -> str:
    """
    Format time in seconds to human-readable format.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string (e.g., "1m 30s", "2h 15m")
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}m {secs}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"

def get_system_info() -> dict:
    """
    Get system information for logging and debugging.
    
    Returns:
        Dictionary with system information
    """
    import platform
    import torch
    
    info = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    
    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda
        info["gpu_count"] = torch.cuda.device_count()
        info["gpu_name"] = torch.cuda.get_device_name(0)
    
    return info

def validate_video_source(source: str) -> bool:
    """
    Validate if video source is accessible.
    
    Args:
        source: Video source (webcam number or file path)
        
    Returns:
        True if source is valid, False otherwise
    """
    import cv2
    
    try:
        if source.isdigit():
            # Webcam
            cap = cv2.VideoCapture(int(source))
            if cap.isOpened():
                cap.release()
                return True
        else:
            # Video file
            if os.path.exists(source):
                cap = cv2.VideoCapture(source)
                if cap.isOpened():
                    cap.release()
                    return True
    except Exception:
        pass
    
    return False
