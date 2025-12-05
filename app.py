#!/usr/bin/env python3
"""
Web UI for Real-time Object Detection and Tracking System
A modern Flask-based web interface for video processing
"""

# Fix for PyTorch 2.6+ weights_only security feature (must be before ultralytics imports)
try:
    import torch_patch
except ImportError:
    pass

from flask import Flask, render_template, request, jsonify, send_file, redirect, url_for
import os
import uuid
import threading
import time
from pathlib import Path
from werkzeug.utils import secure_filename
import json
from datetime import datetime
import cv2

# Import our detection modules
from object_detector import ObjectDetector
from object_tracker import ObjectTracker
from video_processor import VideoProcessor
from utils import setup_logging

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size

# Configuration
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv', 'webm'}

# Create directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs('templates', exist_ok=True)
os.makedirs('static', exist_ok=True)
os.makedirs('static/css', exist_ok=True)
os.makedirs('static/js', exist_ok=True)

# Global variables for processing status
processing_status = {}
processing_results = {}

def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def process_video_async(video_path, output_path, task_id, options):
    """Process video in background thread."""
    try:
        processing_status[task_id] = {
            'status': 'processing',
            'progress': 0,
            'message': 'Initializing...',
            'start_time': time.time()
        }
        
        # Initialize detector
        detector = ObjectDetector(
            model_path=options.get('model', 'yolov8n.pt'),
            confidence_threshold=options.get('confidence', 0.5),
            iou_threshold=options.get('iou', 0.45)
        )
        
        processing_status[task_id]['message'] = 'Model loaded, starting detection...'
        
        # Initialize tracker if enabled
        tracker = None
        if options.get('tracking', False):
            tracker = ObjectTracker(tracker_type=options.get('tracker_type', 'CSRT'))
        
        # Process video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise Exception("Could not open video file")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        detections_data = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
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
            frame = draw_detections_on_frame(frame, display_objects)
            
            # Save frame
            out.write(frame)
            
            # Store detection data
            frame_detections = []
            for det in display_objects:
                frame_detections.append({
                    'bbox': det['bbox'],
                    'confidence': det['confidence'],
                    'class_name': det['class_name'],
                    'object_id': det.get('object_id', None)
                })
            detections_data.append(frame_detections)
            
            frame_count += 1
            progress = int((frame_count / total_frames) * 100)
            
            processing_status[task_id].update({
                'progress': progress,
                'message': f'Processing frame {frame_count}/{total_frames}',
                'frames_processed': frame_count,
                'total_frames': total_frames
            })
        
        # Cleanup
        cap.release()
        out.release()
        
        # Save detection results
        results_file = output_path.replace('.mp4', '_results.json')
        with open(results_file, 'w') as f:
            json.dump({
                'video_info': {
                    'width': width,
                    'height': height,
                    'fps': fps,
                    'total_frames': total_frames
                },
                'detections': detections_data,
                'options': options
            }, f, indent=2)
        
        # Update status
        processing_status[task_id].update({
            'status': 'completed',
            'progress': 100,
            'message': 'Processing completed successfully!',
            'output_file': output_path,
            'results_file': results_file,
            'processing_time': time.time() - processing_status[task_id]['start_time']
        })
        
        processing_results[task_id] = {
            'output_file': output_path,
            'results_file': results_file,
            'video_info': {
                'width': width,
                'height': height,
                'fps': fps,
                'total_frames': total_frames
            }
        }
        
    except Exception as e:
        processing_status[task_id].update({
            'status': 'error',
            'message': f'Error: {str(e)}',
            'progress': 0
        })

def draw_detections_on_frame(frame, detections):
    """Draw bounding boxes and labels on frame."""
    import cv2
    import numpy as np
    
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
        if 'object_id' in detection and detection['object_id'] is not None:
            label = f"ID:{detection['object_id']} {label}"
        
        # Draw label background
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                     (x1 + label_size[0], y1), color, -1)
        
        # Draw label text
        cv2.putText(frame, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return frame

@app.route('/')
def index():
    """Main page."""
    return render_template('index.html')

@app.route('/health')
def health():
    """Health check endpoint for Render."""
    return jsonify({
        'status': 'healthy',
        'service': 'Object Detection Web UI',
        'version': '1.0.0'
    }), 200

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        # Generate unique filename
        filename = secure_filename(file.filename)
        unique_filename = f"{uuid.uuid4()}_{filename}"
        file_path = os.path.join(UPLOAD_FOLDER, unique_filename)
        file.save(file_path)
        
        # Generate task ID
        task_id = str(uuid.uuid4())
        
        return jsonify({
            'success': True,
            'task_id': task_id,
            'filename': filename,
            'file_path': file_path
        })
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/process', methods=['POST'])
def process_video():
    """Start video processing."""
    data = request.get_json()
    task_id = data.get('task_id')
    file_path = data.get('file_path')
    options = data.get('options', {})
    
    if not task_id or not file_path:
        return jsonify({'error': 'Missing required parameters'}), 400
    
    # Initialize task status
    processing_status[task_id] = {
        'status': 'initializing',
        'progress': 0,
        'message': 'Starting processing...',
        'start_time': time.time()
    }
    
    # Generate output filename
    input_filename = os.path.basename(file_path)
    output_filename = f"processed_{input_filename}"
    output_path = os.path.join(OUTPUT_FOLDER, output_filename)
    
    # Start processing in background thread
    thread = threading.Thread(
        target=process_video_async,
        args=(file_path, output_path, task_id, options)
    )
    thread.daemon = True
    thread.start()
    
    return jsonify({
        'success': True,
        'task_id': task_id,
        'message': 'Processing started'
    })

@app.route('/status/<task_id>')
def get_status(task_id):
    """Get processing status."""
    if task_id not in processing_status:
        return jsonify({'error': 'Task not found'}), 404
    
    return jsonify(processing_status[task_id])

@app.route('/download/<task_id>')
def download_file(task_id):
    """Download processed video."""
    if task_id not in processing_results:
        return jsonify({'error': 'File not found'}), 404
    
    output_file = processing_results[task_id]['output_file']
    if not os.path.exists(output_file):
        return jsonify({'error': 'File not found on disk'}), 404
    
    return send_file(output_file, as_attachment=True)

@app.route('/results/<task_id>')
def get_results(task_id):
    """Get detection results."""
    if task_id not in processing_results:
        return jsonify({'error': 'Results not found'}), 404
    
    results_file = processing_results[task_id]['results_file']
    if not os.path.exists(results_file):
        return jsonify({'error': 'Results file not found'}), 404
    
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    return jsonify(results)

@app.route('/cleanup/<task_id>', methods=['DELETE'])
def cleanup_task(task_id):
    """Clean up task files."""
    try:
        # Remove from status and results
        if task_id in processing_status:
            del processing_status[task_id]
        if task_id in processing_results:
            del processing_results[task_id]
        
        return jsonify({'success': True, 'message': 'Task cleaned up'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Setup logging
    try:
        setup_logging()
    except Exception as e:
        print(f"Warning: Could not setup logging: {e}")
    
    # Get port from environment variable (Render provides this) or default to 5000
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_ENV') == 'development'
    
    print("🚀 Starting Object Detection Web UI")
    print("=" * 50)
    print(f"📱 Server running on port {port}")
    print(f"🌍 Environment: {os.environ.get('FLASK_ENV', 'production')}")
    print("=" * 50)
    
    try:
        app.run(debug=debug, host='0.0.0.0', port=port)
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        raise
