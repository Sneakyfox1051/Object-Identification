# Real-time Object Detection and Tracking System | 2025

A comprehensive computer vision system built with Python, OpenCV, and YOLOv8 for real-time object detection and tracking in live video streams.

## 🚀 Features

- **Real-time Object Detection**: Powered by YOLOv8 with customizable confidence thresholds
- **Object Tracking**: Multi-object tracking using OpenCV's advanced tracking algorithms
- **Custom Dataset Support**: Train YOLOv8 on your own datasets with data augmentation
- **Live Video Processing**: Support for webcam and video file inputs
- **Interactive Controls**: Real-time parameter adjustment and screenshot capture
- **Performance Monitoring**: FPS tracking and processing statistics
- **Multiple Output Formats**: Save processed videos and detection results

## 📋 Requirements

- Python 3.8+
- OpenCV 4.8+
- PyTorch 2.0+
- Ultralytics YOLOv8

## 🛠️ Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd object-detection-tracking
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download YOLOv8 model (optional):**
   ```bash
   python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
   ```

## 🎯 Quick Start

### Basic Object Detection
```bash
# Run with webcam (default)
python main.py

# Run with video file
python main.py --source path/to/video.mp4

# Run with custom model
python main.py --model yolov8s.pt --confidence 0.6
```

### Object Detection with Tracking
```bash
# Enable object tracking
python main.py --track --source 0

# Save output video
python main.py --track --save --output results/
```

### Custom Dataset Training
```bash
# Prepare dataset and train
python train_custom.py --dataset path/to/dataset --epochs 100
```

## 📖 Usage Examples

### 1. Webcam Detection
```python
from object_detector import ObjectDetector
from video_processor import VideoProcessor

# Initialize detector
detector = ObjectDetector(model_path='yolov8n.pt', confidence_threshold=0.5)

# Process webcam feed
processor = VideoProcessor(source='0', detector=detector)
processor.process()
```

### 2. Custom Model Training
```python
from custom_training import CustomDatasetTrainer

# Initialize trainer
trainer = CustomDatasetTrainer(dataset_path='my_dataset', model_size='s')

# Prepare dataset
trainer.prepare_dataset(train_split=0.8, val_split=0.1, test_split=0.1)

# Train model
trainer.train(epochs=100, batch_size=16)
```

### 3. Object Tracking
```python
from object_tracker import ObjectTracker
from object_detector import ObjectDetector

# Initialize components
detector = ObjectDetector()
tracker = ObjectTracker(tracker_type='CSRT')

# Process with tracking
detections = detector.detect(frame)
tracked_objects = tracker.update(frame, detections)
```

## 🎮 Controls

When running the system, use these keyboard controls:

- **'q'**: Quit the application
- **'s'**: Save screenshot
- **'r'**: Reset object tracking (if enabled)
- **'ESC'**: Alternative quit key

## 📊 Performance Optimization

### For Real-time Processing:
- Use YOLOv8n (nano) for fastest inference
- Reduce input resolution: `--imgsz 416`
- Lower confidence threshold: `--confidence 0.3`
- Use CPU-optimized settings

### For Accuracy:
- Use YOLOv8x (extra large) for best accuracy
- Higher confidence threshold: `--confidence 0.7`
- Enable tracking for better consistency
- Use custom trained models

## 🔧 Configuration

### Command Line Arguments:
```bash
python main.py [OPTIONS]

Options:
  --source TEXT          Video source (0 for webcam, path for video file)
  --model TEXT           YOLO model path or name
  --confidence FLOAT     Confidence threshold for detections
  --iou FLOAT           IoU threshold for NMS
  --track               Enable object tracking
  --save                Save output video
  --output TEXT         Output directory for saved files
```

### Custom Training Configuration:
```python
config = {
    'epochs': 100,
    'batch_size': 16,
    'imgsz': 640,
    'patience': 50,
    'device': 'cuda',  # or 'cpu'
    'workers': 8
}
```

## 📁 Project Structure

```
object-detection-tracking/
├── main.py                 # Main application entry point
├── object_detector.py      # YOLOv8 detection module
├── object_tracker.py       # Multi-object tracking
├── video_processor.py      # Video processing pipeline
├── custom_training.py      # Custom dataset training
├── utils.py               # Utility functions
├── requirements.txt       # Python dependencies
├── train_custom.py        # Training script
├── examples/              # Example scripts
│   ├── webcam_demo.py
│   ├── video_analysis.py
│   └── batch_processing.py
└── README.md              # This file
```

## 🎯 Supported Object Classes

The system can detect 80 COCO classes including:
- **People**: person
- **Vehicles**: car, truck, bus, motorcycle, bicycle, airplane, train, boat
- **Animals**: cat, dog, horse, cow, elephant, bear, zebra, giraffe
- **Objects**: chair, table, laptop, phone, book, bottle, cup, etc.

## 🔬 Custom Dataset Format

### YOLO Format:
```
dataset/
├── images/
│   ├── image1.jpg
│   └── image2.jpg
├── labels/
│   ├── image1.txt
│   └── image2.txt
└── dataset.yaml
```

### COCO Format:
```
dataset/
├── images/
│   ├── image1.jpg
│   └── image2.jpg
└── annotations.json
```

## 📈 Performance Metrics

- **Detection Speed**: 30-60 FPS (depending on hardware and model)
- **Tracking Accuracy**: 85-95% (depending on object type and movement)
- **Memory Usage**: 2-4 GB RAM (with GPU acceleration)
- **Model Size**: 6MB (YOLOv8n) to 136MB (YOLOv8x)

## 🐛 Troubleshooting

### Common Issues:

1. **CUDA Out of Memory**:
   - Reduce batch size
   - Use smaller model (YOLOv8n)
   - Enable CPU processing

2. **Low FPS**:
   - Use YOLOv8n model
   - Reduce input resolution
   - Disable tracking if not needed

3. **Poor Detection Accuracy**:
   - Increase confidence threshold
   - Use larger model (YOLOv8x)
   - Train on custom dataset

4. **Webcam Not Working**:
   - Check camera permissions
   - Try different camera index (1, 2, etc.)
   - Verify camera is not used by other applications

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLOv8
- [OpenCV](https://opencv.org/) for computer vision tools
- [PyTorch](https://pytorch.org/) for deep learning framework

## 📞 Support

For questions and support:
- Create an issue on GitHub
- Check the documentation
- Review example scripts

---

**Developed with ❤️ for the computer vision community | 2025**
