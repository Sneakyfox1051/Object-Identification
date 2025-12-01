#!/usr/bin/env python3
"""
Demo script showing how to use the Object Detection and Tracking System
"""

import os
import time
from pathlib import Path

def print_banner():
    """Print welcome banner."""
    print("🎯" + "="*60 + "🎯")
    print("    REAL-TIME OBJECT DETECTION & TRACKING SYSTEM")
    print("                    DEMO GUIDE")
    print("🎯" + "="*60 + "🎯")
    print()

def show_web_ui_instructions():
    """Show instructions for using the web UI."""
    print("🌐 WEB UI INSTRUCTIONS:")
    print("-" * 40)
    print("1. The web server should be running at: http://localhost:5000")
    print("2. Open your web browser and go to that URL")
    print("3. You'll see a beautiful interface where you can:")
    print("   • Upload video files (MP4, AVI, MOV, etc.)")
    print("   • Choose detection model (YOLOv8n to YOLOv8x)")
    print("   • Adjust confidence threshold")
    print("   • Enable object tracking")
    print("   • Download processed videos with detections")
    print()
    print("4. Features of the Web UI:")
    print("   • Drag & drop video upload")
    print("   • Real-time progress tracking")
    print("   • Multiple model options")
    print("   • Object tracking capabilities")
    print("   • Download processed results")
    print("   • Beautiful, responsive design")
    print()

def show_command_line_usage():
    """Show command line usage examples."""
    print("💻 COMMAND LINE USAGE:")
    print("-" * 40)
    print("1. Basic video detection:")
    print("   python video_detection.py --video your_video.mp4")
    print()
    print("2. With object tracking:")
    print("   python video_detection.py --video your_video.mp4 --track")
    print()
    print("3. Save output video:")
    print("   python video_detection.py --video your_video.mp4 --save")
    print()
    print("4. Custom settings:")
    print("   python video_detection.py --video your_video.mp4 --model yolov8s.pt --confidence 0.7 --track --save")
    print()
    print("5. Test with generated video:")
    print("   python test_detection.py")
    print()

def show_available_models():
    """Show available YOLO models."""
    print("🤖 AVAILABLE MODELS:")
    print("-" * 40)
    models = [
        ("yolov8n.pt", "Nano", "Fastest", "6MB"),
        ("yolov8s.pt", "Small", "Fast", "22MB"),
        ("yolov8m.pt", "Medium", "Balanced", "50MB"),
        ("yolov8l.pt", "Large", "Accurate", "87MB"),
        ("yolov8x.pt", "Extra Large", "Most Accurate", "136MB")
    ]
    
    for model, name, speed, size in models:
        print(f"   {model:<15} {name:<12} {speed:<12} {size}")
    print()

def show_supported_formats():
    """Show supported video formats."""
    print("📹 SUPPORTED VIDEO FORMATS:")
    print("-" * 40)
    formats = ["MP4", "AVI", "MOV", "MKV", "WMV", "FLV", "WebM"]
    print("   " + ", ".join(formats))
    print()

def show_features():
    """Show system features."""
    print("✨ SYSTEM FEATURES:")
    print("-" * 40)
    features = [
        "Real-time object detection using YOLOv8",
        "Multi-object tracking with OpenCV",
        "Web-based user interface",
        "Command-line interface",
        "Custom dataset training support",
        "Multiple model size options",
        "Adjustable confidence thresholds",
        "Video processing with bounding boxes",
        "Progress tracking and statistics",
        "Download processed results",
        "Screenshot capture",
        "Batch processing support"
    ]
    
    for feature in features:
        print(f"   • {feature}")
    print()

def check_web_server():
    """Check if web server is running."""
    try:
        import requests
        response = requests.get('http://localhost:5000', timeout=2)
        if response.status_code == 200:
            print("✅ Web server is running at http://localhost:5000")
            return True
    except:
        pass
    
    print("❌ Web server is not running")
    print("   To start it, run: python start_web_ui.py")
    return False

def main():
    """Main demo function."""
    print_banner()
    
    # Check web server
    web_running = check_web_server()
    print()
    
    # Show instructions
    if web_running:
        show_web_ui_instructions()
    else:
        print("🔧 TO START THE WEB UI:")
        print("-" * 40)
        print("1. Run: python start_web_ui.py")
        print("2. Open browser to: http://localhost:5000")
        print("3. Upload and process your videos!")
        print()
    
    show_command_line_usage()
    show_available_models()
    show_supported_formats()
    show_features()
    
    print("🚀 QUICK START:")
    print("-" * 40)
    print("1. For Web UI: Open http://localhost:5000 in your browser")
    print("2. For Command Line: python video_detection.py --video your_video.mp4")
    print("3. For Testing: python test_detection.py")
    print()
    
    print("📚 For more information, check the README.md file")
    print("🎉 Happy detecting!")

if __name__ == "__main__":
    main()
