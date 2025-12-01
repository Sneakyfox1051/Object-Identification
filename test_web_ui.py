#!/usr/bin/env python3
"""
Test the web UI functionality
"""

import requests
import time
import os

def test_web_ui():
    """Test if the web UI is working."""
    print("🧪 Testing Web UI...")
    
    try:
        # Test if server is running
        response = requests.get('http://localhost:5000', timeout=5)
        if response.status_code == 200:
            print("✅ Web server is running at http://localhost:5000")
            print("🌐 Open your browser and go to: http://localhost:5000")
            return True
        else:
            print(f"❌ Server returned status code: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to server. Make sure it's running.")
        print("   Run: python simple_web_app.py")
        return False
    except Exception as e:
        print(f"❌ Error testing server: {e}")
        return False

def show_usage_instructions():
    """Show usage instructions."""
    print("\n🎯 HOW TO USE YOUR OBJECT DETECTION SYSTEM:")
    print("=" * 60)
    print()
    print("🌐 WEB INTERFACE (Recommended):")
    print("1. Open your web browser")
    print("2. Go to: http://localhost:5000")
    print("3. Upload a video file (MP4, AVI, MOV, etc.)")
    print("4. Choose your detection model:")
    print("   • YOLOv8 Nano - Fastest (good for testing)")
    print("   • YOLOv8 Small - Balanced speed/accuracy")
    print("   • YOLOv8 Medium - Better accuracy")
    print("   • YOLOv8 Large - High accuracy")
    print("   • YOLOv8 Extra Large - Best accuracy (slowest)")
    print("5. Adjust confidence threshold (0.1 to 0.9)")
    print("6. Click 'Start Processing'")
    print("7. Wait for processing to complete")
    print("8. Download your processed video with detections!")
    print()
    print("💻 COMMAND LINE (Alternative):")
    print("1. Basic detection:")
    print("   python video_detection.py --video your_video.mp4")
    print()
    print("2. With custom settings:")
    print("   python video_detection.py --video your_video.mp4 --model yolov8s.pt --confidence 0.7 --save")
    print()
    print("3. Test with generated video:")
    print("   python test_detection.py")
    print()
    print("📁 YOUR PROJECT FILES:")
    print("• main.py - Main command-line interface")
    print("• simple_web_app.py - Web interface (running now)")
    print("• video_detection.py - Video processing script")
    print("• test_detection.py - Test with sample video")
    print("• object_detector.py - YOLO detection module")
    print("• object_tracker.py - Object tracking module")
    print("• custom_training.py - Train on custom datasets")
    print("• examples/ - Example scripts")
    print()
    print("🎉 FEATURES:")
    print("• Real-time object detection using YOLOv8")
    print("• Support for 80+ object classes (person, car, dog, etc.)")
    print("• Multiple model sizes for different speed/accuracy needs")
    print("• Web-based drag-and-drop interface")
    print("• Command-line interface for automation")
    print("• Custom dataset training support")
    print("• Video processing with bounding boxes")
    print("• Download processed results")
    print()

def main():
    """Main function."""
    print("🚀 Object Detection & Tracking System - Test")
    print("=" * 50)
    
    # Test web UI
    if test_web_ui():
        show_usage_instructions()
    else:
        print("\n🔧 TO START THE WEB UI:")
        print("1. Run: python simple_web_app.py")
        print("2. Then run this test again: python test_web_ui.py")
        print("3. Or open http://localhost:5000 in your browser")

if __name__ == "__main__":
    main()
