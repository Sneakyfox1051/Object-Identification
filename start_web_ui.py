#!/usr/bin/env python3
"""
Start the Web UI for Object Detection and Tracking System
"""

import subprocess
import sys
import os
from pathlib import Path

def install_flask():
    """Install Flask if not already installed."""
    try:
        import flask
        print("✅ Flask is already installed")
        return True
    except ImportError:
        print("📦 Installing Flask...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "flask", "werkzeug"])
            print("✅ Flask installed successfully")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install Flask: {e}")
            return False

def create_directories():
    """Create necessary directories."""
    directories = ['uploads', 'outputs', 'templates', 'static', 'static/css', 'static/js']
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
    print("✅ Directories created")

def main():
    """Main function to start the web UI."""
    print("🚀 Starting Object Detection Web UI")
    print("=" * 50)
    
    # Install Flask
    if not install_flask():
        return
    
    # Create directories
    create_directories()
    
    # Check if app.py exists
    if not Path("app.py").exists():
        print("❌ app.py not found. Please make sure all files are in place.")
        return
    
    print("\n🌐 Starting web server...")
    print("📱 Open your browser and go to: http://localhost:5000")
    print("⏹️  Press Ctrl+C to stop the server")
    print("=" * 50)
    
    try:
        # Start the Flask app
        from app import app
        app.run(debug=True, host='0.0.0.0', port=5000)
    except KeyboardInterrupt:
        print("\n⏹️  Web server stopped by user")
    except Exception as e:
        print(f"❌ Error starting web server: {e}")

if __name__ == "__main__":
    main()
