# Deploying to Render - Step by Step Guide

## ✅ Your app is now configured for Render!

I've created the necessary configuration files:
- `render.yaml` - Render service configuration
- `Procfile` - Process file for web service
- `.renderignore` - Files to exclude from deployment
- Updated `app.py` - Now uses PORT environment variable
- Updated `requirements.txt` - Added gunicorn for production

## 🚀 Deployment Steps

### Option 1: Using render.yaml (Recommended)

1. **Push your code to GitHub/GitLab/Bitbucket**
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git remote add origin <your-repo-url>
   git push -u origin main
   ```

2. **Connect to Render**
   - Go to [render.com](https://render.com) and sign up/login
   - Click "New +" → "Blueprint"
   - Connect your repository
   - Render will automatically detect `render.yaml` and deploy

### Option 2: Manual Setup

1. **Push your code to GitHub/GitLab/Bitbucket**

2. **Create Web Service on Render**
   - Go to [render.com](https://render.com)
   - Click "New +" → "Web Service"
   - Connect your repository
   - Configure:
     - **Name**: object-detection-app (or your choice)
     - **Environment**: Python 3
     - **Build Command**: `pip install -r requirements.txt`
     - **Start Command**: `gunicorn -w 4 -b 0.0.0.0:$PORT app:app`
     - **Python Version**: 3.9.18

3. **Environment Variables** (Optional but recommended)
   - `FLASK_ENV`: `production`
   - `SECRET_KEY`: Generate a secure random key
   - `PYTHON_VERSION`: `3.9.18`

4. **Click "Create Web Service"**

## ⚠️ Important Considerations

### 1. **Resource Requirements**
   - **Recommended Plan**: Render Pro ($25/month) or higher
   - **Memory**: At least 4GB RAM (PyTorch + YOLOv8 need memory)
   - **CPU**: Multi-core recommended for video processing
   - **Disk**: 10GB+ for models and temporary files

### 2. **File Storage Limitations**
   - Render uses **ephemeral file systems** - files may be deleted
   - Uploaded videos in `uploads/` folder won't persist across restarts
   - Consider using:
     - **Render Disk** (persistent storage) - configured in render.yaml
     - **Cloud Storage** (AWS S3, Google Cloud Storage) for production

### 3. **Model Files**
   - YOLOv8 models (`yolov8n.pt`, `yolov8s.pt`) will be downloaded on first run
   - This happens automatically via Ultralytics library
   - First request may be slow while model downloads

### 4. **Video Processing Time**
   - Video processing is CPU-intensive
   - Large videos may timeout on free tier (30-second timeout)
   - Consider:
     - Using background jobs (Render Cron Jobs)
     - Implementing async processing with Redis
     - Limiting video file sizes

### 5. **Build Time**
   - First build may take 10-15 minutes (installing PyTorch, OpenCV, etc.)
   - Subsequent builds are faster due to caching

## 🔧 Post-Deployment Configuration

### 1. Update Secret Key
   - In Render Dashboard → Environment → Add:
     ```
     SECRET_KEY=<generate-a-secure-random-key>
     ```

### 2. Adjust File Size Limits
   - Current limit: 500MB (in app.py line 26)
   - Render free tier has limits, consider reducing if needed

### 3. Monitor Logs
   - Check Render logs for any errors
   - First run will download YOLOv8 models (this is normal)

## 🧪 Testing After Deployment

1. Visit your Render URL (e.g., `https://your-app.onrender.com`)
2. Upload a small test video
3. Wait for processing (first run may be slower)
4. Download the processed video

## 💡 Optimization Tips

1. **Use Smaller Models**: YOLOv8n (nano) is faster than YOLOv8s
2. **Reduce Video Resolution**: Process lower resolution videos
3. **Implement Caching**: Cache model loading
4. **Background Processing**: Use Render Background Workers for long tasks

## 🐛 Troubleshooting

### Build Fails
- Check Python version (should be 3.9.18)
- Verify all dependencies in requirements.txt
- Check build logs for specific errors

### App Crashes
- Check memory usage (may need higher tier)
- Review application logs
- Verify model files are accessible

### Slow Performance
- Upgrade to Render Pro plan
- Use smaller YOLOv8 model (yolov8n.pt)
- Reduce video processing resolution

### File Upload Issues
- Check file size limits
- Verify disk space on Render
- Consider using external storage

## 📞 Support

- Render Docs: https://render.com/docs
- Render Community: https://community.render.com
- Check application logs in Render Dashboard

---

**Note**: The free tier on Render has limitations (sleeps after inactivity, slower performance). For production use, consider the Pro plan ($25/month) or higher.



