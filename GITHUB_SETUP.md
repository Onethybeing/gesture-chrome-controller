# GitHub Repository Setup Guide

## Step 1: Create a new repository on GitHub

1. Go to https://github.com/new
2. Repository name: `gesture-chrome-controller`
3. Description: `Control Google Chrome with hand gestures using MediaPipe and Machine Learning`
4. Choose "Public" or "Private"
5. **DO NOT** initialize with README (we already have one)
6. Click "Create repository"

## Step 2: Initialize Git in your project folder

Open PowerShell in the project directory and run:

```powershell
cd "C:\Users\soura\Downloads\hypergesture_full_ui_with_downloader\gesture_controller"

# Initialize git repository
git init

# Add all files
git add .

# Create first commit
git commit -m "Initial commit: Hand gesture Chrome controller"
```

## Step 3: Connect to GitHub and push

Replace `yourusername` with your actual GitHub username:

```powershell
# Add remote repository
git remote add origin https://github.com/yourusername/gesture-chrome-controller.git

# Push to GitHub
git branch -M main
git push -u origin main
```

## Step 4: (Optional) Add a demo GIF/video

1. Record a short video of the gesture controller in action
2. Convert to GIF or upload video to YouTube
3. Add to README.md:

```markdown
## 🎬 Demo

![Demo](demo.gif)
<!-- or -->
[![Demo Video](https://img.youtube.com/vi/YOUR_VIDEO_ID/0.jpg)](https://www.youtube.com/watch?v=YOUR_VIDEO_ID)
```

## Files included in the repository:

✅ README.md - Comprehensive documentation
✅ requirements.txt - Python dependencies
✅ .gitignore - Ignores generated files (model, data, etc.)
✅ LICENSE - MIT License
✅ collect_data.py - Data collection script
✅ train_model.py - Model training script  
✅ gesture_chrome_controller.py - Main application

## Files excluded (in .gitignore):

❌ gestures.csv - Training data (users generate their own)
❌ gesture_model.joblib - Trained model (users train their own)
❌ .conda/ - Conda environment
❌ Test/debug scripts

## Troubleshooting

### Authentication error
If you get an authentication error, you may need to:
1. Use a Personal Access Token instead of password
2. Go to GitHub Settings → Developer settings → Personal access tokens
3. Generate new token with 'repo' scope
4. Use the token as your password when pushing

### Alternative: GitHub Desktop
You can also use GitHub Desktop app:
1. Download from https://desktop.github.com/
2. File → Add Local Repository
3. Choose your project folder
4. Publish repository to GitHub

## Next Steps

After pushing to GitHub:
1. Add topics/tags: `machine-learning`, `opencv`, `mediapipe`, `gesture-recognition`, `python`
2. Add a description
3. Create a demo GIF or video
4. Share your project!

---

Need help? Check GitHub's documentation: https://docs.github.com/en/get-started
