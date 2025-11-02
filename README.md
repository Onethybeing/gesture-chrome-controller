# Hand Gesture Chrome Controller

Control Google Chrome using hand gestures captured through your webcam! This project uses MediaPipe for hand tracking and a trained k-NN machine learning model to recognize gestures and trigger keyboard shortcuts.

## 🎯 Features

- **Real-time hand gesture recognition** using MediaPipe
- **Machine learning model** with 94.93% accuracy
- **Customizable gesture mappings** via GUI
- **Visual feedback** with camera preview and gesture overlay
- **Adjustable cooldown** between gesture triggers
- **Easy data collection** for training your own gestures

## 🖐️ Default Gestures

| Gesture | Action | Shortcut |
|---------|--------|----------|
| 🖕 INDEX_ONLY | New Tab | Ctrl+T |
| 🖖 MIDDLE_ONLY | Close Tab | Ctrl+W |
| 🖐️ PALM_OPEN | New Window | Ctrl+N |
| 👍 THUMB_ONLY | Incognito Window | Ctrl+Shift+N |
| ✋ BACKGROUND | No Action | - |

## 📋 Requirements

- Python 3.11 or higher
- Webcam
- Windows OS (tested on Windows 10/11)
- Google Chrome browser

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/gesture-chrome-controller.git
cd gesture-chrome-controller
```

### 2. Create a conda environment (recommended)

```bash
conda create -n gesture_controller python=3.11
conda activate gesture_controller
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 📦 Dependencies

- opencv-python
- mediapipe
- numpy
- pandas
- scikit-learn
- joblib
- pyautogui
- pillow

## 🎮 Usage

### Quick Start (with pre-trained model)

If you already have a trained model (`gesture_model.joblib`):

```bash
python gesture_chrome_controller.py
```

### Full Setup (training your own model)

#### Step 1: Collect Training Data

```bash
python collect_data.py
```

- Show each gesture clearly to the camera
- Press the corresponding key to record samples:
  - `0` for BACKGROUND
  - `1` for INDEX_ONLY
  - `2` for MIDDLE_ONLY
  - `3` for PALM_OPEN
  - `4` for THUMB_ONLY
- Collect 50-200 samples per gesture for best results
- Press `q` to quit when done

Data will be saved to `gestures.csv`

#### Step 2: Train the Model

```bash
python train_model.py
```

This will:
- Load your collected gesture data
- Train a k-NN classifier
- Display accuracy metrics
- Save the model as `gesture_model.joblib`

#### Step 3: Run the Controller

```bash
python gesture_chrome_controller.py
```

Two windows will appear:
1. **GUI Control Panel** - Start/stop, adjust settings, view detected gesture
2. **Camera Preview** - Live feed with hand landmarks and gesture overlay

## ⚙️ Configuration

### In the GUI:
- **Cooldown slider**: Adjust time between gesture triggers (0.2-3.0 seconds)
- **Gesture mappings**: Customize keyboard shortcuts for each gesture
- **Apply settings**: Save your changes

### In Code:
Edit `gesture_chrome_controller.py` to change default mappings:

```python
DEFAULT_MAPPINGS = {
    "MIDDLE_ONLY": [MOD, "w"],        # close tab
    "INDEX_ONLY": [MOD, "t"],         # new tab
    "PALM_OPEN": [MOD, "n"],          # new window
    "THUMB_ONLY": [MOD, "shift", "n"],  # incognito
    "BACKGROUND": None
}
```

## 🎯 Tips for Best Results

1. **Lighting**: Ensure good lighting for better hand detection
2. **Background**: Use a plain background for cleaner detection
3. **Distance**: Keep your hand 1-2 feet from the camera
4. **Hold steady**: Hold gestures for ~0.3 seconds to trigger
5. **Training data**: More diverse samples = better accuracy

## 📁 Project Structure

```
gesture-chrome-controller/
├── collect_data.py              # Data collection script
├── train_model.py               # Model training script
├── gesture_chrome_controller.py # Main controller application
├── gestures.csv                 # Training data (generated)
├── gesture_model.joblib         # Trained model (generated)
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── .gitignore                   # Git ignore rules
```

## 🔧 Troubleshooting

### Camera not opening
- Check if another application is using the camera
- Verify camera permissions in Windows Settings
- Try running as administrator

### Model not found error
- Run `train_model.py` first to create the model
- Ensure `gesture_model.joblib` exists in the project directory

### Low accuracy
- Collect more training samples (aim for 100-200 per gesture)
- Ensure consistent hand positioning during data collection
- Use good lighting and a plain background

### Gestures triggering incorrectly
- Increase the cooldown time in the GUI
- Retrain the model with more samples
- Adjust the dwell time in code (default 0.3 seconds)

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Add new gestures
- Improve gesture recognition accuracy
- Add support for other applications
- Enhance the GUI
- Fix bugs

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- [MediaPipe](https://google.github.io/mediapipe/) for hand tracking
- [scikit-learn](https://scikit-learn.org/) for machine learning
- [OpenCV](https://opencv.org/) for computer vision

## 📧 Contact

For questions or suggestions, please open an issue on GitHub.

---

**Made with ❤️ and hand gestures** 🖐️
