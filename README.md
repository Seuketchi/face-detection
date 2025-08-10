# Face Detection with Random Filipino Labels

A modern face detection system using YOLOv8 with unique random Filipino/Visayan person labels and hybrid object detection.

## ✨ Features

### 🎯 Detection System
- **Hybrid Detection**: Face detection within person bounding boxes + general object detection
- **YOLO Integration**: YOLOv8 for object detection with OpenCV face detection
- **Real-time Processing**: Live camera feed with GPU acceleration support
- **Clean Interface**: No header clutter, no center dots, just clean labels

### 🏷️ Random Person Labels
Each person gets a unique random Filipino/Visayan label:
- **"MO PASAR THIS SEM"** - You will pass this semester
- **"BAGSAKUNON"** - Will fail  
- **"WALAY UYAB"** - No girlfriend/boyfriend
- **"SHIFT NA OY"** - Time to change course
- **"DISKARTE LANG"** - Just use strategy
- **"TAMANG HINTAY LANG"** - Just wait properly
- **"SALAMAT NEXT"** - Thank you, next
- **"BASTA MABUHI"** - As long as alive

### 🎮 Interactive Controls
- **Q** - Quit application
- **L** - Toggle detailed labels on/off
- **M** - Toggle face metrics display
- **B** - Toggle confidence bars
- **F** - Toggle face detection within people
- **O** - Switch between ALL OBJECTS and FACES ONLY mode
- **T** - Toggle movement trails
- **X** - Cycle label styles (Modern/Classic/Minimal)
- **C** - Adjust confidence threshold (0.3/0.5/0.7)
- **S** - Take screenshot
- **R** - Record video
- **H** - Show detailed help

### 📦 Object Detection
Custom labels for common objects:
- **Laptop** → "CODING MACHINE"
- **Cell Phone** → "DISTRACTION DEVICE" 
- **Book** → "KNOWLEDGE SOURCE"
- **Chair** → "STUDY THRONE"
- **Cup** → "CAFFEINE FUEL"
- **Mouse** → "CLICK MASTER"
- **Keyboard** → "TYPE WARRIOR"

## 🚀 Quick Start

### Installation
```bash
# Make sure you're in the project directory
cd face-age-detection

# Activate virtual environment
source .venv/bin/activate

# Install dependencies (if needed)
pip install -r requirements_yolo.txt

# Run the detector
python modern_yolo_detector.py
```

### First Run
- The YOLOv8 model (~6MB) will download automatically
- Give camera permission when prompted
- Multiple people will get different random labels
- Press **H** for help during runtime

## 🖥️ System Requirements

### Minimum
- **OS**: Windows, macOS, or Linux
- **Python**: 3.8+
- **RAM**: 4GB
- **Camera**: Any USB webcam
- **Internet**: For first-time model download

### Recommended  
- **GPU**: NVIDIA GPU with CUDA (auto-detected)
- **RAM**: 8GB+
- **Camera**: HD webcam for better detection

## 🔧 How It Works

1. **YOLO Detection**: Detects 80+ object types including people
2. **Face Analysis**: For each person detected, runs face detection inside their bounding box
3. **Random Labeling**: Assigns unique random Filipino/Visayan labels to each person
4. **Object Labeling**: Shows fun custom labels for detected objects
5. **Clean Display**: Simple, clean interface without clutter

## 📁 Project Structure

```
face-age-detection/
├── modern_yolo_detector.py    # Main detector application  
├── yolov8n.pt                 # YOLOv8 model weights (auto-downloaded)
├── requirements_yolo.txt      # Python dependencies
├── .venv/                     # Virtual environment with all packages
└── README.md                  # This documentation
```

## 🛠️ Troubleshooting

### "No module named 'cv2'"
```bash
source .venv/bin/activate
python modern_yolo_detector.py
```

### Camera Not Found
- Check if camera is connected
- Close other apps using the camera
- Try changing camera index (0, 1, 2) in code

### Low Performance
- System automatically uses GPU if available
- YOLOv8 nano is optimized for speed
- Close other applications for better performance

### Model Download Issues
- Check internet connection
- Model downloads to `~/.ultralytics/` cache
- Delete cache folder to re-download if corrupted

## ⚙️ Customization

### Change Person Labels
Edit the `person_labels` list in `modern_yolo_detector.py`:
```python
self.person_labels = [
    "YOUR CUSTOM LABEL 1",
    "YOUR CUSTOM LABEL 2", 
    # Add more labels...
]
```

### Adjust Detection Settings
```python
# In ModernYOLOFaceDetector.__init__()
confidence_threshold=0.5    # Detection confidence (0.1-0.9)
model_size='n'             # Model size: n, s, m, l, x (bigger = slower but more accurate)
```

### Modify Object Labels
Change the `custom_labels` dictionary to customize object names.

## 📊 Performance

- **Speed**: 30-60 FPS on modern CPUs, higher with GPU
- **Memory**: ~500MB RAM usage
- **Startup**: ~3-5 seconds (including model load)
- **Model Size**: 6MB download on first run

## 🎯 Key Features Summary

✅ **Random unique labels** for each person  
✅ **Clean, minimal interface** without clutter  
✅ **Hybrid detection** (faces in people + object detection)  
✅ **Real-time processing** with GPU acceleration  
✅ **Filipino/Visayan humor** in person labels  
✅ **Interactive controls** for customization  
✅ **Screenshot and recording** capabilities  
✅ **Movement trails** and visual effects  

## 📝 Notes

- **Person labels are randomly assigned** and stay consistent per person during session
- **Face detection only works within person bounding boxes** for accuracy
- **Object detection covers 80+ item types** from YOLO's training
- **All processing happens locally** - no data sent anywhere
- **Virtual environment included** with all dependencies

## 🎉 Ready to Use!

Just run `python modern_yolo_detector.py` and enjoy your personalized face detection system with random Filipino labels! 🚀
