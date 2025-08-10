# Face Detection with Filipino Labels

Real-time face detection system using YOLOv8 with custom Filipino/Visayan person labels.

## Features

- Hybrid detection: face detection within person bounding boxes + object detection
- YOLOv8 integration with OpenCV face detection
- Real-time processing with GPU acceleration support
- Clean interface without header clutter
- Random unique Filipino/Visayan labels for each person
- Interactive controls for customization

## Person Labels

The system randomly assigns unique Filipino/Visayan labels to each detected person:

- "MO PASAR THIS SEM" (You will pass this semester)
- "BAGSAKUNON" (Will fail)  
- "WALAY UYAB" (No girlfriend/boyfriend)
- "SHIFT NA OY" (Time to change course)
- "DISKARTE LANG" (Just use strategy)
- "TAMANG HINTAY LANG" (Just wait properly)
- "SALAMAT NEXT" (Thank you, next)
- "BASTA MABUHI" (As long as alive)

## Controls

- Q - Quit application
- L - Toggle detailed labels on/off
- M - Toggle face metrics display
- B - Toggle confidence bars
- F - Toggle face detection within people
- O - Switch between ALL OBJECTS and FACES ONLY mode
- T - Toggle movement trails
- X - Cycle label styles (Modern/Classic/Minimal)
- C - Adjust confidence threshold (0.3/0.5/0.7)
- S - Take screenshot
- R - Record video
- H - Show detailed help

## Object Detection

Custom labels for common objects:
- Laptop → "CODING MACHINE"
- Cell Phone → "DISTRACTION DEVICE" 
- Book → "KNOWLEDGE SOURCE"
- Chair → "STUDY THRONE"
- Cup → "CAFFEINE FUEL"
- Mouse → "CLICK MASTER"
- Keyboard → "TYPE WARRIOR"

## Installation
```bash
# Clone or download the repository
cd face-age-detection

# Create virtual environment
python -m venv .venv

# Activate virtual environment
source .venv/bin/activate    # Linux/Mac
# OR
.venv\Scripts\activate       # Windows

# Install dependencies
pip install -r requirements_yolo.txt

# Run the detector
python modern_yolo_detector.py
```

## First Run

- The YOLOv8 model (~6MB) will download automatically
- Give camera permission when prompted
- Multiple people will get different random labels
- Press H for help during runtime

## System Requirements

### Minimum
- OS: Windows, macOS, or Linux
- Python: 3.8+
- RAM: 4GB
- Camera: Any USB webcam
- Internet: For first-time model download

### Recommended  
- GPU: NVIDIA GPU with CUDA (auto-detected)
- RAM: 8GB+
- Camera: HD webcam for better detection

## How It Works

1. YOLO Detection: Detects 80+ object types including people
2. Face Analysis: For each person detected, runs face detection inside their bounding box
3. Random Labeling: Assigns unique random Filipino/Visayan labels to each person
4. Object Labeling: Shows fun custom labels for detected objects
5. Clean Display: Simple, clean interface without clutter

## File Structure

```
face-age-detection/
├── modern_yolo_detector.py    # Main detector application  
├── requirements_yolo.txt      # Python dependencies
├── README.md                  # This documentation
├── .gitignore                 # Git ignore file
└── .venv/                     # Virtual environment (created locally)
```

Note: The .venv/ folder and yolov8n.pt model file are not included in Git - they're created/downloaded locally.

## Troubleshooting

### First Time Setup Issues
```bash
# Make sure you create the virtual environment first
python -m venv .venv
source .venv/bin/activate
pip install -r requirements_yolo.txt
```

### "No module named 'cv2'"
- Make sure virtual environment is activated: `source .venv/bin/activate`
- Install dependencies: `pip install -r requirements_yolo.txt`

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
- Model downloads to ~/.ultralytics/ cache
- Delete cache folder to re-download if corrupted

## Customization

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

## Performance

- Speed: 30-60 FPS on modern CPUs, higher with GPU
- Memory: ~500MB RAM usage
- Startup: ~3-5 seconds (including model load)
- Model Size: 6MB download on first run

## Notes

- Person labels are randomly assigned and stay consistent per person during session
- Face detection only works within person bounding boxes for accuracy
- Object detection covers 80+ item types from YOLO's training
- All processing happens locally - no data sent anywhere
- Virtual environment must be created locally (not included in Git)

## Getting Started

1. Create virtual environment: `python -m venv .venv`
2. Activate it: `source .venv/bin/activate`
3. Install dependencies: `pip install -r requirements_yolo.txt`
4. Run: `python modern_yolo_detector.py`
