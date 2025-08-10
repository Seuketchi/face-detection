#!/usr/bin/env python3
"""
Modern YOLO Face Detection System
Using Ultralytics YOLOv8 for real-time face detection with enhanced features.
"""

import cv2
import numpy as np
import time
import random
from datetime import datetime
import os
from pathlib import Path

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False

class ModernYOLOFaceDetector:
    """
    Modern YOLO face detection system using YOLOv8 with real-time capabilities.
    """
    
    def __init__(self, model_size='n', confidence_threshold=0.5):
        """
        Initialize modern YOLO face detector.
        
        Args:
            model_size: 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (extra large)
            confidence_threshold: Minimum confidence for detection
        """
        self.confidence_threshold = confidence_threshold
        self.model_size = model_size
        self.model = None
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        self.detection_count = 0
        self.session_start = time.time()
        self.total_faces_detected = 0
        
        # Face tracking and labeling
        self.face_history = []
        self.unique_faces = 0
        self.face_tracker = {}  # Track persistent face IDs
        self.next_face_id = 1
        self.face_quality_history = {}
        
        # Object tracking system (expanded from face tracking)
        self.object_tracker = {}  # Track all objects with persistent IDs
        self.next_object_id = 1
        
        # Enhanced labeling options
        self.show_detailed_labels = True
        self.show_face_metrics = True
        self.show_confidence_bars = True
        self.show_trail = True
        self.label_style = "modern"  # "classic", "modern", "minimal"
        
        # Custom labels and object detection
        self.custom_labels = {
            'laptop': 'CODING MACHINE',
            'cell phone': 'DISTRACTION DEVICE',
            'book': 'KNOWLEDGE SOURCE',
            'chair': 'STUDY THRONE',
            'cup': 'CAFFEINE FUEL',
            'bottle': 'HYDRATION STATION',
            'mouse': 'CLICK MASTER',
            'keyboard': 'TYPE WARRIOR'
        }
        
        # Fun person labels - cycle through these for different people
        self.person_labels = [
            "MO PASAR THIS SEM",
            "BAGSAKUNON", 
            "WALAY UYAB",
            "SHIFT NA OY",
            "DISKARTE LANG",
            "TAMANG HINTAY LANG",
            "SALAMAT NEXT",
            "BASTA MABUHI"
        ]
        
        # Track which label is assigned to which person ID
        self.person_label_assignments = {}
        
        # Enable full object detection (not just faces)
        self.detect_all_objects = True
        self.min_detection_size = 50  # Minimum size for objects
        
        # Face detection within person bounding boxes
        self.detect_faces_in_persons = True
        self.face_cascade = None
        
        print("🎯 Initializing Modern YOLO Face Detection System...")
        self.setup_model()
    
    def setup_model(self):
        """Setup YOLO model for face detection."""
        if not ULTRALYTICS_AVAILABLE:
            print("❌ Ultralytics not available. Installing fallback OpenCV detector...")
            self.setup_fallback_detector()
            return
        
        try:
            # Use YOLOv8 pre-trained model
            model_name = f"yolov8{self.model_size}.pt"
            print(f"📥 Loading YOLO model: {model_name}")
            
            self.model = YOLO(model_name)
            
            # Check if CUDA is available
            import torch
            if torch.cuda.is_available():
                self.device = 'cuda'
                print("🚀 Using GPU acceleration with CUDA")
            else:
                self.device = 'cpu'
                print("💻 Using CPU processing")
            
            # Move model to device
            self.model.to(self.device)
            
            print("✅ Modern YOLO model loaded successfully!")
            
        except Exception as e:
            print(f"❌ Error loading YOLO model: {e}")
            self.setup_fallback_detector()
            
    def setup_fallback_detector(self):
        """Setup OpenCV Haar Cascade as fallback."""
        try:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            self.model = None  # Use OpenCV instead
            print("✅ OpenCV face detection fallback ready!")
        except Exception as e:
            print(f"❌ Error setting up fallback detector: {e}")
    
    def assign_object_ids(self, objects):
        """Assign persistent IDs to tracked objects of any type."""
        if not objects:
            return []
            
        object_data = []
        current_time = time.time()
        
        for i, (x, y, w, h, confidence, obj_class) in enumerate(objects):
            center = (x + w//2, y + h//2)
            object_area = w * h
            
            # Find matching existing object (same class and close position)
            matched_id = None
            min_distance = float('inf')
            
            for obj_id, data in self.object_tracker.items():
                if (current_time - data['last_seen'] < 3.0 and  # 3 second timeout
                    data['class'] == obj_class):  # Same class
                    distance = np.sqrt((center[0] - data['center'][0])**2 + 
                                     (center[1] - data['center'][1])**2)
                    # Adjust distance threshold based on object size
                    threshold = max(100, min(w, h) * 1.5)
                    if distance < min_distance and distance < threshold:
                        min_distance = distance
                        matched_id = obj_id
            
            if matched_id:
                # Update existing object
                self.object_tracker[matched_id].update({
                    'center': center,
                    'bbox': (x, y, w, h),
                    'confidence': confidence,
                    'area': object_area,
                    'last_seen': current_time,
                    'stability': min(self.object_tracker[matched_id]['stability'] + 0.15, 1.0)
                })
                obj_id = matched_id
            else:
                # New object
                obj_id = self.next_object_id
                self.next_object_id += 1
                self.object_tracker[obj_id] = {
                    'center': center,
                    'bbox': (x, y, w, h),
                    'confidence': confidence,
                    'area': object_area,
                    'class': obj_class,
                    'first_seen': current_time,
                    'last_seen': current_time,
                    'stability': 0.2,
                    'detection_count': 1
                }
                
            self.object_tracker[obj_id]['detection_count'] += 1
            object_data.append((obj_id, x, y, w, h, confidence, obj_class))
            
        # Clean up old objects
        to_remove = [oid for oid, data in self.object_tracker.items() 
                    if current_time - data['last_seen'] > 3.0]
        for oid in to_remove:
            # Also clean up person label assignments
            if oid in self.person_label_assignments:
                del self.person_label_assignments[oid]
            del self.object_tracker[oid]
            
        return object_data
    
    def get_object_quality_score(self, w, h, confidence):
        """Calculate comprehensive object quality score."""
        area = w * h
        aspect_ratio = w / h if h > 0 else 1
        
        # Size score (0-1) - adapted for various object sizes
        if area > 20000:
            size_score = 1.0
        elif area > 10000:
            size_score = 0.9
        elif area > 5000:
            size_score = 0.7
        elif area > 2000:
            size_score = 0.5
        else:
            size_score = max(0.2, area / 2000)
            
        # Aspect ratio score (objects can have various ratios)
        aspect_score = min(1.0, 1.0 / max(aspect_ratio, 1.0/aspect_ratio))
        aspect_score = max(0.3, aspect_score)
        
        # Confidence score
        conf_score = confidence
        
        # Overall quality
        quality = (size_score * 0.3 + aspect_score * 0.2 + conf_score * 0.5)
        return min(1.0, quality)
        
    def get_distance_estimate(self, w, h):
        """Estimate distance based on object size (rough approximation)."""
        area = w * h
        if area > 20000:
            return "Very Close"
        elif area > 12000:
            return "Close"
        elif area > 6000:
            return "Normal"
        elif area > 3000:
            return "Far"
        else:
            return "Very Far"
    
    def detect_objects_yolo(self, frame):
        """Detect all objects using YOLO model with custom labels."""
        if self.model is None:
            return self.detect_faces_opencv(frame)
        
        try:
            # Run YOLO inference on all objects
            results = self.model(frame, conf=self.confidence_threshold, verbose=False)
            
            detections = []
            
            # COCO class names for reference
            class_names = {
                0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 5: 'bus',
                6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light', 10: 'fire hydrant',
                11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird', 15: 'cat',
                16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 20: 'elephant', 21: 'bear',
                22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella', 26: 'handbag',
                27: 'tie', 28: 'suitcase', 29: 'frisbee', 30: 'skis', 31: 'snowboard',
                32: 'sports ball', 33: 'kite', 34: 'baseball bat', 35: 'baseball glove',
                36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle',
                40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon',
                45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange',
                50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut',
                55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed',
                60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse',
                65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave',
                69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book',
                74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier',
                79: 'toothbrush'
            }
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Get class ID and confidence
                        class_id = int(box.cls)
                        confidence = float(box.conf)
                        
                        if confidence >= self.confidence_threshold:
                            # Get bounding box coordinates
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            
                            # Convert to (x, y, w, h) format
                            x, y = int(x1), int(y1)
                            w, h = int(x2 - x1), int(y2 - y1)
                            
                            # Filter by minimum size
                            if w >= self.min_detection_size and h >= self.min_detection_size:
                                object_class = class_names.get(class_id, f'object_{class_id}')
                                
                                detection = {
                                    'bbox': (x, y, w, h),
                                    'confidence': confidence,
                                    'class': object_class,
                                    'class_id': class_id
                                }
                                detections.append(detection)
            
            return detections
            
        except Exception as e:
            print(f"❌ YOLO detection error: {e}")
            return self.detect_faces_opencv(frame)
    
    def detect_faces_in_person_region(self, frame, person_bbox):
        """Detect faces within a person's bounding box."""
        if not self.detect_faces_in_persons:
            return []
            
        x, y, w, h = person_bbox
        
        # Extract person region with some padding
        padding = 10
        x1 = max(0, x - padding)
        y1 = max(0, y - padding) 
        x2 = min(frame.shape[1], x + w + padding)
        y2 = min(frame.shape[0], y + h + padding)
        
        person_roi = frame[y1:y2, x1:x2]
        
        if person_roi.size == 0:
            return []
            
        # Setup face cascade if not already done
        if self.face_cascade is None:
            try:
                self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            except:
                return []
        
        # Detect faces in the person region
        gray_roi = cv2.cvtColor(person_roi, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray_roi, 1.1, 4, minSize=(30, 30))
        
        # Convert face coordinates back to full frame coordinates
        face_detections = []
        for (fx, fy, fw, fh) in faces:
            # Adjust coordinates to full frame
            face_x = x1 + fx
            face_y = y1 + fy
            
            # Only include faces that are reasonably within the person box
            if (face_x + fw//2 >= x and face_x + fw//2 <= x + w and 
                face_y + fh//2 >= y and face_y + fh//2 <= y + h):
                face_detections.append((face_x, face_y, fw, fh, 0.9))
        
        return face_detections
    
    def get_person_label(self, person_id, obj_class):
        """Get a unique random label for each person."""
        if obj_class == 'person':
            # Check if this person already has an assigned label
            if person_id not in self.person_label_assignments:
                # Get labels not yet assigned to maintain uniqueness
                used_labels = set(self.person_label_assignments.values())
                available_labels = [label for label in self.person_labels if label not in used_labels]
                
                # If all labels are used, allow reuse (for more than 8 people)
                if not available_labels:
                    available_labels = self.person_labels
                
                # Randomly select from available labels
                self.person_label_assignments[person_id] = random.choice(available_labels)
            
            return self.person_label_assignments[person_id]
        else:
            # For non-person objects, use the regular custom labels
            return self.custom_labels.get(obj_class, obj_class.upper())
    
    def detect_faces_opencv(self, frame):
        """Fallback face detection using OpenCV."""
        if not hasattr(self, 'face_cascade') or self.face_cascade is None:
            return []
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        face_list = []
        for (x, y, w, h) in faces:
            face_list.append({
                'bbox': (x, y, w, h),
                'confidence': 0.8,
                'class': 'person'
            })
        
        return face_list
    
    def draw_detections(self, frame, detections):
        """Draw detection results with enhanced visualization and custom labels."""
        if not detections:
            return
            
        # Convert detections to tracking format if needed
        tracking_objects = []
        for detection in detections:
            if isinstance(detection, dict):
                bbox = detection['bbox']
                confidence = detection['confidence']
                obj_class = detection.get('class', 'unknown')
                tracking_objects.append((bbox[0], bbox[1], bbox[2], bbox[3], confidence, obj_class))
            else:
                # Assume it's legacy format (x, y, w, h, confidence)
                tracking_objects.append((*detection, 'person'))
        
        # Assign persistent IDs to objects
        object_data = self.assign_object_ids(tracking_objects)
        self.detection_count = len(object_data)
        
        for obj_id, x, y, w, h, confidence, obj_class in object_data:
            # Get object tracking data
            obj_info = self.object_tracker[obj_id]
            stability = obj_info['stability']
            age_seconds = time.time() - obj_info['first_seen']
            
            # Calculate enhanced metrics
            quality_score = self.get_object_quality_score(w, h, confidence)
            
            # Get custom label (unique for each person)
            custom_label = self.get_person_label(obj_id, obj_class)
            
            # Dynamic color based on object type and quality
            if obj_class == 'person':
                base_color = (0, 255, 100)  # Green for people
            elif obj_class in ['laptop', 'computer', 'keyboard', 'mouse']:
                base_color = (255, 100, 0)  # Blue for tech
            elif obj_class in ['cup', 'bottle']:
                base_color = (0, 255, 255)  # Yellow for consumables
            elif obj_class in ['chair', 'desk', 'table']:
                base_color = (150, 0, 255)  # Purple for furniture
            else:
                base_color = (100, 100, 255)  # Orange for other objects
            
            # Adjust color based on stability
            if stability > 0.8 and quality_score > 0.8:
                color = base_color
            elif stability > 0.6 and quality_score > 0.6:
                color = tuple(int(c * 0.8) for c in base_color)
            elif stability > 0.4:
                color = tuple(int(c * 0.6) for c in base_color)
            else:
                color = tuple(int(c * 0.4) for c in base_color)
            
            # SPECIAL HANDLING FOR PEOPLE - Detect faces within person bounding box
            faces_in_person = []
            if obj_class == 'person':
                faces_in_person = self.detect_faces_in_person_region(frame, (x, y, w, h))
            
            # Draw bounding box
            thickness = 2
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
            
            # Draw corner markers for stable detections
            if stability > 0.6:
                corner_size = 15
                corner_thickness = 3
                cv2.line(frame, (x, y), (x + corner_size, y), color, corner_thickness)
                cv2.line(frame, (x, y), (x, y + corner_size), color, corner_thickness)
                cv2.line(frame, (x + w, y), (x + w - corner_size, y), color, corner_thickness)
                cv2.line(frame, (x + w, y), (x + w, y + corner_size), color, corner_thickness)
            
            # Draw face boxes within person
            for face_x, face_y, face_w, face_h, face_conf in faces_in_person:
                face_color = tuple(min(255, c + 50) for c in color)
                cv2.rectangle(frame, (face_x, face_y), (face_x + face_w, face_y + face_h), face_color, 2)
                cv2.putText(frame, "FACE", (face_x, face_y - 5), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, face_color, 1)
            
            # Enhanced labeling
            if self.show_detailed_labels:
                # Object-specific emojis
                emoji = {
                    'person': '🎓', 'laptop': '💻', 'cell phone': '📱', 'book': '📚',
                    'chair': '🪑', 'cup': '☕', 'bottle': '🍶', 'mouse': '🖱️',
                    'keyboard': '⌨️'
                }.get(obj_class, '📦')
                
                # Create main label
                if obj_class == 'person':
                    if faces_in_person:
                        face_count = len(faces_in_person)
                        main_label = f"{emoji} {custom_label} ({face_count} face{'s' if face_count != 1 else ''})"
                    else:
                        main_label = f"{emoji} {custom_label}"
                else:
                    main_label = f"{emoji} {custom_label}"
                
                # Calculate label size
                font_scale = 0.6
                font_thickness = 2
                label_size = cv2.getTextSize(main_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)[0]
                
                # Simple label background
                label_height = 25
                label_width = label_size[0] + 10
                
                # Clean background rectangle
                cv2.rectangle(frame, (x, y - label_height), (x + label_width, y), color, -1)
                
                # White text on colored background
                cv2.putText(frame, main_label, (x + 5, y - 8), 
                          cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness)
                
                # Optional: Simple confidence display
                if self.show_confidence_bars:
                    conf_text = f"{confidence:.0%}"
                    cv2.putText(frame, conf_text, (x + w - 40, y - 8), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Enhanced metrics
                if self.show_face_metrics and self.label_style != "minimal":
                    if obj_class == 'person':
                        face_info = f"Faces: {len(faces_in_person)}" if faces_in_person else "No faces"
                        info_text = f"ID:{obj_id} | {w}x{h} | {age_seconds:.1f}s | {face_info}"
                    else:
                        info_text = f"ID:{obj_id} | {w}x{h} | {age_seconds:.1f}s | {obj_class}"
                    
                    cv2.putText(frame, info_text, (x, y + h + 15), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
            # Movement trail
            if hasattr(self, 'show_trail') and self.show_trail and stability > 0.7:
                center_x, center_y = x + w // 2, y + h // 2
                
                if not hasattr(self, 'position_history'):
                    self.position_history = {}
                    
                if obj_id not in self.position_history:
                    self.position_history[obj_id] = []
                
                self.position_history[obj_id].append((center_x, center_y))
                trail_length = 12 if obj_class == 'person' else 6
                if len(self.position_history[obj_id]) > trail_length:
                    self.position_history[obj_id].pop(0)
                
                # Draw trail
                for i, (px, py) in enumerate(self.position_history[obj_id][:-1]):
                    alpha = (i + 1) / len(self.position_history[obj_id])
                    trail_color = tuple(int(c * alpha * 0.6) for c in color)
                    size = max(1, int(3 * alpha) if obj_class == 'person' else int(2 * alpha))
                    cv2.circle(frame, (px, py), size, trail_color, -1)
    
    def draw_advanced_ui(self, frame):
        """Draw minimal user interface - just bottom controls."""
        height, width = frame.shape[:2]
        
        # Bottom controls panel
        controls_overlay = frame.copy()
        cv2.rectangle(controls_overlay, (0, height - 60), (width, height), (0, 0, 0), -1)
        cv2.addWeighted(controls_overlay, 0.8, frame, 0.2, 0, frame)
        
        # Controls text
        controls = [
            "Q: Quit",
            "L: Labels",
            "M: Metrics", 
            "B: Bars",
            "F: Faces",
            "O: Objects"
        ]
        
        for i, control in enumerate(controls):
            cv2.putText(frame, control, (10 + i * 90, height - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Additional controls on second row
        controls2 = [
            "T: Trail",
            "X: Style", 
            "R: Record",
            "S: Photo"
        ]
        
        for i, control in enumerate(controls2):
            cv2.putText(frame, control, (10 + i * 100, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)
        
        # Current settings display
        settings_text = f"Mode:{'OBJECTS' if self.detect_all_objects else 'FACES'} | Faces:{'ON' if self.detect_faces_in_persons else 'OFF'} | C: Conf | H: Help"
        cv2.putText(frame, settings_text, (width - 650, height - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 200, 100), 1)
        
        # Session timer
        session_time = time.time() - self.session_start
        timer_text = f"Session: {session_time:.0f}s"
        cv2.putText(frame, timer_text, (10, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    
    def update_fps(self):
        """Update FPS calculation."""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.fps_start_time)
            self.fps_counter = 0
            self.fps_start_time = current_time
    
    def save_screenshot(self, frame):
        """Save screenshot with metadata."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"yolo_face_detection_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        
        print(f"📸 Screenshot saved: {filename}")
        print(f"   Faces detected: {self.detection_count}")
        print(f"   Engine: {'YOLOv8' if (ULTRALYTICS_AVAILABLE and self.model) else 'OpenCV'}")
    
    def start_detection(self):
        """Start real-time face detection with enhanced features."""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Error: Could not open webcam.")
            return
        
        # Set optimal camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Get actual camera properties
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        
        print("🎥 Modern YOLO Face Detection started!")
        print(f"📹 Camera: {actual_width}x{actual_height} @ {actual_fps}fps")
        print(f"🧠 Engine: {'YOLOv8' if (ULTRALYTICS_AVAILABLE and self.model) else 'OpenCV'}")
        print(f"🎯 Confidence: {self.confidence_threshold}")
        print("📊 Features: Real-time detection, advanced UI, performance monitoring")
        
        recording = False
        video_writer = None
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("❌ Error: Could not read frame from webcam.")
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Detect objects (or faces for compatibility)
                if self.detect_all_objects:
                    detections = self.detect_objects_yolo(frame)
                else:
                    faces = self.detect_faces_opencv(frame)
                    detections = faces
                
                self.detection_count = len(detections)
                self.total_faces_detected += len([d for d in detections if d.get('class') == 'person'])
                
                # Draw detections
                self.draw_detections(frame, detections)
                
                # Draw advanced UI
                self.draw_advanced_ui(frame)
                
                # Update FPS
                self.update_fps()
                
                # Record if enabled
                if recording and video_writer is not None:
                    video_writer.write(frame)
                
                # Show frame
                cv2.imshow('Modern YOLO Face Detection', frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("👋 Shutting down Modern YOLO face detector...")
                    break
                elif key == ord('s'):
                    self.save_screenshot(frame)
                elif key == ord('p'):
                    self.save_screenshot(frame)
                elif key == ord('f'):
                    # Toggle face detection within people
                    self.detect_faces_in_persons = not self.detect_faces_in_persons
                    status = "ON" if self.detect_faces_in_persons else "OFF"
                    print(f"👤 Face detection in people: {status}")
                elif key == ord('o'):
                    # Toggle object detection mode
                    self.detect_all_objects = not self.detect_all_objects
                    mode = "ALL OBJECTS" if self.detect_all_objects else "FACES ONLY"
                    print(f"🔍 Detection mode: {mode}")
                elif key == ord('x'):
                    # Cycle through label styles
                    styles = ["modern", "classic", "minimal"]
                    current_index = styles.index(self.label_style)
                    self.label_style = styles[(current_index + 1) % len(styles)]
                    print(f"🎨 Label style: {self.label_style.upper()}")
                elif key == ord('r'):
                    if not recording:
                        # Start recording
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        filename = f"yolo_face_detection_{timestamp}.mp4"
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        video_writer = cv2.VideoWriter(filename, fourcc, 20.0, (actual_width, actual_height))
                        recording = True
                        print(f"🔴 Started recording: {filename}")
                    else:
                        # Stop recording
                        recording = False
                        if video_writer:
                            video_writer.release()
                            video_writer = None
                        print("⏹️ Stopped recording")
                elif key == ord('c'):
                    # Toggle confidence threshold
                    if self.confidence_threshold == 0.5:
                        self.confidence_threshold = 0.3
                    elif self.confidence_threshold == 0.3:
                        self.confidence_threshold = 0.7
                    else:
                        self.confidence_threshold = 0.5
                    print(f"🎯 Confidence threshold: {self.confidence_threshold}")
                elif key == ord('l'):
                    # Toggle detailed labels
                    self.show_detailed_labels = not self.show_detailed_labels
                    status = "ON" if self.show_detailed_labels else "OFF"
                    print(f"🏷️ Detailed labels: {status}")
                elif key == ord('m'):
                    # Toggle face metrics
                    self.show_face_metrics = not self.show_face_metrics
                    status = "ON" if self.show_face_metrics else "OFF"
                    print(f"📊 Face metrics: {status}")
                elif key == ord('b'):
                    # Toggle confidence bars
                    self.show_confidence_bars = not self.show_confidence_bars
                    status = "ON" if self.show_confidence_bars else "OFF"
                    print(f"📈 Confidence bars: {status}")
                elif key == ord('t'):
                    # Toggle tracking trail
                    if hasattr(self, 'show_trail'):
                        self.show_trail = not self.show_trail
                    else:
                        self.show_trail = True
                    if not self.show_trail:
                        self.position_history = {}  # Clear trail
                    status = "ON" if self.show_trail else "OFF"
                    print(f"🔄 Movement trail: {status}")
                elif key == ord('h'):
                    print("\n📖 Enhanced YOLO Object Detection Help:")
                    print("   🚪 Q - Quit application")
                    print("   📸 S/P - Save screenshot")
                    print("   🎬 R - Toggle recording")
                    print("   🎯 C - Cycle confidence threshold (0.3/0.5/0.7)")
                    print("   🏷️ L - Toggle detailed labels")
                    print("   📊 M - Toggle object metrics")
                    print("   📈 B - Toggle confidence bars")
                    print("   🔄 T - Toggle movement trail")
                    print("   👤 F - Toggle face detection in people")
                    print("   🔍 O - Toggle detection mode (faces/all objects)")
                    print("   🎨 X - Cycle label styles (modern/classic/minimal)")
                    print("   ❓ H - Show this help")
                    print(f"\n   Current Settings:")
                    print(f"   • Detection: {'ALL OBJECTS' if self.detect_all_objects else 'FACES ONLY'}")
                    print(f"   • Face Detection in People: {'ON' if self.detect_faces_in_persons else 'OFF'}")
                    print(f"   • Style: {self.label_style.upper()}")
                    print(f"   • Labels: {'ON' if self.show_detailed_labels else 'OFF'}")
                    print(f"   • Metrics: {'ON' if self.show_face_metrics else 'OFF'}")
                    print(f"   • Bars: {'ON' if self.show_confidence_bars else 'OFF'}")
                    print(f"   • Confidence: {self.confidence_threshold}")
                    print(f"\n   🎯 Detection Modes:")
                    print(f"   • People: Person bounding box + face detection inside")
                    print(f"   • Objects: Simple object detection with custom labels")
                    print(f"\n   👥 Person Labels (randomly assigned):")
                    for label in self.person_labels[:6]:  # Show first 6
                        print(f"   • {label}")
                    if len(self.person_labels) > 6:
                        print(f"   • ... and {len(self.person_labels)-6} more!")
                    print(f"\n   📝 Object Labels:")
                    for original, custom in list(self.custom_labels.items())[:4]:
                        print(f"   • {original} → {custom}")
                
        except KeyboardInterrupt:
            print("\n🛑 Detection interrupted by user.")
        finally:
            # Cleanup
            cap.release()
            if video_writer:
                video_writer.release()
            cv2.destroyAllWindows()
            
            # Print comprehensive session statistics
            session_duration = time.time() - self.session_start
            print(f"\n📊 Modern YOLO Detection Session Complete!")
            print(f"   Engine: {'YOLOv8 (' + self.model_size.upper() + ')' if (ULTRALYTICS_AVAILABLE and self.model) else 'OpenCV Fallback'}")
            print(f"   Session duration: {session_duration:.1f} seconds")
            print(f"   Average FPS: {self.current_fps:.1f}")
            print(f"   Total face detections: {self.total_faces_detected}")
            print(f"   Final confidence threshold: {self.confidence_threshold}")
            print(f"   Performance: {'GPU' if hasattr(self, 'device') and self.device == 'cuda' else 'CPU'}")
            print("🎯 Modern YOLO face detection system shutdown complete.")


def main():
    """Main function to run Modern YOLO face detection."""
    try:
        print("🚀 Starting Modern YOLO Face Detection System...")
        print("🔧 Checking dependencies...")
        
        if ULTRALYTICS_AVAILABLE:
            print("✅ Ultralytics YOLOv8 available")
        else:
            print("⚠️  Ultralytics not found - will use OpenCV fallback")
            print("💡 Install with: pip install ultralytics")
        
        # Create detector with configurable settings
        detector = ModernYOLOFaceDetector(
            model_size='n',  # nano for fastest performance, use 's', 'm', 'l', 'x' for better accuracy
            confidence_threshold=0.5
        )
        
        detector.start_detection()
        
    except Exception as e:
        print(f"❌ Error starting Modern YOLO detector: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
