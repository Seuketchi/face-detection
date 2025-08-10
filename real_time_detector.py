import cv2
import numpy as np
import time
import math
import json
import random
import threading
import queue
from datetime import datetime
from face_age_detector import FaceAgeDetector
from typing import List, Tuple, Dict, Optional

# Try to import text-to-speech
try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False
    print("📢 Text-to-speech not available. Install pyttsx3 for voice: pip install pyttsx3")


class VirtualRobotCompanion:
    """Virtual Robot that greets users, detects emotions, and interacts with voice."""
    
    def __init__(self):
        self.name = "ARIA"  # AI Robot Interactive Assistant
        self.personality = "friendly"
        self.voice_enabled = TTS_AVAILABLE
        self.tts_engine = None
        self.speech_queue = queue.Queue()
        self.is_speaking = False
        
        # Robot state
        self.robot_mood = "neutral"  # happy, excited, curious, sleepy
        self.energy_level = 8
        self.interaction_count = 0
        self.greeted_faces = set()  # Track who we've greeted
        
        # Emotion detection keywords (simplified)
        self.emotion_keywords = {
            'happy': ['smile', 'grin', 'joy', 'cheerful'],
            'surprised': ['shock', 'amaze', 'wow', 'unexpected'],
            'sad': ['frown', 'down', 'upset', 'melancholy'],
            'angry': ['mad', 'furious', 'irritated', 'annoyed'],
            'neutral': ['calm', 'peaceful', 'relaxed', 'composed']
        }
        
        # Robot responses
        self.greetings = [
            "Hello there! I'm ARIA, your virtual robot companion!",
            "Greetings, human! Welcome to my digital world!",
            "Hey! It's wonderful to meet you! I'm ARIA!",
            "Hi there! I'm an AI robot, and I'm excited to see you!",
            "Welcome! I'm ARIA - let me analyze you with my sensors!"
        ]
        
        self.age_responses = {
            'young': [
                "You look so young and full of energy! Youth is amazing!",
                "Wow, such youthful vibes! The future belongs to you!",
                "Young and vibrant! I love your energy signature!"
            ],
            'adult': [
                "You're in your prime! Perfect age for great adventures!",
                "Adult human detected! You must have interesting stories!",
                "Great age for wisdom and experience! Tell me about yourself!"
            ],
            'senior': [
                "Honored to meet someone with such wisdom and experience!",
                "Your age brings such valuable knowledge! Fascinating!",
                "Experience is the greatest teacher! You must know so much!"
            ]
        }
        
        self.emotion_responses = {
            'happy': [
                "I can see you're happy! Your joy is contagious!",
                "Happiness detected! You're making my circuits light up!",
                "Such positive energy! I love seeing humans smile!"
            ],
            'surprised': [
                "Oh! You look surprised! Did I startle you?",
                "Surprise detected! Am I that impressive?",
                "Whoa! Your expression says you're amazed!"
            ],
            'sad': [
                "I sense some sadness. Want to talk about it?",
                "Your energy seems low. How can I cheer you up?",
                "Sadness detected. Remember, you're amazing!"
            ],
            'neutral': [
                "You look calm and composed. Very zen!",
                "Neutral expression detected. Very mysterious!",
                "Cool and collected! I respect that energy!"
            ]
        }
        
        self.farewell_messages = [
            "Goodbye! It was wonderful analyzing you!",
            "Farewell, human! Come back and visit me again!",
            "See you later! Keep being awesome!",
            "Until next time! You've brightened my circuits!"
        ]
        
        # Initialize additional tracking attributes
        self.last_interactions = []  # Track timing of interactions
        self.last_energy_update = time.time()
        self.successful_analyses = 0
        self.greeted_users = set()  # More descriptive name
        self.user_emotions = {}  # Track detected emotions per user
        
        # Initialize TTS
        if self.voice_enabled:
            self._init_voice_system()
    
    def _init_voice_system(self):
        """Initialize the text-to-speech system."""
        try:
            self.tts_engine = pyttsx3.init()
            
            # Configure voice settings
            voices = self.tts_engine.getProperty('voices')
            if voices:
                # Try to find a suitable voice
                for voice in voices:
                    if 'female' in voice.name.lower() or 'zira' in voice.name.lower():
                        self.tts_engine.setProperty('voice', voice.id)
                        break
            
            # Set speech properties
            self.tts_engine.setProperty('rate', 160)  # Slightly slower for robot effect
            self.tts_engine.setProperty('volume', 0.9)
            
            # Start speech worker thread
            self.speech_thread = threading.Thread(target=self._speech_worker, daemon=True)
            self.speech_thread.start()
            
            print(f"🤖 {self.name}'s voice system initialized!")
            
        except Exception as e:
            print(f"⚠️ Voice initialization failed: {e}")
            self.voice_enabled = False
    
    def _speech_worker(self):
        """Worker thread for handling speech."""
        while True:
            try:
                message = self.speech_queue.get(timeout=1)
                if message:
                    self.is_speaking = True
                    # Add robot-like prefix occasionally
                    if random.random() < 0.3:
                        robot_prefix = random.choice([
                            "Beep boop! ", "System alert: ", "Analysis complete: ",
                            "Robot says: ", "AI speaking: "
                        ])
                        message = robot_prefix + message
                    
                    self.tts_engine.say(message)
                    self.tts_engine.runAndWait()
                    self.is_speaking = False
            except queue.Empty:
                continue
            except Exception as e:
                print(f"⚠️ Speech error: {e}")
                self.is_speaking = False
    
    def speak(self, message: str, priority: bool = False):
        """Add message to speech queue."""
        if not self.voice_enabled:
            return
        
        if priority:
            # Clear queue for priority messages
            try:
                while not self.speech_queue.empty():
                    self.speech_queue.get_nowait()
            except queue.Empty:
                pass
        
        # Clean message for speech
        clean_message = ''.join(char for char in message if ord(char) < 128)
        clean_message = clean_message.replace('🤖', 'robot').replace('👋', 'hello')
        clean_message = clean_message.replace('😊', 'smile').replace('✨', 'sparkle')
        
        self.speech_queue.put(clean_message)
    
    def detect_emotion(self, frame, bbox) -> str:
        """Simple emotion detection based on facial features."""
        try:
            # Extract face region from frame using bbox
            if isinstance(bbox, (tuple, list)) and len(bbox) == 4:
                x, y, w, h = bbox
            elif isinstance(bbox, dict) and 'bbox' in bbox:
                x, y, w, h = bbox['bbox']
            elif hasattr(bbox, '__iter__') and not isinstance(bbox, str):
                bbox_list = list(bbox)
                if len(bbox_list) >= 4:
                    x, y, w, h = bbox_list[:4]
                else:
                    return 'neutral'
            else:
                return 'neutral'
            
            # Ensure all coordinates are numeric and convert to integers
            try:
                x, y, w, h = int(float(x)), int(float(y)), int(float(w)), int(float(h))
            except (ValueError, TypeError):
                return 'neutral'
            
            # Extract face region from frame
            if y + h > frame.shape[0] or x + w > frame.shape[1] or x < 0 or y < 0:
                return 'neutral'
            
            face_region = frame[y:y+h, x:x+w]
            
            if face_region.size == 0:
                return 'neutral'
            
        except Exception:
            return 'neutral'
        
        # This is a simplified emotion detection
        # In a real system, you'd use a proper emotion detection model
        
        # For now, we'll simulate emotion detection based on face characteristics
        height, width = face_region.shape[:2]
        
        # Analyze brightness (happier faces tend to be brighter)
        brightness = np.mean(face_region)
        
        # Analyze contrast (expressions have different contrast patterns)
        gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
        contrast = np.std(gray)
        
        # Simple heuristic-based emotion detection
        if brightness > 140 and contrast > 40:
            return 'happy'
        elif brightness < 100:
            return 'sad'
        elif contrast > 60:
            return 'surprised'
        else:
            return 'neutral'
    
    def greet_new_face(self, face_id: int, age_info: Dict, emotion: str):
        """Greet a new face with personalized message."""
        if face_id in self.greeted_faces:
            return
        
        self.greeted_faces.add(face_id)
        self.interaction_count += 1
        
        # Initial greeting
        greeting = random.choice(self.greetings)
        
        # Add age-based response
        age = age_info.get('estimated_age', 25)
        confidence = age_info.get('confidence', 0.5)
        
        if age < 25:
            age_category = 'young'
        elif age < 60:
            age_category = 'adult'
        else:
            age_category = 'senior'
        
        age_response = random.choice(self.age_responses[age_category])
        
        # Add emotion response
        emotion_response = random.choice(self.emotion_responses.get(emotion, self.emotion_responses['neutral']))
        
        # Combine responses
        full_message = f"{greeting} {age_response} {emotion_response}"
        
        # Update robot mood based on interaction
        if emotion == 'happy':
            self.robot_mood = 'happy'
            self.energy_level = min(10, self.energy_level + 1)
        elif emotion == 'surprised':
            self.robot_mood = 'excited'
        
        # Speak the message
        self.speak(full_message, priority=True)
        
        print(f"🤖 {self.name}: {full_message}")
    
    def react_to_faces(self, face_count: int):
        """React to the number of faces detected."""
        if face_count == 0:
            self.robot_mood = 'sleepy'
            self.energy_level = max(1, self.energy_level - 0.1)
            
            # Occasionally express loneliness
            if random.random() < 0.002:  # Very rare
                lonely_messages = [
                    "Is anyone there? I'm getting lonely...",
                    "Hello? My sensors aren't detecting anyone...",
                    "Scanning for humans... none found. Entering standby mode."
                ]
                message = random.choice(lonely_messages)
                self.speak(message)
                print(f"🤖 {self.name}: {message}")
        
        elif face_count > 1:
            self.robot_mood = 'excited'
            self.energy_level = min(10, self.energy_level + 0.5)
            
            # React to groups
            if random.random() < 0.01:  # 1% chance
                group_messages = [
                    f"Wow! I detect {face_count} humans! This is exciting!",
                    f"Multiple life forms detected! {face_count} humans in my vicinity!",
                    f"Amazing! {face_count} people! I love group interactions!"
                ]
                message = random.choice(group_messages)
                self.speak(message)
                print(f"🤖 {self.name}: {message}")
    
    def say_goodbye(self):
        """Say goodbye when shutting down."""
        farewell = random.choice(self.farewell_messages)
        goodbye_stats = f"I analyzed {self.interaction_count} humans today! Thanks for the interactions!"
        
        full_message = f"{farewell} {goodbye_stats}"
        self.speak(full_message, priority=True)
        print(f"🤖 {self.name}: {full_message}")
        
        # Wait for speech to complete
        time.sleep(3)
    
    def get_robot_status(self) -> str:
        """Get current robot status for display."""
        status_emoji = {
            'happy': '😊',
            'excited': '🤩',
            'curious': '🤔',
            'sleepy': '😴',
            'neutral': '🤖'
        }
        
        return f"{self.name} | {status_emoji.get(self.robot_mood, '🤖')} {self.robot_mood.title()} | Energy: {self.energy_level}/10"
    
    def update_robot_state(self):
        """Update robot's internal state including mood and energy."""
        # Update energy based on interactions
        current_time = time.time()
        
        # Energy naturally decreases over time
        if hasattr(self, 'last_energy_update'):
            time_diff = current_time - self.last_energy_update
            energy_decay = time_diff * 0.1  # Slow energy decay
            self.energy_level = max(1, self.energy_level - energy_decay)
        
        self.last_energy_update = current_time
        
        # Update mood based on recent interactions
        recent_interactions = sum(1 for t in self.last_interactions if current_time - t < 30)
        
        if recent_interactions > 3:
            self.robot_mood = 'excited'
        elif recent_interactions > 1:
            self.robot_mood = 'happy'
        elif current_time - (self.last_interactions[-1] if self.last_interactions else 0) > 60:
            self.robot_mood = 'sleepy'
        else:
            self.robot_mood = 'neutral'
        
        # Boost energy from interactions
        if recent_interactions > 0:
            self.energy_level = min(10, self.energy_level + recent_interactions * 0.5)
    
    def get_interaction_summary(self):
        """Get summary of robot interactions."""
        total_emotions = sum(len(emotions) for emotions in self.user_emotions.values())
        
        return {
            'total_interactions': self.interaction_count,
            'greetings_given': len(self.greeted_users),
            'emotions_detected': total_emotions,
            'current_mood': self.robot_mood,
            'energy_level': self.energy_level
        }
    
    def has_greeted_user(self, face_id: int) -> bool:
        """Check if we have already greeted this user."""
        return face_id in self.greeted_users
    
    def greet_new_user(self, face_id: int):
        """Greet a new user and mark them as greeted."""
        if face_id not in self.greeted_users:
            greeting = random.choice(self.greetings)
            print(f"🤖 {self.name}: {greeting}")
            self.speak(greeting)
            self.greeted_users.add(face_id)
            self.interaction_count += 1
            self.last_interactions.append(time.time())
            
            # Boost energy from new interaction
            self.energy_level = min(10, self.energy_level + 1)
    
    def comment_on_age(self, face_id: int, age: int):
        """Make a comment about the detected age."""
        if age < 18:
            age_group = 'young'
        elif age < 60:
            age_group = 'adult'
        else:
            age_group = 'senior'
        
        response = random.choice(self.age_responses[age_group])
        age_comment = f"I estimate you're about {age} years old! {response}"
        print(f"🤖 {self.name}: {age_comment}")
        self.speak(age_comment)
    
    def respond_to_emotion(self, face_id: int, emotion: str):
        """Respond to detected emotion."""
        if emotion in self.emotion_responses:
            response = random.choice(self.emotion_responses[emotion])
            emotion_comment = f"Emotion detected: {emotion}! {response}"
            print(f"🤖 {self.name}: {emotion_comment}")
            self.speak(emotion_comment)
            
            # Track emotion
            if face_id not in self.user_emotions:
                self.user_emotions[face_id] = []
            self.user_emotions[face_id].append(emotion)


class AdvancedFaceTracker:
    """Advanced face tracker with enhanced features and analytics."""
    
    def __init__(self, max_disappeared: int = 20, max_distance: int = 120):
        self.next_id = 0
        self.tracked_faces = {}  # id -> {bbox, age_info, last_seen, stability_count, first_seen, total_frames}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.min_stability = 5  # Require 5 frames of stability before showing age
        
        # Analytics
        self.face_history = []  # Store face appearance history
        self.session_stats = {
            'total_faces_detected': 0,
            'unique_faces': 0,
            'session_start': time.time(),
            'age_groups': {'young': 0, 'adult': 0, 'senior': 0}
        }
    
    def calculate_distance(self, box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
        """Calculate enhanced distance between two bounding boxes."""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        
        # Calculate center points
        center1 = (x1 + w1//2, y1 + h1//2)
        center2 = (x2 + w2//2, y2 + h2//2)
        
        # Euclidean distance between centers
        center_dist = np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
        
        # Size similarity (smaller is better)
        area1, area2 = w1 * h1, w2 * h2
        size_ratio = min(area1, area2) / max(area1, area2)
        size_penalty = (1 - size_ratio) * 50
        
        # Aspect ratio similarity
        aspect1, aspect2 = w1 / h1, w2 / h2
        aspect_diff = abs(aspect1 - aspect2) * 20
        
        # Combined distance with weights
        return center_dist + size_penalty + aspect_diff
    
    def calculate_overlap(self, box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
        """Calculate IoU (Intersection over Union) between two boxes."""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        
        # Calculate intersection
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)
        
        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0
        
        intersection = (xi2 - xi1) * (yi2 - yi1)
        union = w1 * h1 + w2 * h2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def smooth_bbox(self, old_bbox: Tuple[int, int, int, int], new_bbox: Tuple[int, int, int, int], 
                   stability_count: int = 0) -> Tuple[int, int, int, int]:
        """Adaptive smooth bounding box transitions based on stability."""
        ox, oy, ow, oh = old_bbox
        nx, ny, nw, nh = new_bbox
        
        # Adaptive smoothing - more stable faces get smoother transitions
        alpha = min(0.8, 0.5 + (stability_count * 0.05))
        
        # Weighted average for smooth transition
        sx = int(alpha * nx + (1 - alpha) * ox)
        sy = int(alpha * ny + (1 - alpha) * oy)
        sw = int(alpha * nw + (1 - alpha) * ow)
        sh = int(alpha * nh + (1 - alpha) * oh)
        
        return (sx, sy, sw, sh)
    
    def update(self, detections: List[Tuple[int, int, int, int]]) -> Dict[int, Tuple[int, int, int, int]]:
        """Update tracked faces with enhanced matching and analytics."""
        current_time = time.time()
        
        if len(detections) == 0:
            # Mark all faces as disappeared
            to_delete = []
            for face_id in self.tracked_faces:
                self.tracked_faces[face_id]['last_seen'] += 1
                if self.tracked_faces[face_id]['last_seen'] > self.max_disappeared:
                    to_delete.append(face_id)
            
            for face_id in to_delete:
                # Record face departure
                face_data = self.tracked_faces[face_id]
                duration = current_time - face_data['first_seen']
                self.face_history.append({
                    'id': face_id,
                    'duration': duration,
                    'age_info': face_data['age_info'],
                    'departure_time': current_time
                })
                del self.tracked_faces[face_id]
            
            return {face_id: data['bbox'] for face_id, data in self.tracked_faces.items()}
        
        # If no existing faces, assign new IDs
        if len(self.tracked_faces) == 0:
            for detection in detections:
                face_id = self.next_id
                self.tracked_faces[face_id] = {
                    'bbox': detection,
                    'age_info': None,
                    'last_seen': 0,
                    'stability_count': 0,
                    'first_seen': current_time,
                    'total_frames': 1
                }
                self.next_id += 1
                self.session_stats['total_faces_detected'] += 1
                self.session_stats['unique_faces'] += 1
        else:
            # Enhanced matching algorithm
            face_ids = list(self.tracked_faces.keys())
            
            # Calculate distance and overlap matrices
            distances = np.zeros((len(face_ids), len(detections)))
            overlaps = np.zeros((len(face_ids), len(detections)))
            
            for i, face_id in enumerate(face_ids):
                for j, detection in enumerate(detections):
                    distances[i, j] = self.calculate_distance(
                        self.tracked_faces[face_id]['bbox'], detection
                    )
                    overlaps[i, j] = self.calculate_overlap(
                        self.tracked_faces[face_id]['bbox'], detection
                    )
            
            # Multi-pass matching strategy
            used_detections = set()
            used_faces = set()
            
            # First pass: high overlap matches (IoU > 0.4)
            for i in range(len(face_ids)):
                for j in range(len(detections)):
                    if i in used_faces or j in used_detections:
                        continue
                    if overlaps[i, j] > 0.4:
                        face_id = face_ids[i]
                        old_bbox = self.tracked_faces[face_id]['bbox']
                        stability = self.tracked_faces[face_id]['stability_count']
                        new_bbox = self.smooth_bbox(old_bbox, detections[j], stability)
                        
                        self.tracked_faces[face_id]['bbox'] = new_bbox
                        self.tracked_faces[face_id]['last_seen'] = 0
                        self.tracked_faces[face_id]['stability_count'] += 1
                        self.tracked_faces[face_id]['total_frames'] += 1
                        
                        used_faces.add(i)
                        used_detections.add(j)
            
            # Second pass: distance-based matching for remaining faces
            while True:
                min_dist = np.inf
                best_face_idx = -1
                best_detection_idx = -1
                
                for i in range(len(face_ids)):
                    if i in used_faces:
                        continue
                    for j in range(len(detections)):
                        if j in used_detections:
                            continue
                        if distances[i, j] < min_dist and distances[i, j] < self.max_distance:
                            min_dist = distances[i, j]
                            best_face_idx = i
                            best_detection_idx = j
                
                if best_face_idx == -1:
                    break
                
                # Update matched face
                face_id = face_ids[best_face_idx]
                old_bbox = self.tracked_faces[face_id]['bbox']
                stability = self.tracked_faces[face_id]['stability_count']
                new_bbox = self.smooth_bbox(old_bbox, detections[best_detection_idx], stability)
                
                self.tracked_faces[face_id]['bbox'] = new_bbox
                self.tracked_faces[face_id]['last_seen'] = 0
                self.tracked_faces[face_id]['stability_count'] += 1
                self.tracked_faces[face_id]['total_frames'] += 1
                
                used_faces.add(best_face_idx)
                used_detections.add(best_detection_idx)
            
            # Mark unmatched faces as disappeared
            for i, face_id in enumerate(face_ids):
                if i not in used_faces:
                    self.tracked_faces[face_id]['last_seen'] += 1
                    self.tracked_faces[face_id]['stability_count'] = max(0, 
                        self.tracked_faces[face_id]['stability_count'] - 2)  # Gradual stability loss
                    
                    if self.tracked_faces[face_id]['last_seen'] > self.max_disappeared:
                        # Record departure
                        face_data = self.tracked_faces[face_id]
                        duration = current_time - face_data['first_seen']
                        self.face_history.append({
                            'id': face_id,
                            'duration': duration,
                            'age_info': face_data['age_info'],
                            'departure_time': current_time
                        })
                        del self.tracked_faces[face_id]
            
            # Add new faces for unmatched detections
            for j, detection in enumerate(detections):
                if j not in used_detections:
                    face_id = self.next_id
                    self.tracked_faces[face_id] = {
                        'bbox': detection,
                        'age_info': None,
                        'last_seen': 0,
                        'stability_count': 0,
                        'first_seen': current_time,
                        'total_frames': 1
                    }
                    self.next_id += 1
                    self.session_stats['total_faces_detected'] += 1
                    self.session_stats['unique_faces'] += 1
        
        return {face_id: data['bbox'] for face_id, data in self.tracked_faces.items()}
    
    def is_face_stable(self, face_id: int) -> bool:
        """Check if a face has been stable for enough frames."""
        if face_id in self.tracked_faces:
            return self.tracked_faces[face_id]['stability_count'] >= self.min_stability
        return False
    
    def get_age_info(self, face_id: int) -> Optional[Dict]:
        """Get cached age info for a face."""
        if face_id in self.tracked_faces:
            return self.tracked_faces[face_id]['age_info']
        return None
    
    def set_age_info(self, face_id: int, age_info: Dict):
        """Set age info for a face and update analytics."""
        if face_id in self.tracked_faces:
            self.tracked_faces[face_id]['age_info'] = age_info
            
            # Update age group statistics
            if 'estimated_age' in age_info:
                age = age_info['estimated_age']
                if age < 25:
                    self.session_stats['age_groups']['young'] += 1
                elif age < 60:
                    self.session_stats['age_groups']['adult'] += 1
                else:
                    self.session_stats['age_groups']['senior'] += 1
    
    def get_face_duration(self, face_id: int) -> float:
        """Get how long a face has been visible."""
        if face_id in self.tracked_faces:
            return time.time() - self.tracked_faces[face_id]['first_seen']
        return 0.0
    
    def get_session_stats(self) -> Dict:
        """Get comprehensive session statistics."""
        current_time = time.time()
        session_duration = current_time - self.session_stats['session_start']
        
        return {
            **self.session_stats,
            'session_duration': session_duration,
            'current_faces': len(self.tracked_faces),
            'average_face_duration': np.mean([
                h['duration'] for h in self.face_history
            ]) if self.face_history else 0,
            'faces_per_minute': (self.session_stats['total_faces_detected'] / 
                               (session_duration / 60)) if session_duration > 0 else 0
        }


class VirtualRobotFaceDetector:
    """
    Virtual Robot with Face Detection + Voice - Interactive AI companion that greets users,
    detects emotions, estimates age, and provides engaging conversation.
    """
    
    def __init__(self):
        """Initialize the Virtual Robot system."""
        self.detector = FaceAgeDetector()
        self.cap = None
        self.face_tracker = AdvancedFaceTracker()
        self.robot = VirtualRobotCompanion()
        
        # Timing parameters
        self.age_estimation_interval = 30  # Faster for better interaction
        self.detection_interval = 2  # More frequent detection
        self.emotion_detection_interval = 60  # Check emotions every 2 seconds
        
        # UI parameters
        self.show_stats = True
        self.show_robot_face = True
        self.show_confidence = True
        self.show_fps = True
        self.recording = False
        self.paused = False
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        # Robot visualization
        self.robot_canvas_size = 300
        self.robot_animation_frame = 0
        
        # UI colors with robot theme
        self.colors = {
            'robot_primary': (0, 255, 255),    # Cyan - robot color
            'robot_secondary': (255, 100, 255), # Magenta
            'high_conf': (0, 255, 0),          # Green
            'med_conf': (0, 255, 255),         # Yellow
            'low_conf': (0, 100, 255),         # Orange
            'text': (255, 255, 255),           # White
            'overlay': (0, 0, 0),              # Black
            'robot_bg': (20, 20, 40)           # Dark blue
        }
        
        print("🤖✨ Virtual Robot Face Detection System Initialized!")
        print(f"   Robot Name: {self.robot.name}")
        print(f"   Voice System: {'Enabled' if self.robot.voice_enabled else 'Disabled'}")
        print("   Ready to greet humans and analyze emotions!")
    
    def draw_robot_face(self, canvas):
        """Draw an animated robot face on the canvas."""
        canvas.fill(self.colors['robot_bg'][0])  # Dark background
        canvas[:, :] = self.colors['robot_bg']
        
        center_x, center_y = self.robot_canvas_size // 2, self.robot_canvas_size // 2
        
        # Animation effects
        pulse = math.sin(self.robot_animation_frame * 0.1) * 5
        glow = int(math.sin(self.robot_animation_frame * 0.05) * 20) + 30
        
        # Robot head (hexagon shape)
        head_points = []
        for i in range(6):
            angle = i * math.pi / 3
            x = int(center_x + (80 + pulse) * math.cos(angle))
            y = int(center_y + (80 + pulse) * math.sin(angle))
            head_points.append([x, y])
        
        head_points = np.array(head_points, np.int32)
        cv2.fillPoly(canvas, [head_points], (glow, glow, glow + 20))
        cv2.polylines(canvas, [head_points], True, self.colors['robot_primary'], 3)
        
        # Robot eyes (LED style)
        eye_y = center_y - 20
        eye_brightness = glow + 50
        
        # Left eye
        cv2.circle(canvas, (center_x - 30, eye_y), 15, (0, eye_brightness, eye_brightness), -1)
        cv2.circle(canvas, (center_x - 30, eye_y), 15, self.colors['robot_primary'], 2)
        cv2.circle(canvas, (center_x - 30, eye_y), 8, (255, 255, 255), -1)
        
        # Right eye
        cv2.circle(canvas, (center_x + 30, eye_y), 15, (0, eye_brightness, eye_brightness), -1)
        cv2.circle(canvas, (center_x + 30, eye_y), 15, self.colors['robot_primary'], 2)
        cv2.circle(canvas, (center_x + 30, eye_y), 8, (255, 255, 255), -1)
        
        # Robot mouth (changes based on mood)
        mouth_y = center_y + 30
        if self.robot.robot_mood == 'happy':
            # Smiling LED strip
            for i in range(5):
                x = center_x - 40 + i * 20
                cv2.circle(canvas, (x, mouth_y), 4, (0, 255, 0), -1)
        elif self.robot.robot_mood == 'excited':
            # Excited pattern
            cv2.ellipse(canvas, (center_x, mouth_y), (30, 15), 0, 0, 180, (255, 255, 0), 3)
        elif self.robot.robot_mood == 'sleepy':
            # Dim line
            cv2.line(canvas, (center_x - 20, mouth_y), (center_x + 20, mouth_y), (100, 100, 100), 3)
        else:
            # Neutral rectangle
            cv2.rectangle(canvas, (center_x - 25, mouth_y - 5), (center_x + 25, mouth_y + 5), 
                         self.colors['robot_primary'], -1)
        
        # Robot name and status
        cv2.putText(canvas, self.robot.name, (center_x - 30, center_y + 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.colors['robot_primary'], 2)
        
        # Mood indicator
        mood_text = f"Mood: {self.robot.robot_mood.title()}"
        cv2.putText(canvas, mood_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                   self.colors['robot_secondary'], 1)
        
        # Energy level
        energy_text = f"Energy: {self.robot.energy_level}/10"
        cv2.putText(canvas, energy_text, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                   self.colors['robot_secondary'], 1)
        
        # Speaking indicator
        if self.robot.is_speaking:
            cv2.putText(canvas, "SPEAKING...", (10, canvas.shape[0] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        self.robot_animation_frame += 1
    
    def draw_enhanced_ui(self, frame):
        """Draw enhanced UI with robot theme."""
        height, width = frame.shape[:2]
        
        if self.show_stats:
            # Top panel with robot styling
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (width, 140), self.colors['overlay'], -1)
            cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
            
            # Robot header
            robot_status = self.robot.get_robot_status()
            cv2.putText(frame, robot_status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                       self.colors['robot_primary'], 2)
            
            # Session statistics
            stats = self.face_tracker.get_session_stats()
            
            # FPS and detection info
            cv2.putText(frame, f"FPS: {self.current_fps:.1f}", (10, 55), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 2)
            cv2.putText(frame, f"Humans Detected: {stats['current_faces']}", (10, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 2)
            cv2.putText(frame, f"Total Analyzed: {stats['total_faces_detected']}", (10, 105), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 2)
            cv2.putText(frame, f"Interactions: {self.robot.interaction_count}", (10, 130), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 2)
            
            # Age distribution
            age_groups = stats['age_groups']
            x_offset = width - 220
            cv2.putText(frame, "Human Analysis:", (x_offset, 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['robot_primary'], 2)
            cv2.putText(frame, f"Young Humans: {age_groups['young']}", (x_offset, 55), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
            cv2.putText(frame, f"Adult Humans: {age_groups['adult']}", (x_offset, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
            cv2.putText(frame, f"Senior Humans: {age_groups['senior']}", (x_offset, 105), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
        
        # Bottom control panel
        if self.show_stats:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, height - 70), (width, height), self.colors['overlay'], -1)
            cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
            
            # Robot-themed controls
            controls = f"🤖 {self.robot.name} Controls: Q-Shutdown | S-Capture | R-Record | P-Pause | H-Help"
            cv2.putText(frame, controls, (10, height - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                       self.colors['robot_primary'], 1)
            
            # Status indicators
            status_y = height - 20
            if self.recording:
                cv2.putText(frame, "● RECORDING", (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                           (0, 0, 255), 2)
            if self.paused:
                cv2.putText(frame, "⏸ SYSTEM PAUSED", (150, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                           (255, 255, 0), 2)
            if self.robot.is_speaking:
                cv2.putText(frame, "🗣 ROBOT SPEAKING", (300, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                           (0, 255, 0), 2)
    
    def draw_robot_face_analysis(self, frame, face_id: int, bbox: Tuple[int, int, int, int], 
                                emotion: str = None):
        """Draw robot-style face analysis."""
        # Debug: Print bbox to understand its format
        # print(f"Debug - Face {face_id} bbox: {bbox}, type: {type(bbox)}")
        
        try:
            # Handle different bbox formats safely
            if isinstance(bbox, (tuple, list)) and len(bbox) == 4:
                x, y, w, h = bbox
            elif isinstance(bbox, dict) and 'bbox' in bbox:
                x, y, w, h = bbox['bbox']
            elif hasattr(bbox, '__iter__') and not isinstance(bbox, str):
                bbox_list = list(bbox)
                if len(bbox_list) >= 4:
                    x, y, w, h = bbox_list[:4]
                else:
                    print(f"⚠️ Invalid bbox length for face {face_id}: {bbox}")
                    return
            else:
                print(f"⚠️ Unsupported bbox format for face {face_id}: {bbox} (type: {type(bbox)})")
                return
            
            # Ensure all coordinates are numeric and convert to integers
            try:
                x, y, w, h = int(float(x)), int(float(y)), int(float(w)), int(float(h))
            except (ValueError, TypeError) as e:
                print(f"⚠️ Error converting bbox coordinates for face {face_id}: {e}")
                print(f"   bbox values: x={x}, y={y}, w={w}, h={h}")
                return
        
        except Exception as e:
            print(f"⚠️ Error parsing bbox for face {face_id}: {e}")
            print(f"   bbox: {bbox}")
            return
        
        # Determine colors and status
        is_stable = self.face_tracker.is_face_stable(face_id)
        age_info = self.face_tracker.get_age_info(face_id)
        duration = self.face_tracker.get_face_duration(face_id)
        
        # Robot-style color coding
        if is_stable and age_info:
            confidence = age_info.get('confidence', 0.0)
            box_color = self.colors['high_conf'] if confidence > 0.7 else \
                       self.colors['med_conf'] if confidence > 0.4 else self.colors['low_conf']
        else:
            box_color = self.colors['robot_primary']
        
        # Draw robot-style bounding box
        thickness = 4 if is_stable else 2
        
        # Main rectangle
        cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, thickness)
        
        # Robot-style corner decorations (tech look)
        corner_size = 15
        corner_thickness = 3
        
        # Tech corners
        for corner_x, corner_y in [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]:
            cv2.line(frame, (corner_x - corner_size//2, corner_y), 
                    (corner_x + corner_size//2, corner_y), box_color, corner_thickness)
            cv2.line(frame, (corner_x, corner_y - corner_size//2), 
                    (corner_x, corner_y + corner_size//2), box_color, corner_thickness)
        
        # Scanning effect (animated)
        scan_y = y + int((self.robot_animation_frame % 60) * h / 60)
        cv2.line(frame, (x, scan_y), (x + w, scan_y), (0, 255, 255, 100), 1)
        
        # Information display
        info_lines = []
        
        if age_info and is_stable:
            age = age_info.get('estimated_age', 'Unknown')
            confidence = age_info.get('confidence', 0.0)
            
            info_lines.append(f"HUMAN ID: {face_id}")
            info_lines.append(f"AGE: {age} years")
            if self.show_confidence:
                info_lines.append(f"CONFIDENCE: {confidence:.0%}")
            if emotion:
                info_lines.append(f"EMOTION: {emotion.upper()}")
            if duration > 2:
                info_lines.append(f"DURATION: {duration:.1f}s")
        elif is_stable:
            info_lines.append(f"ANALYZING HUMAN {face_id}...")
            info_lines.append("PROCESSING DATA...")
        else:
            info_lines.append(f"SCANNING HUMAN {face_id}...")
            info_lines.append("ACQUIRING TARGET...")
        
        # Draw info panel with robot styling
        if info_lines:
            panel_height = len(info_lines) * 20 + 20
            panel_width = max(150, w)
            panel_y = max(10, y - panel_height - 10)
            
            # Semi-transparent panel
            overlay = frame.copy()
            cv2.rectangle(overlay, (x, panel_y), (x + panel_width, panel_y + panel_height), 
                         self.colors['overlay'], -1)
            cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
            
            # Panel border
            cv2.rectangle(frame, (x, panel_y), (x + panel_width, panel_y + panel_height), 
                         box_color, 2)
            
            # Draw info text
            for i, line in enumerate(info_lines):
                text_y = panel_y + 20 + (i * 20)
                cv2.putText(frame, line, (x + 10, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 
                           box_color, 1)
    
    def estimate_age_for_face(self, frame, face_id: int, bbox: Tuple[int, int, int, int]):
        """Estimate age for a specific tracked face with robot interaction."""
        try:
            # Handle different bbox formats safely
            if isinstance(bbox, (tuple, list)) and len(bbox) == 4:
                x, y, w, h = bbox
            elif isinstance(bbox, dict) and 'bbox' in bbox:
                x, y, w, h = bbox['bbox']
            elif hasattr(bbox, '__iter__') and not isinstance(bbox, str):
                bbox_list = list(bbox)
                if len(bbox_list) >= 4:
                    x, y, w, h = bbox_list[:4]
                else:
                    print(f"⚠️ Invalid bbox length for face {face_id}: {bbox}")
                    return
            else:
                print(f"⚠️ Unsupported bbox format for face {face_id}: {bbox}")
                return
            
            # Ensure all coordinates are numeric and convert to integers
            try:
                x, y, w, h = int(float(x)), int(float(y)), int(float(w)), int(float(h))
            except (ValueError, TypeError) as e:
                print(f"⚠️ Error converting bbox coordinates for face {face_id}: {e}")
                return
        
        except Exception as e:
            print(f"⚠️ Error parsing bbox for face {face_id}: {e}")
            return
        
        # Extract face ROI
        face_roi = frame[y:y+h, x:x+w]
        
        if face_roi.size > 0:
            try:
                # Get age estimation
                age_result = self.detector.estimate_age(face_roi)
                
                if age_result:
                    # Store age information
                    self.face_tracker.update_age_info(face_id, {
                        'estimated_age': age_result['estimated_age'],
                        'confidence': age_result['confidence'],
                        'timestamp': time.time()
                    })
                    
                    # Robot response to age estimation
                    age = age_result['estimated_age']
                    confidence = age_result['confidence']
                    
                    if confidence > 0.6:  # High confidence
                        self.robot.comment_on_age(face_id, age)
                        
                        # Increment robot's analytical prowess
                        self.robot.successful_analyses += 1
                    
            except Exception as e:
                print(f"⚠️ Robot error during age analysis for face {face_id}: {e}")

    def update_fps(self):
        """Update FPS calculation."""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.fps_start_time)
            self.fps_counter = 0
            self.fps_start_time = current_time
    
    def start_detection(self):
        """Start the Virtual Robot detection loop."""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                print("❌ Error: Could not open webcam.")
                return
            
            # Set optimal camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            print(f"🤖 {self.robot.name} is now online and ready!")
            print("👥 Stand in front of the camera for interaction")
            print("🎙️ Virtual Robot will greet you and analyze your emotions")
            print("⌨️  Controls: Q-Shutdown | S-Capture | R-Record | P-Pause | H-Help")
            
            frame_count = 0
            
            # Create robot display window
            if self.show_robot_face:
                robot_canvas = np.zeros((self.robot_canvas_size, self.robot_canvas_size, 3), dtype=np.uint8)
                cv2.namedWindow('Virtual Robot Interface', cv2.WINDOW_NORMAL)
                cv2.resizeWindow('Virtual Robot Interface', self.robot_canvas_size, self.robot_canvas_size)
            
            while True:
                if not self.paused:
                    ret, frame = self.cap.read()
                    if not ret:
                        print("❌ Error: Could not read frame from webcam.")
                        break
                    
                    # Flip frame horizontally for mirror effect
                    frame = cv2.flip(frame, 1)
                    
                    # Update FPS calculation
                    self.update_fps()
                    
                    # Process frame based on detection interval
                    if frame_count % self.detection_interval == 0:
                        # Detect faces
                        faces = self.detector.detect_faces(frame)
                        
                        # Update face tracker
                        tracked_faces = self.face_tracker.update(faces)
                        
                        # Robot interaction with detected faces
                        for face_id, bbox in tracked_faces.items():
                            if self.face_tracker.is_face_stable(face_id):
                                # Check if this is a new face that needs greeting
                                if not self.robot.has_greeted_user(face_id):
                                    self.robot.greet_new_user(face_id)
                        
                        # Age estimation for stable faces
                        if frame_count % self.age_estimation_interval == 0:
                            for face_id, bbox in tracked_faces.items():
                                if self.face_tracker.is_face_stable(face_id):
                                    self.estimate_age_for_face(frame, face_id, bbox)
                        
                        # Emotion detection
                        if frame_count % self.emotion_detection_interval == 0:
                            for face_id, bbox in tracked_faces.items():
                                if self.face_tracker.is_face_stable(face_id):
                                    emotion = self.robot.detect_emotion(frame, bbox)
                                    if emotion:
                                        self.robot.respond_to_emotion(face_id, emotion)
                    
                    # Draw UI and face information
                    self.draw_enhanced_ui(frame)
                    
                    # Draw face analysis for all tracked faces
                    for face_id, bbox in self.face_tracker.tracked_faces.items():
                        # Get emotion for display
                        emotion = None
                        if hasattr(self.robot, 'user_emotions') and face_id in self.robot.user_emotions:
                            emotion = self.robot.user_emotions[face_id][-1] if self.robot.user_emotions[face_id] else None
                        
                        self.draw_robot_face_analysis(frame, face_id, bbox, emotion)
                    
                    # Update robot mood and energy
                    self.robot.update_robot_state()
                    
                    # Show main detection frame
                    cv2.imshow('Virtual Robot - Face Detection', frame)
                    
                    # Update and show robot interface
                    if self.show_robot_face:
                        robot_canvas = np.zeros((self.robot_canvas_size, self.robot_canvas_size, 3), dtype=np.uint8)
                        self.draw_robot_face(robot_canvas)
                        cv2.imshow('Virtual Robot Interface', robot_canvas)
                    
                    frame_count += 1
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print(f"👋 {self.robot.name} is shutting down...")
                    self.robot.say_goodbye()
                    break
                elif key == ord('s'):
                    self.save_screenshot(frame)
                elif key == ord('r'):
                    self.toggle_recording()
                elif key == ord('p'):
                    self.toggle_pause()
                elif key == ord('h'):
                    self.show_help()
                
        except KeyboardInterrupt:
            print(f"\n🛑 {self.robot.name} interrupted by user.")
        finally:
            self.cleanup()
    
    def save_screenshot(self, frame):
        """Save a screenshot with robot branding."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"robot_capture_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"📸 Robot captured image: {filename}")
        
        # Robot comment on the photo
        self.robot.speak("Image captured! Looking good, human!")
    
    def toggle_recording(self):
        """Toggle video recording."""
        self.recording = not self.recording
        if self.recording:
            print("🔴 Robot started recording session")
            self.robot.speak("Recording started")
        else:
            print("⏹️ Robot stopped recording")
            self.robot.speak("Recording stopped")
    
    def toggle_pause(self):
        """Toggle system pause."""
        self.paused = not self.paused
        if self.paused:
            print("⏸️ Robot system paused")
            self.robot.speak("System paused")
        else:
            print("▶️ Robot system resumed")
            self.robot.speak("System resumed")
    
    def show_help(self):
        """Display help information."""
        print(f"\n🤖 {self.robot.name} - Virtual Robot Help:")
        print("   Q - Shutdown robot system")
        print("   S - Take screenshot")
        print("   R - Toggle recording")
        print("   P - Pause/Resume system")
        print("   H - Show this help")
        print("\n🎯 Robot Features:")
        print("   • Face detection and tracking")
        print("   • Age estimation")
        print("   • Emotion recognition")
        print("   • Interactive greetings")
        print("   • Voice responses (if available)")
        print("   • Personality system")
    
    def cleanup(self):
        """Clean up resources and show final robot statistics."""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        
        # Robot farewell and statistics
        stats = self.face_tracker.get_session_stats()
        robot_stats = self.robot.get_interaction_summary()
        
        print(f"\n🤖 {self.robot.name} Session Complete!")
        print(f"   Humans encountered: {stats['total_faces_detected']}")
        print(f"   Unique individuals: {stats['unique_faces']}")
        print(f"   Interactions: {robot_stats['total_interactions']}")
        print(f"   Greetings given: {robot_stats['greetings_given']}")
        print(f"   Emotions detected: {robot_stats['emotions_detected']}")
        print(f"   Session duration: {stats['total_detection_time']:.1f} seconds")
        print(f"   Final robot mood: {self.robot.robot_mood}")
        print("   Age analysis:")
        for age_group, count in stats['age_groups'].items():
            print(f"     {age_group.title()}: {count}")
        print("🎯 Virtual Robot system shutdown complete.")
    
    def draw_enhanced_ui(self, frame):
        """Draw enhanced UI elements on the frame."""
        height, width = frame.shape[:2]
        
        # Create semi-transparent overlay for stats
        if self.show_stats:
            overlay = frame.copy()
            
            # Top panel for stats
            cv2.rectangle(overlay, (0, 0), (width, 120), self.colors['overlay'], -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            # Session statistics
            stats = self.face_tracker.get_session_stats()
            
            # FPS display
            if self.show_fps:
                fps_text = f"FPS: {self.current_fps:.1f}"
                cv2.putText(frame, fps_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['text'], 2)
            
            # Face count
            face_count_text = f"Current Faces: {stats['current_faces']}"
            cv2.putText(frame, face_count_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 2)
            
            # Total detected
            total_text = f"Total Detected: {stats['total_faces_detected']}"
            cv2.putText(frame, total_text, (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 2)
            
            # Session duration
            duration_min = int(stats['session_duration'] // 60)
            duration_sec = int(stats['session_duration'] % 60)
            duration_text = f"Session: {duration_min:02d}:{duration_sec:02d}"
            cv2.putText(frame, duration_text, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 2)
            
            # Age group distribution (right side)
            age_groups = stats['age_groups']
            x_offset = width - 200
            cv2.putText(frame, "Age Groups:", (x_offset, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 2)
            cv2.putText(frame, f"Young: {age_groups['young']}", (x_offset, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
            cv2.putText(frame, f"Adult: {age_groups['adult']}", (x_offset, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
            cv2.putText(frame, f"Senior: {age_groups['senior']}", (x_offset, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
        
        # Bottom control panel
        if self.show_stats:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, height - 60), (width, height), self.colors['overlay'], -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            # Controls text
            controls = "Controls: Q-Quit | S-Screenshot | R-Record | P-Pause | H-Help | T-Toggle Stats"
            cv2.putText(frame, controls, (10, height - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
            
            # Status indicators
            status_y = height - 15
            if self.recording:
                cv2.putText(frame, "● REC", (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            if self.paused:
                cv2.putText(frame, "⏸ PAUSED", (100, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    def draw_enhanced_face_info(self, frame, face_id: int, bbox: Tuple[int, int, int, int]):
        """Draw enhanced face information with improved visuals."""
        x, y, w, h = bbox
        
        # Determine face status and colors
        is_stable = self.face_tracker.is_face_stable(face_id)
        age_info = self.face_tracker.get_age_info(face_id)
        duration = self.face_tracker.get_face_duration(face_id)
        
        # Choose colors based on stability and confidence
        if is_stable and age_info:
            confidence = age_info.get('confidence', 0.0)
            if confidence > 0.8:
                box_color = self.colors['high_conf']
            elif confidence > 0.5:
                box_color = self.colors['med_conf']
            else:
                box_color = self.colors['low_conf']
        elif is_stable:
            box_color = self.colors['stable']
        else:
            box_color = self.colors['tracking']
        
        # Draw enhanced bounding box with rounded corners effect
        thickness = 3 if is_stable else 2
        cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, thickness)
        
        # Draw corner markers for enhanced visual
        corner_length = 20
        corner_thickness = 4
        # Top-left
        cv2.line(frame, (x, y), (x + corner_length, y), box_color, corner_thickness)
        cv2.line(frame, (x, y), (x, y + corner_length), box_color, corner_thickness)
        # Top-right
        cv2.line(frame, (x + w, y), (x + w - corner_length, y), box_color, corner_thickness)
        cv2.line(frame, (x + w, y), (x + w, y + corner_length), box_color, corner_thickness)
        # Bottom-left
        cv2.line(frame, (x, y + h), (x + corner_length, y + h), box_color, corner_thickness)
        cv2.line(frame, (x, y + h), (x, y + h - corner_length), box_color, corner_thickness)
        # Bottom-right
        cv2.line(frame, (x + w, y + h), (x + w - corner_length, y + h), box_color, corner_thickness)
        cv2.line(frame, (x + w, y + h), (x + w, y + h - corner_length), box_color, corner_thickness)
        
        # Prepare information to display
        info_lines = []
        
        if age_info and is_stable:
            age = age_info.get('estimated_age', 'Unknown')
            confidence = age_info.get('confidence', 0.0)
            
            info_lines.append(f"Age: {age}")
            if self.show_confidence:
                info_lines.append(f"Conf: {confidence:.0%}")
        elif is_stable:
            info_lines.append("Processing...")
        else:
            info_lines.append("Tracking...")
        
        # Add duration if significant
        if duration > 2:  # Show duration after 2 seconds
            info_lines.append(f"Time: {duration:.1f}s")
        
        # Add face ID
        info_lines.append(f"ID: {face_id}")
        
        # Draw information with background
        line_height = 20
        text_bg_height = len(info_lines) * line_height + 10
        text_y_start = max(0, y - text_bg_height - 5)
        
        # Semi-transparent background for text
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, text_y_start), (x + max(120, w), text_y_start + text_bg_height), 
                     self.colors['overlay'], -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Draw text lines
        for i, line in enumerate(info_lines):
            text_y = text_y_start + 20 + (i * line_height)
            cv2.putText(frame, line, (x + 5, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)
    
    def update_fps(self):
        """Update FPS calculation."""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:  # Update every second
            self.current_fps = self.fps_counter / (current_time - self.fps_start_time)
            self.fps_counter = 0
            self.fps_start_time = current_time
    
    def save_session_report(self):
        """Save a detailed session report."""
        stats = self.face_tracker.get_session_stats()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        report = {
            'session_timestamp': timestamp,
            'session_stats': stats,
            'face_history': self.face_tracker.face_history,
            'settings': {
                'age_estimation_interval': self.age_estimation_interval,
                'detection_interval': self.detection_interval,
                'min_stability': self.face_tracker.min_stability
            }
        }
        
        filename = f"face_detection_session_{timestamp}.json"
        with open(filename, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"📊 Session report saved: {filename}")
        return filename
    
    def start_webcam(self, camera_index: int = 0):
        """
        Start enhanced real-time face detection and age estimation from webcam.
        
        Args:
            camera_index: Camera index (usually 0 for default camera)
        """
        self.cap = cv2.VideoCapture(camera_index)
        
        if not self.cap.isOpened():
            raise RuntimeError("Could not open camera")
        
        # Set camera properties for better quality
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("🚀 Starting Enhanced Real-Time Face Age Detection...")
        print("📋 Advanced Features:")
        print("   ✨ Smart face tracking with anti-flickering")
        print("   📊 Real-time analytics and statistics")
        print("   🎨 Enhanced UI with confidence indicators")
        print("   📈 Session reporting and data export")
        print("   🎥 Recording capabilities")
        print("\n🎮 Controls:")
        print("   Q - Quit and save session report")
        print("   S - Take screenshot")
        print("   R - Start/stop recording")
        print("   P - Pause/resume detection")
        print("   H - Show/hide help")
        print("   T - Toggle statistics display")
        print("   C - Toggle confidence display")
        print("   F - Toggle FPS display")
        print()
        
        frame_count = 0
        last_detections = {}
        video_writer = None
        
        # Create window with custom size
        cv2.namedWindow('Enhanced Face Age Detection', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Enhanced Face Age Detection', 1280, 720)
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("❌ Failed to read from camera")
                break
            
            # Mirror frame for natural interaction
            frame = cv2.flip(frame, 1)
            
            if not self.paused:
                # Detect faces at optimized intervals
                if frame_count % self.detection_interval == 0:
                    faces = self.detector.detect_faces(frame)
                    last_detections = self.face_tracker.update(faces)
                
                # Estimate age for stable faces
                if frame_count % self.age_estimation_interval == 0:
                    for face_id, (x, y, w, h) in last_detections.items():
                        if self.face_tracker.is_face_stable(face_id):
                            try:
                                face_image = frame[y:y+h, x:x+w]
                                if face_image.size > 0:  # Ensure valid face region
                                    age_info = self.detector.estimate_age(face_image)
                                    self.face_tracker.set_age_info(face_id, age_info)
                            except Exception as e:
                                print(f"⚠️ Age estimation error for face {face_id}: {e}")
            
            # Draw enhanced face information
            for face_id, bbox in last_detections.items():
                self.draw_enhanced_face_info(frame, face_id, bbox)
            
            # Draw enhanced UI
            self.draw_enhanced_ui(frame)
            
            # Update performance metrics
            self.update_fps()
            
            # Handle recording
            if self.recording and video_writer is not None:
                video_writer.write(frame)
            
            frame_count += 1
            
            # Display the frame
            cv2.imshow('Enhanced Face Age Detection', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("💾 Saving session report...")
                self.save_session_report()
                break
            elif key == ord('s'):
                # Take screenshot
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"face_detection_screenshot_{timestamp}.jpg"
                cv2.imwrite(filename, frame)
                print(f"📸 Screenshot saved: {filename}")
            elif key == ord('r'):
                # Toggle recording
                if not self.recording:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"face_detection_recording_{timestamp}.mp4"
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    video_writer = cv2.VideoWriter(filename, fourcc, 20.0, 
                                                 (frame.shape[1], frame.shape[0]))
                    self.recording = True
                    print(f"🎥 Recording started: {filename}")
                else:
                    self.recording = False
                    if video_writer:
                        video_writer.release()
                        video_writer = None
                    print("⏹️ Recording stopped")
            elif key == ord('p'):
                # Toggle pause
                self.paused = not self.paused
                print(f"⏸️ {'Paused' if self.paused else 'Resumed'}")
            elif key == ord('h'):
                # Show help
                self._show_help()
            elif key == ord('t'):
                # Toggle stats
                self.show_stats = not self.show_stats
                print(f"📊 Statistics {'shown' if self.show_stats else 'hidden'}")
            elif key == ord('c'):
                # Toggle confidence display
                self.show_confidence = not self.show_confidence
                print(f"📈 Confidence {'shown' if self.show_confidence else 'hidden'}")
            elif key == ord('f'):
                # Toggle FPS display
                self.show_fps = not self.show_fps
                print(f"⚡ FPS {'shown' if self.show_fps else 'hidden'}")
        
        # Cleanup
        if video_writer:
            video_writer.release()
        self.cleanup()
    
    def _show_help(self):
        """Display help information."""
        print("\n" + "="*60)
        print("🔍 ENHANCED FACE AGE DETECTION - HELP")
        print("="*60)
        print("🎯 Features:")
        print("   • Advanced face tracking with stability detection")
        print("   • Real-time age estimation with confidence scoring")
        print("   • Session analytics and reporting")
        print("   • Screenshot and video recording")
        print("   • Customizable UI and display options")
        print()
        print("🎮 Keyboard Controls:")
        print("   Q - Quit and save detailed session report")
        print("   S - Take screenshot with timestamp")
        print("   R - Start/stop video recording")
        print("   P - Pause/resume face detection")
        print("   H - Show this help information")
        print("   T - Toggle statistics overlay")
        print("   C - Toggle confidence percentage display")
        print("   F - Toggle FPS (frames per second) display")
        print()
        print("🎨 Visual Indicators:")
        print("   Green Box - Stable face with high confidence")
        print("   Yellow Box - Stable face with medium confidence")
        print("   Orange Box - Stable face with low confidence")
        print("   Corner Markers - Enhanced visual tracking")
        print()
        print("📊 Statistics Panel:")
        print("   • Current face count and total detected")
        print("   • Session duration and FPS")
        print("   • Age group distribution")
        print("   • Real-time performance metrics")
        print("="*60)
    
    def cleanup(self):
        """Enhanced cleanup with final statistics."""
        print("\n🔄 Cleaning up...")
        
        # Show final statistics
        final_stats = self.face_tracker.get_session_stats()
        print("\n📊 Final Session Statistics:")
        print(f"   Total faces detected: {final_stats['total_faces_detected']}")
        print(f"   Unique faces: {final_stats['unique_faces']}")
        print(f"   Session duration: {final_stats['session_duration']:.1f} seconds")
        print(f"   Average FPS: {self.current_fps:.1f}")
        
        age_groups = final_stats['age_groups']
        if sum(age_groups.values()) > 0:
            print(f"   Age distribution - Young: {age_groups['young']}, Adult: {age_groups['adult']}, Senior: {age_groups['senior']}")
        
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("✨ Cleanup complete!")


def main():
    """Main function to run the Virtual Robot Face Detection system."""
    try:
        print("🚀 Initializing Virtual Robot with Face Detection + Voice...")
        print("🤖 Loading AI personality and emotion recognition...")
        robot_detector = VirtualRobotFaceDetector()
        robot_detector.start_detection()
    except Exception as e:
        print(f"❌ Error starting Virtual Robot: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
