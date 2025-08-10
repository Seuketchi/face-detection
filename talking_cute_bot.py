import cv2
import numpy as np
import random
import time
import math
import threading
import queue
from face_age_detector import FaceAgeDetector
from typing import List, Tuple, Dict, Optional

# Try to import text-to-speech
try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False
    print("📢 Text-to-speech not available. Install pyttsx3 for voice features: pip install pyttsx3")

class VoiceBot:
    """Text-to-speech handler for the cute bot."""
    
    def __init__(self):
        self.tts_available = TTS_AVAILABLE
        self.tts_engine = None
        self.speech_queue = queue.Queue()
        self.is_speaking = False
        
        if self.tts_available:
            try:
                self.tts_engine = pyttsx3.init()
                # Configure voice settings
                voices = self.tts_engine.getProperty('voices')
                if voices:
                    # Try to find a female voice for the cute bot
                    for voice in voices:
                        if 'female' in voice.name.lower() or 'zira' in voice.name.lower():
                            self.tts_engine.setProperty('voice', voice.id)
                            break
                
                # Set speech rate and volume
                self.tts_engine.setProperty('rate', 180)  # Slightly faster
                self.tts_engine.setProperty('volume', 0.8)
                
                # Start speech worker thread
                self.speech_thread = threading.Thread(target=self._speech_worker, daemon=True)
                self.speech_thread.start()
                
            except Exception as e:
                print(f"⚠️ TTS initialization failed: {e}")
                self.tts_available = False
    
    def speak(self, text: str, priority: bool = False):
        """Add text to speech queue."""
        if not self.tts_available:
            return
        
        # Clean text for speech (remove emojis)
        clean_text = ''.join(char for char in text if ord(char) < 128)
        
        if priority:
            # Clear queue for priority messages
            try:
                while not self.speech_queue.empty():
                    self.speech_queue.get_nowait()
            except queue.Empty:
                pass
        
        self.speech_queue.put(clean_text)
    
    def _speech_worker(self):
        """Worker thread for text-to-speech."""
        while True:
            try:
                text = self.speech_queue.get(timeout=1)
                if text:
                    self.is_speaking = True
                    self.tts_engine.say(text)
                    self.tts_engine.runAndWait()
                    self.is_speaking = False
            except queue.Empty:
                continue
            except Exception as e:
                print(f"⚠️ Speech error: {e}")
                self.is_speaking = False

class AdvancedCuteBotFace:
    """Enhanced cute bot with more personality and voice capabilities."""
    
    def __init__(self, width=500, height=500):
        self.width = width
        self.height = height
        self.center_x = width // 2
        self.center_y = height // 2
        
        # Initialize voice bot
        self.voice_bot = VoiceBot()
        
        # Enhanced emotions and states
        self.emotion = "happy"
        self.mood_level = 5  # 1-10 scale
        self.energy_level = 5  # 1-10 scale
        
        # Animation states
        self.blink_timer = 0
        self.blink_duration = 5
        self.is_blinking = False
        self.talk_timer = 0
        self.mouth_open = False
        self.head_tilt = 0
        
        # Advanced animation parameters
        self.eye_offset = 0
        self.bounce_offset = 0
        self.wiggle_offset = 0
        self.time_counter = 0
        self.last_emotion_change = 0
        
        # Personality system
        self.personality_traits = {
            'friendliness': 8,
            'curiosity': 7,
            'playfulness': 9,
            'chattiness': 6
        }
        
        # Enhanced responses
        self.responses = {
            'first_meeting': [
                "Oh wow! A new friend! I'm so excited to meet you!",
                "Hello there! You have such a kind face!",
                "Hi! I'm your cute AI companion! What's your name?",
                "Welcome! I've been waiting for someone like you!",
            ],
            'age_young': [
                "You have such youthful energy! Stay curious!",
                "Young and vibrant! The world is your oyster!",
                "Youth is beautiful! Keep that spark alive!",
            ],
            'age_middle': [
                "You look wise and experienced! I bet you have great stories!",
                "Perfect age for adventure! You know what you want!",
                "You're in your prime! Living your best life!",
            ],
            'age_older': [
                "You radiate wisdom and grace! I'm honored to meet you!",
                "Experience is the best teacher! You must know so much!",
                "Age brings beauty! You're absolutely glowing!",
            ],
            'multiple_faces': [
                "A party! I love meeting groups of friends!",
                "So many lovely faces! This is exciting!",
                "Group selfie time! Everyone looks fantastic!",
            ],
            'lost_face': [
                "Aww, where did you go? Come back!",
                "I miss you already! Don't leave me lonely!",
                "Hello? Are you playing hide and seek?",
            ],
            'compliments': [
                "You look absolutely radiant today!",
                "Your smile could light up a room!",
                "You have such beautiful eyes!",
                "You're looking fantastic!",
            ]
        }
        
        self.current_message = "Hello! Looking for my first friend... 🔍"
        self.message_timer = 0
        self.message_duration = 4000  # 4 seconds
        self.has_met_user = False
        self.conversation_history = []
        self.last_compliment_time = 0
    
    def set_emotion(self, emotion: str, intensity: int = 5):
        """Set emotion with intensity level."""
        self.emotion = emotion
        self.mood_level = max(1, min(10, intensity))
        self.last_emotion_change = self.time_counter
        
        # Adjust energy based on emotion
        if emotion == "excited":
            self.energy_level = min(10, self.energy_level + 2)
        elif emotion == "sleepy":
            self.energy_level = max(1, self.energy_level - 2)
    
    def update_animation(self):
        """Enhanced animation system."""
        self.time_counter += 1
        
        # Blinking with personality
        blink_rate = 0.02 + (self.energy_level * 0.005)
        if self.blink_timer <= 0:
            if random.random() < blink_rate:
                self.is_blinking = True
                self.blink_timer = self.blink_duration + random.randint(-2, 2)
        else:
            self.blink_timer -= 1
            if self.blink_timer <= 0:
                self.is_blinking = False
        
        # Dynamic bouncing based on energy
        bounce_intensity = self.energy_level * 0.8
        self.bounce_offset = math.sin(self.time_counter * 0.08) * bounce_intensity
        
        # Head tilt for personality
        self.head_tilt = math.sin(self.time_counter * 0.03) * (self.personality_traits['playfulness'] * 0.5)
        
        # Eye movement with curiosity
        eye_movement = self.personality_traits['curiosity'] * 0.5
        self.eye_offset = math.sin(self.time_counter * 0.04) * eye_movement
        
        # Wiggle animation for excitement
        if self.emotion == "excited":
            self.wiggle_offset = math.sin(self.time_counter * 0.2) * 3
        else:
            self.wiggle_offset = 0
        
        # Talking animation
        if self.talk_timer > 0:
            self.talk_timer -= 1
            self.mouth_open = (self.talk_timer % 8) < 4
            if self.talk_timer <= 0:
                self.emotion = "happy"
        
        # Message timer
        if self.message_timer > 0:
            self.message_timer -= 1
    
    def react_to_faces(self, num_faces: int, face_data: List[Dict] = None):
        """Enhanced reaction system with voice."""
        if num_faces == 0:
            self._handle_no_faces()
        elif num_faces == 1:
            self._handle_single_face(face_data[0] if face_data else {})
        else:
            self._handle_multiple_faces(num_faces, face_data)
    
    def _handle_no_faces(self):
        """Handle when no faces are detected."""
        self.set_emotion("sleepy", 3)
        
        if not self.has_met_user:
            return
        
        # Occasionally express loneliness
        if random.random() < 0.008:  # Less frequent
            message = random.choice(self.responses['lost_face'])
            self._say_message(message, speak=True)
    
    def _handle_single_face(self, face_data: Dict):
        """Handle single face detection."""
        if not self.has_met_user:
            # First meeting
            self.has_met_user = True
            message = random.choice(self.responses['first_meeting'])
            self._say_message(message, speak=True)
            self.set_emotion("excited", 8)
            return
        
        # Determine age category and respond
        age = face_data.get('age', 25)
        confidence = face_data.get('confidence', 0.5)
        
        if confidence > 0.6:
            self.set_emotion("happy", 6)
            
            # Age-appropriate responses
            if age < 25:
                age_response = random.choice(self.responses['age_young'])
            elif age < 50:
                age_response = random.choice(self.responses['age_middle'])
            else:
                age_response = random.choice(self.responses['age_older'])
            
            # Combine age info with personality response
            if random.random() < 0.15:  # 15% chance for age comment
                message = f"You look about {age}! {age_response}"
                self._say_message(message, speak=True)
            elif random.random() < 0.08:  # 8% chance for compliment
                current_time = time.time()
                if current_time - self.last_compliment_time > 10:  # Max one compliment per 10 seconds
                    compliment = random.choice(self.responses['compliments'])
                    self._say_message(compliment, speak=True)
                    self.last_compliment_time = current_time
                    self.set_emotion("excited", 7)
        else:
            self.set_emotion("happy", 4)
    
    def _handle_multiple_faces(self, num_faces: int, face_data: List[Dict]):
        """Handle multiple faces."""
        self.set_emotion("excited", 9)
        
        if random.random() < 0.2:  # 20% chance to comment
            message = f"{random.choice(self.responses['multiple_faces'])} I see {num_faces} wonderful people!"
            self._say_message(message, speak=True)
    
    def _say_message(self, message: str, speak: bool = False):
        """Display and optionally speak a message."""
        self.current_message = message
        self.message_timer = self.message_duration
        self.talk_timer = 80 if speak else 0
        
        if speak:
            self.voice_bot.speak(message)
        
        # Add to conversation history
        self.conversation_history.append({
            'time': time.time(),
            'message': message,
            'emotion': self.emotion
        })
        
        # Keep only recent history
        if len(self.conversation_history) > 10:
            self.conversation_history.pop(0)
    
    def draw_face(self, canvas):
        """Draw the enhanced cute bot face."""
        # Clear with gradient background
        self._draw_gradient_background(canvas)
        
        # Calculate positions with enhanced animations
        face_x = self.center_x + int(self.wiggle_offset)
        face_y = self.center_y + int(self.bounce_offset)
        
        # Apply head tilt rotation
        rotation_matrix = cv2.getRotationMatrix2D((face_x, face_y), self.head_tilt, 1.0)
        
        # Draw shadow for depth
        shadow_offset = 3
        cv2.circle(canvas, (face_x + shadow_offset, face_y + shadow_offset), 85, (150, 150, 150), -1)
        
        # Draw head with emotion-based coloring
        head_color = self._get_head_color()
        cv2.circle(canvas, (face_x, face_y), 80, head_color, -1)
        cv2.circle(canvas, (face_x, face_y), 80, (180, 180, 180), 3)
        
        # Draw facial features
        self._draw_enhanced_eyes(canvas, face_x, face_y)
        self._draw_enhanced_mouth(canvas, face_x, face_y)
        self._draw_cheeks(canvas, face_x, face_y)
        
        # Draw accessories based on mood
        self._draw_mood_accessories(canvas, face_x, face_y)
        
        # Draw energy indicator
        self._draw_energy_meter(canvas)
    
    def _draw_gradient_background(self, canvas):
        """Draw a beautiful gradient background."""
        for y in range(self.height):
            color_intensity = int(240 + (y / self.height) * 15)
            color = (color_intensity, color_intensity - 10, color_intensity + 10)
            cv2.line(canvas, (0, y), (self.width, y), color, 1)
    
    def _get_head_color(self):
        """Get head color based on emotion and mood."""
        base_color = [255, 220, 180]  # Default skin tone
        
        if self.emotion == "excited":
            base_color[0] = min(255, base_color[0] + 20)  # More red
        elif self.emotion == "surprised":
            base_color[1] = min(255, base_color[1] + 30)  # More yellow
        elif self.emotion == "sleepy":
            for i in range(3):
                base_color[i] = max(180, base_color[i] - 40)  # Darker
        
        return tuple(base_color)
    
    def _draw_enhanced_eyes(self, canvas, face_x, face_y):
        """Draw expressive eyes with advanced animations."""
        left_eye_x = face_x - 30 + int(self.eye_offset)
        right_eye_x = face_x + 30 + int(self.eye_offset)
        eye_y = face_y - 20
        
        if self.is_blinking:
            # Animated closing eyes
            cv2.ellipse(canvas, (left_eye_x, eye_y), (15, 3), 0, 0, 180, (100, 100, 100), 3)
            cv2.ellipse(canvas, (right_eye_x, eye_y), (15, 3), 0, 0, 180, (100, 100, 100), 3)
        else:
            eye_size = 12
            pupil_size = 8
            
            if self.emotion == "surprised":
                eye_size = 18
                pupil_size = 14
            elif self.emotion == "excited":
                eye_size = 14
                pupil_size = 10
            
            # Draw eye whites
            cv2.circle(canvas, (left_eye_x, eye_y), eye_size, (255, 255, 255), -1)
            cv2.circle(canvas, (right_eye_x, eye_y), eye_size, (255, 255, 255), -1)
            
            # Draw pupils with emotion-based positioning
            pupil_offset_x = 0
            pupil_offset_y = 0
            
            if self.emotion == "excited":
                pupil_offset_y = -2
            elif self.emotion == "sleepy":
                pupil_offset_y = 2
            
            cv2.circle(canvas, (left_eye_x + pupil_offset_x, eye_y + pupil_offset_y), pupil_size, (50, 50, 50), -1)
            cv2.circle(canvas, (right_eye_x + pupil_offset_x, eye_y + pupil_offset_y), pupil_size, (50, 50, 50), -1)
            
            # Draw sparkles with varying intensity
            sparkle_size = 2 + int(self.energy_level * 0.3)
            cv2.circle(canvas, (left_eye_x + 3, eye_y - 3), sparkle_size, (255, 255, 255), -1)
            cv2.circle(canvas, (right_eye_x + 3, eye_y - 3), sparkle_size, (255, 255, 255), -1)
            
            # Add secondary sparkles for high energy
            if self.energy_level > 7:
                cv2.circle(canvas, (left_eye_x - 2, eye_y + 2), 1, (255, 255, 255), -1)
                cv2.circle(canvas, (right_eye_x - 2, eye_y + 2), 1, (255, 255, 255), -1)
    
    def _draw_enhanced_mouth(self, canvas, face_x, face_y):
        """Draw expressive mouth with speech animation."""
        mouth_y = face_y + 30
        
        if self.emotion == "sleepy":
            cv2.ellipse(canvas, (face_x, mouth_y), (10, 5), 0, 0, 180, (100, 100, 100), 3)
        elif self.emotion == "surprised":
            cv2.circle(canvas, (face_x, mouth_y), 15, (80, 80, 80), -1)
            cv2.circle(canvas, (face_x, mouth_y), 15, (50, 50, 50), 2)
        elif self.talk_timer > 0:
            # Animated talking mouth
            if self.mouth_open:
                cv2.ellipse(canvas, (face_x, mouth_y), (18, 12), 0, 0, 180, (80, 80, 80), -1)
                cv2.ellipse(canvas, (face_x, mouth_y), (18, 12), 0, 0, 180, (50, 50, 50), 2)
            else:
                cv2.ellipse(canvas, (face_x, mouth_y), (15, 8), 0, 0, 180, (50, 50, 50), 3)
        else:
            # Happy smile with varying width based on mood
            smile_width = 15 + int(self.mood_level * 2)
            smile_height = 10 + int(self.mood_level)
            cv2.ellipse(canvas, (face_x, mouth_y), (smile_width, smile_height), 0, 0, 180, (50, 50, 50), 3)
    
    def _draw_cheeks(self, canvas, face_x, face_y):
        """Draw cute blush on cheeks."""
        if self.emotion in ["happy", "excited"] and self.mood_level > 5:
            blush_intensity = int(self.mood_level * 25)
            blush_color = (255, 200 - blush_intensity, 200 - blush_intensity)
            
            cv2.circle(canvas, (face_x - 55, face_y + 15), 18, blush_color, -1)
            cv2.circle(canvas, (face_x + 55, face_y + 15), 18, blush_color, -1)
    
    def _draw_mood_accessories(self, canvas, face_x, face_y):
        """Draw accessories based on current mood and emotion."""
        if self.emotion == "excited" and self.energy_level > 7:
            # Draw sparkles around the face
            sparkle_positions = [
                (face_x - 70, face_y - 70),
                (face_x + 70, face_y - 70),
                (face_x - 90, face_y),
                (face_x + 90, face_y),
                (face_x - 70, face_y + 70),
                (face_x + 70, face_y + 70)
            ]
            
            for i, pos in enumerate(sparkle_positions):
                if (self.time_counter + i * 10) % 40 < 20:
                    cv2.drawMarker(canvas, pos, (255, 255, 100), cv2.MARKER_STAR, 12, 2)
        
        elif self.emotion == "surprised":
            # Draw exclamation marks
            cv2.putText(canvas, "!", (face_x - 120, face_y - 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 100, 100), 4)
            cv2.putText(canvas, "!", (face_x + 100, face_y - 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 100, 100), 4)
    
    def _draw_energy_meter(self, canvas):
        """Draw energy level indicator."""
        meter_x = self.width - 50
        meter_y = 30
        meter_height = 100
        
        # Draw meter background
        cv2.rectangle(canvas, (meter_x - 10, meter_y), (meter_x + 10, meter_y + meter_height), (200, 200, 200), -1)
        cv2.rectangle(canvas, (meter_x - 10, meter_y), (meter_x + 10, meter_y + meter_height), (150, 150, 150), 2)
        
        # Draw energy level
        energy_height = int((self.energy_level / 10) * meter_height)
        energy_color = (0, 255, 0) if self.energy_level > 6 else (255, 255, 0) if self.energy_level > 3 else (255, 100, 100)
        
        cv2.rectangle(canvas, (meter_x - 8, meter_y + meter_height - energy_height), 
                     (meter_x + 8, meter_y + meter_height), energy_color, -1)
        
        # Label
        cv2.putText(canvas, "Energy", (meter_x - 25, meter_y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
    
    def draw_enhanced_message_bubble(self, canvas):
        """Draw enhanced speech bubble with personality."""
        if self.message_timer > 0 or self.current_message:
            # Multi-line text support
            lines = self._wrap_text(self.current_message, 35)
            
            # Calculate bubble dimensions
            max_line_width = max([cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0][0] for line in lines])
            bubble_width = max_line_width + 50
            bubble_height = len(lines) * 25 + 40
            
            # Position bubble
            bubble_x = max(20, min(self.width - bubble_width - 20, self.center_x - bubble_width // 2))
            bubble_y = 20
            
            # Draw bubble with personality-based styling
            bubble_color = (255, 255, 255)
            border_color = (180, 180, 180)
            
            if self.emotion == "excited":
                bubble_color = (255, 250, 200)
                border_color = (255, 200, 100)
            elif self.emotion == "surprised":
                bubble_color = (255, 240, 240)
                border_color = (255, 150, 150)
            
            # Draw bubble
            cv2.ellipse(canvas, (bubble_x + bubble_width//2, bubble_y + bubble_height//2), 
                       (bubble_width//2, bubble_height//2), 0, 0, 360, bubble_color, -1)
            cv2.ellipse(canvas, (bubble_x + bubble_width//2, bubble_y + bubble_height//2), 
                       (bubble_width//2, bubble_height//2), 0, 0, 360, border_color, 2)
            
            # Draw tail
            tail_points = np.array([
                [bubble_x + bubble_width//2 - 15, bubble_y + bubble_height - 5],
                [self.center_x, bubble_y + bubble_height + 20],
                [bubble_x + bubble_width//2 + 15, bubble_y + bubble_height - 5]
            ], np.int32)
            cv2.fillPoly(canvas, [tail_points], bubble_color)
            cv2.polylines(canvas, [tail_points], True, border_color, 2)
            
            # Draw text lines
            for i, line in enumerate(lines):
                y_pos = bubble_y + 30 + i * 25
                cv2.putText(canvas, line, (bubble_x + 25, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 2)
    
    def _wrap_text(self, text: str, max_chars: int) -> List[str]:
        """Wrap text to fit in bubble."""
        words = text.split()
        lines = []
        current_line = ""
        
        for word in words:
            if len(current_line + " " + word) <= max_chars:
                current_line += " " + word if current_line else word
            else:
                if current_line:
                    lines.append(current_line)
                current_line = word
        
        if current_line:
            lines.append(current_line)
        
        return lines
    
    def get_status_info(self) -> Dict:
        """Get current bot status for debugging."""
        return {
            'emotion': self.emotion,
            'mood_level': self.mood_level,
            'energy_level': self.energy_level,
            'is_speaking': self.voice_bot.is_speaking if hasattr(self.voice_bot, 'is_speaking') else False,
            'has_met_user': self.has_met_user,
            'conversation_count': len(self.conversation_history)
        }


# The main InteractiveCuteBotDetector class remains the same but uses AdvancedCuteBotFace
class TalkingCuteBotDetector:
    """Enhanced face detection system with talking cute bot companion."""
    
    def __init__(self):
        """Initialize the talking cute bot detector."""
        self.detector = FaceAgeDetector()
        self.bot = AdvancedCuteBotFace()
        self.cap = None
        
        # Detection parameters
        self.detection_interval = 5
        self.frame_count = 0
        self.last_face_data = []
        
        print("🤖✨ Initializing Advanced Talking Cute Bot System...")
        if TTS_AVAILABLE:
            print("🔊 Voice system enabled! Your bot can talk!")
        print("💫 Your adorable AI companion with personality is ready!")
    
    def start_interactive_session(self, camera_index: int = 0):
        """Start the enhanced interactive session."""
        self.cap = cv2.VideoCapture(camera_index)
        
        if not self.cap.isOpened():
            raise RuntimeError("❌ Could not open camera")
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print("🎥 Starting Enhanced Talking Bot Session...")
        print("📋 Controls:")
        print("   'q' - Quit and say goodbye")
        print("   's' - Take a selfie with the bot")
        print("   'h' - Make the bot say hello")
        print("   'c' - Give the bot a compliment")
        print("   'e' - Boost bot's energy")
        print("   SPACE - Surprise the bot!")
        print("   'i' - Show bot status info")
        
        # Create windows
        cv2.namedWindow('Camera Feed', cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow('Advanced Cute Bot', cv2.WINDOW_AUTOSIZE)
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("❌ Failed to read from camera")
                break
            
            # Mirror the frame
            frame = cv2.flip(frame, 1)
            
            # Detect faces periodically
            if self.frame_count % self.detection_interval == 0:
                faces = self.detector.detect_faces(frame)
                self._process_face_data(faces, frame)
            
            # Update bot
            self.bot.update_animation()
            
            # Draw results
            self._draw_face_results(frame)
            
            # Create and draw bot
            bot_canvas = np.zeros((500, 500, 3), dtype=np.uint8)
            self.bot.draw_face(bot_canvas)
            self.bot.draw_enhanced_message_bubble(bot_canvas)
            
            # Display windows
            cv2.imshow('Camera Feed', frame)
            cv2.imshow('Advanced Cute Bot', bot_canvas)
            
            # Handle input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self._say_goodbye()
                break
            elif key == ord('s'):
                self._take_selfie(frame, bot_canvas)
            elif key == ord('h'):
                self._force_greeting()
            elif key == ord('c'):
                self._compliment_bot()
            elif key == ord('e'):
                self._boost_energy()
            elif key == ord(' '):
                self._surprise_bot()
            elif key == ord('i'):
                self._show_status()
            
            self.frame_count += 1
        
        self.cleanup()
    
    def _process_face_data(self, faces, frame):
        """Process detected faces and extract age information."""
        face_data = []
        
        for i, (x, y, w, h) in enumerate(faces):
            try:
                face_image = frame[y:y+h, x:x+w]
                age_info = self.detector.estimate_age(face_image)
                
                face_data.append({
                    'id': i,
                    'bbox': (x, y, w, h),
                    'age': age_info.get('estimated_age', 25),
                    'confidence': age_info.get('confidence', 0.5),
                    'age_range': age_info.get('predicted_age_range', 'Unknown')
                })
            except Exception as e:
                print(f"⚠️ Error processing face {i}: {e}")
        
        self.last_face_data = face_data
        self.bot.react_to_faces(len(faces), face_data)
    
    def _draw_face_results(self, frame):
        """Draw enhanced face detection results."""
        for face in self.last_face_data:
            x, y, w, h = face['bbox']
            age = face['age']
            confidence = face['confidence']
            
            # Enhanced color coding
            if confidence > 0.8:
                color = (0, 255, 0)  # Green
            elif confidence > 0.6:
                color = (0, 255, 255)  # Yellow
            elif confidence > 0.4:
                color = (255, 255, 0)  # Cyan
            else:
                color = (0, 100, 255)  # Orange
            
            # Draw enhanced bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
            
            # Draw corner markers
            corner_size = 15
            cv2.line(frame, (x, y), (x + corner_size, y), color, 4)
            cv2.line(frame, (x, y), (x, y + corner_size), color, 4)
            cv2.line(frame, (x + w, y), (x + w - corner_size, y), color, 4)
            cv2.line(frame, (x + w, y), (x + w, y + corner_size), color, 4)
            cv2.line(frame, (x, y + h), (x + corner_size, y + h), color, 4)
            cv2.line(frame, (x, y + h), (x, y + h - corner_size), color, 4)
            cv2.line(frame, (x + w, y + h), (x + w - corner_size, y + h), color, 4)
            cv2.line(frame, (x + w, y + h), (x + w, y + h - corner_size), color, 4)
            
            # Enhanced label
            label = f"Age: {age} ({confidence:.0%})"
            cv2.putText(frame, label, (x, y - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            # Add cute indicator
            cv2.putText(frame, "🤖💕", (x + w - 50, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
    def _compliment_bot(self):
        """Give the bot a compliment."""
        compliments_to_bot = [
            "You're so cute! I love your expressions!",
            "You're the most adorable AI ever!",
            "Your animations are amazing!",
            "You make me smile every day!",
            "You're such a good friend!"
        ]
        
        self.bot._say_message(f"Aww, thank you! {random.choice(['You made my day!', 'You're so sweet!', 'That means so much!'])}", speak=True)
        self.bot.set_emotion("excited", 9)
        self.bot.energy_level = min(10, self.bot.energy_level + 2)
    
    def _boost_energy(self):
        """Boost the bot's energy level."""
        self.bot.energy_level = min(10, self.bot.energy_level + 3)
        self.bot._say_message("Whee! I feel so energetic now! Thank you!", speak=True)
        self.bot.set_emotion("excited", 10)
    
    def _show_status(self):
        """Show bot status information."""
        status = self.bot.get_status_info()
        print("\n🤖 Bot Status:")
        for key, value in status.items():
            print(f"   {key}: {value}")
    
    def _take_selfie(self, camera_frame, bot_frame):
        """Enhanced selfie with bot personality."""
        combined_height = max(camera_frame.shape[0], bot_frame.shape[0])
        combined_width = camera_frame.shape[1] + bot_frame.shape[1]
        combined = np.zeros((combined_height, combined_width, 3), dtype=np.uint8)
        
        combined[0:camera_frame.shape[0], 0:camera_frame.shape[1]] = camera_frame
        combined[0:bot_frame.shape[0], camera_frame.shape[1]:camera_frame.shape[1]+bot_frame.shape[1]] = bot_frame
        
        filename = f"talking_bot_selfie_{int(time.time())}.jpg"
        cv2.imwrite(filename, combined)
        
        self.bot._say_message("Say cheese! This is going to be an amazing selfie!", speak=True)
        self.bot.set_emotion("excited", 10)
        
        print(f"📸 Talking bot selfie saved as: {filename}")
    
    def _force_greeting(self):
        """Enhanced greeting."""
        greetings = [
            "Hello there! I'm so happy to see you!",
            "Hi! You brighten up my day!",
            "Greetings! Ready for some fun together?",
            "Hey! Want to chat and play?",
        ]
        
        self.bot._say_message(random.choice(greetings), speak=True)
        self.bot.set_emotion("happy", 8)
    
    def _surprise_bot(self):
        """Enhanced surprise interaction."""
        surprise_messages = [
            "Whoa! You really surprised me there!",
            "Oh my circuits! That was unexpected!",
            "Eek! You made me jump! But I love surprises!",
            "Surprise! You got me! That was so fun!",
            "Wow! My processors are spinning! What a surprise!"
        ]
        
        self.bot._say_message(random.choice(surprise_messages), speak=True)
        self.bot.set_emotion("surprised", 10)
    
    def _say_goodbye(self):
        """Enhanced goodbye with voice."""
        goodbye_messages = [
            "Goodbye my friend! This was so much fun!",
            "See you later! I'll miss our conversations!",
            "Farewell! Thank you for being such great company!",
            "Bye bye! Come back soon, I'll be waiting!",
            "Until next time! You're absolutely wonderful!"
        ]
        
        message = random.choice(goodbye_messages)
        self.bot._say_message(message, speak=True)
        
        # Extended goodbye animation
        for _ in range(90):  # 3 seconds
            bot_canvas = np.zeros((500, 500, 3), dtype=np.uint8)
            self.bot.update_animation()
            self.bot.draw_face(bot_canvas)
            self.bot.draw_enhanced_message_bubble(bot_canvas)
            cv2.imshow('Advanced Cute Bot', bot_canvas)
            cv2.waitKey(33)
        
        print("👋 Goodbye from your advanced talking bot companion!")
    
    def cleanup(self):
        """Clean up resources."""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()


def main():
    """Main function to start the talking cute bot session."""
    try:
        detector = TalkingCuteBotDetector()
        detector.start_interactive_session()
    except KeyboardInterrupt:
        print("\n🛑 Session interrupted by user")
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()
