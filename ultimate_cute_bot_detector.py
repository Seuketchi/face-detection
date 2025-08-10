import cv2
import numpy as np
import time
import math
import json
from datetime import datetime
from face_age_detector import FaceAgeDetector
from typing import List, Tuple, Dict, Optional

# Try to import text-to-speech
try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False


class CuteBotCompanion:
    """Cute animated bot companion for the real-time detector."""
    
    def __init__(self, width=400, height=400):
        self.width = width
        self.height = height
        self.center_x = width // 2
        self.center_y = height // 2
        
        # Bot emotions and states
        self.emotion = "happy"  # happy, excited, surprised, sleepy, talking
        self.mood_level = 5  # 1-10 scale
        self.energy_level = 5  # 1-10 scale
        
        # Animation states
        self.blink_timer = 0
        self.blink_duration = 5
        self.is_blinking = False
        self.talk_timer = 0
        self.mouth_open = False
        self.head_tilt = 0
        
        # Animation parameters
        self.eye_offset = 0
        self.bounce_offset = 0
        self.wiggle_offset = 0
        self.time_counter = 0
        
        # Personality responses
        self.responses = [
            "Hello there! I see faces! 😊",
            "Wow! Someone new! How exciting! 🎉",
            "Multiple people! Party time! 👥",
            "Age detection in progress... 🔍",
            "You look wonderful today! ✨",
            "I love meeting new people! 💕"
        ]
        
        self.current_message = "Looking for faces... 🔍"
        self.message_timer = 0
        self.message_duration = 180  # 6 seconds at 30fps
        
        # Voice system
        self.tts_engine = None
        if TTS_AVAILABLE:
            try:
                self.tts_engine = pyttsx3.init()
                self.tts_engine.setProperty('rate', 180)
                self.tts_engine.setProperty('volume', 0.7)
            except:
                self.tts_engine = None
    
    def update_animation(self):
        """Update animation timers and states."""
        self.time_counter += 1
        
        # Blinking animation
        if self.blink_timer <= 0:
            if np.random.random() < 0.02:  # 2% chance to blink
                self.is_blinking = True
                self.blink_timer = self.blink_duration
        else:
            self.blink_timer -= 1
            if self.blink_timer <= 0:
                self.is_blinking = False
        
        # Bouncing animation based on energy
        bounce_intensity = self.energy_level * 0.8
        self.bounce_offset = math.sin(self.time_counter * 0.08) * bounce_intensity
        
        # Head tilt for personality
        self.head_tilt = math.sin(self.time_counter * 0.03) * 2
        
        # Eye movement
        self.eye_offset = math.sin(self.time_counter * 0.04) * 3
        
        # Wiggle for excitement
        if self.emotion == "excited":
            self.wiggle_offset = math.sin(self.time_counter * 0.2) * 3
        else:
            self.wiggle_offset = 0
        
        # Talking animation
        if self.talk_timer > 0:
            self.talk_timer -= 1
            self.mouth_open = (self.talk_timer % 8) < 4
        
        # Message timer
        if self.message_timer > 0:
            self.message_timer -= 1
    
    def react_to_faces(self, num_faces: int, face_data: List[Dict] = None):
        """React to detected faces."""
        if num_faces == 0:
            self.emotion = "sleepy"
            self.energy_level = max(1, self.energy_level - 0.1)
            if np.random.random() < 0.005:  # Occasional message
                self.current_message = "Where did everyone go? 😴"
                self.message_timer = self.message_duration
        elif num_faces == 1:
            self.emotion = "happy"
            self.energy_level = min(10, self.energy_level + 0.2)
            if face_data and np.random.random() < 0.02:  # 2% chance for reaction
                age = face_data[0].get('age', 25)
                self.current_message = f"Hi there! You look about {age}! 😊"
                self.message_timer = self.message_duration
                self.talk_timer = 60
                if self.tts_engine:
                    try:
                        self.tts_engine.say(f"Hello! You look about {age} years old!")
                        self.tts_engine.runAndWait()
                    except:
                        pass
        else:
            self.emotion = "excited"
            self.energy_level = min(10, self.energy_level + 0.5)
            if np.random.random() < 0.03:  # 3% chance for group reaction
                self.current_message = f"Wow! {num_faces} people! So exciting! 🎉"
                self.message_timer = self.message_duration
                self.talk_timer = 80
                if self.tts_engine:
                    try:
                        self.tts_engine.say(f"Amazing! I see {num_faces} people!")
                        self.tts_engine.runAndWait()
                    except:
                        pass
    
    def draw_bot_face(self, canvas):
        """Draw the cute bot face."""
        # Clear canvas with gradient
        for y in range(self.height):
            color_intensity = int(240 + (y / self.height) * 15)
            color = (color_intensity, color_intensity - 10, color_intensity + 10)
            cv2.line(canvas, (0, y), (self.width, y), color, 1)
        
        # Calculate positions with animations
        face_x = self.center_x + int(self.wiggle_offset)
        face_y = self.center_y + int(self.bounce_offset)
        
        # Draw shadow
        cv2.circle(canvas, (face_x + 3, face_y + 3), 80, (150, 150, 150), -1)
        
        # Draw head
        head_color = (255, 220, 180)
        if self.emotion == "excited":
            head_color = (255, 230, 190)
        elif self.emotion == "surprised":
            head_color = (255, 210, 200)
        
        cv2.circle(canvas, (face_x, face_y), 80, head_color, -1)
        cv2.circle(canvas, (face_x, face_y), 80, (180, 180, 180), 3)
        
        # Draw eyes
        self._draw_eyes(canvas, face_x, face_y)
        
        # Draw mouth
        self._draw_mouth(canvas, face_x, face_y)
        
        # Draw blush
        if self.emotion in ["happy", "excited"]:
            cv2.circle(canvas, (face_x - 50, face_y + 10), 15, (255, 150, 150), -1)
            cv2.circle(canvas, (face_x + 50, face_y + 10), 15, (255, 150, 150), -1)
        
        # Draw accessories
        if self.emotion == "excited":
            self._draw_sparkles(canvas, face_x, face_y)
        
        # Draw energy meter
        self._draw_energy_meter(canvas)
        
        # Draw message bubble
        self._draw_message_bubble(canvas)
    
    def _draw_eyes(self, canvas, face_x, face_y):
        """Draw expressive eyes."""
        left_eye_x = face_x - 30 + int(self.eye_offset)
        right_eye_x = face_x + 30 + int(self.eye_offset)
        eye_y = face_y - 20
        
        if self.is_blinking:
            cv2.ellipse(canvas, (left_eye_x, eye_y), (15, 3), 0, 0, 180, (100, 100, 100), 3)
            cv2.ellipse(canvas, (right_eye_x, eye_y), (15, 3), 0, 0, 180, (100, 100, 100), 3)
        else:
            eye_size = 14 if self.emotion == "excited" else 12
            # Draw eye whites
            cv2.circle(canvas, (left_eye_x, eye_y), eye_size, (255, 255, 255), -1)
            cv2.circle(canvas, (right_eye_x, eye_y), eye_size, (255, 255, 255), -1)
            
            # Draw pupils
            pupil_size = 10 if self.emotion == "excited" else 8
            cv2.circle(canvas, (left_eye_x, eye_y), pupil_size, (50, 50, 50), -1)
            cv2.circle(canvas, (right_eye_x, eye_y), pupil_size, (50, 50, 50), -1)
            
            # Sparkles
            sparkle_size = 2 + int(self.energy_level * 0.2)
            cv2.circle(canvas, (left_eye_x + 3, eye_y - 3), sparkle_size, (255, 255, 255), -1)
            cv2.circle(canvas, (right_eye_x + 3, eye_y - 3), sparkle_size, (255, 255, 255), -1)
    
    def _draw_mouth(self, canvas, face_x, face_y):
        """Draw expressive mouth."""
        mouth_y = face_y + 30
        
        if self.emotion == "sleepy":
            cv2.ellipse(canvas, (face_x, mouth_y), (10, 5), 0, 0, 180, (100, 100, 100), 3)
        elif self.emotion == "surprised":
            cv2.circle(canvas, (face_x, mouth_y), 15, (80, 80, 80), -1)
        elif self.talk_timer > 0:
            if self.mouth_open:
                cv2.ellipse(canvas, (face_x, mouth_y), (18, 12), 0, 0, 180, (80, 80, 80), -1)
            else:
                cv2.ellipse(canvas, (face_x, mouth_y), (15, 8), 0, 0, 180, (50, 50, 50), 3)
        else:
            smile_width = 15 + int(self.mood_level * 2)
            cv2.ellipse(canvas, (face_x, mouth_y), (smile_width, 12), 0, 0, 180, (50, 50, 50), 3)
    
    def _draw_sparkles(self, canvas, face_x, face_y):
        """Draw sparkles for excitement."""
        positions = [
            (face_x - 70, face_y - 70),
            (face_x + 70, face_y - 70),
            (face_x - 90, face_y),
            (face_x + 90, face_y)
        ]
        
        for i, pos in enumerate(positions):
            if (self.time_counter + i * 10) % 40 < 20:
                cv2.drawMarker(canvas, pos, (255, 255, 100), cv2.MARKER_STAR, 12, 2)
    
    def _draw_energy_meter(self, canvas):
        """Draw energy level indicator."""
        meter_x = self.width - 30
        meter_y = 20
        meter_height = 80
        
        # Background
        cv2.rectangle(canvas, (meter_x - 8, meter_y), (meter_x + 8, meter_y + meter_height), (200, 200, 200), -1)
        
        # Energy level
        energy_height = int((self.energy_level / 10) * meter_height)
        color = (0, 255, 0) if self.energy_level > 6 else (255, 255, 0) if self.energy_level > 3 else (255, 100, 100)
        cv2.rectangle(canvas, (meter_x - 6, meter_y + meter_height - energy_height), 
                     (meter_x + 6, meter_y + meter_height), color, -1)
        
        # Label
        cv2.putText(canvas, "Energy", (meter_x - 25, meter_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (100, 100, 100), 1)
    
    def _draw_message_bubble(self, canvas):
        """Draw speech bubble with message."""
        if self.message_timer > 0:
            # Simplified bubble
            bubble_x = 50
            bubble_y = 30
            bubble_width = self.width - 100
            bubble_height = 60
            
            # Draw bubble
            cv2.ellipse(canvas, (self.center_x, bubble_y + bubble_height//2), 
                       (bubble_width//2, bubble_height//2), 0, 0, 360, (255, 255, 255), -1)
            cv2.ellipse(canvas, (self.center_x, bubble_y + bubble_height//2), 
                       (bubble_width//2, bubble_height//2), 0, 0, 360, (200, 200, 200), 2)
            
            # Draw text (simplified for space)
            text = self.current_message[:30] + "..." if len(self.current_message) > 30 else self.current_message
            cv2.putText(canvas, text, (bubble_x + 20, bubble_y + 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1)


class EnhancedRealTimeWithCuteBot:
    """Enhanced real-time detector with integrated cute bot companion."""
    
    def __init__(self):
        """Initialize the enhanced detector with cute bot."""
        self.detector = FaceAgeDetector()
        self.cap = None
        
        # Enhanced face tracker (using the one from real_time_detector.py)
        from real_time_detector import AdvancedFaceTracker
        self.face_tracker = AdvancedFaceTracker()
        
        # Initialize cute bot
        self.cute_bot = CuteBotCompanion()
        
        # Timing parameters
        self.age_estimation_interval = 45
        self.detection_interval = 3
        
        # UI parameters
        self.show_stats = True
        self.show_bot = True
        self.recording = False
        self.paused = False
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        print("🤖💕 Enhanced Real-Time Face Detection with Cute Bot Companion!")
        if TTS_AVAILABLE:
            print("🔊 Voice system enabled!")
        else:
            print("🔇 Voice system disabled (install pyttsx3 for voice)")
    
    def draw_enhanced_ui(self, frame):
        """Draw enhanced UI with cute bot integration."""
        height, width = frame.shape[:2]
        
        if self.show_stats:
            # Top panel
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (width, 100), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            # Stats
            stats = self.face_tracker.get_session_stats()
            
            # FPS and face count
            cv2.putText(frame, f"FPS: {self.current_fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Faces: {stats['current_faces']}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Total: {stats['total_faces_detected']}", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Bot status
            cv2.putText(frame, f"Bot Mood: {self.cute_bot.emotion.title()}", (width - 200, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f"Energy: {self.cute_bot.energy_level:.1f}/10", (width - 200, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Controls
            controls = "Q-Quit | S-Screenshot | B-Toggle Bot | H-Help"
            cv2.putText(frame, controls, (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def draw_face_info(self, frame, face_id: int, bbox: Tuple[int, int, int, int]):
        """Draw face information with cute styling."""
        x, y, w, h = bbox
        
        # Determine colors
        is_stable = self.face_tracker.is_face_stable(face_id)
        age_info = self.face_tracker.get_age_info(face_id)
        
        if is_stable and age_info:
            confidence = age_info.get('confidence', 0.0)
            color = (0, 255, 0) if confidence > 0.7 else (0, 255, 255) if confidence > 0.4 else (0, 100, 255)
        else:
            color = (255, 255, 0)
        
        # Enhanced bounding box with cute corners
        thickness = 3 if is_stable else 2
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
        
        # Cute corner decorations
        corner_size = 15
        cv2.circle(frame, (x, y), 8, color, -1)
        cv2.circle(frame, (x + w, y), 8, color, -1)
        cv2.circle(frame, (x, y + h), 8, color, -1)
        cv2.circle(frame, (x + w, y + h), 8, color, -1)
        
        # Info display
        info_lines = []
        if age_info and is_stable:
            age = age_info.get('estimated_age', 'Unknown')
            confidence = age_info.get('confidence', 0.0)
            info_lines.append(f"Age: {age}")
            info_lines.append(f"Conf: {confidence:.0%}")
        elif is_stable:
            info_lines.append("Processing...")
        else:
            info_lines.append("Tracking...")
        
        info_lines.append(f"ID: {face_id}")
        
        # Draw info with background
        for i, line in enumerate(info_lines):
            text_y = y - 30 + (i * 20)
            # Background
            text_size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(frame, (x, text_y - 15), (x + text_size[0] + 10, text_y + 5), (0, 0, 0), -1)
            # Text
            cv2.putText(frame, line, (x + 5, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    def update_fps(self):
        """Update FPS calculation."""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.fps_start_time)
            self.fps_counter = 0
            self.fps_start_time = current_time
    
    def start_webcam(self, camera_index: int = 0):
        """Start the enhanced webcam session with cute bot."""
        self.cap = cv2.VideoCapture(camera_index)
        
        if not self.cap.isOpened():
            raise RuntimeError("Could not open camera")
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("\n🚀 Starting Enhanced Face Detection with Cute Bot!")
        print("🎮 Controls:")
        print("   Q - Quit")
        print("   S - Screenshot")
        print("   B - Toggle bot window")
        print("   H - Help")
        print("   P - Pause")
        print()
        
        frame_count = 0
        last_detections = {}
        
        # Create windows
        cv2.namedWindow('Enhanced Face Detection', cv2.WINDOW_NORMAL)
        cv2.namedWindow('Cute Bot Companion', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Enhanced Face Detection', 1280, 720)
        cv2.resizeWindow('Cute Bot Companion', 400, 400)
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("❌ Failed to read from camera")
                break
            
            # Mirror frame
            frame = cv2.flip(frame, 1)
            
            if not self.paused:
                # Detect faces
                if frame_count % self.detection_interval == 0:
                    faces = self.detector.detect_faces(frame)
                    last_detections = self.face_tracker.update(faces)
                
                # Age estimation
                if frame_count % self.age_estimation_interval == 0:
                    for face_id, (x, y, w, h) in last_detections.items():
                        if self.face_tracker.is_face_stable(face_id):
                            try:
                                face_image = frame[y:y+h, x:x+w]
                                if face_image.size > 0:
                                    age_info = self.detector.estimate_age(face_image)
                                    self.face_tracker.set_age_info(face_id, age_info)
                            except Exception as e:
                                print(f"⚠️ Age estimation error: {e}")
                
                # Update cute bot
                face_data = []
                for face_id, bbox in last_detections.items():
                    age_info = self.face_tracker.get_age_info(face_id)
                    if age_info:
                        face_data.append({
                            'id': face_id,
                            'age': age_info.get('estimated_age', 25),
                            'confidence': age_info.get('confidence', 0.5)
                        })
                
                self.cute_bot.react_to_faces(len(last_detections), face_data)
                self.cute_bot.update_animation()
            
            # Draw face information
            for face_id, bbox in last_detections.items():
                self.draw_face_info(frame, face_id, bbox)
            
            # Draw UI
            self.draw_enhanced_ui(frame)
            
            # Create and display bot
            if self.show_bot:
                bot_canvas = np.zeros((400, 400, 3), dtype=np.uint8)
                self.cute_bot.draw_bot_face(bot_canvas)
                cv2.imshow('Cute Bot Companion', bot_canvas)
            
            # Update performance
            self.update_fps()
            frame_count += 1
            
            # Display main frame
            cv2.imshow('Enhanced Face Detection', frame)
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"cute_bot_detection_{timestamp}.jpg"
                cv2.imwrite(filename, frame)
                print(f"📸 Screenshot saved: {filename}")
            elif key == ord('b'):
                self.show_bot = not self.show_bot
                if not self.show_bot:
                    cv2.destroyWindow('Cute Bot Companion')
                print(f"🤖 Bot window {'shown' if self.show_bot else 'hidden'}")
            elif key == ord('p'):
                self.paused = not self.paused
                print(f"⏸️ {'Paused' if self.paused else 'Resumed'}")
            elif key == ord('h'):
                self._show_help()
        
        self.cleanup()
    
    def _show_help(self):
        """Show help information."""
        print("\n" + "="*50)
        print("🤖💕 CUTE BOT FACE DETECTION HELP")
        print("="*50)
        print("Features:")
        print("  • Enhanced face tracking")
        print("  • Cute animated bot companion")
        print("  • Real-time age estimation")
        print("  • Interactive bot reactions")
        print("  • Voice feedback (if available)")
        print("\nControls:")
        print("  Q - Quit application")
        print("  S - Take screenshot")
        print("  B - Toggle bot window")
        print("  P - Pause/resume")
        print("  H - Show this help")
        print("\nBot Features:")
        print("  • Reacts to face count")
        print("  • Animated expressions")
        print("  • Energy level system")
        print("  • Voice responses")
        print("="*50)
    
    def cleanup(self):
        """Clean up resources."""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("🌟 Thanks for using Cute Bot Face Detection!")


def main():
    """Main function."""
    try:
        detector = EnhancedRealTimeWithCuteBot()
        detector.start_webcam()
    except KeyboardInterrupt:
        print("\n🛑 Session interrupted")
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()
