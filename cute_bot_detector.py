import cv2
import numpy as np
import random
import time
import math
from face_age_detector import FaceAgeDetector
from typing import List, Tuple, Dict, Optional

class CuteBotFace:
    """A cute animated bot face that reacts to face detection."""
    
    def __init__(self, width=400, height=400):
        self.width = width
        self.height = height
        self.center_x = width // 2
        self.center_y = height // 2
        
        # Bot emotions and states
        self.emotion = "happy"  # happy, excited, surprised, sleepy, talking
        self.blink_timer = 0
        self.blink_duration = 5
        self.is_blinking = False
        self.talk_timer = 0
        self.mouth_open = False
        
        # Animation parameters
        self.eye_offset = 0
        self.bounce_offset = 0
        self.time_counter = 0
        
        # Bot personality responses
        self.greetings = [
            "Hello there! 👋",
            "Hi! Nice to meet you! 😊",
            "Hey! You look great today! ✨",
            "Greetings, human friend! 🤖",
            "Wow! A new face! Exciting! 🎉"
        ]
        
        self.age_responses = [
            "Interesting age! You've got wisdom in those eyes! 👀",
            "Age is just a number, but you're looking fantastic! ⭐",
            "Time has been kind to you! 💫",
            "What a journey you must have had! 🌟",
            "Every year adds to your story! 📖"
        ]
        
        self.multiple_faces_responses = [
            "Wow! So many friends! 👥",
            "A whole crew! How fun! 🎊",
            "Group photo time! Say cheese! 📸",
            "Look at all these lovely faces! 💕",
            "Party time! Everyone's here! 🎉"
        ]
        
        self.no_face_responses = [
            "Where did everyone go? 🤔",
            "I'm feeling a bit lonely... 😢",
            "Come back! I miss you! 👋",
            "Waiting for a friendly face... ⏰",
            "Anyone there? *looks around* 👀"
        ]
        
        self.current_message = "Hello! Looking for faces... 🔍"
        self.message_timer = 0
        self.message_duration = 3000  # 3 seconds
    
    def set_emotion(self, emotion: str):
        """Set the bot's current emotion."""
        if emotion in ["happy", "excited", "surprised", "sleepy", "talking"]:
            self.emotion = emotion
    
    def update_animation(self):
        """Update animation timers and states."""
        self.time_counter += 1
        
        # Blinking animation
        if self.blink_timer <= 0:
            if random.random() < 0.02:  # 2% chance to blink each frame
                self.is_blinking = True
                self.blink_timer = self.blink_duration
        else:
            self.blink_timer -= 1
            if self.blink_timer <= 0:
                self.is_blinking = False
        
        # Bouncing animation
        self.bounce_offset = math.sin(self.time_counter * 0.1) * 5
        
        # Eye movement
        self.eye_offset = math.sin(self.time_counter * 0.05) * 3
        
        # Talking animation
        if self.talk_timer > 0:
            self.talk_timer -= 1
            self.mouth_open = (self.talk_timer % 10) < 5
            if self.talk_timer <= 0:
                self.emotion = "happy"
        
        # Message timer
        if self.message_timer > 0:
            self.message_timer -= 1
    
    def react_to_faces(self, num_faces: int, face_data: List[Dict] = None):
        """React to detected faces with appropriate emotion and message."""
        if num_faces == 0:
            self.set_emotion("sleepy")
            if random.random() < 0.01:  # Occasionally change message
                self.current_message = random.choice(self.no_face_responses)
                self.message_timer = self.message_duration
        elif num_faces == 1:
            self.set_emotion("happy")
            if face_data:
                age = face_data[0].get('age', 25)
                confidence = face_data[0].get('confidence', 0.5)
                
                if confidence > 0.8:
                    self.set_emotion("excited")
                    self.current_message = f"Hi! You look about {age} years old! {random.choice(self.age_responses)}"
                else:
                    self.current_message = f"Hello! {random.choice(self.greetings)}"
                    
                self.message_timer = self.message_duration
                self.talk_timer = 60  # Talk for 2 seconds at 30fps
        else:
            self.set_emotion("excited")
            self.current_message = f"{random.choice(self.multiple_faces_responses)} I see {num_faces} faces!"
            self.message_timer = self.message_duration
            self.talk_timer = 60
    
    def draw_face(self, canvas):
        """Draw the cute bot face on the canvas."""
        # Clear canvas with a cute background
        canvas.fill(245)  # Light gray background
        
        # Add some cute background elements
        self._draw_background_hearts(canvas)
        
        # Calculate positions with bounce
        face_y = self.center_y + int(self.bounce_offset)
        
        # Draw head (circle)
        head_color = (255, 220, 180) if self.emotion != "surprised" else (255, 200, 200)
        cv2.circle(canvas, (self.center_x, face_y), 80, head_color, -1)
        cv2.circle(canvas, (self.center_x, face_y), 80, (200, 200, 200), 3)
        
        # Draw eyes
        self._draw_eyes(canvas, face_y)
        
        # Draw mouth based on emotion
        self._draw_mouth(canvas, face_y)
        
        # Draw blush
        if self.emotion in ["happy", "excited"]:
            cv2.circle(canvas, (self.center_x - 50, face_y + 10), 15, (255, 150, 150), -1)
            cv2.circle(canvas, (self.center_x + 50, face_y + 10), 15, (255, 150, 150), -1)
        
        # Draw accessories based on emotion
        if self.emotion == "excited":
            self._draw_sparkles(canvas, face_y)
        elif self.emotion == "surprised":
            self._draw_exclamation(canvas, face_y)
    
    def _draw_background_hearts(self, canvas):
        """Draw cute heart decorations in the background."""
        for _ in range(3):
            x = random.randint(20, self.width - 20)
            y = random.randint(20, self.height - 20)
            size = random.randint(5, 15)
            color = (255, 200, 200)
            
            # Simple heart shape
            cv2.circle(canvas, (x - size//2, y), size//2, color, -1)
            cv2.circle(canvas, (x + size//2, y), size//2, color, -1)
            
            # Heart bottom
            points = np.array([[x, y + size//2], [x - size//2, y], [x + size//2, y]], np.int32)
            cv2.fillPoly(canvas, [points], color)
    
    def _draw_eyes(self, canvas, face_y):
        """Draw the bot's eyes based on current state."""
        left_eye_x = self.center_x - 30 + int(self.eye_offset)
        right_eye_x = self.center_x + 30 + int(self.eye_offset)
        eye_y = face_y - 20
        
        if self.is_blinking:
            # Draw closed eyes
            cv2.ellipse(canvas, (left_eye_x, eye_y), (12, 3), 0, 0, 180, (0, 0, 0), 2)
            cv2.ellipse(canvas, (right_eye_x, eye_y), (12, 3), 0, 0, 180, (0, 0, 0), 2)
        else:
            if self.emotion == "surprised":
                # Wide open eyes
                cv2.circle(canvas, (left_eye_x, eye_y), 15, (255, 255, 255), -1)
                cv2.circle(canvas, (right_eye_x, eye_y), 15, (255, 255, 255), -1)
                cv2.circle(canvas, (left_eye_x, eye_y), 12, (0, 0, 0), -1)
                cv2.circle(canvas, (right_eye_x, eye_y), 12, (0, 0, 0), -1)
                cv2.circle(canvas, (left_eye_x + 3, eye_y - 3), 3, (255, 255, 255), -1)
                cv2.circle(canvas, (right_eye_x + 3, eye_y - 3), 3, (255, 255, 255), -1)
            else:
                # Normal eyes
                cv2.circle(canvas, (left_eye_x, eye_y), 12, (255, 255, 255), -1)
                cv2.circle(canvas, (right_eye_x, eye_y), 12, (255, 255, 255), -1)
                cv2.circle(canvas, (left_eye_x, eye_y), 8, (0, 0, 0), -1)
                cv2.circle(canvas, (right_eye_x, eye_y), 8, (0, 0, 0), -1)
                # Sparkle in eyes
                cv2.circle(canvas, (left_eye_x + 2, eye_y - 2), 2, (255, 255, 255), -1)
                cv2.circle(canvas, (right_eye_x + 2, eye_y - 2), 2, (255, 255, 255), -1)
    
    def _draw_mouth(self, canvas, face_y):
        """Draw the mouth based on emotion and talking state."""
        mouth_y = face_y + 30
        
        if self.emotion == "sleepy":
            # Small sleepy mouth
            cv2.ellipse(canvas, (self.center_x, mouth_y), (8, 4), 0, 0, 180, (0, 0, 0), 2)
        elif self.emotion == "surprised":
            # Open surprised mouth
            cv2.circle(canvas, (self.center_x, mouth_y), 12, (50, 50, 50), -1)
        elif self.emotion == "talking" or self.talk_timer > 0:
            # Animated talking mouth
            if self.mouth_open:
                cv2.ellipse(canvas, (self.center_x, mouth_y), (15, 10), 0, 0, 180, (50, 50, 50), -1)
            else:
                cv2.ellipse(canvas, (self.center_x, mouth_y), (12, 6), 0, 0, 180, (0, 0, 0), 2)
        else:
            # Happy smile
            cv2.ellipse(canvas, (self.center_x, mouth_y), (20, 15), 0, 0, 180, (0, 0, 0), 3)
    
    def _draw_sparkles(self, canvas, face_y):
        """Draw sparkles around the face for excitement."""
        sparkle_positions = [
            (self.center_x - 60, face_y - 60),
            (self.center_x + 60, face_y - 60),
            (self.center_x - 80, face_y + 20),
            (self.center_x + 80, face_y + 20)
        ]
        
        for pos in sparkle_positions:
            if (self.time_counter + pos[0]) % 30 < 15:  # Blinking sparkles
                cv2.drawMarker(canvas, pos, (255, 255, 0), cv2.MARKER_STAR, 10, 2)
    
    def _draw_exclamation(self, canvas, face_y):
        """Draw exclamation marks for surprise."""
        cv2.putText(canvas, "!", (self.center_x - 100, face_y - 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 100, 100), 3)
        cv2.putText(canvas, "!", (self.center_x + 80, face_y - 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 100, 100), 3)
    
    def draw_message_bubble(self, canvas):
        """Draw a speech bubble with the current message."""
        if self.message_timer > 0 or self.current_message:
            # Calculate bubble dimensions
            text_size = cv2.getTextSize(self.current_message, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            bubble_width = text_size[0] + 40
            bubble_height = text_size[1] + 30
            
            # Position bubble above the bot
            bubble_x = self.center_x - bubble_width // 2
            bubble_y = 50
            
            # Draw bubble background
            cv2.ellipse(canvas, (self.center_x, bubble_y + bubble_height//2), 
                       (bubble_width//2, bubble_height//2), 0, 0, 360, (255, 255, 255), -1)
            cv2.ellipse(canvas, (self.center_x, bubble_y + bubble_height//2), 
                       (bubble_width//2, bubble_height//2), 0, 0, 360, (200, 200, 200), 2)
            
            # Draw bubble tail
            tail_points = np.array([
                [self.center_x - 10, bubble_y + bubble_height - 5],
                [self.center_x, bubble_y + bubble_height + 15],
                [self.center_x + 10, bubble_y + bubble_height - 5]
            ], np.int32)
            cv2.fillPoly(canvas, [tail_points], (255, 255, 255))
            cv2.polylines(canvas, [tail_points], True, (200, 200, 200), 2)
            
            # Draw text
            cv2.putText(canvas, self.current_message, 
                       (bubble_x + 20, bubble_y + bubble_height//2 + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 2)


class InteractiveCuteBotDetector:
    """Face detection system with an interactive cute bot companion."""
    
    def __init__(self):
        """Initialize the interactive cute bot detector."""
        self.detector = FaceAgeDetector()
        self.bot = CuteBotFace()
        self.cap = None
        
        # Detection parameters
        self.detection_interval = 5  # Detect every 5 frames for better performance
        self.frame_count = 0
        self.last_face_data = []
        
        print("🤖 Initializing Cute Bot Face Detection System...")
        print("✨ Your adorable AI companion is ready to meet you!")
    
    def start_interactive_session(self, camera_index: int = 0):
        """Start the interactive session with the cute bot."""
        self.cap = cv2.VideoCapture(camera_index)
        
        if not self.cap.isOpened():
            raise RuntimeError("❌ Could not open camera")
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print("🎥 Starting Interactive Cute Bot Session...")
        print("📋 Controls:")
        print("   'q' - Quit and say goodbye")
        print("   's' - Take a selfie with the bot")
        print("   'h' - Make the bot say hello")
        print("   SPACE - Surprise the bot!")
        
        # Create windows
        cv2.namedWindow('Camera Feed', cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow('Cute Bot Companion', cv2.WINDOW_AUTOSIZE)
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("❌ Failed to read from camera")
                break
            
            # Mirror the frame for natural interaction
            frame = cv2.flip(frame, 1)
            
            # Detect faces periodically
            if self.frame_count % self.detection_interval == 0:
                faces = self.detector.detect_faces(frame)
                self._process_face_data(faces, frame)
            
            # Update bot animation
            self.bot.update_animation()
            
            # Draw face detection results on camera frame
            self._draw_face_results(frame)
            
            # Create bot canvas and draw the cute bot
            bot_canvas = np.zeros((400, 400, 3), dtype=np.uint8)
            self.bot.draw_face(bot_canvas)
            self.bot.draw_message_bubble(bot_canvas)
            
            # Display both windows
            cv2.imshow('Camera Feed', frame)
            cv2.imshow('Cute Bot Companion', bot_canvas)
            
            # Handle user input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self._say_goodbye()
                break
            elif key == ord('s'):
                self._take_selfie(frame, bot_canvas)
            elif key == ord('h'):
                self._force_greeting()
            elif key == ord(' '):
                self._surprise_bot()
            
            self.frame_count += 1
        
        self.cleanup()
    
    def _process_face_data(self, faces, frame):
        """Process detected faces and extract age information."""
        face_data = []
        
        for i, (x, y, w, h) in enumerate(faces):
            try:
                # Extract face for age estimation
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
        """Draw face detection results on the camera frame."""
        for face in self.last_face_data:
            x, y, w, h = face['bbox']
            age = face['age']
            confidence = face['confidence']
            
            # Choose color based on confidence
            if confidence > 0.7:
                color = (0, 255, 0)  # Green
            elif confidence > 0.4:
                color = (0, 255, 255)  # Yellow
            else:
                color = (0, 100, 255)  # Orange
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            # Draw age label
            label = f"Age: {age} ({confidence:.0%})"
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Draw cute emoji
            cv2.putText(frame, "😊", (x + w - 30, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
    def _take_selfie(self, camera_frame, bot_frame):
        """Take a selfie combining camera and bot frames."""
        # Create combined image
        combined_height = max(camera_frame.shape[0], bot_frame.shape[0])
        combined_width = camera_frame.shape[1] + bot_frame.shape[1]
        combined = np.zeros((combined_height, combined_width, 3), dtype=np.uint8)
        
        # Place camera frame
        combined[0:camera_frame.shape[0], 0:camera_frame.shape[1]] = camera_frame
        
        # Place bot frame
        combined[0:bot_frame.shape[0], camera_frame.shape[1]:camera_frame.shape[1]+bot_frame.shape[1]] = bot_frame
        
        # Save selfie
        filename = f"cute_bot_selfie_{int(time.time())}.jpg"
        cv2.imwrite(filename, combined)
        
        # Bot reaction
        self.bot.current_message = "📸 Selfie time! You look amazing! ✨"
        self.bot.message_timer = self.bot.message_duration
        self.bot.set_emotion("excited")
        
        print(f"📸 Selfie saved as: {filename}")
    
    def _force_greeting(self):
        """Make the bot say hello."""
        self.bot.current_message = random.choice(self.bot.greetings)
        self.bot.message_timer = self.bot.message_duration
        self.bot.set_emotion("happy")
        self.bot.talk_timer = 60
    
    def _surprise_bot(self):
        """Surprise the bot with a fun interaction."""
        surprise_messages = [
            "Oh my! You surprised me! 😱",
            "Wow! That was unexpected! 🎉",
            "Eek! You made me jump! 😲",
            "Surprise! You got me! 🤯",
            "Whoa! What was that?! ⚡"
        ]
        
        self.bot.current_message = random.choice(surprise_messages)
        self.bot.message_timer = self.bot.message_duration
        self.bot.set_emotion("surprised")
        self.bot.talk_timer = 90
    
    def _say_goodbye(self):
        """Bot says goodbye before quitting."""
        goodbye_messages = [
            "Goodbye! It was lovely meeting you! 👋",
            "See you later! Come back soon! 💕",
            "Farewell! Thanks for the chat! 🌟",
            "Bye bye! You're the best! ✨",
            "Until next time! Stay awesome! 🚀"
        ]
        
        self.bot.current_message = random.choice(goodbye_messages)
        self.bot.message_timer = 120  # Longer goodbye message
        self.bot.set_emotion("happy")
        
        # Show goodbye for a moment
        for _ in range(60):  # 2 seconds at 30fps
            bot_canvas = np.zeros((400, 400, 3), dtype=np.uint8)
            self.bot.update_animation()
            self.bot.draw_face(bot_canvas)
            self.bot.draw_message_bubble(bot_canvas)
            cv2.imshow('Cute Bot Companion', bot_canvas)
            cv2.waitKey(33)
        
        print("👋 Goodbye from your cute bot companion!")
    
    def cleanup(self):
        """Clean up resources."""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()


def main():
    """Main function to start the interactive cute bot session."""
    try:
        detector = InteractiveCuteBotDetector()
        detector.start_interactive_session()
    except KeyboardInterrupt:
        print("\n🛑 Session interrupted by user")
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()
