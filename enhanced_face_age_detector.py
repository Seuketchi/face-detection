import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import logging
from typing import List, Tuple, Dict, Optional

class EnhancedFaceAgeDetector:
    """Enhanced face detector using yuval-alaluf/sgpn-age-estimation model."""
    
    def __init__(self, model_name: str = "yuval-alaluf/sgpn-age-estimation"):
        """Initialize the enhanced detector with specified model."""
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Load the age estimation model
        try:
            print(f"Loading model: {model_name}")
            self.age_processor = AutoImageProcessor.from_pretrained(model_name)
            self.age_model = AutoModelForImageClassification.from_pretrained(model_name)
            self.age_model.to(self.device)
            self.age_model.eval()
            self.model_name = model_name
            print(f"✅ Successfully loaded model: {model_name}")
        except Exception as e:
            print(f"❌ Error loading primary model {model_name}: {e}")
            # Fallback to a working model
            fallback_model = "nateraw/vit-age-classifier"
            print(f"🔄 Trying fallback model: {fallback_model}")
            try:
                self.age_processor = AutoImageProcessor.from_pretrained(fallback_model)
                self.age_model = AutoModelForImageClassification.from_pretrained(fallback_model)
                self.age_model.to(self.device)
                self.age_model.eval()
                self.model_name = fallback_model
                print(f"✅ Successfully loaded fallback model: {fallback_model}")
            except Exception as e2:
                raise RuntimeError(f"Failed to load both primary and fallback models: {e2}")
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using OpenCV Haar Cascade with improved parameters."""
        if image is None or image.size == 0:
            return []
        
        # Convert to grayscale for face detection
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Detect faces with optimized parameters
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50),  # Minimum face size
            maxSize=(500, 500),  # Maximum face size
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        # Handle empty detection results
        if len(faces) == 0:
            return []
        
        # Convert to list of tuples and filter out very small faces
        face_list = []
        for (x, y, w, h) in faces:
            if w >= 50 and h >= 50:  # Ensure minimum quality
                face_list.append((x, y, w, h))
        
        return face_list
    
    def estimate_age(self, face_image: np.ndarray) -> Dict:
        """Estimate age using the Hugging Face model with improved preprocessing."""
        try:
            # Ensure minimum size for better accuracy
            if face_image.shape[0] < 64 or face_image.shape[1] < 64:
                face_image = cv2.resize(face_image, (128, 128), interpolation=cv2.INTER_CUBIC)
            
            # Convert BGR to RGB for PIL
            if len(face_image.shape) == 3:
                face_image_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            else:
                face_image_rgb = cv2.cvtColor(face_image, cv2.COLOR_GRAY2RGB)
            
            # Convert to PIL Image
            pil_image = Image.fromarray(face_image_rgb)
            
            # Process image
            inputs = self.age_processor(pil_image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get predictions
            with torch.no_grad():
                outputs = self.age_model(**inputs)
                logits = outputs.logits
                probabilities = torch.nn.functional.softmax(logits, dim=-1)
            
            # Get predicted class and confidence
            predicted_class_id = logits.argmax().item()
            confidence = probabilities[0][predicted_class_id].item()
            
            # Get the label from model config
            if hasattr(self.age_model.config, 'id2label'):
                predicted_label = self.age_model.config.id2label[predicted_class_id]
            else:
                predicted_label = f"class_{predicted_class_id}"
            
            # Extract numeric age from label
            estimated_age = self._extract_numeric_age(predicted_label)
            
            return {
                'predicted_age_range': predicted_label,
                'estimated_age': estimated_age,
                'confidence': confidence,
                'model_used': self.model_name
            }
            
        except Exception as e:
            print(f"Error in age estimation: {e}")
            return {
                'predicted_age_range': 'Unknown',
                'estimated_age': 30,
                'confidence': 0.0,
                'model_used': self.model_name
            }
    
    def _extract_numeric_age(self, age_label: str) -> int:
        """Extract numeric age from age label with improved parsing."""
        age_label = age_label.lower().strip()
        
        # Handle specific age ranges
        age_mappings = {
            'baby': 2, 'infant': 1, 'newborn': 0, 'toddler': 3,
            'child': 8, 'kid': 8, 'teenager': 16, 'teen': 16,
            'young adult': 25, 'adult': 35, 'middle aged': 45,
            'senior': 65, 'elderly': 75, 'old': 70
        }
        
        # Check for specific keywords
        for keyword, age in age_mappings.items():
            if keyword in age_label:
                return age
        
        # Handle age ranges like "25-35", "30-40"
        if '-' in age_label:
            try:
                import re
                # Extract numbers from ranges
                numbers = re.findall(r'\d+', age_label)
                if len(numbers) >= 2:
                    min_age = int(numbers[0])
                    max_age = int(numbers[1])
                    return (min_age + max_age) // 2
            except (ValueError, IndexError):
                pass
        
        # Extract first number found
        import re
        numbers = re.findall(r'\d+', age_label)
        if numbers:
            age = int(numbers[0])
            return max(0, min(120, age))  # Reasonable bounds
        
        # Default based on common patterns
        if any(word in age_label for word in ['young', 'youth']):
            return 22
        elif any(word in age_label for word in ['middle', 'adult']):
            return 40
        elif any(word in age_label for word in ['old', 'senior', 'elderly']):
            return 65
        
        return 30  # Conservative default
    
    def process_image(self, image_path: str) -> Dict:
        """Process an image for face detection and age estimation."""
        # Load image
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
        else:
            image = image_path
            
        if image is None:
            raise ValueError(f"Could not load image")
        
        # Detect faces
        faces = self.detect_faces(image)
        
        results = {
            'image_shape': image.shape,
            'num_faces': len(faces),
            'faces': [],
            'model_info': {
                'face_detector': 'OpenCV Haar Cascade',
                'age_estimator': self.model_name,
                'device': str(self.device)
            }
        }
        
        # Process each detected face
        for i, (x, y, w, h) in enumerate(faces):
            # Extract face region with padding
            padding = max(5, min(w, h) // 20)
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(image.shape[1], x + w + padding)
            y2 = min(image.shape[0], y + h + padding)
            
            face_image = image[y1:y2, x1:x2]
            
            # Estimate age
            age_info = self.estimate_age(face_image)
            
            face_result = {
                'face_id': i + 1,
                'bounding_box': {'x': x, 'y': y, 'width': w, 'height': h},
                'face_size': {'width': w, 'height': h},
                'age_estimation': age_info
            }
            
            results['faces'].append(face_result)
        
        return results
    
    def draw_results(self, image: np.ndarray, results: Dict) -> np.ndarray:
        """Draw bounding boxes and age labels on image."""
        output_image = image.copy()
        
        for face in results['faces']:
            bbox = face['bounding_box']
            x, y, w, h = bbox['x'], bbox['y'], bbox['width'], bbox['height']
            age_info = face['age_estimation']
            
            # Choose color based on confidence
            confidence = age_info.get('confidence', 0)
            if confidence > 0.7:
                color = (0, 255, 0)  # Green - high confidence
            elif confidence > 0.4:
                color = (0, 255, 255)  # Yellow - medium confidence
            else:
                color = (0, 0, 255)  # Red - low confidence
            
            # Draw bounding box
            cv2.rectangle(output_image, (x, y), (x + w, y + h), color, 2)
            
            # Prepare text
            age_text = f"Age: {age_info['estimated_age']}"
            conf_text = f"Conf: {confidence:.1%}"
            
            # Draw text background
            text_size = cv2.getTextSize(age_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(output_image, (x, y - 40), (x + text_size[0] + 10, y), color, -1)
            
            # Draw text
            cv2.putText(output_image, age_text, (x + 5, y - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(output_image, conf_text, (x + 5, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Draw face ID
            cv2.putText(output_image, f"ID: {face['face_id']}", (x, y + h + 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return output_image


if __name__ == "__main__":
    # Test the enhanced detector
    detector = EnhancedFaceAgeDetector()
    print("Enhanced Face Age Detector initialized successfully!")
    print(f"Using model: {detector.model_name}")
    print(f"Device: {detector.device}")
