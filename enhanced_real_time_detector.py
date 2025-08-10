import cv2
import numpy as np
from enhanced_face_age_detector import EnhancedFaceAgeDetector
from typing import List, Tuple, Dict, Optional


class FaceTracker:
    """Enhanced face tracker with better stability and smoothing."""
    
    def __init__(self, max_disappeared: int = 20, max_distance: int = 120):
        self.next_id = 0
        self.tracked_faces = {}  # id -> {bbox, age_info, last_seen, stability_count, history}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.min_stability = 5  # Require 5 frames of stability before showing age
        self.history_length = 10  # Keep history for smoothing
    
    def calculate_distance(self, box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
        """Calculate distance between bounding boxes with improved metrics."""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        
        # Center points
        center1 = (x1 + w1//2, y1 + h1//2)
        center2 = (x2 + w2//2, y2 + h2//2)
        
        # Distance between centers
        center_dist = np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
        
        # Size similarity
        size_diff = abs(w1 - w2) + abs(h1 - h2)
        
        # Area similarity
        area1, area2 = w1 * h1, w2 * h2
        area_ratio = min(area1, area2) / max(area1, area2) if max(area1, area2) > 0 else 0
        
        # Combined metric (lower is better)
        return center_dist + size_diff * 0.2 + (1 - area_ratio) * 50
    
    def calculate_overlap(self, box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
        """Calculate IoU overlap between boxes."""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        
        # Intersection coordinates
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)
        
        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0
        
        intersection = (xi2 - xi1) * (yi2 - yi1)
        union = w1 * h1 + w2 * h2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def smooth_bbox(self, face_id: int, new_bbox: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """Smooth bounding box using history for better stability."""
        if face_id not in self.tracked_faces:
            return new_bbox
        
        history = self.tracked_faces[face_id].get('history', [])
        history.append(new_bbox)
        
        # Keep only recent history
        if len(history) > self.history_length:
            history = history[-self.history_length:]
        
        self.tracked_faces[face_id]['history'] = history
        
        # Weighted average with more weight on recent frames
        if len(history) == 1:
            return new_bbox
        
        weights = np.exp(np.linspace(-1, 0, len(history)))  # Exponential weights
        weights = weights / np.sum(weights)
        
        smoothed_x = sum(bbox[0] * w for bbox, w in zip(history, weights))
        smoothed_y = sum(bbox[1] * w for bbox, w in zip(history, weights))
        smoothed_w = sum(bbox[2] * w for bbox, w in zip(history, weights))
        smoothed_h = sum(bbox[3] * w for bbox, w in zip(history, weights))
        
        return (int(smoothed_x), int(smoothed_y), int(smoothed_w), int(smoothed_h))
    
    def update(self, detections: List[Tuple[int, int, int, int]]) -> Dict[int, Tuple[int, int, int, int]]:
        """Update tracked faces with enhanced matching and smoothing."""
        if len(detections) == 0:
            # Mark all faces as disappeared
            to_delete = []
            for face_id in self.tracked_faces:
                self.tracked_faces[face_id]['last_seen'] += 1
                if self.tracked_faces[face_id]['last_seen'] > self.max_disappeared:
                    to_delete.append(face_id)
            
            for face_id in to_delete:
                del self.tracked_faces[face_id]
            
            return {face_id: data['bbox'] for face_id, data in self.tracked_faces.items()}
        
        # Initialize new faces if none exist
        if len(self.tracked_faces) == 0:
            for detection in detections:
                self.tracked_faces[self.next_id] = {
                    'bbox': detection,
                    'age_info': None,
                    'last_seen': 0,
                    'stability_count': 0,
                    'history': [detection]
                }
                self.next_id += 1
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
            
            # Three-pass matching for better accuracy
            used_detections = set()
            used_faces = set()
            
            # Pass 1: High overlap matches (IoU > 0.4)
            for i in range(len(face_ids)):
                for j in range(len(detections)):
                    if i in used_faces or j in used_detections:
                        continue
                    if overlaps[i, j] > 0.4:
                        face_id = face_ids[i]
                        smoothed_bbox = self.smooth_bbox(face_id, detections[j])
                        
                        self.tracked_faces[face_id]['bbox'] = smoothed_bbox
                        self.tracked_faces[face_id]['last_seen'] = 0
                        self.tracked_faces[face_id]['stability_count'] += 1
                        
                        used_faces.add(i)
                        used_detections.add(j)
            
            # Pass 2: Medium overlap matches (IoU > 0.2)
            for i in range(len(face_ids)):
                for j in range(len(detections)):
                    if i in used_faces or j in used_detections:
                        continue
                    if overlaps[i, j] > 0.2 and distances[i, j] < self.max_distance * 0.8:
                        face_id = face_ids[i]
                        smoothed_bbox = self.smooth_bbox(face_id, detections[j])
                        
                        self.tracked_faces[face_id]['bbox'] = smoothed_bbox
                        self.tracked_faces[face_id]['last_seen'] = 0
                        self.tracked_faces[face_id]['stability_count'] += 1
                        
                        used_faces.add(i)
                        used_detections.add(j)
            
            # Pass 3: Distance-based matching for remaining
            for _ in range(min(len(face_ids), len(detections))):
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
                
                face_id = face_ids[best_face_idx]
                smoothed_bbox = self.smooth_bbox(face_id, detections[best_detection_idx])
                
                self.tracked_faces[face_id]['bbox'] = smoothed_bbox
                self.tracked_faces[face_id]['last_seen'] = 0
                self.tracked_faces[face_id]['stability_count'] += 1
                
                used_faces.add(best_face_idx)
                used_detections.add(best_detection_idx)
            
            # Mark unmatched faces as disappeared
            for i, face_id in enumerate(face_ids):
                if i not in used_faces:
                    self.tracked_faces[face_id]['last_seen'] += 1
                    self.tracked_faces[face_id]['stability_count'] = max(0, 
                        self.tracked_faces[face_id]['stability_count'] - 2)
                    if self.tracked_faces[face_id]['last_seen'] > self.max_disappeared:
                        del self.tracked_faces[face_id]
            
            # Add new faces for unmatched detections
            for j, detection in enumerate(detections):
                if j not in used_detections:
                    self.tracked_faces[self.next_id] = {
                        'bbox': detection,
                        'age_info': None,
                        'last_seen': 0,
                        'stability_count': 0,
                        'history': [detection]
                    }
                    self.next_id += 1
        
        return {face_id: data['bbox'] for face_id, data in self.tracked_faces.items()}
    
    def is_face_stable(self, face_id: int) -> bool:
        """Check if face is stable enough for age estimation."""
        if face_id in self.tracked_faces:
            return self.tracked_faces[face_id]['stability_count'] >= self.min_stability
        return False
    
    def get_age_info(self, face_id: int) -> Optional[Dict]:
        """Get cached age information."""
        if face_id in self.tracked_faces:
            return self.tracked_faces[face_id]['age_info']
        return None
    
    def set_age_info(self, face_id: int, age_info: Dict):
        """Set age information for a face."""
        if face_id in self.tracked_faces:
            self.tracked_faces[face_id]['age_info'] = age_info


class EnhancedRealTimeDetector:
    """Enhanced real-time face detection with better model and tracking."""
    
    def __init__(self):
        """Initialize the enhanced real-time detector."""
        self.detector = EnhancedFaceAgeDetector()
        self.cap = None
        self.face_tracker = FaceTracker()
        self.age_estimation_interval = 90  # Estimate age every 90 frames (3 seconds at 30fps)
        self.detection_interval = 2  # Detect faces every 2 frames
        
        print("🚀 Enhanced Real-Time Face Age Detector Initialized")
        print(f"📱 Using model: {self.detector.model_name}")
        print(f"🖥️  Device: {self.detector.device}")
    
    def start_webcam(self, camera_index: int = 0):
        """Start enhanced real-time detection."""
        self.cap = cv2.VideoCapture(camera_index)
        
        if not self.cap.isOpened():
            raise RuntimeError("❌ Could not open camera")
        
        # Set camera properties for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("🎥 Starting Enhanced Real-Time Face Age Detection...")
        print("📋 Controls:")
        print("   'q' - Quit")
        print("   's' - Save current frame")
        print("   'r' - Reset tracking")
        print("🎯 Features: Stable tracking, improved age estimation, confidence scoring")
        
        frame_count = 0
        last_detections = {}
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("❌ Failed to read from camera")
                break
            
            # Detect faces at intervals
            if frame_count % self.detection_interval == 0:
                faces = self.detector.detect_faces(frame)
                last_detections = self.face_tracker.update(faces)
            
            # Draw tracking results
            for face_id, (x, y, w, h) in last_detections.items():
                # Determine colors based on stability and confidence
                is_stable = self.face_tracker.is_face_stable(face_id)
                age_info = self.face_tracker.get_age_info(face_id)
                
                if is_stable and age_info:
                    confidence = age_info.get('confidence', 0)
                    if confidence > 0.7:
                        box_color = (0, 255, 0)  # Green - high confidence
                    elif confidence > 0.4:
                        box_color = (0, 255, 255)  # Yellow - medium confidence
                    else:
                        box_color = (0, 165, 255)  # Orange - low confidence
                else:
                    box_color = (255, 255, 0)  # Cyan - tracking/processing
                
                # Draw enhanced bounding box
                cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 3)
                
                # Add corner markers for better visibility
                corner_length = min(w, h) // 8
                corners = [
                    (x, y), (x + w, y), (x, y + h), (x + w, y + h)
                ]
                for cx, cy in corners:
                    cv2.line(frame, (cx, cy), (cx + corner_length, cy), box_color, 2)
                    cv2.line(frame, (cx, cy), (cx, cy + corner_length), box_color, 2)
                
                # Age estimation for stable faces
                if (frame_count % self.age_estimation_interval == 0 and is_stable):
                    try:
                        face_image = frame[y:y+h, x:x+w]
                        if face_image.size > 0:
                            age_info = self.detector.estimate_age(face_image)
                            self.face_tracker.set_age_info(face_id, age_info)
                    except Exception as e:
                        print(f"⚠️  Age estimation error for face {face_id}: {e}")
                
                # Draw labels
                if age_info and is_stable:
                    age_text = f"Age: {age_info['estimated_age']}"
                    conf_text = f"{age_info['confidence']:.0%}"
                    
                    # Text background
                    text_size = cv2.getTextSize(age_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                    cv2.rectangle(frame, (x, y - 50), (x + text_size[0] + 60, y), box_color, -1)
                    
                    # Text
                    cv2.putText(frame, age_text, (x + 5, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(frame, conf_text, (x + 5, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                elif is_stable:
                    cv2.putText(frame, "Processing...", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)
                else:
                    cv2.putText(frame, "Tracking...", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)
                
                # Face ID
                cv2.putText(frame, f"ID:{face_id}", (x, y + h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)
            
            # Add status overlay
            self._draw_status_overlay(frame, last_detections, frame_count)
            
            frame_count += 1
            
            # Display frame
            cv2.imshow('Enhanced Face Age Detection', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"enhanced_capture_{frame_count}.jpg"
                cv2.imwrite(filename, frame)
                print(f"💾 Frame saved as {filename}")
            elif key == ord('r'):
                self.face_tracker = FaceTracker()
                print("🔄 Tracking reset")
        
        self.cleanup()
    
    def _draw_status_overlay(self, frame, detections, frame_count):
        """Draw status information overlay."""
        height, width = frame.shape[:2]
        
        # Status background
        cv2.rectangle(frame, (10, 10), (300, 100), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (300, 100), (255, 255, 255), 2)
        
        # Status text
        cv2.putText(frame, f"Faces: {len(detections)}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Frame: {frame_count}", (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Model: {self.detector.model_name.split('/')[-1]}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def cleanup(self):
        """Clean up resources."""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("🛑 Enhanced detector stopped")


def main():
    """Main function for enhanced real-time detection."""
    try:
        detector = EnhancedRealTimeDetector()
        detector.start_webcam()
    except KeyboardInterrupt:
        print("\n🛑 Stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()
