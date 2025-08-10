import gradio as gr
import cv2
import numpy as np
from PIL import Image
import torch
from enhanced_face_age_detector import EnhancedFaceAgeDetector
import os
import tempfile

class GradioFaceAgeApp:
    """Gradio interface for face age detection."""
    
    def __init__(self):
        """Initialize the Gradio app."""
        print("🚀 Initializing Enhanced Face Age Detection App...")
        self.detector = EnhancedFaceAgeDetector()
        print("✅ App initialized successfully!")
    
    def process_image(self, image):
        """Process uploaded image for face age detection."""
        try:
            if image is None:
                return None, "❌ No image provided"
            
            # Convert PIL image to OpenCV format
            if isinstance(image, Image.Image):
                image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            else:
                image_cv = image
            
            # Process the image
            results = self.detector.process_image(image_cv)
            
            # Draw results on image
            output_image = self.detector.draw_results(image_cv, results)
            
            # Convert back to RGB for display
            output_image_rgb = cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB)
            
            # Create results text
            results_text = self._format_results(results)
            
            return output_image_rgb, results_text
            
        except Exception as e:
            error_msg = f"❌ Error processing image: {str(e)}"
            print(error_msg)
            return None, error_msg
    
    def process_webcam(self, image):
        """Process webcam image for real-time detection."""
        return self.process_image(image)
    
    def _format_results(self, results):
        """Format results for display."""
        output = []
        output.append("🎯 FACE DETECTION & AGE ESTIMATION RESULTS")
        output.append("=" * 50)
        output.append(f"📊 Total faces detected: {results['num_faces']}")
        
        if results['num_faces'] == 0:
            output.append("❌ No faces found in the image")
            output.append("\n💡 Tips for better detection:")
            output.append("   • Use clear, well-lit images")
            output.append("   • Ensure faces are front-facing")
            output.append("   • Face should be at least 50x50 pixels")
        else:
            output.append("")
            for face in results['faces']:
                output.append(f"👤 Face {face['face_id']}:")
                bbox = face['bounding_box']
                output.append(f"   📍 Location: ({bbox['x']}, {bbox['y']})")
                output.append(f"   📏 Size: {bbox['width']}x{bbox['height']} pixels")
                
                age_info = face['age_estimation']
                output.append(f"   🎂 Estimated Age: {age_info['estimated_age']} years")
                output.append(f"   📊 Age Range: {age_info['predicted_age_range']}")
                output.append(f"   🎯 Confidence: {age_info['confidence']:.1%}")
                output.append("")
        
        # Model information
        output.append("🤖 MODEL INFORMATION")
        output.append("-" * 30)
        model_info = results['model_info']
        output.append(f"Face Detector: {model_info['face_detector']}")
        output.append(f"Age Estimator: {model_info['age_estimator']}")
        output.append(f"Device: {model_info['device']}")
        
        return "\n".join(output)
    
    def create_interface(self):
        """Create the Gradio interface."""
        # Custom CSS for better styling
        custom_css = """
        .gradio-container {
            max-width: 1200px !important;
        }
        .output-image {
            max-height: 600px !important;
        }
        .results-text {
            font-family: 'Courier New', monospace;
            background-color: #f5f5f5;
            padding: 15px;
            border-radius: 8px;
            border-left: 4px solid #007bff;
        }
        """
        
        with gr.Blocks(
            title="🎯 Enhanced Face Age Detection", 
            theme=gr.themes.Soft(),
            css=custom_css
        ) as interface:
            
            # Header
            gr.Markdown("""
            # 🎯 Enhanced Face Age Detection
            
            Advanced face detection and age estimation using state-of-the-art AI models.
            Upload an image or use your webcam to detect faces and estimate ages with confidence scores.
            
            **Features:**
            - 🔍 OpenCV Haar Cascade face detection
            - 🧠 Advanced age estimation with Hugging Face transformers
            - 📊 Confidence scoring and detailed results
            - 🎨 Visual bounding boxes with color-coded confidence
            """)
            
            with gr.Tabs():
                # Image Upload Tab
                with gr.TabItem("📷 Upload Image"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            image_input = gr.Image(
                                label="Upload Image",
                                type="pil",
                                height=400
                            )
                            
                            upload_btn = gr.Button(
                                "🔍 Analyze Image", 
                                variant="primary",
                                size="lg"
                            )
                            
                            gr.Markdown("""
                            **Tips for best results:**
                            - Use clear, well-lit photos
                            - Ensure faces are front-facing
                            - Higher resolution images work better
                            """)
                        
                        with gr.Column(scale=1):
                            image_output = gr.Image(
                                label="Results with Age Detection",
                                type="pil",
                                height=400
                            )
                            
                            results_text = gr.Textbox(
                                label="Detailed Results",
                                lines=15,
                                max_lines=20,
                                elem_classes=["results-text"]
                            )
                
                # Webcam Tab
                with gr.TabItem("📹 Live Webcam"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            webcam_input = gr.Image(
                                label="Webcam Feed",
                                source="webcam",
                                type="pil",
                                height=400,
                                streaming=True
                            )
                            
                            gr.Markdown("""
                            **Live Detection:**
                            - Point your camera at faces
                            - Results update automatically
                            - Green boxes = high confidence
                            - Yellow boxes = medium confidence
                            - Red boxes = low confidence
                            """)
                        
                        with gr.Column(scale=1):
                            webcam_output = gr.Image(
                                label="Live Results",
                                type="pil",
                                height=400
                            )
                            
                            webcam_results = gr.Textbox(
                                label="Live Results",
                                lines=15,
                                max_lines=20,
                                elem_classes=["results-text"]
                            )
                
                # Information Tab
                with gr.TabItem("ℹ️ About"):
                    gr.Markdown(f"""
                    ## 🔬 Technical Details
                    
                    ### Face Detection
                    - **Algorithm:** OpenCV Haar Cascade Classifier
                    - **Model:** `haarcascade_frontalface_default.xml`
                    - **Optimized for:** Front-facing faces, real-time performance
                    
                    ### Age Estimation
                    - **Primary Model:** `yuval-alaluf/sgpn-age-estimation`
                    - **Fallback Model:** `nateraw/vit-age-classifier`
                    - **Architecture:** Vision Transformer (ViT) or CNN-based
                    - **Device:** {self.detector.device}
                    - **Current Model:** `{self.detector.model_name}`
                    
                    ### Performance
                    - **Minimum Face Size:** 50x50 pixels
                    - **Confidence Scoring:** 0-100% accuracy estimation
                    - **Real-time Processing:** Optimized for webcam use
                    
                    ### Color Coding
                    - 🟢 **Green:** High confidence (>70%)
                    - 🟡 **Yellow:** Medium confidence (40-70%)
                    - 🔴 **Red:** Low confidence (<40%)
                    
                    ### Tips for Best Results
                    1. **Lighting:** Use even, natural lighting
                    2. **Angle:** Front-facing poses work best
                    3. **Size:** Ensure faces are clearly visible
                    4. **Quality:** Higher resolution images perform better
                    5. **Background:** Avoid cluttered backgrounds when possible
                    """)
            
            # Event handlers
            upload_btn.click(
                fn=self.process_image,
                inputs=[image_input],
                outputs=[image_output, results_text]
            )
            
            # Real-time webcam processing
            webcam_input.change(
                fn=self.process_webcam,
                inputs=[webcam_input],
                outputs=[webcam_output, webcam_results]
            )
            
            # Example images (if any exist)
            if os.path.exists("examples"):
                gr.Examples(
                    examples=[f"examples/{f}" for f in os.listdir("examples") 
                             if f.lower().endswith(('.png', '.jpg', '.jpeg'))],
                    inputs=[image_input],
                    outputs=[image_output, results_text],
                    fn=self.process_image,
                    cache_examples=True
                )
        
        return interface
    
    def launch(self, **kwargs):
        """Launch the Gradio interface."""
        interface = self.create_interface()
        
        # Default launch parameters
        launch_params = {
            'server_name': '0.0.0.0',
            'server_port': 7860,
            'share': False,
            'inbrowser': True,
            'show_error': True
        }
        
        # Update with user-provided parameters
        launch_params.update(kwargs)
        
        print("🌟 Launching Enhanced Face Age Detection App...")
        print(f"🔗 Access the app at: http://localhost:{launch_params['server_port']}")
        
        return interface.launch(**launch_params)


def main():
    """Main function to run the Gradio app."""
    try:
        app = GradioFaceAgeApp()
        app.launch()
    except Exception as e:
        print(f"❌ Error launching app: {e}")
        print("Make sure all dependencies are installed:")
        print("pip install -r requirements.txt")


if __name__ == "__main__":
    main()
