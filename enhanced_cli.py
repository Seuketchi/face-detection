#!/usr/bin/env python3
"""
Enhanced CLI for the face age detection system with better models and interface options.
"""

import os
import sys
import argparse
from enhanced_face_age_detector import EnhancedFaceAgeDetector


def process_single_image(image_path: str, output_dir: str = "output"):
    """Process a single image with enhanced detection."""
    detector = EnhancedFaceAgeDetector()
    
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        print(f"🔍 Processing image: {image_path}")
        results = detector.process_image(image_path)
        
        print(f"\n📊 RESULTS")
        print("=" * 40)
        print(f"Faces detected: {results['num_faces']}")
        
        if results['num_faces'] == 0:
            print("❌ No faces detected in the image")
        else:
            for face in results['faces']:
                print(f"\n👤 Face {face['face_id']}:")
                bbox = face['bounding_box']
                print(f"   📍 Location: ({bbox['x']}, {bbox['y']})")
                print(f"   📏 Size: {bbox['width']}x{bbox['height']} pixels")
                
                age_info = face['age_estimation']
                print(f"   🎂 Estimated Age: {age_info['estimated_age']} years")
                print(f"   📊 Age Range: {age_info['predicted_age_range']}")
                print(f"   🎯 Confidence: {age_info['confidence']:.1%}")
        
        # Save results with visualization
        import cv2
        image = cv2.imread(image_path)
        output_image = detector.draw_results(image, results)
        
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        output_path = os.path.join(output_dir, f"{base_name}_enhanced_detection.jpg")
        cv2.imwrite(output_path, output_image)
        
        print(f"\n💾 Results saved to: {output_path}")
        
        # Model info
        print(f"\n🤖 Model Information:")
        model_info = results['model_info']
        print(f"   Face Detector: {model_info['face_detector']}")
        print(f"   Age Estimator: {model_info['age_estimator']}")
        print(f"   Device: {model_info['device']}")
        
        return results
        
    except Exception as e:
        print(f"❌ Error processing image: {e}")
        return None


def process_directory(input_dir: str, output_dir: str = "output"):
    """Process all images in a directory with enhanced detection."""
    detector = EnhancedFaceAgeDetector()
    
    os.makedirs(output_dir, exist_ok=True)
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    
    processed_count = 0
    total_faces = 0
    
    print(f"🔍 Processing images in directory: {input_dir}")
    
    for filename in os.listdir(input_dir):
        file_ext = os.path.splitext(filename)[1].lower()
        
        if file_ext in image_extensions:
            image_path = os.path.join(input_dir, filename)
            print(f"\n📸 Processing: {filename}")
            
            try:
                results = detector.process_image(image_path)
                
                # Save visualization
                import cv2
                image = cv2.imread(image_path)
                output_image = detector.draw_results(image, results)
                
                base_name = os.path.splitext(filename)[0]
                output_path = os.path.join(output_dir, f"{base_name}_enhanced_detection.jpg")
                cv2.imwrite(output_path, output_image)
                
                processed_count += 1
                total_faces += results['num_faces']
                
                print(f"   ✅ Detected {results['num_faces']} face(s)")
                
            except Exception as e:
                print(f"   ❌ Error processing {filename}: {e}")
    
    print(f"\n📈 SUMMARY")
    print("=" * 30)
    print(f"Images processed: {processed_count}")
    print(f"Total faces detected: {total_faces}")
    if processed_count > 0:
        print(f"Average faces per image: {total_faces/processed_count:.1f}")


def start_real_time():
    """Start enhanced real-time detection."""
    try:
        from enhanced_real_time_detector import EnhancedRealTimeDetector
        detector = EnhancedRealTimeDetector()
        detector.start_webcam()
    except ImportError as e:
        print(f"❌ Error importing enhanced real-time detector: {e}")
        print("Make sure OpenCV is installed: pip install opencv-python")
    except Exception as e:
        print(f"❌ Error starting enhanced real-time detection: {e}")


def start_gradio_app():
    """Start Gradio web interface."""
    try:
        from gradio_app import GradioFaceAgeApp
        app = GradioFaceAgeApp()
        app.launch()
    except ImportError as e:
        print(f"❌ Error importing Gradio app: {e}")
        print("Make sure Gradio is installed: pip install gradio")
    except Exception as e:
        print(f"❌ Error starting Gradio app: {e}")


def main():
    """Enhanced CLI interface."""
    parser = argparse.ArgumentParser(
        description="🎯 Enhanced Face Detection and Age Estimation Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s image.jpg                    # Process single image
  %(prog)s photos/ -o results/          # Process directory
  %(prog)s --real-time                  # Start webcam detection
  %(prog)s --gradio                     # Launch web interface
  %(prog)s --gradio --share             # Launch web interface with sharing
        """
    )
    
    parser.add_argument(
        'input',
        nargs='?',
        help='Input image file or directory path'
    )
    
    parser.add_argument(
        '--output', '-o',
        default='output',
        help='Output directory for results (default: output)'
    )
    
    parser.add_argument(
        '--real-time', '-r',
        action='store_true',
        help='Start enhanced real-time detection using webcam'
    )
    
    parser.add_argument(
        '--gradio', '-g',
        action='store_true',
        help='Launch Gradio web interface'
    )
    
    parser.add_argument(
        '--share',
        action='store_true',
        help='Create shareable Gradio link (use with --gradio)'
    )
    
    parser.add_argument(
        '--port',
        type=int,
        default=7860,
        help='Port for Gradio interface (default: 7860)'
    )
    
    args = parser.parse_args()
    
    # Welcome message
    print("🎯 Enhanced Face Age Detection System")
    print("=" * 50)
    
    if args.gradio:
        print("🌐 Starting Gradio web interface...")
        try:
            from gradio_app import GradioFaceAgeApp
            app = GradioFaceAgeApp()
            launch_params = {
                'server_port': args.port,
                'share': args.share
            }
            app.launch(**launch_params)
        except ImportError:
            print("❌ Gradio not installed. Install with: pip install gradio")
        except Exception as e:
            print(f"❌ Error starting Gradio: {e}")
            
    elif args.real_time:
        print("🎥 Starting enhanced real-time detection...")
        start_real_time()
        
    else:
        if not args.input:
            print("❌ Error: input argument is required when not using --real-time or --gradio")
            parser.print_help()
            sys.exit(1)
        
        if os.path.isfile(args.input):
            # Process single image
            process_single_image(args.input, args.output)
        elif os.path.isdir(args.input):
            # Process directory
            process_directory(args.input, args.output)
        else:
            print(f"❌ Error: {args.input} is not a valid file or directory")
            sys.exit(1)


if __name__ == "__main__":
    main()
