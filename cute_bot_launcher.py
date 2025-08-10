#!/usr/bin/env python3
"""
Cute Bot Face Detection Launcher
Run different versions of the cute bot face detection system.
"""

import argparse
import sys
import os

def main():
    parser = argparse.ArgumentParser(
        description="🤖 Cute Bot Face Detection System - Your adorable AI companion!",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 cute_bot_launcher.py --simple          # Basic cute bot (silent)
  python3 cute_bot_launcher.py --talking         # Advanced talking bot with voice
  python3 cute_bot_launcher.py --help            # Show this help

Features:
  🎨 Animated cute bot face with emotions
  🗣️ Text-to-speech capabilities (talking mode)
  📸 Selfie functionality 
  💬 Interactive conversations
  ⚡ Dynamic personality system
  🎭 Multiple emotions and reactions
        """
    )
    
    # Mode selection
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--simple", 
        action="store_true",
        help="🎨 Run basic cute bot with animations (no voice)"
    )
    mode_group.add_argument(
        "--talking", 
        action="store_true",
        help="🗣️ Run advanced talking bot with voice capabilities"
    )
    
    # Optional parameters
    parser.add_argument(
        "--camera", 
        type=int, 
        default=0,
        help="📹 Camera index to use (default: 0)"
    )
    
    args = parser.parse_args()
    
    # Print welcome message
    print("=" * 60)
    print("🤖✨ CUTE BOT FACE DETECTION SYSTEM ✨🤖")
    print("=" * 60)
    print("Welcome to your adorable AI companion!")
    print()
    
    try:
        if args.simple:
            print("🎨 Starting Basic Cute Bot Mode...")
            print("📋 Features: Animated reactions, face detection, selfies")
            print()
            
            from cute_bot_detector import InteractiveCuteBotDetector
            detector = InteractiveCuteBotDetector()
            detector.start_interactive_session(args.camera)
            
        elif args.talking:
            print("🗣️ Starting Advanced Talking Bot Mode...")
            print("📋 Features: Voice chat, personality system, enhanced animations")
            print()
            
            # Check if pyttsx3 is available
            try:
                import pyttsx3
                print("✅ Text-to-speech library found! Bot can talk!")
            except ImportError:
                print("⚠️ Text-to-speech library not found.")
                print("💡 Install with: pip install pyttsx3")
                print("🔇 Bot will run in silent mode.")
            print()
            
            from talking_cute_bot import TalkingCuteBotDetector
            detector = TalkingCuteBotDetector()
            detector.start_interactive_session(args.camera)
    
    except KeyboardInterrupt:
        print("\n🛑 Session interrupted by user")
        print("👋 Thanks for playing with the cute bot!")
    
    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("\n💡 Solution:")
        print("   1. Make sure you're in the correct directory")
        print("   2. Install dependencies: pip install -r requirements.txt")
        print("   3. Ensure face_age_detector.py exists")
    
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\n🔧 Troubleshooting:")
        print("   1. Check if your camera is connected and working")
        print("   2. Try a different camera index with --camera 1")
        print("   3. Make sure all dependencies are installed")
    
    finally:
        print("\n🌟 Thanks for using Cute Bot Face Detection!")
        print("✨ Hope you had fun with your AI companion!")


if __name__ == "__main__":
    main()
