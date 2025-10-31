#!/usr/bin/env python3
"""
Test the array_to_bytes method
"""

import sys
from pathlib import Path
import numpy as np

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_array_to_bytes():
    """Test the array_to_bytes method in FileManager"""
    print("Testing array_to_bytes method...")

    try:
        from utils.file_handling import FileManager

        # Create test audio data
        sample_rate = 16000
        duration = 2
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        test_audio = 0.3 * np.sin(2 * np.pi * 440 * t)

        # Create FileManager instance
        file_manager = FileManager()

        # Test array_to_bytes method
        print("Converting audio array to bytes...")
        audio_bytes = file_manager.array_to_bytes(test_audio, format='wav', sample_rate=sample_rate)

        # Check if we got valid bytes
        if audio_bytes and len(audio_bytes) > 0:
            print(f"Success! Generated {len(audio_bytes)} bytes of audio data")
            print(f"Type: {type(audio_bytes)}")
            return True
        else:
            print("Error: Generated empty or None bytes")
            return False

    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_array_to_bytes()
    print(f"\nTest result: {'PASSED' if success else 'FAILED'}")
    sys.exit(0 if success else 1)