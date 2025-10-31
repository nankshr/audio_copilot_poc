#!/usr/bin/env python3
"""
Test script to verify Phase 1 analysis functionality
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from phases.phase1_analyzer import AudioAnalyzer
from utils.file_handling import FileManager
import numpy as np

def test_analysis():
    """Test the complete analysis pipeline"""
    print("Testing Phase 1 Analysis...")

    # Initialize components
    analyzer = AudioAnalyzer()
    file_manager = FileManager()

    # Create a simple test audio signal
    sample_rate = 16000
    duration = 10  # 10 seconds
    t = np.linspace(0, duration, int(sample_rate * duration), False)

    # Generate test signal: 440 Hz sine wave with some harmonics
    frequency = 440
    signal = 0.3 * np.sin(2 * np.pi * frequency * t)
    signal += 0.1 * np.sin(2 * np.pi * frequency * 2 * t)  # Harmonic
    signal += 0.05 * np.sin(2 * np.pi * frequency * 3 * t)  # Another harmonic

    # Add some noise
    noise = 0.02 * np.random.normal(0, 1, len(t))
    test_audio = signal + noise

    # Normalize
    test_audio = test_audio / np.max(np.abs(test_audio))

    print(f"Created test audio: {len(test_audio)} samples, {sample_rate} Hz")

    # Save test audio to file
    import soundfile as sf
    test_file_path = "test_audio.wav"
    sf.write(test_file_path, test_audio, sample_rate)
    print(f"Saved test audio to: {test_file_path}")

    try:
        # Test analysis
        print("Running analysis...")
        results = analyzer.analyze_audio(test_file_path)

        print("Analysis completed successfully!")
        print(f"   - Available keys: {list(results.keys())}")
        print(f"   - Duration: {results.get('duration', 'N/A'):.2f}s")
        print(f"   - Speech segments: {len(results.get('vad_results', {}).get('speech_segments', []))}")
        print(f"   - Emotional peaks: {len(results.get('emotional_peaks', []))}")
        print(f"   - Quality score: {results.get('quality_metrics', {}).get('overall_score', 'N/A'):.2f}/10")

        # Test feature extraction
        features = results['features']
        print(f"   - Dominant frequency: {features.get('dominant_frequency', 0):.1f} Hz")
        print(f"   - Mean RMS: {features.get('rms_mean', 0):.4f}")
        print(f"   - Spectral centroid: {features.get('spectral_centroid_mean', 0):.1f} Hz")
        print(f"   - Tempo: {features.get('tempo', 0):.1f} BPM")

        # Test _safe_format_value method
        print("\nTesting safe formatting...")
        from phases.phase1_ui import Phase1UI

        test_values = [
            features.get('dominant_frequency', 0),
            features.get('rms_mean', 0),
            features.get('spectral_centroid_mean', 0),
            features.get('tempo', 0),
            np.array([440.0]),  # Single element array
            np.array([440.0, 880.0]),  # Multi-element array
            123.45,  # Regular float
            42  # Regular int
        ]

        for i, value in enumerate(test_values):
            try:
                formatted = Phase1UI._safe_format_value(value, "{:.2f}")
                print(f"   Test {i+1}: {type(value).__name__} -> {formatted}")
            except Exception as e:
                print(f"   Test {i+1} failed: {e}")
                return False

        print("\nAll tests passed! Analysis is working correctly.")
        return True

    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_analysis()
    sys.exit(0 if success else 1)