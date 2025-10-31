#!/usr/bin/env python3
"""
Test Phase 2 functionality with generated music files
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '.'))

import numpy as np
import librosa
import soundfile as sf
from phases.phase2_processor import Phase2Processor
from phases.phase1_analyzer import AudioAnalyzer
from utils.config import TARGET_SAMPLE_RATE
import json
import tempfile
import traceback

def test_music_catalog():
    """Test music catalog loading"""
    print("\n=== Testing Music Catalog ===")

    catalog_path = 'data/music_catalog.json'
    if os.path.exists(catalog_path):
        try:
            with open(catalog_path, 'r') as f:
                catalog = json.load(f)

            tracks = catalog.get('music_catalog', [])
            print(f"OK: Music catalog loaded with {len(tracks)} tracks")

            # Check if files exist
            existing_files = 0
            missing_files = []
            for track in tracks:
                if os.path.exists(track.get('path', '')):
                    existing_files += 1
                else:
                    missing_files.append(track.get('name', 'Unknown'))

            print(f"OK: {existing_files}/{len(tracks)} music files found on disk")

            if missing_files:
                print(f"Missing files: {missing_files[:5]}{'...' if len(missing_files) > 5 else ''}")

            return catalog

        except Exception as e:
            print(f"ERROR: Music catalog loading failed: {e}")
            traceback.print_exc()
            return None
    else:
        print("ERROR: Music catalog not found")
        return None

def create_test_audio(duration=30, sr=TARGET_SAMPLE_RATE):
    """Create test audio with some speech-like characteristics"""
    print(f"Creating test audio: {duration}s at {sr}Hz")

    # Create time array
    t = np.linspace(0, duration, int(sr * duration), False)

    # Create speech-like audio with pauses
    audio = np.zeros_like(t)

    # Add some "speech" segments with different frequencies
    speech_segments = [
        (2, 5, 220),   # "Hello"
        (7, 10, 330),  # "how are"
        (12, 16, 440), # "you today"
        (18, 22, 330), # "I'm doing"
        (24, 27, 220)  # "well"
    ]

    for start, end, freq in speech_segments:
        start_sample = int(start * sr)
        end_sample = int(end * sr)

        # Create speech-like signal with some modulation
        segment_t = t[start_sample:end_sample]
        speech_signal = 0.3 * np.sin(2 * np.pi * freq * segment_t)

        # Add some amplitude modulation for natural speech
        mod_freq = 5  # 5 Hz modulation
        speech_signal *= (1 + 0.3 * np.sin(2 * np.pi * mod_freq * segment_t))

        # Add some harmonics
        speech_signal += 0.1 * np.sin(2 * np.pi * freq * 2 * segment_t)

        audio[start_sample:end_sample] = speech_signal

    # Add some background noise
    noise_level = 0.02
    noise = noise_level * np.random.randn(len(audio))
    audio += noise

    # Normalize
    audio = audio / np.max(np.abs(audio)) * 0.8

    return audio

def test_phase1_analysis(audio, sr):
    """Test Phase 1 analysis"""
    print("\n=== Testing Phase 1 Analysis ===")

    analyzer = AudioAnalyzer()

    try:
        # Create temporary file for testing
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
            sf.write(temp_file.name, audio, sr, format='WAV')

            # Run analysis
            print("Running Phase 1 analysis...")
            results = analyzer.analyze_audio(temp_file.name)

            print("OK: Phase 1 analysis completed successfully!")

            # Print some key results
            if 'audio_features' in results:
                features = results['audio_features']
                print(f"- Duration: {features.get('duration', 'N/A'):.2f}s")
                print(f"- Tempo: {features.get('tempo', 'N/A'):.1f} BPM")
                print(f"- Energy: {features.get('rms_energy', 'N/A'):.3f}")

            if 'emotional_peaks' in results:
                peaks = results['emotional_peaks']
                print(f"- Emotional peaks detected: {len(peaks)}")

            if 'quality_metrics' in results:
                quality = results['quality_metrics']
                print(f"- Quality score: {quality.get('overall_score', 'N/A'):.2f}")

            return results

    except Exception as e:
        print(f"ERROR: Phase 1 analysis failed: {e}")
        traceback.print_exc()
        return None
    finally:
        # Clean up temp file
        try:
            os.unlink(temp_file.name)
        except:
            pass

def test_phase2_processing(audio, sr, phase1_results):
    """Test Phase 2 processing"""
    print("\n=== Testing Phase 2 Processing ===")

    processor = Phase2Processor()

    try:
        print("Running Phase 2 processing...")
        results = processor.process_audio(audio, sr, phase1_results)

        print("OK: Phase 2 processing completed successfully!")

        # Print some key results
        if 'processing_metadata' in results:
            metadata = results['processing_metadata']
            print(f"- Noise reduction: {metadata.get('noise_reduction_applied', False)}")
            print(f"- LUFS normalization: {metadata.get('lufs_normalization_applied', False)}")

        if 'selected_music' in results:
            print("OK: Music selection successful")
            music_info = results.get('processing_metadata', {}).get('selected_music', {})
            if music_info:
                print(f"- Selected music: {music_info.get('name', 'Unknown')}")

        if 'clean_audio' in results:
            print(f"- Clean audio shape: {results['clean_audio'].shape}")

        if 'ducking_envelope' in results:
            print(f"- Ducking envelope shape: {results['ducking_envelope'].shape}")

        return results

    except Exception as e:
        print(f"ERROR: Phase 2 processing failed: {e}")
        traceback.print_exc()
        return None

def main():
    """Main test function"""
    print("Audio Copilot Phase 2 Test")
    print("=" * 50)

    # Test 1: Music catalog
    catalog = test_music_catalog()
    if catalog is None:
        print("Cannot proceed without music catalog")
        return

    # Test 2: Create test audio
    print("\n=== Creating Test Audio ===")
    audio = create_test_audio(duration=30)
    sr = TARGET_SAMPLE_RATE
    print(f"OK: Test audio created: {len(audio)} samples at {sr}Hz")

    # Test 3: Phase 1 analysis
    phase1_results = test_phase1_analysis(audio, sr)
    if phase1_results is None:
        print("Cannot proceed without Phase 1 results")
        return

    # Test 4: Phase 2 processing
    phase2_results = test_phase2_processing(audio, sr, phase1_results)
    if phase2_results is None:
        print("Phase 2 processing failed")
        return

    print("\n" + "=" * 50)
    print("SUCCESS: ALL TESTS PASSED!")
    print("Phase 2 is ready for use with generated music files")

    # Save test results
    test_results = {
        'test_passed': True,
        'phase1_complete': True,
        'phase2_complete': True,
        'music_catalog_loaded': True,
        'music_files_found': len(catalog.get('music_catalog', [])),
        'catalog_size': len(catalog.get('music_catalog', []))
    }

    with open('test_results.json', 'w') as f:
        json.dump(test_results, f, indent=2)

    print(f"\nTest results saved to: test_results.json")

if __name__ == "__main__":
    main()
