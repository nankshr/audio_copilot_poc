#!/usr/bin/env python3
"""
Test script to verify Phase 2 session state fixes
"""

import sys
from pathlib import Path
import soundfile as sf
import numpy as np

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_session_state_fix():
    """Test that session state handling works correctly in Phase 2"""
    print("Testing Phase 2 Session State Fixes...")

    try:
        # Create test audio file
        sample_rate = 16000
        duration = 8
        t = np.linspace(0, duration, int(sample_rate * duration), False)

        # Create test signal with voice and silence
        signal = np.zeros_like(t)
        voice_mask = (t >= 1) & (t <= 3)
        signal[voice_mask] = 0.3 * np.sin(2 * np.pi * 220 * t[voice_mask])

        # Add noise
        noise = 0.02 * np.random.normal(0, 1, len(t))
        test_audio = signal + noise
        test_audio = test_audio / np.max(np.abs(test_audio))

        # Save test file
        test_file_path = "test_session_fix.wav"
        sf.write(test_file_path, test_audio, sample_rate)

        # Import Phase 2 components
        from phases.phase2_ui import Phase2UI
        from phases.phase1_analyzer import AudioAnalyzer

        # Run Phase 1 analysis
        print("Running Phase 1 analysis...")
        analyzer = AudioAnalyzer()
        phase1_results = analyzer.analyze_audio(test_file_path)

        # Create mock session state
        class MockSessionState:
            def __init__(self):
                self.audio_file_path = test_file_path
                self.phase1_metadata = phase1_results
                self.phase1_complete = True
                # Note: NOT setting sample_rate or audio to test our fixes

        mock_session_state = MockSessionState()

        # Test Phase 2 UI with mock session state
        from unittest.mock import patch
        with patch('streamlit.session_state', mock_session_state):
            phase2_ui = Phase2UI()

            # Test sample rate helper method
            sample_rate = phase2_ui._get_sample_rate()
            print(f"Sample rate detection: {sample_rate} Hz")
            assert sample_rate == 16000, f"Expected 16000, got {sample_rate}"

            # Test that method caches sample rate
            sample_rate2 = phase2_ui._get_sample_rate()
            print(f"Cached sample rate: {sample_rate2} Hz")
            assert sample_rate2 == sample_rate, "Sample rate should be cached"

            # Test Phase 1 data loading
            phase1_data = phase2_ui._load_phase1_data()
            print(f"Phase 1 data loaded: {phase1_data is not None}")
            assert phase1_data is not None, "Should load Phase 1 data"

            # Test music suggestions
            suggestions = phase2_ui.music_selector.get_music_suggestions(phase1_data)
            print(f"Music suggestions generated: {len(suggestions)}")
            assert len(suggestions) > 0, "Should generate music suggestions"

        print("Phase 2 session state fix test PASSED!")
        return True

    except Exception as e:
        print(f"Session state fix test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    finally:
        # Clean up
        import os
        if os.path.exists(test_file_path):
            os.remove(test_file_path)

if __name__ == "__main__":
    success = test_session_state_fix()
    print(f"\nTest result: {'PASSED' if success else 'FAILED'}")
    sys.exit(0 if success else 1)