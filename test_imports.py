"""
Test script to verify all imports work correctly
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_imports():
    """Test all module imports"""
    print("Testing imports...")

    try:
        print("[+] Testing utils modules...")
        from utils.config import TARGET_LUFS, EMOTIONAL_PEAK_THRESHOLD
        print(f"  [+] Config loaded: TARGET_LUFS={TARGET_LUFS}")

        from utils.audio_utils import load_audio, calculate_rms
        print("  [+] Audio utilities loaded")

        from utils.file_handling import FileManager
        print("  [+] File handling loaded")

        from utils.visualization import create_waveform_plot
        print("  [+] Visualization loaded")

        print("[+] Testing phases modules...")
        from phases.phase1_analyzer import AudioAnalyzer
        print("  [+] Phase 1 analyzer loaded")

        from phases.phase1_ui import Phase1UI
        print("  [+] Phase 1 UI loaded")

        print("\n[OK] All imports successful!")
        return True

    except Exception as e:
        print(f"\n[ERROR] Import error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_imports()
    if success:
        print("\n[SUCCESS] Ready to run the application!")
    else:
        print("\n[WARNING] Please fix import issues before running the app.")