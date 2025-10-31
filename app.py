"""
Main Streamlit Application for Audio Copilot

This is the entry point for the Audio Copilot application.
It provides a multi-tab interface for all processing phases.
"""

import streamlit as st
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from utils.config import *
from phases.phase1_ui import Phase1UI
from phases.phase2_ui import Phase2UI

def main():
    """Main entry point for the Audio Copilot application"""

    # Set page configuration
    st.set_page_config(
        page_title="Audio Copilot - AI-Led Creator Studio",
        page_icon="🎵",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Add custom CSS for better styling
    st.markdown("""
    <style>
        .main-header {
            font-size: 2.5rem;
            color: #1f77b4;
            text-align: center;
            margin-bottom: 2rem;
        }
        .phase-status {
            padding: 0.5rem 1rem;
            border-radius: 0.5rem;
            margin: 0.5rem 0;
        }
        .phase-complete {
            background-color: #d4edda;
            color: #155724;
            border: 1px solid #c3e6cb;
        }
        .phase-incomplete {
            background-color: #f8d7da;
            color: #721c24;
            border: 1px solid #f5c6cb;
        }
        .phase-in-progress {
            background-color: #fff3cd;
            color: #856404;
            border: 1px solid #ffeaa7;
        }
        .metric-container {
            background-color: #f8f9fa;
            padding: 1rem;
            border-radius: 0.5rem;
            margin: 1rem 0;
        }
    </style>
    """, unsafe_allow_html=True)

    # Main header
    st.markdown("""
    <div class="main-header">
        🎵 Audio Copilot
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    ### AI-Led Creator Studio Audio Post-Production Co-Pilot

    Audio Copilot processes raw audio through 4 intelligent phases to create broadcast-ready content with automatic music bed selection and metadata embedding.

    ---
    """)

    # Sidebar navigation
    st.sidebar.title("🧭 Navigation")
    st.sidebar.markdown("---")

    # Phase selection
    selected_phase = st.sidebar.radio(
        "Select Phase",
        ["Phase 1: Audio Analysis", "Phase 2: Processing", "Phase 3: Mixing", "Phase 4: Export"],
        index=0
    )

    # Project overview in sidebar
    st.sidebar.markdown("---")
    st.sidebar.header("📊 Project Status")

    # Display phase status (dynamic)
    phase_statuses = {
        "Phase 1": "✅ Complete" if hasattr(st.session_state, 'phase1_complete') and st.session_state.phase1_complete else "⚙️ Ready",
        "Phase 2": "✅ Complete" if hasattr(st.session_state, 'phase2_complete') and st.session_state.phase2_complete else ("⚙️ Ready" if (hasattr(st.session_state, 'phase1_complete') and st.session_state.phase1_complete) else "⏳ Pending"),
        "Phase 3": "✅ Complete" if hasattr(st.session_state, 'phase3_complete') and st.session_state.phase3_complete else ("⚙️ Ready" if (hasattr(st.session_state, 'phase2_complete') and st.session_state.phase2_complete) else "⏳ Pending"),
        "Phase 4": "✅ Complete" if hasattr(st.session_state, 'phase4_complete') and st.session_state.phase4_complete else ("⚙️ Ready" if (hasattr(st.session_state, 'phase3_complete') and st.session_state.phase3_complete) else "⏳ Pending")
    }

    for phase, status in phase_statuses.items():
        st.sidebar.text(f"{phase}: {status}")

    # Performance targets
    st.sidebar.markdown("---")
    st.sidebar.header("🎯 Performance")
    st.sidebar.info("Target: 2-3 minutes total")
    st.sidebar.text("Phase 1: 30-60s")
    st.sidebar.text("Phase 2: 30-45s")
    st.sidebar.text("Phase 3: 15-40s")
    st.sidebar.text("Phase 4: 20-30s")

    # Main content based on selected phase
    if selected_phase == "Phase 1: Audio Analysis":
        st.header("🎵 Phase 1: Audio Analysis & Segmentation")
        st.markdown("---")

        # Phase description
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("""
            **Audio Analysis & Segmentation** is the first phase where your audio is analyzed to extract key features, detect voice activity, identify emotional peaks, and generate quality metrics.

            This phase processes your audio through:
            - **Feature Extraction**: RMS energy, spectral features, MFCC, pitch analysis
            - **Voice Activity Detection**: Identifies speech segments using OpenAI Whisper
            - **Emotional Peak Detection**: Finds significant moments using combined heuristics
            - **Quality Assessment**: Evaluates audio quality and provides recommendations
            """)

        with col2:
            st.metric("Status", "Ready", delta="New")
            st.info("⏱️ Target: 30-60s")
            st.success("✅ Complete functionality")

        st.markdown("---")

        # Run Phase 1 UI
        phase1_ui = Phase1UI()
        phase1_ui.run()

    elif selected_phase == "Phase 2: Processing":
        st.header("⚙️ Phase 2: Intelligent Processing Pipeline")
        st.markdown("---")

        # Phase description
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("""
            **Intelligent Processing Pipeline** applies advanced audio processing to clean and enhance your audio while selecting appropriate music beds.

            This phase processes your audio through:
            - **Noise Reduction**: Spectral subtraction to remove background noise
            - **Speech Detection**: Identifies voice segments for music ducking
            - **Music Selection**: Intelligent matching from catalog based on mood and energy
            - **Ducking Envelope**: Creates smooth volume transitions for voice-music mixing
            - **LUFS Normalization**: Standardizes loudness to broadcast standards
            """)

        with col2:
            if hasattr(st.session_state, 'phase2_complete') and st.session_state.phase2_complete:
                st.metric("Status", "✅ Complete", delta="Done")
                st.success("⏱️ Ready for Phase 3")
            else:
                st.metric("Status", "🔄 Ready", delta="Available")
                st.info("⏱️ Target: 30-45s")

        st.markdown("---")

        # Run Phase 2 UI
        phase2_ui = Phase2UI()
        phase2_ui.render_phase2_tab()

    elif selected_phase == "Phase 3: Mixing":
        st.header("🎛️ Phase 3: LLM-Guided Mixing & Optimization")
        st.markdown("---")

        st.warning("⚠️ Phase 3 is under development and not yet available.")
        st.markdown("""
        **Coming Soon:**
        - Claude API for creative mixing decisions
        - Audio effects at emotional peaks
        - Master compression and EQ adjustments
        - Intelligent ducking and mixing
        """)

    elif selected_phase == "Phase 4: Export":
        st.header("💾 Phase 4: Export & Metadata Embedding")
        st.markdown("---")

        st.warning("⚠️ Phase 4 is under development and not yet available.")
        st.markdown("""
        **Coming Soon:**
        - Multi-format encoding (MP3, M4A, WAV)
        - Metadata embedding with mutagen
        - HTML report generation
        - File integrity verification
        """)

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Audio Copilot - AI-Led Creator Studio Audio Post-Production Co-Pilot</p>
        <p>Built with Python, Streamlit, and modern audio processing libraries</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()