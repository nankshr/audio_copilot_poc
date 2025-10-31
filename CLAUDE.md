# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an AI-Led Creator Studio Audio Post-Production Co-Pilot built with Python and Streamlit. It processes raw audio through 4 phases: analysis, processing, LLM-guided mixing, and export with metadata embedding.

## Architecture

The system follows a multi-phase pipeline architecture:

```
Phase 1: Audio Analysis & Segmentation
  ↓ (metadata, peaks, quality metrics)
Phase 2: Intelligent Processing Pipeline
  ↓ (clean audio, music bed, ducking envelope)
Phase 3: LLM-Guided Mixing & Optimization
  ↓ (broadcast-ready mixed audio)
Phase 4: Export & Metadata Embedding
  ↓ (MP3, M4A, WAV with embedded metadata)
```

### Phase 1: Audio Analysis & Segmentation
- Uses librosa for feature extraction (RMS, spectral centroid, MFCC, pitch)
- OpenAI Whisper (tiny/base) for Voice Activity Detection (VAD)
- Detects emotional peaks using heuristics (RMS + pitch + spectral changes)
- Outputs: analysis metadata JSON, waveform visualizations, quality scores

### Phase 2: Intelligent Processing Pipeline
- Parallel processing with concurrent.futures (4 concurrent tasks)
- Noise reduction via spectral subtraction (noisereduce)
- Reverb reduction, breath/click removal
- Music bed selection from catalog (mood matching)
- Ducking envelope creation for voice-music mixing
- LUFS normalization (pyloudnorm to -16 LUFS)

### Phase 3: LLM-Guided Mixing & Optimization
- Claude API for creative mixing decisions
- LLM analyzes Phase 1/2 data and suggests:
  - Musical emphasis points (swell, filter sweep, reverb boost)
  - Ducking intensity
  - EQ adjustments (low cut, presence peak, high shelf)
  - Compression settings
- Applies effects at detected emotional peaks
- Master compression (3:1 ratio, soft knee)

### Phase 4: Export & Metadata Embedding
- Multi-format encoding: MP3 (libmp3lame 128kbps), M4A (AAC), WAV (24-bit PCM)
- Metadata embedding with mutagen (ID3v2.4 for MP3, MP4 tags for M4A)
- Cover art embedding, custom quality/loudness tags
- HTML report generation
- File integrity verification (SHA256 checksums)

## Key Technologies

- **UI**: Streamlit (multi-tab interface)
- **Audio Processing**: librosa, scipy.signal, ffmpeg-python, pydub, soundfile
- **ML/AI**: OpenAI Whisper (VAD), Anthropic Claude API (mixing decisions)
- **Noise Reduction**: noisereduce (spectral subtraction)
- **Loudness**: pyloudnorm (LUFS normalization)
- **Metadata**: mutagen (ID3/MP4 tags)
- **Visualization**: matplotlib, plotly

## Directory Structure

```
audio_copilot/
├── app.py                           # Main Streamlit entry point
├── requirements.txt                 # Python dependencies
├── phases/
│   ├── phase1_analyzer.py          # Analysis core
│   ├── phase1_ui.py                # Phase 1 Streamlit component
│   ├── phase2_processor.py         # Processing core
│   ├── phase2_music_selector.py    # Music matching
│   ├── phase2_ui.py                # Phase 2 Streamlit component
│   ├── phase3_llm_mixer.py         # LLM integration
│   ├── phase3_audio_effects.py     # Effect algorithms
│   ├── phase3_prompts.py           # LLM prompt templates
│   ├── phase3_ui.py                # Phase 3 Streamlit component
│   ├── phase4_exporter.py          # Export core
│   ├── phase4_metadata_embedder.py # Metadata handling
│   ├── phase4_report_generator.py  # HTML reports
│   └── phase4_ui.py                # Phase 4 Streamlit component
├── utils/
│   ├── audio_utils.py              # Common audio utilities
│   ├── visualization.py            # Plotting & charts
│   ├── file_handling.py            # File I/O
│   └── config.py                   # Constants & configuration
├── data/
│   ├── music_catalog.json          # Music bed metadata
│   └── sample_audio/               # Test files
└── output/                          # Generated files
```

## Development Commands

### Run the application
```bash
streamlit run app.py
```

### Install dependencies
```bash
pip install -r requirements.txt
```

### Set API key (required for Phase 3)
```bash
# Windows
set ANTHROPIC_API_KEY=sk-...

# Linux/Mac
export ANTHROPIC_API_KEY=sk-...
```

## Key Algorithms & Concepts

### Emotional Peak Detection (Phase 1)
Combines three signals:
- RMS energy percentile (40% weight) - loudness
- Pitch rise ratio (30% weight) - tonal emphasis
- Spectral flux (30% weight) - frequency changes

Threshold: intensity_score > 0.65 marks emphasis point

### Spectral Subtraction Noise Reduction (Phase 2)
```
S_clean[f, t] = max(0, S_input[f, t] - α * S_noise[f])
```
- α = 0.5 (conservative), 1.0 (balanced), 1.5 (aggressive)
- Uses first 0.5s as noise profile

### Ducking Envelope (Phase 2)
- Speech intervals: -15dB music reduction (1/5 volume)
- Silence intervals: 0dB (full music volume)
- Gaussian blur (sigma=0.2s) for smooth transitions

### LLM Prompt Strategy (Phase 3)
Structured JSON-only output with:
1. Context layer: Audio characteristics
2. Task layer: Specific mixing instructions
3. Constraint layer: JSON schema
4. Fallback: Heuristic mixing if LLM fails

### LUFS Normalization (Phase 4)
Target: -16 LUFS (broadcast standard)
```
gain_adjustment_db = target_lufs - current_lufs
audio_normalized = audio × 10^(gain_adjustment_db/20)
```
Safety check: Cap gain to prevent clipping (max peak < 0dB)

## Important Implementation Notes

### Phase 1
- Resample to 16kHz mono for speech processing
- Use hop_length=512 for frame-wise analysis
- Calculate RMS using librosa.feature.rms()
- Whisper model: use "tiny" or "base" for VAD (faster than full transcription)

### Phase 2
- Use ThreadPoolExecutor (max_workers=4) for parallel processing
- Noise reduction: Stationary noise profile from first 0.5s
- Breath detection: Bandpass 5-15kHz, find_peaks with height threshold
- Music matching: BPM ±10, prefer instrumental tracks

### Phase 3
- Validate LLM JSON response schema before applying
- Apply smooth transitions (avoid clicks): Use ease-in-out curves
- Master compression: 3:1 ratio, -20dB threshold, 10ms attack, 100ms release
- Always normalize to -16 LUFS after mixing

### Phase 4
- MP3: libmp3lame codec, 44.1kHz, ID3v2.4 tags
- M4A: AAC codec, 44.1kHz, MP4 tags
- WAV: PCM_S24LE codec, 48kHz, INFO chunk metadata
- Cover art: Resize to 3000x3000px, <500KB

## Music Catalog Format (data/music_catalog.json)

```json
{
  "music_catalog": [
    {
      "id": "track_001",
      "name": "Track Name",
      "artist": "Artist Name",
      "path": "/data/music/track.wav",
      "duration": 180,
      "bpm": 95,
      "mood": "Calm|Energetic|Conversational",
      "genre": "Ambient|Electronic|etc",
      "is_instrumental": true,
      "energy_level": 1-10,
      "key": "Cm"
    }
  ]
}
```

## Performance Targets

- Phase 1: 30-60s (feature extraction)
- Phase 2: 30-45s (parallel processing)
- Phase 3: 15-40s (LLM call + effects)
- Phase 4: 20-30s (encoding + metadata)
- **Total: 2-3 minutes** (upload to download)

## Session State Management (Streamlit)

Required session state variables:
- `st.session_state.phase1_metadata` - Analysis results
- `st.session_state.phase1_complete` - Phase 1 gate
- `st.session_state.audio` - Raw audio data
- `st.session_state.clean_audio` - Processed audio (Phase 2)
- `st.session_state.selected_music` - Music bed audio (Phase 2)
- `st.session_state.phase2_metadata` - Processing metadata
- `st.session_state.phase2_complete` - Phase 2 gate
- `st.session_state.mixed_audio` - Final mixed audio (Phase 3)
- `st.session_state.phase3_metadata` - Mixing decisions
- `st.session_state.phase3_complete` - Phase 3 gate
- `st.session_state.export_files` - Output file paths (Phase 4)

Each phase checks previous phase completion before proceeding.

## Quality Assurance

### Validation Checks
- Audio loudness: -16 LUFS ±0.5
- No clipping: max peak < 0dB
- Speech intelligibility maintained
- Metadata properly embedded (verify in media player)
- File sizes within expected ranges

### Testing
- Test with 30-90s audio samples
- Verify emotional peak detection (2-3 peaks expected)
- Check before/after spectrograms show improvement
- Ensure LLM recommendations are valid JSON
- Test all export formats (MP3, M4A, WAV) in multiple players

## Dependencies Installation

```bash
pip install librosa numpy scipy pydub soundfile noisereduce pyloudnorm
pip install ffmpeg-python mutagen pillow
pip install matplotlib plotly streamlit
pip install anthropic openai-whisper
```

Note: FFmpeg binary must be installed separately on the system.
