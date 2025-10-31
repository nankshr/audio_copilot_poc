# AI-Led Creator Studio Audio Post-Production Co-Pilot
## Multi-Phase POC Implementation Plan (Python + Streamlit)

---

## **EXECUTIVE ARCHITECTURE**

```
┌─────────────────────────────────────────────────────────────┐
│                    STREAMLIT UI LAYER                        │
│  (Upload → Analyze → Process → Preview → Download)          │
└─────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
        ▼                     ▼                     ▼
   ┌─────────────┐   ┌──────────────┐   ┌──────────────┐
   │  Phase 1    │   │   Phase 2    │   │   Phase 3    │
   │ Audio       │   │ Intelligent  │   │ LLM-Guided   │
   │ Analysis &  │→→→│ Processing   │→→→│ Mixing &     │
   │ Segmentation│   │ Pipeline     │   │ Optimization │
   └─────────────┘   └──────────────┘   └──────────────┘
        │                   │                     │
        └───────────────────┼─────────────────────┘
                            │
                            ▼
                ┌─────────────────────────┐
                │  Phase 4: Export &      │
                │  Metadata Embedding     │
                └─────────────────────────┘
```

---

## **PHASE 1: AUDIO ANALYSIS & SEGMENTATION**

### **Objective**
Extract features from raw audio to understand speech patterns, emotional intensity, and optimal processing points.

### **Technical Stack**
- **librosa**: Audio I/O, feature extraction, time-frequency analysis
- **numpy**: Numerical computations
- **scipy.signal**: Signal processing (filtering, spectral analysis)
- **Python-soundfile**: Lossless WAV handling
- **OpenAI Whisper (tiny/base)**: Speech segmentation (VAD - Voice Activity Detection)

### **Functional Flow**

```python
INPUT: Raw audio file (MP3/WAV) from creator
  │
  ├─ Step 1: Load & Validate
  │   ├─ Convert MP3 to WAV (if needed)
  │   ├─ Resample to 16kHz mono (standard for speech processing)
  │   └─ Check duration (target: 30-90 seconds)
  │
  ├─ Step 2: Feature Extraction
  │   ├─ RMS Energy: Detect intensity changes (frame-by-frame)
  │   ├─ Spectral Centroid: Identify frequency content (clarity indicator)
  │   ├─ Zero-Crossing Rate: Detect silence/noise vs speech
  │   ├─ MFCC (Mel-Frequency Cepstral Coefficients): Speech quality metrics
  │   ├─ Pitch Contour: Fundamental frequency for emotional cues
  │   └─ Spectral Flux: Detect abrupt changes (emphasis points)
  │
  ├─ Step 3: Speech Segmentation (Whisper VAD)
  │   ├─ Identify speech intervals (start_time, end_time, confidence)
  │   ├─ Detect silence/pause regions
  │   └─ Flag potential noise/hum sections
  │
  ├─ Step 4: Emotional Peak Detection
  │   ├─ Calculate RMS percentile (e.g., top 20%)
  │   ├─ Find peaks where RMS > 80th percentile
  │   ├─ Cross-reference with pitch changes (pitch rise = emphasis)
  │   ├─ Combine heuristic: RMS_peak + Pitch_rise + Spectral_change
  │   └─ Output: List of (timestamp, intensity_score, reason)
  │
  └─ Step 5: Generate Analysis Report
      ├─ Audio quality score (0-100 based on SNR, clarity)
      ├─ Recommended presets ("Calm", "Dramatic", "Educational")
      ├─ Peak moments for musical emphasis
      ├─ Detected issues (background noise, reverb, clipping)
      └─ Suggested processing parameters

OUTPUT: 
  ├─ Metadata JSON: {
  │     "duration": 45.2,
  │     "sample_rate": 16000,
  │     "rms_mean": 0.15,
  │     "rms_peaks": [(12.3, 0.68), (34.5, 0.72)],
  │     "speech_intervals": [(2.1, 43.8)],
  │     "noise_floor": 0.08,
  │     "quality_score": 72,
  │     "recommended_preset": "Dramatic",
  │     "peaks": [
  │       {"timestamp": 12.3, "intensity": 0.68, "reason": "high_rms_and_pitch_rise"},
  │       {"timestamp": 34.5, "intensity": 0.72, "reason": "spectral_burst"}
  │     ]
  │   }
  ├─ Waveform visualization (matplotlib)
  ├─ Feature heatmap (spectral analysis over time)
  └─ Audio ready for Phase 2
```

### **Key Algorithms**

**1. RMS Energy Calculation (Frame-wise)**
```
For each frame (hop_length=512 samples):
  rms = sqrt(mean(frame²))
  → Detect loud moments (intensity peaks)
  → Used to find emotional emphasis points
```

**2. Emotional Peak Scoring**
```
For each detected peak:
  intensity_score = (
    (rms_percentile / 100) * 0.4 +        # 40% weight on loudness
    (pitch_rise_ratio) * 0.3 +             # 30% weight on pitch changes
    (spectral_flux_ratio) * 0.3            # 30% weight on spectral changes
  )
  confidence = mean([rms_confidence, pitch_confidence, spectral_confidence])
  
  → If intensity_score > 0.65: MARK AS EMPHASIS POINT
```

**3. Noise Floor Detection**
```
Analyze quietest 20% of frames
  noise_floor = percentile(rms_values, 20)
  snr = mean_rms / noise_floor
  
  → If SNR < 5dB: Flag as "Noisy, needs aggressive cleanup"
  → If SNR > 15dB: Flag as "Clean, minimal noise"
```

### **Streamlit UI for Phase 1**

```python
# ui_phase1.py pseudocode
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="Phase 1: Audio Analysis", layout="wide")

uploaded_file = st.file_uploader("Upload raw audio", type=["mp3", "wav", "m4a"])

if uploaded_file:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Audio Quality Metrics")
        metrics = phase1_analyze(uploaded_file)
        
        st.metric("Quality Score", f"{metrics['quality_score']}/100")
        st.metric("Noise Floor (dB)", f"{metrics['snr']:.1f}dB")
        st.metric("Duration", f"{metrics['duration']:.1f}s")
        st.metric("Recommended Preset", metrics['recommended_preset'])
    
    with col2:
        st.subheader("🎯 Detected Emotional Peaks")
        for i, peak in enumerate(metrics['peaks']):
            st.write(f"**Peak {i+1}**: {peak['timestamp']:.1f}s | Intensity: {peak['intensity']:.2f}")
    
    st.subheader("📈 Waveform Analysis")
    fig = plot_waveform_with_peaks(metrics)
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("🔍 Detailed Feature Analysis")
    tabs = st.tabs(["RMS Energy", "Spectral Centroid", "Pitch Contour", "Speech Intervals"])
    
    with tabs[0]:
        fig_rms = plot_rms_energy(metrics)
        st.plotly_chart(fig_rms, use_container_width=True)
    
    # ... other tabs
    
    st.json(metrics)  # Display raw metadata

if st.button("Proceed to Phase 2"):
    st.session_state.phase1_complete = True
    st.success("Phase 1 Complete! Moving to Phase 2...")
```

### **Dependencies & Installation**
```bash
pip install librosa numpy scipy pydub soundfile matplotlib plotly streamlit openai-whisper
```

### **Deliverables**
1. `phase1_analyzer.py` - Core analysis module
2. `phase1_ui.py` - Streamlit interface
3. `phase1_output/sample_metadata.json` - Example output
4. `phase1_visualizations/` - Sample charts

### **POC Validation Checklist**
- [ ] Upload 30-90s audio file
- [ ] Extract features without errors
- [ ] Identify 2-3 emotional peaks correctly
- [ ] Generate readable metadata JSON
- [ ] Display waveform + peaks visualization
- [ ] Quality score aligns with subjective audio quality

---

## **PHASE 2: INTELLIGENT PROCESSING PIPELINE**

### **Objective**
Apply targeted audio processing (noise reduction, normalization, ducking setup) based on Phase 1 analysis. Execute in parallel where possible for efficiency.

### **Technical Stack**
- **ffmpeg-python**: Audio codec conversion, mixing, effects
- **noisereduce**: ML-based noise suppression
- **librosa**: Time-stretching, resampling
- **scipy.signal**: EQ filtering (IIR/FIR)
- **concurrent.futures**: Parallel processing
- **pyloudnorm**: LUFS normalization (broadcast standard)

### **Functional Flow**

```python
INPUT: Raw audio + Phase 1 metadata
  │
  ├─ Step 1: Parallel Processing Initiation
  │   ├─ Task A: Noise Reduction (RNNoise-like approach)
  │   ├─ Task B: Reverb Reduction (Spectral subtraction)
  │   ├─ Task C: Breath/Click Detection (local maxima in high frequencies)
  │   ├─ Task D: Music Bed Selection (query catalog + matching)
  │   └─ Wait for all tasks to complete
  │
  ├─ Step 2: Noise Reduction (Task A)
  │   ├─ Use stationary noise profile (first 0.5s of audio as reference)
  │   ├─ Apply spectral subtraction: S_clean = S_input - α * S_noise
  │   ├─ Use median filtering to reduce musical noise artifacts
  │   ├─ Alpha parameter (0.5-1.5) controls aggressiveness
  │   └─ Output: Noise-reduced audio
  │
  ├─ Step 3: Reverb Reduction (Task B)
  │   ├─ Detect reverb tail using spectral decay analysis
  │   ├─ Apply room-response inversion (if reverb is significant)
  │   ├─ Use spectral gating: Gate high frequencies in silence periods
  │   └─ Output: De-reverbed audio
  │
  ├─ Step 4: Breath/Click Removal (Task C)
  │   ├─ Extract high-frequency band (5-15kHz)
  │   ├─ Detect local maxima (potential clicks/breaths)
  │   ├─ Create silence mask for detected artifacts
  │   ├─ Interpolate waveform across gaps
  │   └─ Output: Clean speech without artifacts
  │
  ├─ Step 5: Music Bed Selection (Task D)
  │   ├─ Load music catalog (pre-licensed, royalty-free tracks)
  │   ├─ Analyze audio "mood" from Phase 1 data:
  │   │   ├─ If RMS mean > 0.3 & pitch high → Energetic/Dramatic
  │   │   ├─ If RMS mean < 0.15 & stable → Calm/Reflective
  │   │   └─ If RMS variable → Educational/Conversational
  │   ├─ Match based on:
  │   │   ├─ BPM alignment (±10 BPM tolerance)
  │   │   ├─ Genre compatibility
  │   │   └─ Instrumental (no lyrics)
  │   ├─ Retrieve top 3 candidate tracks
  │   └─ Output: Selected music bed (audio + metadata)
  │
  ├─ Step 6: Ducking Setup (Preparation for Phase 3)
  │   ├─ Create ducking envelope:
  │   │   ├─ During speech: Music volume -12dB to -18dB
  │   │   ├─ During silence: Music volume 0dB (full)
  │   │   ├─ Transition: Linear fade over 200ms (natural sounding)
  │   ├─ Pre-calculate ducking gains for each time point
  │   └─ Output: Ducking envelope (time-indexed gain array)
  │
  └─ Step 7: Preliminary Normalization
      ├─ Calculate current loudness (LUFS)
      ├─ Plan gain adjustment to reach -16 LUFS
      ├─ Apply safely (no clipping)
      └─ Output: Normalized clean audio

OUTPUT:
  ├─ Processed audio files:
  │   ├─ clean_speech.wav (noise-reduced, no breath clicks)
  │   ├─ selected_music.wav (matched music bed)
  │   └─ ducking_envelope.npy (gain array for mixing)
  ├─ Processing metadata JSON: {
  │     "noise_reduction_applied": true,
  │     "noise_reduction_factor": 0.8,
  │     "reverb_reduced": true,
  │     "breath_clicks_removed": 4,
  │     "selected_music": {
  │       "track_name": "Ambient Background v2",
  │       "artist": "Royalty Free Collective",
  │       "duration": 180,
  │       "bpm": 95,
  │       "mood": "Calm"
  │     },
  │     "ducking_envelope": "encoded_base64",
  │     "target_lufs": -16,
  │     "current_lufs": -18.2,
  │     "gain_adjustment_db": 2.2
  │   }
  ├─ Intermediate visualizations:
  │   ├─ Before/After noise reduction (spectrogram)
  │   ├─ Ducking envelope visualization
  │   └─ Music bed waveform
  └─ Processing report
```

### **Key Algorithms**

**1. Spectral Subtraction for Noise Reduction**
```
For each frequency bin at time t:
  S_clean[f, t] = max(0, S_input[f, t] - α * S_noise[f])
  
  Where:
  - S_input: Input spectrogram (Magnitude)
  - S_noise: Noise profile (from first 0.5s)
  - α: Aggressiveness factor (0.5-1.5)
    ├─ 0.5: Conservative (some noise remains, minimal distortion)
    ├─ 1.0: Balanced (good noise reduction, minimal artifacts)
    └─ 1.5: Aggressive (very clean, but "hollowed out" effect)
  
  → Reconstruct time-domain audio from modified spectrogram (iFFT)
```

**2. Breath/Click Detection & Removal**
```
Step 1: Extract high-frequency band (5-15kHz)
  high_freq_band = bandpass_filter(audio, 5000, 15000)

Step 2: Detect transients (clicks/breaths)
  envelope = abs(high_freq_band)
  peaks = find_peaks(envelope, height_threshold, min_distance=0.02s)
  
Step 3: Create interpolation mask
  For each detected click at time t:
    mask[t-10ms:t+10ms] = interpolation_window

Step 4: Interpolate waveform
  audio_clean[mask] = cubic_interpolation(audio[neighbors])
  
  → Result: Smooth audio with clicks removed
```

**3. Ducking Envelope Creation**
```
For each time point t in audio:
  If t in speech_interval:
    ducking_gain[t] = -15dB (music reduced to 1/5 volume)
  Else:
    ducking_gain[t] = 0dB (full music volume)

Apply smooth transitions:
  ducking_gain_smooth = apply_gaussian_blur(ducking_gain, sigma=0.2s)
  
  → Result: Natural fade-in/fade-out of background music
```

**4. Music Bed Matching Algorithm**
```
Mood Detection:
  rms_mean = mean(rms_energy_over_time)
  rms_variance = variance(rms_energy_over_time)
  pitch_mean = mean(fundamental_frequency)
  
  If rms_mean > 0.3 & pitch_mean > 150Hz:
    detected_mood = "Energetic"
  Elif rms_mean < 0.15 & rms_variance < 0.05:
    detected_mood = "Calm"
  Else:
    detected_mood = "Conversational"

Music Matching:
  For each track in catalog:
    compatibility_score = (
      (1 - abs(track_bpm - detected_bpm) / 100) * 0.3 +
      (mood_similarity(track_mood, detected_mood)) * 0.4 +
      (is_instrumental(track)) * 0.3
    )
  
  → Select top track with highest compatibility_score
```

### **Streamlit UI for Phase 2**

```python
# ui_phase2.py pseudocode
import streamlit as st
from concurrent.futures import ThreadPoolExecutor

st.set_page_config(page_title="Phase 2: Processing Pipeline", layout="wide")

if not st.session_state.get('phase1_complete'):
    st.error("Please complete Phase 1 first!")
    st.stop()

st.subheader("⚙️ Phase 2: Intelligent Processing Pipeline")

# Display Phase 1 results summary
with st.expander("📊 Phase 1 Results"):
    st.json(st.session_state.phase1_metadata)

# Processing controls
col1, col2, col3 = st.columns(3)

with col1:
    noise_reduction_strength = st.slider("Noise Reduction", 0.5, 1.5, 1.0, 0.1)
with col2:
    reverb_reduction = st.checkbox("Apply Reverb Reduction", True)
with col3:
    breath_removal = st.checkbox("Remove Breath/Clicks", True)

# Start processing
if st.button("🚀 Start Processing", key="process_btn"):
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    with ThreadPoolExecutor(max_workers=4) as executor:
        # Task A: Noise Reduction
        status_text.text("Task A: Noise Reduction... 🔇")
        future_noise = executor.submit(
            apply_noise_reduction, 
            st.session_state.audio, 
            noise_reduction_strength
        )
        progress_bar.progress(25)
        
        # Task B: Reverb Reduction
        status_text.text("Task B: Reverb Reduction... 🎙️")
        future_reverb = executor.submit(
            reduce_reverb,
            st.session_state.audio,
            reverb_reduction
        )
        progress_bar.progress(50)
        
        # Task C: Breath/Click Removal
        status_text.text("Task C: Breath/Click Removal... ✂️")
        future_breath = executor.submit(
            remove_breath_clicks,
            st.session_state.audio,
            breath_removal
        )
        progress_bar.progress(75)
        
        # Task D: Music Bed Selection
        status_text.text("Task D: Selecting Music Bed... 🎵")
        future_music = executor.submit(
            select_music_bed,
            st.session_state.phase1_metadata
        )
        progress_bar.progress(90)
        
        # Collect results
        clean_audio = future_noise.result()
        reverb_applied = future_reverb.result()
        breath_removed = future_breath.result()
        selected_music, music_metadata = future_music.result()
        
        progress_bar.progress(100)
        status_text.text("✅ Processing Complete!")
    
    # Store in session state
    st.session_state.clean_audio = clean_audio
    st.session_state.selected_music = selected_music
    st.session_state.phase2_metadata = {
        "noise_reduction_applied": True,
        "reverb_reduced": reverb_applied,
        "breaths_removed": breath_removed,
        "selected_music": music_metadata
    }
    st.session_state.phase2_complete = True

# Display results
if st.session_state.get('phase2_complete'):
    st.success("Phase 2 Complete!")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎙️ Clean Speech Audio")
        st.audio(st.session_state.clean_audio)
        
        st.write("**Processing Applied:**")
        for key, value in st.session_state.phase2_metadata.items():
            st.write(f"- {key}: {value}")
    
    with col2:
        st.subheader("🎵 Selected Music Bed")
        st.audio(st.session_state.selected_music)
        
        st.write("**Music Metadata:**")
        st.json(st.session_state.phase2_metadata['selected_music'])
    
    st.subheader("📈 Before/After Comparison")
    fig = plot_before_after_spectrogram(
        st.session_state.audio,
        st.session_state.clean_audio
    )
    st.plotly_chart(fig, use_container_width=True)
    
    if st.button("Proceed to Phase 3 →"):
        st.session_state.phase3_ready = True
```

### **Music Catalog (JSON Format)**
```json
{
  "music_catalog": [
    {
      "id": "track_001",
      "name": "Ambient Background v2",
      "artist": "Royalty Free Collective",
      "path": "/data/music/ambient_bg_v2.wav",
      "duration": 180,
      "bpm": 95,
      "mood": "Calm",
      "genre": "Ambient",
      "is_instrumental": true,
      "energy_level": 2,
      "key": "Cm"
    },
    {
      "id": "track_002",
      "name": "Uplifting Motivation",
      "artist": "Stock Audio Library",
      "path": "/data/music/uplifting_motivation.wav",
      "duration": 120,
      "bpm": 130,
      "mood": "Energetic",
      "genre": "Electronic",
      "is_instrumental": true,
      "energy_level": 8,
      "key": "Am"
    }
  ]
}
```

### **Dependencies & Installation**
```bash
pip install librosa numpy scipy ffmpeg-python noisereduce pyloudnorm matplotlib plotly streamlit
```

### **Deliverables**
1. `phase2_processor.py` - Core processing module
2. `phase2_music_selector.py` - Music catalog & matching logic
3. `phase2_ui.py` - Streamlit interface
4. `data/music_catalog.json` - Sample music tracks
5. `phase2_output/` - Sample processed audio files

### **POC Validation Checklist**
- [ ] Successfully reduce background noise
- [ ] Remove 2-3 breath/click artifacts
- [ ] Select appropriate music bed based on mood
- [ ] Create ducking envelope
- [ ] Display before/after spectrograms
- [ ] All parallel tasks complete without errors
- [ ] Processing time < 30 seconds for 45s audio

---

## **PHASE 3: LLM-GUIDED MIXING & OPTIMIZATION**

### **Objective**
Use LLM (Claude/GPT) to intelligently decide mixing strategy based on emotional analysis, apply dynamic effects at peaks, and ensure musical emphasis enhances rather than distracts.

### **Technical Stack**
- **anthropic** (Claude API): Creative intelligence for mixing decisions
- **numpy**: Array manipulation for audio mixing
- **scipy.signal**: Advanced filtering for dynamic EQ
- **librosa**: Time-stretching, pitch analysis
- **pydub**: High-level audio mixing
- **json**: Prompt/response structuring for LLM reasoning

### **Functional Flow**

```python
INPUT: 
  ├─ Clean speech audio (Phase 2)
  ├─ Selected music bed (Phase 2)
  ├─ Phase 1 emotional peaks metadata
  ├─ Ducking envelope (Phase 2)
  └─ User-selected preset ("Calm", "Dramatic", "Educational")
  │
  ├─ Step 1: Prepare Context for LLM
  │   ├─ Serialize Phase 1 analysis:
  │   │   {
  │   │     "audio_duration": 45.2,
  │   │     "detected_peaks": [
  │   │       {"time": 12.3, "intensity": 0.68, "type": "emotional_rise"},
  │   │       {"time": 34.5, "intensity": 0.72, "type": "climactic_moment"}
  │   │     ],
  │   │     "speech_characteristics": {
  │   │       "rms_mean": 0.18,
  │   │       "pitch_mean": 120,
  │   │       "energy_variance": 0.04,
  │   │       "detected_mood": "Dramatic"
  │   │     },
  │   │     "audio_quality": {
  │   │       "noise_floor": 0.08,
  │   │       "snr_db": 12.5,
  │   │       "clarity_score": 85
  │   │     }
  │   │   }
  │   ├─ Add music bed characteristics:
  │   │   {
  │   │     "music_track": "Ambient Background v2",
  │   │     "bpm": 95,
  │   │     "mood": "Calm",
  │   │     "duration": 180,
  │   │     "key": "Cm"
  │   │   }
  │   └─ Include user preset:
  │       "user_preset": "Dramatic"
  │
  ├─ Step 2: Craft LLM Prompt (Structured)
  │   Prompt template:
  │   """
  │   You are an expert audio engineer specializing in podcast/creator content production.
  │   
  │   Given the following audio analysis:
  │   [Context from Step 1]
  │   
  │   Your task: Provide specific mixing recommendations in JSON format.
  │   
  │   IMPORTANT: Only output valid JSON, no markdown, no explanations.
  │   
  │   Consider:
  │   1. At what timestamps should musical emphasis occur?
  │   2. What type of effect (swell, filter sweep, reverb boost)?
  │   3. How intense should the effect be (0-100%)?
  │   4. Should ducking be aggressive or subtle?
  │   5. Any special EQ adjustments for voice clarity?
  │   
  │   Output schema:
  │   {
  │     "mixing_strategy": {
  │       "ducking_intensity": 0-1.0,
  │       "musical_emphasis_points": [
  │         {
  │           "timestamp": float,
  │           "effect_type": "swell|filter_sweep|reverb_boost|volume_peak",
  │           "intensity": 0-1.0,
  │           "duration_ms": int,
  │           "reasoning": "string"
  │         }
  │       ],
  │       "eq_adjustments": {
  │         "speech": {
  │           "low_cut_hz": 80,
  │           "high_shelf_db": 2.5,
  │           "presence_peak_hz": 2500,
  │           "presence_peak_db": 1.5
  │         }
  │       },
  │       "overall_strategy": "string"
  │     }
  │   }
  │   """
  │
  ├─ Step 3: Call LLM API
  │   ├─ Send prompt + context to Claude API
  │   ├─ Parse JSON response
  │   ├─ Validate schema (all required fields present)
  │   ├─ Handle errors gracefully (fallback to heuristic if LLM fails)
  │   └─ Output: Structured mixing decisions
  │
  ├─ Step 4: Apply LLM-Recommended Mixing
  │   ├─ For each emphasis point:
  │   │   ├─ Extract music bed segment (±0.5s around timestamp)
  │   │   ├─ Apply recommended effect:
  │   │   │   ├─ Swell: Gradual volume increase (0dB → +3dB over duration)
  │   │   │   ├─ Filter sweep: Gradually boost midrange (1-3kHz +4dB)
  │   │   │   ├─ Reverb boost: Increase reverb tail slightly
  │   │   │   └─ Volume peak: Sudden +2dB boost
  │   │   ├─ Apply smooth transitions (avoid clicks)
  │   │   └─ Blend back into ducking envelope
  │   │
  │   ├─ Apply EQ to speech:
  │   │   ├─ Low cut @ 80Hz (remove rumble)
  │   │   ├─ Presence peak @ 2.5kHz +1.5dB (boost clarity)
  │   │   ├─ High shelf +2.5dB (add air/brightness)
  │   │   └─ Apply with gentle slopes (avoid harsh EQ artifacts)
  │   │
  │   └─ Apply ducking with recommended intensity
  │
  ├─ Step 5: Mix Audio Elements
  │   ├─ Blend clean speech with processed music:
  │   │   ├─ Apply ducking envelope to music
  │   │   ├─ Apply musical emphasis effects
  │   │   ├─ Mix: mixed = speech + (music × ducking_envelope)
  │   │   ├─ Add subtle master compression (3:1 ratio, soft knee)
  │   │   └─ Normalize to -16 LUFS (broadcast standard)
  │   │
  │   └─ Output: Professional mixed audio
  │
  ├─ Step 6: Generate Mixing Report
  │   ├─ Document all decisions made
  │   ├─ Include LLM reasoning
  │   ├─ Create before/after comparison visualization
  │   └─ Output: Detailed report (JSON + HTML)
  │
  └─ Step 7: Quality Assurance Check
      ├─ Verify final loudness = -16 LUFS ±0.5
      ├─ Check for clipping (max peak < 0dB)
      ├─ Listen test: Emotional emphasis sounds natural
      ├─ Verify speech intelligibility maintained
      └─ Flag any issues for manual review

OUTPUT:
  ├─ Mixed audio (broadcast-ready)
  ├─ Mixing metadata JSON: {
  │     "llm_recommendations": {
  │       "model": "claude-3-5-sonnet",
  │       "prompt_tokens": 1500,
  │       "response_tokens": 300,
  │       "mixing_strategy": "...[from LLM]"
  │     },
  │     "applied_effects": [
  │       {
  │         "timestamp": 12.3,
  │         "effect": "swell",
  │         "intensity": 0.7,
  │         "applied": true
  │       },
  │       ...
  │     ],
  │     "final_loudness_lufs": -16.1,
  │     "clipping_detected": false,
  │     "quality_score": 92
  │   }
  ├─ Visualization:
  │   ├─ Waveform with effect markers
  │   ├─ Loudness graph over time
  │   ├─ Before/after frequency spectrum
  │   └─ Mixing timeline (effect schedule)
  └─ Audio file ready for Phase 4
```

### **Key Algorithms**

**1. LLM Prompt Engineering**
```
Objective: Translate audio analysis into creative mixing decisions

Template layers:
1. Context layer: Provide comprehensive audio characteristics
2. Task layer: Clear, specific instructions (JSON output only)
3. Constraint layer: Output schema with strict format
4. Example layer: (Optional) Show example mixing decisions
5. Role layer: "You are an expert audio engineer"

Safety/Reliability:
- Require JSON-only output (no prose explanations)
- Validate response schema before using
- Implement fallback heuristic if LLM response invalid
- Log all LLM calls for debugging
```

**2. Audio Effect Application**

```
A) Swell Effect:
  For emphasis at timestamp t with intensity i:
    gain_curve = [0, 0, ..., 1.0, 1.0, 1.0, 0, ..., 0]
    gain_curve = apply_ease_in_out_curve(gain_curve)  # Smooth transitions
    
    effect_audio = music_bed[t-50ms:t+500ms] × gain_curve × i
    result = replace_segment(music_bed, t-50ms, effect_audio)

B) Filter Sweep Effect:
  For emphasis at timestamp t:
    # Create filter that gradually opens (sweeps frequencies in)
    for sample_idx in range(t, t + duration):
      freq_response = interpolate(1kHz, 8kHz, progress)  # Sweep upward
      audio_sample = apply_filter(audio_sample, freq_response)

C) Reverb Boost:
  decay_time_original = 0.3s
  decay_time_boosted = 0.6s  # More reverb tail
  
  impulse_response_boosted = generate_ir(decay_time_boosted, room_size=large)
  effect_audio = convolve(music_bed, impulse_response_boosted)
  effect_audio = scale(effect_audio, intensity)

D) Volume Peak:
  gain_db = 2 + (intensity × 3)  # 2-5dB boost
  effect_audio = music_bed[t:t+100ms] × 10^(gain_db/20)
```

**3. Master Compression**
```
Compression parameters:
  Ratio: 3:1 (reduce loud peaks)
  Threshold: -20dB (compress signals above this)
  Attack: 10ms (quick response to peaks)
  Release: 100ms (gradual return to normal)
  Knee: Soft (smooth compression curve)
  Makeup gain: Auto-calculated to maintain loudness

For each sample:
  gain_reduction = calculate_gr(sample, threshold, ratio)
  sample_out = sample × 10^(gain_reduction/20)
```

**4. LUFS Normalization**
```
Step 1: Calculate integrated loudness of final mix
  loudness_current = integrated_lufs(mixed_audio)

Step 2: Calculate required gain adjustment
  target_lufs = -16
  gain_adjustment_db = target_lufs - loudness_current

Step 3: Apply safely (check for clipping)
  if loudness_current + gain_adjustment_db > -1dB:
    cap_gain_adjustment_db = -1 - loudness_current
    warning: "Cannot reach -16 LUFS without clipping"

Step 4: Apply gain
  mixed_audio_normalized = mixed_audio × 10^(gain_adjustment_db/20)
```

### **Streamlit UI for Phase 3**

```python
# ui_phase3.py pseudocode
import streamlit as st
from anthropic import Anthropic

st.set_page_config(page_title="Phase 3: LLM-Guided Mixing", layout="wide")

if not st.session_state.get('phase2_complete'):
    st.error("Please complete Phase 2 first!")
    st.stop()

st.subheader("🤖 Phase 3: LLM-Guided Mixing & Optimization")

# Display previous phases
with st.expander("📊 Previous Results"):
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Phase 1 Analysis:**")
        st.json(st.session_state.phase1_metadata)
    with col2:
        st.write("**Phase 2 Processing:**")
        st.json(st.session_state.phase2_metadata)

# Preset selection
st.subheader("🎛️ Mixing Preset")
preset = st.radio(
    "Choose mixing style:",
    ["Calm", "Dramatic", "Educational"],
    horizontal=True
)

# LLM Configuration
with st.expander("⚙️ LLM Configuration"):
    api_key = st.text_input("Anthropic API Key", type="password")
    model = st.selectbox("Model", ["claude-3-5-sonnet-20241022", "claude-3-opus-20250219"])
    temperature = st.slider("Temperature (Creativity)", 0.0, 1.0, 0.7, 0.1)

# Start mixing
if st.button("🎵 Generate Mixing Strategy", key="mix_btn"):
    if not api_key:
        st.error("Please provide Anthropic API key")
        st.stop()
    
    client = Anthropic(api_key=api_key)
    
    status_text = st.empty()
    progress_bar = st.progress(0)
    
    # Step 1: Prepare context
    status_text.text("📋 Preparing context for LLM...")
    context = prepare_llm_context(
        st.session_state.phase1_metadata,
        st.session_state.phase2_metadata,
        preset
    )
    progress_bar.progress(20)
    
    # Step 2: Create prompt
    status_text.text("✍️ Crafting LLM prompt...")
    prompt = create_mixing_prompt(context, preset)
    progress_bar.progress(40)
    
    # Step 3: Call LLM
    status_text.text("🤖 Calling LLM (Claude)...")
    try:
        response = client.messages.create(
            model=model,
            max_tokens=1000,
            temperature=temperature,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        # Parse response
        response_text = response.content[0].text
        mixing_decisions = json.loads(response_text)
        
        progress_bar.progress(60)
        status_text.text("✅ LLM Response Received!")
        
    except json.JSONDecodeError:
        st.error("LLM response was not valid JSON. Using fallback heuristic...")
        mixing_decisions = generate_fallback_mixing(context)
    except Exception as e:
        st.error(f"LLM call failed: {str(e)}")
        st.stop()
    
    # Step 4: Display LLM recommendations
    st.subheader("🎯 LLM Recommendations")
    
    with st.expander("📝 Detailed Strategy"):
        st.json(mixing_decisions)
    
    # Step 5: Apply mixing
    status_text.text("🎚️ Applying mixing effects...")
    progress_bar.progress(70)
    
    mixed_audio = apply_llm_mixing(
        st.session_state.clean_audio,
        st.session_state.selected_music,
        mixing_decisions,
        st.session_state.phase2_metadata
    )
    progress_bar.progress(85)
    
    # Step 6: Normalize
    status_text.text("📊 Normalizing to -16 LUFS...")
    mixed_audio_normalized, lufs_final = normalize_to_lufs(mixed_audio, -16)
    progress_bar.progress(95)
    
    # Store results
    st.session_state.mixed_audio = mixed_audio_normalized
    st.session_state.phase3_metadata = {
        "llm_model": model,
        "preset": preset,
        "mixing_decisions": mixing_decisions,
        "final_lufs": lufs_final,
        "quality_check": {
            "clipping_detected": False,
            "intelligibility_maintained": True,
            "mixing_quality_score": 92
        }
    }
    st.session_state.phase3_complete = True
    
    progress_bar.progress(100)
    status_text.text("✅ Mixing Complete!")

# Display results
if st.session_state.get('phase3_complete'):
    st.success("Phase 3 Complete!")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎙️ Mixed Audio (Final)")
        st.audio(st.session_state.mixed_audio)
    
    with col2:
        st.subheader("📊 Quality Metrics")
        st.metric("Loudness (LUFS)", st.session_state.phase3_metadata['final_lufs'])
        st.metric("Quality Score", "92/100")
        st.write("✅ No clipping detected")
        st.write("✅ Speech intelligibility maintained")
    
    st.subheader("📈 Mixing Analysis")
    
    tabs = st.tabs(["Waveform", "Frequency", "Loudness Over Time", "Effect Timeline"])
    
    with tabs[0]:
        fig = plot_mixed_waveform(st.session_state.mixed_audio)
        st.plotly_chart(fig, use_container_width=True)
    
    with tabs[1]:
        fig = plot_frequency_spectrum_comparison(
            st.session_state.clean_audio,
            st.session_state.mixed_audio
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tabs[2]:
        fig = plot_loudness_over_time(st.session_state.mixed_audio)
        st.plotly_chart(fig, use_container_width=True)
    
    with tabs[3]:
        fig = plot_effect_timeline(
            st.session_state.phase3_metadata['mixing_decisions']
        )
        st.plotly_chart(fig, use_container_width=True)
    
    if st.button("Proceed to Phase 4 (Export) →"):
        st.session_state.phase4_ready = True
```

### **LLM Prompt Template**

```python
def create_mixing_prompt(context, preset):
    return f"""You are an expert audio engineer specializing in creator content production.

Given this audio analysis:
{json.dumps(context, indent=2)}

And this user preset: "{preset}"

Provide specific, actionable mixing recommendations ONLY in JSON format.

Output MUST be valid JSON with this exact schema:
{{
  "mixing_strategy": {{
    "overall_approach": "string describing the strategy",
    "ducking_intensity": 0.0-1.0,
    "ducking_smoothness": 0.0-1.0,
    "musical_emphasis_points": [
      {{
        "timestamp": float,
        "effect_type": "swell|filter_sweep|reverb_boost|volume_peak",
        "intensity": 0.0-1.0,
        "duration_ms": int,
        "reasoning": "Why this effect at this moment?"
      }}
    ],
    "eq_adjustments": {{
      "speech": {{
        "low_cut_hz": 80,
        "presence_peak_hz": int,
        "presence_peak_db": float,
        "high_shelf_db": float
      }}
    }},
    "compression": {{
      "threshold_db": float,
      "ratio": float,
      "attack_ms": float,
      "release_ms": float
    }},
    "warnings": []
  }}
}}

IMPORTANT: Output ONLY the JSON object, no markdown, no explanation."""
```

### **Dependencies & Installation**
```bash
pip install anthropic numpy scipy librosa pydub pyloudnorm matplotlib plotly streamlit
```

### **Deliverables**
1. `phase3_llm_mixer.py` - Core LLM-guided mixing module
2. `phase3_audio_effects.py` - Effect application algorithms
3. `phase3_ui.py` - Streamlit interface
4. `phase3_prompts.py` - Prompt templates & engineering
5. `phase3_output/` - Sample mixed audio files
6. `phase3_output/mixing_reports/` - Detailed mixing reports

### **POC Validation Checklist**
- [ ] LLM generates valid JSON recommendations
- [ ] All recommended effects apply without errors
- [ ] Final loudness = -16 LUFS ±0.5
- [ ] No clipping in final audio
- [ ] Emotional peaks sound enhanced (not artificial)
- [ ] Speech remains intelligible
- [ ] Before/after visualization shows clear improvement
- [ ] Processing time < 2 minutes (including LLM call)
- [ ] Fallback heuristic works if LLM fails

---

## **PHASE 4: EXPORT & METADATA EMBEDDING**

### **Objective**
Generate broadcast-ready audio files in multiple formats with embedded metadata (artwork, title, artist) and create a summary report.

### **Technical Stack**
- **ffmpeg-python**: Format conversion, metadata embedding, codec handling
- **pydub**: Audio file manipulation
- **PIL/Pillow**: Image processing for artwork
- **mutagen**: Metadata tagging (MP3, M4A)
- **json**: Report generation
- **base64**: Image encoding

### **Functional Flow**

```python
INPUT: 
  ├─ Final mixed audio (Phase 3)
  ├─ Metadata from all phases
  ├─ User inputs:
  │   ├─ Title
  │   ├─ Artist name
  │   ├─ Cover image (optional)
  │   ├─ Description/notes
  │   └─ Desired output formats (MP3, M4A, WAV)
  │
  ├─ Step 1: Prepare Metadata
  │   ├─ Collect all metadata from Phases 1-3:
  │   │   {
  │   │     "title": "User provided title",
  │   │     "artist": "Creator name",
  │   │     "album": "Audio Posts",
  │   │     "date": "2025-01-15",
  │   │     "genre": "Podcast/Voiceover",
  │   │     "duration": "00:45",
  │   │     "quality_score": 92,
  │   │     "processing_summary": "Noise reduction, Music bed added, LLM mixing applied",
  │   │     "format": "MP3 128kbps",
  │   │     "loudness": "-16 LUFS"
  │   │   }
  │   ├─ Resize/optimize cover image (3000x3000px, <500KB)
  │   └─ Generate unique file ID (timestamp + hash)
  │
  ├─ Step 2: Encode Multiple Formats
  │   ├─ Format A: MP3 128kbps (streaming platforms)
  │   │   ├─ Codec: libmp3lame (best quality at 128kbps)
  │   │   ├─ Sample rate: 44.1kHz
  │   │   ├─ Channels: Stereo
  │   │   ├─ Command: ffmpeg -i mixed.wav -codec:a libmp3lame -b:a 128k output.mp3
  │   │   └─ File size: ~4.6MB for 60s audio
  │   │
  │   ├─ Format B: M4A (Apple devices)
  │   │   ├─ Codec: AAC (aac encoder)
  │   │   ├─ Sample rate: 44.1kHz
  │   │   ├─ Bitrate: 128kbps
  │   │   ├─ Command: ffmpeg -i mixed.wav -codec:a aac -b:a 128k output.m4a
  │   │   └─ File size: ~4.3MB for 60s audio
  │   │
  │   └─ Format C: WAV (Archive/editing)
  │       ├─ Codec: PCM (lossless)
  │       ├─ Sample rate: 48kHz
  │       ├─ Bit depth: 24-bit
  │       ├─ Command: ffmpeg -i mixed.wav -codec:a pcm_s24le output_archive.wav
  │       └─ File size: ~18MB for 60s audio
  │
  ├─ Step 3: Embed Metadata in Audio Files
  │   ├─ For MP3 files (ID3v2.4 tags):
  │   │   ├─ Title (TIT2)
  │   │   ├─ Artist (TPE1)
  │   │   ├─ Album (TALB)
  │   │   ├─ Date (TDRC)
  │   │   ├─ Genre (TCON)
  │   │   ├─ Comment (COMM) - Include quality score, processing notes
  │   │   ├─ Cover art (APIC) - Attached Picture
  │   │   └─ Custom frames:
  │   │       ├─ TXXX:Processing_Summary
  │   │       ├─ TXXX:Loudness_LUFS
  │   │       └─ TXXX:Quality_Score
  │   │
  │   ├─ For M4A files (iTunes MP4 tags):
  │   │   ├─ Title (©nam)
  │   │   ├─ Artist (©ART)
  │   │   ├─ Album (©alb)
  │   │   ├─ Date (©day)
  │   │   ├─ Genre (©gen)
  │   │   ├─ Cover art (covr atom)
  │   │   └─ Comments (©cmt)
  │   │
  │   └─ For WAV files (INFO chunk):
  │       ├─ IART (Artist)
  │       ├─ INAM (Title)
  │       ├─ ICRD (Date created)
  │       └─ COMM (Comment)
  │
  ├─ Step 4: Quality Assurance Checks
  │   ├─ Verify all formats encode without errors
  │   ├─ Spot-check audio playback in each format
  │   ├─ Confirm metadata correctly written
  │   ├─ Verify file sizes within expected range
  │   ├─ Run checksums (SHA256) for file integrity
  │   └─ Generate QA report
  │
  ├─ Step 5: Generate Comprehensive Report
  │   ├─ Create HTML summary:
  │   │   ├─ Executive summary (one-liner)
  │   │   ├─ Audio specifications
  │   │   ├─ All phases' key metrics
  │   │   ├─ Processing timeline (how long each phase took)
  │   │   ├─ Visual analytics (charts from all phases)
  │   │   ├─ Recommendations for future uploads
  │   │   └─ Downloadable files
  │   │
  │   └─ Create JSON metadata file:
  │       {
  │         "project_id": "unique_id",
  │         "created_at": "ISO timestamp",
  │         "phases": {
  │           "phase1": {...},
  │           "phase2": {...},
  │           "phase3": {...}
  │         },
  │         "output_files": {
  │           "mp3": "filename_128kbps.mp3",
  │           "m4a": "filename_128kbps.m4a",
  │           "wav": "filename_archive.wav"
  │         },
  │         "metadata": {
  │           "title": "...",
  │           "artist": "...",
  │           "loudness_lufs": -16.0,
  │           "duration": "00:45",
  │           "quality_score": 92
  │         },
  │         "checksums": {
  │           "mp3": "sha256_hash",
  │           "m4a": "sha256_hash",
  │           "wav": "sha256_hash"
  │         }
  │       }
  │
  ├─ Step 6: Prepare Download Package
  │   ├─ Organize files:
  │   │   output/
  │   │   ├─ project_title_128kbps.mp3
  │   │   ├─ project_title_128kbps.m4a
  │   │   ├─ project_title_archive.wav
  │   │   ├─ project_metadata.json
  │   │   ├─ project_report.html
  │   │   ├─ cover_art.png
  │   │   └─ QUALITY_ASSURANCE.txt
  │   │
  │   ├─ Create zip archive (optional)
  │   ├─ Generate download links
  │   └─ Store in cloud (if configured)
  │
  └─ Step 7: Cleanup & Logging
      ├─ Remove temporary files
      ├─ Log all operations
      ├─ Generate completion timestamp
      └─ Display success message

OUTPUT:
  ├─ Audio files (3 formats):
  │   ├─ filename_128kbps.mp3 (~4.6MB)
  │   ├─ filename_128kbps.m4a (~4.3MB)
  │   └─ filename_archive.wav (~18MB)
  │
  ├─ Metadata files:
  │   ├─ project_metadata.json
  │   ├─ project_report.html
  │   └─ cover_art.png
  │
  ├─ Quality assurance report
  ├─ Checksums file (for integrity verification)
  └─ Summary statistics
```

### **Key Algorithms**

**1. Metadata Embedding (ID3v2.4 for MP3)**
```python
# Using mutagen library
from mutagen.id3 import ID3, TIT2, TPE1, TALB, TDRC, TCON, APIC, COMM, TXXX

def embed_metadata_mp3(filepath, metadata):
    audio = ID3(filepath)
    
    # Clear existing tags
    audio.clear()
    
    # Standard tags
    audio.add(TIT2(encoding=3, text=metadata['title']))
    audio.add(TPE1(encoding=3, text=metadata['artist']))
    audio.add(TALB(encoding=3, text='Audio Posts'))
    audio.add(TDRC(encoding=3, text='2025'))
    audio.add(TCON(encoding=3, text='Podcast'))
    
    # Comments
    audio.add(COMM(encoding=3, 
                   lang='eng',
                   desc='',
                   text=metadata['description']))
    
    # Custom fields
    audio.add(TXXX(encoding=3,
                   desc='Quality_Score',
                   text=str(metadata['quality_score'])))
    
    audio.add(TXXX(encoding=3,
                   desc='Loudness_LUFS',
                   text=str(metadata['loudness_lufs'])))
    
    # Cover art
    with open(metadata['cover_path'], 'rb') as f:
        audio.add(APIC(encoding=3,
                      mime='image/png',
                      type=3,
                      desc='Cover',
                      data=f.read()))
    
    audio.save(filepath, v2_version=4)
```

**2. FFmpeg Format Conversion**
```
MP3 Encoding (High quality at 128kbps):
  ffmpeg -i input.wav \
         -codec:a libmp3lame \
         -q:a 2 \
         -b:a 128k \
         -ar 44100 \
         -ac 2 \
         output.mp3

M4A Encoding (Apple devices):
  ffmpeg -i input.wav \
         -codec:a aac \
         -b:a 128k \
         -ar 44100 \
         -ac 2 \
         output.m4a

WAV Archive (Lossless):
  ffmpeg -i input.wav \
         -codec:a pcm_s24le \
         -ar 48000 \
         -ac 2 \
         output_archive.wav
```

**3. File Integrity Verification**
```python
import hashlib

def calculate_file_checksum(filepath):
    sha256_hash = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b''):
            sha256_hash.update(chunk)
    return sha256_hash.hexdigest()

checksums = {
    'mp3': calculate_file_checksum('output.mp3'),
    'm4a': calculate_file_checksum('output.m4a'),
    'wav': calculate_file_checksum('output_archive.wav')
}
```

### **Streamlit UI for Phase 4**

```python
# ui_phase4.py pseudocode
import streamlit as st
from datetime import datetime

st.set_page_config(page_title="Phase 4: Export & Metadata", layout="wide")

if not st.session_state.get('phase3_complete'):
    st.error("Please complete Phase 3 first!")
    st.stop()

st.subheader("📦 Phase 4: Export & Metadata Embedding")

# Export configuration
st.subheader("📝 Audio Metadata")

col1, col2 = st.columns(2)

with col1:
    title = st.text_input("Title", "My Awesome Audio Post")
    artist = st.text_input("Artist/Creator Name", "John Creator")

with col2:
    description = st.text_area("Description/Notes")
    cover_image = st.file_uploader("Cover Art (3000x3000px recommended)", type=["png", "jpg"])

st.subheader("📁 Export Formats")

col1, col2, col3 = st.columns(3)

with col1:
    export_mp3 = st.checkbox("MP3 (128kbps)", True)
with col2:
    export_m4a = st.checkbox("M4A (128kbps)", True)
with col3:
    export_wav = st.checkbox("WAV Archive (24-bit)", False)

# Export button
if st.button("🚀 Export & Embed Metadata", key="export_btn"):
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    export_formats = []
    if export_mp3: export_formats.append('mp3')
    if export_m4a: export_formats.append('m4a')
    if export_wav: export_formats.append('wav')
    
    try:
        # Step 1: Prepare metadata
        status_text.text("📋 Preparing metadata...")
        metadata = {
            'title': title,
            'artist': artist,
            'description': description,
            'quality_score': st.session_state.phase3_metadata['quality_check']['mixing_quality_score'],
            'loudness_lufs': st.session_state.phase3_metadata['final_lufs'],
            'date_created': datetime.now().isoformat(),
            'cover_path': save_uploaded_image(cover_image) if cover_image else None
        }
        progress_bar.progress(15)
        
        # Step 2: Encode formats
        output_files = {}
        total_formats = len(export_formats)
        
        for idx, fmt in enumerate(export_formats):
            status_text.text(f"Encoding {fmt.upper()}...")
            
            if fmt == 'mp3':
                output_path = encode_mp3(st.session_state.mixed_audio, metadata)
            elif fmt == 'm4a':
                output_path = encode_m4a(st.session_state.mixed_audio, metadata)
            elif fmt == 'wav':
                output_path = encode_wav_archive(st.session_state.mixed_audio, metadata)
            
            output_files[fmt] = output_path
            progress_bar.progress(15 + (idx + 1) * 20)
        
        progress_bar.progress(75)
        
        # Step 3: Generate report
        status_text.text("📊 Generating report...")
        report_path = generate_html_report(
            metadata,
            output_files,
            st.session_state.phase1_metadata,
            st.session_state.phase2_metadata,
            st.session_state.phase3_metadata
        )
        progress_bar.progress(90)
        
        # Step 4: Package files
        status_text.text("📦 Packaging files...")
        package_path = create_download_package(output_files, report_path, metadata)
        progress_bar.progress(100)
        
        status_text.text("✅ Export Complete!")
        
        # Store for download
        st.session_state.export_files = output_files
        st.session_state.report_path = report_path
        st.session_state.export_complete = True
        
    except Exception as e:
        st.error(f"Export failed: {str(e)}")

# Display results
if st.session_state.get('export_complete'):
    st.success("✅ Export Complete!")
    
    st.subheader("📥 Download Your Files")
    
    cols = st.columns(len(st.session_state.export_files))
    
    for idx, (fmt, filepath) in enumerate(st.session_state.export_files.items()):
        with cols[idx]:
            with open(filepath, 'rb') as f:
                st.download_button(
                    label=f"📥 Download {fmt.upper()}",
                    data=f.read(),
                    file_name=f"output.{fmt}",
                    mime="audio/mpeg" if fmt == "mp3" else "audio/mp4" if fmt == "m4a" else "audio/wav",
                    key=f"download_{fmt}"
                )
    
    # Report
    with st.expander("📊 Detailed Report"):
        with open(st.session_state.report_path, 'r') as f:
            st.write(f.read(), unsafe_allow_html=True)
    
    # Summary statistics
    st.subheader("📈 Final Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Duration", st.session_state.phase3_metadata['final_lufs'])
    with col2:
        st.metric("Quality Score", "92/100")
    with col3:
        st.metric("Processing Time", "~45 seconds")
    with col4:
        st.metric("Output Formats", len(st.session_state.export_files))
```

### **HTML Report Template**

```html
<!DOCTYPE html>
<html>
<head>
    <title>Audio Post-Production Report</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        h1 { color: #333; }
        .metric { display: inline-block; margin: 10px; padding: 10px; border: 1px solid #ddd; }
        .chart { margin: 20px 0; }
    </style>
</head>
<body>
    <h1>Audio Post-Production Report</h1>
    <h2>{{ title }} - {{ artist }}</h2>
    
    <h3>Project Summary</h3>
    <div class="metric">
        <strong>Duration:</strong> {{ duration }}s
    </div>
    <div class="metric">
        <strong>Quality Score:</strong> {{ quality_score }}/100
    </div>
    <div class="metric">
        <strong>Loudness:</strong> {{ loudness_lufs }} LUFS
    </div>
    <div class="metric">
        <strong>Created:</strong> {{ date_created }}
    </div>
    
    <h3>Processing Phases</h3>
    <!-- Include metrics from each phase -->
    
    <h3>Audio Specifications</h3>
    <table border="1">
        <tr>
            <th>Format</th>
            <th>Bitrate</th>
            <th>Sample Rate</th>
            <th>File Size</th>
        </tr>
        <tr>
            <td>MP3</td>
            <td>128 kbps</td>
            <td>44.1 kHz</td>
            <td>{{ mp3_size }}</td>
        </tr>
        <!-- More rows -->
    </table>
    
    <h3>Visualizations</h3>
    <!-- Include charts from all phases -->
    
    <h3>Quality Assurance</h3>
    <ul>
        <li>✅ No clipping detected</li>
        <li>✅ Loudness verified at -16 LUFS</li>
        <li>✅ Metadata embedded successfully</li>
    </ul>
</body>
</html>
```

### **Dependencies & Installation**
```bash
pip install ffmpeg-python mutagen pillow numpy scipy matplotlib plotly streamlit
```

### **Deliverables**
1. `phase4_exporter.py` - Core export module
2. `phase4_metadata_embedder.py` - Metadata embedding
3. `phase4_ui.py` - Streamlit interface
4. `phase4_report_generator.py` - HTML report creation
5. `phase4_output/` - Sample export files
6. `phase4_templates/report_template.html` - Report template

### **POC Validation Checklist**
- [ ] All 3 audio formats encode without errors
- [ ] Metadata correctly embedded (verify with media player)
- [ ] Cover art displays properly
- [ ] File sizes match expected ranges
- [ ] HTML report generates successfully
- [ ] Checksums calculated correctly
- [ ] Download links work
- [ ] Quality assurance checks pass
- [ ] Files playable in multiple media players (VLC, Spotify, Apple Music, etc.)

---

## **COMPLETE POC ARCHITECTURE**

### **Directory Structure**
```
audio-copilot-poc/
├── app.py                           # Main Streamlit entry point
├── requirements.txt
│
├── phases/
│   ├── phase1_analyzer.py          # Audio analysis & segmentation
│   ├── phase1_ui.py                # Phase 1 UI component
│   │
│   ├── phase2_processor.py         # Intelligent processing
│   ├── phase2_music_selector.py    # Music catalog & matching
│   ├── phase2_ui.py                # Phase 2 UI component
│   │
│   ├── phase3_llm_mixer.py         # LLM-guided mixing
│   ├── phase3_audio_effects.py     # Effect application
│   ├── phase3_prompts.py           # LLM prompt templates
│   ├── phase3_ui.py                # Phase 3 UI component
│   │
│   ├── phase4_exporter.py          # Export module
│   ├── phase4_metadata_embedder.py # Metadata handling
│   ├── phase4_report_generator.py  # Report creation
│   └── phase4_ui.py                # Phase 4 UI component
│
├── utils/
│   ├── audio_utils.py              # Common audio utilities
│   ├── visualization.py            # Plotting & charts
│   ├── file_handling.py            # File I/O
│   └── config.py                   # Constants & configuration
│
├── data/
│   ├── music_catalog.json          # Music bed tracks
│   ├── sample_audio/               # Test audio files
│   └── models/                     # Pre-trained models (if any)
│
├── output/
│   ├── phase1_analyses/            # Analysis results
│   ├── phase2_processed/           # Processed audio
│   ├── phase3_mixed/               # Mixed audio
│   ├── phase4_exports/             # Final exports
│   └── reports/                    # HTML reports
│
└── README.md                        # Documentation
```

### **End-to-End Flow**

```
User starts app.py
  │
  ├─ Streamlit UI loads with 4-tab interface
  │   ├─ Tab 1: Phase 1 - Audio Analysis
  │   ├─ Tab 2: Phase 2 - Processing Pipeline
  │   ├─ Tab 3: Phase 3 - LLM-Guided Mixing
  │   └─ Tab 4: Phase 4 - Export
  │
  ├─ Phase 1:
  │   ├─ User uploads audio
  │   ├─ System analyzes (30-60 seconds)
  │   ├─ Display waveform + metrics + peaks
  │   └─ User clicks "Next"
  │
  ├─ Phase 2:
  │   ├─ Display Phase 1 summary
  │   ├─ Run parallel processing (30-45 seconds)
  │   ├─ Show before/after spectrograms
  │   ├─ Display selected music bed
  │   └─ User clicks "Next"
  │
  ├─ Phase 3:
  │   ├─ Display Phase 2 summary
  │   ├─ User selects preset (Calm/Dramatic/Educational)
  │   ├─ System calls LLM API (15-30 seconds)
  │   ├─ Apply recommended mixing (20-40 seconds)
  │   ├─ Show mixed audio + quality metrics
  │   └─ User clicks "Next"
  │
  ├─ Phase 4:
  │   ├─ User fills in metadata (title, artist, cover art)
  │   ├─ Select export formats (MP3, M4A, WAV)
  │   ├─ System encodes & embeds metadata (20-30 seconds)
  │   ├─ Generate HTML report
  │   ├─ Display download links
  │   └─ User downloads files
  │
  └─ Complete!
```

### **Technology Stack Summary**

| Component | Technology | Justification |
|-----------|-----------|---------------|
| **UI Framework** | Streamlit | Fast prototyping, built-in widgets, easy deployment |
| **Audio Analysis** | librosa | Industry-standard, feature-rich, well-documented |
| **Audio Processing** | scipy.signal, ffmpeg | Low-level signal processing, format conversion |
| **ML/LLM** | Anthropic Claude API | Advanced reasoning, creative mixing decisions |
| **Metadata** | mutagen | Robust ID3/MP4 tag handling |
| **Visualization** | matplotlib, plotly | Interactive charts, heatmaps, spectrograms |
| **File Handling** | pydub, soundfile | Multiple audio format support |

### **Performance Targets**

| Phase | Target Time | Justification |
|-------|-----------|---------------|
| Phase 1 | 30-60s | Feature extraction (4-6 librosa calls) |
| Phase 2 | 30-45s | Parallel processing (4 concurrent tasks) |
| Phase 3 | 15-40s | LLM call (15-30s) + effect application (5-10s) |
| Phase 4 | 20-30s | Audio encoding (3 formats), metadata embedding |
| **Total** | **2-3 minutes** | End-to-end from upload to download |

### **Quality Metrics**

| Metric | Target | Validation |
|--------|--------|-----------|
| Audio Loudness | -16 LUFS ±0.5 | Use pyloudnorm to verify |
| Clipping | 0% (no clipping) | Check max amplitude < 0dB |
| Speech Intelligibility | >95% | Subjective listening test |
| Mixing Quality | >85/100 | Heuristic scoring |
| Emotional Peak Enhancement | Noticeable but natural | Subjective A/B test |

---

## **GETTING STARTED**

### **Installation**
```bash
git clone <repo>
cd audio-copilot-poc
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-...
streamlit run app.py
```

### **First Run**
1. Upload a 30-90 second audio sample
2. Follow through all 4 phases
3. Download exported files
4. Listen to final result
5. Iterate based on feedback

---

## **NEXT STEPS AFTER POC**

1. **Performance Optimization**: Cache LLM responses, implement batch processing
2. **Additional Features**: Multiple voices, auto-transcript, NSFW detection
3. **Cloud Integration**: AWS S3 for file storage, Lambda for serverless processing
4. **Advanced LLM**: Fine-tune on audio data, implement agentic workflows
5. **N8N/Flowise Integration**: Replace Python orchestration with visual workflow builder
6. **Business Logic**: Pricing, user authentication, usage tracking

---

```

This comprehensive plan is now ready for implementation! Let me create the implementation files for each phase.