#!/usr/bin/env python3
"""
Generate procedural audio files for the music catalog
"""

import json
import numpy as np
import soundfile as sf
from pathlib import Path
import logging
import math

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MusicGenerator:
    """Generate procedural audio files based on music catalog characteristics"""

    def __init__(self, catalog_path: str, output_dir: str):
        """
        Initialize the music generator

        Args:
            catalog_path: Path to music catalog JSON file
            output_dir: Directory to save generated audio files
        """
        self.catalog_path = catalog_path
        self.output_dir = Path(output_dir)
        self.catalog = self._load_catalog()

    def _load_catalog(self) -> dict:
        """Load music catalog from JSON file"""
        try:
            with open(self.catalog_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load catalog: {e}")
            raise

    def generate_audio_for_track(self, track_info: dict) -> np.ndarray:
        """
        Generate audio data for a specific track based on its characteristics

        Args:
            track_info: Track information from catalog

        Returns:
            np.ndarray: Generated audio data
        """
        sample_rate = 44100  # Standard sample rate
        duration = track_info['duration']
        bpm = track_info['bpm']
        mood = track_info['mood']
        genre = track_info['genre']
        energy_level = track_info['energy_level']
        key = track_info['key']

        # Time array
        t = np.linspace(0, duration, int(sample_rate * duration), False)

        # Calculate beat timing
        beat_interval = 60.0 / bpm
        num_beats = int(duration / beat_interval)

        logger.info(f"Generating {track_info['name']} - {genre} @ {bpm} BPM (Energy: {energy_level}/10)")

        # Generate based on genre and mood
        if genre.lower() in ['ambient', 'minimal']:
            return self._generate_ambient(t, sample_rate, mood, energy_level, beat_interval, num_beats)
        elif genre.lower() in ['electronic', 'pop']:
            return self._generate_electronic(t, sample_rate, mood, energy_level, beat_interval, num_beats, key)
        elif genre.lower() in ['acoustic', 'classical']:
            return self._generate_acoustic(t, sample_rate, mood, energy_level, beat_interval, num_beats, key)
        elif genre.lower() in ['cinematic']:
            return self._generate_cinematic(t, sample_rate, mood, energy_level, beat_interval, num_beats)
        elif genre.lower() in ['jazz']:
            return self._generate_jazz(t, sample_rate, mood, energy_level, beat_interval, num_beats, key)
        elif genre.lower() in ['world']:
            return self._generate_world(t, sample_rate, mood, energy_level, beat_interval, num_beats)
        else:
            # Default to electronic
            return self._generate_electronic(t, sample_rate, mood, energy_level, beat_interval, num_beats, key)

    def _generate_ambient(self, t, sr, mood, energy, beat_interval, num_beats):
        """Generate ambient/ambient-style audio"""
        audio = np.zeros_like(t)

        if mood.lower() == 'calm':
            # Very gentle, slow-evolving sounds
            base_freq = 110  # A2
            for i in range(3):  # Multiple layers
                freq = base_freq * (i + 1)
                phase = np.random.random() * 2 * np.pi
                audio += 0.1 * np.sin(2 * np.pi * freq * t + phase) * np.exp(-t/20)
        else:
            # More active ambient
            base_freq = 220  # A3
            audio = 0.2 * np.sin(2 * np.pi * base_freq * t)
            audio += 0.1 * np.sin(2 * np.pi * base_freq * 1.5 * t)

        # Add subtle rhythm
        for beat in range(num_beats):
            beat_time = beat * beat_interval
            mask = np.abs(t - beat_time) < 0.1
            audio[mask] *= (1 + energy * 0.1)

        # Normalize
        audio = audio * (energy / 5.0)
        return audio / np.max(np.abs(audio)) * 0.3

    def _generate_electronic(self, t, sr, mood, energy, beat_interval, num_beats, key):
        """Generate electronic/pop-style audio"""
        audio = np.zeros_like(t)

        # Base frequency from key
        base_freq = self._key_to_frequency(key)

        # Main melody/harmony
        if mood.lower() == 'energetic':
            # Upbeat and driving
            frequencies = [base_freq, base_freq * 1.25, base_freq * 1.5]
            for i, freq in enumerate(frequencies):
                audio += 0.2 * np.sin(2 * np.pi * freq * t + i * np.pi/3)

            # Add rhythmic elements
            for beat in range(num_beats):
                beat_time = beat * beat_interval
                mask = np.abs(t - beat_time) < 0.05
                audio[mask] += energy * 0.3

            # Add bass drum every 4 beats
            for beat in range(0, num_beats, 4):
                beat_time = beat * beat_interval
                mask = np.abs(t - beat_time) < 0.1
                # Low frequency thump
                bass_drum = 0.5 * np.sin(2 * np.pi * 60 * t[mask])
                bass_drum *= np.exp(-((t[mask] - beat_time) * 20)**2)
                audio[mask] += bass_drum

        elif mood.lower() == 'conversational':
            # Moderate energy, good for background
            frequencies = [base_freq, base_freq * 1.33]
            for i, freq in enumerate(frequencies):
                audio += 0.15 * np.sin(2 * np.pi * freq * t)

            # Subtle beat
            for beat in range(num_beats):
                beat_time = beat * beat_interval
                mask = np.abs(t - beat_time) < 0.02
                audio[mask] *= 1.2
        else:
            # Default moderate electronic
            audio = 0.2 * np.sin(2 * np.pi * base_freq * t)
            audio += 0.1 * np.sin(2 * np.pi * base_freq * 2 * t)

        # Normalize by energy
        return audio / np.max(np.abs(audio)) * (energy / 10.0)

    def _generate_acoustic(self, t, sr, mood, energy, beat_interval, num_beats, key):
        """Generate acoustic/classical-style audio"""
        audio = np.zeros_like(t)

        base_freq = self._key_to_frequency(key)

        if mood.lower() == 'calm':
            # Gentle piano-like tones
            audio = 0.3 * np.sin(2 * np.pi * base_freq * t)
            # Add harmonics
            audio += 0.1 * np.sin(2 * np.pi * base_freq * 2 * t)
            audio += 0.05 * np.sin(2 * np.pi * base_freq * 4 * t)

            # Gentle attack/decay for each note
            note_duration = beat_interval * 4  # Quarter notes
            num_notes = int(len(t) / (sr * note_duration))
            for note in range(num_notes):
                start_idx = int(note * sr * note_duration)
                end_idx = int((note + 1) * sr * note_duration)
                if end_idx > len(t):
                    break

                # ADSR envelope
                note_segment = np.zeros(end_idx - start_idx)
                segment_t = t[:end_idx - start_idx] - t[start_idx]
                note_segment = 0.3 * np.sin(2 * np.pi * base_freq * segment_t)

                # Apply envelope
                attack_time = 0.01
                decay_time = 0.1
                sustain_level = 0.7

                envelope = np.ones_like(segment_t)
                # Attack
                attack_mask = segment_t < attack_time
                envelope[attack_mask] = segment_t[attack_mask] / attack_time

                # Decay
                decay_mask = (segment_t >= attack_time) & (segment_t < attack_time + decay_time)
                envelope[decay_mask] = 1 - (segment_t[decay_mask] - attack_time) / decay_time * (1 - sustain_level)

                # Sustain
                sustain_mask = segment_t >= attack_time + decay_time
                envelope[sustain_mask] = sustain_level

                audio[start_idx:end_idx] = note_segment * envelope
        else:
            # More energetic acoustic
            audio = 0.2 * np.sin(2 * np.pi * base_freq * t)
            audio += 0.1 * np.sin(2 * np.pi * base_freq * 1.5 * t)

        # Normalize
        return audio / np.max(np.abs(audio)) * (energy / 8.0)

    def _generate_cinematic(self, t, sr, mood, energy, beat_interval, num_beats):
        """Generate cinematic-style audio"""
        audio = np.zeros_like(t)

        # Dramatic buildup and emotional elements
        if mood.lower() == 'energetic':
            # Intense, dramatic
            base_freq = 110  # Low, dramatic
            audio = 0.3 * np.sin(2 * np.pi * base_freq * t)

            # Add orchestral-like elements (simulated with multiple frequencies)
            orchestral_freqs = [base_freq, base_freq * 1.5, base_freq * 2, base_freq * 3]
            for i, freq in enumerate(orchestral_freqs):
                phase = np.random.random() * 2 * np.pi
                audio += 0.1 * np.sin(2 * np.pi * freq * t + phase)

            # Dramatic crescendo
            crescendo = np.linspace(0, 1, len(t))
            audio *= (0.5 + 0.5 * crescendo)
        else:
            # Emotional, building
            audio = 0.2 * np.sin(2 * np.pi * 220 * t)
            # Add tension with rising frequencies
            for i in range(5):
                freq = 220 + i * 50
                audio += 0.05 * np.sin(2 * np.pi * freq * t)

        # Normalize
        return audio / np.max(np.abs(audio)) * (energy / 10.0)

    def _generate_jazz(self, t, sr, mood, energy, beat_interval, num_beats, key):
        """Generate jazz-style audio"""
        audio = np.zeros_like(t)

        base_freq = self._key_to_frequency(key)

        # Jazz typically has complex harmonies
        chord_freqs = [base_freq, base_freq * 5/4, base_freq * 3/2, base_freq * 2]  # Major 7th

        for i, freq in enumerate(chord_freqs):
            phase = np.random.random() * 2 * np.pi
            amplitude = 0.15 * (1 - i * 0.03)  # Slightly quieter for higher notes
            audio += amplitude * np.sin(2 * np.pi * freq * t + phase)

        # Add walking bass line (simplified)
        bass_freq = base_freq / 2
        for beat in range(num_beats):
            beat_time = beat * beat_interval
            mask = np.abs(t - beat_time) < beat_interval * 0.5
            # Alternate between chord tones
            bass_note = bass_freq * (1 + (beat % 4) * 0.25)
            audio[mask] += 0.2 * np.sin(2 * np.pi * bass_note * t[mask])

        # Add some syncopation (jazz feel)
        for beat in range(num_beats):
            if beat % 2 == 1:  # Off-beats
                beat_time = beat * beat_interval + beat_interval * 0.5
                if beat_time < t[-1]:
                    mask = np.abs(t - beat_time) < 0.05
                    audio[mask] *= 1.5

        # Normalize
        return audio / np.max(np.abs(audio)) * (energy / 8.0)

    def _generate_world(self, t, sr, mood, energy, beat_interval, num_beats):
        """Generate world music-style audio"""
        audio = np.zeros_like(t)

        # World music often uses pentatonic scales and distinctive rhythms
        pentatonic_freqs = [220, 247, 277, 330, 370]  # A pentatonic scale

        if mood.lower() == 'energetic':
            # Upbeat, rhythmic
            for beat in range(num_beats):
                beat_time = beat * beat_interval
                mask = np.abs(t - beat_time) < beat_interval * 0.75

                # Rotate through scale notes
                note_idx = beat % len(pentatonic_freqs)
                freq = pentatonic_freqs[note_idx]
                audio[mask] += 0.3 * np.sin(2 * np.pi * freq * t[mask])

            # Add percussion elements (simplified)
            for beat in range(0, num_beats, 2):
                beat_time = beat * beat_interval
                mask = np.abs(t - beat_time) < 0.02
                # High frequency click
                audio[mask] += 0.2 * np.sin(2 * np.pi * 2000 * t[mask]) * np.random.random(np.sum(mask))
        else:
            # More melodic, flowing
            for i, freq in enumerate(pentatonic_freqs):
                phase = np.random.random() * 2 * np.pi
                audio += 0.1 * np.sin(2 * np.pi * freq * t + phase)

        # Normalize
        return audio / np.max(np.abs(audio)) * (energy / 10.0)

    def _key_to_frequency(self, key: str) -> float:
        """Convert musical key to base frequency"""
        # Simplified key to frequency mapping
        key_freq_map = {
            'C': 261.63,    # C4
            'Cm': 261.63,   # C minor same base as major
            'C#': 277.18,
            'D': 293.66,
            'Dm': 293.66,
            'Eb': 311.13,
            'E': 329.63,
            'Em': 329.63,
            'F': 349.23,
            'F#': 369.99,
            'G': 392.00,
            'Gm': 392.00,
            'Ab': 415.30,
            'A': 440.00,
            'Am': 440.00,
            'Bb': 466.16,
            'B': 493.88
        }
        return key_freq_map.get(key, 440.00)  # Default to A4

    def generate_all_tracks(self):
        """Generate audio files for all tracks in the catalog"""
        logger.info(f"Generating audio files for {len(self.catalog['music_catalog'])} tracks...")

        for track_info in self.catalog['music_catalog']:
            try:
                # Generate audio data
                audio_data = self.generate_audio_for_track(track_info)

                # Create output filename (fixing any typos in catalog)
                filename = track_info['path'].split('/')[-1]  # Get just the filename
                output_path = self.output_dir / filename

                # Save audio file
                sf.write(str(output_path), audio_data, 44100, format='WAV')

                logger.info(f"✅ Generated {track_info['name']} -> {filename}")

            except Exception as e:
                logger.error(f"Failed to generate {track_info['name']}: {e}")

        logger.info(f"All audio files generated in {self.output_dir}")

def main():
    """Main function to generate all music files"""
    # Paths
    catalog_path = "data/music_catalog.json"
    output_dir = "data/music"

    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(exist_ok=True)

    # Generate files
    generator = MusicGenerator(catalog_path, output_dir)
    generator.generate_all_tracks()

    print("\n✅ Music file generation complete!")
    print(f"Audio files saved to: {Path(output_dir).absolute()}")

if __name__ == "__main__":
    main()