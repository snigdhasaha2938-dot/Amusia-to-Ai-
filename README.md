# 🧠 AI-Assisted Music Creation Framework for Individuals with Amusia
### IEEE Research Prototype · Neuroscience + AI Laboratory Interface

---

## Overview

A real-time AI-powered music assistance research prototype demonstrating:

- **Neural pitch correction** for individuals with amusia (tone-deafness)
- **Live spectrogram visualization** with neon FFT heatmaps
- **AI confidence metrics** (CREPE-style pitch detection simulation)
- **Transformer-based music generation** pipeline visualization
- **Neuroplasticity-oriented feedback loop** UI

Designed for IEEE-style research demonstrations with a futuristic
neuroscience lab aesthetic.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the dashboard
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

---

## Architecture

```
MIC INPUT → FFT → PITCH DETECT → AI CORRECT → SYNTH OUTPUT
    ↓           ↓         ↓            ↓
Waveform   Spectrogram  CREPE NN   Feedback UI
                          ↓
                    UMAP Embedding
                    Neural Projection
```

### Modules

| Panel | Component | Description |
|-------|-----------|-------------|
| Left | Waveform + Freq Bands | Live audio visualization |
| Left | Pitch Detection | CREPE-style Hz estimation + note ID |
| Left | Harmonic Analysis | Before/after harmonic comparison |
| Center | Spectrogram | Neon FFT scrolling heatmap |
| Center | Pitch Contour | Raw vs AI-corrected pitch trajectory |
| Center | Neural Pipeline | DSP processing node animation |
| Center | UMAP Projection | Neural embedding scatter |
| Right | Feedback System | Adaptive correction indicators |
| Right | Confidence Gauges | Real-time AI confidence metrics |
| Right | Generative Engine | Transformer + voice synthesis panel |
| Right | System Controls | Base freq, correction strength, style |
| Bottom | System Terminal | Real-time processing log |
| Bottom | Research Metrics | SNR, latency, correction stats |

---

## Controls

| Control | Description |
|---------|-------------|
| **Base Frequency** | Set simulated input pitch (Hz) |
| **AI Correction Strength** | 0 = off, 1 = maximum snap-to-note |
| **Musical Style** | Changes generative engine mode |
| **Target Key** | Key signature for pitch snapping |
| **⟳ RESET SIM** | Restart simulation engine |
| **⏺ CAPTURE** | Save current frame snapshot |

---

## Visual Design System

- **Background**: Deep dark `#020408` with radial gradient overlays
- **Neon Accent**: Cyan `#00f5ff`, Blue `#0080ff`, Purple `#9b30ff`
- **Status Colors**: Green = stable, Amber = warning, Red = critical
- **Fonts**: Orbitron (display) · Rajdhani (UI) · Space Mono (data)
- **Effects**: Glassmorphism panels, scanline overlay, animated dots

---

## Extending to Real Audio

Replace the `AudioSimulationEngine` methods with:

```python
import sounddevice as sd
import librosa

# Real microphone input
stream = sd.InputStream(samplerate=44100, channels=1, blocksize=2048)
audio_chunk, _ = stream.read(2048)

# Real pitch detection
f0, voiced_flag, _ = librosa.pyin(
    audio_chunk.flatten(),
    fmin=librosa.note_to_hz('C2'),
    fmax=librosa.note_to_hz('C7')
)
```

---

## Research Applications

- Amusia rehabilitation training tools
- Neuroplasticity-based music therapy
- Real-time pitch correction accessibility aids
- AI-guided vocal training for hearing-impaired users
- Clinical prototype for music cognition studies

---

## Citation

```bibtex
@inproceedings{amusia_ai_2025,
  title     = {AI-Assisted Music Creation Framework for Individuals with Amusia},
  booktitle = {IEEE EMBC / NIME 2025},
  year      = {2025},
  note      = {Research Prototype v2.0}
}
```

---

*Built with Streamlit · Plotly · NumPy · SciPy · Librosa*
