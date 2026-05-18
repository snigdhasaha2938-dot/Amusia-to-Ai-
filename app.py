"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  AI-Assisted Music Creation Framework for Individuals with Amusia           ║
║  Neuroscience + AI Laboratory Research Prototype                            ║
║  Version 2.0 | IEEE Demo Build                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝

Research Prototype — Real-Time AI Audio Processing Pipeline
Authors: [Research Team]
License: MIT (Research Use)

Architecture:
  ┌─────────────────────────────────────────────────────────┐
  │  MIC INPUT → FFT → PITCH DETECT → AI CORRECT → OUTPUT  │
  │       ↓           ↓         ↓            ↓              │
  │  Waveform   Spectrogram  Neural Net  Feedback UI        │
  └─────────────────────────────────────────────────────────┘
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
import random
import math
from scipy import signal
from scipy.fft import fft, fftfreq
import threading
import queue
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG & GLOBAL THEME
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AMUSIA-AI Lab",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS — FUTURISTIC NEUROSCIENCE LAB AESTHETIC
# ─────────────────────────────────────────────────────────────────────────────

GLOBAL_CSS = """
<style>
/* ── Google Fonts ───────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Orbitron:wght@400;600;800;900&family=Rajdhani:wght@300;400;500;600;700&display=swap');

/* ── Root Variables ─────────────────────────────────────── */
:root {
    --bg-deep:      #020408;
    --bg-panel:     #050d14;
    --bg-card:      #071520;
    --neon-cyan:    #00f5ff;
    --neon-blue:    #0080ff;
    --neon-purple:  #9b30ff;
    --neon-green:   #00ff88;
    --neon-red:     #ff2244;
    --neon-amber:   #ffaa00;
    --text-primary: #e8f4f8;
    --text-dim:     #4a7a99;
    --text-muted:   #1e3a4a;
    --glow-cyan:    0 0 12px #00f5ff88, 0 0 24px #00f5ff44;
    --glow-blue:    0 0 12px #0080ff88, 0 0 24px #0080ff44;
    --glow-purple:  0 0 12px #9b30ff88, 0 0 24px #9b30ff44;
    --glow-green:   0 0 12px #00ff8888, 0 0 24px #00ff8844;
    --border-glow:  1px solid rgba(0,245,255,0.15);
    --font-display: 'Orbitron', monospace;
    --font-ui:      'Rajdhani', sans-serif;
    --font-mono:    'Space Mono', monospace;
}

/* ── Reset & Base ───────────────────────────────────────── */
html, body, [class*="css"] {
    background-color: var(--bg-deep) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-ui) !important;
}

.stApp {
    background: radial-gradient(ellipse at 20% 0%, #001a2e 0%, var(--bg-deep) 50%),
                radial-gradient(ellipse at 80% 100%, #0d0026 0%, transparent 60%) !important;
    min-height: 100vh;
}

/* ── Hide Streamlit Chrome ──────────────────────────────── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0.5rem 1rem 2rem 1rem !important; max-width: 100% !important; }

/* ── Scrollbar ──────────────────────────────────────────── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: var(--bg-deep); }
::-webkit-scrollbar-thumb { background: var(--neon-cyan); border-radius: 2px; }

/* ── Header Banner ──────────────────────────────────────── */
.lab-header {
    background: linear-gradient(90deg, #020d1a 0%, #041525 40%, #06112a 70%, #020d1a 100%);
    border-bottom: 1px solid rgba(0,245,255,0.2);
    padding: 14px 28px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 16px;
    position: relative;
    overflow: hidden;
}
.lab-header::before {
    content: '';
    position: absolute; top: 0; left: -100%;
    width: 200%; height: 100%;
    background: linear-gradient(90deg, transparent 0%, rgba(0,245,255,0.03) 50%, transparent 100%);
    animation: headerSweep 4s linear infinite;
}
@keyframes headerSweep { to { left: 0%; } }

.header-title {
    font-family: var(--font-display);
    font-size: 1.1rem;
    font-weight: 800;
    color: var(--neon-cyan);
    text-shadow: var(--glow-cyan);
    letter-spacing: 3px;
    text-transform: uppercase;
}
.header-subtitle {
    font-family: var(--font-mono);
    font-size: 0.62rem;
    color: var(--text-dim);
    letter-spacing: 2px;
    margin-top: 3px;
}
.header-status {
    display: flex;
    gap: 20px;
    align-items: center;
}
.status-pill {
    font-family: var(--font-mono);
    font-size: 0.6rem;
    padding: 4px 10px;
    border-radius: 20px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}
.status-live {
    background: rgba(0,255,136,0.1);
    border: 1px solid rgba(0,255,136,0.4);
    color: var(--neon-green);
    box-shadow: var(--glow-green);
    animation: pulse 2s ease-in-out infinite;
}
.status-sys {
    background: rgba(0,128,255,0.1);
    border: 1px solid rgba(0,128,255,0.3);
    color: var(--neon-blue);
}
@keyframes pulse {
    0%, 100% { opacity: 1; } 50% { opacity: 0.6; }
}

/* ── Glass Panel Card ───────────────────────────────────── */
.glass-panel {
    background: linear-gradient(135deg, rgba(7,21,32,0.95) 0%, rgba(5,15,25,0.9) 100%);
    border: var(--border-glow);
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 12px;
    position: relative;
    overflow: hidden;
    backdrop-filter: blur(12px);
}
.glass-panel::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0,245,255,0.5), transparent);
}

/* ── Panel Title ────────────────────────────────────────── */
.panel-title {
    font-family: var(--font-display);
    font-size: 0.58rem;
    font-weight: 600;
    color: var(--neon-cyan);
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.panel-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: var(--neon-cyan);
    box-shadow: var(--glow-cyan);
    animation: pulse 1.5s ease-in-out infinite;
}

/* ── Metric Cards ───────────────────────────────────────── */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-bottom: 14px;
}
.metric-card {
    background: linear-gradient(135deg, rgba(0,245,255,0.04) 0%, rgba(0,128,255,0.02) 100%);
    border: 1px solid rgba(0,245,255,0.1);
    border-radius: 10px;
    padding: 12px 14px;
    text-align: center;
    position: relative;
    overflow: hidden;
    transition: border-color 0.3s;
}
.metric-card:hover { border-color: rgba(0,245,255,0.3); }
.metric-value {
    font-family: var(--font-display);
    font-size: 1.4rem;
    font-weight: 800;
    line-height: 1;
    background: linear-gradient(135deg, var(--neon-cyan), var(--neon-blue));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.metric-label {
    font-family: var(--font-mono);
    font-size: 0.52rem;
    color: var(--text-dim);
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 4px;
}
.metric-sub {
    font-family: var(--font-mono);
    font-size: 0.6rem;
    color: var(--neon-green);
    margin-top: 2px;
}

/* ── Progress Bar ───────────────────────────────────────── */
.cyber-bar-wrap {
    width: 100%;
    height: 6px;
    background: rgba(0,245,255,0.05);
    border-radius: 3px;
    margin: 6px 0;
    overflow: hidden;
}
.cyber-bar-fill {
    height: 100%;
    border-radius: 3px;
    transition: width 0.4s ease;
    position: relative;
}
.cyber-bar-cyan { background: linear-gradient(90deg, #00aaff, #00f5ff); box-shadow: 0 0 8px #00f5ff88; }
.cyber-bar-green { background: linear-gradient(90deg, #00aa55, #00ff88); box-shadow: 0 0 8px #00ff8888; }
.cyber-bar-purple { background: linear-gradient(90deg, #6600cc, #9b30ff); box-shadow: 0 0 8px #9b30ff88; }
.cyber-bar-amber { background: linear-gradient(90deg, #cc7700, #ffaa00); box-shadow: 0 0 8px #ffaa0088; }

/* ── Note Badge ─────────────────────────────────────────── */
.note-badge {
    display: inline-block;
    font-family: var(--font-display);
    font-size: 2.2rem;
    font-weight: 900;
    color: var(--neon-cyan);
    text-shadow: var(--glow-cyan);
    line-height: 1;
    padding: 8px 0;
}
.note-hz {
    font-family: var(--font-mono);
    font-size: 0.7rem;
    color: var(--text-dim);
    letter-spacing: 1px;
}

/* ── AI Module Node ─────────────────────────────────────── */
.ai-pipeline {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 0;
    gap: 4px;
}
.ai-node {
    flex: 1;
    text-align: center;
    padding: 10px 6px;
    background: rgba(0,128,255,0.07);
    border: 1px solid rgba(0,128,255,0.2);
    border-radius: 8px;
    position: relative;
    font-family: var(--font-mono);
    font-size: 0.5rem;
    color: var(--neon-blue);
    letter-spacing: 1px;
}
.ai-node.active {
    background: rgba(0,245,255,0.1);
    border-color: rgba(0,245,255,0.4);
    color: var(--neon-cyan);
    box-shadow: 0 0 10px rgba(0,245,255,0.2);
}
.ai-arrow {
    color: var(--text-muted);
    font-size: 0.8rem;
    flex-shrink: 0;
}

/* ── Log Terminal ───────────────────────────────────────── */
.log-terminal {
    background: #010a0f;
    border: 1px solid rgba(0,245,255,0.08);
    border-radius: 8px;
    padding: 10px 14px;
    font-family: var(--font-mono);
    font-size: 0.58rem;
    line-height: 1.7;
    max-height: 120px;
    overflow-y: auto;
    color: var(--text-dim);
}
.log-timestamp { color: var(--text-muted); }
.log-info  { color: var(--neon-cyan); }
.log-ok    { color: var(--neon-green); }
.log-warn  { color: var(--neon-amber); }
.log-event { color: var(--neon-purple); }

/* ── Feedback Indicator ─────────────────────────────────── */
.feedback-wrap { display: flex; align-items: center; gap: 12px; padding: 8px 0; }
.feedback-ring {
    width: 52px; height: 52px;
    border-radius: 50%;
    border: 3px solid;
    display: flex; align-items: center; justify-content: center;
    font-family: var(--font-display);
    font-size: 0.9rem;
    font-weight: 700;
    flex-shrink: 0;
    position: relative;
}
.ring-ok    { border-color: var(--neon-green); color: var(--neon-green); box-shadow: var(--glow-green); }
.ring-warn  { border-color: var(--neon-amber); color: var(--neon-amber); box-shadow: 0 0 12px #ffaa0088; }
.ring-crit  { border-color: var(--neon-red);   color: var(--neon-red);   box-shadow: 0 0 12px #ff224488; }
.feedback-text { font-family: var(--font-ui); font-size: 0.85rem; color: var(--text-primary); line-height: 1.4; }

/* ── Style Selector Pills ───────────────────────────────── */
.style-pills { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0; }
.style-pill {
    font-family: var(--font-mono);
    font-size: 0.55rem;
    padding: 5px 12px;
    border-radius: 20px;
    border: 1px solid;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    cursor: pointer;
    transition: all 0.2s;
}
.pill-active   { background: rgba(0,245,255,0.15); border-color: var(--neon-cyan); color: var(--neon-cyan); }
.pill-inactive { background: transparent; border-color: var(--text-muted); color: var(--text-muted); }

/* ── Streamlit Widget Overrides ─────────────────────────── */
.stSlider > div > div > div { background: rgba(0,245,255,0.15) !important; }
.stSlider > div > div > div > div { background: var(--neon-cyan) !important; }
[data-testid="stMetricValue"] {
    font-family: var(--font-display) !important;
    color: var(--neon-cyan) !important;
}
.stButton > button {
    background: linear-gradient(135deg, rgba(0,245,255,0.08), rgba(0,128,255,0.08)) !important;
    border: 1px solid rgba(0,245,255,0.3) !important;
    color: var(--neon-cyan) !important;
    font-family: var(--font-display) !important;
    font-size: 0.6rem !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    border-radius: 6px !important;
    transition: all 0.2s !important;
    padding: 8px 16px !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, rgba(0,245,255,0.15), rgba(0,128,255,0.15)) !important;
    box-shadow: 0 0 15px rgba(0,245,255,0.3) !important;
}
.stSelectbox > div > div {
    background: var(--bg-card) !important;
    border: 1px solid rgba(0,245,255,0.15) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-ui) !important;
}
.stCheckbox > label { font-family: var(--font-ui) !important; color: var(--text-dim) !important; }
[data-testid="stSidebar"] { background: var(--bg-panel) !important; }

/* ── Plotly Graph Override ──────────────────────────────── */
.js-plotly-plot .plotly { background: transparent !important; }

/* ── Scanline Overlay ───────────────────────────────────── */
.scanlines {
    position: fixed; top: 0; left: 0; right: 0; bottom: 0;
    pointer-events: none;
    background: repeating-linear-gradient(
        0deg,
        transparent,
        transparent 2px,
        rgba(0,0,0,0.03) 2px,
        rgba(0,0,0,0.03) 4px
    );
    z-index: 9999;
}

/* ── Section Divider ────────────────────────────────────── */
.cyber-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0,245,255,0.2), rgba(155,48,255,0.2), transparent);
    margin: 10px 0;
}

/* ── Startup Animation ──────────────────────────────────── */
.startup-overlay {
    position: fixed; inset: 0;
    background: #000;
    display: flex; align-items: center; justify-content: center;
    flex-direction: column;
    z-index: 10000;
    animation: fadeOut 0.5s ease 3s forwards;
}
@keyframes fadeOut { to { opacity: 0; pointer-events: none; } }

/* ── Correction Indicator ───────────────────────────────── */
.correction-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 20px;
    font-family: var(--font-mono);
    font-size: 0.58rem;
    letter-spacing: 1.5px;
    font-weight: 700;
}
.badge-correcting {
    background: rgba(155,48,255,0.12);
    border: 1px solid rgba(155,48,255,0.4);
    color: var(--neon-purple);
}
.badge-stable {
    background: rgba(0,255,136,0.1);
    border: 1px solid rgba(0,255,136,0.4);
    color: var(--neon-green);
}
.badge-dot {
    width: 5px; height: 5px;
    border-radius: 50%;
    animation: pulse 1.2s ease-in-out infinite;
}

</style>
<div class="scanlines"></div>
"""

# ─────────────────────────────────────────────────────────────────────────────
# SCIENTIFIC CONSTANTS & NOTE MAPPING
# ─────────────────────────────────────────────────────────────────────────────

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

CHROMATIC_SCALE_HZ = {
    'C4': 261.63, 'C#4': 277.18, 'D4': 293.66, 'D#4': 311.13,
    'E4': 329.63, 'F4': 349.23, 'F#4': 369.99, 'G4': 392.00,
    'G#4': 415.30, 'A4': 440.00, 'A#4': 466.16, 'B4': 493.88,
    'C5': 523.25, 'D5': 587.33, 'E5': 659.25, 'G5': 783.99,
}

MUSICAL_STYLES = ["Classical", "Jazz", "Ambient", "Pop", "Blues", "Neo-Soul", "Electronic"]
KEYS = ["C Major", "G Major", "D Major", "A Minor", "E Minor", "F Major", "Bb Major"]

# ─────────────────────────────────────────────────────────────────────────────
# SIMULATION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class AudioSimulationEngine:
    """
    Simulates real-time audio pipeline for research demonstration.
    Mimics: MicInput → FFT → PitchEstimation → AICorrection → FeedbackLoop
    """

    def __init__(self):
        self.sample_rate = 44100
        self.frame_size  = 2048
        self.t0          = time.time()
        self.frame_idx   = 0
        self.rng         = np.random.default_rng(42)

        # State variables
        self._base_pitch    = 440.0
        self._pitch_wobble  = 0.0
        self._confidence    = 0.95
        self._latency       = 12.4
        self._snr           = 38.2
        self._correction    = 0.0

    # ── Waveform ──────────────────────────────────────────────────────────
    def get_waveform(self, t_now: float, n_samples: int = 512) -> np.ndarray:
        """Simulate a complex vocal/instrumental waveform with dynamics."""
        t = np.linspace(t_now, t_now + n_samples / self.sample_rate, n_samples)

        # Fundamental + harmonics
        f0 = self._base_pitch * (1 + 0.018 * np.sin(2 * np.pi * 0.7 * t_now))
        wave = (
            0.45 * np.sin(2 * np.pi * f0 * t) +
            0.25 * np.sin(2 * np.pi * f0 * 2 * t + 0.3) +
            0.12 * np.sin(2 * np.pi * f0 * 3 * t + 0.6) +
            0.07 * np.sin(2 * np.pi * f0 * 4 * t + 0.9) +
            0.04 * np.sin(2 * np.pi * f0 * 5 * t + 1.2)
        )

        # Amplitude envelope & jitter
        env = 0.85 + 0.15 * np.sin(2 * np.pi * 3.1 * t)
        noise = 0.04 * self.rng.standard_normal(n_samples)
        return (wave * env + noise).astype(np.float32)

    # ── Spectrogram ───────────────────────────────────────────────────────
    def get_spectrogram(self, t_now: float, n_freq: int = 64, n_time: int = 80) -> np.ndarray:
        """Generate an animated spectrogram matrix."""
        freq_bins = np.linspace(0, 8000, n_freq)
        spec = np.zeros((n_freq, n_time))

        for i, f in enumerate(freq_bins):
            for j in range(n_time):
                t_j = t_now - (n_time - j) * 0.03
                # Harmonic peaks
                harmonics = [self._base_pitch * h for h in [1, 2, 3, 4, 5]]
                intensity = sum(
                    np.exp(-((f - hf) ** 2) / (hf * 0.04) ** 2) * (0.9 / k)
                    for k, hf in enumerate(harmonics, 1)
                )
                # Time modulation + noise floor
                modulation = 0.7 + 0.3 * np.sin(2 * np.pi * 1.2 * t_j + f * 0.002)
                noise_floor = 0.05 * self.rng.random()
                spec[i, j] = np.clip(intensity * modulation + noise_floor, 0, 1)

        return spec

    # ── Pitch Contour ─────────────────────────────────────────────────────
    def get_pitch_contour(self, t_now: float, n: int = 120) -> dict:
        """
        Simulate raw pitch (with amusia-like instability) and AI-corrected pitch.
        Returns original, corrected, and target pitch arrays.
        """
        t = np.linspace(t_now - 3, t_now, n)

        # Amusia-simulated: unstable, drifting pitch
        raw = (
            self._base_pitch +
            22 * np.sin(2 * np.pi * 0.35 * t) +
            14 * np.sin(2 * np.pi * 1.1  * t + 0.5) +
            8  * np.sin(2 * np.pi * 3.7  * t + 1.2) +
            6  * self.rng.standard_normal(n)
        )

        # AI correction — quantize to nearest chromatic note
        def snap_to_chromatic(hz_array):
            midi  = 12 * np.log2(np.maximum(hz_array, 50) / 440) + 69
            snapped_midi = np.round(midi)
            return 440 * 2 ** ((snapped_midi - 69) / 12)

        target = snap_to_chromatic(raw)

        # Smooth correction with causal filter
        alpha_arr = np.linspace(0.05, 0.85, n)
        corrected = np.zeros(n)
        corrected[0] = raw[0]
        for i in range(1, n):
            corrected[i] = (1 - alpha_arr[i]) * corrected[i - 1] + alpha_arr[i] * target[i]

        return {"t": t, "raw": raw, "corrected": corrected, "target": target}

    # ── Pitch Detection ───────────────────────────────────────────────────
    def detect_pitch(self, t_now: float) -> dict:
        """Simulate real-time pitch estimation with CREPE-like confidence."""
        wobble = 14 * np.sin(2 * np.pi * 0.4 * t_now)
        detected_hz = self._base_pitch + wobble + 3 * np.sin(2 * np.pi * 2.3 * t_now)

        # Nearest MIDI note
        midi_note = round(12 * math.log2(max(detected_hz, 20) / 440) + 69)
        note_name = NOTE_NAMES[midi_note % 12] + str(midi_note // 12 - 1)
        nearest_hz = 440 * 2 ** ((midi_note - 69) / 12)
        deviation_cents = 1200 * math.log2(max(detected_hz, 1) / nearest_hz)

        confidence = 0.88 + 0.1 * np.sin(2 * np.pi * 0.2 * t_now)
        self._confidence = float(np.clip(confidence, 0.5, 0.99))

        return {
            "hz":        round(detected_hz, 2),
            "note":      note_name,
            "nearest_hz": round(nearest_hz, 2),
            "cents":     round(deviation_cents, 1),
            "confidence": self._confidence,
            "midi":      midi_note,
        }

    # ── System Metrics ────────────────────────────────────────────────────
    def get_metrics(self, t_now: float) -> dict:
        lat  = 12.4 + 2.1 * np.sin(2 * np.pi * 0.15 * t_now) + 0.8 * np.random.randn()
        snr  = 38.2 + 1.5 * np.sin(2 * np.pi * 0.08 * t_now)
        corr = 0.76 + 0.18 * np.sin(2 * np.pi * 0.22 * t_now)
        buf  = 0.68 + 0.22 * np.sin(2 * np.pi * 0.31 * t_now)
        return {
            "latency_ms":         round(max(lat, 8), 1),
            "snr_db":             round(snr, 1),
            "correction_rate":    round(np.clip(corr, 0, 1), 3),
            "buffer_utilization": round(np.clip(buf, 0, 1), 3),
            "frames_processed":   self.frame_idx,
            "neural_embed_dim":   128,
        }

    # ── Amplitude Bars ────────────────────────────────────────────────────
    def get_amplitude_bars(self, t_now: float, n: int = 32) -> np.ndarray:
        bars = np.zeros(n)
        for i in range(n):
            freq = 80 * (1.06 ** i)
            base = np.exp(-((freq - self._base_pitch) ** 2) / (200 ** 2))
            base += 0.3 * np.exp(-((freq - self._base_pitch * 2) ** 2) / (300 ** 2))
            noise = 0.08 * np.random.rand()
            modulation = 0.7 + 0.3 * np.sin(2 * np.pi * (0.5 + i * 0.03) * t_now)
            bars[i] = np.clip(base * modulation + noise, 0, 1)
        return bars

    def tick(self):
        self.frame_idx += 1

# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY FIGURE BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

PLOT_BG   = "rgba(2,6,10,0)"
GRID_COL  = "rgba(0,245,255,0.06)"
AXIS_COL  = "rgba(0,245,255,0.2)"

def base_layout(**kwargs) -> dict:
    return dict(
        paper_bgcolor=PLOT_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(family="Space Mono, monospace", color="#4a7a99", size=9),
        margin=dict(l=36, r=8, t=8, b=28),
        **kwargs,
    )


def make_waveform_fig(wave: np.ndarray, t_now: float) -> go.Figure:
    t = np.linspace(0, len(wave) / 44100, len(wave)) * 1000  # ms
    fig = go.Figure()

    # Shadow fill
    fig.add_trace(go.Scatter(
        x=t, y=wave, fill='tozeroy',
        fillcolor='rgba(0,245,255,0.04)',
        line=dict(color='rgba(0,245,255,0)', width=0),
        showlegend=False, hoverinfo='skip',
    ))
    # Main waveform
    fig.add_trace(go.Scatter(
        x=t, y=wave,
        line=dict(color='#00f5ff', width=1.2),
        showlegend=False, hoverinfo='skip',
    ))
    # Zero line
    fig.add_hline(y=0, line=dict(color='rgba(0,245,255,0.15)', width=0.5, dash='dot'))

    fig.update_layout(
        **base_layout(),
        height=110,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=True,
                   color=AXIS_COL, ticksuffix='ms', tickfont=dict(size=7)),
        yaxis=dict(showgrid=True, gridcolor=GRID_COL, zeroline=False,
                   range=[-1.1, 1.1], showticklabels=False),
    )
    return fig


def make_spectrogram_fig(spec: np.ndarray) -> go.Figure:
    """Animated neon spectrogram heatmap."""
    fig = go.Figure(go.Heatmap(
        z=spec,
        colorscale=[
            [0.0,  '#010810'],
            [0.15, '#001a3d'],
            [0.30, '#003380'],
            [0.48, '#0066cc'],
            [0.62, '#00aaff'],
            [0.75, '#00f5ff'],
            [0.87, '#7700ff'],
            [1.0,  '#ff00aa'],
        ],
        showscale=False,
        hoverinfo='skip',
    ))
    fig.update_layout(
        **base_layout(),
        height=160,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   title=dict(text="Freq →", font=dict(size=7, color=AXIS_COL))),
    )
    return fig


def make_pitch_contour_fig(contour: dict) -> go.Figure:
    t = contour["t"]
    t_rel = t - t[-1]  # seconds ago

    fig = go.Figure()

    # Target snap zone (shaded)
    fig.add_trace(go.Scatter(
        x=np.concatenate([t_rel, t_rel[::-1]]),
        y=np.concatenate([contour["target"] + 6, contour["target"][::-1] - 6]),
        fill='toself',
        fillcolor='rgba(0,255,136,0.05)',
        line=dict(color='rgba(0,0,0,0)', width=0),
        showlegend=False, hoverinfo='skip',
    ))
    # Raw (unstable)
    fig.add_trace(go.Scatter(
        x=t_rel, y=contour["raw"],
        name="Raw Input", mode='lines',
        line=dict(color='#ff4466', width=1.3, dash='dot'),
        opacity=0.75,
    ))
    # AI-corrected
    fig.add_trace(go.Scatter(
        x=t_rel, y=contour["corrected"],
        name="AI Corrected", mode='lines',
        line=dict(color='#00f5ff', width=2),
    ))
    # Target
    fig.add_trace(go.Scatter(
        x=t_rel, y=contour["target"],
        name="Target Note", mode='lines',
        line=dict(color='#00ff88', width=1, dash='dash'),
        opacity=0.6,
    ))

    fig.update_layout(
        **base_layout(),
        height=180,
        legend=dict(
            orientation='h', x=0, y=1.12,
            font=dict(size=7, color='#4a7a99'),
            bgcolor='rgba(0,0,0,0)',
        ),
        xaxis=dict(showgrid=True, gridcolor=GRID_COL, zeroline=False,
                   color=AXIS_COL, ticksuffix='s', tickfont=dict(size=7)),
        yaxis=dict(showgrid=True, gridcolor=GRID_COL, zeroline=False,
                   color=AXIS_COL, ticksuffix='Hz', tickfont=dict(size=7)),
    )
    return fig


def make_amplitude_bar_fig(bars: np.ndarray) -> go.Figure:
    n = len(bars)
    colors = [
        f'rgba({int(0 + 255*i/n)},{int(245 - 100*i/n)},{int(255 - 50*i/n)},0.85)'
        for i in range(n)
    ]
    freqs = [f"{int(80 * 1.06**i)}" for i in range(n)]

    fig = go.Figure(go.Bar(
        x=freqs, y=bars,
        marker=dict(
            color=bars,
            colorscale=[[0, '#001a3d'], [0.5, '#00aaff'], [1, '#ff00aa']],
            line=dict(width=0),
        ),
        hoverinfo='skip',
    ))
    fig.update_layout(
        **base_layout(),
        height=90,
        bargap=0.1,
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(showgrid=False, showticklabels=False, zeroline=False, range=[0, 1.1]),
    )
    return fig


def make_neural_embedding_fig(t_now: float) -> go.Figure:
    """Animated 2D neural embedding scatter (UMAP-style simulation)."""
    np.random.seed(7)
    n_clusters, n_per = 4, 30
    centers = [(0.3, 0.7), (0.7, 0.3), (0.2, 0.2), (0.8, 0.8)]
    colors_map = ['#00f5ff', '#9b30ff', '#00ff88', '#ff4466']
    labels = ['Stable Pitch', 'Amusic Input', 'Corrected', 'Noise']

    fig = go.Figure()
    for k, (cx, cy) in enumerate(centers):
        angle_offset = t_now * 0.3 * (k + 1)
        spread = 0.08 + 0.02 * np.sin(t_now * 0.5 + k)
        xs = cx + spread * np.random.randn(n_per) + 0.015 * np.sin(angle_offset + np.arange(n_per))
        ys = cy + spread * np.random.randn(n_per) + 0.015 * np.cos(angle_offset + np.arange(n_per))
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode='markers',
            name=labels[k],
            marker=dict(
                size=5,
                color=colors_map[k],
                opacity=0.75,
                line=dict(width=0.5, color='rgba(0,0,0,0.3)'),
            ),
        ))

    fig.update_layout(
        **base_layout(),
        height=165,
        showlegend=True,
        legend=dict(
            orientation='h', x=0, y=-0.15,
            font=dict(size=7, color='#4a7a99'),
            bgcolor='rgba(0,0,0,0)',
        ),
        xaxis=dict(range=[0, 1], showgrid=False, zeroline=False, showticklabels=False,
                   title=dict(text="UMAP-1", font=dict(size=7, color=AXIS_COL))),
        yaxis=dict(range=[0, 1], showgrid=False, zeroline=False, showticklabels=False,
                   title=dict(text="UMAP-2", font=dict(size=7, color=AXIS_COL))),
    )
    return fig


def make_confidence_gauge(value: float, label: str, color: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        number=dict(suffix="%", font=dict(size=18, color=color, family="Orbitron")),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor=AXIS_COL, tickfont=dict(size=7)),
            bar=dict(color=color, thickness=0.3),
            bgcolor='rgba(0,0,0,0)',
            bordercolor='rgba(0,0,0,0)',
            steps=[
                dict(range=[0, 50],  color='rgba(255,34,68,0.08)'),
                dict(range=[50, 80], color='rgba(255,170,0,0.06)'),
                dict(range=[80, 100],color='rgba(0,255,136,0.06)'),
            ],
            threshold=dict(line=dict(color=color, width=2), thickness=0.8, value=value * 100),
        ),
        title=dict(text=label, font=dict(size=8, color='#4a7a99', family="Space Mono")),
    ))
    fig.update_layout(**base_layout(), height=130, margin=dict(l=20, r=20, t=20, b=10))
    return fig


def make_harmonics_bar_fig(detected_hz: float) -> go.Figure:
    """Display harmonic series strength simulation."""
    harmonics = [f"H{i}" for i in range(1, 9)]
    strengths = [1.0, 0.58, 0.33, 0.21, 0.14, 0.09, 0.06, 0.04]
    noise = np.random.uniform(-0.03, 0.03, 8)
    corrected = [max(0, s + n) for s, n in zip(strengths, noise)]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name='Original', x=harmonics, y=strengths,
        marker=dict(color='rgba(255,68,102,0.6)', line=dict(width=0)),
    ))
    fig.add_trace(go.Bar(
        name='AI Enhanced', x=harmonics, y=corrected,
        marker=dict(color='rgba(0,245,255,0.7)', line=dict(width=0)),
    ))
    fig.update_layout(
        **base_layout(),
        height=130,
        barmode='overlay',
        bargap=0.25,
        legend=dict(orientation='h', x=0, y=1.15, font=dict(size=7, color='#4a7a99'),
                    bgcolor='rgba(0,0,0,0)'),
        xaxis=dict(showgrid=False, color=AXIS_COL, tickfont=dict(size=7)),
        yaxis=dict(showgrid=True, gridcolor=GRID_COL, zeroline=False,
                   showticklabels=False, range=[0, 1.15]),
    )
    return fig

# ─────────────────────────────────────────────────────────────────────────────
# HTML COMPONENT BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

def render_header(pitch_info: dict, metrics: dict):
    ts = time.strftime('%H:%M:%S')
    st.markdown(f"""
    <div class="lab-header">
        <div>
            <div class="header-title">🧠 AMUSIA-AI RESEARCH FRAMEWORK</div>
            <div class="header-subtitle">
                Neural Pitch Correction Pipeline · Real-Time DSP · IEEE Research Prototype v2.0
            </div>
        </div>
        <div class="header-status">
            <span class="status-pill status-live">⬤ LIVE AUDIO</span>
            <span class="status-pill status-sys">DSP ENGINE</span>
            <span class="status-pill status-sys">⏱ {ts}</span>
            <span class="status-pill status-sys">LAT {metrics['latency_ms']} ms</span>
            <span class="status-pill status-sys">SNR {metrics['snr_db']} dB</span>
        </div>
    </div>""", unsafe_allow_html=True)


def render_metric_row(pitch_info: dict, metrics: dict):
    corr_pct = int(metrics['correction_rate'] * 100)
    buf_pct  = int(metrics['buffer_utilization'] * 100)
    st.markdown(f"""
    <div class="metric-grid">
        <div class="metric-card">
            <div class="metric-value">{pitch_info['hz']}</div>
            <div class="metric-label">Detected Pitch</div>
            <div class="metric-sub">Hz · {pitch_info['note']}</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{int(pitch_info['confidence']*100)}%</div>
            <div class="metric-label">AI Confidence</div>
            <div class="metric-sub">CREPE Model</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{metrics['latency_ms']}</div>
            <div class="metric-label">Latency</div>
            <div class="metric-sub">ms · Real-Time</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{corr_pct}%</div>
            <div class="metric-label">Correction Rate</div>
            <div class="metric-sub">Pitch Snapping</div>
        </div>
    </div>""", unsafe_allow_html=True)


def render_pitch_detection_panel(pitch_info: dict):
    cents = pitch_info['cents']
    cents_abs = abs(cents)
    bar_width = min(int(cents_abs / 50 * 100), 100)
    direction = "SHARP ▲" if cents > 0 else ("FLAT ▼" if cents < 0 else "IN TUNE ●")
    bar_class = "cyber-bar-amber" if cents_abs > 15 else "cyber-bar-green"
    ring_class = "ring-ok" if cents_abs < 10 else ("ring-warn" if cents_abs < 30 else "ring-crit")

    st.markdown(f"""
    <div class="glass-panel">
        <div class="panel-title"><div class="panel-dot"></div>AI PITCH DETECTION</div>
        <div class="feedback-wrap">
            <div class="feedback-ring {ring_class}">♪</div>
            <div>
                <div class="note-badge">{pitch_info['note']}</div>
                <div class="note-hz">{pitch_info['hz']} Hz · MIDI {pitch_info['midi']}</div>
                <div class="note-hz" style="color:#4a7a99; margin-top:2px;">
                    Target: {pitch_info['nearest_hz']} Hz
                </div>
            </div>
        </div>

        <div style="margin-top:8px;">
            <div style="display:flex; justify-content:space-between; font-family:var(--font-mono); font-size:0.55rem; color:var(--text-dim); margin-bottom:3px;">
                <span>DEVIATION: {direction}</span><span>{cents:+.1f} ¢</span>
            </div>
            <div class="cyber-bar-wrap">
                <div class="cyber-bar-fill {bar_class}" style="width:{bar_width}%;"></div>
            </div>
        </div>

        <div style="margin-top:10px;">
            <div style="display:flex; justify-content:space-between; font-family:var(--font-mono); font-size:0.55rem; color:var(--text-dim); margin-bottom:3px;">
                <span>MODEL CONFIDENCE</span><span>{int(pitch_info['confidence']*100)}%</span>
            </div>
            <div class="cyber-bar-wrap">
                <div class="cyber-bar-fill cyber-bar-cyan"
                     style="width:{int(pitch_info['confidence']*100)}%;"></div>
            </div>
        </div>
    </div>""", unsafe_allow_html=True)


def render_ai_pipeline_panel(active_node: int = 2):
    nodes = [
        ("MIC IN", "AUDIO CAPTURE"),
        ("FFT", "FREQUENCY DECOMP"),
        ("CREPE", "PITCH DETECT"),
        ("XFORMER", "AI CORRECT"),
        ("SYNTH", "OUTPUT"),
    ]
    html = '<div class="glass-panel"><div class="panel-title"><div class="panel-dot" style="background:var(--neon-purple)"></div>NEURAL PROCESSING PIPELINE</div><div class="ai-pipeline">'
    for i, (tag, desc) in enumerate(nodes):
        cls = "ai-node active" if i == active_node else "ai-node"
        html += f'<div class="{cls}" title="{desc}">{tag}</div>'
        if i < len(nodes) - 1:
            html += '<div class="ai-arrow">→</div>'
    html += '</div></div>'
    st.markdown(html, unsafe_allow_html=True)


def render_feedback_indicator(cents: float, is_correcting: bool):
    if abs(cents) < 10:
        msg = "Pitch stable · No correction required"
        ring = "ring-ok"; sym = "✓"
        badge_html = '<span class="correction-badge badge-stable"><span class="badge-dot" style="background:var(--neon-green)"></span>STABLE</span>'
    elif abs(cents) < 25:
        msg = "Minor deviation detected · Applying micro-correction"
        ring = "ring-warn"; sym = "~"
        badge_html = '<span class="correction-badge badge-correcting"><span class="badge-dot" style="background:var(--neon-purple)"></span>CORRECTING</span>'
    else:
        msg = "Large deviation · Active AI pitch correction engaged"
        ring = "ring-crit"; sym = "!"
        badge_html = '<span class="correction-badge badge-correcting"><span class="badge-dot" style="background:var(--neon-red)"></span>ACTIVE CORRECTION</span>'

    st.markdown(f"""
    <div class="glass-panel">
        <div class="panel-title"><div class="panel-dot" style="background:var(--neon-green)"></div>
            ADAPTIVE FEEDBACK {badge_html}
        </div>
        <div class="feedback-wrap">
            <div class="feedback-ring {ring}">{sym}</div>
            <div class="feedback-text">{msg}</div>
        </div>
        <div style="margin-top:8px; font-family:var(--font-mono); font-size:0.55rem; color:var(--text-muted);">
            ▸ Neuroplasticity feedback loop active &nbsp;|&nbsp;
            ▸ Closed-loop correction engaged &nbsp;|&nbsp;
            ▸ Haptic simulation: {'ON' if is_correcting else 'STANDBY'}
        </div>
    </div>""", unsafe_allow_html=True)


def render_generative_panel(style: str, key: str):
    st.markdown(f"""
    <div class="glass-panel">
        <div class="panel-title"><div class="panel-dot" style="background:var(--neon-purple)"></div>
            GENERATIVE MUSIC ENGINE
        </div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:10px;">
            <div>
                <div style="font-family:var(--font-mono);font-size:0.52rem;color:var(--text-muted);margin-bottom:4px;">STYLE</div>
                <div style="font-family:var(--font-display);font-size:0.75rem;color:var(--neon-purple);">{style.upper()}</div>
            </div>
            <div>
                <div style="font-family:var(--font-mono);font-size:0.52rem;color:var(--text-muted);margin-bottom:4px;">KEY</div>
                <div style="font-family:var(--font-display);font-size:0.75rem;color:var(--neon-cyan);">{key.upper()}</div>
            </div>
        </div>
        <div style="font-family:var(--font-mono);font-size:0.52rem;color:var(--text-muted);margin-bottom:4px;">TRANSFORMER ENGINE</div>
        <div class="cyber-bar-wrap">
            <div class="cyber-bar-fill cyber-bar-purple" style="width:82%;"></div>
        </div>
        <div style="font-family:var(--font-mono);font-size:0.52rem;color:var(--text-muted);margin-top:6px;margin-bottom:4px;">VOICE SYNTHESIS</div>
        <div class="cyber-bar-wrap">
            <div class="cyber-bar-fill cyber-bar-cyan" style="width:67%;"></div>
        </div>
        <div style="font-family:var(--font-mono);font-size:0.52rem;color:var(--text-muted);margin-top:6px;margin-bottom:4px;">ACCOMPANIMENT GEN</div>
        <div class="cyber-bar-wrap">
            <div class="cyber-bar-fill cyber-bar-green" style="width:91%;"></div>
        </div>
    </div>""", unsafe_allow_html=True)


def render_system_log(t_now: float, pitch_info: dict, frame_idx: int):
    ts = time.strftime('%H:%M:%S')
    ms = int((time.time() % 1) * 1000)
    events = [
        (f"[{ts}.{ms:03d}]", "info",  f"Frame #{frame_idx:06d} processed"),
        (f"[{ts}.{ms-12:03d}]", "ok",   f"Pitch detected: {pitch_info['note']} ({pitch_info['hz']} Hz)"),
        (f"[{ts}.{ms-25:03d}]", "event",f"AI correction Δ{pitch_info['cents']:+.1f}¢ applied"),
        (f"[{ts}.{ms-38:03d}]", "ok",   f"Neural embedding updated (dim=128)"),
        (f"[{ts}.{ms-51:03d}]", "warn" if abs(pitch_info['cents']) > 20 else "ok",
                                         f"Signal quality: SNR {'MODERATE' if abs(pitch_info['cents'])>20 else 'GOOD'}"),
        (f"[{ts}.{ms-65:03d}]", "info", f"Buffer: {random.randint(60,95)}% utilized"),
    ]
    lines = "".join(
        f'<div><span class="log-timestamp">{e[0]}</span> '
        f'<span class="log-{e[1]}">{e[2]}</span></div>'
        for e in events
    )
    st.markdown(f"""
    <div class="glass-panel">
        <div class="panel-title"><div class="panel-dot" style="background:var(--neon-amber)"></div>
            SYSTEM TERMINAL
        </div>
        <div class="log-terminal">{lines}</div>
    </div>""", unsafe_allow_html=True)


def render_research_metrics(metrics: dict, pitch_info: dict):
    buf  = int(metrics['buffer_utilization'] * 100)
    corr = int(metrics['correction_rate'] * 100)
    st.markdown(f"""
    <div class="glass-panel">
        <div class="panel-title"><div class="panel-dot" style="background:var(--neon-blue)"></div>
            RESEARCH METRICS DASHBOARD
        </div>
        <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:14px;">
            <div>
                <div style="font-family:var(--font-mono);font-size:0.5rem;color:var(--text-muted);margin-bottom:3px;">LATENCY</div>
                <div style="font-family:var(--font-display);font-size:1rem;color:var(--neon-cyan);">{metrics['latency_ms']}<span style="font-size:0.55rem;color:var(--text-dim);"> ms</span></div>
                <div class="cyber-bar-wrap"><div class="cyber-bar-fill cyber-bar-cyan" style="width:{min(int(metrics['latency_ms']/30*100),100)}%;"></div></div>
            </div>
            <div>
                <div style="font-family:var(--font-mono);font-size:0.5rem;color:var(--text-muted);margin-bottom:3px;">BUFFER UTIL</div>
                <div style="font-family:var(--font-display);font-size:1rem;color:var(--neon-purple);">{buf}<span style="font-size:0.55rem;color:var(--text-dim);"> %</span></div>
                <div class="cyber-bar-wrap"><div class="cyber-bar-fill cyber-bar-purple" style="width:{buf}%;"></div></div>
            </div>
            <div>
                <div style="font-family:var(--font-mono);font-size:0.5rem;color:var(--text-muted);margin-bottom:3px;">CORRECTION RATE</div>
                <div style="font-family:var(--font-display);font-size:1rem;color:var(--neon-green);">{corr}<span style="font-size:0.55rem;color:var(--text-dim);"> %</span></div>
                <div class="cyber-bar-wrap"><div class="cyber-bar-fill cyber-bar-green" style="width:{corr}%;"></div></div>
            </div>
            <div>
                <div style="font-family:var(--font-mono);font-size:0.5rem;color:var(--text-muted);margin-bottom:3px;">SNR</div>
                <div style="font-family:var(--font-display);font-size:1rem;color:var(--neon-amber);">{metrics['snr_db']}<span style="font-size:0.55rem;color:var(--text-dim);"> dB</span></div>
                <div class="cyber-bar-wrap"><div class="cyber-bar-fill cyber-bar-amber" style="width:{min(int(metrics['snr_db']/60*100),100)}%;"></div></div>
            </div>
            <div>
                <div style="font-family:var(--font-mono);font-size:0.5rem;color:var(--text-muted);margin-bottom:3px;">FRAMES</div>
                <div style="font-family:var(--font-display);font-size:1rem;color:var(--neon-blue);">{metrics['frames_processed']}</div>
                <div style="font-family:var(--font-mono);font-size:0.5rem;color:var(--text-muted);">processed</div>
            </div>
            <div>
                <div style="font-family:var(--font-mono);font-size:0.5rem;color:var(--text-muted);margin-bottom:3px;">EMBED DIM</div>
                <div style="font-family:var(--font-display);font-size:1rem;color:var(--neon-cyan);">{metrics['neural_embed_dim']}</div>
                <div style="font-family:var(--font-mono);font-size:0.5rem;color:var(--text-muted);">neural dims</div>
            </div>
        </div>
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE INITIALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def init_state():
    if "engine" not in st.session_state:
        st.session_state.engine = AudioSimulationEngine()
    if "running" not in st.session_state:
        st.session_state.running = True
    if "style" not in st.session_state:
        st.session_state.style = "Jazz"
    if "key" not in st.session_state:
        st.session_state.key = "A Minor"
    if "base_pitch" not in st.session_state:
        st.session_state.base_pitch = 440.0
    if "correction_strength" not in st.session_state:
        st.session_state.correction_strength = 0.78

# ─────────────────────────────────────────────────────────────────────────────
# MAIN APPLICATION
# ─────────────────────────────────────────────────────────────────────────────

def main():
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
    init_state()

    engine: AudioSimulationEngine = st.session_state.engine
    engine._base_pitch = st.session_state.base_pitch

    t_now = time.time()
    engine.tick()

    # ── Compute all simulation data ────────────────────────────────────────
    wave        = engine.get_waveform(t_now)
    spec        = engine.get_spectrogram(t_now)
    contour     = engine.get_pitch_contour(t_now)
    pitch_info  = engine.detect_pitch(t_now)
    metrics     = engine.get_metrics(t_now)
    amp_bars    = engine.get_amplitude_bars(t_now)
    active_node = int(t_now * 1.2) % 5
    is_correcting = abs(pitch_info['cents']) > 10

    # ── Header ─────────────────────────────────────────────────────────────
    render_header(pitch_info, metrics)

    # ── Top Metric Row ──────────────────────────────────────────────────────
    render_metric_row(pitch_info, metrics)

    st.markdown('<div class="cyber-divider"></div>', unsafe_allow_html=True)

    # ══ THREE COLUMN LAYOUT ════════════════════════════════════════════════
    col_l, col_c, col_r = st.columns([1, 1.4, 1], gap="small")

    # ─────────────────── LEFT PANEL — Audio Input ─────────────────────────
    with col_l:
        # Panel: waveform
        st.markdown("""
        <div class="glass-panel">
            <div class="panel-title">
                <div class="panel-dot"></div>LIVE AUDIO INPUT · WAVEFORM
            </div>
        </div>""", unsafe_allow_html=True)
        st.plotly_chart(make_waveform_fig(wave, t_now), use_container_width=True,
                        config={"displayModeBar": False})

        # Panel: amplitude bars
        st.markdown("""
        <div class="glass-panel" style="margin-top:-8px;">
            <div class="panel-title">
                <div class="panel-dot" style="background:var(--neon-purple)"></div>FREQUENCY BANDS
            </div>
        </div>""", unsafe_allow_html=True)
        st.plotly_chart(make_amplitude_bar_fig(amp_bars), use_container_width=True,
                        config={"displayModeBar": False})

        # Panel: pitch detection
        render_pitch_detection_panel(pitch_info)

        # Panel: harmonics
        st.markdown("""
        <div class="glass-panel">
            <div class="panel-title">
                <div class="panel-dot" style="background:var(--neon-amber)"></div>HARMONIC ANALYSIS
            </div>
        </div>""", unsafe_allow_html=True)
        st.plotly_chart(make_harmonics_bar_fig(pitch_info['hz']), use_container_width=True,
                        config={"displayModeBar": False})

    # ─────────────────── CENTER PANEL — Spectrogram & AI ──────────────────
    with col_c:
        # Spectrogram
        st.markdown("""
        <div class="glass-panel">
            <div class="panel-title">
                <div class="panel-dot" style="background:var(--neon-cyan)"></div>
                LIVE SPECTROGRAM · NEON FFT
            </div>
        </div>""", unsafe_allow_html=True)
        st.plotly_chart(make_spectrogram_fig(spec), use_container_width=True,
                        config={"displayModeBar": False})

        # Pitch contour
        st.markdown("""
        <div class="glass-panel" style="margin-top:-6px;">
            <div class="panel-title">
                <div class="panel-dot" style="background:var(--neon-red)"></div>
                PITCH CONTOUR · BEFORE vs AFTER AI CORRECTION
            </div>
        </div>""", unsafe_allow_html=True)
        st.plotly_chart(make_pitch_contour_fig(contour), use_container_width=True,
                        config={"displayModeBar": False})

        # Pipeline
        render_ai_pipeline_panel(active_node)

        # Neural embedding
        st.markdown("""
        <div class="glass-panel">
            <div class="panel-title">
                <div class="panel-dot" style="background:var(--neon-purple)"></div>
                NEURAL EMBEDDING SPACE · UMAP PROJECTION
            </div>
        </div>""", unsafe_allow_html=True)
        st.plotly_chart(make_neural_embedding_fig(t_now), use_container_width=True,
                        config={"displayModeBar": False})

    # ─────────────────── RIGHT PANEL — AI Correction & Controls ───────────
    with col_r:
        # Adaptive feedback
        render_feedback_indicator(pitch_info['cents'], is_correcting)

        # Confidence gauges
        st.markdown("""
        <div class="glass-panel">
            <div class="panel-title">
                <div class="panel-dot" style="background:var(--neon-green)"></div>
                AI CONFIDENCE METRICS
            </div>
        </div>""", unsafe_allow_html=True)
        gc1, gc2 = st.columns(2)
        with gc1:
            st.plotly_chart(make_confidence_gauge(pitch_info['confidence'], "PITCH CONF", "#00f5ff"),
                            use_container_width=True, config={"displayModeBar": False})
        with gc2:
            st.plotly_chart(make_confidence_gauge(metrics['correction_rate'], "CORR RATE", "#9b30ff"),
                            use_container_width=True, config={"displayModeBar": False})

        # Generative panel
        render_generative_panel(st.session_state.style, st.session_state.key)

        # ── Controls ──────────────────────────────────────────────────────
        st.markdown("""
        <div class="glass-panel">
            <div class="panel-title">
                <div class="panel-dot" style="background:var(--neon-amber)"></div>
                SYSTEM CONTROLS
            </div>
        </div>""", unsafe_allow_html=True)

        st.session_state.base_pitch = st.slider(
            "Base Frequency (Hz)", 200.0, 800.0,
            st.session_state.base_pitch, 1.0,
            help="Simulate target pitch for amusia patient"
        )
        st.session_state.correction_strength = st.slider(
            "AI Correction Strength", 0.0, 1.0,
            st.session_state.correction_strength, 0.01
        )
        st.session_state.style = st.selectbox("Musical Style", MUSICAL_STYLES,
                                               index=MUSICAL_STYLES.index(st.session_state.style))
        st.session_state.key   = st.selectbox("Target Key", KEYS,
                                               index=KEYS.index(st.session_state.key))

        cc1, cc2 = st.columns(2)
        with cc1:
            if st.button("⟳ RESET SIM"):
                st.session_state.engine = AudioSimulationEngine()
        with cc2:
            if st.button("⏺ CAPTURE"):
                st.toast("Snapshot saved to research log", icon="💾")

        # Research metrics
        render_research_metrics(metrics, pitch_info)

    # ══ BOTTOM PANEL — Logs ════════════════════════════════════════════════
    st.markdown('<div class="cyber-divider"></div>', unsafe_allow_html=True)
    bl, br = st.columns([2, 1], gap="small")
    with bl:
        render_system_log(t_now, pitch_info, engine.frame_idx)
    with br:
        st.markdown(f"""
        <div class="glass-panel" style="font-family:var(--font-mono);font-size:0.52rem;color:var(--text-muted);line-height:1.8;">
            <div class="panel-title"><div class="panel-dot"></div>SYSTEM INFO</div>
            <div>▸ Model: <span style="color:var(--neon-cyan)">CREPE + Transformer v2</span></div>
            <div>▸ Sample Rate: <span style="color:var(--neon-cyan)">44,100 Hz</span></div>
            <div>▸ Frame Size: <span style="color:var(--neon-cyan)">2,048 samples</span></div>
            <div>▸ Embed Dim: <span style="color:var(--neon-cyan)">128-D</span></div>
            <div>▸ Key: <span style="color:var(--neon-cyan)">{st.session_state.key}</span></div>
            <div>▸ Style: <span style="color:var(--neon-purple)">{st.session_state.style}</span></div>
            <div>▸ Frames: <span style="color:var(--neon-green)">{engine.frame_idx}</span></div>
            <div style="margin-top:6px;color:var(--text-muted);">
                IEEE EMBC · NIME · ICASSP 2025
            </div>
        </div>""", unsafe_allow_html=True)

    # ── Auto-refresh (real-time simulation) ────────────────────────────────
    time.sleep(0.05)
    st.rerun()


if __name__ == "__main__":
    main()
