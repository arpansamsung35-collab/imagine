"""Synthesize subtle built-in gaming BGM loops and soft whoosh SFX if missing."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import soundfile as sf

from app.paths import get_app_data_dir, get_bundle_root

SAMPLE_RATE = 44100


def _ensure_bgm_dir() -> Path:
    """Return writable bgm folder (assets/bgm in dev, AppData when frozen read-only)."""
    bundle_bgm = get_bundle_root() / "assets" / "bgm"
    if bundle_bgm.is_dir():
        required = ("lofi_chill.wav", "soft_synth.wav", "clean_pad.wav", "whoosh_sfx.wav")
        if all((bundle_bgm / f).is_file() for f in required):
            return bundle_bgm
    try:
        bundle_bgm.mkdir(parents=True, exist_ok=True)
        if os.access(bundle_bgm, os.W_OK):
            return bundle_bgm
    except OSError:
        pass
    data_bgm = get_app_data_dir() / "bgm"
    data_bgm.mkdir(parents=True, exist_ok=True)
    return data_bgm


def _soft_envelope(length: int, sr: int, fade_sec: float = 0.04) -> np.ndarray:
    """Smooth attack/release envelope to eliminate clicks on loop edges."""
    env = np.ones(length, dtype=np.float32)
    fade = min(length // 2, int(fade_sec * sr))
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        env[:fade] = ramp
        env[-fade:] = ramp[::-1]
    return env


def _lowpass_simple(audio: np.ndarray, cutoff_ratio: float = 0.08) -> np.ndarray:
    """Gentle 1-pole low-pass filter for warm lo-fi/pad texture."""
    out = np.empty_like(audio)
    alpha = float(np.clip(cutoff_ratio, 0.005, 0.9))
    prev = np.zeros(audio.shape[1], dtype=np.float32)
    for i in range(audio.shape[0]):
        prev = prev + alpha * (audio[i] - prev)
        out[i] = prev
    return out


def _build_lofi_loop(duration: float = 16.0) -> np.ndarray:
    """Warm minor-7th lo-fi chill chord progression + subtle pulse."""
    n = int(duration * SAMPLE_RATE)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    stereo = np.zeros((n, 2), dtype=np.float32)

    chords = [
        [220.00, 261.63, 329.63, 392.00],  # Am7
        [174.61, 220.00, 261.63, 329.63],  # Fmaj7
        [196.00, 246.94, 293.66, 349.23],  # G6
        [164.81, 196.00, 246.94, 293.66],  # Em7
    ]
    bar_len = n // len(chords)

    for idx, freqs in enumerate(chords):
        s0 = idx * bar_len
        s1 = n if idx == len(chords) - 1 else (idx + 1) * bar_len
        seg_t = t[s0:s1] - t[s0]
        env = _soft_envelope(s1 - s0, SAMPLE_RATE, fade_sec=0.35)
        pad = np.zeros(s1 - s0, dtype=np.float32)
        for j, f in enumerate(freqs):
            pad += 0.14 * np.sin(2.0 * np.pi * f * seg_t)
            pad += 0.04 * np.sin(2.0 * np.pi * (f * 1.003) * seg_t + j * 0.4)
        # Gentle stereo shimmer
        stereo[s0:s1, 0] += pad * env * (0.94 + 0.06 * np.sin(2.0 * np.pi * 0.25 * seg_t))
        stereo[s0:s1, 1] += pad * env * (0.94 + 0.06 * np.cos(2.0 * np.pi * 0.25 * seg_t))

    # Subtle muted beat thump every 0.5s
    beat_samples = int(0.5 * SAMPLE_RATE)
    for b in range(0, n, beat_samples):
        hit_len = min(int(0.09 * SAMPLE_RATE), n - b)
        ht = np.arange(hit_len, dtype=np.float32) / SAMPLE_RATE
        kick = 0.09 * np.sin(2.0 * np.pi * (52.0 + 45.0 * np.exp(-35.0 * ht)) * ht) * np.exp(-26.0 * ht)
        stereo[b : b + hit_len, 0] += kick
        stereo[b : b + hit_len, 1] += kick

    warm = _lowpass_simple(stereo, cutoff_ratio=0.18)
    # Soft saturation + high RMS master so BGM remains warm & clearly audible after ducking
    warm = np.tanh(warm * 2.4)
    peak = float(np.max(np.abs(warm))) or 1.0
    return (warm / peak * 0.88) * _soft_envelope(n, SAMPLE_RATE, fade_sec=0.05)[:, None]


def _build_synth_loop(duration: float = 16.0) -> np.ndarray:
    """Subtle clean synthwave arpeggio + warm sub bass."""
    n = int(duration * SAMPLE_RATE)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    stereo = np.zeros((n, 2), dtype=np.float32)

    roots = [110.0, 87.31, 98.0, 82.41]  # A2, F2, G2, E2
    bar_len = n // len(roots)
    step_len = bar_len // 8

    for idx, root in enumerate(roots):
        s0 = idx * bar_len
        s1 = n if idx == len(roots) - 1 else (idx + 1) * bar_len
        seg_t = t[s0:s1] - t[s0]
        bass = 0.16 * np.sin(2.0 * np.pi * root * seg_t) * _soft_envelope(s1 - s0, SAMPLE_RATE, 0.08)
        stereo[s0:s1, 0] += bass
        stereo[s0:s1, 1] += bass

        arp = [root * 2, root * 3, root * 4, root * 3]
        for step in range(8):
            a0 = s0 + step * step_len
            a1 = min(s1, a0 + step_len)
            if a1 <= a0:
                continue
            nt = (np.arange(a1 - a0, dtype=np.float32) / SAMPLE_RATE)
            f = arp[step % len(arp)]
            note = 0.07 * np.sin(2.0 * np.pi * f * nt) * np.exp(-9.0 * nt)
            pan = 0.38 if step % 2 == 0 else 0.62
            stereo[a0:a1, 0] += note * (1.0 - pan)
            stereo[a0:a1, 1] += note * pan

    warm = _lowpass_simple(stereo, cutoff_ratio=0.24)
    warm = np.tanh(warm * 2.2)
    peak = float(np.max(np.abs(warm))) or 1.0
    return (warm / peak * 0.86) * _soft_envelope(n, SAMPLE_RATE, fade_sec=0.05)[:, None]


def _build_ambient_loop(duration: float = 16.0) -> np.ndarray:
    """Airy ambient gaming background pad."""
    n = int(duration * SAMPLE_RATE)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    freqs = [130.81, 196.00, 246.94, 293.66, 392.00]  # Cmaj9
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)

    for i, f in enumerate(freqs):
        mod_l = 0.55 + 0.45 * np.sin(2.0 * np.pi * (0.0625 * (i + 1)) * t)
        mod_r = 0.55 + 0.45 * np.cos(2.0 * np.pi * (0.0625 * (i + 1)) * t)
        left += 0.11 * mod_l * np.sin(2.0 * np.pi * f * t)
        right += 0.11 * mod_r * np.sin(2.0 * np.pi * (f * 1.002) * t)

    stereo = np.stack([left, right], axis=1)
    stereo = np.tanh(stereo * 2.2)
    peak = float(np.max(np.abs(stereo))) or 1.0
    return (stereo / peak * 0.84) * _soft_envelope(n, SAMPLE_RATE, fade_sec=0.25)[:, None]


def _build_whoosh_sfx(duration: float = 0.24) -> np.ndarray:
    """Soft band-swept transition whoosh SFX for jump cuts."""
    n = int(duration * SAMPLE_RATE)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    env = np.maximum(0.0, np.sin(np.pi * t)) ** 1.8
    # Sweep low-pass coefficient cleanly
    out = np.zeros((n, 2), dtype=np.float32)
    prev = 0.0
    for i in range(n):
        cutoff = 0.03 + 0.22 * np.sin(np.pi * t[i])
        prev = prev + cutoff * (noise[i] - prev)
        val = prev * env[i] * 0.36
        out[i, 0] = val
        out[i, 1] = val
    return out


def ensure_built_in_audio() -> dict[str, Path]:
    """Generate built-in BGM tracks and whoosh SFX if missing and return paths."""
    bgm_dir = _ensure_bgm_dir()
    tracks = {
        "lofi": bgm_dir / "lofi_chill.wav",
        "synth": bgm_dir / "soft_synth.wav",
        "ambient": bgm_dir / "clean_pad.wav",
        "whoosh": bgm_dir / "whoosh_sfx.wav",
    }
    builders = {
        "lofi": _build_lofi_loop,
        "synth": _build_synth_loop,
        "ambient": _build_ambient_loop,
        "whoosh": _build_whoosh_sfx,
    }
    for key, path in tracks.items():
        regen = not path.is_file()
        if not regen and key != "whoosh":
            try:
                existing, _ = sf.read(str(path), dtype="float32")
                if existing.size == 0 or float(np.max(np.abs(existing))) < 0.65:
                    regen = True
            except Exception:
                regen = True
        if regen:
            data = builders[key]()
            sf.write(str(path), data, SAMPLE_RATE, subtype="PCM_16")
    return tracks
