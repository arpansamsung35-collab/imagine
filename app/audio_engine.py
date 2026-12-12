"""RTX Studio Voice cleanup, Demucs/multi-track voice isolation, BGM ducking, and whoosh SFX."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np

from app.bgm_assets import ensure_built_in_audio
from app.paths import get_ai_env_dir, resolve_binary


def _run_ffmpeg(args: list[str]) -> None:
    """Execute FFmpeg quietly and raise readable diagnostics on failure."""
    ffmpeg = resolve_binary("ffmpeg")
    proc = subprocess.run(
        [ffmpeg, "-y", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg audio error: {proc.stderr[-500:]}")


def _ai_pack_python() -> Path | None:
    p = get_ai_env_dir() / "venv" / "Scripts" / "python.exe"
    return p if p.is_file() else None


def _try_neural_studio_voice(wav_in: Path, wav_out: Path) -> bool:
    """Run DeepFilterNet inside modular CUDA AI pack if installed."""
    ai_py = _ai_pack_python()
    if not ai_py:
        return False
    script = (
        "from df.enhance import enhance, init_df, load_audio, save_audio; "
        "import sys; "
        "model, df_state, _ = init_df(); "
        "audio, _ = load_audio(sys.argv[1], sr=df_state.sr()); "
        "enh = enhance(model, df_state, audio); "
        "save_audio(sys.argv[2], enh, df_state.sr())"
    )
    res = subprocess.run(
        [str(ai_py), "-c", script, str(wav_in), str(wav_out)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return res.returncode == 0 and wav_out.is_file()


def _try_demucs_vocals(wav_in: Path, work_dir: Path) -> tuple[Path | None, Path | None]:
    """Run Demucs CUDA stem separation if modular pack is installed, returning (vocals, no_vocals)."""
    ai_py = _ai_pack_python()
    if not ai_py:
        return None, None
    out_dir = work_dir / "demucs_out"
    res = subprocess.run(
        [str(ai_py), "-m", "demucs", "--two-stems=vocals", "-o", str(out_dir), str(wav_in)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if res.returncode != 0:
        return None, None
    vocals = next(out_dir.rglob("vocals.wav"), None)
    other = next(out_dir.rglob("no_vocals.wav"), None)
    return vocals, other


def extract_speech_source(
    edited_video: Path,
    work_dir: Path,
    audio_tracks: int,
    use_demucs: bool,
    use_rtx_voice: bool,
    voice_strength: int,
    noise_mode: str = "standard",
) -> tuple[Path, Path | None]:
    """
    Prepare a clean 48kHz stereo voice track (plus optional game-only bed for re-mixing)
    with explicit Background Noise Suppression (off / standard / aggressive / neural)
    and optional Studio Voice EQ/leveling.
    """
    raw_main = work_dir / "audio_raw_main.wav"
    clean_voice = work_dir / "audio_voice_clean.wav"
    game_bed: Path | None = None

    if audio_tracks >= 2:
        # Multi-track OBS/ShadowPlay: Stream 0 = Game, Stream 1 = Mic in a single FFmpeg demux pass
        game_wav = work_dir / "audio_track_game.wav"
        mic_wav = work_dir / "audio_track_mic.wav"
        _run_ffmpeg([
            "-i", str(edited_video),
            "-map", "0:a:0", "-ar", "48000", "-ac", "2", str(game_wav),
            "-map", "0:a:1", "-ar", "48000", "-ac", "2", str(mic_wav),
        ])
        raw_main = mic_wav
        game_bed = game_wav
    elif audio_tracks == 1:
        _run_ffmpeg(["-i", str(edited_video), "-map", "0:a:0", "-ar", "48000", "-ac", "2", str(raw_main)])
        if use_demucs:
            voc, other = _try_demucs_vocals(raw_main, work_dir)
            if voc and voc.is_file():
                raw_main = voc
                game_bed = other
    else:
        # Silent source clip: generate silent stereo audio matching clip duration
        _run_ffmpeg([
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-i", str(edited_video), "-map", "0:a", "-shortest", str(clean_voice),
        ])
        return clean_voice, None

    mode = (noise_mode or "standard").strip().lower()
    if mode not in ("off", "standard", "aggressive", "neural"):
        mode = "standard"

    if mode == "off" and not use_rtx_voice:
        return raw_main, game_bed

    # Neural CUDA cleanup (DeepFilterNet) only when explicitly chosen or when Studio Voice + neural
    if mode == "neural" and _try_neural_studio_voice(raw_main, clean_voice):
        return clean_voice, game_bed

    strength = max(10, min(100, int(voice_strength))) / 100.0
    filters: list[str] = []

    if mode == "standard":
        nr = round(10.0 + 14.0 * strength, 1)
        nf = round(-38.0 + 10.0 * strength, 1)
        gate_std = round(0.012 + 0.014 * strength, 4)
        filters.extend([
            "highpass=f=85",
            f"afftdn=nr={nr}:nf={nf}:tn=1:tr=1",
            f"agate=threshold={gate_std}:range=0.38:ratio=2.5:knee=4:attack=10:release=180",
        ])
    elif mode in ("aggressive", "neural"):
        nl_s = round(0.015 + 0.045 * strength, 4)
        nr = round(min(36.0, 16.0 + 18.0 * strength), 1)
        nf = round(-34.0 + 12.0 * strength, 1)
        gate_agg = round(0.020 + 0.026 * strength, 4)
        filters.extend([
            "highpass=f=95",
            "lowpass=f=13800",
            f"anlmdn=s={nl_s}:p=0.004:r=0.012:m=15",
            f"afftdn=nr={nr}:nf={nf}:tn=1:tr=1",
            f"agate=threshold={gate_agg}:range=0.14:ratio=4:knee=3:attack=6:release=150",
        ])
    else:
        filters.append("highpass=f=70")

    if use_rtx_voice:
        comp_ratio = round(2.2 + 2.0 * strength, 1)
        filters.extend([
            "equalizer=f=180:t=q:w=1.2:g=1.8",
            "equalizer=f=3200:t=q:w=1.4:g=2.4",
            f"acompressor=threshold=-18dB:ratio={comp_ratio}:attack=8:release=140:makeup=2",
            "loudnorm=I=-16:TP=-1.5:LRA=10",
        ])

    af = ",".join(filters)
    _run_ffmpeg(["-i", str(raw_main), "-af", af, "-ar", "48000", "-ac", "2", str(clean_voice)])
    return clean_voice, game_bed


def _merge_speech_ranges(
    ranges: list[tuple[float, float]],
    pad_before: float = 0.14,
    pad_after: float = 0.24,
    merge_gap: float = 0.35,
    max_dur: float | None = None,
) -> list[tuple[float, float]]:
    """Pad and merge adjacent spoken dialogue intervals."""
    cleaned: list[tuple[float, float]] = []
    for raw_s, raw_e in ranges:
        s = max(0.0, float(raw_s) - pad_before)
        e = float(raw_e) + pad_after
        if max_dur is not None:
            e = min(float(max_dur), e)
        if e > s + 0.05:
            cleaned.append((s, e))
    if not cleaned:
        return []
    cleaned.sort()
    merged: list[tuple[float, float]] = [cleaned[0]]
    for s, e in cleaned[1:]:
        ps, pe = merged[-1]
        if s <= pe + merge_gap:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _read_wav_pcm16(wav_path: Path) -> tuple[np.ndarray, int, int]:
    """Read a 16-bit PCM WAV into float32 shape (frames, channels)."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        samples = samples.reshape(-1, ch)
    else:
        samples = samples.reshape(-1, 1)
    return samples, sr, ch


def _write_wav_pcm16(wav_path: Path, samples: np.ndarray, sr: int) -> None:
    """Write float32 audio (frames, channels) to 16-bit PCM WAV."""
    arr = samples if samples.ndim == 2 else samples.reshape(-1, 1)
    pcm = np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(arr.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())


def detect_dialogue_ranges(
    voice_wav: Path,
    work_dir: Path,
    pre_ranges: list[tuple[float, float]] | None = None,
) -> list[tuple[float, float]]:
    """Detect spoken dialogue intervals using offline Silero VAD with vocal-band RMS fallback."""
    detected: list[tuple[float, float]] = list(pre_ranges or [])
    mono: np.ndarray | None = None
    sr = 16000
    if voice_wav.suffix.lower() == ".wav":
        try:
            raw_samples, raw_sr, _ = _read_wav_pcm16(voice_wav)
            if raw_sr >= 16000 and raw_sr % 16000 == 0 and len(raw_samples) > 0:
                m_src = raw_samples.mean(axis=1)
                factor = raw_sr // 16000
                if factor == 1:
                    mono = m_src.astype(np.float32, copy=False)
                else:
                    usable = (len(m_src) // factor) * factor
                    mono = m_src[:usable].reshape(-1, factor).mean(axis=1).astype(np.float32) if usable > 0 else np.zeros(0, dtype=np.float32)
        except Exception:
            mono = None

    if mono is None:
        vad_wav = work_dir / "_vad_16k.wav"
        _run_ffmpeg(["-i", str(voice_wav), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(vad_wav)])
        samples, sr, _ = _read_wav_pcm16(vad_wav)
        mono = samples[:, 0]

    dur = len(mono) / float(sr) if sr > 0 else 0.0
    if dur <= 0.05:
        return _merge_speech_ranges(detected)

    used_silero = False
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        vad_opts = VadOptions(
            threshold=0.45,
            min_speech_duration_ms=220,
            min_silence_duration_ms=280,
        )
        ts_list = get_speech_timestamps(mono, vad_options=vad_opts, sampling_rate=16000)
        for seg in ts_list:
            detected.append((seg["start"] / 16000.0, seg["end"] / 16000.0))
        used_silero = True
    except Exception:
        used_silero = False

    if not used_silero:
        band_wav = work_dir / "_vad_band_16k.wav"
        _run_ffmpeg([
            "-i", str(voice_wav),
            "-af", "highpass=f=220,lowpass=f=3200",
            "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
            str(band_wav),
        ])
        b_samples, _, _ = _read_wav_pcm16(band_wav)
        b_mono = b_samples[:, 0]
        hop = 640  # 40ms frames
        n_frames = len(b_mono) // hop
        if n_frames > 0:
            rms = np.sqrt(np.mean(b_mono[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-9)
            floor = float(np.percentile(rms, 25))
            thresh = max(floor * 2.4, 0.028)
            in_speech = False
            start_idx = 0
            for idx, val in enumerate(rms):
                if val >= thresh and not in_speech:
                    in_speech = True
                    start_idx = idx
                elif val < thresh and in_speech:
                    in_speech = False
                    if idx - start_idx >= 4:
                        detected.append((start_idx * 0.04, idx * 0.04))
            if in_speech and n_frames - start_idx >= 4:
                detected.append((start_idx * 0.04, n_frames * 0.04))

    return _merge_speech_ranges(detected, max_dur=dur)


def _apply_dialogue_bgm_envelope(
    bgm_wav: Path,
    out_wav: Path,
    dialogue_ranges: list[tuple[float, float]],
    edit_preset: str = "",
) -> None:
    """Smoothly duck BGM beneath spoken dialogue and lift it during non-speech segments."""
    samples, sr, _ = _read_wav_pcm16(bgm_wav)
    n_samples = len(samples)
    if n_samples == 0 or sr <= 0:
        _write_wav_pcm16(out_wav, samples, sr or 48000)
        return

    preset_norm = (edit_preset or "").strip().lower()
    # Event & Trendy presets push BGM slightly warmer during non-speaking crowd/beat moments
    non_speech_gain = 1.24 if preset_norm in {"event", "trendy", "chill"} else 1.08
    speech_gain = 0.25  # ~ -12 dB dip so voices remain crystal clear

    ctrl_hz = 200
    n_ctrl = max(1, int(np.ceil(n_samples * ctrl_hz / float(sr))))
    target = np.full(n_ctrl, non_speech_gain, dtype=np.float32)
    for start_s, end_s in dialogue_ranges:
        i0 = max(0, int(np.floor(start_s * ctrl_hz)))
        i1 = min(n_ctrl, int(np.ceil(end_s * ctrl_hz)))
        if i1 > i0:
            target[i0:i1] = speech_gain

    # Exponential smoothing: fast attack when someone starts speaking (160ms), gentle release (360ms)
    atk_alpha = 1.0 - float(np.exp(-1.0 / (0.16 * ctrl_hz)))
    rel_alpha = 1.0 - float(np.exp(-1.0 / (0.36 * ctrl_hz)))
    env_ctrl = np.empty(n_ctrl, dtype=np.float32)
    cur = float(target[0])
    for idx in range(n_ctrl):
        tgt = float(target[idx])
        alpha = atk_alpha if tgt < cur else rel_alpha
        cur += (tgt - cur) * alpha
        env_ctrl[idx] = cur

    x_ctrl = np.linspace(0.0, 1.0, n_ctrl, dtype=np.float32)
    x_full = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)
    env_full = np.interp(x_full, x_ctrl, env_ctrl).astype(np.float32)
    _write_wav_pcm16(out_wav, samples * env_full[:, None], sr)


def build_final_audio_mix(
    voice_wav: Path,
    game_bed: Path | None,
    work_dir: Path,
    edited_duration: float,
    bgm_enabled: bool,
    bgm_preset: str,
    custom_bgm_path: str | None,
    bgm_db: float,
    auto_duck: bool,
    transition_timestamps: list[float],
    trans_style: str,
    bleep_ranges: list[tuple[float, float]] | None = None,
    speech_ranges: list[tuple[float, float]] | None = None,
    edit_preset: str = "",
    bgm_start_sec: float = 0.0,
) -> Path:
    """Mix clean voice, optional separated game audio, auto-ducked subtle BGM, bleeps, and cut whooshes."""
    built_in = ensure_built_in_audio()
    base_mix = work_dir / "audio_base_mix.wav"

    if game_bed and game_bed.is_file():
        # Combine enhanced voice with subtle ducking on game explosions
        if auto_duck:
            fc = (
                "[0:a]asplit=2[vmain][vsc];"
                "[1:a][vsc]sidechaincompress=threshold=0.04:ratio=3.5:attack=15:release=220[gduck];"
                "[vmain][gduck]amix=inputs=2:duration=first:normalize=0[out]"
            )
        else:
            fc = "[0:a][1:a]amix=inputs=2:duration=first:weights=1.0 0.85:normalize=0[out]"
        _run_ffmpeg(["-i", str(voice_wav), "-i", str(game_bed), "-filter_complex", fc, "-map", "[out]", str(base_mix)])
    else:
        base_mix = voice_wav

    # Apply profanity bleep masking if requested
    if bleep_ranges:
        bleeped = work_dir / "audio_bleeped.wav"
        mute_expr = "+".join(f"between(t,{s:.2f},{e:.2f})" for s, e in bleep_ranges)
        fc = (
            f"[0:a]volume=0:enable='{mute_expr}'[muted];"
            f"sine=frequency=1000:sample_rate=48000:duration={edited_duration:.2f},"
            f"volume=0.28:enable='{mute_expr}',volume=0:enable='not({mute_expr})'[beep];"
            "[muted][beep]amix=inputs=2:duration=first:normalize=0[out]"
        )
        _run_ffmpeg(["-i", str(base_mix), "-filter_complex", fc, "-map", "[out]", str(bleeped)])
        base_mix = bleeped

    # Mix subtle BGM with auto-ducking & fade in/out
    bgm_source: Path | None = None
    if bgm_enabled:
        if custom_bgm_path and Path(custom_bgm_path).is_file():
            bgm_source = Path(custom_bgm_path)
        elif bgm_preset in built_in:
            bgm_source = built_in[bgm_preset]

    if bgm_source:
        bgm_prepped = work_dir / "audio_bgm_prepped.wav"
        bgm_mixed = work_dir / "audio_bgm_mixed.wav"
        fade_out_start = max(0.0, edited_duration - 1.2)
        # Level & gently normalize BGM so external quiet tracks and built-in loops both remain clearly audible
        adj_db = float(bgm_db) + 4.0
        bgm_vol_filter = (
            f"aresample=48000,aformat=channel_layouts=stereo,"
            f"acompressor=threshold=-20dB:ratio=2.2:attack=12:release=180:makeup=3,"
            f"volume={adj_db:.1f}dB,"
            f"afade=t=in:st=0:d=0.4,"
            f"afade=t=out:st={fade_out_start:.2f}:d=1.2"
        )
        start_offset = max(0.0, float(bgm_start_sec or 0.0))
        bgm_in_args = ["-stream_loop", "-1"]
        if start_offset > 0.05:
            bgm_in_args.extend(["-ss", f"{start_offset:.3f}"])
        _run_ffmpeg([
            *bgm_in_args, "-i", str(bgm_source),
            "-af", bgm_vol_filter,
            "-t", f"{edited_duration:.3f}",
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
            str(bgm_prepped),
        ])

        bgm_to_mix = bgm_prepped
        if auto_duck:
            dialogue_ranges = detect_dialogue_ranges(voice_wav, work_dir, pre_ranges=speech_ranges)
            bgm_enveloped = work_dir / "audio_bgm_enveloped.wav"
            _apply_dialogue_bgm_envelope(bgm_prepped, bgm_enveloped, dialogue_ranges, edit_preset=edit_preset)
            bgm_to_mix = bgm_enveloped

        _run_ffmpeg([
            "-i", str(base_mix),
            "-i", str(bgm_to_mix),
            "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first:normalize=0[out]",
            "-map", "[out]",
            "-t", f"{edited_duration:.3f}",
            str(bgm_mixed),
        ])
        base_mix = bgm_mixed

    # Mix subtle whoosh SFX at dynamic jump-cut transition points
    if transition_timestamps and trans_style not in {"hard", "none", "crossfade", "fade", "fadeblack", "fadegrays", "dissolve"}:
        whoosh_wav = built_in.get("whoosh")
        if whoosh_wav and whoosh_wav.is_file():
            sfx_mixed = work_dir / "audio_sfx_mixed.wav"
            inputs = ["-i", str(base_mix)]
            parts: list[str] = []
            mix_labels = ["[0:a]"]
            for idx, ts in enumerate(transition_timestamps[:16], start=1):
                delay_ms = max(0, int(round((ts - 0.12) * 1000)))
                inputs.extend(["-i", str(whoosh_wav)])
                parts.append(f"[{idx}:a]adelay={delay_ms}|{delay_ms},volume=0.55[sfx{idx}]")
                mix_labels.append(f"[sfx{idx}]")
            parts.append(f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0[out]")
            _run_ffmpeg([*inputs, "-filter_complex", ";".join(parts), "-map", "[out]", str(sfx_mixed)])
            base_mix = sfx_mixed

    final_wav = work_dir / "audio_master.wav"
    _run_ffmpeg(["-i", str(base_mix), "-af", "alimiter=limit=0.95", "-ar", "48000", "-ac", "2", str(final_wav)])
    return final_wav
