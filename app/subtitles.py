"""RTX CUDA Faster-Whisper transcription, Gemini slang polish, profanity censor, and ASS/SRT export."""

from __future__ import annotations

import re
import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np

from app.gemini_client import polish_captions_and_title
from app.paths import resolve_binary

PROFANITY_WORDS = {
    "fuck", "fucking", "fucked", "fucker", "shit", "shitting", "bitch",
    "asshole", "bastard", "dick", "pussy", "cunt", "motherfucker",
}

_WHISPER_CACHE: dict[str, Any] = {}
_WHISPER_LOCK = threading.Lock()
_CUDA_WHISPER_OK: bool | None = None


def _can_use_cuda_whisper() -> bool:
    """Return True only when CTranslate2 sees CUDA AND cublas/cudnn runtime libs load cleanly (cached)."""
    global _CUDA_WHISPER_OK
    if _CUDA_WHISPER_OK is not None:
        return _CUDA_WHISPER_OK
    try:
        import ctypes
        import ctranslate2

        if ctranslate2.get_cuda_device_count() <= 0:
            _CUDA_WHISPER_OK = False
            return False
        for dll in ("cublas64_12.dll", "cudnn_ops64_9.dll"):
            ctypes.WinDLL(dll)
        _CUDA_WHISPER_OK = True
        return True
    except Exception:
        _CUDA_WHISPER_OK = False
        return False


def _get_whisper_model(model_size: str = "base", force_cpu: bool = False):
    """Load and cache faster-whisper model cleanly under lock, preferring CUDA when runtime libs exist."""
    use_cuda = (not force_cpu) and _can_use_cuda_whisper()
    cache_key = f"{model_size}:{'cuda' if use_cuda else 'cpu'}"
    with _WHISPER_LOCK:
        if cache_key in _WHISPER_CACHE:
            return _WHISPER_CACHE[cache_key]

        from faster_whisper import WhisperModel

        if use_cuda:
            try:
                model = WhisperModel(model_size, device="cuda", compute_type="float16")
                _WHISPER_CACHE[cache_key] = model
                return model
            except Exception:
                pass

        cpu_key = f"{model_size}:cpu"
        if cpu_key in _WHISPER_CACHE:
            return _WHISPER_CACHE[cpu_key]
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        _WHISPER_CACHE[cpu_key] = model
        return model


def _load_wav_mono_16k(wav_path: Path) -> np.ndarray:
    """Read WAV directly into float32 16 kHz mono PCM NumPy array so Whisper bypasses PyAV av.open bugs."""
    if not wav_path or not wav_path.is_file() or wav_path.stat().st_size < 44:
        return np.zeros(0, dtype=np.float32)

    def _read_pcm16(p: Path) -> tuple[np.ndarray, int, int]:
        with wave.open(str(p), "rb") as wf:
            sr = int(wf.getframerate() or 16000)
            ch = int(wf.getnchannels() or 1)
            sw = int(wf.getsampwidth() or 2)
            raw = wf.readframes(wf.getnframes())
        if sw != 2 or not raw:
            return np.zeros(0, dtype=np.float32), sr, ch
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1).astype(np.float32)
        return arr, sr, ch

    try:
        arr, sr, _ = _read_pcm16(wav_path)
        if sr == 16000 and len(arr) > 0:
            return arr
        if sr > 16000 and sr % 16000 == 0 and len(arr) > 0:
            factor = sr // 16000
            usable = (len(arr) // factor) * factor
            if usable > 0:
                return arr[:usable].reshape(-1, factor).mean(axis=1).astype(np.float32)
    except Exception:
        pass

    ffmpeg = resolve_binary("ffmpeg")
    with tempfile.TemporaryDirectory(prefix="wsp16k_") as td:
        out_16k = Path(td) / "pcm16k.wav"
        proc = subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(wav_path), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out_16k)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode == 0 and out_16k.is_file():
            try:
                arr2, sr2, _ = _read_pcm16(out_16k)
                if sr2 == 16000 and len(arr2) > 0:
                    return arr2
            except Exception:
                pass
    return np.zeros(0, dtype=np.float32)


def _fmt_srt_time(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h = ms // 3600000
    m = (ms % 3600000) // 60000
    s = (ms % 60000) // 1000
    rem = ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{rem:03d}"


def _fmt_ass_time(sec: float) -> str:
    cs = max(0, int(round(sec * 100)))
    h = cs // 360000
    m = (cs % 360000) // 6000
    s = (cs % 6000) // 100
    rem = cs % 100
    return f"{h}:{m:02d}:{s:02d}.{rem:02d}"


def _mask_profanity(text: str, words: list[dict[str, Any]], censor: bool) -> tuple[str, list[tuple[float, float]]]:
    """Mask profanity words if censoring is enabled and collect bleep timestamp ranges."""
    bleeps: list[tuple[float, float]] = []
    if not censor:
        return text, bleeps

    for w in words:
        clean = re.sub(r"[^a-zA-Z]", "", w["word"]).lower()
        if clean in PROFANITY_WORDS:
            bleeps.append((float(w["start"]), float(w["end"])))
            w["word"] = re.sub(r"[A-Za-z]", "*", w["word"])

    tokens = text.split()
    out_tokens = []
    for tok in tokens:
        clean = re.sub(r"[^a-zA-Z]", "", tok).lower()
        out_tokens.append(re.sub(r"[A-Za-z]", "*", tok) if clean in PROFANITY_WORDS else tok)
    return " ".join(out_tokens), bleeps


def transcribe_and_polish(
    voice_wav: Path,
    clip_name: str,
    censor_profanity: bool = False,
    gemini_polish: bool = True,
    gemini_api_key: str = "",
    gemini_model: str = "gemini-3.8-flash",
    custom_override_text: str = "",
) -> dict[str, Any]:
    """Run Whisper word-level transcription and optional Gemini gaming slang polish."""
    if custom_override_text.strip() and not voice_wav.is_file():
        return {
            "entries": [{"start": 0.2, "end": 3.0, "text": custom_override_text.strip(), "words": []}],
            "bleep_ranges": [],
            "title": Path(clip_name).stem.replace("_", " ").title(),
            "hashtags": ["#gaming", "#clips"],
        }

    entries: list[dict[str, Any]] = []
    all_bleeps: list[tuple[float, float]] = []

    samples_16k = _load_wav_mono_16k(voice_wav)
    segments_iter: list[Any] = []
    if len(samples_16k) >= 800:
        for force_cpu in (False, True):
            try:
                model = _get_whisper_model("base", force_cpu=force_cpu)
                raw_iter, _ = model.transcribe(
                    samples_16k,
                    beam_size=3,
                    word_timestamps=True,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 280},
                )
                segments_iter = list(raw_iter)
                break
            except Exception:
                segments_iter = []

    for seg in segments_iter:
        if float(getattr(seg, "no_speech_prob", 0.0)) >= 0.72 and float(getattr(seg, "avg_logprob", 0.0)) < -1.35:
            continue
        raw_text = (seg.text or "").strip()
        if not raw_text:
            continue
        words_list = [
            {"word": (w.word or "").strip(), "start": float(w.start), "end": float(w.end)}
            for w in (seg.words or [])
            if (w.word or "").strip()
        ]
        # Chunk into crisp 3-5 word gaming caption lines for readability
        if len(words_list) > 5:
            for idx in range(0, len(words_list), 4):
                chunk = words_list[idx : idx + 4]
                line_text = " ".join(w["word"] for w in chunk)
                masked, bleeps = _mask_profanity(line_text, chunk, censor_profanity)
                all_bleeps.extend(bleeps)
                entries.append({
                    "start": chunk[0]["start"],
                    "end": chunk[-1]["end"],
                    "text": masked,
                    "words": chunk,
                })
        else:
            masked, bleeps = _mask_profanity(raw_text, words_list, censor_profanity)
            all_bleeps.extend(bleeps)
            entries.append({
                "start": float(seg.start),
                "end": float(seg.end),
                "text": masked,
                "words": words_list,
            })

    # If silent gameplay clip but user typed quick caption text, render that cleanly
    if not entries and custom_override_text.strip():
        entries.append({
            "start": 0.3,
            "end": 3.2,
            "text": custom_override_text.strip(),
            "words": [],
        })

    polish = {"title": Path(clip_name).stem.replace("_", " ").title(), "hashtags": ["#gaming", "#clips"]}
    if entries and gemini_polish:
        polish = polish_captions_and_title(
            [e["text"] for e in entries],
            clip_name,
            gemini_api_key,
            gemini_model,
        )
        for idx, new_line in enumerate(polish.get("corrected_lines", [])):
            if idx < len(entries) and new_line.strip():
                entries[idx]["text"] = new_line.strip()

    return {
        "entries": entries,
        "bleep_ranges": all_bleeps,
        "title": polish.get("title", clip_name),
        "hashtags": polish.get("hashtags", ["#gaming"]),
    }


FILLER_WORDS = {
    "uh", "uhh", "uhhh",
    "um", "umm", "ummm",
    "uhm", "uhmm",
    "er", "err",
    "ah", "ahh",
    "hm", "hmm", "mhm",
}


def detect_filler_ranges(wav_path: Path, model_size: str = "base") -> list[tuple[float, float, str]]:
    """Detect spoken hesitation fillers ('uh', 'um', 'uhm', 'er', 'ah', 'hmm') via Whisper word timestamps."""
    if not wav_path or not wav_path.is_file():
        return []

    samples_16k = _load_wav_mono_16k(wav_path)
    if len(samples_16k) < 800:
        return []

    raw_words: list[tuple[float, float, str]] = []
    for force_cpu in (False, True):
        try:
            model = _get_whisper_model(model_size, force_cpu=force_cpu)
            segs, _ = model.transcribe(
                samples_16k,
                language="en",
                beam_size=1,
                word_timestamps=True,
                vad_filter=True,
                vad_parameters={"threshold": 0.35, "min_speech_duration_ms": 120},
                condition_on_previous_text=False,
                initial_prompt="Um, uh, uhm, umm, err, er, ah, hmm.",
            )
            for seg in segs:
                if float(getattr(seg, "no_speech_prob", 0.0)) >= 0.55:
                    continue
                if float(getattr(seg, "avg_logprob", 0.0)) < -1.15:
                    continue
                for w in (seg.words or []):
                    prob = getattr(w, "probability", None)
                    if prob is not None and float(prob) < 0.20:
                        continue
                    token = re.sub(r"[^a-zA-Z]", "", (w.word or "")).lower()
                    if not token:
                        continue
                    ws = float(getattr(w, "start", 0.0))
                    we = float(getattr(w, "end", ws))
                    if we > ws:
                        raw_words.append((ws, we, token))
            break
        except Exception:
            raw_words = []

    fillers: list[tuple[float, float, str]] = []
    n = len(raw_words)
    for i, (ws, we, token) in enumerate(raw_words):
        if token not in FILLER_WORDS:
            continue
        s, e = ws, we
        if i > 0 and raw_words[i - 1][2] not in FILLER_WORDS and (s - raw_words[i - 1][1]) < 0.06:
            s += 0.015
        if i + 1 < n and raw_words[i + 1][2] not in FILLER_WORDS and (raw_words[i + 1][0] - e) < 0.06:
            e -= 0.015
        if 0.12 <= (e - s) <= 0.95:
            fillers.append((round(s, 3), round(e, 3), token))
    return fillers


def write_srt_and_ass(
    entries: list[dict[str, Any]],
    srt_path: Path,
    ass_path: Path,
    style: str = "pop",
    play_res_x: int = 1920,
    play_res_y: int = 1080,
) -> None:
    """Write standard .SRT sidecar and stylized .ASS subtitle file for FFmpeg burn-in."""
    srt_lines: list[str] = []
    for idx, item in enumerate(entries, start=1):
        srt_lines.append(str(idx))
        srt_lines.append(f"{_fmt_srt_time(item['start'])} --> {_fmt_srt_time(item['end'])}")
        srt_lines.append(item["text"])
        srt_lines.append("")
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    is_vertical = play_res_y > play_res_x
    font_size = int(round(play_res_y * (0.044 if is_vertical else 0.052)))
    margin_v = int(round(play_res_y * (0.16 if is_vertical else 0.075)))

    if style == "minimal":
        primary_col = "&H00FFFFFF"
        secondary_col = "&H00FFFFFF"
        outline_col = "&H00000000"
        back_col = "&HA0080A0E"
        border_style = 3
        outline = 8
        bold = 0
    elif style == "meme":
        primary_col = "&H003BEBFF"  # Vibrant yellow-gold in ASS BGR
        secondary_col = "&H003BEBFF"
        outline_col = "&H00000000"
        back_col = "&H64000000"
        border_style = 1
        outline = 4
        bold = -1
    else:  # Gaming Pop (emerald highlight)
        primary_col = "&H0096FF1E"  # Neon mint-emerald BGR highlight target
        secondary_col = "&H00FFFFFF"  # Unspoken white before karaoke sweep
        outline_col = "&H0007090C"
        back_col = "&H80050608"
        border_style = 1
        outline = 4
        bold = -1

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {play_res_x}\n"
        f"PlayResY: {play_res_y}\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,Segoe UI,{font_size},{primary_col},{secondary_col},{outline_col},{back_col},"
        f"{bold},0,0,0,100,100,0,0,{border_style},{outline},2,2,40,40,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events: list[str] = []
    for item in entries:
        st = _fmt_ass_time(item["start"])
        en = _fmt_ass_time(item["end"])
        txt = item["text"].replace("\n", " ")

        if style == "meme":
            txt = txt.upper()
        elif style == "pop" and item.get("words"):
            # Build crisp per-word karaoke highlight tags
            parts = []
            for w in item["words"]:
                dur_cs = max(8, int(round((float(w["end"]) - float(w["start"])) * 100)))
                parts.append(f"{{\\kf{dur_cs}}}{w['word']}")
            txt = " ".join(parts)

        events.append(f"Dialogue: 0,{st},{en},Default,,0,0,0,,{txt}")

    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
