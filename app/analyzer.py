"""Video probing, audio + motion highlight detection, and webcam corner detection."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

try:
    cv2.setNumThreads(min(4, max(1, int(os.cpu_count() or 2))))
except Exception:
    pass

from app.color_engine import analyze_raw_color_profile
from app.gemini_client import analyze_video_highlights
from app.local_packs import blend_onset, detect_faces_bgr, detect_shot_bounds, pack_status
from app.paths import get_bundle_root, get_work_dir, resolve_binary
from app.subtitles import detect_filler_ranges

_ANALYZER_LOCK = threading.Lock()
_PROBE_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_FACE_CASCADE_CACHE: Any = False  # False = uninitialized, None = unavailable
_YUNET_CACHE: Any = False


def rotation_filter_prefix(deg: int) -> str:
    """FFmpeg filter prefix to apply storage-pixel rotation (90 CW / 180 / 270 CW)."""
    d = int(deg or 0) % 360
    if d == 90:
        return "transpose=1,"
    if d == 180:
        return "transpose=2,transpose=2,"
    if d == 270:
        return "transpose=2,"
    return ""


def _tag_rotate_cw(raw: Any) -> int:
    """Legacy tags.rotate is clockwise degrees to apply for display."""
    if raw is None:
        return 0
    try:
        d = int(round(float(str(raw).strip().replace("°", "")))) % 360
    except Exception:
        return 0
    return d if d in (90, 180, 270) else 0


def _matrix_rotate_cw(raw: Any) -> int:
    """ffprobe display-matrix rotation is counterclockwise; bake-in transpose is clockwise."""
    if raw is None:
        return 0
    try:
        d = int(round(-float(str(raw).strip().replace("°", "")))) % 360
    except Exception:
        return 0
    return d if d in (90, 180, 270) else 0


def _stream_rotation_deg(v_stream: dict[str, Any], fmt: dict[str, Any] | None = None) -> int:
    """Read rotate tags or display-matrix rotation from stream + container, any camera/phone."""
    for blob in (v_stream.get("tags") or {}, (fmt or {}).get("tags") or {}):
        for key in ("rotate", "ROTATE", "rotation", "Rotation"):
            d = _tag_rotate_cw(blob.get(key))
            if d:
                return d
    for sd in v_stream.get("side_data_list") or []:
        sd_type = str(sd.get("side_data_type") or "").lower()
        if "rotation" not in sd and "display" not in sd_type and "matrix" not in sd_type:
            continue
        d = _matrix_rotate_cw(sd.get("rotation"))
        if d:
            return d
    return 0


def _grab_unrotated_bgr(video_path: Path, t_sec: float, width: int = 320) -> np.ndarray | None:
    """Grab one JPEG frame without applying container autorotate."""
    try:
        ffmpeg = resolve_binary("ffmpeg")
    except FileNotFoundError:
        return None
    cmd = [
        ffmpeg, "-hide_banner", "-v", "error", "-noautorotate",
        "-ss", f"{max(0.0, float(t_sec)):.3f}", "-i", str(video_path),
        "-frames:v", "1", "-vf", f"scale={int(width)}:-2:flags=area",
        "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        return None
    if not proc.stdout:
        return None
    arr = np.frombuffer(proc.stdout, dtype=np.uint8)
    if arr.size < 32:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _get_yunet():
    """Cached OpenCV YuNet detector — orientation-sensitive (OpenCV 5 dropped Haar)."""
    global _YUNET_CACHE
    with _ANALYZER_LOCK:
        if _YUNET_CACHE is not False:
            return _YUNET_CACHE
        create = getattr(cv2, "FaceDetectorYN_create", None)
        model = get_bundle_root() / "assets" / "models" / "face_detection_yunet_2023mar.onnx"
        if create is None or not model.is_file():
            _YUNET_CACHE = None
            return None
        try:
            _YUNET_CACHE = create(str(model), "", (320, 320), 0.65, 0.3, 5000)
        except Exception:
            _YUNET_CACHE = None
        return _YUNET_CACHE


def _yunet_upright_score(bgr: np.ndarray) -> float:
    yn = _get_yunet()
    if yn is None or bgr is None or bgr.size == 0:
        return 0.0
    h, w = bgr.shape[:2]
    try:
        with _ANALYZER_LOCK:
            yn.setInputSize((int(w), int(h)))
            _retval, faces = yn.detect(bgr)
    except Exception:
        return 0.0
    if faces is None or len(faces) == 0:
        return 0.0
    score = 0.0
    for face in faces:
        conf = float(face[14]) if len(face) > 14 else 0.5
        eye_y = (float(face[5]) + float(face[7])) * 0.5
        mouth_y = (float(face[11]) + float(face[13])) * 0.5
        upright = 1.35 if mouth_y >= eye_y + 1.5 else 0.25
        cy = (float(face[1]) + float(face[3]) * 0.4) / float(max(1, h))
        topish = 1.12 if cy < 0.66 else 0.82
        score += max(0.0, conf) * upright * topish
    return score


def _orientation_face_score(bgr: np.ndarray) -> float:
    if bgr is None or bgr.size == 0:
        return 0.0
    if _get_yunet() is not None:
        return _yunet_upright_score(bgr)
    faces = detect_faces_bgr(bgr)
    if faces:
        score = 0.0
        for face in faces:
            upright = 1.15 if float(face.get("h") or 0) >= float(face.get("w") or 0) * 0.9 else 0.55
            score += float(face.get("score") or 0.45) * upright
        return score
    detector = _get_face_cascade()
    if detector is None:
        return 0.0
    try:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        found = detector.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=4, minSize=(22, 22))
    except Exception:
        return 0.0
    score = 0.0
    h0, w0 = bgr.shape[:2]
    for _fx, _fy, fw, fh in found:
        upright = 1.2 if fh >= fw * 0.85 else 0.65
        score += upright * (fw * fh) / float(max(1, w0 * h0))
    return score


def _upright_structure_score(bgr: np.ndarray) -> float:
    """Cheap gravity/structure vote for clips with no faces (streets, stages, rooms)."""
    if bgr is None or bgr.size == 0:
        return 0.0
    try:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    except Exception:
        return 0.0
    h, w = gray.shape[:2]
    if h < 24 or w < 24:
        return 0.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    v_energy = float(np.mean(np.abs(gx)))
    h_energy = float(np.mean(np.abs(gy)))
    axis = (v_energy - h_energy) / (v_energy + h_energy + 1e-6)
    top = gray[: max(1, h // 3)]
    bot = gray[h - max(1, h // 3) :]
    top_std = float(np.std(top))
    bot_std = float(np.std(bot))
    gravity = (bot_std - top_std) / (bot_std + top_std + 1e-6)
    return float(axis + 0.4 * gravity)


def _orientation_content_score(bgr: np.ndarray) -> tuple[float, float]:
    """Return (face_score, combined_score) for one candidate orientation."""
    face = _orientation_face_score(bgr)
    struct = _upright_structure_score(bgr)
    if face >= 0.35:
        return face, face * 3.0 + struct * 0.2
    return face, struct


def _infer_content_rotation(video_path: Path, duration: float, source_start: float = 0.0) -> int:
    """Pick 0/90/180/270 from faces when possible, else a cautious structure vote."""
    s0 = max(0.0, float(source_start or 0.0))
    times = [s0 + max(0.4, duration * f) for f in (0.16, 0.38, 0.62, 0.84)]
    face_tot = {0: 0.0, 90: 0.0, 180: 0.0, 270: 0.0}
    comb_tot = {0: 0.0, 90: 0.0, 180: 0.0, 270: 0.0}
    grabbed = 0
    for t_sec in times:
        frame = _grab_unrotated_bgr(video_path, t_sec, 480)
        if frame is None:
            continue
        grabbed += 1
        variants = {
            0: frame,
            90: cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE),
            180: cv2.rotate(frame, cv2.ROTATE_180),
            270: cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE),
        }
        for deg, img in variants.items():
            face_s, comb_s = _orientation_content_score(img)
            face_tot[deg] += face_s
            comb_tot[deg] += comb_s
    if grabbed == 0:
        return 0
    face_rank = sorted(face_tot.items(), key=lambda kv: kv[1], reverse=True)
    face_best, face_s = face_rank[0]
    face_second = face_rank[1][1] if len(face_rank) > 1 else 0.0
    if face_best != 0 and face_s >= 0.85 and face_s >= max(0.2, face_second) * 1.22:
        return int(face_best)
    comb_rank = sorted(comb_tot.items(), key=lambda kv: kv[1], reverse=True)
    best_deg, best_s = comb_rank[0]
    second_s = comb_rank[1][1] if len(comb_rank) > 1 else 0.0
    zero_s = comb_tot.get(0, 0.0)
    # 180 without faces is almost always a false positive (gameplay, HUDs, skies).
    if best_deg == 180:
        return 0
    if best_deg in (90, 270) and best_s >= zero_s + 0.18 and best_s >= max(0.08, second_s) * 1.35:
        return int(best_deg)
    return 0


def _get_face_cascade():
    """Return cached OpenCV Haar frontalface classifier without repeating XML disk reads."""
    global _FACE_CASCADE_CACHE
    with _ANALYZER_LOCK:
        if _FACE_CASCADE_CACHE is not False:
            return _FACE_CASCADE_CACHE
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        if cascade_cls is None:
            _FACE_CASCADE_CACHE = None
            return None
        try:
            bundled_xml = get_bundle_root() / "assets" / "models" / "haarcascade_frontalface_default.xml"
            cascade_path = (
                bundled_xml
                if bundled_xml.is_file()
                else Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            )
            det = cascade_cls(str(cascade_path))
            _FACE_CASCADE_CACHE = det if (det is not None and not det.empty()) else None
        except Exception:
            _FACE_CASCADE_CACHE = None
        return _FACE_CASCADE_CACHE


def _extract_mono_pcm_16k_with_path(
    video_path: Path,
    audio_tracks: int,
    out_tag: str = "ana",
    source_start: float = 0.0,
    range_dur: float | None = None,
) -> tuple[np.ndarray, int, Path | None]:
    """Decode first/mixed audio stream to 16 kHz mono float32 PCM (-1..1) and return cached WAV path."""
    if int(audio_tracks or 0) <= 0:
        return np.zeros(0, dtype=np.float32), 16000, None
    work_dir = get_work_dir() / "analysis_audio"
    work_dir.mkdir(parents=True, exist_ok=True)
    s0 = max(0.0, float(source_start or 0.0))
    rd = float(range_dur) if range_dur is not None and float(range_dur) > 0.0 else None
    try:
        st = video_path.stat()
        key = abs(hash((str(video_path), st.st_mtime_ns, st.st_size, out_tag, round(s0, 2), round(rd or 0.0, 2)))) % (10**10)
    except OSError:
        key = abs(hash((str(video_path), out_tag, round(s0, 2), round(rd or 0.0, 2)))) % (10**10)
    wav_path = work_dir / f"pcm16k_{key}.wav"
    if not wav_path.is_file() or wav_path.stat().st_size < 128:
        ffmpeg = resolve_binary("ffmpeg")
        cmd = [ffmpeg, "-y", "-v", "error"]
        if s0 > 0.05:
            cmd.extend(["-ss", f"{s0:.3f}"])
        cmd.extend(["-i", str(video_path)])
        if rd is not None and rd > 0.1:
            cmd.extend(["-t", f"{rd:.3f}"])
        if audio_tracks >= 2:
            mix_inputs = "".join(f"[0:a:{i}]" for i in range(min(audio_tracks, 4)))
            cmd += [
                "-filter_complex",
                f"{mix_inputs}amix=inputs={min(audio_tracks, 4)}:duration=longest:normalize=0,aresample=16000,pan=mono|c0=0.5*c0+0.5*c1[a]",
                "-map",
                "[a]",
            ]
        else:
            cmd += ["-map", "0:a:0", "-ac", "1", "-ar", "16000"]
        cmd += ["-c:a", "pcm_s16le", str(wav_path)]
        subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    if not wav_path.is_file():
        return np.zeros(0, dtype=np.float32), 16000, None
    try:
        cached_wavs = sorted(work_dir.glob("pcm16k_*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old_w in cached_wavs[24:]:
            if old_w != wav_path:
                old_w.unlink(missing_ok=True)
    except OSError:
        pass
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate() or 16000
            raw = wf.readframes(wf.getnframes())
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return samples, int(sr), wav_path
    except Exception:
        return np.zeros(0, dtype=np.float32), 16000, wav_path


def _extract_mono_pcm_16k(
    video_path: Path,
    audio_tracks: int,
    out_tag: str = "ana",
    source_start: float = 0.0,
    range_dur: float | None = None,
) -> tuple[np.ndarray, int]:
    """Decode first/mixed audio stream to 16 kHz mono float32 PCM (-1..1) once."""
    samples, sr, _ = _extract_mono_pcm_16k_with_path(
        video_path, audio_tracks, out_tag=out_tag, source_start=source_start, range_dur=range_dur
    )
    return samples, sr


def _waveform_from_pcm(samples: np.ndarray, duration: float, bars: int = 160) -> list[int]:
    """Compute a crisp 160-bar normalized RMS/peak amplitude envelope (6..98)."""
    if len(samples) < bars:
        return [18] * bars
    chunk = max(1, len(samples) // bars)
    trimmed = samples[: bars * chunk].reshape(bars, chunk)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    peak = np.max(np.abs(trimmed), axis=1)
    env = 0.65 * rms + 0.35 * peak
    hi = float(np.percentile(env, 98)) or float(np.max(env)) or 1.0
    lo = float(np.percentile(env, 6))
    span = max(hi - lo, 1e-4)
    norm = np.clip((env - lo * 0.7) / span, 0.0, 1.0)
    return [int(round(6 + (float(v) ** 0.72) * 90)) for v in norm]


def _extract_waveform_bars(
    video_path: Path, duration: float, audio_tracks: int, bars: int = 160, source_start: float = 0.0
) -> list[int]:
    """Decode audio once and return 160 normalized waveform bars for A1 NLE rendering."""
    samples, _ = _extract_mono_pcm_16k(
        video_path, audio_tracks, source_start=source_start, range_dur=duration
    )
    return _waveform_from_pcm(samples, duration, bars=bars)


def _detect_interview_pause_ranges(
    samples_16k: np.ndarray,
    duration: float,
    sensitivity: int = 72,
) -> list[tuple[float, float]]:
    """Detect dead pauses directly from the same 40ms normalized envelope powering the A1 diagram."""
    if duration <= 0.6 or len(samples_16k) < 1600:
        return []

    step_sec = 0.04
    step_n = int(step_sec * 16000)
    n_win = max(1, len(samples_16k) // step_n)
    frames = samples_16k[: n_win * step_n].reshape(n_win, step_n)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak = np.max(np.abs(frames), axis=1)
    env = 0.65 * rms + 0.35 * peak

    hi = float(np.percentile(env, 98)) or float(np.max(env)) or 1.0
    lo = float(np.percentile(env, 6))
    span = max(hi - lo, 1e-4)
    norm = np.clip((env - lo * 0.7) / span, 0.0, 1.0)
    bars = 6.0 + (norm ** 0.72) * 90.0

    sens_norm = max(0.15, min(1.0, float(sensitivity) / 100.0))
    med_active = float(np.percentile(bars, 65))
    gate_bar = min(max(12.0, med_active * 0.68), 14.0 + sens_norm * 14.0)
    min_pause_sec = max(0.24, 0.50 - sens_norm * 0.28)
    min_frames = max(5, int(round(min_pause_sec / step_sec)))

    is_quiet = (bars < gate_bar).copy()
    for idx in range(1, n_win - 1):
        if not is_quiet[idx] and is_quiet[idx - 1] and is_quiet[idx + 1] and bars[idx] < (gate_bar + 6.0):
            is_quiet[idx] = True

    raw_pauses: list[tuple[float, float]] = []
    in_pause = False
    s_idx = 0
    for idx, q in enumerate(is_quiet):
        if q and not in_pause:
            in_pause = True
            s_idx = idx
        elif not q and in_pause:
            in_pause = False
            if (idx - s_idx) >= min_frames:
                raw_pauses.append((s_idx * step_sec, min(duration, idx * step_sec)))
    if in_pause and (n_win - s_idx) >= min_frames:
        raw_pauses.append((s_idx * step_sec, duration))

    pauses: list[tuple[float, float]] = []
    min_trimmed_sec = max(0.20, 0.42 - sens_norm * 0.24)
    for ps, pe in raw_pauses:
        cut_s = 0.0 if ps <= 0.08 else min(duration, ps + 0.06)
        cut_e = duration if pe >= duration - 0.08 else max(0.0, pe - 0.06)
        if (cut_e - cut_s) >= min_trimmed_sec:
            pauses.append((round(cut_s, 2), round(cut_e, 2)))
    return pauses


def _detect_active_speaker_crops(
    video_path: Path,
    speech_windows: list[tuple[float, float]],
    facecam: dict[str, Any],
    source_start: float = 0.0,
) -> list[dict[str, Any]]:
    """Estimate active-speaker horizontal crop_cx per speech turn (Haar face+mouth or OpenCV5 motion+skin saliency)."""
    if not speech_windows:
        return []

    detector = _get_face_cascade()

    default_cx = 0.5
    if facecam.get("detected") and facecam.get("w", 0) > 0:
        default_cx = max(0.14, min(0.86, float(facecam["x"]) + float(facecam["w"]) * 0.5))

    results: list[dict[str, Any]] = []
    cap = cv2.VideoCapture(str(video_path))
    try:
        last_cx = default_cx
        for s, e in speech_windows:
            dur = max(0.2, e - s)
            candidates: list[tuple[float, float, float]] = []
            col_weights: np.ndarray | None = None
            skin_weights: np.ndarray | None = None
            if cap is not None and cap.isOpened():
                n_probes = 3 if dur >= 1.2 else 2
                s0 = max(0.0, float(source_start or 0.0))
                for p_i in range(n_probes):
                    t_sec = s0 + s + dur * ((p_i + 0.5) / n_probes)
                    cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
                    ok0, f0 = cap.read()
                    ok1, f1 = cap.read()
                    ok2, f2 = cap.read()
                    ok3, f3 = cap.read()
                    ok4, f4 = cap.read()
                    if not ok0 or f0 is None:
                        continue
                    h0, w0 = f0.shape[:2]
                    scale = min(1.0, 320.0 / max(1, w0))
                    sw, sh = max(64, int(w0 * scale)), max(48, int(h0 * scale))
                    bgr0 = cv2.resize(f0, (sw, sh))
                    mp_faces = detect_faces_bgr(bgr0)
                    for face in mp_faces:
                        lip_energy = max(0.2, float(face.get("score") or 0.5))
                        area_bonus = 1.0 + 0.4 * float(face.get("w") or 0.0) * float(face.get("h") or 0.0)
                        candidates.append((
                            lip_energy * area_bonus,
                            float(face["cx"]),
                            float(face["cy"]),
                        ))
                    g0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2GRAY).astype(np.float32)
                    diff_map = np.zeros((sh, sw), dtype=np.float32)
                    for okk, fk in ((ok2, f2), (ok4, f4), (ok1, f1), (ok3, f3)):
                        if okk and fk is not None:
                            gk = cv2.cvtColor(cv2.resize(fk, (sw, sh)), cv2.COLOR_BGR2GRAY).astype(np.float32)
                            diff_map = np.maximum(diff_map, np.abs(g0 - gk))
                    bg_diff = float(np.median(diff_map))
                    clean_diff = np.maximum(0.0, diff_map - bg_diff * 0.85)
                    g0_u8 = g0.astype(np.uint8)

                    if detector is not None:
                        faces = detector.detectMultiScale(
                            g0_u8, scaleFactor=1.12, minNeighbors=4, minSize=(22, 22)
                        )
                        for fx, fy, fw, fh in faces:
                            my0 = min(sh - 1, fy + int(fh * 0.54))
                            my1 = min(sh, fy + int(fh * 0.94))
                            mx0 = min(sw - 1, fx + int(fw * 0.22))
                            mx1 = min(sw, fx + int(fw * 0.78))
                            if my1 <= my0 + 2 or mx1 <= mx0 + 2:
                                continue
                            m_diff = float(np.mean(clean_diff[my0:my1, mx0:mx1]))
                            lip_energy = max(0.15, m_diff)
                            area_bonus = 1.0 + 0.4 * ((fw * fh) / max(1.0, float(sw * sh)))
                            cx = max(0.14, min(0.86, (fx + 0.5 * fw) / float(sw)))
                            cy = max(0.20, min(0.80, (fy + 0.45 * fh) / float(sh)))
                            candidates.append((lip_energy * area_bonus, cx, cy))

                    # Fallback / OpenCV5 speaker activity projection: focus on head/torso motion + skin tone
                    y0_roi, y1_roi = int(sh * 0.08), max(int(sh * 0.82), 8)
                    ycrcb = cv2.cvtColor(bgr0[y0_roi:y1_roi], cv2.COLOR_BGR2YCrCb)
                    skin_mask = (
                        (ycrcb[:, :, 1] >= 132) & (ycrcb[:, :, 1] <= 178)
                        & (ycrcb[:, :, 2] >= 75) & (ycrcb[:, :, 2] <= 130)
                    ).astype(np.float32)
                    mot_roi = clean_diff[y0_roi:y1_roi] * (1.0 + 0.75 * skin_mask)
                    col_vec = np.mean(mot_roi, axis=0)
                    skin_vec = np.mean(skin_mask, axis=0)
                    col_weights = col_vec if col_weights is None else (col_weights + col_vec)
                    skin_weights = skin_vec if skin_weights is None else (skin_weights + skin_vec)

            if candidates:
                buckets: dict[str, list[tuple[float, float, float]]] = {"left": [], "center": [], "right": []}
                for sc, cx, cy in candidates:
                    key = "left" if cx < 0.42 else ("right" if cx > 0.58 else "center")
                    buckets[key].append((sc, cx, cy))
                win_key = max(
                    (k for k, v in buckets.items() if v),
                    key=lambda k: sum(item[0] for item in buckets[k]),
                )
                win_items = buckets[win_key]
                tot_w = sum(item[0] for item in win_items) or 1.0
                best_cx = sum(item[0] * item[1] for item in win_items) / tot_w
                best_cy = sum(item[0] * item[2] for item in win_items) / tot_w
                if abs(best_cx - last_cx) < 0.08:
                    best_cx = round(0.55 * best_cx + 0.45 * last_cx, 3)
                last_cx = best_cx
            elif col_weights is not None and float(np.max(col_weights)) > 0.8:
                k_sz = max(9, len(col_weights) // 6)
                kernel = np.ones(k_sz, dtype=np.float32) / float(k_sz)
                smoothed = np.convolve(col_weights, kernel, mode="same")
                peak_col = int(np.argmax(smoothed))
                best_cx = max(0.16, min(0.84, (peak_col + 0.5) / float(len(col_weights))))
                if abs(best_cx - last_cx) < 0.08:
                    best_cx = round(0.55 * best_cx + 0.45 * last_cx, 3)
                last_cx = best_cx
                best_cy = 0.45
            elif skin_weights is not None and float(np.max(skin_weights)) > 0.08:
                k_sz = max(9, len(skin_weights) // 6)
                kernel = np.ones(k_sz, dtype=np.float32) / float(k_sz)
                smoothed = np.convolve(skin_weights, kernel, mode="same")
                peak_col = int(np.argmax(smoothed))
                best_cx = max(0.16, min(0.84, (peak_col + 0.5) / float(len(skin_weights))))
                last_cx = best_cx
                best_cy = 0.45
            else:
                best_cx = last_cx
                best_cy = 0.45

            pos = "left" if best_cx < 0.42 else ("right" if best_cx > 0.58 else "center")
            results.append({
                "crop_cx": round(float(best_cx), 3),
                "crop_cy": round(float(best_cy), 3),
                "speaker_pos": pos,
            })
    finally:
        if cap is not None:
            cap.release()
    return results


def _run_interview_analysis(
    video_path: Path,
    meta: dict[str, Any],
    facecam: dict[str, Any],
    duration: float,
    sensitivity: int,
    remove_fillers: bool = True,
    face_tracking: bool = True,
    source_start: float = 0.0,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Build Interview Mode timeline: keep all speech continuous, cutting only A1 pauses and 'uh/um' fillers."""
    def emit(pct: int, msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(pct, msg)
            except Exception:
                pass

    emit(28, "Extracting A1 audio waveform...")
    samples_16k, _, wav_path = _extract_mono_pcm_16k_with_path(
        video_path, int(meta.get("audio_tracks", 1)), source_start=source_start, range_dur=duration
    )
    waveform = _waveform_from_pcm(samples_16k, duration, bars=160)

    emit(46, "Scanning A1 waveform for dead pauses...")
    pause_ranges = _detect_interview_pause_ranges(samples_16k, duration, sensitivity=sensitivity)
    raw_cuts: list[list[Any]] = [
        [s, e, "Pause", "dead"] for s, e in pause_ranges
    ]

    if remove_fillers and wav_path is not None:
        emit(62, "Detecting spoken 'uh / um' fillers...")
        for fs, fe, ftok in detect_filler_ranges(wav_path):
            raw_cuts.append([round(fs, 2), round(fe, 2), f"Filler ({ftok})", "filler"])

    raw_cuts.sort(key=lambda item: (item[0], item[1]))
    merged_cuts: list[list[Any]] = []
    for cs, ce, lbl, kind in raw_cuts:
        cs = max(0.0, min(duration, round(float(cs), 2)))
        ce = max(cs, min(duration, round(float(ce), 2)))
        if ce - cs < (0.12 if kind == "filler" else 0.20):
            continue
        if merged_cuts and cs - merged_cuts[-1][1] <= 0.16:
            prev = merged_cuts[-1]
            prev[1] = max(prev[1], ce)
            if prev[3] != kind:
                prev[2] = "Pause + Filler"
                prev[3] = "filler"
        else:
            merged_cuts.append([cs, ce, lbl, kind])

    kept_ranges: list[tuple[float, float]] = []
    cursor = 0.0
    valid_cuts: list[list[Any]] = []
    for cs, ce, lbl, kind in merged_cuts:
        if cs - cursor < 0.15 and valid_cuts:
            valid_cuts[-1][1] = max(valid_cuts[-1][1], ce)
            if valid_cuts[-1][3] != kind:
                valid_cuts[-1][2] = "Pause + Filler"
                valid_cuts[-1][3] = "filler"
            cursor = max(cursor, ce)
            continue
        if cs - cursor >= 0.15:
            kept_ranges.append((round(cursor, 2), round(cs, 2)))
        elif cs - cursor > 0.0 and not valid_cuts:
            cs = 0.0
        valid_cuts.append([round(cs, 2), round(ce, 2), lbl, kind])
        cursor = ce
    if duration - cursor >= 0.15:
        kept_ranges.append((round(cursor, 2), round(duration, 2)))
    elif valid_cuts and duration - cursor > 0.0:
        valid_cuts[-1][1] = round(duration, 2)

    emit(82, "Tracking speaker framing across speech turns..." if face_tracking else "Building speech segments...")
    if kept_ranges and face_tracking:
        speaker_crops = _detect_active_speaker_crops(video_path, kept_ranges, facecam, source_start=source_start)
    else:
        speaker_crops = [{"crop_cx": 0.5, "crop_cy": 0.45, "speaker_pos": "center"} for _ in kept_ranges]

    cxs = [c["crop_cx"] for c in speaker_crops] or [0.5]
    multi_speaker = (max(cxs) - min(cxs)) >= 0.22
    longest_pos = (
        max(range(len(kept_ranges)), key=lambda i: kept_ranges[i][1] - kept_ranges[i][0])
        if kept_ranges
        else -1
    )

    timeline: list[dict[str, Any]] = []
    seg_id = 1
    speech_idx = 0
    cut_idx = 0
    while speech_idx < len(kept_ranges) or cut_idx < len(valid_cuts):
        next_sp = kept_ranges[speech_idx][0] if speech_idx < len(kept_ranges) else 1e9
        next_ct = valid_cuts[cut_idx][0] if cut_idx < len(valid_cuts) else 1e9
        if next_sp <= next_ct:
            ss, se = kept_ranges[speech_idx]
            crop_info = (
                speaker_crops[speech_idx]
                if speech_idx < len(speaker_crops)
                else {"crop_cx": 0.5, "crop_cy": 0.45, "speaker_pos": "center"}
            )
            if multi_speaker:
                tag = {"left": "Speech L", "right": "Speech R", "center": "Speech"}[crop_info["speaker_pos"]]
                s_label = f"{tag} #{speech_idx + 1}"
            else:
                s_label = f"Speech #{speech_idx + 1}"
            seg_dict: dict[str, Any] = {
                "id": seg_id,
                "start": round(ss, 2),
                "end": round(se, 2),
                "dur": round(se - ss, 1),
                "label": s_label,
                "type": "peak" if speech_idx == longest_pos else "action",
                "keep": True,
            }
            seg_dict.update(crop_info)
            timeline.append(seg_dict)
            seg_id += 1
            speech_idx += 1
        else:
            cs, ce, clbl, ckind = valid_cuts[cut_idx]
            timeline.append({
                "id": seg_id,
                "start": round(cs, 2),
                "end": round(ce, 2),
                "dur": round(ce - cs, 1),
                "label": clbl,
                "type": ckind,
                "keep": False,
            })
            seg_id += 1
            cut_idx += 1

    if not any(s["keep"] for s in timeline):
        timeline = [{
            "id": 1,
            "start": 0.0,
            "end": round(duration, 2),
            "dur": round(duration, 1),
            "label": "Speech #1",
            "type": "peak",
            "keep": True,
            "crop_cx": 0.5,
            "crop_cy": 0.45,
            "speaker_pos": "center",
        }]

    emit(100, "Interview pause & filler scan complete.")
    return {
        "meta": meta,
        "facecam": facecam,
        "segments": timeline,
        "waveform": waveform,
        "engine": "local_interview_a1_whisper",
        "gemini_summary": None,
        "suggested_title": Path(meta["name"]).stem.replace("_", " ").title(),
    }


def probe_clip(video_path: Path) -> dict[str, Any]:
    """Inspect video metadata, streams, FPS, and multi-track audio layout via ffprobe (stat-cached)."""
    try:
        st = video_path.stat()
        cache_key = (str(video_path.resolve()), st.st_mtime_ns, st.st_size)
    except OSError:
        cache_key = None

    if cache_key is not None:
        with _ANALYZER_LOCK:
            cached = _PROBE_CACHE.get(cache_key)
            if cached is not None:
                return dict(cached)

    ffprobe = resolve_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    raw = subprocess.check_output(
        cmd,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    info = json.loads(raw)

    fmt = info.get("format", {})
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]

    if not v_stream:
        raise ValueError("Selected file does not contain a video stream.")

    duration = float(fmt.get("duration") or v_stream.get("duration") or 0.0)
    width = int(v_stream.get("width") or 1920)
    height = int(v_stream.get("height") or 1080)

    fps_str = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "60/1"
    try:
        num, den = fps_str.split("/")
        fps = float(num) / max(1.0, float(den))
    except Exception:
        fps = 60.0

    size_bytes = int(fmt.get("size") or video_path.stat().st_size)

    meta_out = {
        "path": str(video_path),
        "name": video_path.name,
        "duration": round(duration, 3),
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "codec_name": str(v_stream.get("codec_name") or ""),
        "pix_fmt": str(v_stream.get("pix_fmt") or ""),
        "color_transfer": str(v_stream.get("color_transfer") or ""),
        "color_primaries": str(v_stream.get("color_primaries") or ""),
        "color_space": str(v_stream.get("color_space") or ""),
        "audio_tracks": len(a_streams),
        "track_label": (
            f"{len(a_streams)} Audio Tracks"
            if len(a_streams) >= 2
            else ("Single Audio Track" if len(a_streams) == 1 else "No Audio Track")
        ),
        "rotation_deg": 0,
    }
    rotation_deg = _stream_rotation_deg(v_stream, fmt)
    if rotation_deg == 0 and duration >= 1.0:
        rotation_deg = _infer_content_rotation(video_path, duration)
    meta_out["rotation_deg"] = int(rotation_deg)
    if cache_key is not None:
        with _ANALYZER_LOCK:
            if len(_PROBE_CACHE) >= 64:
                _PROBE_CACHE.pop(next(iter(_PROBE_CACHE)))
            _PROBE_CACHE[cache_key] = dict(meta_out)
    return meta_out


def detect_facecam_box(video_path: Path, duration: float, source_start: float = 0.0) -> dict[str, Any]:
    """Sample frames with OpenCV Haar cascade to detect a streamer corner facecam."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"detected": False}

    try:
        detector = _get_face_cascade()
        if detector is None:
            return {"detected": False}
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)

        s0 = max(0.0, float(source_start or 0.0))
        sample_times = [s0 + max(0.2, duration * f) for f in (0.15, 0.38, 0.62, 0.85)]
        hits: list[tuple[int, int, int, int]] = []

        for sec in sample_times:
            cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            scale = 640.0 / max(1, w)
            small = cv2.resize(frame, (640, max(1, int(h * scale))))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            mp_faces = detect_faces_bgr(small)
            mp_corner = False
            for face in mp_faces:
                cx, cy = float(face["cx"]), float(face["cy"])
                if cx < 0.36 or cx > 0.64 or cy < 0.34 or cy > 0.66:
                    fw = int(float(face.get("w") or 0.2) * 640)
                    fh = int(float(face.get("h") or 0.2) * small.shape[0])
                    fx = int(cx * 640 - fw * 0.5)
                    fy = int(cy * small.shape[0] - fh * 0.5)
                    hits.append((int(fx / scale), int(fy / scale), int(fw / scale), int(fh / scale)))
                    mp_corner = True
            if mp_corner:
                continue
            faces = detector.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(22, 22))
            for (fx, fy, fw, fh) in faces:
                cx = (fx + fw * 0.5) / 640.0
                cy = (fy + fh * 0.5) / small.shape[0]
                # Corner / edge placement typical of gaming webcam overlays
                if cx < 0.36 or cx > 0.64 or cy < 0.34 or cy > 0.66:
                    hits.append((int(fx / scale), int(fy / scale), int(fw / scale), int(fh / scale)))

        if not hits:
            return {"detected": False}

        avg_cx = float(np.median([x + fw * 0.5 for x, _, fw, _ in hits]))
        avg_cy = float(np.median([y + fh * 0.5 for _, y, _, fh in hits]))
        # Standard 16:9 webcam overlay size (~24% width x ~28% height of frame)
        cam_w = int(round(w * 0.25))
        cam_h = int(round(h * 0.30))
        cam_x = int(np.clip(avg_cx - cam_w * 0.5, 0, max(0, w - cam_w)))
        cam_y = int(np.clip(avg_cy - cam_h * 0.5, 0, max(0, h - cam_h)))
        return {"detected": True, "x": cam_x, "y": cam_y, "w": cam_w, "h": cam_h}
    except Exception:
        return {"detected": False}
    finally:
        cap.release()


def _extract_audio_features(
    video_path: Path,
    audio_tracks: int,
    step_sec: float = 0.25,
    source_start: float = 0.0,
    range_dur: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-step normalized audio RMS energy and transient spike novelty."""
    if audio_tracks <= 0:
        z = np.zeros(1, dtype=np.float32)
        return z, z

    import uuid
    ffmpeg = resolve_binary("ffmpeg")
    wav_tmp = get_work_dir() / f"_probe_{video_path.stem[:18]}_{uuid.uuid4().hex[:8]}.wav"
    stream_idx = 1 if audio_tracks >= 2 else 0  # Prefer mic track if multi-track OBS/ShadowPlay
    s0 = max(0.0, float(source_start or 0.0))
    rd = float(range_dur) if range_dur is not None and float(range_dur) > 0.0 else None
    cmd = [ffmpeg, "-y", "-v", "error"]
    if s0 > 0.05:
        cmd.extend(["-ss", f"{s0:.3f}"])
    cmd.extend(["-i", str(video_path)])
    if rd is not None and rd > 0.1:
        cmd.extend(["-t", f"{rd:.3f}"])
    cmd.extend([
        "-map",
        f"0:a:{stream_idx}?",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-vn",
        str(wav_tmp),
    ])
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if not wav_tmp.is_file():
        z = np.zeros(1, dtype=np.float32)
        return z, z

    try:
        with wave.open(str(wav_tmp), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    finally:
        wav_tmp.unlink(missing_ok=True)

    chunk = max(1, int(16000 * step_sec))
    n_bins = max(1, len(samples) // chunk)
    trimmed = samples[: n_bins * chunk].reshape(n_bins, chunk)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-9)
    p95 = max(1e-4, float(np.percentile(rms, 95)))
    norm_rms = np.clip(rms / p95, 0.0, 1.5).astype(np.float32)

    onset = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    op95 = max(1e-4, float(np.percentile(onset, 95)))
    norm_onset = np.clip(onset / op95, 0.0, 1.5).astype(np.float32)
    return norm_rms, blend_onset(norm_onset, samples, 16000, step_sec)


def _normalize_motion_scores(scores: np.ndarray) -> np.ndarray:
    p95 = max(0.008, float(np.percentile(scores, 95)))
    return np.clip(scores / p95, 0.0, 1.5).astype(np.float32)


def _motion_scores_from_ffmpeg(
    video_path: Path, duration: float, step_sec: float, source_start: float
) -> np.ndarray | None:
    """Sample a tiny grayscale stream with FFmpeg so highlight scan uses every CPU thread."""
    n_bins = max(1, int(np.ceil(duration / step_sec)))
    scores = np.zeros(n_bins, dtype=np.float32)
    width, height = 160, 90
    fps_out = max(2.0, 1.0 / max(0.08, float(step_sec)))
    try:
        ffmpeg = resolve_binary("ffmpeg")
    except FileNotFoundError:
        return None

    cmd = [ffmpeg, "-hide_banner", "-v", "error", "-threads", "0"]
    s0 = max(0.0, float(source_start or 0.0))
    if s0 > 0.05:
        cmd.extend(["-ss", f"{s0:.3f}"])
    cmd.extend([
        "-i", str(video_path),
        "-t", f"{max(0.2, duration + 0.15):.3f}",
        "-an",
        "-vf", f"fps={fps_out:.4f},scale={width}:{height}:flags=area,format=gray",
        "-f", "rawvideo",
        "-pix_fmt", "gray",
        "pipe:1",
    ])
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None

    frame_bytes = width * height
    n_frames = len(proc.stdout) // frame_bytes
    if n_frames < 2:
        return None
    frames = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, height, width)
    prev = frames[0].astype(np.float32)
    for idx in range(1, n_frames):
        gray = frames[idx].astype(np.float32)
        diff = float(np.mean(np.abs(gray - prev))) / 255.0
        t_sec = idx / fps_out
        b_idx = min(n_bins - 1, int(t_sec / step_sec))
        if diff > scores[b_idx]:
            scores[b_idx] = diff
        prev = gray
    return scores


def _motion_scores_from_opencv(
    video_path: Path, duration: float, step_sec: float, source_start: float
) -> np.ndarray:
    """Fallback motion scan when FFmpeg cannot decode the clip."""
    n_bins = max(1, int(np.ceil(duration / step_sec)))
    scores = np.zeros(n_bins, dtype=np.float32)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return scores

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0 or fps > 240:
            fps = 30.0
        s0 = max(0.0, float(source_start or 0.0))
        if s0 > 0.05:
            cap.set(cv2.CAP_PROP_POS_MSEC, s0 * 1000.0)
        stride = max(1, int(round(fps * step_sec * 0.75)))
        prev_gray = None
        frame_idx = 0
        max_frames = max(2, int(round((duration + 0.15) * fps)))
        while frame_idx < max_frames:
            grabbed = cap.grab()
            if not grabbed:
                break
            if frame_idx % stride == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_NEAREST)
                    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
                    if prev_gray is not None:
                        diff = float(np.mean(np.abs(gray - prev_gray))) / 255.0
                        t_sec = frame_idx / fps
                        b_idx = min(n_bins - 1, int(t_sec / step_sec))
                        if diff > scores[b_idx]:
                            scores[b_idx] = diff
                    prev_gray = gray
            frame_idx += 1
    finally:
        cap.release()
    return scores


def _extract_motion_scan(
    video_path: Path, duration: float, step_sec: float = 0.25, source_start: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized motion energy plus the raw frame-diff bins used for shot cuts."""
    raw = _motion_scores_from_ffmpeg(video_path, duration, step_sec, source_start)
    if raw is None:
        raw = _motion_scores_from_opencv(video_path, duration, step_sec, source_start)
    raw = np.asarray(raw, dtype=np.float32)
    return _normalize_motion_scores(raw), raw


def _extract_motion_energy(
    video_path: Path, duration: float, step_sec: float = 0.25, source_start: float = 0.0
) -> np.ndarray:
    """Compute per-step visual frame-difference motion for any CPU or GPU machine."""
    return _extract_motion_scan(video_path, duration, step_sec, source_start)[0]


def _shot_bounds_from_motion(raw_motion: np.ndarray, duration: float, step_sec: float) -> list[tuple[float, float]]:
    """Split a clip into shots from motion jumps already computed on the 160x90 scan."""
    n = int(len(raw_motion))
    if n < 4 or duration < 1.2:
        return [(0.0, round(duration, 2))]
    series = raw_motion.astype(np.float64)
    delta = np.abs(np.diff(series, prepend=series[0]))
    floor = max(0.012, float(np.median(delta)) * 3.0)
    thresh = max(floor, float(np.percentile(delta, 88)))
    min_bins = max(3, int(round(0.75 / max(0.08, step_sec))))
    cuts = [0]
    last = 0
    for i in range(1, n):
        # Local jump (hard cut or burst start/end), not sustained in-shot motion.
        if float(delta[i]) >= thresh and (i - last) >= min_bins:
            cuts.append(i)
            last = i
    cuts.append(n)
    shots: list[tuple[float, float]] = []
    for a, b in zip(cuts, cuts[1:]):
        s_sec = round(a * step_sec, 2)
        e_sec = round(min(duration, b * step_sec), 2)
        if e_sec - s_sec >= 0.55:
            # Only stitch a tiny positive gap; touching cut points are separate shots.
            if shots and 0 < (s_sec - shots[-1][1]) < 0.12:
                shots[-1] = (shots[-1][0], e_sec)
            else:
                shots.append((s_sec, e_sec))
    if not shots:
        return [(0.0, round(duration, 2))]
    if shots[0][0] > 0.2:
        shots[0] = (0.0, shots[0][1])
    if duration - shots[-1][1] > 0.2:
        shots[-1] = (shots[-1][0], round(duration, 2))
    return shots


def _role_shots(
    shots: list[tuple[float, float]],
    a_pad: np.ndarray,
    m_pad: np.ndarray,
    o_pad: np.ndarray,
    salience: np.ndarray,
    step_sec: float,
) -> list[dict[str, Any]]:
    """Score each shot and assign a cheap film-grammar role."""
    n = max(1, len(salience))
    scored: list[dict[str, Any]] = []
    for s_sec, e_sec in shots:
        i0 = max(0, min(n - 1, int(s_sec / step_sec)))
        i1 = max(i0 + 1, min(n, int(np.ceil(e_sec / step_sec))))
        # Drop the opening cut sample so a hard cut does not leak into the following shot.
        j0, j1 = (i0 + 1, i1) if (i1 - i0) >= 3 else (i0, i1)
        if j1 <= j0:
            j0, j1 = i0, i1
        audio = float(np.max(a_pad[j0:j1])) if j1 > j0 else 0.0
        motion = float(np.max(m_pad[j0:j1])) if j1 > j0 else 0.0
        onset = float(np.max(o_pad[j0:j1])) if j1 > j0 else 0.0
        sal = float(np.max(salience[j0:j1])) if j1 > j0 else 0.0
        scored.append({
            "start": float(s_sec),
            "end": float(e_sec),
            "dur": float(e_sec - s_sec),
            "audio": audio,
            "motion": motion,
            "onset": onset,
            "sal": sal,
            "role": "action",
        })
    if not scored:
        return scored
    peak_cut = float(np.percentile([s["sal"] for s in scored], 68))
    motion_cut = max(0.05, float(np.percentile([s["motion"] for s in scored], 60)))
    for sh in scored:
        lively = sh["motion"] >= motion_cut
        if sh["motion"] < 0.16 and sh["audio"] < 0.28:
            sh["role"] = "dead"
        elif lively:
            sh["role"] = "peak" if sh["sal"] >= peak_cut * 0.9 else "action"
        elif sh["audio"] >= 0.48:
            sh["role"] = "speech"
        else:
            sh["role"] = "action"
    duration = scored[-1]["end"]
    early = [s for s in scored if s["start"] <= duration * 0.42 and s["role"] != "dead"]
    if early:
        est = max(early, key=lambda s: s["dur"] * 0.55 + s["motion"] * 0.45)
        if est["role"] not in ("peak", "speech"):
            est["role"] = "establishing"
    for idx, sh in enumerate(scored):
        if idx == 0:
            continue
        prev = scored[idx - 1]
        if prev["role"] == "peak" and sh["role"] in ("action",) and sh["motion"] >= 0.28:
            sh["role"] = "reaction"
    return scored


def _pad_shot(sh: dict[str, Any], duration: float, pad: float = 0.12) -> tuple[float, float]:
    return max(0.0, round(sh["start"] - pad, 2)), min(duration, round(sh["end"] + pad, 2))


def _grammar_windows(
    trim_mode: str,
    shots: list[dict[str, Any]],
    duration: float,
    step_sec: float,
    o_pad: np.ndarray,
) -> list[list[Any]] | None:
    """Turn scored shots into keep windows using a preset edit grammar (no LLM)."""
    if not shots or duration < 2.0:
        return None
    live = [s for s in shots if s["role"] != "dead"] or list(shots)

    def _spread_pick(cands: list[dict[str, Any]], want: int, min_gap: float) -> list[dict[str, Any]]:
        ranked = sorted(cands, key=lambda s: -s["sal"])
        chosen: list[dict[str, Any]] = []
        for sh in ranked:
            if any(abs(sh["start"] - c["start"]) < min_gap for c in chosen):
                continue
            if any(not (sh["end"] <= c["start"] + 0.12 or sh["start"] >= c["end"] - 0.12) for c in chosen):
                continue
            chosen.append(sh)
            if len(chosen) >= want:
                break
        return sorted(chosen, key=lambda s: s["start"])

    if trim_mode in ("gameplay", "sniper"):
        peaks = [s for s in live if s["role"] in ("peak", "action", "reaction")]
        if len(peaks) < 2:
            extras = sorted((s for s in live if s not in peaks and s["role"] != "speech"), key=lambda s: -s["sal"])
            peaks = peaks + extras[: max(0, 2 - len(peaks))]
        want = min(5, max(2, int(round(duration / 6.0))))
        picked = _spread_pick(peaks or live, want, min_gap=max(1.35, duration * 0.12))
        if len(picked) < 2 and len(live) >= 2:
            picked = _spread_pick(live, min(3, len(live)), min_gap=1.0)
        windows: list[list[Any]] = []
        for sh in picked:
            s_sec, e_sec = _pad_shot(sh, duration, 0.04)
            kind = "peak" if sh["role"] in ("peak", "reaction") else "action"
            windows.append([s_sec, e_sec, sh["sal"], kind])
        return windows or None

    if trim_mode == "event":
        keep: list[dict[str, Any]] = []
        est = next((s for s in live if s["role"] == "establishing"), None)
        if est is not None:
            keep.append(est)
        rest = [s for s in live if s not in keep and s["role"] in ("peak", "reaction", "action")]
        want = min(6, max(2, int(round(duration / 5.5))))
        keep.extend(_spread_pick(rest, max(1, want - len(keep)), min_gap=max(1.5, duration * 0.14)))
        keep = sorted({id(s): s for s in keep}.values(), key=lambda s: s["start"])
        windows = []
        for sh in keep:
            s_sec, e_sec = _pad_shot(sh, duration, 0.10)
            windows.append([s_sec, e_sec, sh["sal"], sh["role"]])
        return windows or None

    if trim_mode == "trendy":
        want = min(7, max(3, int(round(duration / 3.0))))
        cands = [s for s in live if s["role"] in ("peak", "reaction", "action")] or live
        picked = _spread_pick(cands, want, min_gap=0.85)
        windows = []
        for sh in picked:
            if sh["dur"] <= 3.05:
                s_sec, e_sec = _pad_shot(sh, duration, 0.04)
            else:
                i0 = max(0, min(len(o_pad) - 1, int(sh["start"] / step_sec)))
                i1 = max(i0 + 1, min(len(o_pad), int(np.ceil(sh["end"] / step_sec))))
                rel = int(np.argmax(o_pad[i0:i1])) if i1 > i0 else 0
                center = (i0 + rel + 0.5) * step_sec
                s_sec = max(sh["start"], round(center - 0.85, 2))
                e_sec = min(sh["end"], round(center + 0.85, 2))
            if e_sec - s_sec >= 0.9:
                windows.append([s_sec, e_sec, sh["sal"], "trendy"])
        return windows or None

    if trim_mode == "velocity":
        n_beats = min(4, max(1, int(round(duration / 5.0))))
        cands = [s for s in live if s["role"] in ("peak", "action", "reaction")] or live
        picked = _spread_pick(cands, n_beats, min_gap=max(1.2, duration / max(3.0, n_beats + 1)))
        if not picked:
            return None
        windows = []
        for z_idx, sh in enumerate(picked):
            peak_t = (sh["start"] + sh["end"]) * 0.5
            prev_end = windows[-1][1] if windows else 0.0
            rush_s = max(sh["start"], prev_end, round(peak_t - 1.5, 2))
            rush_e = min(duration - 0.45, round(peak_t - 0.28, 2))
            imp_s = max(rush_e if rush_e - rush_s >= 0.45 else rush_s, round(peak_t - 0.28, 2))
            imp_e = min(sh["end"], duration - 0.2, round(imp_s + 0.85, 2))
            exit_s = imp_e
            exit_e = min(sh["end"], duration, round(exit_s + 1.05, 2))
            if rush_e - rush_s >= 0.45:
                windows.append([rush_s, rush_e, f"Rush #{z_idx + 1}", "action", {"speed": 1.75, "trans_out": {"style": "zoomin", "duration": 0.14}}])
            if imp_e - imp_s >= 0.42:
                windows.append([imp_s, imp_e, f"Impact #{z_idx + 1}", "peak", {"speed": 0.58, "trans_out": {"style": "flash", "duration": 0.14}}])
            if exit_e - exit_s >= 0.45:
                windows.append([exit_s, exit_e, f"Snap #{z_idx + 1}", "action", {"speed": 1.45, "trans_out": {"style": "whoosh", "duration": 0.14}}])
        return windows or None

    return None


def _build_gemini_proxy(video_path: Path, duration: float, source_start: float = 0.0) -> Path | None:
    """Render a compact 360p@2fps proxy clip (~1-3 MB) so Gemini video analysis uploads cleanly."""
    ffmpeg = resolve_binary("ffmpeg")
    proxy = get_work_dir() / f"_gemini_proxy_{video_path.stem[:20]}.mp4"
    s0 = max(0.0, float(source_start or 0.0))
    cmd = [ffmpeg, "-y"]
    if s0 > 0.05:
        cmd.extend(["-ss", f"{s0:.3f}"])
    cmd.extend([
        "-i",
        str(video_path),
        "-vf",
        "scale=-2:360,fps=2",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "34",
        "-c:a",
        "aac",
        "-b:a",
        "48k",
        "-t",
        str(min(duration, 240.0)),
        str(proxy),
    ])
    res = subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return proxy if res.returncode == 0 and proxy.is_file() else None


def _windows_to_timeline(
    keep_windows: list[Any],
    duration: float,
) -> list[dict[str, Any]]:
    """Expand keep windows into full timeline segments (kept + skipped dead air)."""
    segments: list[dict[str, Any]] = []
    cursor = 0.0
    seg_id = 1

    for entry in keep_windows:
        if len(entry) >= 5 and isinstance(entry[4], dict):
            start, end, label, kind, extras = entry[0], entry[1], entry[2], entry[3], entry[4]
        else:
            start, end, label, kind = entry[0], entry[1], entry[2], entry[3]
            extras = {}
        start = max(0.0, min(duration, round(start, 2)))
        end = max(start, min(duration, round(end, 2)))
        if end - start < 0.45:
            continue
        if start - cursor >= 0.55:
            segments.append({
                "id": seg_id,
                "start": round(cursor, 2),
                "end": round(start, 2),
                "dur": round(start - cursor, 1),
                "label": "Dead Pause",
                "type": "dead",
                "keep": False,
            })
            seg_id += 1
        seg_dict: dict[str, Any] = {
            "id": seg_id,
            "start": round(start, 2),
            "end": round(end, 2),
            "dur": round(end - start, 1),
            "label": label,
            "type": kind,
            "keep": True,
        }
        if extras:
            seg_dict.update(extras)
        segments.append(seg_dict)
        seg_id += 1
        cursor = end

    if duration - cursor >= 0.55:
        segments.append({
            "id": seg_id,
            "start": round(cursor, 2),
            "end": round(duration, 2),
            "dur": round(duration - cursor, 1),
            "label": "Outro Pause",
            "type": "dead",
            "keep": False,
        })

    if not any(s["keep"] for s in segments):
        return [{
            "id": 1,
            "start": 0.0,
            "end": round(duration, 2),
            "dur": round(duration, 1),
            "label": "Highlight",
            "type": "peak",
            "keep": True,
        }]
    return segments


def analyze_clip(
    video_path: Path,
    trim_mode: str = "gameplay",
    sensitivity: int = 72,
    preroll: float = 2.5,
    postroll: float = 1.5,
    use_gemini: bool = False,
    gemini_api_key: str = "",
    gemini_model: str = "gemini-3.8-flash",
    remove_fillers: bool = True,
    face_tracking: bool = True,
    source_start: float = 0.0,
    source_end: float | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Run full clip analysis bounded cleanly to [source_start, source_end]."""
    def emit(pct: int, msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(pct, msg)
            except Exception:
                pass

    trim_mode = "gameplay" if trim_mode == "sniper" else trim_mode
    emit(8, "Probing video metadata & color profile...")
    meta = probe_clip(video_path)
    full_dur = max(0.5, float(meta["duration"]))
    s0 = max(0.0, min(max(0.0, full_dur - 0.5), float(source_start or 0.0)))
    e0 = full_dur if source_end is None else max(s0 + 0.5, min(full_dur, float(source_end)))
    range_dur = max(0.5, e0 - s0)
    meta["source_full_duration"] = round(full_dur, 3)
    meta["source_start"] = round(s0, 3)
    meta["source_end"] = round(e0, 3)
    meta["duration"] = round(range_dur, 3)

    with ThreadPoolExecutor(max_workers=2) as _cp_pool:
        f_color = _cp_pool.submit(analyze_raw_color_profile, video_path, meta)
        res = _analyze_clip_body(
            video_path=video_path,
            meta=meta,
            trim_mode=trim_mode,
            sensitivity=sensitivity,
            preroll=preroll,
            postroll=postroll,
            use_gemini=use_gemini,
            gemini_api_key=gemini_api_key,
            gemini_model=gemini_model,
            remove_fillers=remove_fillers,
            face_tracking=face_tracking,
            progress_cb=progress_cb,
            emit=emit,
        )
        color_profile = f_color.result()
    res["color_profile"] = color_profile
    res["local_packs"] = pack_status()
    return res


def _audio_features_and_waveform(
    video_path: Path,
    audio_tracks: int,
    duration: float,
    step_sec: float = 0.25,
    source_start: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Decode audio once for single-track clips to compute BOTH salience features AND NLE waveform bars."""
    if int(audio_tracks or 0) <= 0:
        z = np.zeros(1, dtype=np.float32)
        return z, z, [18] * 160

    if audio_tracks == 1:
        samples, _ = _extract_mono_pcm_16k(video_path, 1, source_start=source_start, range_dur=duration)
        if len(samples) < 160:
            z = np.zeros(1, dtype=np.float32)
            return z, z, [18] * 160
        waveform = _waveform_from_pcm(samples, duration, bars=160)
        chunk = max(1, int(16000 * step_sec))
        n_bins = max(1, len(samples) // chunk)
        trimmed = samples[: n_bins * chunk].reshape(n_bins, chunk)
        rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-9)
        p95 = max(1e-4, float(np.percentile(rms, 95)))
        norm_rms = np.clip(rms / p95, 0.0, 1.5).astype(np.float32)
        onset = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
        op95 = max(1e-4, float(np.percentile(onset, 95)))
        norm_onset = np.clip(onset / op95, 0.0, 1.5).astype(np.float32)
        return norm_rms, blend_onset(norm_onset, samples, 16000, step_sec), waveform

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_feat = pool.submit(_extract_audio_features, video_path, audio_tracks, step_sec, source_start, duration)
        f_wf = pool.submit(_extract_waveform_bars, video_path, duration, audio_tracks, 160, source_start)
        audio_e, onset_e = f_feat.result()
        waveform = f_wf.result()
    return audio_e, onset_e, waveform


def _analyze_clip_body(
    video_path: Path,
    meta: dict[str, Any],
    trim_mode: str,
    sensitivity: int,
    preroll: float,
    postroll: float,
    use_gemini: bool,
    gemini_api_key: str,
    gemini_model: str,
    remove_fillers: bool,
    face_tracking: bool,
    progress_cb: Callable[[int, str], None] | None,
    emit: Callable[[int, str], None],
) -> dict[str, Any]:
    """Execute timeline segmentation for any trim mode on already-probed metadata."""
    duration = max(0.5, float(meta["duration"]))
    s0 = max(0.0, float(meta.get("source_start") or 0.0))

    if trim_mode in ("full", "interview"):
        emit(18, "Scanning facecam & framing...")
        facecam = detect_facecam_box(video_path, duration, source_start=s0)

        if trim_mode == "full":
            emit(60, "Scanning speaker framing & full waveform...")
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_crop = (
                    pool.submit(_detect_active_speaker_crops, video_path, [(0.0, round(duration, 2))], facecam, s0)
                    if face_tracking
                    else None
                )
                f_wf = pool.submit(_extract_waveform_bars, video_path, duration, int(meta.get("audio_tracks", 1)), 160, s0)
                crop_info = f_crop.result()[0] if f_crop is not None else {"crop_cx": 0.5, "crop_cy": 0.45, "speaker_pos": "center"}
                waveform = f_wf.result()
            segments = [{
                "id": 1,
                "start": 0.0,
                "end": round(duration, 2),
                "dur": round(duration, 1),
                "label": "Full Clip",
                "type": "action",
                "keep": True,
                **crop_info,
            }]
            emit(100, "Full clip ready.")
            return {
                "meta": meta,
                "facecam": facecam,
                "segments": segments,
                "waveform": waveform,
                "engine": "full_clip",
                "gemini_summary": None,
                "suggested_title": Path(meta["name"]).stem.replace("_", " ").title(),
            }

        return _run_interview_analysis(
            video_path,
            meta,
            facecam,
            duration,
            sensitivity=sensitivity,
            remove_fillers=remove_fillers,
            face_tracking=face_tracking,
            source_start=s0,
            progress_cb=progress_cb,
        )

    step = 0.25
    emit(30, "Scanning facecam, audio peaks & motion in parallel...")
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_cam = pool.submit(detect_facecam_box, video_path, duration, s0)
        f_aud = pool.submit(_audio_features_and_waveform, video_path, int(meta.get("audio_tracks", 1)), duration, step, s0)
        f_mot = pool.submit(_extract_motion_scan, video_path, duration, step, s0)
        facecam = f_cam.result()
        audio_e, onset_e, waveform = f_aud.result()
        motion_e, motion_raw = f_mot.result()

    emit(74, "Building highlight timeline cuts...")
    n_bins = max(len(audio_e), len(motion_e), len(onset_e))
    a_pad = np.pad(audio_e, (0, max(0, n_bins - len(audio_e))))
    o_pad = np.pad(onset_e, (0, max(0, n_bins - len(onset_e))))
    m_pad = np.pad(motion_e, (0, max(0, n_bins - len(motion_e))))
    combined = 0.48 * a_pad + 0.34 * m_pad + 0.18 * o_pad

    # Optional Gemini Multimodal Video Highlight Brain
    gemini_result = None
    gemini_error: str | None = None
    if use_gemini and gemini_api_key.strip():
        emit(76, "Sending lightweight proxy to Gemini AI...")
        proxy = _build_gemini_proxy(video_path, duration, source_start=s0)
        if proxy:
            try:
                gemini_result = analyze_video_highlights(proxy, duration, trim_mode, gemini_api_key, gemini_model)
                if gemini_result and gemini_result.get("_error"):
                    gemini_error = str(gemini_result.get("_error"))
                    gemini_result = None
            finally:
                proxy.unlink(missing_ok=True)
        else:
            gemini_error = "Could not build video proxy for Gemini."

    if gemini_result and gemini_result.get("segments"):
        raw_windows = []
        for seg in gemini_result["segments"]:
            gs0 = max(0.0, float(seg["start"]) - min(preroll, 2.0))
            ge0 = min(duration, float(seg["end"]) + min(postroll, 1.5))
            raw_windows.append((gs0, ge0, str(seg.get("label") or "Clutch")[:16], str(seg.get("kind") or "peak")))
        raw_windows.sort(key=lambda x: x[0])
        merged: list[tuple[float, float, str, str]] = []
        for gs0, ge0, lbl, knd in raw_windows:
            if merged and gs0 - merged[-1][1] <= 1.2:
                ps, pe, pl, pk = merged[-1]
                merged[-1] = (ps, max(pe, ge0), pl, "peak" if "peak" in (pk, knd) else "action")
            else:
                merged.append((gs0, ge0, lbl, knd))
        segments = _windows_to_timeline(merged, duration)
        return {
            "meta": meta,
            "facecam": facecam,
            "segments": segments,
            "waveform": waveform,
            "engine": "gemini_multimodal",
            "gemini_model": gemini_result.get("model_used"),
            "gemini_fallback_note": gemini_result.get("fallback_note"),
            "gemini_summary": gemini_result.get("summary"),
            "suggested_title": gemini_result.get("suggested_title"),
        }

    # Local Audio + Motion Highlight & Dead-Air Engine (CPU, Intel, AMD, NVIDIA)
    from scipy.ndimage import median_filter
    from scipy.signal import find_peaks

    sens = float(np.clip(sensitivity, 20, 95))
    pre_s = max(0.3, min(float(preroll), 2.5))
    post_s = max(0.3, min(float(postroll), 2.0))

    # Subtract slow baseline (~5s window) so steady ambience/BGM doesn't mask real action spikes
    smooth_e = np.convolve(combined, np.ones(3, dtype=np.float32) / 3.0, mode="same")
    base_len = max(5, min(len(smooth_e), int(round(5.0 / step))))
    baseline = median_filter(smooth_e, size=base_len)
    salience = np.maximum(0.0, smooth_e - baseline * 0.72) + 0.35 * smooth_e

    motion_shots = _shot_bounds_from_motion(motion_raw, duration, step)
    psd_shots = detect_shot_bounds(video_path, duration, s0)
    if psd_shots and len(psd_shots) >= 2:
        shot_bounds = psd_shots
    else:
        shot_bounds = motion_shots
    scored_shots = _role_shots(shot_bounds, a_pad, m_pad, o_pad, salience, step)
    used_grammar = False
    windows: list[list[Any]] = []
    grammar = _grammar_windows(trim_mode, scored_shots, duration, step, o_pad)
    if grammar and not (
        trim_mode in ("gameplay", "sniper") and duration >= 8.0 and len(grammar) < 2
    ):
        windows = grammar
        used_grammar = True
    elif trim_mode == "velocity" and duration >= 2.0:
        # Velocity Speed-Ramp Montage: slice highlights into Rush (1.75x) -> Impact Peak (0.58x) -> Exit (1.45x)
        n_beats = min(4, max(1, int(round(duration / 5.0))))
        trend_score = 0.40 * o_pad + 0.35 * m_pad + 0.25 * a_pad + 0.20 * salience
        zone_edges = np.linspace(0, len(trend_score), n_beats + 1, dtype=int)
        for z_idx in range(n_beats):
            z0, z1 = int(zone_edges[z_idx]), int(zone_edges[z_idx + 1])
            if z1 <= z0:
                continue
            local_slice = trend_score[z0:z1]
            margin = min(2, (z1 - z0) // 5)
            best_rel = int(np.argmax(local_slice[margin : max(margin + 1, len(local_slice) - margin)])) + margin
            peak_t = (z0 + best_rel + 0.5) * step
            zone_start = max(0.0, z0 * step)
            zone_end = min(duration, z1 * step)
            prev_end = windows[-1][1] if windows else 0.0
            rush_s = max(zone_start, prev_end, round(peak_t - 1.5, 2))
            rush_e = min(duration - 1.0, round(peak_t - 0.35, 2))
            imp_s = max(rush_e if rush_e - rush_s >= 0.55 else rush_s, round(peak_t - 0.35, 2))
            imp_e = min(duration - 0.45, round(imp_s + 0.85, 2))
            exit_s = imp_e
            exit_e = min(zone_end, duration, round(exit_s + 1.05, 2))

            if rush_e - rush_s >= 0.55:
                windows.append([rush_s, rush_e, f"Rush #{z_idx + 1}", "action", {"speed": 1.75, "trans_out": {"style": "zoomin", "duration": 0.14}}])
            if imp_e - imp_s >= 0.48:
                windows.append([imp_s, imp_e, f"Impact #{z_idx + 1}", "peak", {"speed": 0.58, "trans_out": {"style": "flash", "duration": 0.14}}])
            if exit_e - exit_s >= 0.55:
                windows.append([exit_s, exit_e, f"Snap #{z_idx + 1}", "action", {"speed": 1.45, "trans_out": {"style": "whoosh", "duration": 0.14}}])
        if not windows:
            t1 = round(duration * 0.38, 2)
            t2 = round(duration * 0.68, 2)
            windows = [
                [0.0, max(0.55, t1), "Rush #1", "action", {"speed": 1.75, "trans_out": {"style": "zoomin", "duration": 0.14}}],
                [max(0.55, t1), max(1.1, t2), "Impact #1", "peak", {"speed": 0.58, "trans_out": {"style": "flash", "duration": 0.14}}],
                [max(1.1, t2), round(duration, 2), "Snap #1", "action", {"speed": 1.45}],
            ]
    elif trim_mode == "trendy" and duration >= 4.0:
        # Trendy Beat Montage: tight 1.1-2.1s cuts synced to motion + audio transients
        n_beats = min(7, max(3, int(round(duration / 3.0))))
        target_total = min(22.0, max(4.0, duration * 0.52))
        beat_len = max(1.1, min(2.1, target_total / n_beats))
        trend_score = 0.36 * o_pad + 0.34 * m_pad + 0.30 * a_pad + 0.25 * salience

        zone_edges = np.linspace(0, len(trend_score), n_beats + 1, dtype=int)
        for z_idx in range(n_beats):
            z0, z1 = int(zone_edges[z_idx]), int(zone_edges[z_idx + 1])
            if z1 <= z0:
                continue
            local_slice = trend_score[z0:z1]
            margin = min(1, (z1 - z0) // 4)
            best_rel = int(np.argmax(local_slice[margin : max(margin + 1, len(local_slice) - margin)])) + margin
            center_t = (z0 + best_rel + 0.5) * step
            half_b = beat_len * 0.5
            s_sec = max(0.0, round(center_t - half_b, 2))
            e_sec = min(duration, round(center_t + half_b, 2))
            if windows and s_sec <= windows[-1][1] + 0.55:
                shift = (windows[-1][1] + 0.60) - s_sec
                s_sec = min(duration - 0.9, s_sec + shift)
                e_sec = min(duration, max(s_sec + 0.9, e_sec + shift))
            if e_sec - s_sec >= 0.9:
                windows.append([s_sec, e_sec, float(trend_score[z0 + best_rel]), "trendy"])
    elif trim_mode == "event" and duration >= 5.0:
        # Event Recap / Reel Montage: distribute punchy scene & crowd cuts across the full timeline
        n_beats = min(6, max(2, int(round(duration / 5.5))))
        target_total = min(30.0, max(5.0, duration * 0.55))
        beat_len = max(1.6, min(4.0, (target_total / n_beats)))
        event_score = 0.45 * m_pad + 0.35 * a_pad + 0.20 * salience

        zone_edges = np.linspace(0, len(event_score), n_beats + 1, dtype=int)
        for z_idx in range(n_beats):
            z0, z1 = int(zone_edges[z_idx]), int(zone_edges[z_idx + 1])
            if z1 <= z0:
                continue
            local_slice = event_score[z0:z1]
            # Avoid clipping right on a zone boundary so crossfaded scene transitions breathe
            margin = min(2, (z1 - z0) // 4)
            best_rel = int(np.argmax(local_slice[margin : max(margin + 1, len(local_slice) - margin)])) + margin
            center_t = (z0 + best_rel + 0.5) * step
            half_b = beat_len * 0.5
            s_sec = max(0.0, round(center_t - half_b, 2))
            e_sec = min(duration, round(center_t + half_b, 2))
            if windows and s_sec <= windows[-1][1] + 0.75:
                shift = (windows[-1][1] + 0.85) - s_sec
                s_sec = min(duration - 1.2, s_sec + shift)
                e_sec = min(duration, max(s_sec + 1.2, e_sec + shift))
            if e_sec - s_sec >= 1.2:
                windows.append([s_sec, e_sec, float(event_score[z0 + best_rel]), "event"])
    elif trim_mode in ("gameplay", "sniper") and duration >= 6.0:
        # Target crisp highlight bursts (~35-55% on short clips, 15-35s max on longer clips)
        budget_sec = min(34.0, max(4.5, duration * 0.50))
        min_sep_sec = max(2.2, min(5.5, duration / 4.2))
        dist_bins = max(4, int(round(min_sep_sec / step)))
        prom = max(0.05, float(np.std(salience)) * 0.30)
        peaks, props = find_peaks(salience, distance=dist_bins, prominence=prom)

        if len(peaks) == 0:
            best_idx = int(np.argmax(salience))
            peaks = np.array([best_idx])

        # Rank local peaks by salience score and take non-overlapping highlights up to budget
        ranked_idx = sorted(peaks, key=lambda idx: float(salience[idx]), reverse=True)
        chosen: list[list[Any]] = []
        acc_dur = 0.0
        half_cap = max(2.5, (budget_sec / max(1, min(len(ranked_idx), 3))) * 0.55)
        pre_s = min(pre_s, half_cap)
        post_s = min(post_s, half_cap)

        for p_idx in ranked_idx:
            # Expand slightly around peak only while still near peak energy
            p_val = float(salience[p_idx])
            l_i, r_i = int(p_idx), int(p_idx)
            while l_i > 0 and salience[l_i - 1] >= p_val * 0.62 and (p_idx - l_i) * step < 2.2:
                l_i -= 1
            while r_i + 1 < len(salience) and salience[r_i + 1] >= p_val * 0.62 and (r_i - p_idx) * step < 2.2:
                r_i += 1
            s_sec = max(0.0, l_i * step - pre_s)
            e_sec = min(duration, (r_i + 1) * step + post_s)
            if e_sec - s_sec < 1.8:
                mid = (s_sec + e_sec) * 0.5
                s_sec = max(0.0, mid - 1.1)
                e_sec = min(duration, mid + 1.1)

            # Skip if overlapping heavily with already picked higher-scoring peak
            overlaps = any(not (e_sec <= c[0] + 0.4 or s_sec >= c[1] - 0.4) for c in chosen)
            if overlaps and chosen:
                continue

            dur_w = e_sec - s_sec
            if chosen and acc_dur + dur_w > budget_sec:
                if acc_dur >= min(12.0, budget_sec * 0.72):
                    continue
                e_sec = min(e_sec, s_sec + max(1.8, budget_sec - acc_dur))
                dur_w = e_sec - s_sec

            kind = "peak" if p_val >= float(np.percentile(salience, 75)) else "action"
            chosen.append([s_sec, e_sec, p_val, kind])
            acc_dur += dur_w
            if acc_dur >= budget_sec or len(chosen) >= 6:
                break

        windows = sorted(chosen, key=lambda w: w[0])
    else:
        # Dead-Air Cut: remove quiet / idle segments cleanly based on sensitivity slider
        sens_norm = (sens - 20.0) / 75.0
        lo = float(np.percentile(smooth_e, 15))
        hi = float(np.percentile(smooth_e, 92))
        thresh = lo + (0.48 - 0.34 * sens_norm) * max(0.05, hi - lo)
        active = smooth_e >= thresh

        i = 0
        while i < len(active):
            if active[i]:
                j = i
                while j < len(active) and active[j]:
                    j += 1
                peak_val = float(np.max(salience[i:j]))
                s_sec = max(0.0, i * step - min(pre_s, 1.0))
                e_sec = min(duration, j * step + min(post_s, 0.8))
                kind = "peak" if peak_val >= max(0.55, thresh * 1.4) else "action"
                if windows and s_sec - windows[-1][1] <= 0.6:
                    windows[-1][1] = max(windows[-1][1], e_sec)
                    windows[-1][2] = max(windows[-1][2], peak_val)
                    if kind == "peak":
                        windows[-1][3] = "peak"
                else:
                    windows.append([s_sec, e_sec, peak_val, kind])
                i = j
            else:
                i += 1

        if not windows:
            best_idx = int(np.argmax(salience))
            s_sec = max(0.0, best_idx * step - min(pre_s, 2.0))
            e_sec = min(duration, best_idx * step + min(post_s, 2.0))
            windows = [[s_sec, e_sec, float(salience[best_idx]), "peak"]]

    # Clean merge of touching windows (<0.45s gap) unless shot grammar or speed-ramps already spaced them
    has_velocity_meta = any(len(w) >= 5 and isinstance(w[4], dict) and "speed" in w[4] for w in windows)
    if not has_velocity_meta and not used_grammar:
        merged_w: list[list[Any]] = []
        for w in windows:
            if merged_w and w[0] - merged_w[-1][1] <= 0.45:
                merged_w[-1][1] = max(merged_w[-1][1], w[1])
                merged_w[-1][2] = max(merged_w[-1][2], w[2])
                if w[3] == "peak":
                    merged_w[-1][3] = "peak"
            else:
                merged_w.append(w)
        windows = merged_w

    if trim_mode == "velocity":
        labeled = [
            (w[0], w[1], w[2], w[3], w[4] if len(w) >= 5 else {"speed": 1.0})
            for w in windows
        ]
    elif trim_mode == "trendy":
        best_pos = max(range(len(windows)), key=lambda i: windows[i][2]) if windows else 0
        trend_names = ("Trend", "Beat", "Pop")
        labeled = [
            (w[0], w[1], f"{trend_names[idx % len(trend_names)]} #{idx+1}", "peak" if idx == best_pos else "action")
            for idx, w in enumerate(windows)
        ]
    elif trim_mode == "event":
        role_label = {
            "establishing": "Scene",
            "peak": "Peak",
            "reaction": "Crowd",
            "action": "Action",
            "speech": "Talk",
            "event": "Scene",
        }
        labeled = [
            (
                w[0],
                w[1],
                f"{role_label.get(str(w[3]), 'Scene')} #{idx + 1}",
                "peak" if str(w[3]) in ("peak", "reaction") else "action",
            )
            for idx, w in enumerate(windows)
        ]
    else:
        labeled = [
            (w[0], w[1], f"Clutch #{idx+1}" if w[3] == "peak" else f"Action #{idx+1}", w[3])
            for idx, w in enumerate(windows)
        ]
    segments = _windows_to_timeline(labeled, duration)
    kept_segs = [s for s in segments if s.get("keep")]
    if kept_segs and face_tracking:
        emit(84, "Tracking face & active speaker focus...")
        crops = _detect_active_speaker_crops(
            video_path, [(float(s["start"]), float(s["end"])) for s in kept_segs], facecam, source_start=s0
        )
        for seg, crop_info in zip(kept_segs, crops):
            seg.update(crop_info)
    else:
        for seg in kept_segs:
            seg.setdefault("crop_cx", 0.5)
            seg.setdefault("crop_cy", 0.45)
            seg.setdefault("speaker_pos", "center")
    emit(92, "Computing A1 audio waveform...")
    waveform = _extract_waveform_bars(video_path, duration, int(meta.get("audio_tracks", 1)), bars=160, source_start=s0)
    emit(100, "Scan complete.")
    return {
        "meta": meta,
        "facecam": facecam,
        "segments": segments,
        "waveform": waveform,
        "engine": "local_scene_grammar" if used_grammar else "local_signal",
        "gemini_summary": None,
        "gemini_error": gemini_error,
        "suggested_title": Path(meta["name"]).stem.replace("_", " ").title(),
    }
