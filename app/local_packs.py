"""CPU-first PySceneDetect, librosa, and MediaPipe helpers. GPU on when the machine supports it."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.paths import get_bundle_root

_LOCK = threading.Lock()
_MP_DETECTOR: Any = None
_MP_DELEGATE: str | None = None  # "gpu" | "cpu"
_STATUS_CACHE: dict[str, Any] | None = None


def _try_import(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def _gpu_should_try() -> bool:
    try:
        from app.system_probe import detect_gpu_and_nvenc

        info = detect_gpu_and_nvenc()
        vendor = str(info.get("vendor") or "cpu").lower()
        return vendor in ("nvidia", "amd", "intel", "gpu")
    except Exception:
        return False


def pack_status(force: bool = False) -> dict[str, Any]:
    """Availability of bundled local packs (no extra decode)."""
    global _STATUS_CACHE
    if _STATUS_CACHE is not None and not force:
        return dict(_STATUS_CACHE)
    mp_ok = _try_import("mediapipe")
    status = {
        "scenedetect": _try_import("scenedetect"),
        "librosa": _try_import("librosa"),
        "mediapipe": mp_ok,
        "mediapipe_delegate": _MP_DELEGATE or ("gpu" if mp_ok and _gpu_should_try() else ("cpu" if mp_ok else None)),
        "face_model": str(_face_model_path()) if _face_model_path() else None,
    }
    _STATUS_CACHE = dict(status)
    return status


def _face_model_path() -> Path | None:
    root = get_bundle_root()
    for name in ("blaze_face_short_range.tflite", "blaze_face_short_range.task"):
        cand = root / "assets" / "models" / name
        if cand.is_file() and cand.stat().st_size > 1000:
            return cand
    return None


def _create_face_detector(delegate_name: str) -> Any:
    from mediapipe.tasks.python.core import base_options as base_opts
    from mediapipe.tasks.python.vision import face_detector as fd

    model = _face_model_path()
    if model is None:
        raise FileNotFoundError("MediaPipe face model missing")
    Delegate = base_opts.BaseOptions.Delegate
    delegate = Delegate.GPU if delegate_name == "gpu" else Delegate.CPU
    options = fd.FaceDetectorOptions(
        base_options=base_opts.BaseOptions(model_asset_path=str(model), delegate=delegate),
        min_detection_confidence=0.42,
    )
    return fd.FaceDetector.create_from_options(options)


def _get_face_detector() -> tuple[Any | None, str | None]:
    """Return a cached FaceDetector. GPU is tried first on real GPUs, then CPU."""
    global _MP_DETECTOR, _MP_DELEGATE, _STATUS_CACHE
    with _LOCK:
        if _MP_DETECTOR is not None:
            return _MP_DETECTOR, _MP_DELEGATE
        if not _try_import("mediapipe") or _face_model_path() is None:
            return None, None
        order = ["gpu", "cpu"] if _gpu_should_try() else ["cpu"]
        last_err: Exception | None = None
        for name in order:
            try:
                det = _create_face_detector(name)
                _MP_DETECTOR = det
                _MP_DELEGATE = name
                _STATUS_CACHE = None
                return _MP_DETECTOR, _MP_DELEGATE
            except Exception as exc:
                last_err = exc
                continue
        if last_err:
            _MP_DELEGATE = "cpu-failed"
        return None, _MP_DELEGATE


def detect_faces_bgr(bgr: np.ndarray) -> list[dict[str, float]]:
    """Detect faces in a BGR frame. Empty list if MediaPipe is unavailable."""
    detector, _ = _get_face_detector()
    if detector is None or bgr is None or bgr.size == 0:
        return []
    try:
        import mediapipe as mp

        h, w = bgr.shape[:2]
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(image)
        faces: list[dict[str, float]] = []
        for det in list(getattr(result, "detections", None) or []):
            box = getattr(det, "bounding_box", None)
            if box is None:
                continue
            ox = float(getattr(box, "origin_x", 0))
            oy = float(getattr(box, "origin_y", 0))
            bw = float(getattr(box, "width", 0))
            bh = float(getattr(box, "height", 0))
            if bw <= 1 or bh <= 1:
                continue
            score = 0.5
            cats = getattr(det, "categories", None) or []
            if cats:
                score = float(getattr(cats[0], "score", 0.5) or 0.5)
            cx = max(0.05, min(0.95, (ox + bw * 0.5) / float(max(1, w))))
            cy = max(0.08, min(0.92, (oy + bh * 0.45) / float(max(1, h))))
            faces.append({
                "cx": cx,
                "cy": cy,
                "score": score,
                "w": bw / float(max(1, w)),
                "h": bh / float(max(1, h)),
            })
        return faces
    except Exception:
        return []


def detect_shot_bounds(
    video_path: Path,
    duration: float,
    source_start: float = 0.0,
) -> list[tuple[float, float]] | None:
    """PySceneDetect Adaptive/Content cuts on a downscaled stream. None = use motion fallback."""
    if duration < 1.2:
        return None
    try:
        from scenedetect import ContentDetector, SceneManager, open_video
        try:
            from scenedetect.detectors import AdaptiveDetector
        except Exception:
            AdaptiveDetector = None  # type: ignore[misc, assignment]
    except Exception:
        return None

    video = None
    try:
        video = open_video(str(video_path), backend="opencv")
        fps = float(video.frame_rate or 30.0)
        width = int((video.frame_size or (1280, 720))[0] or 1280)
        sm = SceneManager()
        sm.auto_downscale = False
        sm.downscale = max(1, int(round(width / 160.0)))
        min_len = max(8, int(round(fps * 0.75)))
        if AdaptiveDetector is not None:
            sm.add_detector(AdaptiveDetector(adaptive_threshold=3.0, min_scene_len=min_len))
        else:
            sm.add_detector(ContentDetector(threshold=27.0, min_scene_len=min_len))
        s0 = max(0.0, float(source_start or 0.0))
        if s0 > 0.05 and getattr(video, "is_seekable", False):
            try:
                video.seek(s0)
            except Exception:
                pass
        frame_skip = max(0, int(round(fps / 12.0)) - 1)
        sm.detect_scenes(video, duration=float(duration), show_progress=False, frame_skip=frame_skip)
        raw = sm.get_scene_list()
        shots: list[tuple[float, float]] = []
        for start_tc, end_tc in raw:
            s_sec = max(0.0, round(float(start_tc.get_seconds()) - s0, 2))
            e_sec = max(s_sec + 0.55, min(duration, round(float(end_tc.get_seconds()) - s0, 2)))
            if e_sec - s_sec < 0.55:
                continue
            if shots and 0 < (s_sec - shots[-1][1]) < 0.12:
                shots[-1] = (shots[-1][0], e_sec)
            else:
                shots.append((s_sec, e_sec))
        if not shots:
            return None
        if shots[0][0] > 0.2:
            shots[0] = (0.0, shots[0][1])
        if duration - shots[-1][1] > 0.2:
            shots[-1] = (shots[-1][0], round(duration, 2))
        return shots
    except Exception:
        return None
    finally:
        if video is not None:
            try:
                video.close()
            except Exception:
                pass


def librosa_onset_bins(
    samples: np.ndarray,
    sr: int,
    step_sec: float,
    n_bins: int,
) -> np.ndarray | None:
    """Beat/onset envelope from already-decoded PCM, mapped onto analyzer bins."""
    if samples is None or len(samples) < int(sr * 0.4) or n_bins < 2:
        return None
    try:
        import librosa
    except Exception:
        return None
    try:
        y = np.asarray(samples, dtype=np.float32)
        hop = max(64, int(sr * 0.032))
        env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
        times = librosa.times_like(env, sr=sr, hop_length=hop)
        out = np.zeros(int(n_bins), dtype=np.float32)
        for t_sec, val in zip(times, env):
            b = int(float(t_sec) / max(0.08, step_sec))
            if 0 <= b < n_bins:
                out[b] = max(out[b], float(val))
        p95 = max(1e-4, float(np.percentile(out, 95)))
        return np.clip(out / p95, 0.0, 1.5).astype(np.float32)
    except Exception:
        return None


def blend_onset(rms_onset: np.ndarray, samples: np.ndarray, sr: int, step_sec: float) -> np.ndarray:
    """Prefer librosa onsets when available, blended with RMS transients."""
    lo = librosa_onset_bins(samples, sr, step_sec, len(rms_onset))
    if lo is None or len(lo) == 0:
        return rms_onset
    n = min(len(lo), len(rms_onset))
    return (0.62 * lo[:n] + 0.38 * rms_onset[:n]).astype(np.float32)
