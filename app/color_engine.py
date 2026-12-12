"""Color correction engine for raw, flat/Log, HDR, and SDR videos."""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_COLOR_GRADE: dict[str, Any] = {
    "enabled": False,
    "preset": "none",
    "exposure": 0.0,
    "contrast": 1.0,
    "highlights": 0.0,
    "shadows": 0.0,
    "gamma": 1.0,
    "temperature": 0.0,
    "tint": 0.0,
    "saturation": 1.0,
    "vibrance": 0.0,
    "hdr_tonemap": False,
    "lut_path": "",
    "lut_name": "",
}

COLOR_PRESETS: dict[str, dict[str, Any]] = {
    "none": {
        "enabled": False,
        "exposure": 0.0,
        "contrast": 1.0,
        "highlights": 0.0,
        "shadows": 0.0,
        "gamma": 1.0,
        "temperature": 0.0,
        "tint": 0.0,
        "saturation": 1.0,
        "vibrance": 0.0,
        "hdr_tonemap": False,
    },
    "log_rec709": {
        "enabled": True,
        "exposure": 0.04,
        "contrast": 1.24,
        "highlights": 0.06,
        "shadows": -0.14,
        "gamma": 0.92,
        "temperature": 0.02,
        "tint": 0.0,
        "saturation": 1.24,
        "vibrance": 0.18,
        "hdr_tonemap": False,
    },
    "hdr_sdr": {
        "enabled": True,
        "exposure": 0.04,
        "contrast": 1.06,
        "highlights": -0.04,
        "shadows": 0.04,
        "gamma": 1.02,
        "temperature": 0.0,
        "tint": 0.0,
        "saturation": 1.12,
        "vibrance": 0.12,
        "hdr_tonemap": True,
    },
    "cinema_warm": {
        "enabled": True,
        "exposure": 0.02,
        "contrast": 1.12,
        "highlights": 0.04,
        "shadows": -0.08,
        "gamma": 0.96,
        "temperature": 0.22,
        "tint": -0.04,
        "saturation": 1.08,
        "vibrance": 0.15,
        "hdr_tonemap": False,
    },
    "crisp_cool": {
        "enabled": True,
        "exposure": 0.04,
        "contrast": 1.10,
        "highlights": 0.08,
        "shadows": -0.04,
        "gamma": 1.00,
        "temperature": -0.20,
        "tint": 0.03,
        "saturation": 1.06,
        "vibrance": 0.12,
        "hdr_tonemap": False,
    },
    "punchy": {
        "enabled": True,
        "exposure": 0.05,
        "contrast": 1.16,
        "highlights": 0.08,
        "shadows": -0.06,
        "gamma": 0.97,
        "temperature": 0.04,
        "tint": 0.0,
        "saturation": 1.20,
        "vibrance": 0.22,
        "hdr_tonemap": False,
    },
}

_NUM_BOUNDS: dict[str, tuple[float, float, float]] = {
    "exposure": (-1.0, 1.0, 0.0),
    "contrast": (0.60, 1.50, 1.0),
    "highlights": (-0.50, 0.50, 0.0),
    "shadows": (-0.50, 0.50, 0.0),
    "gamma": (0.60, 1.50, 1.0),
    "temperature": (-1.0, 1.0, 0.0),
    "tint": (-1.0, 1.0, 0.0),
    "saturation": (0.0, 2.0, 1.0),
    "vibrance": (-0.50, 1.0, 0.0),
}


def _clamp(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        v = float(val)
        if not math.isfinite(v):
            return default
        return round(max(lo, min(hi, v)), 3)
    except (TypeError, ValueError):
        return default


def normalize_color_grade(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and normalize color correction settings from frontend/API payloads."""
    cfg = dict(DEFAULT_COLOR_GRADE)
    if not isinstance(raw, dict):
        return cfg

    preset = str(raw.get("preset") or "none").strip().lower()
    if preset not in (*COLOR_PRESETS.keys(), "auto", "custom"):
        preset = "none"
    cfg["preset"] = preset

    for k, (lo, hi, default) in _NUM_BOUNDS.items():
        cfg[k] = _clamp(raw.get(k, default), lo, hi, default)

    cfg["hdr_tonemap"] = bool(raw.get("hdr_tonemap", False))
    lut_raw = str(raw.get("lut_path") or "").strip()
    lut_valid = ""
    if lut_raw:
        p = Path(lut_raw)
        if p.is_file() and p.suffix.lower() in (".cube", ".3dl"):
            lut_valid = str(p)
    cfg["lut_path"] = lut_valid
    cfg["lut_name"] = str(raw.get("lut_name") or (Path(lut_valid).name if lut_valid else "")).strip()

    has_delta = (
        abs(cfg["exposure"]) > 0.005
        or abs(cfg["contrast"] - 1.0) > 0.005
        or abs(cfg["highlights"]) > 0.005
        or abs(cfg["shadows"]) > 0.005
        or abs(cfg["gamma"] - 1.0) > 0.005
        or abs(cfg["temperature"]) > 0.005
        or abs(cfg["tint"]) > 0.005
        or abs(cfg["saturation"] - 1.0) > 0.005
        or abs(cfg["vibrance"]) > 0.005
        or cfg["hdr_tonemap"]
        or bool(lut_valid)
        or preset in ("log_rec709", "hdr_sdr", "cinema_warm", "crisp_cool", "punchy", "auto")
    )
    cfg["enabled"] = bool(raw.get("enabled", has_delta)) and has_delta
    return cfg


def color_grade_hash_dict(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Return canonical cache-key dict representing effective color grading."""
    c = normalize_color_grade(raw)
    if not c["enabled"]:
        return {"enabled": False}
    lut_sig = ""
    if c["lut_path"]:
        try:
            st = Path(c["lut_path"]).stat()
            lut_sig = f"{c['lut_path']}:{st.st_mtime_ns}:{st.st_size}"
        except OSError:
            lut_sig = c["lut_path"]
    return {
        "enabled": True,
        "preset": c["preset"],
        "exp": c["exposure"],
        "con": c["contrast"],
        "hi": c["highlights"],
        "sh": c["shadows"],
        "gam": c["gamma"],
        "tmp": c["temperature"],
        "tnt": c["tint"],
        "sat": c["saturation"],
        "vib": c["vibrance"],
        "hdr": c["hdr_tonemap"],
        "lut": lut_sig,
    }


def hdr_tonemap_filter_ops(src_transfer: str = "") -> list[str]:
    """Return Hable HDR (PQ/HLG) to Rec.709 SDR tonemap ops when source stream carries HDR transfer metadata."""
    tr = str(src_transfer or "").strip().lower()
    if tr in ("smpte2084", "arib-std-b67"):
        return [
            "zscale=t=linear:npl=100",
            "format=gbrpf32le",
            "zscale=p=bt709",
            "tonemap=tonemap=hable:desat=0",
            "zscale=t=bt709:m=bt709:r=tv",
            "format=yuv420p",
        ]
    # Safe highlight-compressing rolloff when HDR->SDR preset is applied to untagged/SDR camera clips
    return [
        "curves=master='0/0 0.22/0.19 0.50/0.52 0.80/0.86 1/1'",
        "format=yuv420p",
    ]


def build_color_filter_ops(
    raw_color: dict[str, Any] | None,
    work_dir: Path | None = None,
    trendy_grade: bool = False,
) -> list[str]:
    """Build deterministic FFmpeg video filter ops for raw color correction and LUTs."""
    c = normalize_color_grade(raw_color)
    ops: list[str] = []

    if c["enabled"]:
        if c["preset"] == "log_rec709":
            # Filmic S-curve lifting flat Log shadow rolloff and highlight punch
            ops.append("curves=master='0/0 0.16/0.11 0.50/0.50 0.84/0.90 1/1'")

        if c["lut_path"] and work_dir is not None:
            src_lut = Path(c["lut_path"])
            if src_lut.is_file():
                ext = src_lut.suffix.lower() if src_lut.suffix.lower() in (".cube", ".3dl") else ".cube"
                local_lut = work_dir / f"custom_grade{ext}"
                try:
                    shutil.copy2(str(src_lut), str(local_lut))
                    ops.append(f"lut3d={local_lut.name}")
                except OSError:
                    pass

        exp = c["exposure"]
        con = c["contrast"]
        gam = c["gamma"]
        sat = c["saturation"]
        if trendy_grade and abs(con - 1.0) < 0.02 and abs(sat - 1.0) < 0.02:
            con = round(con * 1.06, 3)
            sat = round(sat * 1.14, 3)

        brightness = max(-0.45, min(0.45, round(exp * 0.28, 3)))
        if (
            abs(brightness) > 0.002
            or abs(con - 1.0) > 0.005
            or abs(gam - 1.0) > 0.005
            or abs(sat - 1.0) > 0.005
        ):
            ops.append(f"eq=brightness={brightness:.3f}:contrast={con:.3f}:gamma={gam:.3f}:saturation={sat:.3f}")

        if abs(c["vibrance"]) > 0.01:
            ops.append(f"vibrance=intensity={c['vibrance']:.3f}")

        if abs(c["temperature"]) > 0.01:
            kelvin = int(round(max(2800.0, min(10500.0, 6500.0 - c["temperature"] * 2400.0))))
            ops.append(f"colortemperature=temperature={kelvin}")

        # Highlights, Shadows, and Green/Magenta Tint via balanced 3-way colorbalance
        rs = gs = bs = max(-0.35, min(0.35, round(c["shadows"] * 0.45, 3)))
        rh = gh = bh = max(-0.35, min(0.35, round(c["highlights"] * 0.40, 3)))
        gm = max(-0.28, min(0.28, round(-c["tint"] * 0.24, 3)))
        rm = bm = max(-0.20, min(0.20, round(c["tint"] * 0.12, 3)))
        if any(abs(v) > 0.004 for v in (rs, gs, bs, rh, gh, bh, rm, gm, bm)):
            ops.append(
                f"colorbalance=rs={rs:.3f}:gs={gs:.3f}:bs={bs:.3f}"
                f":rm={rm:.3f}:gm={gm:.3f}:bm={bm:.3f}"
                f":rh={rh:.3f}:gh={gh:.3f}:bh={bh:.3f}"
            )
    elif trendy_grade:
        ops.append("eq=contrast=1.06:saturation=1.14:brightness=0.01")

    return ops


def analyze_raw_color_profile(video_path: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """Sample frames with OpenCV to detect flat/Log/dark/HDR traits and build clip-specific auto color grade."""
    pix_fmt = str(meta.get("pix_fmt") or "").lower()
    transfer = str(meta.get("color_transfer") or "").lower()
    codec = str(meta.get("codec_name") or "").lower()
    is_hdr = transfer in ("smpte2084", "arib-std-b67")
    is_10bit_or_raw = (
        "10" in pix_fmt
        or "12" in pix_fmt
        or "422" in pix_fmt
        or codec in ("prores", "prores_raw", "dnxhd", "cfhd", "v210", "v210x", "rawvideo")
        or video_path.suffix.lower() in (".mxf", ".mts", ".m2ts")
    )

    lumas: list[np.ndarray] = []
    b_means: list[float] = []
    g_means: list[float] = []
    r_means: list[float] = []
    sats: list[float] = []

    cap = cv2.VideoCapture(str(video_path))
    try:
        if cap.isOpened():
            src_start = max(0.0, float(meta.get("source_start") or 0.0))
            dur = max(0.5, float(meta.get("duration") or 5.0))
            for frac in (0.15, 0.38, 0.62, 0.85):
                cap.set(cv2.CAP_PROP_POS_MSEC, (src_start + dur * frac) * 1000.0)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                h0, w0 = frame.shape[:2]
                scale = min(1.0, 240.0 / max(1, w0))
                small = cv2.resize(frame, (max(48, int(w0 * scale)), max(36, int(h0 * scale))))
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                y_ch = 0.114 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.299 * small[:, :, 2]
                lumas.append(y_ch.astype(np.float32))
                b_means.append(float(np.mean(small[:, :, 0])))
                g_means.append(float(np.mean(small[:, :, 1])))
                r_means.append(float(np.mean(small[:, :, 2])))
                sats.append(float(np.mean(hsv[:, :, 1])) / 255.0)
    finally:
        cap.release()

    if lumas:
        all_y = np.concatenate([a.ravel() for a in lumas])
        avg_luma = float(np.mean(all_y))
        std_luma = float(np.std(all_y))
        p05 = float(np.percentile(all_y, 5))
        p95 = float(np.percentile(all_y, 95))
        dyn_span = max(8.0, p95 - p05)
        avg_b = float(np.mean(b_means))
        avg_g = float(np.mean(g_means))
        avg_r = float(np.mean(r_means))
        avg_sat = float(np.mean(sats))
    else:
        avg_luma, std_luma, p05, p95, dyn_span = 118.0, 46.0, 22.0, 215.0, 193.0
        avg_b, avg_g, avg_r, avg_sat = 118.0, 118.0, 118.0, 0.28

    is_flat_log = (std_luma < 37.0 or (p05 > 34.0 and p95 < 208.0 and avg_sat < 0.26)) and not is_hdr

    # Compute targeted auto-correction deltas
    exp = 0.0
    if avg_luma < 96.0:
        exp = min(0.45, (108.0 - avg_luma) / 145.0)
    elif avg_luma > 168.0:
        exp = max(-0.35, (148.0 - avg_luma) / 170.0)

    con = 1.0
    if dyn_span < 165.0:
        con = min(1.32, 1.0 + (175.0 - dyn_span) / 360.0)
    shadows = -0.10 if (is_flat_log or p05 > 38.0) else (0.12 if p05 < 10.0 and avg_luma < 95.0 else 0.0)
    highlights = 0.06 if p95 < 205.0 else (-0.08 if p95 > 246.0 else 0.0)

    # Neutralize cool/warm or green/magenta cast carefully (clamped conservatively)
    rb_diff = (avg_b - avg_r) / max(32.0, avg_luma)
    temp = _clamp(rb_diff * 0.45, -0.35, 0.35, 0.0)
    if abs(temp) < 0.04:
        temp = 0.0

    rg_mid = 0.5 * (avg_r + avg_b)
    tint_diff = (avg_g - rg_mid) / max(32.0, avg_luma)
    tint = _clamp(tint_diff * 0.40, -0.25, 0.25, 0.0)
    if abs(tint) < 0.04:
        tint = 0.0

    sat = 1.18 if is_flat_log or avg_sat < 0.20 else (1.08 if avg_sat < 0.32 else 1.02)
    vib = 0.20 if is_flat_log or avg_sat < 0.24 else 0.10

    if is_hdr:
        profile_tag = f"HDR ({transfer.upper()})"
        recommended_preset = "hdr_sdr"
    elif is_flat_log:
        profile_tag = "Flat / Log Profile"
        recommended_preset = "log_rec709"
    elif exp > 0.14:
        profile_tag = "Underexposed Raw"
        recommended_preset = "auto"
    elif exp < -0.14:
        profile_tag = "Overexposed Raw"
        recommended_preset = "auto"
    elif is_10bit_or_raw:
        profile_tag = f"Raw / 10-bit ({codec.upper() or pix_fmt})"
        recommended_preset = "auto"
    else:
        profile_tag = "Standard SDR"
        recommended_preset = "auto"

    auto_grade = normalize_color_grade({
        "enabled": True,
        "preset": "auto",
        "exposure": round(exp, 2),
        "contrast": round(con, 2),
        "highlights": round(highlights, 2),
        "shadows": round(shadows, 2),
        "gamma": 0.94 if is_flat_log else 1.0,
        "temperature": round(temp, 2),
        "tint": round(tint, 2),
        "saturation": round(sat, 2),
        "vibrance": round(vib, 2),
        "hdr_tonemap": is_hdr,
    })

    return {
        "profile_tag": profile_tag,
        "is_hdr": is_hdr,
        "is_flat_log": is_flat_log,
        "is_raw_codec": is_10bit_or_raw,
        "recommended_preset": recommended_preset,
        "avg_luma": round(avg_luma, 1),
        "dyn_span": round(dyn_span, 1),
        "avg_sat": round(avg_sat, 2),
        "auto_grade": auto_grade,
    }
