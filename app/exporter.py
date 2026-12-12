"""Smart cut assembly, jump transitions, 9:16 facecam split, RTX polish, and multi-export compression."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from app.audio_engine import build_final_audio_mix, extract_speech_source
from app.color_engine import build_color_filter_ops, color_grade_hash_dict, hdr_tonemap_filter_ops, normalize_color_grade
from app.paths import get_default_export_dir, get_work_dir, is_dir_writable, resolve_binary
from app.subtitles import transcribe_and_polish, write_srt_and_ass
from app.system_probe import detect_gpu_and_nvenc

XFADE_TRANSITIONS = {
    "trendymix": ("zoomin", 0.16),
    "zoomin": ("zoomin", 0.16),
    "whoosh": ("slideleft", 0.16),
    "smoothleft": ("smoothleft", 0.18),
    "smoothright": ("smoothright", 0.18),
    "smoothup": ("smoothup", 0.18),
    "smoothdown": ("smoothdown", 0.18),
    "hblur": ("hblur", 0.16),
    "radial": ("radial", 0.18),
    "squeezeh": ("squeezeh", 0.16),
    "squeezev": ("squeezev", 0.16),
    "coverleft": ("coverleft", 0.18),
    "pixelize": ("pixelize", 0.16),
    "circleopen": ("circleopen", 0.20),
    "circleclose": ("circleclose", 0.20),
    "rectcrop": ("rectcrop", 0.18),
    "dissolve": ("dissolve", 0.22),
    "horzopen": ("horzopen", 0.18),
    "vertopen": ("vertopen", 0.18),
    "diagtl": ("diagtl", 0.18),
    "hlslice": ("hlslice", 0.18),
    "flash": ("fadewhite", 0.14),
    "fadeblack": ("fadeblack", 0.24),
    "fadegrays": ("fadegrays", 0.18),
    "crossfade": ("fade", 0.20),
    "fade": ("fade", 0.20),
    "hard": ("fade", 0.02),
    "none": ("fade", 0.02),
}

WHOOSH_SFX_STYLES = {
    "trendymix", "zoomin", "whoosh", "smoothleft", "smoothright", "smoothup",
    "smoothdown", "hblur", "radial", "squeezeh", "squeezev", "coverleft",
}

TRENDY_MIX_CYCLE = ["zoomin", "smoothleft", "hblur", "pixelize", "fadewhite", "radial"]

SOCIAL_PRESETS: dict[str, dict[str, Any]] = {
    "trendy_edit": {"w": 1080, "h": 1920, "vertical": True, "suffix": "trendy_edit_9x16", "codec": "h264", "fps": 60, "cq": 16},
    "event_reels": {"w": 1080, "h": 1920, "vertical": True, "suffix": "event_reel_9x16", "codec": "h264", "fps": 60, "cq": 16},
    "event_video": {"w": 1920, "h": 1080, "vertical": False, "suffix": "event_recap_1080p", "codec": "h264", "fps": 60, "cq": 15},
    "instagram_reels": {"w": 1080, "h": 1920, "vertical": True, "suffix": "ig_reels_9x16", "codec": "h264", "fps": 60, "cq": 18},
    "instagram_feed": {"w": 1080, "h": 1350, "vertical": True, "suffix": "ig_feed_4x5", "codec": "h264", "fps": 60, "cq": 18},
    "instagram_story": {"w": 1080, "h": 1920, "vertical": True, "suffix": "ig_story_9x16", "codec": "h264", "fps": 30, "cq": 20, "max_mb": 14.5},
    "facebook_reels": {"w": 1080, "h": 1920, "vertical": True, "suffix": "fb_reels_9x16", "codec": "h264", "fps": 60, "cq": 18},
    "facebook_feed": {"w": 1920, "h": 1080, "vertical": False, "suffix": "fb_feed_1080p", "codec": "h264", "fps": 60, "cq": 18},
    "tiktok_916": {"w": 1080, "h": 1920, "vertical": True, "suffix": "tiktok_9x16", "codec": "h264", "fps": 60, "cq": 18, "max_mb": 70.0},
    "youtube_shorts": {"w": 1080, "h": 1920, "vertical": True, "suffix": "yt_shorts_9x16", "codec": "h264", "fps": 60, "cq": 17},
    "youtube_master": {"w": 1920, "h": 1080, "vertical": False, "suffix": "yt_1080p", "codec": "h264", "fps": 60, "cq": 16},
    "x_twitter": {"w": 1920, "h": 1080, "vertical": False, "suffix": "x_1080p", "codec": "h264", "fps": 60, "cq": 19, "max_mb": 44.0},
    "original_edited": {"w": 0, "h": 0, "vertical": False, "keep_original_dims": True, "suffix": "edited_original", "codec": "h264", "fps": 0, "cq": 16},
    "shorts_916": {"w": 1080, "h": 1920, "vertical": True, "suffix": "shorts_9x16", "codec": "h264", "fps": 60, "cq": 18},
}


def _run_ffmpeg(args: list[str], cwd: Path | None = None) -> None:
    ffmpeg = resolve_binary("ffmpeg")
    proc = subprocess.run(
        [ffmpeg, "-y", *args],
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg error: {proc.stderr[-700:]}")


def _cpu_only_gpu_info() -> dict[str, Any]:
    return {"has_nvidia": False, "vendor": "cpu", "gpu_name": "CPU Mode", "vram_mb": 0, "encoders": {}}


def _uses_hw_encoder(args: list[str]) -> bool:
    return any(tok.endswith(("_nvenc", "_amf", "_qsv")) for tok in args)


def _run_ffmpeg_with_cpu_fallback(
    build_args: Callable[[dict[str, Any]], list[str]],
    gpu_info: dict[str, Any],
    cwd: Path | None = None,
) -> None:
    """Run an FFmpeg pass using GPU hardware encoding and automatically retry on CPU x264/x265 if HW fails."""
    args = build_args(gpu_info)
    try:
        _run_ffmpeg(args, cwd=cwd)
    except RuntimeError:
        if not _uses_hw_encoder(args):
            raise
        cpu_args = build_args(_cpu_only_gpu_info())
        _run_ffmpeg(cpu_args, cwd=cwd)


def _fast_segment_encoder_args(gpu_info: dict[str, Any], ultrafast: bool = False) -> list[str]:
    """Choose fast hardware or veryfast/ultrafast CPU encoder for segments and previews."""
    enc_map = gpu_info.get("encoders", {})
    if enc_map.get("h264_nvenc"):
        return ["-c:v", "h264_nvenc", "-preset", "p1" if ultrafast else "p4", "-cq", "23" if ultrafast else "16"]
    if enc_map.get("h264_amf"):
        return [
            "-c:v", "h264_amf", "-usage", "transcoding" if ultrafast else "high_quality",
            "-quality", "speed" if ultrafast else "quality", "-rc", "cqp",
            "-qp_i", "23" if ultrafast else "16", "-qp_p", "23" if ultrafast else "16",
        ]
    if enc_map.get("h264_qsv"):
        return ["-c:v", "h264_qsv", "-preset", "7" if ultrafast else "4", "-global_quality", "23" if ultrafast else "16"]
    if ultrafast:
        return ["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-crf", "26", "-threads", "0"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-threads", "0"]


def _resolve_seg_crop_cx(seg: dict[str, Any], face_track_mode: str = "auto") -> float:
    """Resolve horizontal crop center (0.08..0.92) honoring manual focus override or speaker detection."""
    focus = str(seg.get("speaker_focus") or "").strip().lower()
    if focus == "left":
        return 0.25
    if focus == "right":
        return 0.75
    if focus == "center":
        return 0.50
    if str(face_track_mode or "auto").lower() == "off":
        return 0.50
    raw = seg.get("crop_cx")
    if raw is not None:
        try:
            return max(0.08, min(0.92, float(raw)))
        except (TypeError, ValueError):
            pass
    return 0.50


def _resolve_seg_crop_cy(seg: dict[str, Any], face_track_mode: str = "auto") -> float:
    """Resolve vertical crop center (0.18..0.82) for follow-zoom framing."""
    if str(face_track_mode or "auto").lower() == "off":
        return 0.45
    raw = seg.get("crop_cy")
    if raw is not None:
        try:
            return max(0.18, min(0.82, float(raw)))
        except (TypeError, ValueError):
            pass
    return 0.45


def _job_kept_cuts(job_request: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten sequence cuts or legacy single-file segments into encoder-ready kept cuts."""
    default_path = str(job_request.get("video_path") or "")
    default_rot = int(job_request.get("rotate_deg") or 0) % 360
    meta = job_request.get("meta") or {}
    raw_cuts = job_request.get("cuts")
    src_list = raw_cuts if isinstance(raw_cuts, list) and raw_cuts else (job_request.get("segments") or [])
    out: list[dict[str, Any]] = []
    for raw in src_list:
        if not raw.get("keep", True):
            continue
        if raw.get("black"):
            dur = max(0.08, float(raw.get("duration") or (float(raw.get("end") or 0) - float(raw.get("start") or 0))))
            out.append({
                "keep": True,
                "black": True,
                "duration": dur,
                "start": 0.0,
                "end": dur,
                "video_path": "",
                "speed": 1.0,
                "rotate_deg": 0,
                "audio_tracks": 0,
            })
            continue
        item = dict(raw)
        item["keep"] = True
        item["video_path"] = str(item.get("video_path") or default_path)
        if item.get("rotate_deg") is None:
            item["rotate_deg"] = default_rot
        if item.get("width") is None:
            item["width"] = meta.get("width")
        if item.get("height") is None:
            item["height"] = meta.get("height")
        if item.get("source_start") is None:
            item["source_start"] = float(meta.get("source_start") or 0.0)
        if item.get("audio_tracks") is None:
            item["audio_tracks"] = int(meta.get("audio_tracks") or 0)
        out.append(item)
    return out


def _rotate_ops(rot: int) -> list[str]:
    rot = int(rot or 0) % 360
    if rot == 90:
        return ["transpose=1"]
    if rot == 180:
        return ["transpose=2", "transpose=2"]
    if rot == 270:
        return ["transpose=2"]
    return []


def _cut_rotated_wh(seg: dict[str, Any], meta: dict[str, Any], rot: int) -> tuple[int, int]:
    raw_w = int(seg.get("width") or meta.get("width") or 1920)
    raw_h = int(seg.get("height") or meta.get("height") or 1080)
    src_w, src_h = (raw_h, raw_w) if rot in (90, 270) else (raw_w, raw_h)
    src_w -= src_w % 2
    src_h -= src_h % 2
    return max(2, src_w), max(2, src_h)


def _assemble_edited_video(
    source_video: Path,
    segments: list[dict[str, Any]],
    meta: dict[str, Any],
    work_dir: Path,
    transitions_enabled: bool,
    trans_style: str,
    gpu_info: dict[str, Any],
    rotate_deg: int = 0,
    target_crop_ratio: float | None = None,
    preview_max_edge: int = 0,
    ultrafast: bool = False,
    edit_preset: str = "",
    face_track_mode: str = "auto",
    hdr_tonemap: bool = False,
) -> tuple[Path, float, list[float]]:
    """Cut kept segments, normalize rotation/speaker crop, and apply per-cut transitions across all audio streams."""
    work_dir.mkdir(parents=True, exist_ok=True)
    kept = [s for s in segments if s.get("keep", True)]
    if not kept:
        raise ValueError("No kept segments selected for export.")

    rot = int(rotate_deg or 0) % 360
    first_rot = int(kept[0].get("rotate_deg") if kept[0].get("rotate_deg") is not None else rot) % 360
    src_w, src_h = _cut_rotated_wh(kept[0], meta, first_rot)
    rot_ops = _rotate_ops(first_rot)
    multi_src = len({str(s.get("video_path") or source_video) for s in kept}) > 1
    multi_orient = len({int(s.get("rotate_deg") if s.get("rotate_deg") is not None else rot) % 360 for s in kept}) > 1
    fit_pad = multi_src or multi_orient

    ft_mode = str(face_track_mode or "auto").strip().lower()
    if target_crop_ratio is not None and target_crop_ratio > 0:
        crop_h = src_h
        crop_w = min(src_w, int(round(crop_h * target_crop_ratio)))
        crop_w -= crop_w % 2
        if src_w < crop_w or crop_w < 64:
            crop_w = src_w
            crop_h = min(src_h, int(round(crop_w / target_crop_ratio)))
            crop_h -= crop_h % 2
        geom_w, geom_h = max(64, crop_w), max(64, crop_h)
    elif ft_mode == "zoom" and src_w >= 128 and src_h >= 128:
        crop_w = max(64, int(round(src_w * 0.78)) & ~1)
        crop_h = max(64, int(round(src_h * 0.78)) & ~1)
        geom_w, geom_h = src_w, src_h
    else:
        crop_w, crop_h = src_w, src_h
        geom_w, geom_h = src_w, src_h

    if preview_max_edge > 0 and max(geom_w, geom_h) > preview_max_edge:
        scale_f = preview_max_edge / float(max(geom_w, geom_h))
        seg_w = max(64, int(round(geom_w * scale_f)) & ~1)
        seg_h = max(64, int(round(geom_h * scale_f)) & ~1)
    else:
        seg_w, seg_h = geom_w, geom_h

    src_fps = float(meta.get("fps") or 60)
    target_fps = 30 if preview_max_edge > 0 else min(60, max(24, int(round(src_fps))))
    audio_tracks = int(meta.get("audio_tracks", 0))
    has_audio = audio_tracks > 0 or any(int(s.get("audio_tracks") or 0) > 0 for s in kept)
    n_astreams = 1 if (multi_src or not has_audio) else min(audio_tracks, 2)

    seg_files: list[Path | None] = [None] * len(kept)
    seg_durs: list[float] = [0.0] * len(kept)
    any_hw_enc = any(gpu_info.get("encoders", {}).values())
    seg_workers = 2 if any_hw_enc else 3

    src_offset = max(0.0, float(meta.get("source_start") or 0.0))

    def _atempo_chain(speed_val: float) -> list[str]:
        rem = max(0.4, min(3.0, float(speed_val)))
        chain: list[str] = ["asetpts=PTS-STARTPTS"]
        while rem > 2.0:
            chain.append("atempo=2.0")
            rem /= 2.0
        while rem < 0.5:
            chain.append("atempo=0.5")
            rem /= 0.5
        if abs(rem - 1.0) > 0.01:
            chain.append(f"atempo={rem:.4f}")
        return chain

    def _encode_one_segment(idx: int, seg: dict[str, Any]) -> tuple[int, Path, float]:
        if seg.get("black"):
            dur = max(0.08, float(seg.get("duration") or (float(seg.get("end") or 0.2) - float(seg.get("start") or 0))))
            out_seg = work_dir / f"seg_{idx:03d}.mp4"
            color = f"color=c=black:s={seg_w}x{seg_h}:r={target_fps}:d={dur:.3f}"
            def _build_black(active_gpu: dict[str, Any]) -> list[str]:
                v_enc = _fast_segment_encoder_args(active_gpu, ultrafast=True)
                return [
                    "-f", "lavfi", "-i", color,
                    "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                    "-t", f"{dur:.3f}", "-map", "0:v:0", "-map", "1:a:0", "-shortest",
                    *v_enc, "-c:a", "aac", "-b:a", "128k",
                    str(out_seg),
                ]
            _run_ffmpeg_with_cpu_fallback(_build_black, gpu_info)
            return idx, out_seg, dur
        s_t = float(seg["start"])
        e_t = float(seg["end"])
        src_dur = max(0.18, e_t - s_t)
        speed = max(0.4, min(3.0, float(seg.get("speed") or 1.0)))
        has_speed = abs(speed - 1.0) > 0.02
        dur = max(0.18, src_dur / speed) if has_speed else src_dur
        out_seg = work_dir / f"seg_{idx:03d}.mp4"
        seg_path = Path(str(seg.get("video_path") or source_video))
        if not seg_path.is_file():
            raise FileNotFoundError(f"Clip not found: {seg_path}")
        seg_rot = int(seg.get("rotate_deg") if seg.get("rotate_deg") is not None else rot) % 360
        seg_rot_ops = _rotate_ops(seg_rot)
        cut_w, cut_h = _cut_rotated_wh(seg, meta, seg_rot)
        cut_offset = float(seg["source_start"] if seg.get("source_start") is not None else src_offset)
        seg_audio_n = int(seg.get("audio_tracks") if seg.get("audio_tracks") is not None else audio_tracks)
        seg_has_audio = seg_audio_n > 0
        map_n_audio = 1 if multi_src else (min(seg_audio_n, n_astreams) if seg_has_audio else 0)

        ops = []
        if has_speed:
            ops.append(f"setpts=(PTS-STARTPTS)/{speed:.4f}")
        ops.extend(seg_rot_ops)
        has_manual_focus = str(seg.get("speaker_focus") or "").strip().lower() in ("left", "right", "center")
        local_crop_w, local_crop_h = crop_w, crop_h
        if target_crop_ratio is not None and target_crop_ratio > 0:
            local_crop_h = cut_h
            local_crop_w = min(cut_w, int(round(local_crop_h * target_crop_ratio)))
            local_crop_w -= local_crop_w % 2
            if cut_w < local_crop_w or local_crop_w < 64:
                local_crop_w = cut_w
                local_crop_h = min(cut_h, int(round(local_crop_w / target_crop_ratio)))
                local_crop_h -= local_crop_h % 2
            seg_cx = _resolve_seg_crop_cx(seg, ft_mode)
            crop_x = int(round(seg_cx * cut_w - local_crop_w / 2.0))
            crop_x = max(0, min(cut_w - local_crop_w, crop_x))
            crop_y = max(0, (cut_h - local_crop_h) // 2)
            ops.append(f"crop={local_crop_w}:{local_crop_h}:{crop_x}:{crop_y}")
        elif ft_mode == "zoom" and (crop_w < src_w or crop_h < src_h) and (has_manual_focus or seg.get("crop_cx") is not None):
            z_w = max(64, int(round(cut_w * 0.78)) & ~1)
            z_h = max(64, int(round(cut_h * 0.78)) & ~1)
            seg_cx = _resolve_seg_crop_cx(seg, ft_mode)
            seg_cy = _resolve_seg_crop_cy(seg, ft_mode)
            crop_x = int(round(seg_cx * cut_w - z_w / 2.0))
            crop_x = max(0, min(cut_w - z_w, crop_x))
            crop_y = int(round(seg_cy * cut_h - z_h / 2.0))
            crop_y = max(0, min(cut_h - z_h, crop_y))
            ops.append(f"crop={z_w}:{z_h}:{crop_x}:{crop_y}")
        scale_flags = "bilinear" if ultrafast else "lanczos"
        if fit_pad:
            ops.extend([
                f"scale={seg_w}:{seg_h}:force_original_aspect_ratio=decrease:flags={scale_flags}",
                f"pad={seg_w}:{seg_h}:(ow-iw)/2:(oh-ih)/2",
                "setsar=1",
                f"fps={target_fps}",
            ])
        else:
            ops.extend([f"scale={seg_w}:{seg_h}:flags={scale_flags}", f"fps={target_fps}"])
        if hdr_tonemap:
            ops.extend(hdr_tonemap_filter_ops(str(meta.get("color_transfer") or "")))
        else:
            ops.append("format=yuv420p")
        vf = ",".join(ops)

        def _build_seg_cmd(active_gpu: dict[str, Any]) -> list[str]:
            v_enc = _fast_segment_encoder_args(active_gpu, ultrafast=ultrafast)
            if has_speed:
                cmd = ["-noautorotate", "-ss", f"{(cut_offset + s_t):.3f}", "-t", f"{src_dur:.3f}", "-i", str(seg_path), "-vf", vf, *v_enc]
            else:
                cmd = ["-noautorotate", "-ss", f"{(cut_offset + s_t):.3f}", "-i", str(seg_path), "-t", f"{src_dur:.3f}", "-vf", vf, *v_enc]
            if seg_has_audio and map_n_audio > 0:
                cmd.extend(["-map", "0:v:0"])
                for k in range(map_n_audio):
                    cmd.extend(["-map", f"0:a:{k}"])
                af_parts: list[str] = []
                if has_speed:
                    af_parts.extend(_atempo_chain(speed))
                if edit_preset.lower() == "interview" and dur >= 0.18:
                    fade_out_st = max(0.05, dur - 0.012)
                    af_parts.append(f"afade=t=in:st=0:d=0.010,afade=t=out:st={fade_out_st:.3f}:d=0.010")
                if af_parts:
                    cmd.extend(["-af", ",".join(af_parts)])
                cmd.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"])
            else:
                cmd.extend(["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000", "-map", "0:v:0", "-map", "1:a:0", "-t", f"{dur:.3f}", "-shortest", "-c:a", "aac"])
            cmd.extend(["-max_muxing_queue_size", "2048", str(out_seg)])
            return cmd

        _run_ffmpeg_with_cpu_fallback(_build_seg_cmd, gpu_info)
        return idx, out_seg, dur

    if len(kept) == 1:
        _, p0, d0 = _encode_one_segment(0, kept[0])
        seg_files[0] = p0
        seg_durs[0] = d0
    else:
        with ThreadPoolExecutor(max_workers=min(seg_workers, len(kept))) as pool:
            futs = [pool.submit(_encode_one_segment, idx, seg) for idx, seg in enumerate(kept)]
            for fut in as_completed(futs):
                i_done, out_p, dur_done = fut.result()
                seg_files[i_done] = out_p
                seg_durs[i_done] = dur_done

    ready_files: list[Path] = [p for p in seg_files if p is not None]
    if len(ready_files) == 1:
        return ready_files[0], seg_durs[0], []

    # Resolve per-cut transition rules across each kept boundary (honors explicit overrides + cut gaps + multi-track clips)
    def_style = trans_style if (transitions_enabled and trans_style in XFADE_TRANSITIONS) else "hard"
    junctions: list[dict[str, Any]] = []
    for idx in range(1, len(ready_files)):
        same_src = str(kept[idx].get("video_path") or source_video) == str(kept[idx - 1].get("video_path") or source_video)
        gap = (float(kept[idx]["start"]) - float(kept[idx - 1]["end"])) if same_src else 0.0
        override = kept[idx - 1].get("trans_out")
        style_key = ""
        dur_override: float | None = None
        explicit = False
        if isinstance(override, dict) and override.get("style"):
            style_key = str(override["style"]).lower()
            explicit = True
            if override.get("duration") is not None:
                dur_override = max(0.06, min(0.80, float(override["duration"])))
        elif isinstance(override, str) and override:
            style_key = override.lower()
            explicit = True
        else:
            style_key = def_style if transitions_enabled else "hard"

        should_fx = (style_key not in ("hard", "none")) and (
            explicit or (transitions_enabled and (gap > 0.08 or edit_preset.lower() == "trendy"))
        )
        if not should_fx:
            junctions.append({"style": "hard", "xf": "fade", "dur": 0.02, "has_fx": False})
        else:
            xf_name, xf_def_dur = XFADE_TRANSITIONS.get(style_key, ("fade", 0.20))
            if style_key == "trendymix":
                xf_name = TRENDY_MIX_CYCLE[(idx - 1) % len(TRENDY_MIX_CYCLE)]
            junctions.append({
                "style": style_key,
                "xf": xf_name,
                "dur": dur_override if dur_override is not None else xf_def_dur,
                "has_fx": True,
            })

    joined = work_dir / "edited_master.mp4"
    trans_timestamps: list[float] = []

    if not any(j["has_fx"] for j in junctions):
        concat_txt = work_dir / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{p.name}'" for p in ready_files), encoding="utf-8")
        _run_ffmpeg(
            ["-f", "concat", "-safe", "0", "-i", str(concat_txt), "-map", "0", "-c", "copy", str(joined)],
            cwd=work_dir,
        )
        return joined, sum(seg_durs), trans_timestamps

    # Build chained xfade + synchronized per-stream acrossfade filtergraph (supports single AND multi-track OBS audio!)
    inputs: list[str] = []
    for p in ready_files:
        inputs.extend(["-i", str(p)])

    filter_parts: list[str] = []
    v_prev = "[0:v]"
    a_prevs = [f"[0:a:{k}]" for k in range(n_astreams)]
    cum_dur = seg_durs[0]

    for idx in range(1, len(ready_files)):
        j = junctions[idx - 1]
        d = min(float(j["dur"]), seg_durs[idx] * 0.40, cum_dur * 0.40) if j["has_fx"] else 0.02
        d = max(0.02, d)
        offset = max(0.04, cum_dur - d)
        if j["has_fx"] and j["style"] in WHOOSH_SFX_STYLES:
            trans_timestamps.append(round(offset + d * 0.5, 3))

        v_out = f"[vx{idx}]"
        filter_parts.append(f"{v_prev}[{idx}:v]xfade=transition={j['xf']}:duration={d:.3f}:offset={offset:.3f}{v_out}")
        v_prev = v_out

        next_a_prevs: list[str] = []
        for k in range(n_astreams):
            a_out = f"[ax{idx}_{k}]"
            filter_parts.append(f"{a_prevs[k]}[{idx}:a:{k}]acrossfade=d={d:.3f}{a_out}")
            next_a_prevs.append(a_out)
        a_prevs = next_a_prevs
        cum_dur = cum_dur + seg_durs[idx] - d

    def _build_xf_cmd(active_gpu: dict[str, Any]) -> list[str]:
        v_enc_xf = _fast_segment_encoder_args(active_gpu, ultrafast=ultrafast)
        cmd_xf: list[str] = [*inputs, "-filter_complex", ";".join(filter_parts), "-map", v_prev]
        for a_pad in a_prevs:
            cmd_xf.extend(["-map", a_pad])
        cmd_xf.extend([*v_enc_xf, "-c:a", "aac", "-b:a", "192k", "-max_muxing_queue_size", "2048", str(joined)])
        return cmd_xf

    _run_ffmpeg_with_cpu_fallback(_build_xf_cmd, gpu_info)
    return joined, cum_dur, trans_timestamps


def _encoder_args(codec: str, gpu_info: dict[str, Any], target_kbps: int | None, crf_cq: int = 18) -> list[str]:
    """Select NVIDIA NVENC, AMD AMF, Intel QSV, or fast CPU fallback encoder arguments cleanly."""
    enc_map = gpu_info.get("encoders", {})
    codec = (codec or "h264").lower()
    kind = "cpu"

    if codec == "av1" and enc_map.get("av1_nvenc"):
        base, kind = ["-c:v", "av1_nvenc", "-preset", "p5"], "nvenc"
    elif codec == "hevc" and enc_map.get("hevc_nvenc"):
        base, kind = ["-c:v", "hevc_nvenc", "-preset", "p5"], "nvenc"
    elif codec == "h264" and enc_map.get("h264_nvenc"):
        base, kind = ["-c:v", "h264_nvenc", "-preset", "p5"], "nvenc"
    elif codec == "av1" and enc_map.get("av1_amf"):
        base, kind = ["-c:v", "av1_amf", "-usage", "high_quality", "-quality", "quality"], "amf"
    elif codec == "hevc" and enc_map.get("hevc_amf"):
        base, kind = ["-c:v", "hevc_amf", "-usage", "high_quality", "-quality", "quality"], "amf"
    elif codec == "h264" and enc_map.get("h264_amf"):
        base, kind = ["-c:v", "h264_amf", "-usage", "high_quality", "-quality", "quality"], "amf"
    elif codec == "hevc" and enc_map.get("hevc_qsv"):
        base, kind = ["-c:v", "hevc_qsv", "-preset", "4"], "qsv"
    elif codec == "h264" and enc_map.get("h264_qsv"):
        base, kind = ["-c:v", "h264_qsv", "-preset", "4"], "qsv"
    elif codec in ("prores", "prores_ks", "mov"):
        return ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"]
    elif codec == "av1":
        base, kind = ["-c:v", "libsvtav1", "-preset", "8"], "cpu"
    elif codec == "hevc":
        base, kind = ["-c:v", "libx265", "-preset", "veryfast"], "cpu"
    else:
        base, kind = ["-c:v", "libx264", "-preset", "veryfast"], "cpu"

    if target_kbps is not None:
        return [
            *base,
            "-b:v", f"{target_kbps}k",
            "-maxrate", f"{int(target_kbps * 1.2)}k",
            "-bufsize", f"{int(target_kbps * 2)}k",
        ]
    if kind == "nvenc":
        return [*base, "-cq", str(crf_cq)]
    if kind == "amf":
        return [*base, "-rc", "cqp", "-qp_i", str(crf_cq), "-qp_p", str(crf_cq)]
    if kind == "qsv":
        return [*base, "-global_quality", str(crf_cq)]
    return [*base, "-crf", str(crf_cq)]


def _build_video_filter(
    target_w: int,
    target_h: int,
    target_fps: int,
    is_vertical: bool,
    aspect_mode: str,
    facecam: dict[str, Any],
    rtx_cas: bool,
    smooth_60fps: bool,
    src_fps: float,
    ass_filename: str | None,
    trendy_grade: bool = False,
    color_grade: dict[str, Any] | None = None,
    work_dir: Path | None = None,
    scale_mode: str | None = None,
) -> tuple[str, str]:
    """Build FFmpeg filter_complex string and output pad name for 16:9 or 9:16 exports."""
    parts: list[str] = []
    mode = str(scale_mode or "").strip().lower()
    fill = mode == "fill" or (not mode and is_vertical)
    if is_vertical and aspect_mode == "9:16-split" and facecam.get("detected"):
        fx, fy, fw, fh = int(facecam["x"]), int(facecam["y"]), int(facecam["w"]), int(facecam["h"])
        cam_h = int(round(target_h * 0.32))
        cam_h -= cam_h % 2
        game_h = target_h - cam_h
        parts.append(
            f"[0:v]split=2[vcam_src][vgame_src];"
            f"[vcam_src]crop={fw}:{fh}:{fx}:{fy},scale={target_w}:{cam_h}:force_original_aspect_ratio=increase,crop={target_w}:{cam_h}[top];"
            f"[vgame_src]scale={target_w}:{game_h}:force_original_aspect_ratio=increase,crop={target_w}:{game_h}[bot];"
            f"[top][bot]vstack=inputs=2[base]"
        )
    elif fill:
        parts.append(
            f"[0:v]scale={target_w}:{target_h}:flags=lanczos:force_original_aspect_ratio=increase,"
            f"crop={target_w}:{target_h}:(iw-{target_w})/2:(ih-{target_h})/2[base]"
        )
    else:
        parts.append(
            f"[0:v]scale={target_w}:{target_h}:flags=lanczos:force_original_aspect_ratio=decrease,"
            f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2[base]"
        )

    chain = ["[base]"]
    ops: list[str] = []
    if smooth_60fps and src_fps < 50:
        ops.append("minterpolate=fps=60:mi_mode=blend")
    else:
        ops.append(f"fps={target_fps}")
    ops.extend(build_color_filter_ops(color_grade, work_dir=work_dir, trendy_grade=trendy_grade))
    if rtx_cas:
        ops.append("format=yuv420p")
        ops.append("cas=strength=0.40")
    if ass_filename:
        ops.append(f"ass={ass_filename}")
    ops.append("format=yuv420p")

    parts.append(f"{''.join(chain)}{','.join(ops)}[vout]")
    return ";".join(parts), "[vout]"


def _safe_export_stem(raw: str, fallback: str) -> str:
    text = Path(str(raw or "")).name
    stem = Path(text).stem if text else ""
    cleaned = re.sub(r'[<>:"/\\|?*]', "", stem).strip(" .")
    return cleaned or fallback


def _assembly_key_for_scale(
    is_vertical: bool,
    aspect_mode: str,
    keep_original_dims: bool,
    face_track_mode: str,
    hdr_tonemap: bool,
    scale_mode: str,
) -> tuple[str, float | None]:
    key, ratio = _target_assembly_key(is_vertical, aspect_mode, keep_original_dims, face_track_mode, hdr_tonemap)
    if str(scale_mode or "").strip().lower() == "fit" and ratio is not None:
        ft = str(face_track_mode or "auto").strip().lower()
        hdr_tag = "_hdr" if hdr_tonemap else ""
        return (f"native_{ft}{hdr_tag}", None)
    return key, ratio


def _target_assembly_key(
    is_vertical: bool,
    aspect_mode: str,
    keep_original_dims: bool,
    face_track_mode: str = "auto",
    hdr_tonemap: bool = False,
) -> tuple[str, float | None]:
    """Return canonical geometry cache key and crop ratio for per-segment speaker framing."""
    ft = str(face_track_mode or "auto").strip().lower()
    hdr_tag = "_hdr" if hdr_tonemap else ""
    if keep_original_dims or not is_vertical:
        return (f"native_{ft}{hdr_tag}", None)
    if aspect_mode == "9:16-split":
        return (f"native_{ft}{hdr_tag}", None)
    if aspect_mode.startswith("4:5"):
        return (f"crop_4x5_{ft}{hdr_tag}", 4.0 / 5.0)
    return (f"crop_9x16_{ft}{hdr_tag}", 9.0 / 16.0)


def _cached_subs_hash(
    source_video: Path,
    kept: list[dict[str, Any]],
    use_rtx_voice: bool,
    noise_mode: str,
    censor_profanity: bool,
    gemini_polish: bool,
    custom_override_text: str,
) -> str:
    st = source_video.stat()
    payload = {
        "sw": "np16k_v1",
        "p": str(source_video),
        "m": st.st_mtime_ns,
        "s": st.st_size,
        "k": [(round(float(x["start"]), 2), round(float(x["end"]), 2)) for x in kept],
        "rtx": bool(use_rtx_voice),
        "nm": noise_mode,
        "cen": bool(censor_profanity),
        "gp": bool(gemini_polish),
        "ov": custom_override_text,
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def render_preview_draft(
    job_request: dict[str, Any],
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Render (or reuse cached) fast sequence-accurate Edited Sequence Preview MP4."""
    def report(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    kept = _job_kept_cuts(job_request)
    if not kept:
        raise ValueError("Keep at least 1 timeline clip to render Edited Preview.")
    source_video = next((Path(str(c.get("video_path") or "")) for c in kept if not c.get("black") and Path(str(c.get("video_path") or "")).is_file()), Path(str(job_request.get("video_path") or "")))
    if not source_video.is_file():
        raise FileNotFoundError(f"Clip not found: {source_video}")

    meta = job_request.get("meta") or {}
    facecam = job_request.get("facecam") or {"detected": False}
    segments = kept

    st = source_video.stat()
    aspect_mode = str(job_request.get("aspect_mode", "16:9"))
    edit_preset = str(job_request.get("preset", ""))
    rotate_deg = int(job_request.get("rotate_deg") or 0) % 360
    rtx_voice = bool(job_request.get("rtx_voice", False))
    noise_mode = str(job_request.get("noise_mode") or ("standard" if rtx_voice else "off")).lower()
    voice_strength = int(job_request.get("voice_strength", 75))
    use_demucs = bool(job_request.get("use_demucs", False))
    transitions_enabled = bool(job_request.get("transitions_enabled", True))
    trans_style = str(job_request.get("trans_style", "crossfade"))
    bgm_enabled = bool(job_request.get("bgm_enabled", False))
    bgm_preset = str(job_request.get("bgm_preset", "lofi"))
    custom_bgm_path = job_request.get("custom_bgm_path")
    bgm_db = float(job_request.get("bgm_db", -24))
    bgm_start_sec = float(job_request.get("bgm_start_sec") or 0.0)
    auto_duck = bool(job_request.get("auto_duck", True))
    subs_enabled = bool(job_request.get("subs_enabled", False))
    sub_style = str(job_request.get("sub_style", "pop"))
    custom_caption_text = str(job_request.get("custom_caption_text", ""))
    censor_profanity = bool(job_request.get("censor_profanity", False))
    gemini_polish = bool(job_request.get("gemini_polish_subs", True))
    rtx_cas = bool(job_request.get("rtx_cas", True))
    face_track_mode = str(job_request.get("face_track_mode", "auto")).strip().lower()
    color_grade = normalize_color_grade(job_request.get("color_grade"))
    gpu_info = detect_gpu_and_nvenc()
    preview_q = float(job_request.get("preview_quality") or 1.0)
    is_low_end = gpu_info.get("perf_tier") == "low_end" or preview_q <= 0.25
    target_preview_edge = 640 if is_low_end else (720 if preview_q <= 0.5 else 960)
    target_preview_fps = 24 if is_low_end else 30

    hash_state = {
        "v": 8,
        "file": "|".join(str(s.get("video_path") or source_video) for s in kept),
        "pq": round(preview_q, 2),
        "le": is_low_end,
        "mtime": st.st_mtime_ns,
        "size": st.st_size,
        "src_s": round(float(meta.get("source_start") or 0.0), 3),
        "src_d": round(float(meta.get("duration") or 0.0), 3),
        "rot": rotate_deg,
        "aspect": aspect_mode,
        "preset": edit_preset,
        "ft": face_track_mode,
        "cg": color_grade_hash_dict(color_grade),
        "segs": [
            {
                "p": str(s.get("video_path") or source_video),
                "s": round(float(s["start"]), 2),
                "e": round(float(s["end"]), 2),
                "sp": round(float(s.get("speed") or 1.0), 2),
                "rot": int(s.get("rotate_deg") if s.get("rotate_deg") is not None else rotate_deg) % 360,
                "t": s.get("trans_out"),
                "cx": s.get("crop_cx"),
                "sf": s.get("speaker_focus"),
            }
            for s in kept
        ],
        "tr_on": transitions_enabled,
        "tr_st": trans_style,
        "rtx_v": rtx_voice,
        "nm": noise_mode,
        "vs": voice_strength,
        "demucs": use_demucs,
        "bgm": bgm_enabled,
        "bgm_p": bgm_preset,
        "bgm_c": custom_bgm_path,
        "bgm_db": bgm_db,
        "bgm_s": round(bgm_start_sec, 2),
        "duck": auto_duck,
        "subs": subs_enabled,
        "sub_st": sub_style,
        "sub_tx": custom_caption_text,
        "censor": censor_profanity,
        "cas": rtx_cas,
    }
    preview_key = hashlib.sha1(json.dumps(hash_state, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    previews_dir = get_work_dir() / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)
    preview_out = previews_dir / f"preview_{preview_key}.mp4"
    preview_meta_out = previews_dir / f"preview_{preview_key}.meta.json"

    # Prune older cached previews (> 8 files)
    existing_mp4s = sorted(previews_dir.glob("preview_*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old_p in existing_mp4s[8:]:
        if old_p != preview_out:
            try:
                old_p.unlink()
                old_p.with_suffix(".meta.json").unlink(missing_ok=True)
            except OSError:
                pass

    if preview_out.is_file() and preview_out.stat().st_size > 4096:
        report(100, "Edited Sequence Preview cached")
        cached_meta: dict[str, Any] = {}
        if preview_meta_out.is_file():
            try:
                cached_meta = json.loads(preview_meta_out.read_text(encoding="utf-8"))
            except Exception:
                cached_meta = {}
        return {
            "preview_id": preview_key,
            "url": f"/media/preview/{preview_key}",
            "duration": cached_meta.get("duration"),
            "size_mb": round(preview_out.stat().st_size / (1024 * 1024), 2),
            "sub_count": cached_meta.get("sub_count", 0),
            "sub_preview": cached_meta.get("sub_preview", []),
            "cached": True,
        }

    work_dir = previews_dir / f"tmp_{preview_key}_{int(time.time() * 1000) % 100000}"
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        is_vertical = aspect_mode.startswith("9:16") or aspect_mode.startswith("4:5")
        keep_orig = aspect_mode == "original"
        _, crop_ratio = _target_assembly_key(
            is_vertical, aspect_mode, keep_orig, face_track_mode, bool(color_grade.get("hdr_tonemap"))
        )

        # Intermediate stage cache skips segment cutting + noise suppression during Color/BGM/Subtitle tweaks
        stage_dir = previews_dir / "_stage_cache"
        stage_dir.mkdir(parents=True, exist_ok=True)
        asm_state = {
            "v": 3,
            "file": "|".join(str(s.get("video_path") or source_video) for s in kept),
            "mtime": st.st_mtime_ns,
            "size": st.st_size,
            "src_s": round(float(meta.get("source_start") or 0.0), 3),
            "src_d": round(float(meta.get("duration") or 0.0), 3),
            "aud_t": int(meta.get("audio_tracks", 0)),
            "rot": rotate_deg,
            "edge": target_preview_edge,
            "aspect_r": round(crop_ratio or 0.0, 4),
            "ft": face_track_mode,
            "hdr_tm": bool(color_grade.get("hdr_tonemap")),
            "preset": edit_preset,
            "fc": facecam,
            "tr_on": transitions_enabled,
            "tr_st": trans_style,
            "segs": [
                {
                    "p": str(s.get("video_path") or source_video),
                    "s": round(float(s["start"]), 2),
                    "e": round(float(s["end"]), 2),
                    "rot": int(s.get("rotate_deg") if s.get("rotate_deg") is not None else rotate_deg) % 360,
                    "t": s.get("trans_out"),
                    "cx": s.get("crop_cx"),
                    "cy": s.get("crop_cy"),
                    "sf": s.get("speaker_focus"),
                }
                for s in kept
            ],
        }
        asm_key = hashlib.sha1(json.dumps(asm_state, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        stage_vid = stage_dir / f"asm_{asm_key}.mp4"
        stage_meta = stage_dir / f"asm_{asm_key}.json"

        edited_video: Path
        edited_dur: float
        trans_timestamps: list[float]
        if stage_vid.is_file() and stage_vid.stat().st_size > 2048 and stage_meta.is_file():
            try:
                s_info = json.loads(stage_meta.read_text(encoding="utf-8"))
                edited_video = stage_vid
                edited_dur = float(s_info["duration"])
                trans_timestamps = [float(x) for x in s_info.get("trans_timestamps", [])]
                report(38, "Reusing assembled timeline cuts...")
            except Exception:
                stage_meta.unlink(missing_ok=True)
        if not stage_vid.is_file() or not stage_meta.is_file():
            report(18, "Assembling cuts & live transitions...")
            assembled_p, edited_dur, trans_timestamps = _assemble_edited_video(
                source_video=source_video,
                segments=segments,
                meta=meta,
                work_dir=work_dir,
                transitions_enabled=transitions_enabled,
                trans_style=trans_style,
                gpu_info=gpu_info,
                rotate_deg=rotate_deg,
                target_crop_ratio=crop_ratio,
                preview_max_edge=target_preview_edge,
                ultrafast=True,
                edit_preset=edit_preset,
                face_track_mode=face_track_mode,
                hdr_tonemap=bool(color_grade.get("hdr_tonemap")),
            )
            shutil.copy2(str(assembled_p), str(stage_vid))
            stage_meta.write_text(
                json.dumps({"duration": edited_dur, "trans_timestamps": trans_timestamps}),
                encoding="utf-8",
            )
            edited_video = stage_vid
            old_asms = sorted(stage_dir.glob("asm_*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
            for old_a in old_asms[6:]:
                old_a.unlink(missing_ok=True)
                old_a.with_suffix(".json").unlink(missing_ok=True)

        aud_state = {
            "asm": asm_key,
            "tracks": int(meta.get("audio_tracks", 0)),
            "demucs": use_demucs,
            "rtx_v": rtx_voice,
            "vs": voice_strength,
            "nm": noise_mode,
        }
        aud_key = hashlib.sha1(json.dumps(aud_state, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        stage_voice = stage_dir / f"voice_{aud_key}.wav"
        stage_bed = stage_dir / f"bed_{aud_key}.wav"
        n_aud_tracks = int(meta.get("audio_tracks", 0))
        if stage_voice.is_file() and stage_voice.stat().st_size > 128 and (n_aud_tracks < 2 or stage_bed.is_file()):
            voice_wav = stage_voice
            game_bed = stage_bed if (n_aud_tracks >= 2 and stage_bed.is_file()) else None
            report(50, f"Reusing cleaned audio ({noise_mode})...")
        else:
            report(42, f"Processing audio ({noise_mode} noise suppression)...")
            raw_v, raw_b = extract_speech_source(
                edited_video=edited_video,
                work_dir=work_dir,
                audio_tracks=n_aud_tracks,
                use_demucs=use_demucs,
                use_rtx_voice=rtx_voice,
                voice_strength=voice_strength,
                noise_mode=noise_mode,
            )
            shutil.copy2(str(raw_v), str(stage_voice))
            voice_wav = stage_voice
            if raw_b is not None and raw_b.is_file():
                shutil.copy2(str(raw_b), str(stage_bed))
                game_bed = stage_bed
            else:
                game_bed = None
            old_voices = sorted(stage_dir.glob("voice_*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
            for old_v in old_voices[8:]:
                old_v.unlink(missing_ok=True)
                old_v.with_name(old_v.name.replace("voice_", "bed_")).unlink(missing_ok=True)

        sub_entries: list[dict[str, Any]] = []
        bleep_ranges: list[tuple[float, float]] = []
        if subs_enabled:
            sub_hash = _cached_subs_hash(
                source_video, kept, rtx_voice, noise_mode, censor_profanity, gemini_polish, custom_caption_text
            )
            sub_cache_file = previews_dir / f"subs_{sub_hash}.json"
            if sub_cache_file.is_file():
                try:
                    cached_sub = json.loads(sub_cache_file.read_text(encoding="utf-8"))
                    sub_entries = cached_sub.get("entries", [])
                    bleep_ranges = [tuple(r) for r in cached_sub.get("bleep_ranges", [])]
                except Exception:
                    sub_entries = []
            if not sub_entries and not sub_cache_file.is_file():
                report(58, "Generating preview captions...")
                sub_res = transcribe_and_polish(
                    voice_wav=voice_wav,
                    clip_name=source_video.name,
                    censor_profanity=censor_profanity,
                    gemini_polish=gemini_polish,
                    gemini_api_key=str(job_request.get("gemini_api_key", "")),
                    gemini_model=str(job_request.get("gemini_model", "gemini-3.8-flash")),
                    custom_override_text=custom_caption_text,
                )
                sub_entries = sub_res["entries"]
                bleep_ranges = sub_res["bleep_ranges"]
                try:
                    sub_cache_file.write_text(
                        json.dumps({"entries": sub_entries, "bleep_ranges": bleep_ranges}),
                        encoding="utf-8",
                    )
                except Exception:
                    pass

        report(72, "Mixing BGM & transitions audio...")
        speech_ranges = [
            (float(e["start"]), float(e["end"]))
            for e in sub_entries
            if float(e.get("end", 0.0)) > float(e.get("start", 0.0))
        ] if sub_entries else None
        master_audio = build_final_audio_mix(
            voice_wav=voice_wav,
            game_bed=game_bed,
            work_dir=work_dir,
            edited_duration=edited_dur,
            bgm_enabled=bgm_enabled,
            bgm_preset=bgm_preset,
            custom_bgm_path=custom_bgm_path,
            bgm_db=bgm_db,
            auto_duck=auto_duck,
            transition_timestamps=trans_timestamps,
            trans_style=trans_style if transitions_enabled else "hard",
            bleep_ranges=bleep_ranges,
            speech_ranges=speech_ranges,
            edit_preset=edit_preset,
            bgm_start_sec=bgm_start_sec,
        )

        rot = rotate_deg
        rw, rh = int(meta["width"]), int(meta["height"])
        sw, sh = (rh, rw) if rot in (90, 270) else (rw, rh)
        if aspect_mode.startswith("4:5"):
            out_w, out_h = (576, 720) if is_low_end else (720, 900)
        elif aspect_mode.startswith("9:16"):
            out_w, out_h = (360, 640) if is_low_end else (540, 960)
        elif aspect_mode == "original":
            scale_f = min(1.0, float(target_preview_edge) / float(max(sw, sh)))
            out_w = max(64, int(round(sw * scale_f)) & ~1)
            out_h = max(64, int(round(sh * scale_f)) & ~1)
        else:
            out_w, out_h = (640, 360) if is_low_end else (960, 540)

        ass_name = None
        if subs_enabled and sub_entries:
            ass_name = "preview_subs.ass"
            write_srt_and_ass(
                sub_entries,
                work_dir / "preview_subs.srt",
                work_dir / ass_name,
                style=sub_style,
                play_res_x=out_w,
                play_res_y=out_h,
            )

        # Zero-reencode copy-mux bypass when video pixels already match final preview geometry & no subs/color/LUT/cas needed
        needs_video_filter = (
            bool(color_grade.get("enabled"))
            or bool(ass_name)
            or bool(rtx_cas and not is_low_end)
            or aspect_mode == "9:16-split"
            or (edit_preset.strip().lower() == "trendy")
        )
        report(86, "Finalizing Edited Sequence Preview..." if needs_video_filter else "Instant-muxing Edited Preview...")
        tmp_out = work_dir / f"preview_{preview_key}.mp4"
        if not needs_video_filter:
            _run_ffmpeg(
                [
                    "-i", str(edited_video),
                    "-i", str(master_audio),
                    "-map", "0:v:0",
                    "-map", "1:a:0",
                    "-c:v", "copy",
                    "-c:a", "aac",
                    "-b:a", "128k",
                    "-max_muxing_queue_size", "2048",
                    "-movflags", "+faststart",
                    str(tmp_out),
                ],
                cwd=work_dir,
            )
        else:
            fc, v_pad = _build_video_filter(
                target_w=out_w,
                target_h=out_h,
                target_fps=target_preview_fps,
                is_vertical=is_vertical,
                aspect_mode=aspect_mode if is_vertical else "16:9",
                facecam=facecam,
                rtx_cas=(rtx_cas and not is_low_end),
                smooth_60fps=False,
                src_fps=float(target_preview_fps),
                ass_filename=ass_name,
                trendy_grade=(edit_preset.strip().lower() == "trendy"),
                color_grade=color_grade,
                work_dir=work_dir,
            )
            _run_ffmpeg_with_cpu_fallback(
                lambda active_gpu: [
                    "-i", str(edited_video),
                    "-i", str(master_audio),
                    "-filter_complex", fc,
                    "-map", v_pad,
                    "-map", "1:a:0",
                    *_fast_segment_encoder_args(active_gpu, ultrafast=True),
                    "-c:a", "aac",
                    "-b:a", "128k",
                    "-max_muxing_queue_size", "2048",
                    "-movflags", "+faststart",
                    str(tmp_out),
                ],
                gpu_info,
                cwd=work_dir,
            )
        shutil.move(str(tmp_out), str(preview_out))
        sub_prev_rows = [
            {"start": round(float(e["start"]), 2), "end": round(float(e["end"]), 2), "text": e["text"]}
            for e in sub_entries[:16]
        ]
        try:
            preview_meta_out.write_text(
                json.dumps({
                    "duration": round(edited_dur, 2),
                    "sub_count": len(sub_entries),
                    "sub_preview": sub_prev_rows,
                }),
                encoding="utf-8",
            )
        except Exception:
            pass
        report(100, "Edited Preview ready")
        return {
            "preview_id": preview_key,
            "url": f"/media/preview/{preview_key}",
            "duration": round(edited_dur, 2),
            "size_mb": round(preview_out.stat().st_size / (1024 * 1024), 2) if preview_out.is_file() else 0.0,
            "sub_count": len(sub_entries),
            "sub_preview": sub_prev_rows,
            "cached": False,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def run_export_pipeline(
    job_request: dict[str, Any],
    progress_cb: Callable[[int, str], None],
) -> dict[str, Any]:
    """Execute end-to-end auto-trim, audio cleanup, BGM mix, Whisper subtitles, and batch exports."""
    t_start = time.time()
    kept_cuts = _job_kept_cuts(job_request)
    if not kept_cuts:
        raise ValueError("No kept segments selected for export.")
    source_video = next((Path(str(c.get("video_path") or "")) for c in kept_cuts if not c.get("black") and Path(str(c.get("video_path") or "")).is_file()), Path(str(job_request.get("video_path") or "")))
    if not source_video.is_file():
        raise FileNotFoundError(f"Clip not found: {source_video}")

    export_dir = Path(job_request.get("export_dir") or get_default_export_dir())
    if not is_dir_writable(export_dir):
        if export_dir == (Path.home() / "Videos" / "Imagine Exports"):
            export_dir = get_default_export_dir()
        else:
            raise PermissionError(
                f"Cannot write to export folder '{export_dir}' (Windows Controlled Folder Access or read-only). Pick another folder in Export tab."
            )
    work_dir = get_work_dir() / f"job_{int(time.time())}"
    work_dir.mkdir(parents=True, exist_ok=True)

    meta = job_request.get("meta") or {}
    facecam = job_request.get("facecam") or {"detected": False}
    segments = kept_cuts
    gpu_info = detect_gpu_and_nvenc()
    edit_preset = str(job_request.get("preset", ""))
    rotate_deg = int(job_request.get("rotate_deg") or 0) % 360
    rtx_voice = bool(job_request.get("rtx_voice", False))
    noise_mode = str(job_request.get("noise_mode") or ("standard" if rtx_voice else "off")).lower()
    aspect_mode = str(job_request.get("aspect_mode", "16:9"))
    face_track_mode = str(job_request.get("face_track_mode", "auto")).strip().lower()
    color_grade = normalize_color_grade(job_request.get("color_grade"))

    targets = list(job_request.get("targets") or [])
    if not targets:
        targets = [{"id": "youtube_master", "codec": "h264"}]

    first_spec = SOCIAL_PRESETS.get(str(targets[0]["id"]))
    first_vert = bool(first_spec["vertical"]) if first_spec else (aspect_mode.startswith("9:16") or aspect_mode.startswith("4:5"))
    first_keep_orig = bool(first_spec and first_spec.get("keep_original_dims"))
    scale_mode = str(job_request.get("scale_mode") or "").strip().lower()
    first_key, first_ratio = _assembly_key_for_scale(
        first_vert, aspect_mode, first_keep_orig, face_track_mode, bool(color_grade.get("hdr_tonemap")), scale_mode
    )

    # 1. Cut & Join Video Master with Smart Transitions & Active Speaker Framing
    progress_cb(15, "Step 1/4: Smart Trimming & Cut Transitions...")
    edited_video, edited_dur, trans_timestamps = _assemble_edited_video(
        source_video=source_video,
        segments=segments,
        meta=meta,
        work_dir=work_dir / first_key,
        transitions_enabled=bool(job_request.get("transitions_enabled", True)),
        trans_style=str(job_request.get("trans_style", "crossfade")),
        gpu_info=gpu_info,
        rotate_deg=rotate_deg,
        target_crop_ratio=first_ratio,
        edit_preset=edit_preset,
        face_track_mode=face_track_mode,
        hdr_tonemap=bool(color_grade.get("hdr_tonemap")),
    )
    assembled_cache: dict[str, tuple[Path, float, list[float]]] = {
        first_key: (edited_video, edited_dur, trans_timestamps)
    }

    # 2. Extract Speech + Noise Suppression + Studio Voice + Demucs
    progress_cb(34, f"Step 2/4: Voice Isolation & Noise Suppression ({noise_mode})...")
    voice_wav, game_bed = extract_speech_source(
        edited_video=edited_video,
        work_dir=work_dir,
        audio_tracks=int(meta.get("audio_tracks", 0)),
        use_demucs=bool(job_request.get("use_demucs", True)),
        use_rtx_voice=rtx_voice,
        voice_strength=int(job_request.get("voice_strength", 75)),
        noise_mode=noise_mode,
    )

    # 3. Optional Subtitles (Whisper CUDA + Gemini Slang Polish + Bleeps)
    subs_enabled = bool(job_request.get("subs_enabled", True))
    sub_style = str(job_request.get("sub_style", "pop"))
    sub_entries: list[dict[str, Any]] = []
    bleep_ranges: list[tuple[float, float]] = []
    suggested_title = Path(source_video).stem
    suggested_tags = ["#gaming"]

    if subs_enabled:
        progress_cb(52, "Step 3/4: Whisper Subtitles & Gemini Polish...")
        sub_res = transcribe_and_polish(
            voice_wav=voice_wav,
            clip_name=source_video.name,
            censor_profanity=bool(job_request.get("censor_profanity", False)),
            gemini_polish=bool(job_request.get("gemini_polish_subs", True)),
            gemini_api_key=str(job_request.get("gemini_api_key", "")),
            gemini_model=str(job_request.get("gemini_model", "gemini-3.8-flash")),
            custom_override_text=str(job_request.get("custom_caption_text", "")),
        )
        sub_entries = sub_res["entries"]
        bleep_ranges = sub_res["bleep_ranges"]
        suggested_title = sub_res.get("title") or suggested_title
        suggested_tags = sub_res.get("hashtags") or suggested_tags
    else:
        progress_cb(52, "Step 3/4: Mixing Subtle BGM & Auto-Ducking...")

    # 4. Build Final Audio Mix
    edit_preset = str(job_request.get("preset", ""))
    speech_ranges = [
        (float(e["start"]), float(e["end"]))
        for e in sub_entries
        if float(e.get("end", 0.0)) > float(e.get("start", 0.0))
    ] if sub_entries else None
    master_audio = build_final_audio_mix(
        voice_wav=voice_wav,
        game_bed=game_bed,
        work_dir=work_dir,
        edited_duration=edited_dur,
        bgm_enabled=bool(job_request.get("bgm_enabled", False)),
        bgm_preset=str(job_request.get("bgm_preset", "lofi")),
        custom_bgm_path=job_request.get("custom_bgm_path"),
        bgm_db=float(job_request.get("bgm_db", -24)),
        auto_duck=bool(job_request.get("auto_duck", True)),
        transition_timestamps=trans_timestamps,
        trans_style=str(job_request.get("trans_style", "crossfade")) if job_request.get("transitions_enabled", True) else "hard",
        bleep_ranges=bleep_ranges,
        speech_ranges=speech_ranges,
        edit_preset=edit_preset,
        bgm_start_sec=float(job_request.get("bgm_start_sec") or 0.0),
    )

    # Save .SRT alongside exported clips when subtitles exist
    stem = _safe_export_stem(str(job_request.get("output_name") or ""), f"{source_video.stem}_imagine")
    custom_output_name = bool(str(job_request.get("output_name") or "").strip())
    srt_out = export_dir / f"{stem}.srt"
    if subs_enabled and sub_entries:
        write_srt_and_ass(sub_entries, srt_out, work_dir / "temp.ass", style=sub_style)

    # 5. Render All Selected Export Targets
    targets = list(job_request.get("targets") or [])
    if not targets:
        targets = [{"id": "youtube_master", "codec": "h264"}]

    rtx_cas = bool(job_request.get("rtx_cas", True))
    rtx_upscale = bool(job_request.get("rtx_upscale", False))
    rtx_60fps = bool(job_request.get("rtx_60fps", False))
    aspect_mode = str(job_request.get("aspect_mode", "16:9"))
    scale_mode = str(job_request.get("scale_mode") or "").strip().lower()
    src_fps = float(meta.get("fps") or 60.0)
    user_kbps: int | None = None
    try:
        if job_request.get("video_kbps") not in (None, ""):
            user_kbps = max(500, int(job_request.get("video_kbps")))
    except (TypeError, ValueError):
        user_kbps = None

    outputs: list[dict[str, Any]] = []
    total_t = len(targets)

    enc_map = gpu_info.get("encoders", {})
    if any(enc_map.get(k) for k in ("h264_nvenc", "hevc_nvenc", "av1_nvenc")):
        enc_label = "NVIDIA NVENC"
    elif any(enc_map.get(k) for k in ("h264_amf", "hevc_amf", "av1_amf")):
        enc_label = "AMD AMF GPU"
    elif any(enc_map.get(k) for k in ("h264_qsv", "hevc_qsv")):
        enc_label = "Intel QSV GPU"
    else:
        enc_label = "Fast CPU x264"
    for idx, t_cfg in enumerate(targets):
        tid = str(t_cfg["id"])
        pct = 62 + int((idx / max(1, total_t)) * 34)
        progress_cb(pct, f"Step 4/4: Encoding {tid} ({idx + 1}/{total_t}) with {enc_label}...")

        spec = SOCIAL_PRESETS.get(tid)
        keep_orig_dims = bool(spec and spec.get("keep_original_dims"))
        if spec:
            is_vertical = bool(spec["vertical"])
            if keep_orig_dims:
                raw_w, raw_h = int(meta["width"]), int(meta["height"])
                out_w, out_h = (raw_h, raw_w) if rotate_deg in (90, 270) else (raw_w, raw_h)
                suffix = "edited_original"
            else:
                out_w, out_h = int(spec["w"]), int(spec["h"])
                if rtx_upscale and not is_vertical:
                    out_w, out_h = 2560, 1440
                suffix = (
                    "event_recap_1440p"
                    if (tid == "event_video" and rtx_upscale)
                    else ("yt_1440p" if (tid == "youtube_master" and rtx_upscale) else str(spec["suffix"]))
                )
            target_mb: float | None = float(spec["max_mb"]) if spec.get("max_mb") else None
            codec = str(t_cfg.get("codec") or spec.get("codec") or job_request.get("custom_codec") or "h264")
            spec_fps = int(spec.get("fps", 60) or 0)
            out_fps = 60 if rtx_60fps else (max(24, int(round(src_fps))) if spec_fps == 0 else min(spec_fps, max(30, int(round(src_fps)))))
            crf_cq = int(spec.get("cq", 18))
            audio_kbps = 128 if target_mb and target_mb < 20 else 160
        else:
            # Custom MB target honors active preview aspect (16:9, 4:5, 9:16, or original)
            is_vertical = aspect_mode.startswith("9:16") or aspect_mode.startswith("4:5")
            if aspect_mode.startswith("4:5"):
                out_w, out_h = 1080, 1350
            elif aspect_mode.startswith("9:16"):
                out_w, out_h = 1080, 1920
            elif aspect_mode == "original":
                raw_w, raw_h = int(meta["width"]), int(meta["height"])
                out_w, out_h = (raw_h, raw_w) if rotate_deg in (90, 270) else (raw_w, raw_h)
                keep_orig_dims = True
            else:
                out_w, out_h = (2560, 1440) if rtx_upscale else (1920, 1080)
            target_mb = max(2.0, float(t_cfg.get("max_mb") or 25.0) * 0.96)
            codec = str(t_cfg.get("codec") or job_request.get("custom_codec") or "h264")
            out_fps = 60 if rtx_60fps else min(60, max(30, int(round(src_fps))))
            crf_cq = 19
            audio_kbps = 96 if target_mb < 14 else 128
            suffix = f"custom_{int(round(float(t_cfg.get('max_mb') or 25)))}MB"

        t_key, t_ratio = _assembly_key_for_scale(
            is_vertical, aspect_mode if is_vertical else "16:9", keep_orig_dims, face_track_mode, bool(color_grade.get("hdr_tonemap")), scale_mode
        )
        if t_key not in assembled_cache:
            t_vid, t_dur, t_ts = _assemble_edited_video(
                source_video=source_video,
                segments=segments,
                meta=meta,
                work_dir=work_dir / t_key,
                transitions_enabled=bool(job_request.get("transitions_enabled", True)),
                trans_style=str(job_request.get("trans_style", "crossfade")),
                gpu_info=gpu_info,
                rotate_deg=rotate_deg,
                target_crop_ratio=t_ratio,
                edit_preset=edit_preset,
                face_track_mode=face_track_mode,
                hdr_tonemap=bool(color_grade.get("hdr_tonemap")),
            )
            assembled_cache[t_key] = (t_vid, t_dur, t_ts)
        target_edited_video = assembled_cache[t_key][0]

        target_kbps: int | None = None
        if user_kbps:
            target_kbps = user_kbps
        if target_mb is not None and not user_kbps:
            budget_kb = target_mb * 8192.0 * 0.90
            target_kbps = max(220, int((budget_kb / max(1.0, edited_dur)) - audio_kbps))
            if out_w == 1080 and out_h == 1350:
                if target_kbps < 1600:
                    out_w, out_h = (576, 720) if target_kbps < 900 else (720, 900)
                    out_fps = 30
            elif is_vertical:
                if target_kbps < 950:
                    out_w, out_h, out_fps = 540, 960, 30
                elif target_kbps < 2200:
                    out_w, out_h = 720, 1280
                    out_fps = 60 if target_kbps >= 1500 else 30
            else:
                if target_kbps < 950:
                    out_w, out_h, out_fps = 854, 480, 30
                elif target_kbps < 2200:
                    out_w, out_h = 1280, 720
                    out_fps = 60 if target_kbps >= 1500 else 30

        if t_cfg.get("w") and t_cfg.get("h"):
            out_w, out_h = int(t_cfg["w"]), int(t_cfg["h"])
            is_vertical = out_h > out_w
            if out_w >= 3840:
                suffix = "4k_master"

        out_w -= out_w % 2
        out_h -= out_h % 2

        ass_name = None
        if subs_enabled and sub_entries:
            ass_name = f"subs_{idx}.ass"
            write_srt_and_ass(
                sub_entries,
                work_dir / f"tmp_{idx}.srt",
                work_dir / ass_name,
                style=sub_style,
                play_res_x=out_w,
                play_res_y=out_h,
            )

        out_ext = ".mov" if codec in ("prores", "prores_ks", "mov") else ".mp4"
        if custom_output_name and total_t == 1:
            out_path = export_dir / f"{stem}{out_ext}"
        else:
            out_path = export_dir / f"{stem}_{suffix}{out_ext}"
        fc, v_pad = _build_video_filter(
            target_w=out_w,
            target_h=out_h,
            target_fps=out_fps,
            is_vertical=is_vertical,
            aspect_mode=aspect_mode if is_vertical else "16:9",
            facecam=facecam,
            rtx_cas=rtx_cas,
            smooth_60fps=rtx_60fps,
            src_fps=src_fps,
            ass_filename=ass_name,
            trendy_grade=(edit_preset.strip().lower() == "trendy" or tid == "trendy_edit"),
            color_grade=color_grade,
            work_dir=work_dir,
            scale_mode=scale_mode or None,
        )
        mux_flags = [] if out_ext == ".mov" else ["-movflags", "+faststart"]

        _run_ffmpeg_with_cpu_fallback(
            lambda active_gpu: [
                "-i", str(target_edited_video),
                "-i", str(master_audio),
                "-filter_complex", fc,
                "-map", v_pad,
                "-map", "1:a:0",
                *_encoder_args(codec, active_gpu, target_kbps, crf_cq=crf_cq),
                "-c:a", "aac",
                "-b:a", f"{audio_kbps}k",
                "-max_muxing_queue_size", "2048",
                *mux_flags,
                str(out_path),
            ],
            gpu_info,
            cwd=work_dir,
        )

        # Guarantee strict target_mb cap if constrained VBR slightly overshot
        if target_mb is not None and out_path.is_file():
            actual_mb = out_path.stat().st_size / (1024 * 1024)
            if actual_mb > target_mb and target_kbps:
                tight_kbps = max(180, int(target_kbps * (target_mb / actual_mb) * 0.88))
                _run_ffmpeg_with_cpu_fallback(
                    lambda active_gpu: [
                        "-i", str(target_edited_video),
                        "-i", str(master_audio),
                        "-filter_complex", fc,
                        "-map", v_pad,
                        "-map", "1:a:0",
                        *_encoder_args(codec, active_gpu, tight_kbps),
                        "-c:a", "aac",
                        "-b:a", f"{audio_kbps}k",
                        "-max_muxing_queue_size", "2048",
                        *mux_flags,
                        str(out_path),
                    ],
                    gpu_info,
                    cwd=work_dir,
                )

        size_mb = round(out_path.stat().st_size / (1024 * 1024), 2) if out_path.is_file() else 0.0
        outputs.append({
            "id": tid,
            "file": str(out_path),
            "name": out_path.name,
            "size_mb": size_mb,
            "resolution": f"{out_w}x{out_h}",
            "codec": codec.upper(),
        })

    if job_request.get("include_raw_original"):
        raw_ext = source_video.suffix if source_video.suffix.lower() in (".mp4", ".mov", ".mkv") else ".mp4"
        raw_copy = export_dir / f"{source_video.stem}_original_unedited{raw_ext}"
        src_start_off = max(0.0, float(meta.get("source_start") or 0.0))
        range_d = max(0.5, float(meta.get("duration") or 0.0))
        full_d = max(range_d, float(meta.get("source_full_duration") or range_d))
        is_subrange = (src_start_off > 0.05) or (range_d < full_d - 0.1)
        if is_subrange:
            if src_start_off <= 0.05:
                _run_ffmpeg([
                    "-i", str(source_video),
                    "-t", f"{range_d:.3f}",
                    "-c", "copy",
                    "-movflags", "+faststart",
                    str(raw_copy),
                ])
            else:
                # Re-encode only the selected sub-range with fast GPU/high-quality settings so start/end timestamps are frame-accurate
                raw_copy = export_dir / f"{source_video.stem}_original_unedited.mp4"
                v_raw_args = _encoder_args("h264", gpu_info, 14000, crf_cq=16)
                _run_ffmpeg([
                    "-ss", f"{src_start_off:.3f}",
                    "-i", str(source_video),
                    "-t", f"{range_d:.3f}",
                    "-map", "0:v:0",
                    "-map", "0:a:0?",
                    "-vf", "format=yuv420p",
                    *v_raw_args,
                    "-c:a", "aac",
                    "-b:a", "192k",
                    "-movflags", "+faststart",
                    str(raw_copy),
                ])
        elif raw_copy.resolve() != source_video.resolve():
            shutil.copy2(str(source_video), str(raw_copy))
        outputs.append({
            "id": "raw_original",
            "file": str(raw_copy),
            "name": raw_copy.name,
            "size_mb": round(raw_copy.stat().st_size / (1024 * 1024), 2) if raw_copy.is_file() else 0.0,
            "resolution": f"{meta.get('width', '?')}x{meta.get('height', '?')}",
            "codec": "ORIGINAL",
        })

    progress_cb(100, f"Done! Exported {len(outputs)} clip(s) in {time.time() - t_start:.1f}s.")
    return {
        "outputs": outputs,
        "srt_file": str(srt_out) if (subs_enabled and sub_entries and srt_out.is_file()) else None,
        "export_dir": str(export_dir),
        "suggested_title": suggested_title,
        "suggested_tags": suggested_tags,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
