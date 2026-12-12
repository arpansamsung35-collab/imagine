"""FastAPI backend serving Imagine UI, HTTP Range media streaming, AI analysis, and batch export."""

from __future__ import annotations

import mimetypes
import os
import shutil
import subprocess
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.analyzer import analyze_clip, probe_clip, rotation_filter_prefix
from app.bgm_assets import ensure_built_in_audio
from app.bgm_library import cache_online_bgm, search_online_bgm
from app.exporter import render_preview_draft, run_export_pipeline
from app.gemini_client import (
    DEFAULT_GEMINI_MODELS,
    generate_video_titles,
    interpret_bot_command,
    list_supported_models,
    test_gemini_connection,
)
from app.paths import (
    get_bundle_root,
    get_default_export_dir,
    get_work_dir,
    load_config,
    resolve_binary,
    save_config,
)
from app.system_probe import (
    check_internet,
    detect_gpu_and_nvenc,
    get_ai_packs_status,
    start_ai_pack_install,
)
from app.updater import check_for_update, download_update
from app.version import APP_VERSION

# Register media types explicitly so Windows/Edge WebView2 plays .mov/.mp4/.woff2 cleanly
mimetypes.add_type("video/mp4", ".mov")
mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("audio/mpeg", ".mp3")
mimetypes.add_type("audio/wav", ".wav")
mimetypes.add_type("audio/mp4", ".m4a")
mimetypes.add_type("audio/ogg", ".ogg")
mimetypes.add_type("audio/flac", ".flac")
mimetypes.add_type("font/woff2", ".woff2")
mimetypes.add_type("font/woff", ".woff")
mimetypes.add_type("font/ttf", ".ttf")

app = FastAPI(title="Imagine API", version=APP_VERSION)

_BUNDLE_ROOT = get_bundle_root()
_JOBS: dict[str, dict[str, Any]] = {}
_PREVIEW_JOBS: dict[str, dict[str, Any]] = {}
_ANALYZE_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()
_PYWEBVIEW_WINDOW: Any = None


def set_webview_window(win: Any) -> None:
    """Attach native pywebview window for native file/folder picker dialogs."""
    global _PYWEBVIEW_WINDOW
    _PYWEBVIEW_WINDOW = win


# Mount static assets cleanly
if (_BUNDLE_ROOT / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(_BUNDLE_ROOT / "assets")), name="assets")


def _stream_file_with_range(path: Path, request: Request, media_type: str = "video/mp4"):
    """Serve video with full HTTP 206 Byte-Range support for smooth HTML5 video playback & scrubbing."""
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Media file not found")

    file_size = path.stat().st_size
    range_header = request.headers.get("range")

    if not range_header:
        return FileResponse(str(path), media_type=media_type, headers={"Accept-Ranges": "bytes"})

    try:
        unit, range_spec = range_header.strip().split("=", 1)
        if unit != "bytes":
            raise ValueError("Unsupported unit")
        start_s, end_s = range_spec.split("-", 1)
        start = int(start_s) if start_s else 0
        end = int(end_s) if end_s else file_size - 1
        end = min(end, file_size - 1)
        if start > end or start < 0:
            raise ValueError("Invalid range")
    except Exception:
        raise HTTPException(status_code=416, detail="Invalid Range header")

    chunk_size = end - start + 1

    def iter_bytes():
        with open(path, "rb") as f:
            f.seek(start)
            remaining = chunk_size
            while remaining > 0:
                buf = f.read(min(262144, remaining))
                if not buf:
                    break
                remaining -= len(buf)
                yield buf

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_size),
    }
    return StreamingResponse(iter_bytes(), status_code=206, media_type=media_type, headers=headers)


@app.get("/")
def serve_index():
    return FileResponse(str(_BUNDLE_ROOT / "ui" / "index.html"))


@app.get("/media/boot")
def stream_boot_video(request: Request):
    boot_mov = _BUNDLE_ROOT / "assets" / "bg" / "abstract-waving-black-cubes-background-animation.mov"
    return _stream_file_with_range(boot_mov, request, "video/mp4")


@app.get("/media/clip")
def stream_clip(path: str, request: Request, web: int = 0, start: float = 0.0, end: float | None = None):
    p = Path(path)
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Media file not found")
    s0 = max(0.0, float(start or 0.0))
    e0 = float(end) if end is not None and float(end) > s0 + 0.1 else None
    has_range = s0 > 0.05 or e0 is not None
    needs_proxy = bool(web or p.suffix.lower() in (".mxf", ".mts", ".m2ts", ".avi"))
    if needs_proxy or has_range:
        proxies_dir = get_work_dir() / "raw_proxies"
        proxies_dir.mkdir(parents=True, exist_ok=True)
        st = p.stat()
        key = abs(hash((str(p), st.st_mtime_ns, st.st_size, 1 if needs_proxy else 0, round(s0, 2), round(e0 or 0.0, 2)))) % (10**11)
        proxy_mp4 = proxies_dir / f"raw_web_{key}.mp4"
        if not proxy_mp4.is_file() or proxy_mp4.stat().st_size < 1024:
            ffmpeg = resolve_binary("ffmpeg")
            tmp_proxy = proxies_dir / f"tmp_{key}.mp4"
            seek_in = ["-ss", f"{s0:.3f}"] if s0 > 0.05 else []
            dur_arg = ["-t", f"{max(0.2, e0 - s0):.3f}"] if e0 is not None else []
            if needs_proxy or s0 > 0.05:
                cmd = [
                    ffmpeg, "-y", "-v", "error", *seek_in, "-i", str(p), *dur_arg,
                    "-vf", "scale='min(1280,iw)':-2:flags=bilinear,format=yuv420p",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
                    "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                    str(tmp_proxy),
                ]
            else:
                cmd = [
                    ffmpeg, "-y", "-v", "error", "-i", str(p), *dur_arg,
                    "-c", "copy", "-movflags", "+faststart",
                    str(tmp_proxy),
                ]
            proc = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if (proc.returncode != 0 or not tmp_proxy.is_file() or tmp_proxy.stat().st_size < 1024) and not needs_proxy:
                tmp_proxy.unlink(missing_ok=True)
                proc = subprocess.run(
                    [
                        ffmpeg, "-y", "-v", "error", *seek_in, "-i", str(p), *dur_arg,
                        "-vf", "scale='min(1280,iw)':-2:flags=bilinear,format=yuv420p",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22",
                        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                        str(tmp_proxy),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            if proc.returncode == 0 and tmp_proxy.is_file() and tmp_proxy.stat().st_size > 1024:
                shutil.move(str(tmp_proxy), str(proxy_mp4))
            else:
                tmp_proxy.unlink(missing_ok=True)
        if proxy_mp4.is_file() and proxy_mp4.stat().st_size > 1024:
            return _stream_file_with_range(proxy_mp4, request, "video/mp4")
    return _stream_file_with_range(p, request, "video/mp4")


@app.get("/media/preview/{preview_id}")
def stream_preview(preview_id: str, request: Request):
    """Serve rendered sequence-accurate Edited Sequence Preview MP4 with HTTP 206 Byte-Range."""
    clean_id = "".join(ch for ch in preview_id if ch.isalnum())
    if not clean_id:
        raise HTTPException(status_code=400, detail="Invalid preview id")
    preview_path = get_work_dir() / "previews" / f"preview_{clean_id}.mp4"
    return _stream_file_with_range(preview_path, request, "video/mp4")


@app.get("/media/bgm")
def stream_bgm(request: Request, preset: str = "lofi", path: str | None = None):
    """Serve built-in or custom background music with HTTP Byte-Range scrubbing support."""
    if path:
        p = Path(path)
        if p.is_file():
            guessed, _ = mimetypes.guess_type(str(p))
            return _stream_file_with_range(p, request, guessed or "audio/mpeg")
    tracks = ensure_built_in_audio()
    chosen = tracks.get(preset) or tracks.get("lofi")
    if not chosen or not chosen.is_file():
        raise HTTPException(status_code=404, detail="BGM track not found")
    return _stream_file_with_range(chosen, request, "audio/wav")


@app.get("/api/bgm-info")
def api_bgm_info(preset: str = "lofi", path: str | None = None):
    """Return active/external BGM track filename and exact duration via FFprobe."""
    import json as _json
    import subprocess as _sp
    from app.paths import resolve_binary

    target: Path | None = None
    is_external = False
    if path:
        cand = Path(path)
        if cand.is_file():
            target = cand
            is_external = True
    if target is None:
        tracks = ensure_built_in_audio()
        target = tracks.get(preset) or tracks.get("lofi")
    if not target or not target.is_file():
        raise HTTPException(status_code=404, detail="BGM track not found")

    dur = 0.0
    try:
        ffprobe = resolve_binary("ffprobe")
        out = _sp.check_output(
            [ffprobe, "-v", "quiet", "-print_format", "json", "-show_format", str(target)],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            creationflags=getattr(_sp, "CREATE_NO_WINDOW", 0),
        )
        dur = float(_json.loads(out).get("format", {}).get("duration") or 0.0)
    except Exception:
        pass
    return {"name": target.name, "duration": round(dur, 2), "is_external": is_external}


@app.get("/api/bgm-library")
def api_bgm_library(
    q: str = "",
    mood: str = "event",
    commercial_only: bool = False,
    page: int = 1,
):
    """Search free online royalty-free music tracks via Openverse (zero API key)."""
    try:
        return search_online_bgm(
            query=q,
            mood=mood,
            commercial_only=commercial_only,
            page=page,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Online BGM search failed: {exc}")


class SelectOnlineBgmRequest(BaseModel):
    url: str
    title: str = "Online Track"
    id: str = ""


@app.post("/api/bgm-library/select")
def api_select_online_bgm(req: SelectOnlineBgmRequest):
    """Download/cache selected free online BGM track locally and return its path."""
    try:
        return cache_online_bgm(url=req.url, title=req.title, track_id=req.id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to download track: {exc}")


def _prune_cache_files(folder: Path, pattern: str, keep: int = 36) -> None:
    """Keep disk cache folders bounded to newest entries without blocking callers."""
    try:
        items = sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
        for old_p in items[keep:]:
            old_p.unlink(missing_ok=True)
    except OSError:
        pass


@app.get("/api/boot-status")
def api_boot_status():
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_net = pool.submit(check_internet)
        f_gpu = pool.submit(detect_gpu_and_nvenc)
        f_packs = pool.submit(get_ai_packs_status)
        f_bgm = pool.submit(ensure_built_in_audio)
        net = f_net.result()
        gpu = f_gpu.result()
        packs = f_packs.result()
        f_bgm.result()
    cfg = load_config()
    return {
        "internet": net,
        "gpu": gpu,
        "packs": packs,
        "config": {
            "has_gemini_key": bool(cfg.get("gemini_api_key")),
            "gemini_model": cfg.get("gemini_model", "gemini-3.8-flash"),
            "gemini_multimodal": bool(cfg.get("gemini_multimodal", True)),
            "gemini_polish_subs": bool(cfg.get("gemini_polish_subs", True)),
            "available_models": list_supported_models(cfg.get("gemini_api_key", "")) if cfg.get("gemini_api_key") else list(DEFAULT_GEMINI_MODELS),
            "export_dir": cfg.get("export_dir") or str(get_default_export_dir()),
        },
    }


@app.get("/api/color-presets")
def api_color_presets():
    from app.color_engine import COLOR_PRESETS, DEFAULT_COLOR_GRADE

    return {"defaults": DEFAULT_COLOR_GRADE, "presets": COLOR_PRESETS}


def _normalize_picked_paths(result: Any) -> list[str]:
    if not result:
        return []
    if isinstance(result, (str, Path)):
        return [str(Path(result).resolve())]
    out: list[str] = []
    for item in result:
        if item:
            out.append(str(Path(str(item)).resolve()))
    return out


def _pick_file_tk(title: str, filetypes: list[tuple[str, str]]) -> str | None:
    """Open native Windows open-file dialog via tkinter when running outside pywebview."""
    paths = _pick_files_tk(title, filetypes, allow_multiple=False)
    return paths[0] if paths else None


def _pick_files_tk(title: str, filetypes: list[tuple[str, str]], allow_multiple: bool = True) -> list[str]:
    """Open native Windows open-file dialog via tkinter when running outside pywebview."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    try:
        root.withdraw()
        root.attributes("-topmost", True)
        if allow_multiple:
            chosen = filedialog.askopenfilenames(title=title, filetypes=filetypes)
            return _normalize_picked_paths(chosen)
        chosen = filedialog.askopenfilename(title=title, filetypes=filetypes)
        return _normalize_picked_paths(chosen)
    finally:
        try:
            root.destroy()
        except Exception:
            pass


@app.post("/api/pick-clip")
def api_pick_clip():
    """Open native Windows file dialog to pick one or more video clips without copying large files."""
    if _PYWEBVIEW_WINDOW is not None:
        try:
            import webview

            result = _PYWEBVIEW_WINDOW.create_file_dialog(
                webview.FileDialog.OPEN,
                allow_multiple=True,
                file_types=("Video & Raw Camera Files (*.mp4;*.mov;*.mkv;*.mxf;*.mts;*.m2ts;*.webm;*.avi;*.m4v)", "All files (*.*)"),
            )
            paths = _normalize_picked_paths(result)
            return {"supported": True, "path": paths[0] if paths else None, "paths": paths}
        except Exception as exc:
            return {"supported": False, "error": str(exc)}
    try:
        paths = _pick_files_tk(
            "Select Video or Gameplay Clips",
            [
                ("Video & Raw Camera Files", "*.mp4 *.mov *.mkv *.mxf *.mts *.m2ts *.webm *.avi *.m4v"),
                ("All Files", "*.*"),
            ],
            allow_multiple=True,
        )
        return {"supported": True, "path": paths[0] if paths else None, "paths": paths}
    except Exception as exc:
        return {"supported": False, "error": str(exc)}


@app.post("/api/pick-lut")
def api_pick_lut():
    """Open native Windows file dialog to select a .cube or .3dl 3D LUT file."""
    if _PYWEBVIEW_WINDOW is not None:
        try:
            import webview

            result = _PYWEBVIEW_WINDOW.create_file_dialog(
                webview.FileDialog.OPEN,
                allow_multiple=False,
                file_types=("3D LUT Files (*.cube;*.3dl)", "All files (*.*)"),
            )
            if result and len(result) > 0:
                p = Path(str(result[0]))
                return {"supported": True, "path": str(p), "name": p.name}
            return {"supported": True, "path": None}
        except Exception as exc:
            return {"supported": False, "error": str(exc)}
    try:
        chosen = _pick_file_tk(
            "Select 3D LUT (.cube / .3dl)",
            [("3D LUT Files", "*.cube *.3dl"), ("All Files", "*.*")],
        )
        if chosen:
            p = Path(chosen)
            return {"supported": True, "path": str(p), "name": p.name}
        return {"supported": True, "path": None}
    except Exception as exc:
        return {"supported": False, "error": str(exc)}


@app.post("/api/pick-bgm")
def api_pick_bgm():
    """Open native Windows file dialog to pick a custom background music track."""
    if _PYWEBVIEW_WINDOW is not None:
        try:
            import webview

            result = _PYWEBVIEW_WINDOW.create_file_dialog(
                webview.FileDialog.OPEN,
                allow_multiple=False,
                file_types=("Audio Files (*.mp3;*.wav;*.m4a;*.aac;*.ogg;*.flac)", "All files (*.*)"),
            )
            if result and len(result) > 0:
                p = Path(str(result[0]))
                return {"supported": True, "path": str(p), "name": p.name}
            return {"supported": True, "path": None}
        except Exception as exc:
            return {"supported": False, "error": str(exc)}
    try:
        chosen = _pick_file_tk(
            "Select Background Music Track",
            [("Audio Files", "*.mp3 *.wav *.m4a *.aac *.ogg *.flac"), ("All Files", "*.*")],
        )
        if chosen:
            p = Path(chosen)
            return {"supported": True, "path": str(p), "name": p.name}
        return {"supported": True, "path": None}
    except Exception as exc:
        return {"supported": False, "error": str(exc)}


class SetExportDirRequest(BaseModel):
    export_dir: str = ""
    reset_default: bool = False


@app.post("/api/export-dir")
def api_set_export_dir(req: SetExportDirRequest):
    """Validate, create, and persist user's custom video export directory."""
    if req.reset_default or not req.export_dir.strip():
        chosen_path = get_default_export_dir()
    else:
        chosen_path = Path(req.export_dir.strip()).expanduser()
    try:
        chosen_path.mkdir(parents=True, exist_ok=True)
        probe = chosen_path / f".imagine_write_{uuid.uuid4().hex[:6]}.tmp"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot write to export folder: {exc}")
    resolved = str(chosen_path.resolve())
    save_config({"export_dir": resolved})
    return {"ok": True, "export_dir": resolved}


@app.post("/api/pick-export-dir")
def api_pick_export_dir():
    """Choose custom export folder via native pywebview or Tk fallback dialog."""
    cfg = load_config()
    initial_dir = str(cfg.get("export_dir") or get_default_export_dir())
    if _PYWEBVIEW_WINDOW is not None:
        try:
            import webview

            result = _PYWEBVIEW_WINDOW.create_file_dialog(webview.FileDialog.FOLDER, directory=initial_dir)
            if result and len(result) > 0:
                chosen = str(Path(str(result[0])).resolve())
                Path(chosen).mkdir(parents=True, exist_ok=True)
                save_config({"export_dir": chosen})
                return {"supported": True, "export_dir": chosen}
            return {"supported": True, "export_dir": None}
        except Exception as exc:
            return {"supported": False, "error": str(exc)}
    # Native folder chooser fallback when running in browser mode
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen_raw = filedialog.askdirectory(initialdir=initial_dir, title="Choose Video Export Folder")
        root.destroy()
        if chosen_raw:
            chosen = str(Path(chosen_raw).resolve())
            Path(chosen).mkdir(parents=True, exist_ok=True)
            save_config({"export_dir": chosen})
            return {"supported": True, "export_dir": chosen}
        return {"supported": True, "export_dir": None}
    except Exception as exc:
        return {"supported": False, "error": str(exc)}


@app.post("/api/upload-clip")
async def api_upload_clip(file: UploadFile = File(...)):
    """Save browser-dropped/uploaded clip into workspace with clean filename."""
    work = get_work_dir() / "uploads" / uuid.uuid4().hex[:8]
    work.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "clip.mp4").name
    dest = work / safe_name
    with open(dest, "wb") as out_f:
        shutil.copyfileobj(file.file, out_f)
    return {"path": str(dest), "name": safe_name}


@app.post("/api/upload-bgm")
async def api_upload_bgm(file: UploadFile = File(...)):
    """Save browser-uploaded custom BGM audio track."""
    work = get_work_dir() / "custom_bgm"
    work.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "track.mp3").name
    dest = work / f"{uuid.uuid4().hex[:8]}_{safe_name}"
    with open(dest, "wb") as out_f:
        shutil.copyfileobj(file.file, out_f)
    return {"path": str(dest), "name": safe_name}


@app.post("/api/upload-lut")
async def api_upload_lut(file: UploadFile = File(...)):
    """Save uploaded .cube or .3dl 3D LUT into local workspace."""
    safe_name = Path(file.filename or "custom.cube").name
    if Path(safe_name).suffix.lower() not in (".cube", ".3dl"):
        raise HTTPException(status_code=400, detail="Only .cube and .3dl LUT files are supported.")
    work = get_work_dir() / "luts"
    work.mkdir(parents=True, exist_ok=True)
    dest = work / f"{uuid.uuid4().hex[:8]}_{safe_name}"
    with open(dest, "wb") as out_f:
        shutil.copyfileobj(file.file, out_f)
    return {"path": str(dest), "name": safe_name}


class ProbeClipRequest(BaseModel):
    video_path: str


class AnalyzeRequest(BaseModel):
    video_path: str
    trim_mode: str = "gameplay"
    sensitivity: int = 72
    preroll: float = 2.5
    postroll: float = 1.5
    use_gemini: bool = True
    remove_fillers: bool = True
    face_tracking: bool = True
    source_start: float = 0.0
    source_end: float | None = None


@app.post("/api/probe-clip")
def api_probe_clip(req: ProbeClipRequest):
    """Fast header-only ffprobe check (<0.3s) for the Pre-Import Start/End Trim modal."""
    p = Path(req.video_path)
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Clip file not found")
    meta = probe_clip(p)
    codec = str(meta.get("codec_name") or "").lower()
    pix = str(meta.get("pix_fmt") or "").lower()
    ext = p.suffix.lower()
    needs_web = (
        codec in ("prores", "prores_raw", "dnxhd", "cfhd", "v210", "v210x", "rawvideo")
        or "10" in pix
        or "12" in pix
        or "422" in pix
        or ext in (".mxf", ".mts", ".m2ts", ".avi")
    )
    return {**meta, "web_playable": not needs_web}


@app.get("/api/clip-frame")
def api_clip_frame(path: str, t: float = 0.0, w: int = 480):
    """Return a single cached seeked JPEG frame for instant multi-hour / raw Pre-Trim scrubbing."""
    p = Path(path)
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Clip file not found")
    t_sec = max(0.0, float(t or 0.0))
    width_px = max(120, min(960, int(w or 480)))
    thumbs_dir = get_work_dir() / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    st = p.stat()
    rot = int((probe_clip(p).get("rotation_deg") or 0) % 360)
    key = abs(hash((str(p), st.st_mtime_ns, st.st_size, round(t_sec, 1), width_px, rot))) % (10**11)
    frame_path = thumbs_dir / f"frm_{key}.jpg"
    if not frame_path.is_file() or frame_path.stat().st_size < 256:
        ffmpeg = resolve_binary("ffmpeg")
        vf = f"{rotation_filter_prefix(rot)}scale='min({width_px},iw)':-2"
        for seek_arg in (f"{t_sec:.2f}", "0.0"):
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-noautorotate", "-ss", seek_arg, "-i", str(p), "-frames:v", "1", "-vf", vf, "-q:v", "4", str(frame_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if frame_path.is_file() and frame_path.stat().st_size >= 256:
                _prune_cache_files(thumbs_dir, "frm_*.jpg", keep=48)
                break
    if not frame_path.is_file():
        raise HTTPException(status_code=500, detail="Frame extraction failed")
    return FileResponse(str(frame_path), media_type="image/jpeg")


@app.get("/api/clip-thumb")
def api_clip_thumb(path: str, t: float = 0.5):
    """Return a cached JPEG thumbnail frame for a local video file (used by the Studio Media Bin)."""
    p = Path(path)
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Clip file not found")
    seek_val = max(0.0, float(t if t is not None else 0.5))
    thumbs_dir = get_work_dir() / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    st = p.stat()
    rot = int((probe_clip(p).get("rotation_deg") or 0) % 360)
    key = abs(hash((str(p), st.st_mtime_ns, st.st_size, round(seek_val, 2), rot))) % (10**11)
    thumb_path = thumbs_dir / f"thumb_{key}.jpg"
    if not thumb_path.is_file() or thumb_path.stat().st_size < 256:
        ffmpeg = resolve_binary("ffmpeg")
        vf = f"{rotation_filter_prefix(rot)}scale=240:-2"
        for seek_t in (f"{seek_val:.2f}", "0.0"):
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-noautorotate", "-ss", seek_t, "-i", str(p), "-frames:v", "1", "-vf", vf, "-q:v", "4", str(thumb_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if thumb_path.is_file() and thumb_path.stat().st_size >= 256:
                _prune_cache_files(thumbs_dir, "thumb_*.jpg", keep=60)
                break
    if not thumb_path.is_file():
        raise HTTPException(status_code=500, detail="Thumbnail generation failed")
    return FileResponse(str(thumb_path), media_type="image/jpeg")


@app.post("/api/analyze")
def api_analyze(req: AnalyzeRequest):
    p = Path(req.video_path)
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Clip file not found")
    cfg = load_config()
    result = analyze_clip(
        video_path=p,
        trim_mode=req.trim_mode,
        sensitivity=req.sensitivity,
        preroll=req.preroll,
        postroll=req.postroll,
        use_gemini=req.use_gemini and bool(cfg.get("gemini_multimodal", True)),
        gemini_api_key=str(cfg.get("gemini_api_key", "")),
        gemini_model=str(cfg.get("gemini_model", "gemini-3.8-flash")),
        remove_fillers=req.remove_fillers,
        face_tracking=req.face_tracking,
        source_start=req.source_start,
        source_end=req.source_end,
    )
    return result


@app.post("/api/analyze-start")
def api_start_analyze(req: AnalyzeRequest):
    p = Path(req.video_path)
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Clip file not found")
    cfg = load_config()
    job_id = "ana_" + uuid.uuid4().hex[:10]
    with _JOBS_LOCK:
        _ANALYZE_JOBS[job_id] = {
            "status": "running",
            "progress": 4,
            "message": "Queued video scan...",
            "result": None,
            "error": None,
        }

    def update_progress(pct: int, msg: str) -> None:
        with _JOBS_LOCK:
            if job_id in _ANALYZE_JOBS:
                _ANALYZE_JOBS[job_id]["progress"] = max(1, min(99, int(pct)))
                _ANALYZE_JOBS[job_id]["message"] = msg

    def worker() -> None:
        try:
            res = analyze_clip(
                video_path=p,
                trim_mode=req.trim_mode,
                sensitivity=req.sensitivity,
                preroll=req.preroll,
                postroll=req.postroll,
                use_gemini=req.use_gemini and bool(cfg.get("gemini_multimodal", True)),
                gemini_api_key=str(cfg.get("gemini_api_key", "")),
                gemini_model=str(cfg.get("gemini_model", "gemini-3.8-flash")),
                remove_fillers=req.remove_fillers,
                face_tracking=req.face_tracking,
                source_start=req.source_start,
                source_end=req.source_end,
                progress_cb=update_progress,
            )
            with _JOBS_LOCK:
                _ANALYZE_JOBS[job_id].update({
                    "status": "done",
                    "progress": 100,
                    "message": "Scan complete",
                    "result": res,
                })
        except Exception as exc:
            with _JOBS_LOCK:
                _ANALYZE_JOBS[job_id].update({
                    "status": "error",
                    "message": f"Analysis failed: {exc}",
                    "error": str(exc),
                })

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/analyze-job/{job_id}")
def api_analyze_job_status(job_id: str):
    with _JOBS_LOCK:
        job = _ANALYZE_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Analyze job not found")
    return job


class BotCommandRequest(BaseModel):
    prompt: str
    state_summary: dict[str, Any] = {}


@app.post("/api/bot-command")
def api_bot_command(req: BotCommandRequest):
    cfg = load_config()
    return interpret_bot_command(
        prompt=req.prompt,
        state_summary=req.state_summary,
        api_key=str(cfg.get("gemini_api_key", "")),
        model=str(cfg.get("gemini_model", "gemini-3.8-flash")),
    )


class TitleChatRequest(BaseModel):
    topic: str
    vibe: str = "viral"
    clip_name: str = ""


@app.post("/api/gemini-titles")
def api_gemini_titles(req: TitleChatRequest):
    cfg = load_config()
    return generate_video_titles(
        topic=req.topic,
        vibe=req.vibe,
        clip_name=req.clip_name,
        api_key=str(cfg.get("gemini_api_key", "")),
        model=str(cfg.get("gemini_model", "gemini-3.8-flash")),
    )


class GeminiConfigRequest(BaseModel):
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_multimodal: bool = True
    gemini_polish_subs: bool = True
    clear_key: bool = False


@app.post("/api/gemini-config")
def api_save_gemini(req: GeminiConfigRequest):
    updates: dict[str, Any] = {
        "gemini_model": req.gemini_model,
        "gemini_multimodal": req.gemini_multimodal,
        "gemini_polish_subs": req.gemini_polish_subs,
    }
    if req.clear_key:
        updates["gemini_api_key"] = ""
    elif req.gemini_api_key.strip():
        updates["gemini_api_key"] = req.gemini_api_key.strip()
    cfg = save_config(updates)
    models = list_supported_models(cfg.get("gemini_api_key", ""), force=bool(req.gemini_api_key.strip()))
    return {
        "saved": True,
        "has_gemini_key": bool(cfg.get("gemini_api_key")),
        "gemini_model": cfg.get("gemini_model"),
        "available_models": models,
    }


@app.post("/api/gemini-test")
def api_test_gemini(req: GeminiConfigRequest):
    cfg = load_config()
    key_to_test = req.gemini_api_key.strip() or str(cfg.get("gemini_api_key", ""))
    model_to_test = req.gemini_model.strip() or str(cfg.get("gemini_model", "gemini-3.8-flash"))
    return test_gemini_connection(key_to_test, model_to_test)


@app.get("/api/ai-packs")
def api_ai_packs():
    return get_ai_packs_status()


class InstallPackRequest(BaseModel):
    pack_id: str = "all"


@app.post("/api/ai-packs/install")
def api_install_pack(req: InstallPackRequest):
    return start_ai_pack_install(req.pack_id)


@app.post("/api/export")
def api_start_export(payload: dict[str, Any]):
    cfg = load_config()
    payload["gemini_api_key"] = cfg.get("gemini_api_key", "")
    payload["gemini_model"] = cfg.get("gemini_model", "gemini-3.8-flash")
    payload["gemini_polish_subs"] = cfg.get("gemini_polish_subs", True)
    payload["export_dir"] = payload.get("export_dir") or cfg.get("export_dir") or str(get_default_export_dir())

    job_id = uuid.uuid4().hex[:10]
    with _JOBS_LOCK:
        _JOBS[job_id] = {"status": "running", "progress": 5, "message": "Preparing RTX export pipeline...", "result": None, "error": None}

    def update_progress(pct: int, msg: str) -> None:
        with _JOBS_LOCK:
            if job_id in _JOBS:
                _JOBS[job_id]["progress"] = pct
                _JOBS[job_id]["message"] = msg

    def worker() -> None:
        try:
            res = run_export_pipeline(payload, update_progress)
            with _JOBS_LOCK:
                _JOBS[job_id].update({"status": "done", "progress": 100, "message": f"Exported {len(res['outputs'])} file(s)!", "result": res})
        except Exception as exc:
            import traceback as _tb

            log_path = get_app_data_dir() / "imagine_export_error.log"
            try:
                log_path.write_text(_tb.format_exc(), encoding="utf-8")
            except Exception:
                pass
            with _JOBS_LOCK:
                _JOBS[job_id].update({
                    "status": "error",
                    "message": f"Export failed: {exc}",
                    "error": str(exc),
                    "log_file": str(log_path),
                })

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/job/{job_id}")
def api_job_status(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.post("/api/preview-render")
def api_start_preview_render(payload: dict[str, Any]):
    cfg = load_config()
    payload["gemini_api_key"] = cfg.get("gemini_api_key", "")
    payload["gemini_model"] = cfg.get("gemini_model", "gemini-3.8-flash")
    payload["gemini_polish_subs"] = cfg.get("gemini_polish_subs", True)

    job_id = "prev_" + uuid.uuid4().hex[:10]
    with _JOBS_LOCK:
        _PREVIEW_JOBS[job_id] = {
            "status": "running",
            "progress": 5,
            "message": "Rendering Edited Sequence Preview...",
            "result": None,
            "error": None,
        }

    def update_progress(pct: int, msg: str) -> None:
        with _JOBS_LOCK:
            if job_id in _PREVIEW_JOBS:
                _PREVIEW_JOBS[job_id]["progress"] = pct
                _PREVIEW_JOBS[job_id]["message"] = msg

    def worker() -> None:
        try:
            res = render_preview_draft(payload, update_progress)
            with _JOBS_LOCK:
                _PREVIEW_JOBS[job_id].update({
                    "status": "done",
                    "progress": 100,
                    "message": "Edited Preview ready",
                    "result": res,
                })
        except Exception as exc:
            with _JOBS_LOCK:
                _PREVIEW_JOBS[job_id].update({
                    "status": "error",
                    "message": f"Preview render failed: {exc}",
                    "error": str(exc),
                })

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/preview-job/{job_id}")
def api_preview_job_status(job_id: str):
    with _JOBS_LOCK:
        job = _PREVIEW_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Preview job not found")
    return job


@app.get("/api/update-check")
def api_update_check():
    return check_for_update()


@app.post("/api/update-download")
def api_update_download():
    try:
        return download_update()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Update download failed: {exc}") from exc


@app.post("/api/open-exports")
def api_open_exports():
    cfg = load_config()
    out_dir = Path(cfg.get("export_dir") or get_default_export_dir())
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.startfile(str(out_dir))
    except Exception:
        pass
    return {"opened": str(out_dir)}


@app.post("/api/exit")
def api_exit():
    if _PYWEBVIEW_WINDOW is not None:
        try:
            _PYWEBVIEW_WINDOW.destroy()
        except Exception:
            pass
    return JSONResponse({"closing": True})
