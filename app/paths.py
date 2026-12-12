"""Path, asset, icon, and portable binary resolution for dev and PyInstaller builds."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any


def get_bundle_root() -> Path:
    """Return the root folder containing ui/, assets/, and bin/."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_app_data_dir() -> Path:
    """Return per-user writable data directory (%LocalAppData%\\Imagine, with temp fallback)."""
    override = os.environ.get("IMAGINE_DATA_DIR")
    if override:
        path = Path(override)
        path.mkdir(parents=True, exist_ok=True)
        return path
    local_app = os.environ.get("LOCALAPPDATA")
    base = Path(local_app) if local_app else Path.home() / "AppData" / "Local"
    path = base / "Imagine"
    try:
        path.mkdir(parents=True, exist_ok=True)
        return path
    except PermissionError:
        fallback = Path(tempfile.gettempdir()) / "Imagine"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def get_work_dir() -> Path:
    """Return scratch directory for clip analysis and intermediate renders."""
    p = get_app_data_dir() / "workspace"
    p.mkdir(parents=True, exist_ok=True)
    return p


def is_dir_writable(path: Path) -> bool:
    """Return True if path can be created and a test file can actually be written & deleted."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".imagine_write_{os.getpid()}.tmp"
        probe.write_bytes(b"ok")
        probe.unlink(missing_ok=True)
        return True
    except Exception:
        return False


def get_default_export_dir() -> Path:
    """Return writable default export folder (handles OneDrive / Controlled Folder Access locks)."""
    for cand in (
        Path.home() / "Videos" / "Imagine Exports",
        Path.home() / "Downloads" / "Imagine Exports",
        get_app_data_dir() / "exports",
    ):
        if is_dir_writable(cand):
            return cand
    fallback = Path(tempfile.gettempdir()) / "Imagine Exports"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def get_ai_env_dir() -> Path:
    """Return directory for modular on-demand RTX AI packs."""
    p = get_app_data_dir() / "ai_packs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_config_path() -> Path:
    """Return local JSON configuration path."""
    return get_app_data_dir() / "config.json"


def load_config() -> dict[str, Any]:
    """Load persisted user configuration safely."""
    cfg_path = get_config_path()
    defaults: dict[str, Any] = {
        "gemini_api_key": "",
        "gemini_model": "gemini-3.8-flash",
        "gemini_multimodal": True,
        "gemini_polish_subs": True,
        "export_dir": str(get_default_export_dir()),
    }
    if not cfg_path.exists():
        return defaults
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            defaults.update(data)
    except Exception:
        pass
    return defaults


def save_config(updates: dict[str, Any]) -> dict[str, Any]:
    """Merge and persist user configuration to disk."""
    cfg = load_config()
    cfg.update(updates)
    get_config_path().write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


def resolve_binary(name: str) -> str:
    """Resolve bundled ffmpeg/ffprobe first, then PATH / winget fallback."""
    root = get_bundle_root()
    candidates = [
        root / "bin" / f"{name}.exe",
        root / f"{name}.exe",
        Path(sys.executable).resolve().parent / "bin" / f"{name}.exe",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)

    on_path = shutil.which(name)
    if on_path:
        return on_path

    # Search winget packages fallback
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        winget_dir = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if winget_dir.exists():
            for hit in winget_dir.rglob(f"{name}.exe"):
                return str(hit)

    raise FileNotFoundError(f"Required binary '{name}.exe' was not found.")


def ensure_app_icon() -> Path | None:
    """Generate a matte obsidian NLE video-editing Imagine.ico if missing."""
    root = get_bundle_root()
    out_icon = root / "assets" / "Imagine.ico"
    if out_icon.is_file():
        return out_icon

    # Write into AppData if bundle folder is read-only
    target = out_icon if os.access(out_icon.parent, os.W_OK) else get_app_data_dir() / "Imagine.ico"
    if target.is_file():
        return target

    try:
        from PIL import Image, ImageDraw

        S = 1024
        img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        pad = 40
        draw.rounded_rectangle(
            [(pad, pad), (S - pad, S - pad)],
            radius=216,
            fill=(12, 13, 18, 255),
            outline=(63, 66, 78, 255),
            width=18,
        )
        draw.rounded_rectangle(
            [(pad + 20, pad + 20), (S - pad - 20, S - pad - 20)],
            radius=196,
            outline=(113, 113, 122, 70),
            width=6,
        )

        fx0, fy0, fx1, fy1 = 166, 196, S - 166, S - 252
        draw.rounded_rectangle(
            [(fx0, fy0), (fx1, fy1)],
            radius=68,
            fill=(24, 26, 34, 255),
            outline=(228, 228, 231, 210),
            width=16,
        )

        for sy in (260, 395, 530):
            draw.rounded_rectangle(
                [(fx0 + 34, sy), (fx0 + 82, sy + 76)],
                radius=16,
                fill=(14, 15, 20, 255),
                outline=(161, 161, 170, 140),
                width=5,
            )
            draw.rounded_rectangle(
                [(fx1 - 82, sy), (fx1 - 34, sy + 76)],
                radius=16,
                fill=(14, 15, 20, 255),
                outline=(161, 161, 170, 140),
                width=5,
            )

        mx0, my0, mx1, my1 = fx0 + 114, fy0 + 38, fx1 - 114, fy1 - 38
        draw.rounded_rectangle(
            [(mx0, my0), (mx1, my1)],
            radius=34,
            fill=(10, 12, 17, 255),
            outline=(56, 189, 248, 120),
            width=8,
        )

        cx = (mx0 + mx1) // 2 + 12
        cy = (my0 + my1) // 2
        r_w, r_h = 128, 122
        draw.polygon(
            [(cx - r_w // 2 + 14, cy - r_h), (cx + r_w - 8, cy), (cx - r_w // 2 + 14, cy + r_h)],
            fill=(56, 189, 248, 255),
        )
        draw.polygon(
            [(cx - r_w // 2, cy - r_h + 10), (cx + r_w - 22, cy), (cx - r_w // 2, cy + r_h - 10)],
            fill=(250, 250, 252, 255),
        )

        ty0, ty1 = S - 216, S - 122
        draw.rounded_rectangle(
            [(fx0 + 12, ty0), (fx1 - 12, ty1)],
            radius=28,
            fill=(22, 24, 31, 255),
            outline=(82, 82, 91, 180),
            width=8,
        )
        draw.rounded_rectangle([(fx0 + 44, ty0 + 22), (fx0 + 270, ty0 + 48)], radius=10, fill=(56, 189, 248, 245))
        draw.rounded_rectangle([(fx0 + 286, ty0 + 22), (fx1 - 44, ty0 + 48)], radius=10, fill=(244, 244, 245, 225))
        draw.rounded_rectangle([(fx0 + 44, ty0 + 58), (fx0 + 420, ty0 + 76)], radius=8, fill=(52, 211, 153, 230))
        draw.rounded_rectangle([(fx0 + 436, ty0 + 58), (fx1 - 44, ty0 + 76)], radius=8, fill=(161, 161, 170, 185))
        px = fx0 + 278
        draw.line([(px, ty0 - 14), (px, ty1 + 10)], fill=(250, 204, 21, 255), width=12)
        draw.polygon([(px - 18, ty0 - 20), (px + 18, ty0 - 20), (px, ty0 + 2)], fill=(250, 204, 21, 255))

        icon256 = img.resize((256, 256), Image.Resampling.LANCZOS)
        icon256.save(
            str(target),
            format="ICO",
            sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)],
        )
        return target
    except Exception:
        return None
