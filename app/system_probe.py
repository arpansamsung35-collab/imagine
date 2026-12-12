"""System hardware probe, internet launch gate, and modular RTX AI Pack manager."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from app.paths import get_ai_env_dir, resolve_binary

_AI_PACK_INSTALL_STATE: dict[str, Any] = {
    "running": False,
    "pack": None,
    "progress": 0,
    "message": "Idle",
    "error": None,
}
_LOCK = threading.Lock()
_GPU_CACHE: dict[str, Any] | None = None
_PACKS_CACHE: tuple[float, dict[str, Any]] | None = None


def check_internet(timeout: float = 2.5) -> dict[str, Any]:
    """Verify internet connectivity required to launch Imagine's interactive 3D Agent."""
    urls = [
        "https://prod.spline.design/rLCS1FAGgMUQ4Q1E/scene.splinecode",
        "https://prod.spline.design/xED6LKL9gitIi7QS/scene.splinecode",
        "https://unpkg.com/@splinetool/runtime@latest/build/runtime.js",
        "https://www.google.com/generate_204",
    ]

    def _probe(url: str) -> str | None:
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Imagine/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status < 500:
                    return url
        except Exception:
            return None
        return None

    pool = ThreadPoolExecutor(max_workers=len(urls))
    futs = [pool.submit(_probe, u) for u in urls]
    try:
        for fut in as_completed(futs):
            hit = fut.result()
            if hit:
                return {"online": True, "checked_url": hit}
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    return {
        "online": False,
        "checked_url": None,
        "reason": "Unable to reach Spline 3D CDN or network endpoints.",
    }


def _detect_windows_gpu_name() -> str:
    """Read active non-virtual GPU adapter name via Windows Display Class registry or CIM fallback."""
    names: list[str] = []
    skip_terms = ("microsoft basic", "remote", "mirror", "indirect", "parsec", "virtual", "displaylink")
    try:
        import winreg

        reg_path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, reg_path) as key:
            idx = 0
            while True:
                try:
                    sub = winreg.EnumKey(key, idx)
                    idx += 1
                except OSError:
                    break
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(key, sub) as sk:
                        val, _ = winreg.QueryValueEx(sk, "DriverDesc")
                        txt = str(val).strip()
                        if txt and not any(t in txt.lower() for t in skip_terms):
                            names.append(txt)
                except OSError:
                    pass
    except Exception:
        pass

    if not names:
        try:
            ps_cmd = (
                "Get-CimInstance Win32_VideoController | "
                "Where-Object { $_.Name -and $_.Name -notmatch 'Microsoft Basic|Remote|Mirror|Indirect|Parsec|Virtual|DisplayLink' } | "
                "ForEach-Object { $_.Name }"
            )
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=4,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).strip()
            names = [line.strip() for line in out.splitlines() if line.strip()]
        except Exception:
            pass

    if not names:
        return ""
    for pref in ("rtx", "geforce", "radeon rx", "radeon pro", "arc(", "arc ", "amd", "nvidia"):
        for name in names:
            if pref in name.lower():
                return name
    return names[0]


def detect_gpu_and_nvenc(force_refresh: bool = False) -> dict[str, Any]:
    """Detect active GPU hardware (NVIDIA/AMD/Intel/CPU) and supported FFmpeg encoders (cached)."""
    global _GPU_CACHE
    with _LOCK:
        if _GPU_CACHE is not None and not force_refresh:
            return {**_GPU_CACHE, "encoders": dict(_GPU_CACHE["encoders"])}

    gpu_name = ""
    vram_mb = 0
    has_nvidia = False
    vendor = "cpu"

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).strip()
        if out:
            line = out.splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if parts and parts[0]:
                gpu_name = parts[0]
                has_nvidia = True
                vendor = "nvidia"
            if len(parts) > 1 and parts[1].isdigit():
                vram_mb = int(parts[1])
    except Exception:
        pass

    if not gpu_name:
        detected = _detect_windows_gpu_name()
        if detected:
            gpu_name = detected
            low = detected.lower()
            if any(k in low for k in ("nvidia", "geforce", "rtx", "gtx", "quadro")):
                has_nvidia = True
                vendor = "nvidia"
            elif any(k in low for k in ("amd", "radeon")):
                vendor = "amd"
            elif "intel" in low:
                vendor = "intel"
            else:
                vendor = "gpu"
        else:
            gpu_name = "CPU Mode"
            vendor = "cpu"

    encoders = {
        "h264_nvenc": False,
        "hevc_nvenc": False,
        "av1_nvenc": False,
        "h264_amf": False,
        "hevc_amf": False,
        "av1_amf": False,
        "h264_qsv": False,
        "hevc_qsv": False,
    }
    try:
        ffmpeg_bin = resolve_binary("ffmpeg")
        enc_out = subprocess.check_output(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            text=True,
            encoding="utf-8",
            errors="replace",
            stderr=subprocess.STDOUT,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        # Verify encoders initialize with real runtime flags (prevents false positives on older GPU drivers)
        def _probe_hw_enc(codec_name: str) -> bool:
            if codec_name not in enc_out:
                return False
            extra: list[str] = []
            if codec_name.endswith("_nvenc"):
                extra = ["-preset", "p4", "-cq", "18"]
            elif codec_name.endswith("_amf"):
                extra = ["-usage", "high_quality", "-quality", "quality", "-rc", "cqp", "-qp_i", "18", "-qp_p", "18"]
            elif codec_name.endswith("_qsv"):
                extra = ["-preset", "4", "-global_quality", "18"]
            try:
                p = subprocess.run(
                    [
                        ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                        "-f", "lavfi", "-i", "color=black:s=640x360:d=0.04",
                        "-frames:v", "1", "-pix_fmt", "yuv420p", "-c:v", codec_name, *extra, "-f", "null", "-",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                return p.returncode == 0
            except Exception:
                return False

        target_codecs: list[str] = []
        if has_nvidia:
            target_codecs.extend(["h264_nvenc", "hevc_nvenc", "av1_nvenc"])
        if vendor == "amd":
            target_codecs.extend(["h264_amf", "hevc_amf", "av1_amf"])
        if vendor == "intel":
            target_codecs.extend(["h264_qsv", "hevc_qsv"])
        if target_codecs:
            with ThreadPoolExecutor(max_workers=min(3, len(target_codecs))) as pool:
                fut_map = {pool.submit(_probe_hw_enc, key): key for key in target_codecs}
                for fut in as_completed(fut_map):
                    key = fut_map[fut]
                    try:
                        encoders[key] = bool(fut.result())
                    except Exception:
                        encoders[key] = False
    except Exception:
        pass

    cpu_count = max(1, int(os.cpu_count() or 2))
    low_end = (
        vendor == "cpu"
        or (not has_nvidia and vendor == "intel")
        or (vram_mb > 0 and vram_mb <= 4096)
        or (cpu_count <= 4 and not any(encoders.values()))
    )

    result = {
        "has_nvidia": has_nvidia,
        "vendor": vendor,
        "gpu_name": gpu_name,
        "vram_mb": vram_mb,
        "cpu_threads": cpu_count,
        "perf_tier": "low_end" if low_end else "standard",
        "encoders": encoders,
    }
    with _LOCK:
        _GPU_CACHE = result
    return {**result, "encoders": dict(encoders)}


def _pack_venv_python() -> Path:
    """Return python executable for modular AI pack environment if created."""
    ai_venv = get_ai_env_dir() / "venv" / "Scripts" / "python.exe"
    return ai_venv


def get_ai_packs_status(force_refresh: bool = False) -> dict[str, Any]:
    """Check installed availability of built-in and optional RTX CUDA AI packs (short-TTL cached)."""
    global _PACKS_CACHE
    with _LOCK:
        is_installing = bool(_AI_PACK_INSTALL_STATE.get("running"))
        if _PACKS_CACHE is not None and not force_refresh and not is_installing:
            ts, cached_packs = _PACKS_CACHE
            if (time.monotonic() - ts) < 15.0:
                return dict(cached_packs)

    ffmpeg_ok = False
    try:
        resolve_binary("ffmpeg")
        ffmpeg_ok = True
    except FileNotFoundError:
        pass

    whisper_ready = False
    try:
        import faster_whisper  # noqa: F401
        whisper_ready = True
    except Exception:
        pass

    local_packs: dict[str, Any] = {}
    try:
        from app.local_packs import pack_status

        local_packs = pack_status()
    except Exception:
        local_packs = {}

    # Check if optional PyTorch cu128 / DeepFilterNet / Demucs AI pack is installed
    ai_py = _pack_venv_python()
    torch_cu_ready = False
    deepfilter_ready = False
    demucs_ready = False

    if ai_py.is_file():
        try:
            code = (
                "import importlib.util as u; "
                "print(int(u.find_spec('torch') is not None), "
                "int(u.find_spec('df') is not None or u.find_spec('deepfilternet') is not None), "
                "int(u.find_spec('demucs') is not None))"
            )
            res = subprocess.check_output(
                [str(ai_py), "-c", code],
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).strip()
            flags = [int(x) for x in res.split()]
            if len(flags) == 3:
                torch_cu_ready, deepfilter_ready, demucs_ready = bool(flags[0]), bool(flags[1]), bool(flags[2])
        except Exception:
            pass
    elif not getattr(sys, "frozen", False):
        import importlib.util as _u

        torch_cu_ready = _u.find_spec("torch") is not None
        deepfilter_ready = _u.find_spec("df") is not None or _u.find_spec("deepfilternet") is not None
        demucs_ready = _u.find_spec("demucs") is not None

    with _LOCK:
        install_state = dict(_AI_PACK_INSTALL_STATE)

    voice_info = {
        "installed": deepfilter_ready,
        "fallback": "Broadcast DSP Active",
        "label": "Neural CUDA Ready" if deepfilter_ready else "Broadcast DSP (Install Neural Pack)",
    }
    demucs_info = {
        "installed": demucs_ready and torch_cu_ready,
        "fallback": "Multi-Track + Spectral Focus",
        "label": "CUDA Stem Split Ready" if (demucs_ready and torch_cu_ready) else "Smart Split (Install Demucs Pack)",
    }
    mp_delegate = str(local_packs.get("mediapipe_delegate") or "cpu")
    mp_ready = bool(local_packs.get("mediapipe"))
    scene_ready = bool(local_packs.get("scenedetect"))
    librosa_ready = bool(local_packs.get("librosa"))
    local_info = {
        "installed": scene_ready and librosa_ready and mp_ready,
        "label": (
            f"Scene + Beat + Face ({'GPU' if mp_delegate == 'gpu' else 'CPU'})"
            if (scene_ready or librosa_ready or mp_ready)
            else "Missing"
        ),
        "scenedetect": scene_ready,
        "librosa": librosa_ready,
        "mediapipe": mp_ready,
        "mediapipe_delegate": mp_delegate,
    }
    result = {
        "ffmpeg_nvenc": {"installed": ffmpeg_ok, "label": "Bundled Core"},
        "whisper_turbo": {"installed": whisper_ready, "label": "Ready (CUDA + CPU)" if whisper_ready else "Missing"},
        "rtx_studio_voice": voice_info,
        "demucs_split": demucs_info,
        "local_vision": local_info,
        "packs": {
            "rtx_studio_voice": voice_info,
            "demucs_split": demucs_info,
            "local_vision": local_info,
        },
        "installing": bool(install_state.get("running")),
        "log": install_state.get("error") or install_state.get("message") or "Idle",
        "install_state": install_state,
        "pack_python": str(ai_py) if ai_py.is_file() else None,
    }
    if not install_state.get("running"):
        with _LOCK:
            _PACKS_CACHE = (time.monotonic(), result)
    return dict(result)


def _find_host_python() -> str | None:
    """Locate a system Python 3.10-3.12 interpreter when frozen inside PyInstaller."""
    if not getattr(sys, "frozen", False):
        return sys.executable
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python312" / "python.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python311" / "python.exe",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


def start_ai_pack_install(pack_id: str) -> dict[str, Any]:
    """Install optional CUDA AI packs (DeepFilterNet / Demucs with cu128) in background."""
    with _LOCK:
        if _AI_PACK_INSTALL_STATE["running"]:
            return dict(_AI_PACK_INSTALL_STATE)
        _AI_PACK_INSTALL_STATE.update({
            "running": True,
            "pack": pack_id,
            "progress": 5,
            "message": f"Preparing AI Pack '{pack_id}'...",
            "error": None,
        })

    def _worker() -> None:
        try:
            host_py = _find_host_python()
            if not host_py:
                raise RuntimeError("System Python 3.12 is required to install optional PyTorch CUDA packs.")

            ai_venv_dir = get_ai_env_dir() / "venv"
            ai_py = ai_venv_dir / "Scripts" / "python.exe"
            ai_pip = ai_venv_dir / "Scripts" / "pip.exe"

            if not ai_py.is_file():
                with _LOCK:
                    _AI_PACK_INSTALL_STATE.update({"progress": 15, "message": "Creating isolated CUDA pack environment..."})
                subprocess.check_call([host_py, "-m", "venv", str(ai_venv_dir)])

            if pack_id in ("all", "rtx_studio_voice", "demucs_split"):
                with _LOCK:
                    _AI_PACK_INSTALL_STATE.update({"progress": 35, "message": "Installing PyTorch CUDA 12.8 (RTX Blackwell support)..."})
                subprocess.check_call(
                    [str(ai_pip), "install", "torch", "torchaudio", "--index-url", "https://download.python.org/whl/cu128"]
                )

            if pack_id in ("all", "demucs_split"):
                with _LOCK:
                    _AI_PACK_INSTALL_STATE.update({"progress": 70, "message": "Installing Demucs stem separator..."})
                subprocess.check_call([str(ai_pip), "install", "demucs", "soundfile"])

            if pack_id in ("all", "rtx_studio_voice"):
                with _LOCK:
                    _AI_PACK_INSTALL_STATE.update({"progress": 88, "message": "Installing DeepFilterNet neural speech cleaner..."})
                subprocess.check_call([str(ai_pip), "install", "deepfilternet"])

            with _LOCK:
                _PACKS_CACHE = None
                _AI_PACK_INSTALL_STATE.update({
                    "running": False,
                    "progress": 100,
                    "message": "RTX CUDA AI Pack installed and ready!",
                    "error": None,
                })
        except Exception as exc:
            with _LOCK:
                _AI_PACK_INSTALL_STATE.update({
                    "running": False,
                    "progress": 0,
                    "message": "Install failed (built-in DSP fallback stays active).",
                    "error": str(exc),
                })

    threading.Thread(target=_worker, daemon=True).start()
    with _LOCK:
        return dict(_AI_PACK_INSTALL_STATE)
