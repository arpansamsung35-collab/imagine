"""Imagine — Standalone Windows Desktop Launcher (16:9 Edge WebView2 + FastAPI)."""

from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path


def _log_startup_diagnostic(err_text: str) -> None:
    """Persist startup/webview diagnostics without interrupting the user with a popup."""
    for base in (os.environ.get("LOCALAPPDATA"), tempfile.gettempdir()):
        if not base:
            continue
        try:
            p = Path(base) / ("Imagine" if base == os.environ.get("LOCALAPPDATA") else "")
            p.mkdir(parents=True, exist_ok=True)
            (p / "imagine_startup_error.log").write_text(err_text, encoding="utf-8")
            break
        except Exception:
            pass


def _write_crash(err_text: str) -> None:
    smoke_out = os.environ.get("IMAGINE_SMOKE_OUT")
    if smoke_out:
        try:
            Path(smoke_out).write_text(json.dumps({"error": err_text}, indent=2), encoding="utf-8")
        except Exception:
            pass
    _log_startup_diagnostic(err_text)
    if os.environ.get("IMAGINE_HEADLESS_TEST") != "1":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(0, err_text[:1500], "Imagine Startup Error", 0x10)
        except Exception:
            pass


def _ver_key(name: str) -> tuple[int, ...]:
    nums: list[int] = []
    for part in name.split("."):
        if part.isdigit():
            nums.append(int(part))
        else:
            break
    return tuple(nums)


def _find_webview2_runtime_dir(bundle_root: Path) -> Path | None:
    """Locate on-disk Edge WebView2 runtime containing msedgewebview2.exe (newest first)."""
    fixed_candidates = [
        bundle_root / "bin" / "WebView2Fixed",
        bundle_root / "WebView2",
    ]
    for cand in fixed_candidates:
        if (cand / "msedgewebview2.exe").is_file():
            return cand

    app_roots = []
    for env_key, rel in (
        ("LOCALAPPDATA", ("Microsoft", "EdgeWebView", "Application")),
        ("ProgramFiles(x86)", ("Microsoft", "EdgeWebView", "Application")),
        ("ProgramFiles", ("Microsoft", "EdgeWebView", "Application")),
    ):
        val = os.environ.get(env_key)
        if val:
            app_roots.append(Path(val).joinpath(*rel))
    app_roots.extend([
        Path(r"C:\Program Files (x86)\Microsoft\EdgeWebView\Application"),
        Path(r"C:\Program Files\Microsoft\EdgeWebView\Application"),
    ])

    seen: set[str] = set()
    for base in app_roots:
        norm = str(base).lower()
        if norm in seen or not base.is_dir():
            continue
        seen.add(norm)
        try:
            subs = sorted([d for d in base.iterdir() if d.is_dir()], key=lambda p: _ver_key(p.name), reverse=True)
            for sub in subs:
                if (sub / "msedgewebview2.exe").is_file():
                    return sub
        except Exception:
            pass
    return None


def _has_webview2_registry() -> bool:
    """Check official Evergreen WebView2 Runtime registry keys."""
    client = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    try:
        import winreg

        checks = [
            (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{client}"),
            (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\Microsoft\EdgeUpdate\Clients\{client}"),
            (winreg.HKEY_CURRENT_USER, rf"Software\Microsoft\EdgeUpdate\Clients\{client}"),
        ]
        for hive, sub in checks:
            try:
                with winreg.OpenKey(hive, sub) as k:
                    pv, _ = winreg.QueryValueEx(k, "pv")
                    pv_s = str(pv).strip()
                    if pv_s and pv_s not in ("0", "0.0.0.0"):
                        return True
            except OSError:
                pass
    except Exception:
        pass
    return False


def _has_dotnet_462() -> bool:
    """Return True if .NET Framework 4.6.2+ required by pywebview WinForms is installed."""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\NET Framework Setup\NDP\v4\Full") as k:
            rel, _ = winreg.QueryValueEx(k, "Release")
            return int(rel) >= 394802
    except Exception:
        return False


def _find_chromium_app_browser() -> Path | None:
    """Find Edge, Chrome, or Brave executable for standalone frameless --app fallback."""
    try:
        import winreg

        for exe_name in ("msedge.exe", "chrome.exe", "brave.exe"):
            for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
                try:
                    with winreg.OpenKey(hive, rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}") as k:
                        val, _ = winreg.QueryValueEx(k, None)
                        p = Path(str(val).strip('"'))
                        if p.is_file():
                            return p
                except OSError:
                    pass
    except Exception:
        pass

    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe"),
        Path(os.environ.get("LOCALAPPDATA", "")) / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe",
    ]
    for cand in candidates:
        if cand and cand.is_file():
            return cand
    return None


def _launch_chromium_app_mode(app_url: str, app_data_dir: Path) -> bool:
    """Launch Imagine in a dedicated standalone frameless browser app window without dialogs."""
    browser = _find_chromium_app_browser()
    if not browser:
        return False
    profile_dir = app_data_dir / "app_browser_profile"
    profile_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            str(browser),
            f"--app={app_url}",
            f"--user-data-dir={profile_dir}",
            "--window-size=1360,765",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-features=TranslateUI",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if os.environ.get("IMAGINE_APP_MODE_SMOKE") == "1":
        time.sleep(1.5)
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
        return True
    proc.wait()
    return True


def _register_frozen_dll_dirs(bundle_root: Path) -> None:
    """Expose bundled CUDA / native DLL directories inside PyInstaller builds."""
    if not getattr(sys, "frozen", False):
        return
    candidates = [
        bundle_root,
        bundle_root / "nvidia" / "cublas" / "bin",
        bundle_root / "nvidia" / "cudnn" / "bin",
        bundle_root / "nvidia" / "cuda_nvrtc" / "bin",
    ]
    for p in candidates:
        if p.is_dir():
            try:
                os.add_dll_directory(str(p))
            except Exception:
                pass
            os.environ["PATH"] = str(p) + os.pathsep + os.environ.get("PATH", "")


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> None:
    """Start local FastAPI media backend and launch 16:9 Imagine desktop window."""
    if sys.stdout is None:
        sys.stdout = io.StringIO()
    if sys.stderr is None:
        sys.stderr = io.StringIO()

    import uvicorn
    import webview
    from app.bgm_assets import ensure_built_in_audio
    from app.paths import ensure_app_icon, get_app_data_dir, get_bundle_root
    from app.server import app, set_webview_window

    bundle_root = get_bundle_root()
    app_data_dir = get_app_data_dir()
    _register_frozen_dll_dirs(bundle_root)
    ensure_built_in_audio()
    icon_path = ensure_app_icon()
    wv_runtime_dir = _find_webview2_runtime_dir(bundle_root)
    if wv_runtime_dir is not None:
        webview.settings["WEBVIEW2_RUNTIME_PATH"] = str(wv_runtime_dir)
    port = _pick_free_port()

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", log_config=None)
    server = uvicorn.Server(config)

    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    deadline = time.time() + 10.0
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.3):
                break
        except OSError:
            time.sleep(0.08)

    if os.environ.get("IMAGINE_HEADLESS_TEST") == "1":
        import urllib.request
        from app.paths import resolve_binary

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/boot-status", timeout=8) as resp:
            boot_data = json.loads(resp.read().decode("utf-8"))
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as root_resp:
            html_ok = b"imagine" in root_resp.read(4096).lower()
        smoke_report = {
            "port": port,
            "html_ok": html_ok,
            "ffmpeg": resolve_binary("ffmpeg"),
            "gpu": boot_data.get("gpu"),
            "internet": boot_data.get("internet"),
            "frozen": bool(getattr(sys, "frozen", False)),
            "webview2_dir": str(wv_runtime_dir) if wv_runtime_dir else None,
            "webview2_reg": _has_webview2_registry(),
            "dotnet_462": _has_dotnet_462(),
            "chromium_app_browser": str(_find_chromium_app_browser()) if _find_chromium_app_browser() else None,
        }
        smoke_out = os.environ.get("IMAGINE_SMOKE_OUT")
        if smoke_out:
            Path(smoke_out).write_text(json.dumps(smoke_report, indent=2), encoding="utf-8")
        server.force_exit = True
        server.should_exit = True
        os._exit(0)

    app_url = f"http://127.0.0.1:{port}/"
    can_try_webview = (
        os.environ.get("IMAGINE_FORCE_APP_MODE") != "1"
        and _has_dotnet_462()
        and (wv_runtime_dir is not None or _has_webview2_registry())
    )
    launched_cleanly = False

    if can_try_webview:
        window = webview.create_window(
            title="Imagine — AI Video Auto-Editor",
            url=app_url,
            width=1360,
            height=765,
            min_size=(1120, 630),
            background_color="#040507",
            resizable=True,
        )
        set_webview_window(window)

        def _attach_native_drop() -> None:
            """Bind WebView2 native file-drop handler for zero-copy local video paths."""
            try:
                from webview.dom import DOMEventHandler

                def _on_drop(event: dict) -> None:
                    files = (event.get("dataTransfer") or {}).get("files") or []
                    paths = [
                        str(f["pywebviewFullPath"])
                        for f in files
                        if isinstance(f, dict) and f.get("pywebviewFullPath")
                    ]
                    if paths:
                        window.evaluate_js(
                            f"window.__handleNativeDrop && window.__handleNativeDrop({json.dumps(paths)});"
                        )

                window.dom.document.events.drop += DOMEventHandler(
                    _on_drop,
                    prevent_default=True,
                    stop_propagation=False,
                )
            except Exception:
                pass

        window.events.loaded += _attach_native_drop

        def _on_closed() -> None:
            server.force_exit = True
            server.should_exit = True

        window.events.closed += _on_closed
        try:
            wv_profile = app_data_dir / "webview_profile"
            wv_profile.mkdir(parents=True, exist_ok=True)
            webview.start(
                gui="edgechromium",
                icon=str(icon_path) if icon_path and icon_path.is_file() else None,
                storage_path=str(wv_profile),
                debug=False,
            )
            launched_cleanly = True
        except Exception:
            set_webview_window(None)
            _log_startup_diagnostic("WebView2 fallback triggered:\n" + traceback.format_exc())
    else:
        _log_startup_diagnostic(
            f"Launching standalone Chromium App Mode directly "
            f"(force={os.environ.get('IMAGINE_FORCE_APP_MODE')}, dotnet={_has_dotnet_462()}, "
            f"wv_dir={wv_runtime_dir}, wv_reg={_has_webview2_registry()}).\n"
        )

    if not launched_cleanly:
        set_webview_window(None)
        if not _launch_chromium_app_mode(app_url, app_data_dir):
            import webbrowser

            webbrowser.open(app_url)
            try:
                while not server.should_exit:
                    time.sleep(0.5)
            except KeyboardInterrupt:
                pass
    server.force_exit = True
    server.should_exit = True
    os._exit(0)


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    try:
        main()
    except Exception:
        _write_crash(traceback.format_exc())
        sys.exit(1)
