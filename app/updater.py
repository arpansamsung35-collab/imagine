"""Check GitHub Releases and download the latest Imagine package."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from app.paths import get_app_data_dir, get_bundle_root
from app.version import APP_NAME, APP_VERSION

_USER_AGENT = f"{APP_NAME}-Updater/{APP_VERSION}"
_PREFERRED_ASSETS = ("Imagine-Setup.exe", "Imagine-Portable-Win64.zip")


def _channel() -> dict[str, str]:
    path = get_bundle_root() / "app" / "update_channel.json"
    if not path.is_file():
        path = Path(__file__).resolve().parent / "update_channel.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    return {
        "owner": str(data.get("owner") or "").strip(),
        "repo": str(data.get("repo") or "imagine").strip() or "imagine",
    }


def _version_tuple(value: str) -> tuple[int, ...]:
    parts = [int(p) for p in re.findall(r"\d+", value or "")]
    return tuple(parts or [0])


def _is_newer(remote: str, local: str) -> bool:
    remote_parts = _version_tuple(remote)
    local_parts = _version_tuple(local)
    width = max(len(remote_parts), len(local_parts))
    remote_parts += (0,) * (width - len(remote_parts))
    local_parts += (0,) * (width - len(local_parts))
    return remote_parts > local_parts


def _github_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": _USER_AGENT,
        },
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_for_update() -> dict[str, Any]:
    channel = _channel()
    result: dict[str, Any] = {
        "current_version": APP_VERSION,
        "update_available": False,
        "latest_version": APP_VERSION,
        "release_url": "",
        "notes": "",
        "asset_name": "",
        "asset_url": "",
        "message": "",
    }
    if not channel["owner"]:
        result["message"] = "Update channel is not configured yet."
        return result

    url = f"https://api.github.com/repos/{channel['owner']}/{channel['repo']}/releases/latest"
    try:
        release = _github_json(url)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            result["message"] = "No published release is available yet."
            return result
        result["message"] = f"Could not check GitHub for updates ({exc.code})."
        return result
    except Exception as exc:
        result["message"] = f"Could not check GitHub for updates: {exc}"
        return result

    tag = str(release.get("tag_name") or release.get("name") or "").strip()
    result["latest_version"] = tag.lstrip("vV") or APP_VERSION
    result["release_url"] = str(release.get("html_url") or "")
    result["notes"] = str(release.get("body") or "").strip()
    assets = release.get("assets") or []
    chosen = None
    for wanted in _PREFERRED_ASSETS:
        chosen = next((a for a in assets if str(a.get("name") or "") == wanted), None)
        if chosen:
            break
    if chosen is None and assets:
        chosen = assets[0]
    if chosen:
        result["asset_name"] = str(chosen.get("name") or "")
        result["asset_url"] = str(chosen.get("browser_download_url") or "")

    if _is_newer(result["latest_version"], APP_VERSION):
        result["update_available"] = True
        result["message"] = f"Imagine {result['latest_version']} is available."
    else:
        result["message"] = f"Imagine {APP_VERSION} is up to date."
    return result


def download_update() -> dict[str, Any]:
    info = check_for_update()
    if not info.get("update_available"):
        return info
    asset_url = str(info.get("asset_url") or "")
    asset_name = str(info.get("asset_name") or "Imagine-update.bin")
    if not asset_url:
        info["message"] = "The latest release has no downloadable package."
        return info

    dest_dir = Path.home() / "Downloads" / "Imagine Updates"
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        dest_dir = get_app_data_dir() / "updates"
        dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / asset_name

    req = urllib.request.Request(asset_url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)

    try:
        os.startfile(str(dest_dir))
    except Exception:
        pass
    info["downloaded_path"] = str(dest)
    info["message"] = f"Downloaded {asset_name}. Close Imagine, then run the new package."
    return info
