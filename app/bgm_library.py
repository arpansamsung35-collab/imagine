"""Free online royalty-free BGM search and local caching via Openverse (zero API key)."""

from __future__ import annotations

import hashlib
import html
import ipaddress
import json
import re
import socket
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from app.paths import get_work_dir

OPENVERSE_AUDIO_API = "https://api.openverse.org/v1/audio/"

MOOD_QUERIES = {
    "event": "party electronic",
    "lofi": "lofi",
    "synth": "synthwave",
    "cinematic": "cinematic",
    "ambient": "ambient",
}


def _validate_public_https_url(url: str) -> str:
    """Ensure URL is strict public HTTPS so local files or LAN endpoints cannot be accessed."""
    parsed = urllib.parse.urlparse((url or "").strip())
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("Only public HTTPS audio URLs are permitted.")
    host = parsed.hostname or ""
    if not host or host in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Invalid audio host.")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local:
            raise ValueError("Private IP audio hosts are not allowed.")
    except ValueError:
        # Hostname rather than literal IP; verify DNS does not resolve to private ranges
        try:
            infos = socket.getaddrinfo(host, None)
            for info in infos:
                addr = info[4][0]
                ip = ipaddress.ip_address(addr)
                if ip.is_private or ip.is_loopback or ip.is_link_local:
                    raise ValueError("Resolved audio host points to private address.")
        except ValueError:
            raise
        except Exception:
            pass
    return url.strip()


def search_online_bgm(
    query: str = "",
    mood: str = "event",
    commercial_only: bool = False,
    page: int = 1,
    page_size: int = 12,
) -> dict[str, Any]:
    """Query Openverse Audio API for royalty-free music tracks without requiring an API key."""
    q_clean = (query or "").strip() or MOOD_QUERIES.get(mood, "electronic music")
    params: dict[str, str] = {
        "q": q_clean,
        "page": str(max(1, int(page))),
        "page_size": str(max(4, min(20, int(page_size)))),
    }
    if commercial_only:
        # CC0, Public Domain Mark, CC-BY, CC-BY-SA permit commercial & monetized creator uploads
        params["license"] = "cc0,pdm,by,by-sa"
    else:
        params["category"] = "music"

    req_url = f"{OPENVERSE_AUDIO_API}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(
        req_url,
        headers={"User-Agent": "Imagine-Desktop-Editor/1.0 (+https://openverse.org)"},
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    tracks: list[dict[str, Any]] = []
    for item in payload.get("results") or []:
        audio_url = str(item.get("url") or "").strip()
        if not audio_url.startswith("https://"):
            continue
        dur_ms = int(item.get("duration") or 0)
        # Skip tiny 1-second sound effects when searching for background music
        if dur_ms and dur_ms < 8000 and item.get("category") != "music":
            continue
        title = html.unescape(str(item.get("title") or "Untitled Track")).strip()
        creator = html.unescape(str(item.get("creator") or "Unknown Artist")).strip()
        lic = str(item.get("license") or "cc").upper()
        tracks.append({
            "id": str(item.get("id") or hashlib.sha1(audio_url.encode("utf-8")).hexdigest()[:12]),
            "title": title[:72],
            "creator": creator[:48],
            "license": lic,
            "license_url": item.get("license_url") or "",
            "source": str(item.get("source") or item.get("provider") or "openverse").title(),
            "duration_sec": round(dur_ms / 1000.0, 1) if dur_ms else 0,
            "url": audio_url,
            "filetype": str(item.get("filetype") or "mp3"),
            "commercial_ok": str(item.get("license") or "").lower() in {"cc0", "pdm", "by", "by-sa"},
        })

    # If strict commercial filter had zero hits or multi-word search was too narrow, broaden cleanly
    if not tracks and commercial_only:
        return search_online_bgm(query=q_clean, mood=mood, commercial_only=False, page=page, page_size=page_size)
    if not tracks and " " in q_clean:
        return search_online_bgm(query=q_clean.split()[0], mood=mood, commercial_only=commercial_only, page=page, page_size=page_size)

    return {
        "query": q_clean,
        "result_count": int(payload.get("result_count") or len(tracks)),
        "tracks": tracks,
    }


def cache_online_bgm(url: str, title: str, track_id: str = "") -> dict[str, Any]:
    """Download and cache an online BGM track locally so preview and FFmpeg mixing stay instantaneous."""
    safe_url = _validate_public_https_url(url)
    bgm_cache = get_work_dir() / "online_bgm"
    bgm_cache.mkdir(parents=True, exist_ok=True)

    url_hash = hashlib.sha1(safe_url.encode("utf-8")).hexdigest()[:10]
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", (title or "bgm_track").strip()).strip("_")[:40] or "bgm_track"

    parsed_path = urllib.parse.urlparse(safe_url).path.lower()
    ext = ".wav" if parsed_path.endswith(".wav") else (".ogg" if parsed_path.endswith(".ogg") else ".mp3")
    dest = bgm_cache / f"{slug}_{url_hash}{ext}"

    if not dest.is_file() or dest.stat().st_size < 4096:
        req = urllib.request.Request(
            safe_url,
            headers={"User-Agent": "Imagine-Desktop-Editor/1.0"},
        )
        with urllib.request.urlopen(req, timeout=25.0) as resp:
            tmp = dest.with_suffix(".part")
            total = 0
            max_bytes = 40 * 1024 * 1024  # 40 MB safety cap per track
            with open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError("Selected track exceeds 40 MB limit.")
                    f.write(chunk)
            tmp.replace(dest)

    clean_name = html.unescape(title or dest.stem).strip()
    return {
        "path": str(dest),
        "name": f"{clean_name}{ext}",
        "size_mb": round(dest.stat().st_size / (1024 * 1024), 2),
    }
