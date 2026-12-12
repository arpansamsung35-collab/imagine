"""Gemini API integration (google-genai) with local highlight fallback when no key is set."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class BotCommandPlan(BaseModel):
    """Structured action plan returned by Gemini for the Imagine Bot."""

    reply: str = Field(description="Concise 1-2 sentence reply for the Bot speech bubble.")
    bot_mood: str = Field(description="One of: happy, chill, alert, turbo")
    preset: str | None = Field(default=None, description="Optional preset: gameplay, funny, chill, event, trendy, interview")
    trim_mode: str | None = Field(default=None, description="Optional trim_mode: gameplay, event, trendy, interview, deadair, full")
    trans_style: str | None = Field(
        default=None,
        description="Optional cut transition: trendymix, zoomin, hblur, pixelize, radial, whoosh, flash, crossfade, hard",
    )
    aspect: str | None = Field(default=None, description="Optional aspect: 16:9, 9:16-crop, 9:16-split, 4:5")
    sub_style: str | None = Field(default=None, description="Optional subtitle style: pop, minimal, meme")
    subs_enabled: bool | None = Field(default=None)
    bgm_preset: str | None = Field(default=None, description="Optional BGM: lofi, synth, ambient")
    rtx_voice: bool | None = Field(default=None)
    face_track_mode: str | None = Field(default=None, description="Optional: off, auto, zoom")
    speaker_focus: str | None = Field(default=None, description="Optional: auto, left, center, right")
    social_preset: str | None = Field(
        default=None,
        description="Optional social preset: original_edited, trendy_edit, event_reels, event_video, instagram_reels, instagram_feed, instagram_story, facebook_reels, facebook_feed, tiktok_916, youtube_shorts, youtube_master, x_twitter",
    )
    active_tab: str | None = Field(default=None, description="Optional tab: trim, color, audio, subs, export")
    color_preset: str | None = Field(
        default=None,
        description="Optional raw color grade preset: none, auto, log_rec709, hdr_sdr, cinema_warm, crisp_cool, punchy",
    )
    trigger_export: bool = Field(default=False)


class VideoSegmentSuggestion(BaseModel):
    """Single highlight segment detected by Gemini multimodal analysis."""

    start: float
    end: float
    label: str
    kind: str = Field(description="peak or action")


class VideoHighlightPlan(BaseModel):
    """Structured highlight list returned by Gemini after watching a proxy clip."""

    summary: str
    suggested_title: str
    segments: list[VideoSegmentSuggestion]


class CaptionPolishResult(BaseModel):
    """Cleaned gaming captions and ready-to-share social title/tags."""

    title: str
    hashtags: list[str]
    corrected_lines: list[str]


_MODELS_CACHE: dict[str, tuple[float, list[str]]] = {}

DEFAULT_GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-3-flash-preview",
]


def _make_client(api_key: str):
    """Create a google.genai Client cleanly."""
    from google import genai

    return genai.Client(api_key=api_key.strip())


def _is_chat_video_model(name: str) -> bool:
    low = name.lower()
    if "gemini" not in low:
        return False
    skip = (
        "embedding", "imagen", "-tts", "-live", "-image", "nano-banana",
        "transcribe", "genie", "veo", "aqa", "bisect", "robotics", "customtools",
    )
    return not any(tok in low for tok in skip)


def _strip_json_fences(raw_text: str) -> str:
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        lines = txt.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        txt = "\n".join(lines).strip()
    return txt


def _short_err(exc: Exception | str) -> str:
    msg = str(exc or "").strip().splitlines()[0]
    return msg[:140] if msg else "Unknown Gemini API error"


def _is_auth_error(msg: str) -> bool:
    low = msg.lower()
    return any(tok in low for tok in ("api_key_invalid", "api key not valid", "invalid api key", "unauthenticated", "401"))


def _generate_json_with_fallback(
    api_key: str,
    preferred_model: str,
    contents: Any,
    schema_cls: type[BaseModel],
    temperature: float = 0.25,
) -> tuple[dict[str, Any], str, str | None]:
    """Run Gemini structured JSON generation with schema-compatibility retry & model fallback cascade."""
    from google.genai import types

    client = _make_client(api_key)
    avail = list_supported_models(api_key)
    candidates: list[str] = []
    for m in [preferred_model, "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3-flash-preview", "gemini-2.5-flash", *avail]:
        ms = (m or "").strip()
        if ms and _is_chat_video_model(ms) and ms not in candidates:
            candidates.append(ms)

    pref = (preferred_model or "").strip() or "gemini-3.8-flash"
    last_err: Exception | None = None
    schema_hint = f"\n\nRespond ONLY with valid raw JSON matching keys: {list(schema_cls.model_fields.keys())}."

    for m in candidates[:5]:
        try:
            try:
                resp = client.models.generate_content(
                    model=m,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                        response_mime_type="application/json",
                        response_json_schema=schema_cls.model_json_schema(),
                    ),
                )
            except Exception as schema_exc:
                err_s = str(schema_exc).lower()
                if _is_auth_error(err_s):
                    raise schema_exc
                if any(k in err_s for k in ("schema", "anyof", "$defs", "invalid_argument", "400", "response_json_schema")):
                    prompt_contents = (
                        [*contents, schema_hint]
                        if isinstance(contents, list)
                        else f"{contents}{schema_hint}"
                    )
                    resp = client.models.generate_content(
                        model=m,
                        contents=prompt_contents,
                        config=types.GenerateContentConfig(
                            temperature=temperature,
                            response_mime_type="application/json",
                        ),
                    )
                else:
                    raise schema_exc

            clean_json = _strip_json_fences(getattr(resp, "text", "") or "")
            parsed = schema_cls.model_validate_json(clean_json).model_dump()
            fb = f"{pref} unavailable/limited; used {m}" if m != pref else None
            return parsed, m, fb
        except Exception as exc:
            last_err = exc
            if _is_auth_error(str(exc)):
                raise RuntimeError("Invalid Gemini API key — verify your key in AI Studio.") from exc
            continue

    raise RuntimeError(_short_err(last_err or "Gemini request failed"))


def list_supported_models(api_key: str, force: bool = False) -> list[str]:
    """Query available Gemini text/video models for the provided API key (5-min cached)."""
    key_clean = (api_key or "").strip()
    if not key_clean:
        return list(DEFAULT_GEMINI_MODELS)

    now = time.time()
    cached = _MODELS_CACHE.get(key_clean)
    if cached and not force and (now - cached[0]) < 300.0:
        return list(cached[1])

    try:
        client = _make_client(key_clean)
        found: list[str] = []
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").replace("models/", "").strip()
            actions = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            if actions and not any("generatecontent" in str(a).lower() for a in actions):
                continue
            if name and _is_chat_video_model(name) and name not in found:
                found.append(name)

        # Sort preferred fast & capable video models to the top
        priority = {name: i for i, name in enumerate([
            "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite",
            "gemini-3.1-pro-preview", "gemini-3-flash-preview",
            "gemini-4-neon", "gemini-4-hydrogen", "gemini-4-carbon",
            "gemini-2.5-flash", "gemini-2.5-pro",
        ])}
        found.sort(key=lambda n: (priority.get(n, 999), n))
        result = found[:18] if found else list(DEFAULT_GEMINI_MODELS)
        _MODELS_CACHE[key_clean] = (now, result)
        return list(result)
    except Exception:
        return list(DEFAULT_GEMINI_MODELS)


def test_gemini_connection(api_key: str, model: str = "gemini-3.8-flash") -> dict[str, Any]:
    """Verify the user's Gemini API key and model selection quickly."""
    key_clean = (api_key or "").strip()
    if not key_clean:
        return {"ok": False, "error": "No Gemini API key configured."}
    try:
        from google.genai import types

        client = _make_client(key_clean)
        avail = list_supported_models(key_clean, force=True)
        pref = (model or "").strip() or "gemini-3.8-flash"
        last_err = None
        for m in [pref, *[x for x in avail if x != pref]][:3]:
            try:
                resp = client.models.generate_content(
                    model=m,
                    contents="Reply OK",
                    config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=8),
                )
                return {
                    "ok": True,
                    "model_used": m,
                    "requested_model": pref,
                    "fallback_used": m != pref,
                    "reply": (getattr(resp, "text", "") or "OK").strip(),
                    "available_models": avail,
                }
            except Exception as exc:
                last_err = exc
                if _is_auth_error(str(exc)):
                    return {"ok": False, "error": "Invalid Gemini API key.", "available_models": avail}
        return {"ok": False, "error": _short_err(last_err or "Connection test failed"), "available_models": avail}
    except Exception as exc:
        return {"ok": False, "error": _short_err(exc)}


def _local_command_fallback(prompt: str, state_summary: dict[str, Any]) -> dict[str, Any]:
    """Deterministic local gaming-command parser when no Gemini API key is configured."""
    lower = prompt.lower().strip()
    plan: dict[str, Any] = {
        "reply": "Local RTX AI ready! Try 'funny 9:16 <10mb', 'gameplay clutch', 'interview clean', or 'suggest a title'.",
        "bot_mood": "happy",
        "trigger_export": False,
    }
    notes: list[str] = []

    if any(k in lower for k in ("trendy", "viral", "velocity", "edit", "glitch", "zoom punch", "motion blur", "tiktok edit")):
        trans = "trendymix"
        if "glitch" in lower or "pixel" in lower:
            trans = "pixelize"
        elif "zoom" in lower:
            trans = "zoomin"
        elif "blur" in lower:
            trans = "hblur"
        elif "spin" in lower or "radial" in lower:
            trans = "radial"
        plan.update({
            "preset": "trendy",
            "trim_mode": "trendy",
            "trans_style": trans,
            "bgm_preset": "synth",
            "sub_style": "pop",
            "aspect": "9:16-crop",
            "social_preset": "trendy_edit",
            "active_tab": "trim",
        })
        notes.append(f"Trendy Mode ({trans})")
    elif any(k in lower for k in ("interview", "podcast", "talking head", "speaker", "cut pause", "dead pause", "q&a")):
        plan.update({
            "preset": "interview",
            "trim_mode": "interview",
            "rtx_voice": True,
            "aspect": "original",
            "social_preset": "original_edited",
            "trans_style": "hard",
            "active_tab": "trim",
        })
        notes.append("Interview Mode (Original Aspect + Pause & Filler Cuts + Noise Suppression)")
    elif any(k in lower for k in ("event", "aftermovie", "concert", "party", "wedding", "festival", "recap", "meetup")):
        want_wide = any(k in lower for k in ("video", "wide", "landscape", "16:9", "recap", "aftermovie")) and not any(k in lower for k in ("reel", "9:16", "short", "vertical"))
        plan.update({
            "preset": "event",
            "trim_mode": "event",
            "sub_style": "minimal",
            "bgm_preset": "synth",
            "aspect": "16:9" if want_wide else "9:16-crop",
            "social_preset": "event_video" if want_wide else "event_reels",
            "active_tab": "export",
        })
        notes.append("Event Recap Video (16:9)" if want_wide else "Event Reel (9:16 Montage)")
    elif any(k in lower for k in ("funny", "meme", "laugh", "rage")):
        plan.update({"preset": "funny", "trim_mode": "deadair", "sub_style": "meme", "subs_enabled": True})
        notes.append("Funny Mic + Bold caps")
    elif any(k in lower for k in ("chill", "lofi", "calm", "montage")):
        plan.update({"preset": "chill", "trim_mode": "deadair", "bgm_preset": "lofi", "sub_style": "minimal"})
        notes.append("Chill Lo-Fi + crossfades")
    elif any(k in lower for k in ("gameplay", "sniper", "clutch", "trim", "cut", "highlight", "best")):
        plan.update({"preset": "gameplay", "trim_mode": "gameplay"})
        notes.append("Gameplay Highlight cuts")

    if any(k in lower for k in ("instagram feed", "ig feed", "4:5", "carousel")):
        plan.update({"aspect": "4:5", "social_preset": "instagram_feed", "active_tab": "export"})
        notes.append("Instagram Feed (4:5)")
    elif any(k in lower for k in ("instagram story", "ig story", "story")):
        plan.update({"aspect": "9:16-crop", "social_preset": "instagram_story", "active_tab": "export"})
        notes.append("Instagram Story (9:16)")
    elif any(k in lower for k in ("facebook reel", "fb reel")):
        plan.update({"aspect": "9:16-crop", "social_preset": "facebook_reels", "active_tab": "export"})
        notes.append("Facebook Reels (9:16)")
    elif any(k in lower for k in ("facebook", "fb")):
        plan.update({"aspect": "16:9", "social_preset": "facebook_feed", "active_tab": "export"})
        notes.append("Facebook Feed (16:9)")
    elif any(k in lower for k in ("tiktok",)):
        plan.update({"aspect": "9:16-crop", "social_preset": "tiktok_916", "active_tab": "export"})
        notes.append("TikTok (9:16)")
    elif any(k in lower for k in ("twitter", "x video", "post on x")):
        plan.update({"aspect": "16:9", "social_preset": "x_twitter", "active_tab": "export"})
        notes.append("X / Twitter (16:9)")
    elif any(k in lower for k in ("youtube short", "yt short")):
        plan.update({"aspect": "9:16-crop", "social_preset": "youtube_shorts", "active_tab": "export"})
        notes.append("YouTube Shorts (9:16)")
    elif any(k in lower for k in ("youtube", "landscape", "master", "16:9")) and "social_preset" not in plan:
        plan.update({"aspect": "16:9", "social_preset": "youtube_master", "active_tab": "export"})
        notes.append("YouTube Landscape (16:9)")
    elif any(k in lower for k in ("instagram", "reels", "ig", "9:16", "short", "vertical", "crop")) and "social_preset" not in plan:
        if any(k in lower for k in ("split", "facecam", "webcam", "cam")):
            plan.update({"aspect": "9:16-split", "social_preset": "instagram_reels"})
            notes.append("9:16 Facecam Split")
        else:
            plan.update({"aspect": "9:16-crop", "social_preset": "instagram_reels"})
            notes.append("Instagram Reels (9:16 Crop)")

    if any(k in lower for k in ("face track off", "no face track", "disable face")):
        plan.update({"face_track_mode": "off", "active_tab": "trim"})
        notes.append("Face Tracking Off")
    elif any(k in lower for k in ("follow zoom", "zoom speaker", "face zoom", "zoom track")):
        plan.update({"face_track_mode": "zoom", "active_tab": "trim"})
        notes.append("Face Follow Zoom")
    elif any(k in lower for k in ("face track", "smart crop", "track speaker")):
        plan.update({"face_track_mode": "auto", "active_tab": "trim"})
        notes.append("Smart Crop Face Tracking")

    if any(k in lower for k in ("focus left", "speaker left")):
        plan.update({"speaker_focus": "left", "active_tab": "trim"})
        notes.append("Speaker Focus Left")
    elif any(k in lower for k in ("focus right", "speaker right")):
        plan.update({"speaker_focus": "right", "active_tab": "trim"})
        notes.append("Speaker Focus Right")
    elif any(k in lower for k in ("focus center", "speaker center")):
        plan.update({"speaker_focus": "center", "active_tab": "trim"})
        notes.append("Speaker Focus Center")

    if any(k in lower for k in ("noise", "clean audio", "audio")):
        plan.update({"rtx_voice": True, "active_tab": "audio"})
        notes.append("Audio Noise Suppression")

    if any(k in lower for k in ("reset color", "raw off", "no color")):
        plan.update({"color_preset": "none", "active_tab": "color"})
        notes.append("Reset Color Grade (Raw)")
    elif any(k in lower for k in ("log", "slog", "s-log", "clog", "dlog", "rec709", "rec.709")):
        plan.update({"color_preset": "log_rec709", "active_tab": "color"})
        notes.append("Log -> Rec.709 Color Grade")
    elif any(k in lower for k in ("hdr", "hlg", "tonemap")):
        plan.update({"color_preset": "hdr_sdr", "active_tab": "color"})
        notes.append("HDR -> SDR Tonemap")
    elif any(k in lower for k in ("warm", "cinema", "cinematic", "film")):
        plan.update({"color_preset": "cinema_warm", "active_tab": "color"})
        notes.append("Warm Cinema Color Grade")
    elif any(k in lower for k in ("cool", "crisp", "teal", "icy")):
        plan.update({"color_preset": "crisp_cool", "active_tab": "color"})
        notes.append("Crisp Cool Color Grade")
    elif any(k in lower for k in ("punchy", "vibrant", "pop color")):
        plan.update({"color_preset": "punchy", "active_tab": "color"})
        notes.append("Punchy Color Grade")
    elif any(k in lower for k in ("color", "grade", "lut", "raw video", "fix dark", "exposure", "white balance")):
        plan.update({"color_preset": "auto", "active_tab": "color"})
        notes.append("Auto Raw Color Correction")

    if any(k in lower for k in ("title", "hashtag", "tag", "caption idea")):
        clip_name = Path(str(state_summary.get("clip_name") or "Clutch Clip")).stem.replace("_", " ")
        plan["reply"] = f'Title idea: "{clip_name.title()} — Insane Gaming Moment" #gaming #clips'
        return plan

    if any(k in lower for k in ("export", "render", "go now", "build video")):
        plan["trigger_export"] = True
        plan["bot_mood"] = "turbo"
        notes.append("Starting RTX export")

    if notes:
        plan["bot_mood"] = "turbo" if plan.get("trigger_export") else "happy"
        plan["reply"] = f"Local RTX applied: {' + '.join(notes)}."
    return plan


def interpret_bot_command(
    prompt: str,
    state_summary: dict[str, Any],
    api_key: str,
    model: str = "gemini-3.8-flash",
) -> dict[str, Any]:
    """Translate a natural-language user command into Imagine UI actions via Gemini."""
    if not (api_key or "").strip():
        res = _local_command_fallback(prompt, state_summary)
        res["source"] = "local"
        return res

    try:
        sys_prompt = (
            "You are Imagine Agent, a concise video editing & gaming clip assistant. "
            "Map the user's request into optional UI settings and give a helpful 1-2 sentence reply. "
            "Only set fields the user asked to change (leave others null). "
            f"Current state: {json.dumps(state_summary)}"
        )
        data, used_model, fb_note = _generate_json_with_fallback(
            api_key=api_key,
            preferred_model=model or "gemini-3.8-flash",
            contents=f"{sys_prompt}\n\nUser request: {prompt}",
            schema_cls=BotCommandPlan,
            temperature=0.2,
        )
        data["source"] = "gemini"
        data["model_used"] = used_model
        if fb_note:
            data["fallback_note"] = fb_note
        return data
    except Exception as exc:
        err_msg = _short_err(exc)
        res = _local_command_fallback(prompt, state_summary)
        res["source"] = "gemini_error"
        res["warning"] = err_msg
        res["reply"] = f"⚠ Gemini ({err_msg}) — used Local RTX fallback: {res['reply']}"
        return res


def analyze_video_highlights(
    proxy_video_path: Path,
    duration: float,
    trim_mode: str,
    api_key: str,
    model: str = "gemini-3.8-flash",
) -> dict[str, Any] | None:
    """Use Gemini multimodal Video Understanding (inline bytes <14MB or File API) to locate highlights."""
    if not (api_key or "").strip() or not proxy_video_path.is_file():
        return None

    client = _make_client(api_key)
    uploaded = None
    try:
        from google.genai import types

        if trim_mode in ("gameplay", "sniper"):
            goal = "Pick only the single best 12-35 seconds of peak clutch/kill/funny gameplay action (with 2s setup before)."
        elif trim_mode == "trendy":
            goal = "Pick 4 to 7 tight 1.2-2.2 second high-energy viral beat cuts across the clip synced to motion and peaks."
        elif trim_mode == "event":
            goal = "Pick 3 to 6 atmospheric scenic, stage, speaker, and crowd reaction moments distributed across the event."
        else:
            goal = "Keep all genuine gameplay action and funny reactions while skipping idle menus, loading, and silent walking."
        prompt = (
            f"Analyze this {duration:.1f}s video clip. {goal} "
            "Return accurate start/end timestamps within [0, duration], short 1-3 word labels, and a catchy title."
        )

        proxy_size = proxy_video_path.stat().st_size
        if proxy_size <= 14 * 1024 * 1024:
            video_part = types.Part.from_bytes(data=proxy_video_path.read_bytes(), mime_type="video/mp4")
            contents = [video_part, prompt]
        else:
            uploaded = client.files.upload(file=str(proxy_video_path), config={"mime_type": "video/mp4"})
            deadline = time.time() + 90
            while getattr(getattr(uploaded, "state", None), "name", None) == "PROCESSING" and time.time() < deadline:
                time.sleep(0.6)
                uploaded = client.files.get(name=uploaded.name)
            if getattr(getattr(uploaded, "state", None), "name", None) != "ACTIVE":
                return {"_error": "Gemini video file upload did not activate in time."}
            contents = [uploaded, prompt]

        parsed, used_model, fb_note = _generate_json_with_fallback(
            api_key=api_key,
            preferred_model=model or "gemini-3.8-flash",
            contents=contents,
            schema_cls=VideoHighlightPlan,
            temperature=0.2,
        )
        parsed["model_used"] = used_model
        if fb_note:
            parsed["fallback_note"] = fb_note
        return parsed
    except Exception as exc:
        return {"_error": _short_err(exc)}
    finally:
        if uploaded is not None:
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass


def polish_captions_and_title(
    lines: list[str],
    clip_name: str,
    api_key: str,
    model: str = "gemini-3.8-flash",
) -> dict[str, Any]:
    """Fix gaming slang in transcribed subtitles and suggest a shareable title + tags."""
    clean_fallback = {
        "title": f"{Path(clip_name).stem.replace('_', ' ').title()} | Clutch Highlight",
        "hashtags": ["#gaming", "#clips", "#highlight"],
        "corrected_lines": lines,
        "source": "local",
    }
    if not (api_key or "").strip():
        return clean_fallback

    try:
        prompt = (
            "Clean up gaming slang/callouts in these transcribed clip lines WITHOUT changing line count or merging/splitting lines. "
            "Keep each line punchy and faithful to what was said, and propose a short viral gaming title and 4 hashtags.\n"
            f"Clip filename: {clip_name}\n"
            f"Lines JSON: {json.dumps(lines)}"
        )
        parsed, used_model, _ = _generate_json_with_fallback(
            api_key=api_key,
            preferred_model=model or "gemini-3.8-flash",
            contents=prompt,
            schema_cls=CaptionPolishResult,
            temperature=0.25,
        )
        raw_lines = parsed.get("corrected_lines") or lines
        corrected = raw_lines if len(raw_lines) == len(lines) else lines
        return {
            "title": parsed.get("title") or clean_fallback["title"],
            "hashtags": parsed.get("hashtags") or clean_fallback["hashtags"],
            "corrected_lines": corrected,
            "source": "gemini",
            "model_used": used_model,
        }
    except Exception as exc:
        clean_fallback["warning"] = _short_err(exc)
        return clean_fallback


class VideoTitleOption(BaseModel):
    """Single clickable video title + hook + hashtag bundle."""

    title: str
    hook: str
    hashtags: list[str]


class VideoTitleChatResult(BaseModel):
    """Structured title brainstorming response for a game or event."""

    reply: str
    titles: list[VideoTitleOption]


def _local_title_ideas(topic: str, vibe: str, clip_name: str) -> dict[str, Any]:
    """Generate tailored catchy titles + hashtags for any mentioned game or event offline."""
    raw = (topic or "").strip()
    if not raw:
        raw = Path(clip_name or "Highlight").stem.replace("_", " ").replace("-", " ").title()
    clean = raw.strip(" ?!.")
    low = clean.lower()
    vibe_low = (vibe or "viral").strip().lower()

    is_event = any(k in low for k in (
        "event", "fest", "wedding", "sangeet", "haldi", "concert", "party", "birthday",
        "dj", "night", "crowd", "meetup", "convocation", "graduat", "trip", "aftermovie", "launch",
    ))
    game_tags = ["#gaming", "#shorts", "#clips"]
    for kw, tag in (
        ("valorant", "#valorant"), ("val ", "#valorant"), ("bgmi", "#bgmi"), ("pubg", "#pubgmobile"),
        ("cs2", "#cs2"), ("counter", "#cs2"), ("apex", "#apexlegends"), ("fortnite", "#fortnite"),
        ("minecraft", "#minecraft"), ("gta", "#gta5"), ("roblox", "#roblox"), ("cod", "#callofduty"),
        ("warzone", "#warzone"), ("fifa", "#fc25"), ("fc2", "#fc25"), ("league", "#leagueoflegends"),
        ("dota", "#dota2"), ("free fire", "#freefire"), ("overwatch", "#overwatch2"),
    ):
        if kw in low:
            game_tags = [tag, "#gaming", "#viral"]
            break

    event_tags = ["#aftermovie", "#event", "#reels"]
    if "wedding" in low or "sangeet" in low or "haldi" in low:
        event_tags = ["#weddingreels", "#celebration", "#memories"]
    elif "concert" in low or "dj" in low or "fest" in low:
        event_tags = ["#concert", "#festivalvibes", "#aftermovie"]

    tags = event_tags if is_event else game_tags
    core = clean[0].upper() + clean[1:] if clean else "Best Moments"

    if is_event or vibe_low == "cinematic":
        options = [
            {"title": f"{core} — Every Moment Hit Different", "hook": "Wait for the crowd drop", "hashtags": tags},
            {"title": f"Unfiltered {core} Recap (Wish We Never Left)", "hook": "POV: best night of the year", "hashtags": [*tags, "#recap"]},
            {"title": f"60 Seconds Inside {core}", "hook": "Beat-synced highlights", "hashtags": [*tags, "#vibes"]},
            {"title": f"The Energy at {core} Was Unreal", "hook": "Watch till the finale", "hashtags": [*tags, "#highlights"]},
        ]
    elif vibe_low == "funny":
        options = [
            {"title": f"{core} Went Wrong in 0.5 Seconds", "hook": "Nobody expected that ending", "hashtags": [*tags, "#funny"]},
            {"title": f"Zero Braincells Left: {core}", "hook": "My teammates lost it", "hashtags": [*tags, "#fail"]},
            {"title": f"Why Nobody Trusts Me in {core} Anymore", "hook": "Sound on for the mic panic", "hashtags": [*tags, "#comedy"]},
            {"title": f"{core} Peak Comedy Moment", "hook": "Pure chaos", "hashtags": [*tags, "#memes"]},
        ]
    elif vibe_low == "hype":
        options = [
            {"title": f"{core} — Pure Adrenaline From Start to Finish", "hook": "Heart rate at 180", "hashtags": [*tags, "#clutch"]},
            {"title": f"They Thought It Was Over… ({core})", "hook": "Zero hesitation play", "hashtags": [*tags, "#insane"]},
            {"title": f"How Did That Even Work?! | {core}", "hook": "Watch the last 3 seconds", "hashtags": [*tags, "#crazy"]},
            {"title": f"{core} Showcase Nobody Saw Coming", "hook": "Turn up the volume", "hashtags": [*tags, "#montage"]},
        ]
    else:  # viral
        options = [
            {"title": f"Wait Till the End — {core}", "hook": "99% of players miss this", "hashtags": [*tags, "#fyp"]},
            {"title": f"This {core} Clip Broke the Lobby", "hook": "Replay worth every second", "hashtags": [*tags, "#trending"]},
            {"title": f"POV: Everything Clicks in {core}", "hook": "Beat-synced edit", "hashtags": [*tags, "#viral"]},
            {"title": f"{core} in Under 30 Seconds (Cleanest Edit)", "hook": "Short, loud & crisp", "hashtags": [*tags, "#edits"]},
        ]

    return {
        "reply": f"Here are {len(options)} {vibe_low} title ideas for \"{core}\" — click Apply to load into captions or Copy!",
        "titles": options,
        "source": "local",
    }


def generate_video_titles(
    topic: str,
    vibe: str = "viral",
    clip_name: str = "",
    api_key: str = "",
    model: str = "gemini-3.8-flash",
) -> dict[str, Any]:
    """Generate catchy video titles and hashtags tailored to a mentioned game or event."""
    if not (api_key or "").strip():
        return _local_title_ideas(topic, vibe, clip_name)

    try:
        prompt = (
            "You are Imagine's Title & Hook Chatbot for video creators.\n"
            f"User's game or event description: {topic}\n"
            f"Requested style/vibe: {vibe}\n"
            f"Optional loaded clip filename: {clip_name}\n\n"
            "Generate 4 to 5 punchy, high-CTR YouTube Shorts / Instagram Reels / TikTok / Recap video titles "
            "(each <= 65 chars), plus a short on-screen hook and 3-4 relevant hashtags per option."
        )
        parsed, used_model, fb_note = _generate_json_with_fallback(
            api_key=api_key,
            preferred_model=model or "gemini-3.8-flash",
            contents=prompt,
            schema_cls=VideoTitleChatResult,
            temperature=0.75,
        )
        parsed["source"] = "gemini"
        parsed["model_used"] = used_model
        if fb_note:
            parsed["fallback_note"] = fb_note
        return parsed
    except Exception as exc:
        fb = _local_title_ideas(topic, vibe, clip_name)
        fb["source"] = "gemini_error"
        fb["warning"] = _short_err(exc)
        return fb
