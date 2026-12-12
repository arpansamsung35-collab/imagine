# Imagine — AI Video Auto-Editor & Studio

Current release: **[1.1.0](https://github.com/arpansamsung35-collab/imagine/releases/tag/v1.1.0)**

Download [Imagine-Setup.exe](https://github.com/arpansamsung35-collab/imagine/releases/download/v1.1.0/Imagine-Setup.exe) for a normal install, or [Imagine-Portable-Win64.zip](https://github.com/arpansamsung35-collab/imagine/releases/download/v1.1.0/Imagine-Portable-Win64.zip) for a portable copy. Existing copies can use Help > Check for Updates.

## What's new in 1.1.0

- **Auto-rotate on import:** Sideways phone footage is turned upright in preview and export. The program monitor follows the clip aspect after that rotation, so a portrait clip opens as `9:16`.
- **Original preview:** The Original monitor shows the full upright picture, matching the Edited preview.
- **Import without auto-edit:** Feed Clip can bring videos in as full clips. **Auto Edit** on the preview runs the cut analysis when you want it.
- **Several clips at once:** Feed Clip can select more than one video. A popup asks whether to disable the pre-export trim, set the trim to auto, or trim each clip by hand.
- **Timeline tracks:** Video clips sit on separate tracks (`V1`, `V2`, `V3`, and more with **+**). Each clip moves on its own, and gaps stay where you leave them.
- **Snap, razor, and layer color:** Snap sticks clip edges to other edges and the playhead. The razor is a floating blade that cuts the timeline. Each video track has its own color, and clips show a filmstrip preview.
- **Export page:** Destination, format, bitrate, filename, range, and scaling are the settings that get encoded. Progress stays on the Export page. Clicking YouTube, Reels, TikTok, or X reframes the export preview.

## Original Vision
Imagine is designed as a fast, commercial-grade **Windows desktop AI video auto-editor and exporter** for gameplay highlights, event recaps, interviews, and social clips—without requiring server hosting or paid subscriptions:

- **Zero-Friction Editing:** Drop raw footage, select only the source range you want, pick an editing style, preview your actual edited timeline live inside the studio, and export crisp compressed renders cleanly for one or multiple social formats.
- **Hybrid Local + Optional Cloud AI:** Combine fast local GPU/CPU audio-motion analysis, OpenCV speaker tracking, and CUDA/CPU Whisper transcription with an optional user-supplied free Google Gemini API key for multimodal highlight brain, slang subtitle polish, and title generation.
- **Responsive Across Hardware Tiers:** Support NVIDIA (`NVENC` / `AV1` / `CUDA`), AMD (`AMF`), Intel (`QSV`), and multi-threaded CPU fallbacks with **Fast Proxy Mode** so both high-end RTX rigs and low-end PCs stay smooth.
- **Clean Distribution:** Ship as a standalone Windows app (`Imagine.exe`), single-file `.NET` installer (`Imagine-Setup.exe` with bundled FFmpeg/FFprobe and Edge WebView2 bootstrapper), and portable Win64 ZIP.

---

## What Is Implemented

### 1. Boot, Desktop Shell & Startup Defaults ([`main.py`](file:///C:/Users/LGN/.gemini/antigravity/scratch/imagine/main.py), [`ui/index.html`](file:///C:/Users/LGN/.gemini/antigravity/scratch/imagine/ui/index.html))
- **Interactive 3D Bootscreen:** Spline 3D scene with hardware/GPU probe (`RTX` / `AMD` / `Intel` / `CPU`), internet verification gate, and smooth transition into the Studio.
- **Desktop Window Modes:** Runs via native `pywebview` WebView2 with clean standalone frameless Edge/Chrome/Brave `--app` fallback (`1360×765` minimum/default, scales edge-to-edge in fullscreen `1920×1080`+).
- **Clean Startup Defaults:**
  - **Fast Proxy Mode (`Fast: ON`):** Active by default (`640p` / `24fps` fast preview proxies; toggleable anytime in the top header to `HQ: Std`).
  - **Background Noise Suppression:** **Off** by default (`noiseMode: 'off'`).
  - **Subtle Background Music (BGM):** **Off** by default (`#chkBgm` unchecked; `A2` shows `BGM Off (Muted)`).
  - **Monitor & Face Tracking:** **Original** source monitor and **Face Tracking: Off** on startup; 3D AI Bot drawer collapsed at startup.

### 2. Smart Import, Auto-Trim Presets & Velocity Engine ([`app/analyzer.py`](file:///C:/Users/LGN/.gemini/antigravity/scratch/imagine/app/analyzer.py), [`app/exporter.py`](file:///C:/Users/LGN/.gemini/antigravity/scratch/imagine/app/exporter.py))
- **Import:** Feed Clip can select one or more videos. Clips can be imported as the full range, without running auto-edit. The pre-trim window is still available when you want a start and end before import. Sideways clips are rotated upright on import.
- **Auto Edit:** The preview has an **Auto Edit** button. Preset changes and Re-scan still reanalyze the clip.
- **Unified Left Drawer (`Edit Preset` + `Effects & FX`):**
  - **8 Edit Presets:** `Gameplay`, `Funny`, `Chill`, `Event`, `Trendy`, `Interview`, **`Velocity Edit`**, and **`Uncut`**.
  - **32 Real Effects, Overlays & LUT Cards:** Searchable and filterable (`All (32)`, `Overlays`, `Filters`, `FX`, `LUT`) with live preview stage overlays (`Letterbox`, `Vignette`, `90's Cam`, `Light Leak`, `Scanlines`, `Lower Third`).
  - **Media Bin:** Video-only project clip bin with cached thumbnails (`GET /api/clip-thumb`) and multi-clip switching.
- **Velocity Edit / Time-Remapping:**
  - Automatic `velocity` trim mode detects high-salience audio/motion peaks and slices clips into **Rush (`1.75×`) → Impact Peak (`0.58×`) → Snap Exit (`1.45×`)** with dynamic cut transitions (`zoomin`, `flash`, `whoosh`).
  - **`Trim` Tab Velocity Controls:** Switch global speed curves (`Normal`, `Beat Ramp`, `Turbo 1.6×`, `Slow-Mo`) or set per-cut playback speed (`0.5×` – `2.0×`) for any selected `V1` segment.
  - **FFmpeg Remapping Engine:** `_encode_one_segment()` applies frame-accurate `setpts` video remapping and pitch-preserving chained `atempo` audio filters across both **Edited Preview** and **Export**.
- **Interview & Talking Mode:** Keeps continuous speech, cuts dead pauses on the A1 audio profile + optional Whisper `"uh / um"` filler detection, and supports per-cut or global **Face Tracking** (`Off`, `Smart Crop`, `Follow Zoom`, `Auto / Left / Center / Right`).

### 3. Live Monitor & 6-Track Studio Timeline ([`ui/index.html`](file:///C:/Users/LGN/.gemini/antigravity/scratch/imagine/ui/index.html))
- **Monitor Transport:** Switch between **Edited** (rendered server sequence preview) and **Original**, rotate (`90°`), flip canvas ratio/resolution (`16:9`, `9:16 Crop`, `4:5`, `Cam 9:16`, `Orig` at `720p`–`4K`), toggle `Before/After` wipe and `Safe Margins (93/80)`, mark In/Out (`{` / `}`), step frames, loop, mute, capture PNG frame snapshot, and view animated **Play / Pause** controls + live equalizer indicator. After import, the monitor aspect follows the clip. Original shows the full upright picture.
- **Timeline:**
  - Video tracks start at `V1`–`V3`. **+** adds another video track. Clips move independently, including across tracks. Same-track clips can leave a gap. A higher track is the picture where clips overlap.
  - `A1` follows the video. `A2` is the background music track. Caption cues stay on the caption lane.
  - Each video track has its own color. Clip blocks show a filmstrip preview.
  - **6 Working Rail Tools:**
    - **Select & Trim (`V`):** Select a clip, tune speed/speaker focus, and drag its edges.
    - **Razor Split (`C`):** A floating blade follows the pointer. Click to cut the clip under it. Shift cuts every unlocked clip at that time.
    - **Keep / Skip Cut (`X`):** One-click toggle to include/exclude any segment block.
    - **Hand Pan (`H`):** Click-and-drag horizontal scrolling when zoomed in (`100%`–`800%`).
    - **Caption Cue (`T`):** Drop a manual caption cue at any timeline position and open Subtitles Studio.
    - **AI Beat-Sync (`AI`):** Apply rhythmic cut transitions across kept cuts.
  - **Full History & Sequence Controls:** Undo/Redo (`Ctrl+Z` / `Ctrl+Y`), Snap (`S`), Track Lock/Eye/Mute, Markers (`M`), Sequence Settings, and bottom zoom scroller bar.

### 4. Color Correction, Audio & Subtitles ([`app/color_engine.py`](file:///C:/Users/LGN/.gemini/antigravity/scratch/imagine/app/color_engine.py), [`app/audio_engine.py`](file:///C:/Users/LGN/.gemini/antigravity/scratch/imagine/app/audio_engine.py), [`app/subtitles.py`](file:///C:/Users/LGN/.gemini/antigravity/scratch/imagine/app/subtitles.py))
- **Raw & Log Color Studio:** Detects `10-bit Log / HLG / HDR / Camera Raw` metadata, offers `Auto Fix`, `Log → 709`, `HDR → SDR`, interactive **3-Way Color Wheels & RGB Parade Scope**, Vignette/Look Blend sliders, and custom `.cube` LUT support.
- **Audio Engine:** Optional 4-tier noise suppression (`Off`, `Standard`, `Aggressive`, `Neural`), built-in synthesized BGM loops (`Lo-Fi Chill`, `Soft Synth`, `Clean Pad`), custom track import, free online Openverse BGM search (`app/bgm_library.py`), dialogue-aware **Auto-Duck**, and `A2` offset scrubbing.
- **Multilingual Editable Subtitles:** Faster-Whisper transcription (CUDA/CPU), optional profanity bleeping, optional Gemini slang polish, customizable text style/color/Y-position, live cue editing, manual `+ Add Cue`, and `.srt` + `.ass` export.

### 5. Gemini AI Bot & Title Generator ([`app/gemini_client.py`](file:///C:/Users/LGN/.gemini/antigravity/scratch/imagine/app/gemini_client.py))
- Expandable **3D AI Bot Assistant** drawer (`Local` mode by default or `Gemini` when user adds their free AI Studio key).
- Understands plain-English editing commands plus a dedicated **Title & Hashtag Chatbot** tailored to your game or event.

### 6. Compare Window & Multi-Format Hardware Export ([`app/server.py`](file:///C:/Users/LGN/.gemini/antigravity/scratch/imagine/app/server.py), [`app/exporter.py`](file:///C:/Users/LGN/.gemini/antigravity/scratch/imagine/app/exporter.py))
- **Compare Before Export:** Side-by-side or interactive wipe comparison of **Original** vs **Edited Preview**.
- **3-Column Export Workspace:** Exports the destinations and settings on that page: Media File, YouTube, Reels, TikTok, and X, plus format, bitrate, filename, range, and fit or fill scaling. Progress is shown on the Export page. The export preview reframes when a social destination is selected. Compare, Play Preview, and Open Folder work from that page.

---

## Quick Usage & Shortcuts
1. Launch **`Imagine.exe`** (wait for hardware check → click **Enter Imagine**).
2. Click **`+ Feed Clip`** (or drag & drop a video). Import the clip as-is, or pick a **Start / End** range. Several files can be selected at once.
3. Click **Auto Edit** on the preview when you want the cut analysis, then pick an **Edit Preset** (e.g. `Gameplay`, `Interview`, `Velocity Edit`) and optional **Effects & FX** card on the left.
4. Click **Edited** above the video stage (or move and trim clips on the timeline), then compare via **Compare** and open the **Export** workspace. The Export page settings are what get encoded.

| Shortcut | Action |
|---|---|
| `Space` | Play / Pause monitor & timeline |
| `V` / `C` / `X` / `H` / `T` | Select / Razor Split / Keep-Skip / Hand Pan / Caption Cue |
| `Ctrl+K` / `+M` | Split at playhead / Add marker |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo timeline & FX edits |
| `I` / `O` | Set In / Out points (Pre-Trim & Monitor) |
