# Imagine — AI Video Auto-Editor & Studio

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
- **Pre-Trim Import Gate:** Select video start/end points before processing long footage, with a live import progress bar.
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
- **Monitor Transport:** Switch between **Edited** (rendered server sequence preview) and **Original**, rotate (`90°`), flip canvas ratio/resolution (`16:9`, `9:16 Crop`, `4:5`, `Cam 9:16`, `Orig` at `720p`–`4K`), toggle `Before/After` wipe and `Safe Margins (93/80)`, mark In/Out (`{` / `}`), step frames, loop, mute, capture PNG frame snapshot, and view animated **Play / Pause** controls + live equalizer indicator.
- **6-Track Timeline (`V3`–`A3`):**
  - `V3` (Captions), `V2` (Active Effect bar), `V1` (Cut blocks with trim handles, speed badges & clickable `+` transition junctions across 25 transition styles), `A1` (mirrored audio waveform), `A2` (draggable BGM offset block), and `A3` (SFX risers).
  - **6 Working Rail Tools:**
    - **Select & Trim (`V`):** Select cuts, tune speed/speaker focus, and drag `V1` edges.
    - **Razor Split (`C`):** Hover blade guide over `V1` and click anywhere inside a segment to split it.
    - **Keep / Skip Cut (`X`):** One-click toggle to include/exclude any segment block.
    - **Hand Pan (`H`):** Click-and-drag horizontal scrolling when zoomed in (`100%`–`800%`).
    - **Caption Cue (`T`):** Drop a manual caption cue at any timeline position and open Subtitles Studio.
    - **AI Beat-Sync (`AI`):** Apply rhythmic cut transitions across kept cuts.
  - **Full History & Sequence Controls:** Undo/Redo (`Ctrl+Z` / `Ctrl+Y`), Snap, Track Lock/Eye/Mute/Solo, Markers (`M`), Sequence Settings, and bottom zoom scroller bar.

### 4. Color Correction, Audio & Subtitles ([`app/color_engine.py`](file:///C:/Users/LGN/.gemini/antigravity/scratch/imagine/app/color_engine.py), [`app/audio_engine.py`](file:///C:/Users/LGN/.gemini/antigravity/scratch/imagine/app/audio_engine.py), [`app/subtitles.py`](file:///C:/Users/LGN/.gemini/antigravity/scratch/imagine/app/subtitles.py))
- **Raw & Log Color Studio:** Detects `10-bit Log / HLG / HDR / Camera Raw` metadata, offers `Auto Fix`, `Log → 709`, `HDR → SDR`, interactive **3-Way Color Wheels & RGB Parade Scope**, Vignette/Look Blend sliders, and custom `.cube` LUT support.
- **Audio Engine:** Optional 4-tier noise suppression (`Off`, `Standard`, `Aggressive`, `Neural`), built-in synthesized BGM loops (`Lo-Fi Chill`, `Soft Synth`, `Clean Pad`), custom track import, free online Openverse BGM search (`app/bgm_library.py`), dialogue-aware **Auto-Duck**, and `A2` offset scrubbing.
- **Multilingual Editable Subtitles:** Faster-Whisper transcription (CUDA/CPU), optional profanity bleeping, optional Gemini slang polish, customizable text style/color/Y-position, live cue editing, manual `+ Add Cue`, and `.srt` + `.ass` export.

### 5. Gemini AI Bot & Title Generator ([`app/gemini_client.py`](file:///C:/Users/LGN/.gemini/antigravity/scratch/imagine/app/gemini_client.py))
- Expandable **3D AI Bot Assistant** drawer (`Local` mode by default or `Gemini` when user adds their free AI Studio key).
- Understands plain-English editing commands plus a dedicated **Title & Hashtag Chatbot** tailored to your game or event.

### 6. Compare Window & Multi-Format Hardware Export ([`app/server.py`](file:///C:/Users/LGN/.gemini/antigravity/scratch/imagine/app/server.py), [`app/exporter.py`](file:///C:/Users/LGN/.gemini/antigravity/scratch/imagine/app/exporter.py))
- **Compare Before Export:** Side-by-side or interactive wipe comparison of **Original** vs **Edited Preview**.
- **3-Column Export Workspace:** Exports **only** what you select (custom output folder picker, social/master presets, optional raw/compressed codecs, `RTX CAS` / `Upscale` / `60fps` polish options).

---

## Quick Usage & Shortcuts
1. Launch **`Imagine.exe`** (wait for hardware check → click **Enter Imagine**).
2. Click **`+ Feed Clip`** (or drag & drop a video) → pick your **Start / End** range → **Import Selected Range**.
3. Pick an **Edit Preset** (e.g. `Gameplay`, `Interview`, `Velocity Edit`) and optional **Effects & FX** card on the left.
4. Click **Edited** above the video stage (or tweak tools/transitions on the bottom timeline), then compare via **Compare** and click **Export** (or open the **Export** workspace).

| Shortcut | Action |
|---|---|
| `Space` | Play / Pause monitor & timeline |
| `V` / `C` / `X` / `H` / `T` | Select / Razor Split / Keep-Skip / Hand Pan / Caption Cue |
| `Ctrl+K` / `+M` | Split at playhead / Add marker |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo timeline & FX edits |
| `I` / `O` | Set In / Out points (Pre-Trim & Monitor) |

---

## Development & Build Commands
All build and packaging scripts live in the project root:
- **Run Dev Server Preview:** `powershell -ExecutionPolicy Bypass -File .\preview_server.ps1`
- **Build Standalone Folder (`dist\Imagine\Imagine.exe`):** `powershell -ExecutionPolicy Bypass -File .\build_exe.ps1`
- **Package Installer & Portable ZIP (`dist\Imagine-Setup.exe`, `dist\Imagine-Portable-Win64.zip`):** `powershell -ExecutionPolicy Bypass -File .\build_share_packages.ps1`
- **Publish a GitHub release people can download from the app:** bump `APP_VERSION` in `app\version.py`, then run `powershell -ExecutionPolicy Bypass -File .\publish_release.ps1`
