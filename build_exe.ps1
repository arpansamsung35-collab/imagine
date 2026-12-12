$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$PyInstaller = Join-Path $Root '.venv\Scripts\pyinstaller.exe'
$Python = Join-Path $Root '.venv\Scripts\python.exe'

# Ensure icon and built-in audio exist before packaging
& $Python -c "from app.bgm_assets import ensure_built_in_audio; from app.paths import ensure_app_icon; ensure_built_in_audio(); ensure_app_icon()"

& $PyInstaller `
  --noconfirm `
  --clean `
  --noupx `
  --onedir `
  --windowed `
  --name Imagine `
  --icon (Join-Path $Root 'assets\Imagine.ico') `
  --version-file (Join-Path $Root 'installer\version_info.txt') `
  --add-data 'ui;ui' `
  --add-data 'assets;assets' `
  --add-data 'bin;bin' `
  --add-data 'app\update_channel.json;app' `
  --collect-data faster_whisper `
  --collect-data librosa `
  --collect-data mediapipe `
  --collect-data scenedetect `
  --collect-binaries ctranslate2 `
  --collect-binaries llvmlite `
  --collect-submodules librosa `
  --collect-submodules mediapipe `
  --collect-submodules scenedetect `
  --collect-submodules numba `
  --collect-all webview `
  --collect-all pythonnet `
  --collect-all clr_loader `
  --collect-binaries soundfile `
  --collect-binaries cv2 `
  --collect-data certifi `
  --collect-submodules google.genai `
  --hidden-import tkinter `
  --hidden-import tkinter.filedialog `
  --hidden-import uvicorn.logging `
  --hidden-import uvicorn.loops `
  --hidden-import uvicorn.loops.auto `
  --hidden-import uvicorn.protocols `
  --hidden-import uvicorn.protocols.http `
  --hidden-import uvicorn.protocols.http.auto `
  --hidden-import uvicorn.protocols.websockets `
  --hidden-import uvicorn.protocols.websockets.auto `
  --hidden-import uvicorn.lifespan `
  --hidden-import uvicorn.lifespan.on `
  main.py

Write-Host "BUILD_COMPLETE: $(Join-Path $Root 'dist\Imagine\Imagine.exe')"
