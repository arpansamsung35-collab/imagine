# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files
from PyInstaller.utils.hooks import collect_dynamic_libs
from PyInstaller.utils.hooks import collect_submodules
from PyInstaller.utils.hooks import collect_all

datas = [('ui', 'ui'), ('assets', 'assets'), ('bin', 'bin'), ('app/update_channel.json', 'app')]
binaries = []
hiddenimports = ['tkinter', 'tkinter.filedialog', 'uvicorn.logging', 'uvicorn.loops', 'uvicorn.loops.auto', 'uvicorn.protocols', 'uvicorn.protocols.http', 'uvicorn.protocols.http.auto', 'uvicorn.protocols.websockets', 'uvicorn.protocols.websockets.auto', 'uvicorn.lifespan', 'uvicorn.lifespan.on']
datas += collect_data_files('faster_whisper')
datas += collect_data_files('certifi')
datas += collect_data_files('librosa')
datas += collect_data_files('mediapipe')
datas += collect_data_files('scenedetect')
binaries += collect_dynamic_libs('ctranslate2')
binaries += collect_dynamic_libs('soundfile')
binaries += collect_dynamic_libs('cv2')
binaries += collect_dynamic_libs('llvmlite')
hiddenimports += collect_submodules('google.genai')
hiddenimports += collect_submodules('librosa')
hiddenimports += collect_submodules('mediapipe')
hiddenimports += collect_submodules('scenedetect')
hiddenimports += collect_submodules('numba')
tmp_ret = collect_all('webview')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('pythonnet')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('clr_loader')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='Imagine',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    version='C:/Users/LGN/.gemini/antigravity/scratch/imagine/installer/version_info.txt',
    icon=['C:/Users/LGN/.gemini/antigravity/scratch/imagine/assets/Imagine.ico'],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='Imagine',
)
