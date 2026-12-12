$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$DistApp = Join-Path $Root 'dist\Imagine'
if (-not (Test-Path (Join-Path $DistApp 'Imagine.exe'))) {
    throw "Missing $DistApp\Imagine.exe — run build_exe.ps1 first."
}

$PortableZip = Join-Path $Root 'dist\Imagine-Portable-Win64.zip'
$SetupExe    = Join-Path $Root 'dist\Imagine-Setup.exe'
$IconFile    = Join-Path $Root 'assets\Imagine.ico'
$SetupCs     = Join-Path $Root 'installer\ImagineSetup.cs'
$WebView2Exe = Join-Path $Root 'installer\MicrosoftEdgeWebview2Setup.exe'
$Csc         = 'C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe'

New-Item -ItemType Directory -Force -Path (Join-Path $Root 'build') | Out-Null

# 1. Create clean Portable ZIP with top-level Imagine\ folder inside
if (Test-Path $PortableZip) { Remove-Item -Force $PortableZip }
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
Write-Host "Creating portable zip: $PortableZip ..."

$zipStream = [System.IO.File]::Open($PortableZip, [System.IO.FileMode]::Create)
try {
    $archive = New-Object System.IO.Compression.ZipArchive($zipStream, [System.IO.Compression.ZipArchiveMode]::Create, $false)
    try {
        $baseLen = $DistApp.Length
        $files = Get-ChildItem -Path $DistApp -Recurse -File
        foreach ($f in $files) {
            $rel = $f.FullName.Substring($baseLen).TrimStart('\')
            $entryName = ('Imagine\' + $rel).Replace('\', '/')
            $entry = $archive.CreateEntry($entryName, [System.IO.Compression.CompressionLevel]::Optimal)
            $entryStream = $entry.Open()
            try {
                $inFs = [System.IO.File]::OpenRead($f.FullName)
                try { $inFs.CopyTo($entryStream, 131072) }
                finally { $inFs.Dispose() }
            }
            finally { $entryStream.Dispose() }
        }
        $readmeText = @"
Imagine — Portable Win64 Quick Notes
====================================

1. If Windows SmartScreen ("Windows protected your PC") appears:
   - Option A (Recommended): BEFORE extracting Imagine-Portable-Win64.zip,
     right-click the ZIP -> Properties -> check "Unblock" -> OK.
   - Option B: Click "More info" -> "Run anyway".
   (Unsigned indie builds trigger Windows SmartScreen until code-signed.)

2. Included Prerequisites:
   - Portable FFmpeg & FFprobe (Imagine\bin\ffmpeg.exe, ffprobe.exe)
   - VC++ Runtime DLLs & OpenCV / Whisper AI libs (Imagine\_internal\)
   - Microsoft Edge WebView2 Bootstrapper (Imagine\bin\MicrosoftEdgeWebview2Setup.exe)

3. Launch Imagine\Imagine.exe:
   - Uses WebView2 automatically if present, or opens in a standalone frameless
     Edge/Chrome window cleanly (no extra dialogs).
"@
        $readmeEntry = $archive.CreateEntry('README_FIRST.txt', [System.IO.Compression.CompressionLevel]::Optimal)
        $rStream = $readmeEntry.Open()
        try {
            $bytes = [System.Text.Encoding]::UTF8.GetBytes($readmeText)
            $rStream.Write($bytes, 0, $bytes.Length)
        }
        finally { $rStream.Dispose() }
    }
    finally { $archive.Dispose() }
}
finally { $zipStream.Dispose() }

# 2. Compile self-contained .NET x64 Setup EXE with standard PE resource embedding (no raw EOF overlay)
Write-Host "Compiling clean PE-resource Imagine-Setup.exe..."
if (Test-Path $SetupExe) { Remove-Item -Force $SetupExe }
$cscArgs = @(
    '/nologo',
    '/optimize+',
    '/platform:x64',
    '/target:winexe',
    "/win32icon:$IconFile",
    "/resource:$PortableZip,ImaginePayload.zip",
    '/r:System.dll',
    '/r:System.Core.dll',
    '/r:System.Drawing.dll',
    '/r:System.Windows.Forms.dll',
    '/r:System.IO.Compression.dll',
    '/r:System.IO.Compression.FileSystem.dll',
    "/out:$SetupExe",
    $SetupCs
)
if (Test-Path $WebView2Exe) {
    $cscArgs += "/resource:$WebView2Exe,MicrosoftEdgeWebview2Setup.exe"
}
& $Csc @cscArgs
if ($LASTEXITCODE -ne 0) { throw "csc.exe failed with exit code $LASTEXITCODE" }

$zipMb = [math]::Round(((Get-Item $PortableZip).Length / 1MB), 1)
$exeMb = [math]::Round(((Get-Item $SetupExe).Length / 1MB), 1)
Write-Host "PACKAGED_PORTABLE_ZIP: $PortableZip ($zipMb MB)"
Write-Host "PACKAGED_SETUP_EXE:    $SetupExe ($exeMb MB)"
