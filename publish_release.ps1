$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Version = & .\.venv\Scripts\python.exe -c "from app.version import APP_VERSION; print(APP_VERSION)"
if (-not $Version) { throw "Could not read APP_VERSION from app\version.py" }

$Tag = "v$Version"
$Setup = Join-Path $Root 'dist\Imagine-Setup.exe'
$Portable = Join-Path $Root 'dist\Imagine-Portable-Win64.zip'

powershell -ExecutionPolicy Bypass -File .\build_exe.ps1
powershell -ExecutionPolicy Bypass -File .\build_share_packages.ps1

if (-not (Test-Path $Setup)) { throw "Missing $Setup" }
if (-not (Test-Path $Portable)) { throw "Missing $Portable" }

$notes = @"
Imagine $Version

Download Imagine-Setup.exe for a normal install, or Imagine-Portable-Win64.zip for a portable copy.
After this release is published, existing copies can use Help > Check for Updates.
"@

gh release create $Tag $Setup $Portable --title "Imagine $Version" --notes $notes
Write-Host "Published $Tag"
