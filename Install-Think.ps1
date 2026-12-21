[CmdletBinding()]
param([switch]$Startup, [switch]$Desktop)
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    py -3.12 -m venv (Join-Path $PSScriptRoot '.venv')
    if ($LASTEXITCODE) { throw 'Python 3.12 is required.' }
}
& $python -m pip install -r (Join-Path $PSScriptRoot 'requirements.lock')
if ($LASTEXITCODE) { throw 'Dependency installation failed.' }
& $python -m pip check
if ($LASTEXITCODE) { throw 'Incompatible dependency versions.' }
function New-ThinkShortcut([string]$Folder) {
    $target = Join-Path $Folder 'Think.lnk'
    if (Test-Path -LiteralPath $target) { throw "Shortcut already exists at $target" }
    $link = (New-Object -ComObject WScript.Shell).CreateShortcut($target)
    $link.TargetPath = Join-Path $PSScriptRoot '.venv\Scripts\pythonw.exe'
    $link.Arguments = '"' + (Join-Path $PSScriptRoot 'main.py') + '"'
    $link.WorkingDirectory = $PSScriptRoot
    $link.Save()
}
if ($Desktop) { New-ThinkShortcut ([Environment]::GetFolderPath('DesktopDirectory')) }
if ($Startup) { New-ThinkShortcut ([Environment]::GetFolderPath('Startup')) }
