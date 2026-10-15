# One-time environment setup for the realtime STT server.
# Run from the project root in PowerShell:
#   .\setup.ps1

$ErrorActionPreference = "Stop"

$pythonCmd = $null
foreach ($candidate in @("py -3.11", "py -3.12", "py -3.10", "python")) {
    $parts = $candidate.Split(" ")
    try {
        & $parts[0] $parts[1..($parts.Length - 1)] --version > $null 2>&1
        if ($?) {
            $pythonCmd = $candidate
            break
        }
    } catch {}
}

if (-not $pythonCmd) {
    Write-Error "Could not find a working Python interpreter (tried py -3.11/-3.12/-3.10, python)."
    exit 1
}

Write-Host "Using interpreter: $pythonCmd"
$parts = $pythonCmd.Split(" ")

if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment in .venv ..."
    & $parts[0] $parts[1..($parts.Length - 1)] -m venv .venv
} else {
    Write-Host ".venv already exists, reusing it."
}

Write-Host "Installing dependencies..."
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host "Next steps:"
Write-Host "  1. .\.venv\Scripts\Activate.ps1"
Write-Host "  2. python main.py --list-devices     (find your Fireface's exact name/index)"
Write-Host "  3. Edit config.yaml (device, channels, OSC host/port)"
Write-Host "  4. python main.py"
