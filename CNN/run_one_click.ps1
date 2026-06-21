param(
    [string]$PythonExe = "py",
    [string]$PythonSelector = "-3.10",
    [string]$VenvDir = ".venv",
    [string]$SceneFile = "UR5.ttt",
    [string]$NotebookFile = "Trabalho.ipynb",
    [string]$PickPlaceScript = "run_pick_and_place.py",
    [string]$RequirementsFile = "requirements_stable.txt",
    [int]$StartupDelaySec = 8,
    [switch]$AutoRunPickPlace,
    [switch]$AutoRunNotebook
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$venvPython = Join-Path $root "$VenvDir\Scripts\python.exe"
$requirements = Join-Path $root $RequirementsFile
$fallbackRequirements = Join-Path $root "requirements.txt"
$requirementsStamp = Join-Path $root "$VenvDir\.requirements.sha256"
$scenePath = Join-Path $root $SceneFile
$notebookPath = Join-Path $root $NotebookFile
$pickPlacePath = Join-Path $root $PickPlaceScript
$srcPath = Join-Path $root "src"

function Write-Step($message) {
    Write-Host "[UR5] $message" -ForegroundColor Cyan
}

function Ensure-LastCommandOk {
    param([string]$StepName)
    if ($LASTEXITCODE -ne 0) {
        throw "$StepName failed with exit code $LASTEXITCODE"
    }
}

function Resolve-CoppeliaExe {
    if ($env:COPPELIASIM_EXE -and (Test-Path $env:COPPELIASIM_EXE)) {
        return $env:COPPELIASIM_EXE
    }

    $candidates = @(
        "C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe",
        "C:\Program Files\CoppeliaRobotics\CoppeliaSim\coppeliaSim.exe",
        "C:\Program Files\CoppeliaRobotics\CoppeliaSimPro\coppeliaSim.exe",
        "C:\Program Files (x86)\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe"
    )

    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) {
            return $candidate
        }
    }

    return $null
}

function Get-Sha256HashText {
    param([string]$FilePath)

    $hashCmd = Get-Command Get-FileHash -ErrorAction SilentlyContinue
    if ($hashCmd) {
        return (Get-FileHash $FilePath -Algorithm SHA256).Hash
    }

    # Fallback for older Windows PowerShell environments.
    return (& $venvPython -c "import hashlib, pathlib; p=pathlib.Path(r'$FilePath'); print(hashlib.sha256(p.read_bytes()).hexdigest())")
}

if (-not (Test-Path $scenePath)) {
    throw "Scene file not found: $scenePath"
}

if (-not (Test-Path $notebookPath)) {
    throw "Notebook file not found: $notebookPath"
}

if (-not (Test-Path $pickPlacePath)) {
    throw "Pick-and-place script not found: $pickPlacePath"
}

if (-not (Test-Path $srcPath)) {
    Write-Warning "Source path not found: $srcPath"
}

# Prefer the official pip package client; use local src fallback only if needed.
& $venvPython -c "import coppeliasim_zmqremoteapi_client" 2>$null
if ($LASTEXITCODE -ne 0) {
    if (Test-Path $srcPath) {
        Write-Warning "Using local src remote API client fallback. If you see version mismatch, install coppeliasim-zmqremoteapi-client."
        if ([string]::IsNullOrWhiteSpace($env:PYTHONPATH)) {
            $env:PYTHONPATH = $srcPath
        } else {
            $env:PYTHONPATH = "$srcPath;$env:PYTHONPATH"
        }
    }

    & $venvPython -c "import coppeliasim_zmqremoteapi_client"
    if ($LASTEXITCODE -ne 0) {
        throw "Missing coppeliasim_zmqremoteapi_client. Install dependencies and retry."
    }
}

if (-not (Test-Path $venvPython)) {
    Write-Step "Creating virtual environment in $VenvDir ..."
    & $PythonExe $PythonSelector -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Failed with selector $PythonSelector. Retrying with default launcher python ..."
        & $PythonExe -m venv $VenvDir
    }
}

if (-not (Test-Path $venvPython)) {
    throw "Failed to create virtual environment. Check your Python installation."
}

if (-not (Test-Path $requirements)) {
    if (Test-Path $fallbackRequirements) {
        Write-Warning "$RequirementsFile not found. Falling back to requirements.txt"
        $requirements = $fallbackRequirements
    } else {
        throw "No requirements file found. Expected: $requirements"
    }
}

Write-Step "Checking dependencies ..."
$currentHash = (Get-Sha256HashText -FilePath $requirements).Trim()
$needsInstall = $true
if (Test-Path $requirementsStamp) {
    $savedHash = (Get-Content $requirementsStamp -Raw).Trim()
    if ($savedHash -eq $currentHash) {
        $needsInstall = $false
    }
}

if ($needsInstall) {
    Write-Step "Installing/updating requirements (first run may take a while) ..."
    & $venvPython -m pip install --upgrade pip
    Ensure-LastCommandOk -StepName "pip upgrade"
    & $venvPython -m pip install -r $requirements
    Ensure-LastCommandOk -StepName "pip install requirements"
    Set-Content -Path $requirementsStamp -Value $currentHash -Encoding ascii
} else {
    Write-Step "Requirements unchanged, skipping reinstall."
}

# Ensure notebook modules exist even if requirements file is custom/minimal.
& $venvPython -c "import importlib.util as iu, sys; req=('notebook','nbconvert'); missing=[m for m in req if iu.find_spec(m) is None]; sys.exit(0 if not missing else 1)"
if ($LASTEXITCODE -ne 0) {
    Write-Step "Installing notebook runtime packages (pinned, long-path safer) ..."
    & $venvPython -m pip install "notebook==6.5.7" "nbconvert==7.16.4"
    if ($LASTEXITCODE -ne 0) {
        throw "Notebook runtime install failed. If error mentions Long Path, enable long paths in Windows and retry."
    }
}

$coppeliaExe = Resolve-CoppeliaExe
if ($coppeliaExe) {
    Write-Step "Opening CoppeliaSim scene ..."
    Start-Process -FilePath $coppeliaExe -ArgumentList "`"$scenePath`"" | Out-Null
} else {
    Write-Warning "CoppeliaSim executable not found automatically. Set COPPELIASIM_EXE environment variable and rerun."
}

if ($AutoRunPickPlace) {
    Write-Step "Running direct pick-and-place workflow with $PickPlaceScript ..."
    Write-Step "Waiting $StartupDelaySec seconds for CoppeliaSim to initialize ..."
    Start-Sleep -Seconds $StartupDelaySec
    & $venvPython $pickPlacePath
    Ensure-LastCommandOk -StepName "pick-and-place script"
    Write-Step "Pick-and-place workflow finished."
} elseif ($AutoRunNotebook) {
    Write-Step "Starting Jupyter Notebook with $NotebookFile ..."
    Write-Step "Waiting $StartupDelaySec seconds for CoppeliaSim to initialize ..."
    Start-Sleep -Seconds $StartupDelaySec
    Write-Step "Auto-running all cells in $NotebookFile ..."
    & $venvPython -m nbconvert --to notebook --execute --inplace $notebookPath
    Ensure-LastCommandOk -StepName "notebook auto execution"
    Write-Step "Notebook execution finished."
} else {
    Write-Step "Starting Jupyter Notebook with $NotebookFile ..."
    Start-Process -FilePath $venvPython -ArgumentList "-m", "notebook", "`"$notebookPath`"" -WorkingDirectory $root | Out-Null
}

if ($AutoRunPickPlace) {
    Write-Step "Done. CoppeliaSim and pick-and-place ran automatically."
} elseif ($AutoRunNotebook) {
    Write-Step "Done. CoppeliaSim and notebook execution were started automatically."
} else {
    Write-Step "Done. If browser did not open automatically, copy URL from the Jupyter terminal window."
}
