param(
    [string]$Destination = ""
)

$ErrorActionPreference = "Stop"

$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($Destination)) {
    $Destination = Join-Path $root "k3q_source_github.zip"
}
$destinationPath = [System.IO.Path]::GetFullPath($Destination)

$excludeDirs = @(
    ".git",
    ".venv",
    ".venv_rocm",
    "__pycache__",
    ".pytest_cache",
    "checkpoints",
    "data",
    "examples",
    "outputs",
    "Website",
    "Projektplanung"
)

$excludeFilePatterns = @(
    "*.pyc",
    "*.pyo",
    "*.log",
    "*.tmp",
    "*.bak",
    "*.pt",
    "*.pth",
    "*.safetensors",
    "*.gguf",
    "*.npy",
    "*.npz",
    "*.parquet",
    "*.zip"
)

$staging = Join-Path ([System.IO.Path]::GetTempPath()) ("k3q_source_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $staging | Out-Null

try {
    Get-ChildItem -LiteralPath $root -Force | ForEach-Object {
        if ($_.PSIsContainer -and ($excludeDirs -contains $_.Name)) {
            return
        }
        $target = Join-Path $staging $_.Name
        if ($_.PSIsContainer) {
            Copy-Item -LiteralPath $_.FullName -Destination $target -Recurse -Force
        } else {
            Copy-Item -LiteralPath $_.FullName -Destination $target -Force
        }
    }

    foreach ($dirName in $excludeDirs) {
        Get-ChildItem -LiteralPath $staging -Recurse -Directory -Force -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -eq $dirName } |
            Remove-Item -Recurse -Force
    }

    foreach ($pattern in $excludeFilePatterns) {
        Get-ChildItem -LiteralPath $staging -Recurse -File -Force -Filter $pattern -ErrorAction SilentlyContinue |
            Remove-Item -Force
    }

    if (Test-Path -LiteralPath $destinationPath) {
        Remove-Item -LiteralPath $destinationPath -Force
    }
    Compress-Archive -Path (Join-Path $staging "*") -DestinationPath $destinationPath -Force
    Write-Host $destinationPath
} finally {
    if (Test-Path -LiteralPath $staging) {
        Remove-Item -LiteralPath $staging -Recurse -Force
    }
}
