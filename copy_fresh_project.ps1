param(
    [string]$ServerUser = "sief.elden",
    [string]$ServerHost = "10.20.0.30",
    [string]$ProjectName = "triton_ng",
    [string]$RemoteProjectPath = "",
    [string]$RemoteSearchRoots = "/home /workspace /opt",
    [string]$RemoteArchiveName = "triton_ng_fresh.tar.gz",
    [string]$LocalDestination = "."
)

$ErrorActionPreference = "Stop"

function Invoke-RemoteCommand {
    param([string]$Command)
    & ssh "$ServerUser@$ServerHost" $Command
    if ($LASTEXITCODE -ne 0) {
        throw "Remote command failed."
    }
}

Write-Host "Connecting to $ServerUser@$ServerHost..." -ForegroundColor Cyan

if ([string]::IsNullOrWhiteSpace($RemoteProjectPath)) {
    Write-Host "Locating project folder '$ProjectName' on the server..." -ForegroundColor Yellow
    $findCmd = @"
find $RemoteSearchRoots -type d -name '$ProjectName' 2>/dev/null | head -n 1
"@
    $RemoteProjectPath = (& ssh "$ServerUser@$ServerHost" $findCmd).Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($RemoteProjectPath)) {
        throw "Could not locate '$ProjectName' on the server. Pass -RemoteProjectPath explicitly."
    }
}

$RemoteProjectPath = $RemoteProjectPath.TrimEnd("/")
$RemoteParent = Split-Path -Path $RemoteProjectPath -Parent
$RemoteFolder = Split-Path -Path $RemoteProjectPath -Leaf
$RemoteArchivePath = "$RemoteParent/$RemoteArchiveName"

Write-Host "Project path: $RemoteProjectPath" -ForegroundColor Green
Write-Host "Archive path: $RemoteArchivePath" -ForegroundColor Green

$remoteScript = @"
set -e
cd '$RemoteParent'
if [ ! -d '$RemoteFolder' ]; then
  echo "Project folder not found: $RemoteProjectPath" >&2
  exit 1
fi

if command -v pv >/dev/null 2>&1; then
  SIZE=\$(find '$RemoteFolder' -type f \
    ! -iname '*.onnx' \
    ! -iname '*.engine' \
    ! -iname '*.trt' \
    ! -iname '*.plan' \
    ! -iname '*.pt' \
    ! -iname '*.pth' \
    ! -iname '*.bin' \
    ! -iname '*.safetensors' \
    ! -iname '*.weight' \
    ! -path '*/hf_cache/*' \
    ! -path '*/blobs/*' \
    ! -path '*/model_export_scripts/*' \
    ! -path '*/model_analyzer_results/*' \
    ! -path '*/old_model_repository/*' \
    ! -path '*/models/*' \
    -printf '%s\n' | python3 -c 'import sys; print(sum(int(x) for x in sys.stdin if x.strip()))')

  tar -cf - \
    --exclude='*.onnx' \
    --exclude='*.engine' \
    --exclude='*.trt' \
    --exclude='*.plan' \
    --exclude='*.pt' \
    --exclude='*.pth' \
    --exclude='*.bin' \
    --exclude='*.safetensors' \
    --exclude='*.weight' \
    --exclude='$RemoteFolder/model_export_scripts' \
    --exclude='$RemoteFolder/model_analyzer_results' \
    --exclude='$RemoteFolder/old_model_repository' \
    --exclude='$RemoteFolder/models' \
    --exclude='*/hf_cache' \
    --exclude='*/blobs' \
    '$RemoteFolder' | pv -s "\$SIZE" | gzip > '$RemoteArchiveName'
else
  echo 'pv not found on server; creating archive without progress bar.'
  tar -czf '$RemoteArchiveName' \
    --exclude='*.onnx' \
    --exclude='*.engine' \
    --exclude='*.trt' \
    --exclude='*.plan' \
    --exclude='*.pt' \
    --exclude='*.pth' \
    --exclude='*.bin' \
    --exclude='*.safetensors' \
    --exclude='*.weight' \
    --exclude='$RemoteFolder/model_export_scripts' \
    --exclude='$RemoteFolder/model_analyzer_results' \
    --exclude='$RemoteFolder/old_model_repository' \
    --exclude='$RemoteFolder/models' \
    --exclude='*/hf_cache' \
    --exclude='*/blobs' \
    '$RemoteFolder'
fi

ls -lh '$RemoteArchiveName'
"@

Write-Host "Creating fresh source-only archive on the server..." -ForegroundColor Yellow
Invoke-RemoteCommand "bash -lc $([Management.Automation.Language.CodeGeneration]::QuoteArgument($remoteScript))"

if (-not (Test-Path -LiteralPath $LocalDestination)) {
    New-Item -ItemType Directory -Path $LocalDestination | Out-Null
}

Write-Host "Downloading archive to $LocalDestination..." -ForegroundColor Yellow
& scp "$ServerUser@$ServerHost:$RemoteArchivePath" $LocalDestination
if ($LASTEXITCODE -ne 0) {
    throw "Download failed."
}

$LocalArchive = Join-Path $LocalDestination $RemoteArchiveName
Write-Host "Download complete: $LocalArchive" -ForegroundColor Green
Write-Host "Extract it with: tar -xzf `"$LocalArchive`"" -ForegroundColor Cyan
