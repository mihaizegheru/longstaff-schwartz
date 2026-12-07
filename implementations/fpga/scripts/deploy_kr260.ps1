<#
.SYNOPSIS
    Transfers FPGA overlay artifacts (.xclbin/.bit.bin, .dtbo, shell.json) and
    KR260 helper scripts to the Kria KR260 over SSH/SCP, and optionally hot-loads
    the overlay via xmutil.

.EXAMPLE
    .\implementations\fpga\scripts\deploy_kr260.ps1 -CheckBoard
    .\implementations\fpga\scripts\deploy_kr260.ps1 -SyncScriptsOnly
    .\implementations\fpga\scripts\deploy_kr260.ps1 -ArtifactsDir .\artifacts\lsm-fpga -LoadOverlay
    .\implementations\fpga\scripts\deploy_kr260.ps1 -RunBenchmark -BenchmarkPreset quick
#>
[CmdletBinding()]
param(
    [string]$Target = "ubuntu@kria-kr260.lan",

    [string]$AppName = "lsm-fpga",

    [string]$RemoteStageDir = "~/lsm-fpga-deploy",

    [string]$ArtifactsDir = "",

    [switch]$SyncScriptsOnly,

    [switch]$LoadOverlay,

    [switch]$RunBenchmark,

    [ValidateSet("quick", "medium", "kr260")]
    [string]$BenchmarkPreset = "quick",

    [switch]$CheckBoard
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$FpgaDir = Resolve-Path (Join-Path $ScriptDir "..")
$Kr260ScriptsDir = Join-Path $ScriptDir "kr260"
$ShellJson = Join-Path $FpgaDir "kr260\shell.json"

function Invoke-Ssh {
    param([string]$RemoteCmd)
    Write-Host "[SSH $Target] $RemoteCmd" -ForegroundColor Cyan
    & ssh $Target $RemoteCmd
    if ($LASTEXITCODE -ne 0) {
        throw "SSH command failed with exit code $LASTEXITCODE"
    }
}

if ($CheckBoard) {
    Invoke-Ssh "uname -a; free -h; echo '--- xmutil ---'; sudo xmutil listapps; echo '--- xrt-smi ---'; xrt-smi examine"
    return
}

Invoke-Ssh "mkdir -p $RemoteStageDir/scripts $RemoteStageDir/firmware"

Write-Host "[SCP] Uploading KR260 helper scripts and shell.json ..." -ForegroundColor Cyan
& scp (Join-Path $Kr260ScriptsDir "load_overlay.sh") (Join-Path $Kr260ScriptsDir "build_host.sh") (Join-Path $Kr260ScriptsDir "benchmark_compare.sh") "${Target}:${RemoteStageDir}/scripts/"
if ($LASTEXITCODE -ne 0) {
    throw "SCP of scripts failed with exit code $LASTEXITCODE"
}

& scp $ShellJson "${Target}:${RemoteStageDir}/firmware/shell.json"
if ($LASTEXITCODE -ne 0) {
    throw "SCP of shell.json failed with exit code $LASTEXITCODE"
}

Invoke-Ssh "sed -i 's/\r$//' $RemoteStageDir/scripts/*.sh && chmod +x $RemoteStageDir/scripts/*.sh"

if (-not $SyncScriptsOnly -and $ArtifactsDir -ne "") {
    if (-not (Test-Path $ArtifactsDir)) {
        throw "ArtifactsDir not found: $ArtifactsDir"
    }

    $files = Get-ChildItem -Path $ArtifactsDir -File | Where-Object {
        $_.Extension -in @(".xclbin", ".bin", ".dtbo", ".dtsi", ".json")
    }

    if ($files.Count -eq 0) {
        throw "No .xclbin, .bit.bin, .dtbo, .dtsi, or .json files found in $ArtifactsDir"
    }

    Write-Host "[SCP] Uploading $($files.Count) firmware artifact(s) from $ArtifactsDir ..." -ForegroundColor Cyan
    foreach ($f in $files) {
        & scp $f.FullName "${Target}:${RemoteStageDir}/firmware/"
        if ($LASTEXITCODE -ne 0) {
            throw "SCP failed for $($f.FullName)"
        }
    }
}

if ($LoadOverlay) {
    Invoke-Ssh "$RemoteStageDir/scripts/load_overlay.sh $AppName $RemoteStageDir/firmware"
}

if ($RunBenchmark) {
    Invoke-Ssh "$RemoteStageDir/scripts/benchmark_compare.sh --preset $BenchmarkPreset"
}

if (-not $LoadOverlay -and -not $RunBenchmark) {
    Write-Host "[OK] Files staged on ${Target}:${RemoteStageDir}." -ForegroundColor Green
    Write-Host "     To load overlay remotely, re-run with -LoadOverlay or run on board:" -ForegroundColor Gray
    Write-Host "     $RemoteStageDir/scripts/load_overlay.sh $AppName $RemoteStageDir/firmware" -ForegroundColor Gray
}
