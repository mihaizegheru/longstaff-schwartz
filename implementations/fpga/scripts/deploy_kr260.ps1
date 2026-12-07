<#
.SYNOPSIS
    Transfers FPGA overlay artifacts (.xclbin/.bit.bin, .dtbo/.dtsi, shell.json)
    and KR260 helper scripts to the Kria KR260 over SSH/SCP, and optionally
    hot-loads the overlay via xmutil.

.EXAMPLE
    .\implementations\fpga\scripts\deploy_kr260.ps1 -CheckBoard
    .\implementations\fpga\scripts\deploy_kr260.ps1 -SyncScriptsOnly
    .\implementations\fpga\scripts\deploy_kr260.ps1 -ArtifactsDir .\implementations\fpga\vivado\build\export -LoadOverlay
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

    [ValidateSet("quick", "medium", "large")]
    [string]$BenchmarkPreset = "quick",

    [switch]$CheckBoard
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$FpgaDir = Resolve-Path (Join-Path $ScriptDir "..")
$Kr260ScriptsDir = Join-Path $ScriptDir "kr260"
$ShellJson = Join-Path $FpgaDir "kr260\shell.json"

function Invoke-Ssh {
    param(
        [string]$RemoteCmd,
        [switch]$Tty
    )
    Write-Host "[SSH $Target] $RemoteCmd" -ForegroundColor Cyan
    if ($Tty) {
        & ssh -t $Target $RemoteCmd
    } else {
        & ssh $Target $RemoteCmd
    }
    if ($LASTEXITCODE -ne 0) {
        throw "SSH command failed with exit code $LASTEXITCODE"
    }
}

if ($CheckBoard) {
    Invoke-Ssh -Tty "uname -a; free -h; echo '--- xmutil ---'; sudo xmutil listapps; echo '--- xrt-smi ---'; xrt-smi examine"
    return
}

# Stage all files into a single local temp folder so SCP transfers everything in 1 connection.
$StageTmp = Join-Path ([System.IO.Path]::GetTempPath()) ("lsm_deploy_" + [System.Guid]::NewGuid().ToString("N"))
$StageScripts = Join-Path $StageTmp "scripts"
$StageFirmware = Join-Path $StageTmp "firmware"
New-Item -ItemType Directory -Force -Path $StageScripts, $StageFirmware | Out-Null

try {
    Copy-Item -Force (Join-Path $Kr260ScriptsDir "load_overlay.sh") $StageScripts
    Copy-Item -Force (Join-Path $Kr260ScriptsDir "build_host.sh") $StageScripts
    Copy-Item -Force (Join-Path $Kr260ScriptsDir "benchmark_compare.sh") $StageScripts
    Copy-Item -Force $ShellJson (Join-Path $StageFirmware "shell.json")

    if (-not $SyncScriptsOnly -and $ArtifactsDir -ne "") {
        if (-not (Test-Path $ArtifactsDir)) {
            throw "ArtifactsDir not found: $ArtifactsDir"
        }

        $hasBitBin = Test-Path (Join-Path $ArtifactsDir "lsm-fpga.bit.bin")
        $files = Get-ChildItem -Path $ArtifactsDir -File | Where-Object {
            ($_.Extension -in @(".xclbin", ".dtbo", ".dtsi", ".json")) -or
            ($_.Name -like "*.bit.bin") -or
            (-not $hasBitBin -and $_.Extension -eq ".bin")
        }

        if ($files.Count -eq 0) {
            throw "No .xclbin, .bit.bin, .dtbo, .dtsi, or .json files found in $ArtifactsDir"
        }

        foreach ($f in $files) {
            Copy-Item -Force $f.FullName (Join-Path $StageFirmware $f.Name)
        }
        Write-Host "[STAGE] Staged $($files.Count) firmware artifact(s) from $ArtifactsDir" -ForegroundColor Cyan
    }

    Invoke-Ssh "mkdir -p $RemoteStageDir"

    Write-Host "[SCP] Uploading scripts and firmware in a single transfer..." -ForegroundColor Cyan
    & scp -r "$StageScripts" "$StageFirmware" "${Target}:${RemoteStageDir}/"
    if ($LASTEXITCODE -ne 0) {
        throw "SCP upload failed with exit code $LASTEXITCODE"
    }
} finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $StageTmp
}

$postCmds = @(
    "sed -i 's/\r$//' $RemoteStageDir/scripts/*.sh",
    "chmod +x $RemoteStageDir/scripts/*.sh"
)

$needsTty = $false
if ($LoadOverlay) {
    $postCmds += "$RemoteStageDir/scripts/load_overlay.sh $AppName $RemoteStageDir/firmware"
    $needsTty = $true
}

if ($RunBenchmark) {
    $postCmds += "$RemoteStageDir/scripts/benchmark_compare.sh --preset $BenchmarkPreset"
    $needsTty = $true
}

Invoke-Ssh -Tty:$needsTty ($postCmds -join " && ")

if (-not $LoadOverlay -and -not $RunBenchmark) {
    Write-Host "[OK] Files staged on ${Target}:${RemoteStageDir}." -ForegroundColor Green
    Write-Host "     To load overlay remotely, re-run with -LoadOverlay or run on board:" -ForegroundColor Gray
    Write-Host "     $RemoteStageDir/scripts/load_overlay.sh $AppName $RemoteStageDir/firmware" -ForegroundColor Gray
}
