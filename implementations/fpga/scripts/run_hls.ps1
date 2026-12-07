<#
.SYNOPSIS
    Runs Vitis HLS C-simulation, C-synthesis, RTL co-simulation, or .xo export
    for FitQuadraticKernel targeting the Kria KR260 (xck26-sfvc784-2LV-c).

.EXAMPLE
    .\implementations\fpga\scripts\run_hls.ps1 -Mode csim
    .\implementations\fpga\scripts\run_hls.ps1 -Mode csynth
    .\implementations\fpga\scripts\run_hls.ps1 -Mode all -Fp32Storage
#>
[CmdletBinding()]
param(
    [ValidateSet("csim", "csynth", "cosim", "export", "all")]
    [string]$Mode = "csynth",

    [string]$VitisRoot = "",

    [string]$Part = "xck26-sfvc784-2LV-c",

    [string]$ClockNs = "5.0",

    [switch]$Fp32Storage,

    [switch]$Fp32Accum,

    [switch]$Clean
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$FpgaDir = Resolve-Path (Join-Path $ScriptDir "..")
$HlsDir = Join-Path $FpgaDir "hls"
$BuildDir = Join-Path $HlsDir "build"
$TclScript = Join-Path $HlsDir "run_hls.tcl"

function Resolve-VitisRoot {
    param([string]$Requested)

    if ($Requested -ne "") {
        if (-not (Test-Path $Requested)) {
            throw "Specified VitisRoot does not exist: $Requested"
        }
        return $Requested
    }

    $candidates = @(
        "C:\Xilinx\2025.1.1\Vitis",
        "C:\Xilinx\Vitis\2024.2",
        "C:\Xilinx\2025.1\Vitis",
        "C:\Xilinx\Vitis\2024.1"
    )

    foreach ($candidate in $candidates) {
        if (Test-Path (Join-Path $candidate "bin\vitis-run.bat")) {
            return $candidate
        }
    }

    throw "Could not auto-detect Vitis installation. Pass -VitisRoot <path>."
}

$ResolvedVitis = Resolve-VitisRoot -Requested $VitisRoot
$VitisRunBat = Join-Path $ResolvedVitis "bin\vitis-run.bat"
$SettingsBat = Join-Path $ResolvedVitis "settings64.bat"

if ($Clean -and (Test-Path $BuildDir)) {
    Write-Host "[HLS] Cleaning $BuildDir ..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $BuildDir
}

$extraFlags = @()
if ($Fp32Storage) {
    $extraFlags += "-DLSM_FPGA_USE_FP32_STORAGE"
}
if ($Fp32Accum) {
    $extraFlags += "-DLSM_FPGA_USE_FP32_ACCUM"
}

$env:LSM_HLS_MODE = $Mode
$env:LSM_HLS_PART = $Part
$env:LSM_HLS_CLOCK = $ClockNs
$env:LSM_HLS_EXTRA_CFLAGS = ($extraFlags -join " ")

Write-Host "[HLS] VitisRoot : $ResolvedVitis" -ForegroundColor Cyan
Write-Host "[HLS] Mode      : $Mode" -ForegroundColor Cyan
Write-Host "[HLS] Part      : $Part @ ${ClockNs}ns" -ForegroundColor Cyan
if ($extraFlags.Count -gt 0) {
    Write-Host "[HLS] Flags     : $($env:LSM_HLS_EXTRA_CFLAGS)" -ForegroundColor Cyan
}

$cmd = "`"$SettingsBat`" && `"$VitisRunBat`" --mode hls --tcl `"$TclScript`""
& cmd.exe /c $cmd
if ($LASTEXITCODE -ne 0) {
    throw "Vitis HLS failed with exit code $LASTEXITCODE"
}

$RptPath = Join-Path $BuildDir "lsm_fit_quadratic\solution1\syn\report\FitQuadraticKernel_csynth.rpt"
if (Test-Path $RptPath) {
    Write-Host ""
    Write-Host "================ Synthesis Summary ($RptPath) ================" -ForegroundColor Green
    $lines = Get-Content $RptPath
    $inSection = $false
    foreach ($line in $lines) {
        if ($line -match "^== Performance Estimates" -or $line -match "^== Utilization Estimates") {
            $inSection = $true
        } elseif ($line -match "^== Interface") {
            $inSection = $false
        }
        if ($inSection) {
            Write-Host $line
        }
    }
}
