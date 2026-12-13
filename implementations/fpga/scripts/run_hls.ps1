<#
.SYNOPSIS
    Runs Vitis HLS (csim, csynth, cosim, export, vivado_ip) and optional full
    Windows Vivado bitstream generation (-Mode bitstream) for TrainStepKernel
    targeting the Kria KR260 (xck26-sfvc784-2LV-c).

.EXAMPLE
    .\implementations\fpga\scripts\run_hls.ps1 -Mode csim
    .\implementations\fpga\scripts\run_hls.ps1 -Mode csynth
    .\implementations\fpga\scripts\run_hls.ps1 -Mode export
    .\implementations\fpga\scripts\run_hls.ps1 -Mode bitstream
#>
[CmdletBinding()]
param(
    [ValidateSet("csim", "csynth", "cosim", "export", "vivado_ip", "bitstream", "all")]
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
$VivadoDir = Join-Path $FpgaDir "vivado"
$VivadoTcl = Join-Path $VivadoDir "build_vivado.tcl"
$VivadoExportDir = Join-Path $VivadoDir "build\export"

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

function Resolve-VivadoBat {
    param([string]$VitisPath)

    $sibling = Join-Path (Split-Path -Parent $VitisPath) "Vivado\bin\vivado.bat"
    if (Test-Path $sibling) {
        return $sibling
    }

    $candidates = @(
        "C:\Xilinx\2025.1.1\Vivado\bin\vivado.bat",
        "C:\Xilinx\Vivado\2024.2\bin\vivado.bat",
        "C:\Xilinx\2025.1\Vivado\bin\vivado.bat"
    )

    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) {
            return $candidate
        }
    }

    throw "Could not locate vivado.bat. Ensure Vivado is installed alongside Vitis."
}

function Convert-BinToZynqMpBitBin {
    param(
        [string]$InputBin,
        [string]$OutputBitBin
    )

    $bytes = [System.IO.File]::ReadAllBytes($InputBin)
    if (($bytes.Length % 4) -ne 0) {
        throw "Unexpected .bin length ($($bytes.Length)) not divisible by 4."
    }

    # ZynqMP Linux fpga_manager expects 32-bit word-swapped bitstream (.bit.bin).
    for ($i = 0; $i -lt $bytes.Length; $i += 4) {
        $b0 = $bytes[$i]
        $b1 = $bytes[$i + 1]
        $bytes[$i]     = $bytes[$i + 3]
        $bytes[$i + 1] = $bytes[$i + 2]
        $bytes[$i + 2] = $b1
        $bytes[$i + 3] = $b0
    }

    [System.IO.File]::WriteAllBytes($OutputBitBin, $bytes)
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

$RptPath = Join-Path $BuildDir "p\s\syn\report\TrainStepKernel_csynth.rpt"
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

# AXI4-Lite register offsets; these must match the kCtrl* constants in step_runner.cc.
$AxiLitePath = Join-Path $BuildDir "p\s\syn\verilog\TrainStepKernel_control_s_axi.v"
if (Test-Path $AxiLitePath) {
    Write-Host ""
    Write-Host "================ AXI4-Lite registers (check against step_runner.cc) ================" -ForegroundColor Green
    Get-Content $AxiLitePath | Where-Object { $_ -match "^// 0x[0-9a-fA-F]+ : Data signal of" } | ForEach-Object { Write-Host $_ }
}

if ($Mode -eq "bitstream") {
    $VivadoBat = Resolve-VivadoBat -VitisPath $ResolvedVitis
    Write-Host ""
    Write-Host "[VIVADO] Running Block Design + Synthesis + Implementation + write_bitstream ..." -ForegroundColor Cyan
    Write-Host "[VIVADO] Executable: $VivadoBat" -ForegroundColor Cyan

    & $VivadoBat -mode batch -nojournal -nolog -source $VivadoTcl
    if ($LASTEXITCODE -ne 0) {
        throw "Vivado bitstream generation failed with exit code $LASTEXITCODE"
    }

    $BinFile = Join-Path $VivadoExportDir "lsm-fpga.bin"
    $BitBinFile = Join-Path $VivadoExportDir "lsm-fpga.bit.bin"
    Write-Host "[PACK] Converting lsm-fpga.bin -> lsm-fpga.bit.bin (32-bit word swap for ZynqMP) ..." -ForegroundColor Cyan
    Convert-BinToZynqMpBitBin -InputBin $BinFile -OutputBitBin $BitBinFile

    Copy-Item -Force (Join-Path $FpgaDir "kr260\pl.dtsi") (Join-Path $VivadoExportDir "pl.dtsi")
    Copy-Item -Force (Join-Path $FpgaDir "kr260\shell.json") (Join-Path $VivadoExportDir "shell.json")

    Write-Host ""
    Write-Host "[OK] KR260 bitstream package ready in: $VivadoExportDir" -ForegroundColor Green
    Write-Host "     Deploy & flash onto KR260 with:" -ForegroundColor Gray
    Write-Host "     .\implementations\fpga\scripts\deploy_kr260.ps1 -ArtifactsDir `"$VivadoExportDir`" -LoadOverlay" -ForegroundColor Gray
}
