# Vitis HLS script for FitQuadraticKernel (Kria KR260 / XCK26).
# Run via implementations/fpga/scripts/run_hls.ps1 or:
#   vitis-run --mode hls --tcl implementations/fpga/hls/run_hls.tcl

set script_dir [file dirname [file normalize [info script]]]
set repo_root [file normalize [file join $script_dir ".." ".." ".."]]
set build_dir [file join $script_dir "build"]
if {[info exists ::env(LSM_HLS_BUILD_DIR)] && $::env(LSM_HLS_BUILD_DIR) ne ""} {
    set build_dir $::env(LSM_HLS_BUILD_DIR)
}
file mkdir $build_dir
cd $build_dir

set mode "csynth"
if {[info exists ::env(LSM_HLS_MODE)] && $::env(LSM_HLS_MODE) ne ""} {
    set mode $::env(LSM_HLS_MODE)
}

set part "xck26-sfvc784-2LV-c"
if {[info exists ::env(LSM_HLS_PART)] && $::env(LSM_HLS_PART) ne ""} {
    set part $::env(LSM_HLS_PART)
}

set clock_ns "5.0"
if {[info exists ::env(LSM_HLS_CLOCK)] && $::env(LSM_HLS_CLOCK) ne ""} {
    set clock_ns $::env(LSM_HLS_CLOCK)
}

set extra_cflags ""
if {[info exists ::env(LSM_HLS_EXTRA_CFLAGS)] && $::env(LSM_HLS_EXTRA_CFLAGS) ne ""} {
    set extra_cflags $::env(LSM_HLS_EXTRA_CFLAGS)
}

set cflags "-I$repo_root $extra_cflags"
set tb_cflags "-std=c++17 -I$repo_root $extra_cflags"
if {$mode eq "cosim"} {
    append tb_cflags " -DLSM_HLS_COSIM"
}

set flow "vitis"
if {$mode eq "vivado_ip" || $mode eq "bitstream"} {
    set flow "vivado"
}

# Short project/solution names keep Vivado subcore IP paths under Windows' 260-char limit.
open_project -reset p
set_top FitQuadraticKernel

add_files [file join $script_dir "fit_quadratic_kernel.cc"] -cflags $cflags
add_files [file join $script_dir "fit_quadratic_kernel.h"]
add_files [file join $script_dir "types.h"]
add_files -tb [file join $script_dir "fit_quadratic_tb.cc"] -cflags $tb_cflags

open_solution -reset s -flow_target $flow
set_part $part
create_clock -period $clock_ns -name default

config_interface -m_axi_alignment_byte_size 64
config_interface -m_axi_max_widen_bitwidth 64

if {$mode eq "csim" || $mode eq "all"} {
    csim_design -clean
}

if {$mode eq "csynth" || $mode eq "cosim" || $mode eq "export" || $mode eq "vivado_ip" || $mode eq "bitstream" || $mode eq "all"} {
    csynth_design
}

if {$mode eq "cosim"} {
    cosim_design -rtl verilog
}

if {$mode eq "export" || $mode eq "all"} {
    set export_dir [file join $build_dir "export"]
    file mkdir $export_dir
    export_design -format xo -output [file join $export_dir "FitQuadraticKernel.xo"]
}

if {$mode eq "vivado_ip" || $mode eq "bitstream"} {
    set export_dir [file join $build_dir "export"]
    file mkdir $export_dir
    export_design -format ip_catalog -output [file join $export_dir "FitQuadraticKernel_ip.zip"]
}

exit
