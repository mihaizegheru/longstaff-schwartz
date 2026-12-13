# Automated Vivado batch script to integrate TrainStepKernel with the
# Zynq UltraScale+ MPSoC on Kria KR260 (xck26-sfvc784-2LV-c) and generate
# lsm-fpga.bit + lsm-fpga.bin (ready for 32-bit byte-swap to lsm-fpga.bit.bin).
#
# Invoked automatically by:
#   .\implementations\fpga\scripts\run_hls.ps1 -Mode bitstream

set script_dir [file dirname [file normalize [info script]]]
set fpga_dir [file normalize [file join $script_dir ".."]]
set ip_repo [file normalize [file join $fpga_dir "hls" "build" "p" "s" "impl" "ip"]]
set build_dir [file normalize [file join $script_dir "build"]]
set export_dir [file join $build_dir "export"]

# Use a short scratch path on Windows to stay well under Vivado's 260-char IP path limit.
if {$::tcl_platform(platform) eq "windows"} {
    set proj_dir "C:/tmp_lsm_v"
} else {
    set proj_dir [file join $build_dir "v"]
}
if {[info exists ::env(LSM_VIVADO_PROJ_DIR)] && $::env(LSM_VIVADO_PROJ_DIR) ne ""} {
    set proj_dir $::env(LSM_VIVADO_PROJ_DIR)
}

if {![file isdirectory $ip_repo]} {
    error "HLS IP directory not found at $ip_repo. Run run_hls.ps1 -Mode vivado_ip first."
}

set part "xck26-sfvc784-2LV-c"
if {[info exists ::env(LSM_HLS_PART)] && $::env(LSM_HLS_PART) ne ""} {
    set part $::env(LSM_HLS_PART)
}

set jobs 4
if {[info exists ::env(NUMBER_OF_PROCESSORS)] && $::env(NUMBER_OF_PROCESSORS) ne ""} {
    set jobs $::env(NUMBER_OF_PROCESSORS)
}

set max_threads $jobs
if {$::tcl_platform(platform) eq "windows" && $max_threads > 8} {
    set max_threads 8
}
set_param general.maxThreads $max_threads

file delete -force $proj_dir
file mkdir $proj_dir
file mkdir $build_dir
file mkdir $export_dir

create_project -force v $proj_dir -part $part

set_property ip_repo_paths [list $ip_repo] [current_project]
update_ip_catalog -rebuild

create_bd_design "bd"

# Instantiate Zynq UltraScale+ MPSoC (PS) with 200 MHz target pl_clk0, control master, and 3 HP DDR slaves.
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e ps
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
    -config {apply_board_preset "0"} [get_bd_cells ps]

set_property -dict [list \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {200} \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} \
    CONFIG.PSU__USE__S_AXI_GP3 {1} \
    CONFIG.PSU__USE__S_AXI_GP4 {1} \
    CONFIG.PSU__USE__S_AXI_GP5 {1} \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} \
    CONFIG.PSU__SAXIGP3__DATA_WIDTH {128} \
    CONFIG.PSU__SAXIGP4__DATA_WIDTH {128} \
    CONFIG.PSU__SAXIGP5__DATA_WIDTH {128} \
    CONFIG.PSU__TTC0__PERIPHERAL__ENABLE {1} \
    CONFIG.PSU__TTC0__WAVEOUT__ENABLE {1} \
    CONFIG.PSU__TTC0__WAVEOUT__IO {EMIO} \
] [get_bd_cells ps]

# Route PS TTC0 channel 2 PWM out to KR260 carrier fan pin (A12) so Linux pwmfan works.
create_bd_cell -type ip -vlnv xilinx.com:ip:xlslice:1.0 fan_slice
set_property -dict [list \
    CONFIG.DIN_WIDTH {3} \
    CONFIG.DIN_FROM {2} \
    CONFIG.DIN_TO {2} \
] [get_bd_cells fan_slice]
create_bd_port -dir O -from 0 -to 0 fan_en_b
connect_bd_net [get_bd_pins ps/emio_ttc0_wave_o] [get_bd_pins fan_slice/Din]
connect_bd_net [get_bd_pins fan_slice/Dout] [get_bd_ports fan_en_b]

# Instantiate TrainStepKernel HLS IP (short cell name 'ts' keeps generated IP paths short).
create_bd_cell -type ip -vlnv xilinx.com:hls:TrainStepKernel:1.0 ts

# Wire AXI4-Lite control interface (PS -> TrainStepKernel).
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config { \
    Clk_master {Auto} \
    Clk_slave {Auto} \
    Clk_xbar {Auto} \
    Master {/ps/M_AXI_HPM0_FPD} \
    Slave {/ts/s_axi_control} \
    ddr_seg {Auto} \
    intc_ip {New AXI SmartConnect} \
    master_apm {0} \
} [get_bd_intf_pins ts/s_axi_control]

# Wire the 4 AXI4-Master ports to ZynqMP HP0 (prices), HP1 (cash_in), HP2
# (cash_out) and HP3 (64-byte model) on the shared 4 GB LPDDR4.
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config { \
    Clk_master {Auto} \
    Clk_slave {Auto} \
    Clk_xbar {Auto} \
    Master {/ts/m_axi_gmem_x} \
    Slave {/ps/S_AXI_HP0_FPD} \
    ddr_seg {Auto} \
    intc_ip {New AXI SmartConnect} \
    master_apm {0} \
} [get_bd_intf_pins ps/S_AXI_HP0_FPD]

apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config { \
    Clk_master {Auto} \
    Clk_slave {Auto} \
    Clk_xbar {Auto} \
    Master {/ts/m_axi_gmem_y} \
    Slave {/ps/S_AXI_HP1_FPD} \
    ddr_seg {Auto} \
    intc_ip {New AXI SmartConnect} \
    master_apm {0} \
} [get_bd_intf_pins ps/S_AXI_HP1_FPD]

apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config { \
    Clk_master {Auto} \
    Clk_slave {Auto} \
    Clk_xbar {Auto} \
    Master {/ts/m_axi_gmem_out} \
    Slave {/ps/S_AXI_HP2_FPD} \
    ddr_seg {Auto} \
    intc_ip {New AXI SmartConnect} \
    master_apm {0} \
} [get_bd_intf_pins ps/S_AXI_HP2_FPD]

apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config { \
    Clk_master {Auto} \
    Clk_slave {Auto} \
    Clk_xbar {Auto} \
    Master {/ts/m_axi_gmem_model} \
    Slave {/ps/S_AXI_HP3_FPD} \
    ddr_seg {Auto} \
    intc_ip {New AXI SmartConnect} \
    master_apm {0} \
} [get_bd_intf_pins ps/S_AXI_HP3_FPD]

# Pin s_axi_control base address to 0xA0000000 for deterministic host MMIO.
assign_bd_address
set ctrl_seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps/Data] -filter {NAME =~ *ts*}]
if {$ctrl_seg ne ""} {
    set_property offset 0xA0000000 $ctrl_seg
    set_property range 64K $ctrl_seg
}

validate_bd_design
save_bd_design

set bd_file [get_files bd.bd]
generate_target all $bd_file
make_wrapper -files $bd_file -top
set wrapper_file [file join $proj_dir "v.gen" "sources_1" "bd" "bd" "hdl" "bd_wrapper.v"]
add_files -norecurse $wrapper_file
add_files -fileset constrs_1 -norecurse [file join $script_dir "kr260_fan.xdc"]
set_property top bd_wrapper [current_fileset]
update_compile_order -fileset sources_1

# Run Synthesis, Implementation, and Bitstream Generation (.bit + .bin).
launch_runs synth_1 -jobs $jobs
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} {
    error "Vivado synthesis failed."
}

set_property STEPS.WRITE_BITSTREAM.ARGS.BIN_FILE true [get_runs impl_1]
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
    error "Vivado implementation / write_bitstream failed."
}

set bit_src [file join $proj_dir "v.runs" "impl_1" "bd_wrapper.bit"]
set bin_src [file join $proj_dir "v.runs" "impl_1" "bd_wrapper.bin"]
file copy -force $bit_src [file join $export_dir "lsm-fpga.bit"]
file copy -force $bin_src [file join $export_dir "lsm-fpga.bin"]

write_hw_platform -fixed -include_bit -force -file [file join $export_dir "lsm-fpga.xsa"]

puts "INFO: Vivado bitstream exported to $export_dir"
exit
