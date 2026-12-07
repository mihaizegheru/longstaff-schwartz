# Automated Vivado batch script to integrate FitQuadraticKernel with the
# Zynq UltraScale+ MPSoC on Kria KR260 (xck26-sfvc784-2LV-c) and generate
# lsm-fpga.bit + lsm-fpga.bin (ready for 32-bit byte-swap to lsm-fpga.bit.bin).
#
# Invoked automatically by:
#   .\implementations\fpga\scripts\run_hls.ps1 -Mode bitstream

set script_dir [file dirname [file normalize [info script]]]
set fpga_dir [file normalize [file join $script_dir ".."]]
set ip_repo [file normalize [file join $fpga_dir "hls" "build" "p" "s" "impl" "ip"]]
set build_dir [file normalize [file join $script_dir "build"]]
set proj_dir [file join $build_dir "v"]
set export_dir [file join $build_dir "export"]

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

file mkdir $build_dir
file mkdir $export_dir

create_project -force lsm_kr260 $proj_dir -part $part

set_property ip_repo_paths [list $ip_repo] [current_project]
update_ip_catalog -rebuild

create_bd_design "lsm_bd"

# Instantiate Zynq UltraScale+ MPSoC (PS) with 200 MHz pl_clk0, control master, and 3 HP DDR slaves.
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e zynq_ultra_ps_e_0
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
    -config {apply_board_preset "0"} [get_bd_cells zynq_ultra_ps_e_0]

set_property -dict [list \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {200} \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} \
    CONFIG.PSU__USE__S_AXI_GP3 {1} \
    CONFIG.PSU__USE__S_AXI_GP4 {1} \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH {64} \
    CONFIG.PSU__SAXIGP3__DATA_WIDTH {64} \
    CONFIG.PSU__SAXIGP4__DATA_WIDTH {64} \
] [get_bd_cells zynq_ultra_ps_e_0]

# Instantiate FitQuadraticKernel HLS IP.
create_bd_cell -type ip -vlnv xilinx.com:hls:FitQuadraticKernel:1.0 fit_quadratic_0

# Wire AXI4-Lite control interface (PS -> FitQuadraticKernel).
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config { \
    Clk_master {Auto} \
    Clk_slave {Auto} \
    Clk_xbar {Auto} \
    Master {/zynq_ultra_ps_e_0/M_AXI_HPM0_FPD} \
    Slave {/fit_quadratic_0/s_axi_control} \
    ddr_seg {Auto} \
    intc_ip {New AXI SmartConnect} \
    master_apm {0} \
} [get_bd_intf_pins fit_quadratic_0/s_axi_control]

# Wire 3 separate AXI4-Master DMA ports to ZynqMP HP0, HP1, HP2 (shared 4 GB LPDDR4).
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config { \
    Clk_master {Auto} \
    Clk_slave {Auto} \
    Clk_xbar {Auto} \
    Master {/fit_quadratic_0/m_axi_gmem_x} \
    Slave {/zynq_ultra_ps_e_0/S_AXI_HP0_FPD} \
    ddr_seg {Auto} \
    intc_ip {New AXI SmartConnect} \
    master_apm {0} \
} [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP0_FPD]

apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config { \
    Clk_master {Auto} \
    Clk_slave {Auto} \
    Clk_xbar {Auto} \
    Master {/fit_quadratic_0/m_axi_gmem_y} \
    Slave {/zynq_ultra_ps_e_0/S_AXI_HP1_FPD} \
    ddr_seg {Auto} \
    intc_ip {New AXI SmartConnect} \
    master_apm {0} \
} [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP1_FPD]

apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config { \
    Clk_master {Auto} \
    Clk_slave {Auto} \
    Clk_xbar {Auto} \
    Master {/fit_quadratic_0/m_axi_gmem_out} \
    Slave {/zynq_ultra_ps_e_0/S_AXI_HP2_FPD} \
    ddr_seg {Auto} \
    intc_ip {New AXI SmartConnect} \
    master_apm {0} \
} [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP2_FPD]

# Pin s_axi_control base address to 0xA0000000 for deterministic host MMIO.
assign_bd_address
set ctrl_seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces zynq_ultra_ps_e_0/Data] -filter {NAME =~ *fit_quadratic_0*}]
if {$ctrl_seg ne ""} {
    set_property offset 0xA0000000 $ctrl_seg
    set_property range 64K $ctrl_seg
}

validate_bd_design
save_bd_design

set bd_file [get_files lsm_bd.bd]
generate_target all $bd_file
make_wrapper -files $bd_file -top
set wrapper_file [file join $proj_dir "lsm_kr260.gen" "sources_1" "bd" "lsm_bd" "hdl" "lsm_bd_wrapper.v"]
add_files -norecurse $wrapper_file
set_property top lsm_bd_wrapper [current_fileset]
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

set bit_src [file join $proj_dir "lsm_kr260.runs" "impl_1" "lsm_bd_wrapper.bit"]
set bin_src [file join $proj_dir "lsm_kr260.runs" "impl_1" "lsm_bd_wrapper.bin"]
file copy -force $bit_src [file join $export_dir "lsm-fpga.bit"]
file copy -force $bin_src [file join $export_dir "lsm-fpga.bin"]

write_hw_platform -fixed -include_bit -force -file [file join $export_dir "lsm-fpga.xsa"]

puts "INFO: Vivado bitstream exported to $export_dir"
exit
