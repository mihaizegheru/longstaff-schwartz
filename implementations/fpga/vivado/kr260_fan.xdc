# Kria KR260 carrier cooling fan PWM (PS TTC0 channel 2 EMIO -> XCK26 Bank 45 A12).
# Lets Linux's pwmfan / fancontrol regulate fan speed safely by temperature instead
# of falling back to the carrier board's 100% fail-safe pull-up.
set_property PACKAGE_PIN A12 [get_ports {fan_en_b[0]}]
set_property IOSTANDARD LVCMOS33 [get_ports {fan_en_b[0]}]
set_property SLEW SLOW [get_ports {fan_en_b[0]}]
set_property DRIVE 4 [get_ports {fan_en_b[0]}]
