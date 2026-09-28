SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c
VIVADO ?= /home/yusen/opt/Xilinx/Vivado/2024.2/bin/vivado
PART ?= xc7a200tfbg484-3
JOBS ?= 4
ROOT := $(abspath ../..)
BUILD_DIR ?= $(ROOT)/.work/vivado_soc_xc7a200t_120mhz
FLOW := $(abspath run_xc7a200t_soc_120mhz.tcl)

.PHONY: synth clean
synth:
	mkdir -p "$(BUILD_DIR)"
	cd "$(BUILD_DIR)" && env XILINX_LOCAL_USER_DATA=no \
	  RDI_SESSION_INFO="$(ROOT)/.work/vivado_session:soc_xc7a200t_120mhz" \
	  "$(VIVADO)" -mode batch -notrace -journal vivado.jou \
	  -log vivado_internal.log -source "$(FLOW)" \
	  -tclargs "$(BUILD_DIR)" "$(PART)" "$(JOBS)" 2>&1 | tee vivado.log

clean:
	rm -rf "$(BUILD_DIR)"
