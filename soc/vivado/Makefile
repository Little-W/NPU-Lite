SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c
VIVADO ?= vivado
PART ?= $(strip $(shell cat "$(abspath ../..)/soc/vivado/fpga_target.part"))
JOBS ?= 2
SYNTH_DIRECTIVE ?= Default
TARGET_CLK_MHZ ?= 100
# generic explicitly enables all supported NPU paths; top preserves RTL defaults.
SOC_NPU_PROFILE ?= generic
# Internal DDR AXI ports belong to the board shell, not FPGA pads.
SOC_FPGA_SCOPE ?= soc_core
MATRIX_SCALAR_ENABLE ?= 0
# 0=generic legacy controller, 1=Qwen NORM-only controller, 2=stream-only
# (select only when the exported program replaces final NORM with RMS_A8).
COMPLEX_QWEN_PROFILE ?= 1
ICACHE_ENTRIES ?= 2048
DCACHE_ENTRIES ?= 4096
ENABLE_ICACHE ?= 0
ENABLE_DCACHE ?= 0
AXI_PINGPONG_MASTER_STAGES ?= 0
AXI_PINGPONG_SLAVE_STAGES ?= 0
NPU_L1_BYTES ?= 1048576
# Capacity affects cache hit rate only; preserve the full descriptor ABI.
# Word-organized replay RAM frees BRAM for NPU payload storage on A200.
NPU_DESC_CACHE_ENTRIES ?= 64
NPU_DESC_CONTEXT_W ?= 1728
NPU_MATRIX_MQR1_REQUANT_ENABLE ?= 1
ROOT := $(abspath ../..)
BUILD_DIR ?= $(ROOT)/.work/vivado_soc_$(PART)_$(TARGET_CLK_MHZ)mhz
FLOW := $(abspath run_xc7a200t_soc_120mhz.tcl)

.PHONY: synth clean
synth:
	mkdir -p "$(BUILD_DIR)"
	cd "$(BUILD_DIR)" && env XILINX_LOCAL_USER_DATA=no \
	  TARGET_CLK_MHZ="$(TARGET_CLK_MHZ)" SOC_NPU_PROFILE="$(SOC_NPU_PROFILE)" \
	  SOC_FPGA_SCOPE="$(SOC_FPGA_SCOPE)" \
	  RDI_SESSION_INFO="$(BUILD_DIR)/vivado_session" \
	  "$(VIVADO)" -mode batch -notrace -journal vivado.jou \
	  -log vivado_internal.log -source "$(FLOW)" \
	  -tclargs "$(BUILD_DIR)" "$(PART)" "$(JOBS)" "$(SYNTH_DIRECTIVE)" "$(MATRIX_SCALAR_ENABLE)" "$(COMPLEX_QWEN_PROFILE)" "$(ICACHE_ENTRIES)" "$(DCACHE_ENTRIES)" "$(NPU_L1_BYTES)" "$(NPU_DESC_CACHE_ENTRIES)" "$(NPU_MATRIX_MQR1_REQUANT_ENABLE)" "$(NPU_DESC_CONTEXT_W)" "$(ENABLE_ICACHE)" "$(ENABLE_DCACHE)" "$(AXI_PINGPONG_MASTER_STAGES)" "$(AXI_PINGPONG_SLAVE_STAGES)" 2>&1 | tee vivado.log

clean:
	rm -rf "$(BUILD_DIR)"
