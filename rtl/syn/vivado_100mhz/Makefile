SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c

VIVADO ?= /home/yusen/opt/Xilinx/Vivado/2024.2/bin/vivado
PYTHON ?= python3
PROJECT_ROOT := $(abspath ../../..)
BUILD_DIR ?= $(PROJECT_ROOT)/.work/vivado_100mhz
TEMP_ROOT := $(PROJECT_ROOT)/.work/tmp
$(shell mkdir -p "$(TEMP_ROOT)")
export TMPDIR := $(TEMP_ROOT)
export TMP := $(TEMP_ROOT)
export TEMP := $(TEMP_ROOT)
PART ?= xc7a200tfbg484-3
PERIOD_NS ?= 10.000
JOBS ?= 1
VIVADO_SESSION_INFO ?= $(PROJECT_ROOT)/.work/vivado_session:$(notdir $(BUILD_DIR))

.PHONY: syn synth-only resume-route timing-dedup timing-dedup-synth clean

syn:
	mkdir -p "$(BUILD_DIR)"
	cd "$(BUILD_DIR)" && \
	env XILINX_LOCAL_USER_DATA=no \
		RDI_SESSION_INFO="$(VIVADO_SESSION_INFO)" \
	"$(VIVADO)" -mode batch -notrace \
		-journal vivado.jou \
		-log vivado_internal.log \
		-source "$(abspath run_vivado.tcl)" \
		-tclargs "." "$(PART)" "$(PERIOD_NS)" "$(JOBS)" \
		2>&1 | tee vivado.log
	$(MAKE) --no-print-directory timing-dedup \
		BUILD_DIR="$(BUILD_DIR)" PYTHON="$(PYTHON)"

synth-only:
	mkdir -p "$(BUILD_DIR)"
	cd "$(BUILD_DIR)" && \
	env XILINX_LOCAL_USER_DATA=no \
		RDI_SESSION_INFO="$(VIVADO_SESSION_INFO)" \
	"$(VIVADO)" -mode batch -notrace \
		-journal vivado_synth.jou \
		-log vivado_synth_internal.log \
		-source "$(abspath run_vivado.tcl)" \
		-tclargs "." "$(PART)" "$(PERIOD_NS)" "$(JOBS)" \
		post_synth_only \
		2>&1 | tee vivado_synth.log
	$(MAKE) --no-print-directory timing-dedup-synth \
		BUILD_DIR="$(BUILD_DIR)" PYTHON="$(PYTHON)"

resume-route:
	test -f "$(BUILD_DIR)/post_synth.dcp"
	cd "$(BUILD_DIR)" && \
	env XILINX_LOCAL_USER_DATA=no \
		RDI_SESSION_INFO="$(VIVADO_SESSION_INFO)" \
	"$(VIVADO)" -mode batch -notrace \
		-journal vivado_resume.jou \
		-log vivado_resume_internal.log \
		-source "$(abspath run_vivado.tcl)" \
		-tclargs "." "$(PART)" "$(PERIOD_NS)" "$(JOBS)" \
		post_synth_resume \
		2>&1 | tee vivado_resume.log
	$(MAKE) --no-print-directory timing-dedup \
		BUILD_DIR="$(BUILD_DIR)" PYTHON="$(PYTHON)"

timing-dedup-synth:
	"$(PYTHON)" "$(abspath dedup_vivado_timing_paths.py)" \
		--key-mode structural --top 100 \
		"$(BUILD_DIR)/timing_paths_setup_post_synth.rpt" \
		"$(BUILD_DIR)/timing_paths_hold_post_synth.rpt"

timing-dedup:
	"$(PYTHON)" "$(abspath dedup_vivado_timing_paths.py)" \
		--key-mode structural --top 100 \
		"$(BUILD_DIR)/timing_paths_setup_post_synth.rpt" \
		"$(BUILD_DIR)/timing_paths_hold_post_synth.rpt" \
		"$(BUILD_DIR)/timing_paths_setup_post_route.rpt" \
		"$(BUILD_DIR)/timing_paths_hold_post_route.rpt"

clean:
	rm -rf "$(BUILD_DIR)"
	rm -rf .Xil
	rm -f vivado.jou vivado.log vivado_*.backup.jou \
		vivado_*.backup.log vivado_pid*.str
