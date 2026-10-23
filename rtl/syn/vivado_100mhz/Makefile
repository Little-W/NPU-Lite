SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c

VIVADO ?= vivado
PYTHON ?= python3
PROJECT_ROOT := $(abspath ../../..)
BUILD_DIR ?= $(PROJECT_ROOT)/.work/vivado_$(PART)_200mhz
TEMP_ROOT := $(PROJECT_ROOT)/.work/tmp
$(shell mkdir -p "$(TEMP_ROOT)")
export TMPDIR := $(TEMP_ROOT)
export TMP := $(TEMP_ROOT)
export TEMP := $(TEMP_ROOT)
PART ?= $(strip $(shell cat "$(PROJECT_ROOT)/soc/vivado/fpga_target.part"))
PERIOD_NS ?= 5.000
JOBS ?= 2
VIVADO_SESSION_INFO ?= $(PROJECT_ROOT)/.work/vivado_session:$(notdir $(BUILD_DIR))

.PHONY: syn synth-only resume-route timing-dedup timing-dedup-synth complex-exp-ooc \
	group-requant-final-rne-ooc group-requant-final-rne-ooc-ab clean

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

complex-exp-ooc:
	mkdir -p "$(BUILD_DIR)/complex_exp"
	"$(VIVADO)" -mode batch -notrace -nojournal -nolog \
		-source "$(abspath complex_exp_ooc.tcl)" \
		-tclargs "$(BUILD_DIR)/complex_exp" "$(PART)" "$(PERIOD_NS)" "$(JOBS)" 16 \
		2>&1 | tee "$(BUILD_DIR)/complex_exp/vivado.log"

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

# Isolated GROUP_REQUANT final-RNE measurement. The A/B target freezes the committed
# source as baseline and the current worktree source as candidate, and runs
# both with identical part, clock and synthesis settings.
RNE_SOURCE ?= $(PROJECT_ROOT)/rtl/engines/matrix/group_requant/datapath/npu_matrix_group_requant_final_rne.sv
RNE_BASELINE_SOURCE := $(BUILD_DIR)/group_requant_final_rne_baseline.sv
RNE_CANDIDATE_SOURCE := $(BUILD_DIR)/group_requant_final_rne_candidate.sv
RNE_BASELINE_BUILD := $(BUILD_DIR)/baseline
RNE_CANDIDATE_BUILD := $(BUILD_DIR)/candidate

group-requant-final-rne-ooc:
	mkdir -p "$(BUILD_DIR)"
	"$(VIVADO)" -mode batch -notrace \
		-source "$(abspath matrix_group_requant_final_rne_ooc.tcl)" \
		-tclargs "$(RNE_SOURCE)" "$(BUILD_DIR)" "$(PART)" "$(PERIOD_NS)" "$(JOBS)" \
		2>&1 | tee "$(BUILD_DIR)/vivado.log"

group-requant-final-rne-ooc-ab:
	mkdir -p "$(BUILD_DIR)"
	git -C "$(PROJECT_ROOT)" show HEAD:rtl/engines/matrix/group_requant/datapath/npu_matrix_group_requant_final_rne.sv > "$(RNE_BASELINE_SOURCE)"
	cp "$(RNE_SOURCE)" "$(RNE_CANDIDATE_SOURCE)"
	$(MAKE) --no-print-directory group-requant-final-rne-ooc \
		BUILD_DIR="$(RNE_BASELINE_BUILD)" RNE_SOURCE="$(RNE_BASELINE_SOURCE)"
	$(MAKE) --no-print-directory group-requant-final-rne-ooc \
		BUILD_DIR="$(RNE_CANDIDATE_BUILD)" RNE_SOURCE="$(RNE_CANDIDATE_SOURCE)"

clean:
	rm -rf "$(BUILD_DIR)"
	rm -rf .Xil
	rm -f vivado.jou vivado.log vivado_*.backup.jou \
		vivado_*.backup.log vivado_pid*.str

# 独立算术组件的功能规模可选；其结果不能替代完整 NPU 的 OOC。
MIXED_FMA_FP16_ELEMENTS ?= 4
MIXED_FMA_WORD_BUILD_DIR ?= $(BUILD_DIR)/mixed_fma_word_$(MIXED_FMA_FP16_ELEMENTS)
.PHONY: mixed-fma-word-ooc
mixed-fma-word-ooc:
	mkdir -p "$(MIXED_FMA_WORD_BUILD_DIR)"
	cd "$(MIXED_FMA_WORD_BUILD_DIR)" && \
	"$(VIVADO)" -mode batch -notrace -nojournal -log vivado.log \
		-source "$(abspath mixed_fma_word_ooc.tcl)" \
		-tclargs "." "$(PART)" "$(PERIOD_NS)" "$(MIXED_FMA_FP16_ELEMENTS)" "$(JOBS)"

# 默认 8×16 个 PE；每个 PE 为八个 W4A8 MAC，不改变现有整核默认阵列。
STREAM_TILE_ROWS ?= 8
STREAM_TILE_COLUMNS ?= 16
STREAM_TILE_BUILD_DIR ?= $(BUILD_DIR)/matrix_stream_tile_$(STREAM_TILE_ROWS)x$(STREAM_TILE_COLUMNS)
.PHONY: matrix-stream-tile-ooc
matrix-stream-tile-ooc:
	mkdir -p "$(STREAM_TILE_BUILD_DIR)"
	cd "$(STREAM_TILE_BUILD_DIR)" && \
	"$(VIVADO)" -mode batch -notrace -nojournal -log vivado.log \
		-source "$(abspath matrix_stream_tile_ooc.tcl)" \
		-tclargs "." "$(PART)" "$(PERIOD_NS)" "$(STREAM_TILE_ROWS)" "$(STREAM_TILE_COLUMNS)" "$(JOBS)"
