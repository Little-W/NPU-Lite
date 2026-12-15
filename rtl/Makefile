VERILATOR ?= verilator
PROJECT_ROOT := $(abspath ..)
BUILD_DIR ?= $(PROJECT_ROOT)/.work/rtl_verilator
TEMP_ROOT := $(PROJECT_ROOT)/.work/tmp
$(shell mkdir -p "$(TEMP_ROOT)")
export TMPDIR := $(TEMP_ROOT)
export TMP := $(TEMP_ROOT)
export TEMP := $(TEMP_ROOT)
GEN_DIR ?= build_npu_rtl_verilator_gen
LARGE_TRANSFORMER_DIR := ../cmodel/examples/large_transformer
LARGE_TRANSFORMER_DATA := $(GEN_DIR)/large_transformer_e2e_data
LARGE_TRANSFORMER_PERF := $(BUILD_DIR)/large_transformer_e2e/performance.json
LARGE_TRANSFORMER_FINITE_L1_DATA := \
	$(GEN_DIR)/large_transformer_finite_l1_e2e_data
LARGE_TRANSFORMER_FINITE_L1_PERF := \
	$(BUILD_DIR)/large_transformer_finite_l1_e2e/performance.json
MILLION_TRANSFORMER_DIR := ../cmodel/examples/million_transformer
MILLION_TRANSFORMER_DATA := $(GEN_DIR)/million_transformer_e2e_data
MILLION_TRANSFORMER_PERF := \
	$(BUILD_DIR)/million_transformer_e2e/performance.json
LARGE_MATRIX_TRANSFORMER_DIR := \
	../cmodel/examples/large_matrix_transformer
LARGE_MATRIX_TRANSFORMER_DATA := \
	$(GEN_DIR)/large_matrix_transformer_e2e_data
LARGE_MATRIX_TRANSFORMER_PERF := \
	$(BUILD_DIR)/large_matrix_transformer_e2e/performance.json
TVM_LARGE_MATRIX_DATA := \
	$(GEN_DIR)/tvm_large_matrix_e2e_data
TVM_LARGE_MATRIX_PERF := \
	$(BUILD_DIR)/tvm_large_matrix_e2e/performance.json
RTL_VCS_BUILD ?= $(PROJECT_ROOT)/.work/rtl_vcs
TVM_LARGE_MATRIX_VCS_DIR := \
	$(RTL_VCS_BUILD)/tvm_large_matrix_e2e
TVM_LARGE_MATRIX_VCSV := \
	$(TVM_LARGE_MATRIX_VCS_DIR)/simv
TVM_LARGE_MATRIX_VCS_PERF := \
	$(TVM_LARGE_MATRIX_VCS_DIR)/performance.json
TVM_MODEL_RTL_ROOT ?= $(PROJECT_ROOT)/.work/tvm_model_rtl
TVM_MODEL_FIXTURES := $(TVM_MODEL_RTL_ROOT)/fixtures
TVM_MODEL_GEN := $(TVM_MODEL_RTL_ROOT)/rtl_gen
TVM_MODEL_BUILD := $(TVM_MODEL_RTL_ROOT)/rtl_build
TVM_MODEL_REPORTS := $(TVM_MODEL_RTL_ROOT)/reports
TVM_MODEL_NAMES := transformer rnn gru lstm cnn direct_gemm
TVM_PYTHONPATH := \
	$(PROJECT_ROOT)/.work/tvm_ffi_runtime:$(PROJECT_ROOT)/compiler/apache-tvm/python:$(PROJECT_ROOT)/compiler/tvm_backend:$(PROJECT_ROOT)/compiler/traditional:$(PROJECT_ROOT)/compiler
TVM_LD_LIBRARY_PATH := $(PROJECT_ROOT)/.work/tvm_build/lib
QWEN3_RTL_SIM_GEN ?= $(PROJECT_ROOT)/.work/qwen3_int8/rtl_sim_gen
QWEN3_RTL_SIM_LIB ?= $(PROJECT_ROOT)/.work/qwen3_int8/libqwen3_rtl_sim.so
QWEN3_RTL_SIMV ?= $(PROJECT_ROOT)/.work/qwen3_int8/qwen3_rtl_simv
QWEN3_RTL_SIMV_FGP ?= $(PROJECT_ROOT)/.work/qwen3_int8/qwen3_rtl_simv_fgp
QWEN3_RTL_SIM_GEN_FGP ?= $(PROJECT_ROOT)/.work/qwen3_int8/rtl_sim_gen_fgp
QWEN3_RTL_SIM_PROTOCOL := \
	../compiler/examples/qwen3_int8/qwen3_rtl_sim_protocol.hpp
QWEN3_RTL_SIM_BRIDGE := \
	../compiler/examples/qwen3_int8/qwen3_rtl_sim_vcs_bridge.cpp
QWEN3_RTL_SIM_PLATFORM := \
	../compiler/examples/qwen3_int8/qwen3_rtl_sim_vcs_platform.cpp
VCS ?= vcs
VCS_JOBS ?= $(shell nproc 2>/dev/null || echo 1)
VCS_RTL_SIM_FLAGS ?= -full64 -sverilog +rad -Mupdate -j$(VCS_JOBS) \
	-timescale=1ns/1ps +vcs+initreg+random \
	-CFLAGS "-std=c++17 -O3 -march=native -flto -DNDEBUG \
	-I$(abspath ../compiler/examples/qwen3_int8)" \
	-LDFLAGS "-O3 -flto"

# Do not use the host-wide ccache here.  A full or read-only cache makes an
# otherwise valid RTL build fail before the generated model is linked.
# GCC has also been observed to crash while compiling a large generated
# translation unit with Verilator's precompiled header forced in.  The header
# is still generated as a normal dependency, but it is not injected into each
# translation unit.
VERILATOR_MAKE_FLAGS := \
	OBJCACHE= \
	VK_PCH_I_FAST= \
	VK_PCH_I_SLOW=

# Historical local debug outputs created in this RTL directory. Keep this
# list explicit so clean cannot match unrelated directories outside this tree.
LOCAL_DEBUG_DIRS := \
	build_npu_rtl_verilator_gen \
	build_top_assert_split_b33a \
	build_top_env_ccache_7b12 \
	build_top_main_2stage_91e4 \
	build_top_main_new_c821 \
	build_top_nassert_split_6be0 \
	build_top_only_91af \
	build_top_only_noinline_d9f0 \
	build_top_only_o0_a2d8 \
	build_top_only_small_21d4 \
	engines/build_rtl_engines_fp32

PKG_SRCS := \
	npu_rtl_pkg.sv \
	common/npu_memory_bus_pkg.sv \
	engines/npu_engine_pkg.sv \
	engines/matrix/group_requant/datapath/npu_matrix_group_requant_scale_align_pkg.sv \
	engines/matrix/group_requant/datapath/npu_matrix_group_requant_store_pack_pkg.sv \
	engines/matrix/group_requant/descriptor/npu_matrix_group_requant_address_pkg.sv \
	engines/matrix/group_requant/descriptor/npu_matrix_group_requant_context_pkg.sv \
	engines/matrix/group_requant/control/npu_matrix_group_requant_control_pkg.sv \
	engines/complex/arithmetic/npu_complex_math_seq_pkg.sv \
	engines/complex/control/npu_complex_controller_pkg.sv \
	engines/complex/descriptor/npu_complex_desc_decode_pkg.sv \
	engines/complex/descriptor/npu_complex_validation_pkg.sv \
	engines/complex/control/npu_complex_register_write_pkg.sv \
	engines/complex/control/npu_complex_control_step_pkg.sv \
	engines/complex/descriptor/npu_complex_qparam_validation_pkg.sv \
	engines/complex/control/npu_complex_route_decode_pkg.sv \
	engines/complex/memory/npu_complex_mem_request_pkg.sv \
	engines/complex/memory/npu_complex_l1_route_pkg.sv \
	engines/complex/npu_complex_engine_partition_pkg.sv \
	engines/complex/streams/npu_complex_rms_a8_pkg.sv \
	engines/complex/arithmetic/npu_mixed_fma_helpers_pkg.sv \
	engines/complex/arithmetic/npu_complex_fma_lane_pkg.sv \
	engines/complex/arithmetic/npu_complex_quant_pair_pkg.sv \
	engines/complex/arithmetic/npu_complex_scaled_i16_pkg.sv \
	engines/complex/arithmetic/npu_complex_scaled_stream_pkg.sv \
	engines/dma/datapath/npu_dma_address_pkg.sv \
	engines/vector/npu_vector_controller_pkg.sv \
	engines/matrix/array/npu_matrix_parallel_pkg.sv \
	engines/matrix/direct/npu_matrix_direct_array_pkg.sv \
	engines/matrix/scalar/npu_matrix_scalar_pkg.sv \
	top/interconnect/npu_write_event_pkg.sv

# All engine packages precede wildcard module sources; some modules declare
# package enums in their port-adjacent state declarations during parsing.
ENGINE_PKG_SRCS := $(filter-out npu_rtl_pkg.sv engines/npu_engine_pkg.sv,$(PKG_SRCS))

CONTROL_CMD_FRONTEND_SRCS := \
	control/frontend/npu_program_sequencer_pkg.sv \
	control/frontend/npu_cmd_fifo_payload_ram.sv \
	control/frontend/npu_cmd_frontend.sv \
	control/frontend/npu_program_command_store.sv \
	control/frontend/npu_program_sequencer.sv
CONTROL_SCHEDULER_SRCS := \
	control/scheduler/npu_task_scheduler_pkg.sv \
	control/scheduler/npu_task_scheduler_partition_pkg.sv \
	control/frontend/npu_inline_desc_decode_pkg.sv \
	control/frontend/npu_inline_complex_desc_decode.sv \
	control/frontend/npu_inline_desc_decode.sv \
	control/frontend/npu_external_desc_loader.sv \
	control/scheduler/storage/npu_event_table_sync.sv \
	control/scheduler/storage/npu_task_cmd_sync_mem.sv \
	control/scheduler/storage/npu_task_desc_sync_mem.sv \
	control/scheduler/storage/npu_scheduler_status_ram.sv \
	control/scheduler/storage/npu_scheduler_result_ram.sv \
	control/scheduler/storage/npu_scheduler_result_store.sv \
	control/scheduler/lifecycle/npu_task_result_readback.sv \
	control/scheduler/lifecycle/npu_task_engine_completion.sv \
	control/scheduler/dispatch/npu_task_scheduler_oldest_scan.sv \
	control/scheduler/dispatch/npu_task_scheduler_dispatch_scan.sv \
	control/scheduler/lifecycle/npu_task_fence_scan.sv \
	control/scheduler/admission/npu_task_event_admission_check.sv \
	control/scheduler/admission/npu_task_event_write_arbiter.sv \
	control/scheduler/lifecycle/npu_task_scheduler_control_transaction.sv \
	control/scheduler/admission/npu_task_scheduler_event_admission.sv \
	control/scheduler/dispatch/npu_task_scheduler_dispatch_frontend.sv \
	control/scheduler/lifecycle/npu_task_scheduler_lifecycle.sv \
	control/scheduler/npu_task_scheduler.sv
CONTROL_SYSTEM_SRCS := \
	control/system/npu_lsc.sv \
	control/system/npu_numeric_monitor.sv \
	control/system/npu_crg.sv \
	control/system/npu_wdt.sv
CONTROL_SRCS := $(CONTROL_CMD_FRONTEND_SRCS) \
	$(CONTROL_SCHEDULER_SRCS) $(CONTROL_SYSTEM_SRCS)
COMMON_SRCS := $(filter-out $(PKG_SRCS),$(wildcard common/*.sv))
MEMORY_SRCS  := $(filter-out memory/tb_%.sv,$(wildcard memory/*.sv))
# Keep the source tree grouped by function.  The complete design and all
# top-level checks use these canonical subdirectories directly.
# Recursive discovery retains the new responsibility directories. Packages stay
# in the explicit dependency order above; benches are not production sources.
rwildcard = $(foreach d,$(wildcard $1*),$(call rwildcard,$d/,$2) $(filter $(subst *,%,$2),$d))
ENGINE_SRCS  := \
	$(filter-out $(ENGINE_PKG_SRCS),$(call rwildcard,engines/complex/,*.sv)) \
	$(filter-out $(ENGINE_PKG_SRCS),$(call rwildcard,engines/dma/,*.sv)) \
	$(filter-out $(ENGINE_PKG_SRCS),$(call rwildcard,engines/matrix/,*.sv)) \
	$(call rwildcard,engines/context/,*.sv) \
	$(filter-out $(ENGINE_PKG_SRCS),$(call rwildcard,engines/vector/,*.sv))
TOP_SRCS     := $(filter-out top/tb/%.sv top/interconnect/npu_write_event_pkg.sv,$(call rwildcard,top/,*.sv))

RTL_SRCS := $(PKG_SRCS) \
	$(COMMON_SRCS) $(CONTROL_SRCS) $(MEMORY_SRCS) $(ENGINE_SRCS) $(TOP_SRCS)

VERILATOR_COMMON := \
	--sv \
	--timing \
	--assert \
	-Wall \
	-Wno-fatal \
	-Wno-DECLFILENAME \
	-Wno-TIMESCALEMOD \
	-I. \
	-Icommon \
	-Icontrol \
	-Icontrol/frontend \
	-Icontrol/scheduler \
	-Icontrol/system \
	-Imemory \
	-Iengines \
	-Itop

VERILATOR_SIM := $(VERILATOR_COMMON) \
	--x-initial 0 \
	--output-split 10000 \
	--output-split-cfuncs 5000

MIF_TELEMETRY_DEFINE := -DNPU_MIF_TELEMETRY

# The model-only build excludes the default smoke-test initial block. Its
# shared declarations remain in the source so both modes use the same AXI
# tasks and DUT wiring.
VERILATOR_TRANSFORMER := $(VERILATOR_SIM) \
	-Wno-UNUSEDSIGNAL \
	-Wno-UNUSEDPARAM

.PHONY: all lint module-line-audit ram-attribute-check fixture-generator-test control-test \
	program-sequencer-test \
	external-desc-integration-test \
	external-desc-context-narrow-test \
	mif-arbiter-test mif-request-arbiter-wrapper-test mif-read-lookahead-test \
	scheduler-dispatch-prefetch-test \
	scheduler-param-test \
	scheduler-result-store-test \
	scheduler-dual-matrix-test \
	memory-test l1-bank-test mv-bank-test math-reference-test complex-input-cache-test frontend-test \
	engine-test outer-pe-test direct-array-test module-test system-test transformer-e2e \
	matrix-stream-test \
	large-transformer-e2e large-transformer-finite-l1-e2e \
	million-transformer-fixture \
	million-transformer-verilate million-transformer-e2e \
	large-matrix-transformer-fixture \
	large-matrix-transformer-verilate \
	large-matrix-transformer-e2e \
	tvm-large-matrix-fixture \
	tvm-large-matrix-verilate \
	tvm-large-matrix-dpi-reference \
	tvm-large-matrix-e2e \
	tvm-large-matrix-vcs-build \
	tvm-large-matrix-vcs-e2e \
	tvm-model-fixtures \
	tvm-models-verilate \
	tvm-model-transformer-e2e \
	tvm-model-rnn-e2e \
	tvm-model-gru-e2e \
	tvm-model-lstm-e2e \
	tvm-model-cnn-e2e \
	tvm-models-e2e \
	qwen3-rtl-sim-plugin qwen3-rtl-sim-fgp \
	multiwidth-reuse-test test clean

all: test

$(QWEN3_RTL_SIMV_FGP): QWEN3_RTL_SIM_GEN := $(QWEN3_RTL_SIM_GEN_FGP)
$(QWEN3_RTL_SIMV_FGP): VCS_RTL_SIM_EXTRA_FLAGS := -fgp

$(QWEN3_RTL_SIMV) $(QWEN3_RTL_SIMV_FGP): $(RTL_SRCS) \
		tb/npu_rtl_dpi_axi_memory.sv tb/npu_rtl_runtime_wrapper.sv \
		tb/tb_qwen3_rtl_sim_vcs.sv $(QWEN3_RTL_SIM_BRIDGE) \
		$(QWEN3_RTL_SIM_PROTOCOL)
	mkdir -p $(QWEN3_RTL_SIM_GEN)
	cd $(QWEN3_RTL_SIM_GEN) && $(VCS) $(VCS_RTL_SIM_FLAGS) $(VCS_RTL_SIM_EXTRA_FLAGS) \
		+incdir+$(abspath .) \
		+incdir+$(abspath control) \
		+incdir+$(abspath memory) \
		+incdir+$(abspath engines) \
		+incdir+$(abspath top) \
		-top tb_qwen3_rtl_sim_vcs \
		$(abspath $(RTL_SRCS)) \
		$(abspath tb/npu_rtl_dpi_axi_memory.sv) \
		$(abspath tb/npu_rtl_runtime_wrapper.sv) \
		$(abspath tb/tb_qwen3_rtl_sim_vcs.sv) \
		$(abspath $(QWEN3_RTL_SIM_BRIDGE)) \
		-o $@

$(QWEN3_RTL_SIM_LIB): \
		$(QWEN3_RTL_SIMV) $(QWEN3_RTL_SIM_PLATFORM) \
		$(QWEN3_RTL_SIM_PROTOCOL)
	mkdir -p $(dir $(QWEN3_RTL_SIM_LIB))
	$(CXX) -std=c++17 -O3 -march=native -flto -DNDEBUG \
		-fPIC -shared -Wall -Wextra -Werror -Wpedantic \
		-I../driver/include \
		-I../compiler/examples/qwen3_int8 \
		$(QWEN3_RTL_SIM_PLATFORM) \
		-pthread -o $(QWEN3_RTL_SIM_LIB)

qwen3-rtl-sim-plugin: $(QWEN3_RTL_SIMV) $(QWEN3_RTL_SIM_LIB)

qwen3-rtl-sim-fgp: $(QWEN3_RTL_SIMV_FGP) $(QWEN3_RTL_SIM_LIB)

ram-attribute-check:
	# Reject large distributed RAM; allow the 2-Kibit QACT table and the non-SoC asynchronous fallback of the byte lookup helper.
	! rg -n 'ram_style[[:space:]]*=[[:space:]]*"distributed"' --glob '*.sv' . | \
		rg -v 'npu_complex_controller\.sv:.*qact_lut_q' | \
		rg -v 'npu_byte_lookup_table\.sv:.*payload_q'

lint: ram-attribute-check
	$(VERILATOR) --lint-only $(VERILATOR_COMMON) --top-module npu_single_core_top $(RTL_SRCS)

module-line-audit:
	python3 tools/check_module_line_limit.py --root $(PROJECT_ROOT)/rtl --limit 1000

fixture-generator-test:
	python3 -m unittest discover -s tb/models -p 'test_*.py'

control-test: program-sequencer-test external-desc-integration-test \
	scheduler-dispatch-prefetch-test scheduler-param-test \
	scheduler-result-store-test \
	scheduler-dual-matrix-test
	mkdir -p $(GEN_DIR)/control_cmd_frontend
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		--top-module tb_cmd_frontend_smoke \
		-Mdir $(GEN_DIR)/control_cmd_frontend \
		-o Vtb_cmd_frontend_smoke \
		npu_rtl_pkg.sv \
		$(CONTROL_CMD_FRONTEND_SRCS) \
		control/tb/frontend/tb_cmd_frontend_smoke.sv
	mkdir -p $(BUILD_DIR)/control_cmd_frontend
	cp -a $(GEN_DIR)/control_cmd_frontend/. \
		$(BUILD_DIR)/control_cmd_frontend/
	$(MAKE) -C $(BUILD_DIR)/control_cmd_frontend \
		-f Vtb_cmd_frontend_smoke.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/control_cmd_frontend/Vtb_cmd_frontend_smoke
	mkdir -p $(GEN_DIR)/control_lsc_crg_wdt
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		--top-module tb_lsc_crg_wdt_smoke \
		-Mdir $(GEN_DIR)/control_lsc_crg_wdt \
		-o Vtb_lsc_crg_wdt_smoke \
		npu_rtl_pkg.sv \
		$(CONTROL_SYSTEM_SRCS) \
		control/tb/system/tb_lsc_crg_wdt_smoke.sv
	mkdir -p $(BUILD_DIR)/control_lsc_crg_wdt
	cp -a $(GEN_DIR)/control_lsc_crg_wdt/. \
		$(BUILD_DIR)/control_lsc_crg_wdt/
	$(MAKE) -C $(BUILD_DIR)/control_lsc_crg_wdt \
		-f Vtb_lsc_crg_wdt_smoke.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/control_lsc_crg_wdt/Vtb_lsc_crg_wdt_smoke
	mkdir -p $(GEN_DIR)/control_scheduler
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		--top-module tb_scheduler_ctl_smoke \
		-Mdir $(GEN_DIR)/control_scheduler \
		-o Vtb_scheduler_ctl_smoke \
		npu_rtl_pkg.sv \
		$(CONTROL_SCHEDULER_SRCS) \
		control/tb/scheduler/tb_scheduler_ctl_smoke.sv
	mkdir -p $(BUILD_DIR)/control_scheduler
	cp -a $(GEN_DIR)/control_scheduler/. $(BUILD_DIR)/control_scheduler/
	$(MAKE) -C $(BUILD_DIR)/control_scheduler \
		-f Vtb_scheduler_ctl_smoke.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/control_scheduler/Vtb_scheduler_ctl_smoke
	mkdir -p $(GEN_DIR)/control_scheduler_join_fence
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		-Wno-MULTIDRIVEN \
		-Wno-SYNCASYNCNET \
		--top-module tb_scheduler_join_fence \
		-Mdir $(GEN_DIR)/control_scheduler_join_fence \
		-o Vtb_scheduler_join_fence \
		npu_rtl_pkg.sv \
		$(CONTROL_SCHEDULER_SRCS) \
		control/tb/scheduler/tb_scheduler_join_fence.sv
	mkdir -p $(BUILD_DIR)/control_scheduler_join_fence
	cp -a $(GEN_DIR)/control_scheduler_join_fence/. \
		$(BUILD_DIR)/control_scheduler_join_fence/
	$(MAKE) -C $(BUILD_DIR)/control_scheduler_join_fence \
		-f Vtb_scheduler_join_fence.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/control_scheduler_join_fence/Vtb_scheduler_join_fence
	mkdir -p $(GEN_DIR)/control_inline_scheduler
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		--top-module tb_inline_scheduler_smoke \
		-Mdir $(GEN_DIR)/control_inline_scheduler \
		-o Vtb_inline_scheduler_smoke \
		npu_rtl_pkg.sv \
		$(CONTROL_SCHEDULER_SRCS) \
		control/tb/scheduler/tb_inline_scheduler_smoke.sv
	mkdir -p $(BUILD_DIR)/control_inline_scheduler
	cp -a $(GEN_DIR)/control_inline_scheduler/. \
		$(BUILD_DIR)/control_inline_scheduler/
	$(MAKE) -C $(BUILD_DIR)/control_inline_scheduler \
		-f Vtb_inline_scheduler_smoke.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/control_inline_scheduler/Vtb_inline_scheduler_smoke

program-sequencer-test:
	mkdir -p $(BUILD_DIR)/control_program_sequencer
	$(VERILATOR) --binary -j 2 $(VERILATOR_SIM) \
		--top-module tb_program_sequencer \
		--Mdir $(BUILD_DIR)/control_program_sequencer \
		npu_rtl_pkg.sv common/npu_sync_sdp_ram.sv \
		control/frontend/npu_program_sequencer_pkg.sv \
		control/frontend/npu_program_command_store.sv \
		control/frontend/npu_program_sequencer.sv \
		control/tb/frontend/tb_program_sequencer.sv
	$(BUILD_DIR)/control_program_sequencer/Vtb_program_sequencer

external-desc-integration-test:
	mkdir -p $(BUILD_DIR)/control_external_desc_integration
	$(VERILATOR) --binary -j 2 $(VERILATOR_SIM) \
		-Wno-MULTIDRIVEN \
		--top-module tb_external_desc_scheduler_integration \
		--Mdir $(BUILD_DIR)/control_external_desc_integration \
		npu_rtl_pkg.sv common/npu_sync_sdp_ram.sv \
		$(CONTROL_SCHEDULER_SRCS) \
		engines/matrix/group_requant/descriptor/npu_matrix_group_requant_desc_decode.sv \
		control/tb/scheduler/tb_external_desc_scheduler_integration.sv
	$(BUILD_DIR)/control_external_desc_integration/Vtb_external_desc_scheduler_integration

external-desc-context-narrow-test:
	mkdir -p $(BUILD_DIR)/control_external_desc_context_narrow
	$(VERILATOR) --binary -j 2 $(VERILATOR_SIM) \
		-Wno-MULTIDRIVEN -GDESC_CONTEXT_W=1728 \
		--top-module tb_external_desc_scheduler_integration \
		--Mdir $(BUILD_DIR)/control_external_desc_context_narrow \
		npu_rtl_pkg.sv common/npu_sync_sdp_ram.sv \
		$(CONTROL_SCHEDULER_SRCS) \
		engines/matrix/group_requant/descriptor/npu_matrix_group_requant_desc_decode.sv \
		control/tb/scheduler/tb_external_desc_scheduler_integration.sv
	$(BUILD_DIR)/control_external_desc_context_narrow/Vtb_external_desc_scheduler_integration

scheduler-dispatch-prefetch-test:
	mkdir -p $(GEN_DIR)/control_scheduler_dispatch_prefetch
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		--top-module tb_scheduler_dispatch_prefetch \
		-Mdir $(GEN_DIR)/control_scheduler_dispatch_prefetch \
		-o Vtb_scheduler_dispatch_prefetch \
		npu_rtl_pkg.sv \
		$(CONTROL_SCHEDULER_SRCS) \
		control/tb/scheduler/tb_scheduler_dispatch_prefetch.sv
	mkdir -p $(BUILD_DIR)/control_scheduler_dispatch_prefetch
	cp -a $(GEN_DIR)/control_scheduler_dispatch_prefetch/. \
		$(BUILD_DIR)/control_scheduler_dispatch_prefetch/
	$(MAKE) -C $(BUILD_DIR)/control_scheduler_dispatch_prefetch \
		-f Vtb_scheduler_dispatch_prefetch.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/control_scheduler_dispatch_prefetch/Vtb_scheduler_dispatch_prefetch

scheduler-param-test: scheduler-param-test-1 \
	scheduler-param-test-3 scheduler-param-test-5

scheduler-param-test-%:
	mkdir -p $(GEN_DIR)/control_scheduler_wait_scan_$*
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		--top-module tb_scheduler_wait_scan_param \
		-GTASK_SLOTS=$* \
		-Mdir $(GEN_DIR)/control_scheduler_wait_scan_$* \
		-o Vtb_scheduler_wait_scan_param \
		npu_rtl_pkg.sv \
		$(CONTROL_SCHEDULER_SRCS) \
		control/tb/scheduler/tb_scheduler_wait_scan_param.sv
	mkdir -p $(BUILD_DIR)/control_scheduler_wait_scan_$*
	cp -a $(GEN_DIR)/control_scheduler_wait_scan_$*/. \
		$(BUILD_DIR)/control_scheduler_wait_scan_$*/
	$(MAKE) -C $(BUILD_DIR)/control_scheduler_wait_scan_$* \
		-f Vtb_scheduler_wait_scan_param.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/control_scheduler_wait_scan_$*/Vtb_scheduler_wait_scan_param

scheduler-result-store-test:
	mkdir -p $(BUILD_DIR)/control_scheduler_result_store
	$(VERILATOR) --binary -j 2 $(VERILATOR_SIM) \
		--top-module tb_scheduler_result_store \
		--Mdir $(BUILD_DIR)/control_scheduler_result_store \
		npu_rtl_pkg.sv \
		control/scheduler/storage/npu_scheduler_status_ram.sv \
		control/scheduler/storage/npu_scheduler_result_ram.sv \
		control/scheduler/storage/npu_scheduler_result_store.sv \
		control/tb/scheduler/tb_scheduler_result_store.sv
	$(BUILD_DIR)/control_scheduler_result_store/Vtb_scheduler_result_store

scheduler-dual-matrix-test:
	mkdir -p $(GEN_DIR)/control_scheduler_dual_matrix
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		--top-module tb_scheduler_dual_matrix \
		-Mdir $(GEN_DIR)/control_scheduler_dual_matrix \
		-o Vtb_scheduler_dual_matrix \
		npu_rtl_pkg.sv \
		$(CONTROL_SCHEDULER_SRCS) \
		control/tb/scheduler/tb_scheduler_dual_matrix.sv
	mkdir -p $(BUILD_DIR)/control_scheduler_dual_matrix
	cp -a $(GEN_DIR)/control_scheduler_dual_matrix/. \
		$(BUILD_DIR)/control_scheduler_dual_matrix/
	$(MAKE) -C $(BUILD_DIR)/control_scheduler_dual_matrix \
		-f Vtb_scheduler_dual_matrix.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/control_scheduler_dual_matrix/Vtb_scheduler_dual_matrix

memory-test: mif-arbiter-test mif-request-arbiter-wrapper-test mif-read-lookahead-test mif-system-path-test
	mkdir -p $(GEN_DIR)/memory_smoke
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) $(MIF_TELEMETRY_DEFINE) \
		--top-module tb_memory_smoke \
		-Mdir $(GEN_DIR)/memory_smoke \
		-o Vtb_memory_smoke \
		npu_rtl_pkg.sv \
		common/npu_sync_sdp_ram.sv \
		common/npu_sync_fifo.sv \
		memory/npu_l1_bank_arbiter.sv memory/npu_l1buf.sv \
		memory/npu_axi_mif_master.sv \
		memory/tb_memory_smoke.sv
	mkdir -p $(BUILD_DIR)/memory_smoke
	cp -a $(GEN_DIR)/memory_smoke/. $(BUILD_DIR)/memory_smoke/
	$(MAKE) -C $(BUILD_DIR)/memory_smoke \
		-f Vtb_memory_smoke.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/memory_smoke/Vtb_memory_smoke

mif-arbiter-test:
	mkdir -p $(BUILD_DIR)/mif_arbiter
	$(VERILATOR) --binary -j 2 $(VERILATOR_SIM) $(MIF_TELEMETRY_DEFINE) \
		--top-module tb_npu_mif_arbiter \
		--Mdir $(BUILD_DIR)/mif_arbiter \
		npu_rtl_pkg.sv memory/npu_mif_arbiter.sv \
		memory/tb_npu_mif_arbiter.sv
	$(BUILD_DIR)/mif_arbiter/Vtb_npu_mif_arbiter

mif-request-arbiter-wrapper-test:
	mkdir -p $(BUILD_DIR)/mif_request_arbiter
	$(VERILATOR) --binary -j 2 $(VERILATOR_SIM) \
		--top-module tb_npu_mif_request_arbiter \
		--Mdir $(BUILD_DIR)/mif_request_arbiter \
		npu_rtl_pkg.sv memory/npu_mif_arbiter.sv \
		top/interconnect/npu_mif_request_arbiter.sv \
		top/tb/tb_npu_mif_request_arbiter.sv
	$(BUILD_DIR)/mif_request_arbiter/Vtb_npu_mif_request_arbiter

mif-read-lookahead-test:
	mkdir -p $(BUILD_DIR)/mif_read_lookahead
	$(VERILATOR) --binary -j 2 $(VERILATOR_SIM) $(MIF_TELEMETRY_DEFINE) \
		--top-module tb_npu_axi_mif_read_lookahead \
		--Mdir $(BUILD_DIR)/mif_read_lookahead \
		npu_rtl_pkg.sv memory/npu_axi_mif_master.sv \
		memory/tb_npu_axi_mif_read_lookahead.sv
	$(BUILD_DIR)/mif_read_lookahead/Vtb_npu_axi_mif_read_lookahead

.PHONY: mif-system-path-test
mif-system-path-test:
	mkdir -p $(BUILD_DIR)/mif_system_path
	$(VERILATOR) --binary -j 2 $(VERILATOR_SIM) \
		--top-module tb_npu_mif_system_path \
		--Mdir $(BUILD_DIR)/mif_system_path \
		npu_rtl_pkg.sv common/npu_sync_sdp_ram.sv common/npu_sync_fifo.sv \
		memory/npu_mif_arbiter.sv memory/npu_axi_mif_master.sv \
		top/interconnect/npu_mif_request_arbiter.sv \
		top/interconnect/npu_mif_system_path.sv \
		tb/tb_axi_memory_model.sv top/tb/tb_npu_mif_system_path.sv
	$(BUILD_DIR)/mif_system_path/Vtb_npu_mif_system_path

l1-bank-test: l1-panel-address-test l1-panel-address-aligned-test
	mkdir -p $(BUILD_DIR)/l1_bank_parallel
	$(VERILATOR) --binary -j 4 $(VERILATOR_SIM) \
		--top-module tb_l1_bank_parallel \
		-Mdir $(BUILD_DIR)/l1_bank_parallel \
		-MAKEFLAGS "OBJCACHE= OPT_FAST=-O2 OPT_SLOW=-O0" \
		npu_rtl_pkg.sv common/npu_sync_sdp_ram.sv common/npu_sync_fifo.sv memory/npu_l1_bank_arbiter.sv memory/npu_l1buf.sv memory/tb_l1_bank_parallel.sv
	$(BUILD_DIR)/l1_bank_parallel/Vtb_l1_bank_parallel

.PHONY: l1-panel-address-test
l1-panel-address-test:
	mkdir -p $(BUILD_DIR)/l1_panel_address
	$(VERILATOR) --binary -j 2 $(VERILATOR_SIM) \
		--top-module tb_l1_panel_address \
		--Mdir $(BUILD_DIR)/l1_panel_address \
		-MAKEFLAGS "OBJCACHE= OPT_FAST=-O2 OPT_SLOW=-O0" \
		npu_rtl_pkg.sv common/npu_sync_sdp_ram.sv common/npu_sync_fifo.sv memory/npu_l1_bank_arbiter.sv memory/npu_l1buf.sv memory/tb_l1_panel_address.sv
	$(BUILD_DIR)/l1_panel_address/Vtb_l1_panel_address

.PHONY: l1-panel-address-aligned-test
l1-panel-address-aligned-test:
	mkdir -p $(BUILD_DIR)/l1_panel_address_aligned
	$(VERILATOR) --binary --timing --top-module tb_l1_panel_address -GPANEL_BC_64B_ALIGNED=1 \
		--Mdir $(BUILD_DIR)/l1_panel_address_aligned \
		-Wno-fatal -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC \
		npu_rtl_pkg.sv common/npu_sync_sdp_ram.sv common/npu_sync_fifo.sv memory/npu_l1_bank_arbiter.sv memory/npu_l1buf.sv memory/tb_l1_panel_address.sv
	$(BUILD_DIR)/l1_panel_address_aligned/Vtb_l1_panel_address

mv-bank-test:
	mkdir -p $(BUILD_DIR)/mv_bank_parallel
	$(VERILATOR) --binary -j 4 $(VERILATOR_SIM) \
		--top-module tb_mv_bank_parallel -Mdir $(BUILD_DIR)/mv_bank_parallel \
		-MAKEFLAGS "OBJCACHE= OPT_FAST=-O2 OPT_SLOW=-O0" \
		npu_rtl_pkg.sv common/npu_sync_sdp_ram.sv common/npu_sync_fifo.sv memory/npu_l1_bank_arbiter.sv memory/npu_l1buf.sv \
		engines/context/npu_mv_bypass_cache.sv \
		engines/context/npu_mv_l1_request_fifo.sv \
		engines/context/npu_mv_memory_path.sv engines/tb/tb_mv_bank_parallel.sv
	$(BUILD_DIR)/mv_bank_parallel/Vtb_mv_bank_parallel

math-reference-test:
	mkdir -p $(GEN_DIR)/math_reference
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		-Wno-UNUSEDPARAM \
		--top-module tb_npu_math_reference \
		--Mdir $(GEN_DIR)/math_reference \
		-o Vtb_npu_math_reference \
		engines/npu_engine_pkg.sv \
		engines/complex/arithmetic/npu_fp32_add_pipeline.sv \
		engines/complex/arithmetic/npu_fp32_mul_pipeline.sv \
		engines/complex/arithmetic/npu_complex_math_seq_pkg.sv \
		engines/complex/arithmetic/npu_complex_exp_reduce_pipeline.sv \
		engines/complex/arithmetic/npu_complex_exp_polynomial_stage.sv \
		engines/complex/arithmetic/npu_complex_exp_pipeline.sv \
		common/npu_sync_sdp_ram.sv common/npu_sync_fifo.sv \
		engines/complex/arithmetic/npu_complex_i32_to_fp32_seq.sv \
		engines/complex/arithmetic/npu_complex_math_seq.sv \
		engines/complex/arithmetic/npu_complex_math_dispatch.sv \
		tb/tb_npu_math_reference.sv
	mkdir -p $(BUILD_DIR)/math_reference
	cp -a $(GEN_DIR)/math_reference/. $(BUILD_DIR)/math_reference/
	$(MAKE) -C $(BUILD_DIR)/math_reference \
		-f Vtb_npu_math_reference.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/math_reference/Vtb_npu_math_reference

frontend-test:
	mkdir -p $(GEN_DIR)/module_frontend
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		--top-module tb_npu_axi_slave_frontend \
		-Mdir $(GEN_DIR)/module_frontend \
		-o Vtb_npu_axi_slave_frontend \
		common/npu_sync_sdp_ram.sv common/npu_sync_fifo.sv \
		top/axi/npu_axi_slave_sync_ram.sv \
		top/axi/npu_axi_slave_frontend.sv \
		tb/tb_npu_axi_slave_frontend.sv
	mkdir -p $(BUILD_DIR)/module_frontend
	cp -a $(GEN_DIR)/module_frontend/. $(BUILD_DIR)/module_frontend/
	$(MAKE) -C $(BUILD_DIR)/module_frontend \
		-f Vtb_npu_axi_slave_frontend.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/module_frontend/Vtb_npu_axi_slave_frontend

engine-test:
	mkdir -p $(GEN_DIR)/module_engines
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		--top-module tb_npu_engines \
		-Mdir $(GEN_DIR)/module_engines \
		-o Vtb_npu_engines \
		$(RTL_SRCS) \
		tb/tb_npu_engines.sv
	mkdir -p $(BUILD_DIR)/module_engines
	cp -a $(GEN_DIR)/module_engines/. $(BUILD_DIR)/module_engines/
	$(MAKE) -C $(BUILD_DIR)/module_engines \
		-f Vtb_npu_engines.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/module_engines/Vtb_npu_engines

outer-pe-test:
	$(MAKE) -C engines -j1 \
		OBJ_ROOT=$(abspath $(GEN_DIR)/outer_pe/engines) \
		outer-pe-packed

direct-array-test:
	mkdir -p $(GEN_DIR)/direct_array
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		--output-split 1000000000 --output-split-cfuncs 500000000 \
		-Wno-UNUSEDPARAM \
		--top-module tb_npu_matrix_direct_array_engine \
		-Mdir $(GEN_DIR)/direct_array \
		-o Vtb_npu_matrix_direct_array_engine \
		engines/npu_engine_pkg.sv \
		common/npu_sync_sdp_ram.sv \
		common/npu_sync_fifo.sv \
		engines/matrix/array/npu_matrix_base_mul4x8.sv \
		engines/matrix/array/npu_matrix_segmented_adder64.sv \
		engines/matrix/array/npu_matrix_outer_pe.sv \
		engines/matrix/array/npu_matrix_parallel_pkg.sv engines/matrix/array/npu_matrix_parallel_pe_bank.sv engines/matrix/array/npu_matrix_time_multiplexed_array.sv engines/matrix/array/npu_reconfigurable_matrix_vector_array.sv \
		engines/matrix/direct/npu_matrix_result_tile_store.sv \
  engines/matrix/direct/npu_matrix_direct_array_datapath.sv \
		engines/matrix/direct/npu_matrix_requant_pipeline.sv \
		engines/matrix/direct/npu_matrix_direct_array_pkg.sv \
		engines/matrix/direct/npu_matrix_direct_command_geometry.sv \
		engines/matrix/direct/npu_matrix_direct_command_config.sv \
		engines/matrix/direct/npu_matrix_direct_requant_issue.sv \
		engines/matrix/direct/npu_matrix_direct_l1_interface.sv \
		engines/matrix/direct/npu_matrix_direct_array_status.sv \
		engines/matrix/direct/npu_matrix_direct_quant_output_pack.sv \
		engines/matrix/direct/npu_matrix_direct_profile_store.sv \
		engines/matrix/direct/npu_matrix_direct_array_controller.sv \
	common/npu_signed_byte_sum_pipeline.sv \
		engines/matrix/tiles/npu_matrix_plane_reduce_pipeline.sv engines/matrix/memory/npu_matrix_parallel_group_buffer.sv engines/matrix/memory/npu_matrix_parallel_group_feeder.sv engines/matrix/tiles/npu_matrix_parallel_row_merge.sv \
	engines/matrix/memory/npu_matrix_parallel_tile_buffer.sv \
	engines/matrix/direct/npu_matrix_parallel_tile_decode.sv \
	engines/matrix/direct/npu_matrix_parallel_tile_engine.sv \
	engines/matrix/direct/npu_matrix_parallel_execution.sv \
	engines/matrix/direct/npu_matrix_direct_array_engine.sv \
		engines/tb/npu_pipelined_memory_model.sv \
		engines/tb/tb_npu_matrix_direct_array_engine.sv
	mkdir -p $(BUILD_DIR)/direct_array
	cp -a $(GEN_DIR)/direct_array/. $(BUILD_DIR)/direct_array/
	$(MAKE) -C $(BUILD_DIR)/direct_array \
		-f Vtb_npu_matrix_direct_array_engine.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/direct_array/Vtb_npu_matrix_direct_array_engine
	$(BUILD_DIR)/direct_array/Vtb_npu_matrix_direct_array_engine +panel_gaps

DIRECT_L1_PHYSICAL_PE_COUNT ?= 4
DIRECT_L1_BANKS ?= 4
.PHONY: direct-l1-test
direct-l1-test:
	mkdir -p $(BUILD_DIR)/direct_l1
	$(VERILATOR) --binary -j 2 $(VERILATOR_SIM) \
		-Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
		--output-split 10000 --output-split-cfuncs 5000 \
		--top-module tb_npu_matrix_direct_l1 \
		-GPHYSICAL_PE_COUNT=$(DIRECT_L1_PHYSICAL_PE_COUNT) -GBANKS=$(DIRECT_L1_BANKS) \
		--Mdir $(BUILD_DIR)/direct_l1 \
		-o Vtb_npu_matrix_direct_l1 \
		npu_rtl_pkg.sv \
		engines/npu_engine_pkg.sv \
		common/npu_sync_sdp_ram.sv \
		common/npu_sync_fifo.sv \
		memory/npu_l1_bank_arbiter.sv memory/npu_l1buf.sv \
		engines/matrix/array/npu_matrix_base_mul4x8.sv \
		engines/matrix/array/npu_matrix_segmented_adder64.sv \
		engines/matrix/array/npu_matrix_outer_pe.sv \
		engines/matrix/array/npu_matrix_parallel_pkg.sv engines/matrix/array/npu_matrix_parallel_pe_bank.sv engines/matrix/array/npu_matrix_time_multiplexed_array.sv engines/matrix/array/npu_reconfigurable_matrix_vector_array.sv \
		engines/matrix/direct/npu_matrix_result_tile_store.sv \
  engines/matrix/direct/npu_matrix_direct_array_datapath.sv \
		engines/matrix/direct/npu_matrix_requant_pipeline.sv \
		engines/matrix/direct/npu_matrix_direct_array_pkg.sv \
		engines/matrix/direct/npu_matrix_direct_command_geometry.sv \
		engines/matrix/direct/npu_matrix_direct_command_config.sv \
		engines/matrix/direct/npu_matrix_direct_requant_issue.sv \
		engines/matrix/direct/npu_matrix_direct_l1_interface.sv \
		engines/matrix/direct/npu_matrix_direct_array_status.sv \
		engines/matrix/direct/npu_matrix_direct_quant_output_pack.sv \
		engines/matrix/direct/npu_matrix_direct_profile_store.sv \
		engines/matrix/direct/npu_matrix_direct_array_controller.sv \
	common/npu_signed_byte_sum_pipeline.sv \
		engines/matrix/tiles/npu_matrix_plane_reduce_pipeline.sv engines/matrix/memory/npu_matrix_parallel_group_buffer.sv engines/matrix/memory/npu_matrix_parallel_group_feeder.sv engines/matrix/tiles/npu_matrix_parallel_row_merge.sv \
	engines/matrix/memory/npu_matrix_parallel_tile_buffer.sv \
	engines/matrix/direct/npu_matrix_parallel_tile_decode.sv \
	engines/matrix/direct/npu_matrix_parallel_tile_engine.sv \
	engines/matrix/direct/npu_matrix_parallel_execution.sv \
	engines/matrix/direct/npu_matrix_direct_array_engine.sv \
		engines/tb/tb_npu_matrix_direct_l1.sv
	$(BUILD_DIR)/direct_l1/Vtb_npu_matrix_direct_l1
	$(BUILD_DIR)/direct_l1/Vtb_npu_matrix_direct_l1 +tail_rsp_delay
	$(BUILD_DIR)/direct_l1/Vtb_npu_matrix_direct_l1 +compact_c_k1

matrix-stream-test:
	mkdir -p $(GEN_DIR)/matrix_stream
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		-Wno-UNUSEDSIGNAL \
		-Wno-UNUSEDPARAM \
		--top-module tb_npu_matrix_stream \
		-Mdir $(GEN_DIR)/matrix_stream \
		-o Vtb_npu_matrix_stream \
		npu_rtl_pkg.sv \
		engines/npu_engine_pkg.sv \
		$(CONTROL_SCHEDULER_SRCS) \
		common/npu_sync_sdp_ram.sv \
		common/npu_sync_fifo.sv \
		memory/npu_l1_bank_arbiter.sv memory/npu_l1buf.sv \
		engines/matrix/scalar/npu_matrix_scalar_local_psum_ram.sv \
		common/npu_carry_save_adder.sv \
  engines/matrix/scalar/npu_matrix_scalar_datapath.sv \
		engines/matrix/scalar/npu_matrix_scalar_pkg.sv \
		engines/matrix/scalar/npu_matrix_scalar_validate.sv \
		engines/matrix/scalar/npu_matrix_scalar_l1_issue.sv \
		engines/matrix/scalar/npu_matrix_scalar_engine.sv \
		engines/matrix/array/npu_matrix_segmented_adder64.sv \
		engines/matrix/array/npu_matrix_outer_pe.sv \
		engines/matrix/array/npu_matrix_parallel_pkg.sv engines/matrix/array/npu_matrix_parallel_pe_bank.sv engines/matrix/array/npu_matrix_time_multiplexed_array.sv engines/matrix/array/npu_reconfigurable_matrix_vector_array.sv \
		engines/matrix/direct/npu_matrix_result_tile_store.sv \
  engines/matrix/direct/npu_matrix_direct_array_datapath.sv \
		engines/matrix/direct/npu_matrix_requant_pipeline.sv \
		engines/matrix/direct/npu_matrix_direct_array_pkg.sv \
		engines/matrix/direct/npu_matrix_direct_command_geometry.sv \
		engines/matrix/direct/npu_matrix_direct_command_config.sv \
		engines/matrix/direct/npu_matrix_direct_requant_issue.sv \
		engines/matrix/direct/npu_matrix_direct_l1_interface.sv \
		engines/matrix/direct/npu_matrix_direct_array_status.sv \
		engines/matrix/direct/npu_matrix_direct_quant_output_pack.sv \
		engines/matrix/direct/npu_matrix_direct_profile_store.sv \
		engines/matrix/direct/npu_matrix_direct_array_controller.sv \
	common/npu_signed_byte_sum_pipeline.sv \
		engines/matrix/tiles/npu_matrix_plane_reduce_pipeline.sv engines/matrix/memory/npu_matrix_parallel_group_buffer.sv engines/matrix/memory/npu_matrix_parallel_group_feeder.sv engines/matrix/tiles/npu_matrix_parallel_row_merge.sv \
	engines/matrix/memory/npu_matrix_parallel_tile_buffer.sv \
	engines/matrix/direct/npu_matrix_parallel_tile_decode.sv \
	engines/matrix/direct/npu_matrix_parallel_tile_engine.sv \
	engines/matrix/direct/npu_matrix_parallel_execution.sv \
	engines/matrix/direct/npu_matrix_direct_array_engine.sv \
		engines/matrix/array/npu_matrix_base_mul4x8.sv \
		engines/matrix/group_requant/descriptor/npu_matrix_group_requant_desc_decode.sv \
		engines/matrix/group_requant/datapath/npu_matrix_group_requant_scale_align_pkg.sv \
		engines/matrix/group_requant/datapath/npu_matrix_group_requant_store_pack_pkg.sv \
		engines/matrix/group_requant/datapath/npu_matrix_group_requant_l1_port.sv \
		engines/matrix/group_requant/descriptor/npu_matrix_group_requant_direct_desc.sv \
		engines/matrix/group_requant/datapath/npu_matrix_group_requant_scale_mul.sv \
		engines/matrix/group_requant/datapath/npu_matrix_group_requant_final_pipeline.sv \
		engines/matrix/group_requant/datapath/npu_matrix_group_requant_final_rne.sv \
		engines/matrix/group_requant/datapath/npu_matrix_group_requant_accum_pipeline.sv \
		engines/matrix/group_requant/datapath/npu_matrix_group_requant_parallel_accum.sv \
		engines/matrix/group_requant/datapath/npu_matrix_group_requant_tile_max_pipeline.sv \
		engines/matrix/group_requant/datapath/npu_matrix_group_requant_scale_align.sv \
		engines/matrix/group_requant/datapath/npu_matrix_group_requant_store_pack.sv \
		engines/matrix/group_requant/descriptor/npu_matrix_group_requant_profile_decode.sv \
		engines/matrix/group_requant/descriptor/npu_matrix_group_requant_context_pkg.sv \
		engines/matrix/group_requant/descriptor/npu_matrix_group_requant_address_pkg.sv \
		engines/matrix/group_requant/descriptor/npu_matrix_group_requant_address.sv \
		engines/matrix/group_requant/descriptor/npu_matrix_group_requant_context.sv \
		engines/matrix/group_requant/control/npu_matrix_group_requant_control_pkg.sv \
		engines/matrix/group_requant/control/npu_matrix_group_requant_setup_step.sv \
		engines/matrix/group_requant/control/npu_matrix_group_requant_accum_step.sv \
		engines/matrix/group_requant/control/npu_matrix_group_requant_reduce_step.sv \
		engines/matrix/group_requant/control/npu_matrix_group_requant_final_step.sv \
		engines/matrix/group_requant/control/npu_matrix_group_requant_control_registers.sv \
		engines/matrix/group_requant/datapath/npu_matrix_group_requant_high_word_check.sv \
  engines/matrix/group_requant/control/npu_matrix_group_requant_numeric_events.sv \
  engines/matrix/group_requant/control/npu_matrix_group_requant_profile_retire_step.sv \
  engines/matrix/group_requant/memory/npu_matrix_group_profile_buffer.sv \
  engines/matrix/group_requant/control/npu_matrix_group_requant_controller.sv \
		engines/matrix/npu_matrix_engine.sv \
		tb/tb_npu_matrix_stream.sv
	mkdir -p $(BUILD_DIR)/matrix_stream
	cp -a $(GEN_DIR)/matrix_stream/. $(BUILD_DIR)/matrix_stream/
	$(MAKE) -C $(BUILD_DIR)/matrix_stream \
		-f Vtb_npu_matrix_stream.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/matrix_stream/Vtb_npu_matrix_stream

complex-input-cache-test:
	$(MAKE) -C engines complex-input-cache

module-test: control-test memory-test l1-bank-test mv-bank-test math-reference-test complex-input-cache-test frontend-test engine-test \
	outer-pe-test direct-array-test

system-test:
	mkdir -p $(GEN_DIR)/system
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		--top-module tb_npu_single_core \
		-Mdir $(GEN_DIR)/system \
		-o Vtb_npu_single_core \
		$(RTL_SRCS) \
		tb/tb_axi_memory_model.sv \
		tb/tb_npu_single_core.sv
	mkdir -p $(BUILD_DIR)/system
	cp -a $(GEN_DIR)/system/. $(BUILD_DIR)/system/
	$(MAKE) -C $(BUILD_DIR)/system \
		-f Vtb_npu_single_core.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/system/Vtb_npu_single_core

transformer-e2e:
	mkdir -p $(GEN_DIR)/transformer_e2e_data
	python3 tb/models/generate_transformer_e2e.py \
		--model tb/models/transformer_e2e_model.json \
		--output-dir $(GEN_DIR)/transformer_e2e_data
	mkdir -p $(GEN_DIR)/transformer_e2e
	$(VERILATOR) --cc --exe --main $(VERILATOR_TRANSFORMER) \
		-DNPU_TRANSFORMER_E2E \
		--top-module tb_npu_single_core \
		-Mdir $(GEN_DIR)/transformer_e2e \
		-o Vtb_npu_transformer_e2e \
		$(RTL_SRCS) \
		tb/tb_axi_memory_model.sv \
		tb/tb_npu_single_core.sv
	mkdir -p $(BUILD_DIR)/transformer_e2e
	cp -a $(GEN_DIR)/transformer_e2e/. $(BUILD_DIR)/transformer_e2e/
	$(MAKE) -C $(BUILD_DIR)/transformer_e2e \
		-f Vtb_npu_single_core.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	python3 tb/models/generate_transformer_e2e.py \
		--model tb/models/transformer_e2e_model.json \
		--output-dir $(GEN_DIR)/transformer_e2e_data \
		--run $(BUILD_DIR)/transformer_e2e/Vtb_npu_transformer_e2e

large-transformer-e2e:
	mkdir -p $(LARGE_TRANSFORMER_DATA)
	$(MAKE) -C $(LARGE_TRANSFORMER_DIR) rtl-fixture \
		BUILD_DIR=build \
		MODEL_DDR_STORAGE_BYTES=2097152 \
		RTL_FIXTURE_DIR=$(abspath $(LARGE_TRANSFORMER_DATA))
	python3 tb/models/run_large_transformer_e2e.py \
		--fixture-dir $(LARGE_TRANSFORMER_DATA)
	mkdir -p $(GEN_DIR)/large_transformer_e2e
	$(VERILATOR) --cc --exe --main $(VERILATOR_TRANSFORMER) \
		-DNPU_TRANSFORMER_E2E \
		-DNPU_LARGE_TRANSFORMER_E2E \
		--top-module tb_npu_single_core \
		-Mdir $(GEN_DIR)/large_transformer_e2e \
		-o Vtb_npu_large_transformer_e2e \
		$(RTL_SRCS) \
		tb/tb_axi_memory_model.sv \
		tb/tb_npu_single_core.sv
	mkdir -p $(BUILD_DIR)/large_transformer_e2e
	cp -a $(GEN_DIR)/large_transformer_e2e/. \
		$(BUILD_DIR)/large_transformer_e2e/
	$(MAKE) -C $(BUILD_DIR)/large_transformer_e2e \
		-f Vtb_npu_single_core.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	python3 tb/models/run_large_transformer_e2e.py \
		--fixture-dir $(LARGE_TRANSFORMER_DATA) \
		--run $(BUILD_DIR)/large_transformer_e2e/Vtb_npu_large_transformer_e2e \
		--perf-report $(LARGE_TRANSFORMER_PERF)

large-transformer-finite-l1-e2e:
	mkdir -p $(LARGE_TRANSFORMER_FINITE_L1_DATA)
	$(MAKE) -C $(LARGE_TRANSFORMER_DIR) rtl-fixture \
		BUILD_DIR=build-finite-l1 \
		L1_BYTES=32768 \
		DDR_BYTES=1048576 \
		MODEL_DDR_STORAGE_BYTES=1048576 \
		MODEL_MEMORY_CONFIG_HEADER=finite_l1_address_config.h \
		RTL_FIXTURE_DIR=$(abspath $(LARGE_TRANSFORMER_FINITE_L1_DATA))
	python3 tb/models/run_large_transformer_e2e.py \
		--profile finite-l1 \
		--fixture-dir $(LARGE_TRANSFORMER_FINITE_L1_DATA)
	mkdir -p $(GEN_DIR)/large_transformer_finite_l1_e2e
	$(VERILATOR) --cc --exe --main $(VERILATOR_TRANSFORMER) \
		-DNPU_TRANSFORMER_E2E \
		-DNPU_LARGE_TRANSFORMER_E2E \
		-DNPU_FINITE_L1_TRANSFORMER_E2E \
		--top-module tb_npu_single_core \
		-Mdir $(GEN_DIR)/large_transformer_finite_l1_e2e \
		-o Vtb_npu_large_transformer_finite_l1_e2e \
		$(RTL_SRCS) \
		tb/tb_axi_memory_model.sv \
		tb/tb_npu_single_core.sv
	mkdir -p $(BUILD_DIR)/large_transformer_finite_l1_e2e
	cp -a $(GEN_DIR)/large_transformer_finite_l1_e2e/. \
		$(BUILD_DIR)/large_transformer_finite_l1_e2e/
	$(MAKE) -C $(BUILD_DIR)/large_transformer_finite_l1_e2e \
		-f Vtb_npu_single_core.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	python3 tb/models/run_large_transformer_e2e.py \
		--profile finite-l1 \
		--fixture-dir $(LARGE_TRANSFORMER_FINITE_L1_DATA) \
		--run $(BUILD_DIR)/large_transformer_finite_l1_e2e/Vtb_npu_large_transformer_finite_l1_e2e \
		--perf-report $(LARGE_TRANSFORMER_FINITE_L1_PERF)

million-transformer-fixture:
	mkdir -p $(MILLION_TRANSFORMER_DATA)
	$(MAKE) -C $(MILLION_TRANSFORMER_DIR) rtl-fixture \
		MODEL_DDR_STORAGE_BYTES=2097152 \
		MILLION_RTL_FIXTURE_DIR=$(abspath $(MILLION_TRANSFORMER_DATA))
	python3 tb/models/run_large_transformer_e2e.py \
		--profile million \
		--fixture-dir $(MILLION_TRANSFORMER_DATA)

million-transformer-verilate: million-transformer-fixture
	mkdir -p $(GEN_DIR)/million_transformer_e2e
	$(VERILATOR) --cc --exe --main $(VERILATOR_TRANSFORMER) \
		-DNPU_TRANSFORMER_E2E \
		-DNPU_LARGE_TRANSFORMER_E2E \
		-DNPU_MILLION_TRANSFORMER_E2E \
		--top-module tb_npu_single_core \
		-Mdir $(GEN_DIR)/million_transformer_e2e \
		-o Vtb_npu_million_transformer_e2e \
		$(RTL_SRCS) \
		tb/tb_axi_memory_model.sv \
		tb/tb_npu_single_core.sv

million-transformer-e2e: million-transformer-verilate
	mkdir -p $(BUILD_DIR)/million_transformer_e2e
	cp -a $(GEN_DIR)/million_transformer_e2e/. \
		$(BUILD_DIR)/million_transformer_e2e/
	$(MAKE) -C $(BUILD_DIR)/million_transformer_e2e \
		-f Vtb_npu_single_core.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	python3 tb/models/run_large_transformer_e2e.py \
		--profile million \
		--fixture-dir $(MILLION_TRANSFORMER_DATA) \
		--run $(BUILD_DIR)/million_transformer_e2e/Vtb_npu_million_transformer_e2e \
		--perf-report $(MILLION_TRANSFORMER_PERF)

large-matrix-transformer-fixture:
	mkdir -p $(LARGE_MATRIX_TRANSFORMER_DATA)
	$(MAKE) -C $(LARGE_MATRIX_TRANSFORMER_DIR) rtl-fixture \
		MODEL_DDR_STORAGE_BYTES=2097152 \
		MATRIX_RTL_FIXTURE_DIR=$(abspath $(LARGE_MATRIX_TRANSFORMER_DATA))
	python3 tb/models/run_large_transformer_e2e.py \
		--profile large_matrix \
		--fixture-dir $(LARGE_MATRIX_TRANSFORMER_DATA)

large-matrix-transformer-verilate: large-matrix-transformer-fixture
	mkdir -p $(GEN_DIR)/large_matrix_transformer_e2e
	$(VERILATOR) --cc --exe --main $(VERILATOR_TRANSFORMER) \
		-DNPU_TRANSFORMER_E2E \
		-DNPU_LARGE_TRANSFORMER_E2E \
		-DNPU_LARGE_MATRIX_TRANSFORMER_E2E \
		--top-module tb_npu_single_core \
		-Mdir $(GEN_DIR)/large_matrix_transformer_e2e \
		-o Vtb_npu_large_matrix_transformer_e2e \
		$(RTL_SRCS) \
		tb/tb_axi_memory_model.sv \
		tb/tb_npu_single_core.sv

large-matrix-transformer-e2e: large-matrix-transformer-verilate
	mkdir -p $(BUILD_DIR)/large_matrix_transformer_e2e
	cp -a $(GEN_DIR)/large_matrix_transformer_e2e/. \
		$(BUILD_DIR)/large_matrix_transformer_e2e/
	$(MAKE) -C $(BUILD_DIR)/large_matrix_transformer_e2e \
		-f Vtb_npu_single_core.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	python3 tb/models/run_large_transformer_e2e.py \
		--profile large_matrix \
		--fixture-dir $(LARGE_MATRIX_TRANSFORMER_DATA) \
		--run $(BUILD_DIR)/large_matrix_transformer_e2e/Vtb_npu_large_matrix_transformer_e2e \
		--perf-report $(LARGE_MATRIX_TRANSFORMER_PERF)

tvm-large-matrix-fixture:
	mkdir -p $(TVM_LARGE_MATRIX_DATA)
	PYTHONPATH="$(TVM_PYTHONPATH)" \
	LD_LIBRARY_PATH="$(TVM_LD_LIBRARY_PATH)" \
	conda run --no-capture-output -n tf_2_18 python \
		tb/models/generate_tvm_large_matrix_fixture.py \
		--output-dir $(abspath $(TVM_LARGE_MATRIX_DATA))
	python3 tb/models/run_large_transformer_e2e.py \
		--profile tvm_large_matrix \
		--fixture-dir $(TVM_LARGE_MATRIX_DATA)

tvm-large-matrix-verilate: tvm-large-matrix-fixture
	mkdir -p $(GEN_DIR)/tvm_large_matrix_e2e
	$(VERILATOR) --cc --exe --main $(VERILATOR_TRANSFORMER) \
		-DNPU_TRANSFORMER_E2E \
		-DNPU_LARGE_TRANSFORMER_E2E \
		-DNPU_TVM_LARGE_MATRIX_E2E \
		--top-module tb_npu_single_core \
		-Mdir $(GEN_DIR)/tvm_large_matrix_e2e \
		-o Vtb_npu_tvm_large_matrix_e2e \
		$(RTL_SRCS) \
		tb/tb_axi_memory_model.sv \
		tb/tb_npu_single_core.sv \
		$(abspath tb/models/tvm_matmul_dpi.c)

tvm-large-matrix-dpi-reference: tvm-large-matrix-verilate
	mkdir -p $(BUILD_DIR)/tvm_large_matrix_e2e
	cp -a $(GEN_DIR)/tvm_large_matrix_e2e/. \
		$(BUILD_DIR)/tvm_large_matrix_e2e/
	$(MAKE) -C $(BUILD_DIR)/tvm_large_matrix_e2e \
		-f Vtb_npu_single_core.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	python3 tb/models/run_large_transformer_e2e.py \
		--profile tvm_large_matrix \
		--fixture-dir $(TVM_LARGE_MATRIX_DATA) \
		--run $(BUILD_DIR)/tvm_large_matrix_e2e/Vtb_npu_tvm_large_matrix_e2e \
		--dpi-reference-only

tvm-large-matrix-e2e: tvm-large-matrix-verilate
	mkdir -p $(BUILD_DIR)/tvm_large_matrix_e2e
	cp -a $(GEN_DIR)/tvm_large_matrix_e2e/. \
		$(BUILD_DIR)/tvm_large_matrix_e2e/
	$(MAKE) -C $(BUILD_DIR)/tvm_large_matrix_e2e \
		-f Vtb_npu_single_core.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	python3 tb/models/run_large_transformer_e2e.py \
		--profile tvm_large_matrix \
		--fixture-dir $(TVM_LARGE_MATRIX_DATA) \
		--run $(BUILD_DIR)/tvm_large_matrix_e2e/Vtb_npu_tvm_large_matrix_e2e \
		--perf-report $(TVM_LARGE_MATRIX_PERF)

$(TVM_LARGE_MATRIX_VCSV): $(RTL_SRCS) \
		tb/tb_axi_memory_model.sv tb/tb_npu_single_core.sv \
		tb/models/tvm_matmul_dpi.c
	mkdir -p $(TVM_LARGE_MATRIX_VCS_DIR)
	cd $(TVM_LARGE_MATRIX_VCS_DIR) && $(VCS) $(VCS_RTL_SIM_FLAGS) \
		+define+NPU_TRANSFORMER_E2E \
		+define+NPU_LARGE_TRANSFORMER_E2E \
		+define+NPU_TVM_LARGE_MATRIX_E2E \
		+incdir+$(abspath .) \
		+incdir+$(abspath control) \
		+incdir+$(abspath memory) \
		+incdir+$(abspath engines) \
		+incdir+$(abspath top) \
		-top tb_npu_single_core \
		$(abspath $(RTL_SRCS)) \
		$(abspath tb/tb_axi_memory_model.sv) \
		$(abspath tb/tb_npu_single_core.sv) \
		$(abspath tb/models/tvm_matmul_dpi.c) \
		-o $(TVM_LARGE_MATRIX_VCSV)

tvm-large-matrix-vcs-build: tvm-large-matrix-fixture \
		$(TVM_LARGE_MATRIX_VCSV)

tvm-large-matrix-vcs-e2e: tvm-large-matrix-fixture \
		$(TVM_LARGE_MATRIX_VCSV)
	python3 tb/models/run_large_transformer_e2e.py \
		--profile tvm_large_matrix \
		--fixture-dir $(TVM_LARGE_MATRIX_DATA) \
		--run $(TVM_LARGE_MATRIX_VCSV) \
		--vcs-lxc \
		--perf-report $(TVM_LARGE_MATRIX_VCS_PERF)

tvm-model-fixtures: $(TVM_MODEL_NAMES:%=tvm-model-fixture-%)

tvm-model-fixture-%:
	mkdir -p $(TVM_MODEL_RTL_ROOT)/tmp $(TVM_MODEL_FIXTURES)
	TMPDIR="$(TVM_MODEL_RTL_ROOT)/tmp" \
	TMP="$(TVM_MODEL_RTL_ROOT)/tmp" \
	TEMP="$(TVM_MODEL_RTL_ROOT)/tmp" \
	PYTHONPATH="$(TVM_PYTHONPATH)" \
	LD_LIBRARY_PATH="$(TVM_LD_LIBRARY_PATH)" \
	conda run --no-capture-output -n tf_2_18 python \
		tb/models/generate_tvm_model_fixtures.py \
		--output-dir $(abspath $(TVM_MODEL_FIXTURES)) --model $*
	@if [ "$*" != "direct_gemm" ]; then \
		python3 tb/models/run_tvm_model_e2e.py \
			--fixture-dir $(TVM_MODEL_FIXTURES)/$*; \
	fi

tvm-models-verilate: tvm-model-fixtures
	mkdir -p $(TVM_MODEL_GEN)
	$(VERILATOR) --cc --exe --main $(VERILATOR_TRANSFORMER) \
		-DNPU_TRANSFORMER_E2E \
		-DNPU_LARGE_TRANSFORMER_E2E \
		-DNPU_TVM_MODEL_E2E \
		-LDFLAGS "-lm" \
		--top-module tb_npu_single_core \
		-Mdir $(TVM_MODEL_GEN) \
		-o Vtb_npu_tvm_models_e2e \
		$(RTL_SRCS) \
		tb/tb_axi_memory_model.sv \
		tb/tb_npu_single_core.sv \
		$(abspath tb/models/tvm_matmul_dpi.c) \
		$(abspath tb/models/tvm_model_cpu_dpi.c)
	mkdir -p $(TVM_MODEL_BUILD)
	cp -a $(TVM_MODEL_GEN)/. $(TVM_MODEL_BUILD)/
	$(MAKE) -C $(TVM_MODEL_BUILD) \
		-f Vtb_npu_single_core.mk -j1 $(VERILATOR_MAKE_FLAGS)

tvm-model-transformer-e2e: tvm-models-verilate
	python3 tb/models/run_tvm_model_e2e.py \
		--fixture-dir $(TVM_MODEL_FIXTURES)/transformer \
		--run $(TVM_MODEL_BUILD)/Vtb_npu_tvm_models_e2e \
		--report $(TVM_MODEL_REPORTS)/transformer.json

tvm-model-rnn-e2e: tvm-models-verilate
	python3 tb/models/run_tvm_model_e2e.py \
		--fixture-dir $(TVM_MODEL_FIXTURES)/rnn \
		--run $(TVM_MODEL_BUILD)/Vtb_npu_tvm_models_e2e \
		--report $(TVM_MODEL_REPORTS)/rnn.json

tvm-model-gru-e2e: tvm-models-verilate
	python3 tb/models/run_tvm_model_e2e.py \
		--fixture-dir $(TVM_MODEL_FIXTURES)/gru \
		--run $(TVM_MODEL_BUILD)/Vtb_npu_tvm_models_e2e \
		--report $(TVM_MODEL_REPORTS)/gru.json

tvm-model-lstm-e2e: tvm-models-verilate
	python3 tb/models/run_tvm_model_e2e.py \
		--fixture-dir $(TVM_MODEL_FIXTURES)/lstm \
		--run $(TVM_MODEL_BUILD)/Vtb_npu_tvm_models_e2e \
		--report $(TVM_MODEL_REPORTS)/lstm.json

tvm-model-cnn-e2e: tvm-models-verilate
	python3 tb/models/run_tvm_model_e2e.py \
		--fixture-dir $(TVM_MODEL_FIXTURES)/cnn \
		--run $(TVM_MODEL_BUILD)/Vtb_npu_tvm_models_e2e \
		--report $(TVM_MODEL_REPORTS)/cnn.json

tvm-models-e2e: tvm-model-transformer-e2e tvm-model-rnn-e2e \
	tvm-model-gru-e2e tvm-model-lstm-e2e tvm-model-cnn-e2e

multiwidth-reuse-test:
	mkdir -p $(GEN_DIR)/multiwidth
	$(MAKE) -C engines -j1 \
		OBJ_ROOT=$(abspath $(GEN_DIR)/multiwidth/engines) \
		vector-fast

test: lint fixture-generator-test module-test system-test transformer-e2e \
	multiwidth-reuse-test

clean:
	rm -rf $(BUILD_DIR) $(GEN_DIR) $(LOCAL_DEBUG_DIRS)

# Ordered completion/cache snoop regression, including full-depth backpressure.
.PHONY: mv-memory-path-test
mv-memory-path-test:
	@set -e; for depth in 2 8; do for latency in 1 6; do \
	  mkdir -p $(BUILD_DIR)/mv_memory_path_d$${depth}_l$$latency; \
	  $(VERILATOR) --binary --timing --assert -Wno-fatal -O3 -CFLAGS -O3 -j 8 \
	    --top-module tb_npu_mv_memory_path -GTAG_DEPTH=$$depth -GREAD_LATENCY=$$latency \
	    --Mdir $(BUILD_DIR)/mv_memory_path_d$${depth}_l$$latency \
	    engines/context/npu_mv_bypass_cache.sv engines/context/npu_mv_l1_request_fifo.sv \
	    engines/context/npu_mv_memory_path.sv \
	    engines/tb/tb_npu_mv_memory_path.sv; \
	  $(BUILD_DIR)/mv_memory_path_d$${depth}_l$$latency/Vtb_npu_mv_memory_path; \
	done; done

# Sustained panel bursts, mixed-width reads and concurrent ordinary clients.
# Split generated C++ so O3 compilation remains practical for the 16-bank case.
.PHONY: l1-panel-burst-test
l1-panel-burst-test:
	@set -e; for banks in 4 8 16; do \
		mkdir -p $(BUILD_DIR)/l1_panel_burst_$$banks; \
		$(VERILATOR) --binary --timing --assert -Wno-fatal -O3 -CFLAGS -O3 -j 8 \
			--output-split 10000 --output-split-cfuncs 5000 \
			--top-module tb_l1_panel_burst -GBANKS=$$banks \
			--Mdir $(BUILD_DIR)/l1_panel_burst_$$banks \
			npu_rtl_pkg.sv common/npu_sync_sdp_ram.sv common/npu_sync_fifo.sv memory/npu_l1_bank_arbiter.sv memory/npu_l1buf.sv memory/tb_l1_panel_burst.sv; \
		$(BUILD_DIR)/l1_panel_burst_$$banks/Vtb_l1_panel_burst; \
	done

.PHONY: numeric-precision-test
numeric-precision-test:
	mkdir -p $(BUILD_DIR)/numeric_precision
	$(VERILATOR) --binary $(VERILATOR_SIM) --top-module tb_npu_numeric_precision \
		--Mdir $(BUILD_DIR)/numeric_precision -j 8 \
		npu_rtl_pkg.sv control/system/npu_numeric_monitor.sv \
		engines/matrix/group_requant/datapath/npu_matrix_group_requant_final_rne.sv \
		engines/tb/tb_npu_numeric_precision.sv
	$(BUILD_DIR)/numeric_precision/Vtb_npu_numeric_precision

.PHONY: numeric-integration-test
numeric-integration-test:
	mkdir -p $(BUILD_DIR)/numeric_group
	$(VERILATOR) --binary $(VERILATOR_SIM) --top-module tb_npu_matrix_group_requant_engine \
		--Mdir $(BUILD_DIR)/numeric_group -j 8 $(RTL_SRCS) \
		engines/tb/npu_pipelined_memory_model.sv engines/tb/tb_npu_matrix_group_requant_engine.sv
	$(BUILD_DIR)/numeric_group/Vtb_npu_matrix_group_requant_engine +l1_stalls

.PHONY: online-pv-fma-test
online-pv-fma-test:
	mkdir -p $(BUILD_DIR)/online_pv_fma
	$(VERILATOR) --binary $(VERILATOR_SIM) --top-module tb_npu_complex_online_softmax_pv \
		-GSHARED_FMA=1 --Mdir $(BUILD_DIR)/online_pv_fma -j 8 $(RTL_SRCS) \
		engines/tb/npu_pipelined_memory_model.sv engines/tb/tb_npu_complex_online_softmax_pv.sv
	$(BUILD_DIR)/online_pv_fma/Vtb_npu_complex_online_softmax_pv
	$(BUILD_DIR)/online_pv_fma/Vtb_npu_complex_online_softmax_pv +stall

.PHONY: online-pv-engine-test
online-pv-engine-test:
	mkdir -p $(BUILD_DIR)/online_pv_engine
	$(VERILATOR) --binary $(VERILATOR_SIM) --top-module tb_npu_complex_engine \
		-DCOMPLEX_PIPELINED_TEST -Iengines/tb --Mdir $(BUILD_DIR)/online_pv_engine -j 8 $(RTL_SRCS) \
		engines/tb/npu_pipelined_memory_model.sv engines/tb/tb_npu_complex_engine.sv
	$(BUILD_DIR)/online_pv_engine/Vtb_npu_complex_engine
	$(BUILD_DIR)/online_pv_engine/Vtb_npu_complex_engine +stall

.PHONY: fp16-wide-sum-test
fp16-wide-sum-test:
	mkdir -p $(BUILD_DIR)/fp16_wide_sum
	$(VERILATOR) --binary $(VERILATOR_SIM) --top-module tb_npu_fp16_wide_sum \
		--Mdir $(BUILD_DIR)/fp16_wide_sum -j 8 common/npu_unsigned_round_shift.sv \
		engines/complex/arithmetic/npu_fp16_wide_sum_datapath.sv engines/tb/tb_npu_fp16_wide_sum.sv
	$(BUILD_DIR)/fp16_wide_sum/Vtb_npu_fp16_wide_sum
	mkdir -p $(BUILD_DIR)/fp16_wide_sum_stream
	$(VERILATOR) --binary $(VERILATOR_SIM) --top-module tb_npu_fp16_wide_sum_stream \
		--Mdir $(BUILD_DIR)/fp16_wide_sum_stream -j 8 $(RTL_SRCS) \
		engines/tb/npu_pipelined_memory_model.sv engines/tb/tb_npu_fp16_wide_sum_stream.sv
	$(BUILD_DIR)/fp16_wide_sum_stream/Vtb_npu_fp16_wide_sum_stream
	$(BUILD_DIR)/fp16_wide_sum_stream/Vtb_npu_fp16_wide_sum_stream +stall

.PHONY: fp16-wide-sum-inline-test fp16-wide-sum-integer-engine-test
fp16-wide-sum-inline-test:
	mkdir -p $(BUILD_DIR)/fp16_wide_sum_inline
	$(VERILATOR) --binary $(VERILATOR_SIM) --top-module tb_npu_fp16_wide_sum_inline \
		--Mdir $(BUILD_DIR)/fp16_wide_sum_inline -j 8 npu_rtl_pkg.sv \
		control/frontend/npu_inline_desc_decode_pkg.sv control/frontend/npu_inline_complex_desc_decode.sv \
		engines/tb/tb_npu_fp16_wide_sum_inline.sv
	$(BUILD_DIR)/fp16_wide_sum_inline/Vtb_npu_fp16_wide_sum_inline

fp16-wide-sum-integer-engine-test:
	mkdir -p $(BUILD_DIR)/fp16_wide_sum_integer_engine
	$(VERILATOR) --binary $(VERILATOR_SIM) --top-module tb_npu_complex_engine \
		-GFP16_FMA_ENABLED=0 -DCOMPLEX_PIPELINED_TEST -Iengines/tb \
		--Mdir $(BUILD_DIR)/fp16_wide_sum_integer_engine -j 8 $(RTL_SRCS) \
		engines/tb/npu_pipelined_memory_model.sv engines/tb/tb_npu_complex_engine.sv
	$(BUILD_DIR)/fp16_wide_sum_integer_engine/Vtb_npu_complex_engine +wide_only
	$(BUILD_DIR)/fp16_wide_sum_integer_engine/Vtb_npu_complex_engine +wide_only +stall

.PHONY: rope-numeric-test
rope-numeric-test:
	mkdir -p $(BUILD_DIR)/rope_numeric
	$(VERILATOR) --binary $(VERILATOR_SIM) --top-module tb_npu_rope_numeric \
		--Mdir $(BUILD_DIR)/rope_numeric -j 8 \
		engines/complex/arithmetic/npu_complex_rope_pipeline.sv engines/tb/tb_npu_rope_numeric.sv
	$(BUILD_DIR)/rope_numeric/Vtb_npu_rope_numeric

.PHONY: numeric-lsc-test
numeric-lsc-test:
	mkdir -p $(BUILD_DIR)/numeric_lsc
	$(VERILATOR) --binary $(VERILATOR_SIM) --top-module tb_lsc_crg_wdt_smoke \
		--Mdir $(BUILD_DIR)/numeric_lsc -j 8 npu_rtl_pkg.sv \
		$(CONTROL_SYSTEM_SRCS) control/tb/system/tb_lsc_crg_wdt_smoke.sv
	$(BUILD_DIR)/numeric_lsc/Vtb_lsc_crg_wdt_smoke

.PHONY: integer-argmax-test
integer-argmax-test:
	mkdir -p $(BUILD_DIR)/integer_argmax_inline
	$(VERILATOR) --binary $(VERILATOR_SIM) --top-module tb_npu_integer_argmax_inline \
		--Mdir $(BUILD_DIR)/integer_argmax_inline -j 8 npu_rtl_pkg.sv \
		control/frontend/npu_inline_desc_decode_pkg.sv control/frontend/npu_inline_complex_desc_decode.sv \
		engines/tb/tb_npu_integer_argmax_inline.sv
	$(BUILD_DIR)/integer_argmax_inline/Vtb_npu_integer_argmax_inline
	mkdir -p $(BUILD_DIR)/integer_argmax_engine
	$(VERILATOR) --binary $(VERILATOR_SIM) --top-module tb_npu_complex_engine \
		-DCOMPLEX_PIPELINED_TEST -Iengines/tb --Mdir $(BUILD_DIR)/integer_argmax_engine -j 8 $(RTL_SRCS) \
		engines/tb/npu_pipelined_memory_model.sv engines/tb/tb_npu_complex_engine.sv
	$(BUILD_DIR)/integer_argmax_engine/Vtb_npu_complex_engine +argmax16_only
	$(BUILD_DIR)/integer_argmax_engine/Vtb_npu_complex_engine +argmax16_only +stall

.PHONY: matrix-int16-requant-test
matrix-int16-requant-test:
	mkdir -p $(BUILD_DIR)/matrix_int16_requant
	$(VERILATOR) --binary $(VERILATOR_SIM) --top-module tb_npu_matrix_direct_array_engine \
		--Mdir $(BUILD_DIR)/matrix_int16_requant -j 8 $(RTL_SRCS) \
		engines/tb/npu_pipelined_memory_model.sv engines/tb/tb_npu_matrix_direct_array_engine.sv
	$(BUILD_DIR)/matrix_int16_requant/Vtb_npu_matrix_direct_array_engine +only_int16_requant
	$(BUILD_DIR)/matrix_int16_requant/Vtb_npu_matrix_direct_array_engine +only_int16_requant +panel_gaps

.PHONY: inline-dma-credit-test
inline-dma-credit-test:
	mkdir -p $(BUILD_DIR)/inline_dma_credit
	$(VERILATOR) --binary $(VERILATOR_SIM) --assert -O3 -j 32 \
		-CFLAGS '-O3 -std=c++20' \
		--top-module tb_inline_dma_credit --Mdir $(BUILD_DIR)/inline_dma_credit \
		npu_rtl_pkg.sv control/frontend/npu_inline_desc_decode_pkg.sv \
		control/frontend/npu_inline_complex_desc_decode.sv control/frontend/npu_inline_desc_decode.sv \
		control/tb/frontend/tb_inline_dma_credit.sv
	$(BUILD_DIR)/inline_dma_credit/Vtb_inline_dma_credit
