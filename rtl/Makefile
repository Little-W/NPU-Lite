VERILATOR ?= verilator
BUILD_DIR ?= /tmp/npu_rtl_verilator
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
	engines/npu_engine_pkg.sv

CONTROL_SRCS := $(filter-out control/tb_%.sv,$(wildcard control/*.sv))
MEMORY_SRCS  := $(filter-out memory/tb_%.sv,$(wildcard memory/*.sv))
DIP_SRCS     := $(wildcard dip/*.sv)
MV_ENGINE_FIFO_SRC := engines/npu_mv_l1_request_fifo.sv
MV_ENGINE_TOP_SRC := engines/npu_matrix_vector_engine.sv
ENGINE_SRCS  := \
	$(filter-out engines/npu_engine_pkg.sv $(MV_ENGINE_FIFO_SRC) \
		$(MV_ENGINE_TOP_SRC), \
		$(wildcard engines/*.sv)) \
	$(MV_ENGINE_FIFO_SRC) \
	$(MV_ENGINE_TOP_SRC)
TOP_SRCS     := $(wildcard top/*.sv)

RTL_SRCS := $(PKG_SRCS) \
	$(CONTROL_SRCS) $(MEMORY_SRCS) $(DIP_SRCS) $(ENGINE_SRCS) $(TOP_SRCS)

VERILATOR_COMMON := \
	--sv \
	--timing \
	--assert \
	-Wall \
	-Wno-fatal \
	-Wno-DECLFILENAME \
	-Wno-TIMESCALEMOD \
	-I. \
	-Icontrol \
	-Imemory \
	-Idip \
	-Iengines \
	-Itop

VERILATOR_SIM := $(VERILATOR_COMMON) \
	--x-initial 0 \
	--output-split 10000 \
	--output-split-cfuncs 5000

# The model-only build excludes the default smoke-test initial block. Its
# shared declarations remain in the source so both modes use the same AXI
# tasks and DUT wiring.
VERILATOR_TRANSFORMER := $(VERILATOR_SIM) \
	-Wno-UNUSEDSIGNAL \
	-Wno-UNUSEDPARAM

.PHONY: all lint ram-attribute-check fixture-generator-test control-test \
	scheduler-dispatch-prefetch-test \
	scheduler-param-test \
	scheduler-dual-matrix-test \
	memory-test math-reference-test frontend-test \
	engine-test module-test system-test transformer-e2e \
	matrix-stream-test \
	large-transformer-e2e large-transformer-finite-l1-e2e \
	million-transformer-fixture \
	million-transformer-verilate million-transformer-e2e \
	large-matrix-transformer-fixture \
	large-matrix-transformer-verilate \
	large-matrix-transformer-e2e \
	multiwidth-reuse-test test clean

all: test

ram-attribute-check:
	! rg -n '\(\*[[:space:]]*ram_style' --glob '*.sv' .

lint: ram-attribute-check
	$(VERILATOR) --lint-only $(VERILATOR_COMMON) --top-module npu_single_core_top $(RTL_SRCS)

fixture-generator-test:
	python3 -m unittest discover -s tb/models -p 'test_*.py'

control-test: scheduler-dispatch-prefetch-test scheduler-param-test \
	scheduler-dual-matrix-test
	mkdir -p $(GEN_DIR)/control_cmd_frontend
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		--top-module tb_cmd_frontend_smoke \
		-Mdir $(GEN_DIR)/control_cmd_frontend \
		-o Vtb_cmd_frontend_smoke \
		npu_rtl_pkg.sv \
		control/npu_cmd_frontend.sv \
		control/tb_cmd_frontend_smoke.sv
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
		control/npu_lsc.sv \
		control/npu_crg.sv \
		control/npu_wdt.sv \
		control/tb_lsc_crg_wdt_smoke.sv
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
		control/npu_inline_desc_decode.sv \
		control/npu_task_scheduler.sv \
		control/tb_scheduler_ctl_smoke.sv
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
		control/npu_inline_desc_decode.sv \
		control/npu_task_scheduler.sv \
		control/tb_scheduler_join_fence.sv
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
		control/npu_inline_desc_decode.sv \
		control/npu_task_scheduler.sv \
		control/tb_inline_scheduler_smoke.sv
	mkdir -p $(BUILD_DIR)/control_inline_scheduler
	cp -a $(GEN_DIR)/control_inline_scheduler/. \
		$(BUILD_DIR)/control_inline_scheduler/
	$(MAKE) -C $(BUILD_DIR)/control_inline_scheduler \
		-f Vtb_inline_scheduler_smoke.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/control_inline_scheduler/Vtb_inline_scheduler_smoke

scheduler-dispatch-prefetch-test:
	mkdir -p $(GEN_DIR)/control_scheduler_dispatch_prefetch
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		--top-module tb_scheduler_dispatch_prefetch \
		-Mdir $(GEN_DIR)/control_scheduler_dispatch_prefetch \
		-o Vtb_scheduler_dispatch_prefetch \
		npu_rtl_pkg.sv \
		control/npu_inline_desc_decode.sv \
		control/npu_task_scheduler.sv \
		control/tb_scheduler_dispatch_prefetch.sv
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
		control/npu_inline_desc_decode.sv \
		control/npu_task_scheduler.sv \
		control/tb_scheduler_wait_scan_param.sv
	mkdir -p $(BUILD_DIR)/control_scheduler_wait_scan_$*
	cp -a $(GEN_DIR)/control_scheduler_wait_scan_$*/. \
		$(BUILD_DIR)/control_scheduler_wait_scan_$*/
	$(MAKE) -C $(BUILD_DIR)/control_scheduler_wait_scan_$* \
		-f Vtb_scheduler_wait_scan_param.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/control_scheduler_wait_scan_$*/Vtb_scheduler_wait_scan_param

scheduler-dual-matrix-test:
	mkdir -p $(GEN_DIR)/control_scheduler_dual_matrix
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		--top-module tb_scheduler_dual_matrix \
		-Mdir $(GEN_DIR)/control_scheduler_dual_matrix \
		-o Vtb_scheduler_dual_matrix \
		npu_rtl_pkg.sv \
		control/npu_inline_desc_decode.sv \
		control/npu_task_scheduler.sv \
		control/tb_scheduler_dual_matrix.sv
	mkdir -p $(BUILD_DIR)/control_scheduler_dual_matrix
	cp -a $(GEN_DIR)/control_scheduler_dual_matrix/. \
		$(BUILD_DIR)/control_scheduler_dual_matrix/
	$(MAKE) -C $(BUILD_DIR)/control_scheduler_dual_matrix \
		-f Vtb_scheduler_dual_matrix.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/control_scheduler_dual_matrix/Vtb_scheduler_dual_matrix

memory-test:
	mkdir -p $(GEN_DIR)/memory_smoke
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		--top-module tb_memory_smoke \
		-Mdir $(GEN_DIR)/memory_smoke \
		-o Vtb_memory_smoke \
		npu_rtl_pkg.sv \
		memory/npu_l1buf.sv \
		memory/npu_axi_mif_master.sv \
		memory/tb_memory_smoke.sv
	mkdir -p $(BUILD_DIR)/memory_smoke
	cp -a $(GEN_DIR)/memory_smoke/. $(BUILD_DIR)/memory_smoke/
	$(MAKE) -C $(BUILD_DIR)/memory_smoke \
		-f Vtb_memory_smoke.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/memory_smoke/Vtb_memory_smoke

math-reference-test:
	mkdir -p $(GEN_DIR)/math_reference
	$(VERILATOR) --cc --exe --main $(VERILATOR_SIM) \
		-Wno-UNUSEDPARAM \
		--top-module tb_npu_math_reference \
		--Mdir $(GEN_DIR)/math_reference \
		-o Vtb_npu_math_reference \
		engines/npu_engine_pkg.sv \
		engines/npu_fp32_alu_seq.sv \
		engines/npu_complex_math_seq.sv \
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
		top/npu_axi_slave_sync_ram.sv \
		top/npu_axi_slave_frontend.sv \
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
		npu_rtl_pkg.sv \
		engines/npu_engine_pkg.sv \
		memory/npu_l1buf.sv \
		engines/npu_fp32_alu_seq.sv \
		engines/npu_complex_math_seq.sv \
		engines/npu_dma_engine.sv \
		$(DIP_SRCS) \
		engines/npu_matrix_scalar_local_psum_ram.sv \
		engines/npu_matrix_scalar_engine.sv \
		engines/npu_matrix_segmented_adder64.sv \
		engines/npu_matrix_psum_pipeline.sv \
		engines/npu_matrix_outer_accum_bank.sv \
		engines/npu_matrix_outer_address_gen.sv \
		engines/npu_matrix_outer_local_psum_ram.sv \
		engines/npu_matrix_outer_psum_ram.sv \
		engines/npu_matrix_outer_operand_buffer.sv \
		engines/npu_matrix_outer_operand_packer.sv \
		engines/npu_matrix_outer_output_stage.sv \
		engines/npu_matrix_multi_dtype_outer_engine.sv \
		engines/npu_matrix_outer_engine.sv \
		engines/npu_matrix_base_mul4.sv \
		engines/npu_shared_mac_base_mul_stage.sv \
		engines/npu_shared_mac_precision_compose.sv \
		engines/npu_shared_mac_matrix_sum_tree.sv \
		engines/npu_shared_mac_vector_product_pack.sv \
		engines/npu_shared_mac_result_register.sv \
		engines/npu_shared_mac_group.sv \
		engines/npu_shared_mac_pe_array.sv \
	engines/npu_mv_shared_mac.sv \
	engines/npu_matrix_dip_accum_bank.sv \
	engines/npu_matrix_dip_stream_ram.sv \
	engines/npu_matrix_dip_engine.sv \
		engines/npu_matrix_engine.sv \
		engines/npu_vector_engine.sv \
		engines/npu_complex_engine.sv \
		tb/tb_npu_engines.sv
	mkdir -p $(BUILD_DIR)/module_engines
	cp -a $(GEN_DIR)/module_engines/. $(BUILD_DIR)/module_engines/
	$(MAKE) -C $(BUILD_DIR)/module_engines \
		-f Vtb_npu_engines.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/module_engines/Vtb_npu_engines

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
		control/npu_inline_desc_decode.sv \
		control/npu_task_scheduler.sv \
		memory/npu_l1buf.sv \
		$(DIP_SRCS) \
		engines/npu_matrix_scalar_local_psum_ram.sv \
		engines/npu_matrix_scalar_engine.sv \
		engines/npu_matrix_segmented_adder64.sv \
		engines/npu_matrix_psum_pipeline.sv \
		engines/npu_matrix_outer_accum_bank.sv \
		engines/npu_matrix_outer_address_gen.sv \
		engines/npu_matrix_outer_local_psum_ram.sv \
		engines/npu_matrix_outer_psum_ram.sv \
		engines/npu_matrix_outer_operand_buffer.sv \
		engines/npu_matrix_outer_operand_packer.sv \
		engines/npu_matrix_outer_output_stage.sv \
		engines/npu_matrix_multi_dtype_outer_engine.sv \
		engines/npu_matrix_outer_engine.sv \
		engines/npu_matrix_base_mul4.sv \
		engines/npu_shared_mac_base_mul_stage.sv \
		engines/npu_shared_mac_precision_compose.sv \
		engines/npu_shared_mac_matrix_sum_tree.sv \
		engines/npu_shared_mac_vector_product_pack.sv \
		engines/npu_shared_mac_result_register.sv \
		engines/npu_shared_mac_group.sv \
	engines/npu_shared_mac_pe_array.sv \
	engines/npu_matrix_dip_accum_bank.sv \
	engines/npu_matrix_dip_stream_ram.sv \
	engines/npu_matrix_dip_engine.sv \
		engines/npu_matrix_engine.sv \
		tb/tb_npu_matrix_stream.sv
	mkdir -p $(BUILD_DIR)/matrix_stream
	cp -a $(GEN_DIR)/matrix_stream/. $(BUILD_DIR)/matrix_stream/
	$(MAKE) -C $(BUILD_DIR)/matrix_stream \
		-f Vtb_npu_matrix_stream.mk -j1 \
		$(VERILATOR_MAKE_FLAGS)
	$(BUILD_DIR)/matrix_stream/Vtb_npu_matrix_stream

module-test: control-test memory-test math-reference-test frontend-test engine-test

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

multiwidth-reuse-test:
	mkdir -p $(GEN_DIR)/multiwidth
	$(MAKE) -C dip -j1 \
		OBJ_ROOT=$(abspath $(GEN_DIR)/multiwidth/dip) \
		VECTOR_FILE=$(abspath $(GEN_DIR)/multiwidth/dip_vectors.txt) \
		TILES_PER_MODE=10 \
		pe-test preprocess-test gemm-test
	$(MAKE) -C engines -j1 \
		OBJ_ROOT=$(abspath $(GEN_DIR)/multiwidth/engines) \
		vector-fast

test: lint fixture-generator-test module-test system-test transformer-e2e \
	multiwidth-reuse-test

clean:
	rm -rf $(BUILD_DIR) $(GEN_DIR) $(LOCAL_DEBUG_DIRS)
