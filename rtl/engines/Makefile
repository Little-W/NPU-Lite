VERILATOR ?= verilator
PROJECT_ROOT := $(abspath ../..)
OBJ_ROOT ?= $(PROJECT_ROOT)/.work/engine_verilator
TEMP_ROOT := $(PROJECT_ROOT)/.work/tmp
$(shell mkdir -p "$(TEMP_ROOT)")
export TMPDIR := $(TEMP_ROOT)
export TMP := $(TEMP_ROOT)
export TEMP := $(TEMP_ROOT)
VFLAGS := --binary --timing -Wall --Wno-fatal --Wno-UNUSEDPARAM \
	--timescale 1ns/1ps
MATRIX_PHYSICAL_PE_COUNT ?= 16
MATRIX_L1_BASE_OFFSET ?= 0
COMPLEX_PLUSARGS ?=
DIRECT_ARRAY_PLUSARGS ?=
MATRIX_DIRECT_ARRAY_W4A8_PROFILE ?= 0
export OBJCACHE :=

PKG := npu_engine_pkg.sv
MEM := tb/npu_single_beat_memory_model.sv
EXP_SRCS := complex/arithmetic/npu_fp32_mul_pipeline.sv \
	complex/arithmetic/npu_complex_exp_reduce_pipeline.sv \
	complex/arithmetic/npu_complex_exp_polynomial_stage.sv \
	complex/arithmetic/npu_complex_exp_pipeline.sv
DMA_SRCS := \
	dma/datapath/npu_dma_address_pkg.sv \
	../common/npu_sync_sdp_ram.sv \
	../common/npu_sync_fifo.sv \
	dma/datapath/npu_dma_fast_bounds.sv \
	dma/datapath/npu_dma_fast_burst_window.sv \
	dma/datapath/npu_dma_cursor_advance.sv \
	dma/datapath/npu_dma_datapath.sv \
	dma/streams/npu_dma_axis_rx_stream.sv \
	dma/streams/npu_dma_system_to_l1_stream.sv \
	dma/datapath/npu_dma_l1_copy_pipeline.sv \
	dma/datapath/npu_dma_l1_convert_admission.sv \
	dma/datapath/npu_dma_l1_convert_pipeline.sv \
	dma/datapath/npu_dma_l1_segment_cursor.sv \
	dma/datapath/npu_dma_l1_segment_copy_admission.sv \
	dma/datapath/npu_dma_l1_transpose_admission.sv \
	dma/datapath/npu_dma_l1_transpose_cursor.sv \
	dma/datapath/npu_dma_l1_transpose_pipeline.sv \
	dma/control/npu_dma_controller.sv \
	dma/npu_dma_engine.sv
MATRIX_SRCS := \
	matrix/group_requant/control/npu_matrix_group_requant_numeric_events.sv \
	../common/npu_sync_sdp_ram.sv \
	../common/npu_sync_fifo.sv \
	matrix/group_requant/datapath/npu_matrix_group_requant_scale_align_pkg.sv \
	matrix/group_requant/datapath/npu_matrix_group_requant_store_pack_pkg.sv \
	matrix/group_requant/descriptor/npu_matrix_group_requant_desc_decode.sv \
	matrix/group_requant/datapath/npu_matrix_group_requant_l1_port.sv \
	matrix/group_requant/descriptor/npu_matrix_group_requant_direct_desc.sv \
	matrix/group_requant/datapath/npu_matrix_group_requant_scale_mul.sv \
	matrix/group_requant/datapath/npu_matrix_group_requant_accum_pipeline.sv \
	matrix/group_requant/datapath/npu_matrix_group_requant_parallel_accum.sv \
	matrix/group_requant/datapath/npu_matrix_group_requant_tile_max_pipeline.sv \
	matrix/group_requant/datapath/npu_matrix_group_requant_scale_align.sv \
	matrix/group_requant/datapath/npu_matrix_group_requant_store_pack.sv \
	matrix/group_requant/descriptor/npu_matrix_group_requant_profile_decode.sv \
	matrix/group_requant/descriptor/npu_matrix_group_requant_context_pkg.sv \
	matrix/group_requant/descriptor/npu_matrix_group_requant_address_pkg.sv \
	matrix/group_requant/descriptor/npu_matrix_group_requant_address.sv \
	matrix/group_requant/descriptor/npu_matrix_group_requant_context.sv \
	matrix/group_requant/control/npu_matrix_group_requant_control_pkg.sv \
	matrix/group_requant/control/npu_matrix_group_requant_setup_step.sv \
	matrix/group_requant/control/npu_matrix_group_requant_accum_step.sv \
	matrix/group_requant/control/npu_matrix_group_requant_reduce_step.sv \
	matrix/group_requant/control/npu_matrix_group_requant_final_step.sv \
	matrix/group_requant/control/npu_matrix_group_requant_control_registers.sv \
	matrix/group_requant/datapath/npu_matrix_group_requant_high_word_check.sv \
  matrix/group_requant/control/npu_matrix_group_requant_profile_retire_step.sv \
  matrix/group_requant/memory/npu_matrix_group_profile_buffer.sv \
  matrix/group_requant/control/npu_matrix_group_requant_controller.sv \
	matrix/group_requant/datapath/npu_matrix_group_requant_final_pipeline.sv \
	matrix/group_requant/datapath/npu_matrix_group_requant_final_rne.sv \
	matrix/array/npu_matrix_base_mul4x8.sv \
	matrix/scalar/npu_matrix_scalar_pkg.sv \
	matrix/scalar/npu_matrix_scalar_local_psum_ram.sv \
	../common/npu_carry_save_adder.sv \
  matrix/scalar/npu_matrix_scalar_datapath.sv \
	matrix/scalar/npu_matrix_scalar_validate.sv \
	matrix/scalar/npu_matrix_scalar_l1_issue.sv \
	matrix/scalar/npu_matrix_scalar_engine.sv \
	matrix/array/npu_matrix_segmented_adder64.sv \
	matrix/array/npu_matrix_outer_pe.sv \
	matrix/array/npu_matrix_parallel_pkg.sv matrix/array/npu_matrix_parallel_pe_bank.sv matrix/array/npu_matrix_time_multiplexed_array.sv matrix/array/npu_reconfigurable_matrix_vector_array.sv \
	matrix/direct/npu_matrix_result_tile_store.sv \
  matrix/direct/npu_matrix_direct_array_datapath.sv \
	matrix/direct/npu_matrix_requant_pipeline.sv \
	matrix/direct/npu_matrix_direct_array_pkg.sv \
	matrix/direct/npu_matrix_direct_command_geometry.sv \
	matrix/direct/npu_matrix_direct_command_config.sv \
	matrix/direct/npu_matrix_direct_requant_issue.sv \
	matrix/direct/npu_matrix_direct_l1_interface.sv \
	matrix/direct/npu_matrix_direct_array_status.sv \
	matrix/direct/npu_matrix_direct_quant_output_pack.sv \
	matrix/direct/npu_matrix_direct_profile_store.sv \
	matrix/direct/npu_matrix_direct_array_controller.sv \
	../common/npu_signed_byte_sum_pipeline.sv \
	matrix/tiles/npu_matrix_plane_reduce_pipeline.sv matrix/memory/npu_matrix_parallel_group_buffer.sv matrix/memory/npu_matrix_parallel_group_feeder.sv matrix/tiles/npu_matrix_parallel_row_merge.sv \
	matrix/memory/npu_matrix_parallel_tile_buffer.sv \
	matrix/direct/npu_matrix_parallel_tile_decode.sv \
	matrix/direct/npu_matrix_parallel_tile_engine.sv \
	matrix/direct/npu_matrix_parallel_execution.sv \
	matrix/direct/npu_matrix_direct_array_engine.sv \
	matrix/npu_matrix_engine.sv
MV_ENGINE_SRCS := \
	$(MATRIX_SRCS) \
	vector/npu_vector_controller_pkg.sv \
	vector/npu_vector_exec_pipeline.sv \
	vector/npu_vector_datapath.sv \
	vector/npu_vector_controller.sv \
	vector/npu_vector_engine.sv \
	context/npu_mv_l1_request_fifo.sv \
	context/npu_mv_bypass_cache.sv \
	context/npu_mv_memory_path.sv \
	context/npu_matrix_vector_engine.sv

COMPLEX_SRCS := \
	../common/npu_reset_distribution.sv \
	../npu_rtl_pkg.sv \
	../common/npu_unsigned_round_shift.sv \
	$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
	complex/arithmetic/npu_complex_math_seq_pkg.sv \
	$(EXP_SRCS) \
	complex/control/npu_complex_controller_pkg.sv \
	complex/control/npu_complex_task_mode_registers.sv \
	complex/descriptor/npu_complex_desc_decode_pkg.sv \
	complex/descriptor/npu_complex_validation_pkg.sv \
	complex/descriptor/npu_complex_qparam_validation_pkg.sv \
	complex/control/npu_complex_route_decode_pkg.sv \
	complex/memory/npu_complex_mem_request_pkg.sv \
	complex/memory/npu_complex_l1_route_pkg.sv \
	complex/arithmetic/npu_complex_i32_to_fp32_seq.sv \
	complex/arithmetic/npu_complex_math_seq.sv \
	complex/arithmetic/npu_complex_math_dispatch.sv \
	complex/arithmetic/npu_complex_datapath.sv \
	complex/arithmetic/npu_mixed_fma_helpers_pkg.sv \
	complex/arithmetic/npu_mixed_fma_pipeline.sv \
	complex/arithmetic/npu_mixed_fma_word_pipeline.sv \
	complex/arithmetic/npu_fp32_add_pipeline.sv \
	complex/arithmetic/npu_complex_shared_fma_pipeline.sv \
	complex/arithmetic/npu_complex_fma_lane_pkg.sv \
	complex/arithmetic/npu_complex_fma_pair_pipeline.sv \
	complex/arithmetic/npu_complex_fma_pair_share.sv \
	complex/streams/npu_complex_fp32_mac_stream.sv \
	complex/streams/npu_complex_fp32_sum_stream.sv \
	complex/streams/npu_complex_fp16_sum_stream.sv \
	complex/streams/npu_complex_fp16_narrow_sum_stream.sv \
	complex/streams/npu_complex_fp16_wide_sum_stream.sv \
	complex/arithmetic/npu_fp16_wide_sum_datapath.sv \
	complex/arithmetic/npu_complex_float_to_fixed_lane.sv \
	complex/arithmetic/npu_complex_float_to_fixed_word_pipeline.sv \
	complex/streams/npu_complex_mixed_fma_stream.sv \
	complex/arithmetic/npu_complex_scaled_stream_pkg.sv \
	complex/arithmetic/npu_complex_exact_requant_pipeline.sv \
	complex/streams/npu_complex_fp32_requant_stream.sv \
	complex/streams/npu_complex_scaled_quant_streams.sv \
	complex/streams/npu_complex_dynamic_a8_stream.sv \
	complex/streams/npu_complex_rms_a8_pkg.sv \
	complex/streams/npu_complex_rms_a8_stream.sv \
	complex/arithmetic/npu_complex_rope_pipeline.sv \
	complex/streams/npu_complex_rope_stream.sv \
	complex/streams/npu_complex_int8_lut_stream.sv \
	complex/streams/npu_complex_integer_argmax_stream.sv \
	complex/arithmetic/npu_complex_quant_pair_pkg.sv \
	complex/arithmetic/npu_complex_quant_pair_pipeline.sv \
	complex/streams/npu_complex_quant_stream.sv \
	complex/memory/npu_complex_l1_row_reader.sv \
	complex/arithmetic/npu_complex_scaled_i16_pkg.sv \
	complex/control/npu_complex_pv_sum_prepare.sv \
	complex/control/npu_complex_pv_numerator_bypass.sv \
	complex/memory/npu_complex_pv_value_store.sv \
	complex/memory/npu_complex_pv_value_frontend.sv \
	complex/streams/npu_complex_online_softmax_pv.sv \
	complex/arithmetic/npu_complex_math_request_decode.sv \
	complex/descriptor/npu_complex_desc_decode.sv \
	../common/npu_byte_lookup_table.sv \
	complex/arithmetic/npu_complex_fp32_to_int_pipeline.sv \
	complex/memory/npu_complex_l1_request_mux.sv \
	complex/memory/npu_complex_mem_request_encode.sv \
	complex/descriptor/npu_complex_descriptor_validation.sv \
	complex/descriptor/npu_complex_qparam_validation.sv \
		complex/control/npu_complex_route_decode.sv \
	complex/control/npu_complex_register_write_pkg.sv \
	complex/control/npu_complex_control_step_pkg.sv \
	complex/control/npu_complex_control_admission_step.sv \
	complex/control/npu_complex_control_load_step.sv \
	complex/control/npu_complex_control_compute_step.sv \
	complex/control/npu_complex_control_math_step.sv \
	complex/control/npu_complex_control_retire_step.sv \
	complex/control/npu_complex_control_registers.sv \
	complex/control/npu_complex_controller.sv \
	complex/npu_complex_engine_partition_pkg.sv \
	complex/arithmetic/npu_complex_arithmetic_fabric.sv \
	complex/control/npu_complex_legacy_path.sv \
	complex/control/npu_complex_task_router.sv \
	complex/memory/npu_complex_l1_fabric.sv \
	complex/npu_complex_engine.sv

.PHONY: all test lint dma dma-engine dma-stream dma-stream-prefetch matrix matrix-direct-array matrix-requant matrix-group-requant-scale matrix-group-requant-scale-align matrix-group-requant-exec matrix-group-requant-final-stream matrix-group-requant-profile matrix-group-requant-group-pipeline matrix-group-requant-bubble-bench matrix-group-requant-accum-pipeline matrix-group-requant-scale-stream matrix-group-requant-long-group matrix-group-requant-supply-profile matrix-pe-seed-accum matrix-group-requant-desc \
	matrix-cache-credit matrix-array-context matrix-direct-array-verilator \
	outer-pe-packed outer-pe-w4a8-compact matrix-w4a8-lane-width matrix-width-contract matrix-quant-output-width matrix-segmented-adder vector vector-fast vector-serial complex \
	complex-input-cache complex-rope-pipeline complex-rope-stream fp32-add-pipeline \
	fp32-mul-pipeline mixed-fma-pipeline complex-fp32-mac-stream \
	complex-pv-value-store complex-online-softmax-pv complex-mixed-fma-stream complex-shared-fma-stream complex-quant-row-stream complex-throughput complex-scalar-add-equivalence complex-task-modes mixed-fma-word-pipeline dma-axis-rx-stream eth-udp-parser \
	mv-infra mv-bypass-cache matrix-direct-array-w4a8-profile \
	mv-l1-request-fifo mv-engine mv-infra-lint clean

all: test

test: dma matrix matrix-array-context matrix-direct-array matrix-cache-credit matrix-requant matrix-group-requant-scale matrix-group-requant-scale-align matrix-group-requant-exec matrix-group-requant-group-pipeline matrix-group-requant-accum-pipeline matrix-group-requant-scale-stream matrix-group-requant-long-group matrix-group-requant-supply-profile matrix-pe-seed-accum matrix-group-requant-desc outer-pe-packed matrix-w4a8-lane-width matrix-width-contract matrix-quant-output-width matrix-segmented-adder \
	vector vector-serial complex complex-input-cache complex-rope-pipeline \
	complex-rope-stream fp32-add-pipeline fp32-mul-pipeline mixed-fma-pipeline \
	complex-fp32-mac-stream complex-mixed-fma-stream complex-shared-fma-stream complex-quant-row-stream complex-throughput complex-scalar-add-equivalence eth-udp-parser mv-infra

fp32-mul-pipeline:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_fp32_mul_pipeline \
		--Mdir $(OBJ_ROOT)/fp32-mul-pipeline \
		$(PKG) complex/arithmetic/npu_fp32_mul_pipeline.sv \
		tb/tb_npu_fp32_mul_pipeline.sv
	$(OBJ_ROOT)/fp32-mul-pipeline/Vtb_npu_fp32_mul_pipeline

.PHONY: complex-exp-pipeline complex-math-dispatch complex-float-fixed-word
complex-math-dispatch:
	mkdir -p $(OBJ_ROOT)/complex-math-dispatch
	$(VERILATOR) $(VFLAGS) --assert -O3 -j 32 --top-module tb_npu_complex_math_dispatch \
		--Mdir $(OBJ_ROOT)/complex-math-dispatch \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/arithmetic/npu_complex_math_seq_pkg.sv complex/arithmetic/npu_fp32_add_pipeline.sv \
		$(EXP_SRCS) complex/arithmetic/npu_complex_i32_to_fp32_seq.sv \
		complex/arithmetic/npu_complex_math_seq.sv complex/arithmetic/npu_complex_math_dispatch.sv \
		tb/tb_npu_complex_math_dispatch.sv
	$(OBJ_ROOT)/complex-math-dispatch/Vtb_npu_complex_math_dispatch
	$(OBJ_ROOT)/complex-math-dispatch/Vtb_npu_complex_math_dispatch +stall

complex-exp-pipeline:
	mkdir -p $(OBJ_ROOT)/complex-exp-pipeline
	$(CC) -O3 -std=c11 -ffp-contract=off -fno-fast-math -I$(PROJECT_ROOT)/cmodel/include \
		tb/generate_exp_vectors.c $(PROJECT_ROOT)/cmodel/src/npu_math.c -lm \
		-o $(OBJ_ROOT)/complex-exp-pipeline/generate_vectors
	$(OBJ_ROOT)/complex-exp-pipeline/generate_vectors > $(OBJ_ROOT)/complex-exp-pipeline/vectors.hex
	$(VERILATOR) $(VFLAGS) --assert -O3 -j 32 --top-module tb_npu_complex_exp_pipeline \
		--Mdir $(OBJ_ROOT)/complex-exp-pipeline/obj \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/arithmetic/npu_complex_math_seq_pkg.sv complex/arithmetic/npu_fp32_add_pipeline.sv \
		$(EXP_SRCS) tb/tb_npu_complex_exp_pipeline.sv
	$(OBJ_ROOT)/complex-exp-pipeline/obj/Vtb_npu_complex_exp_pipeline \
		+vectors=$(OBJ_ROOT)/complex-exp-pipeline/vectors.hex
	$(OBJ_ROOT)/complex-exp-pipeline/obj/Vtb_npu_complex_exp_pipeline \
		+vectors=$(OBJ_ROOT)/complex-exp-pipeline/vectors.hex +stall

complex-float-fixed-word:
	mkdir -p $(OBJ_ROOT)/complex-float-fixed-word
	python3 $(PROJECT_ROOT)/compiler/tests/generate_float_to_fixed_vectors.py \
		$(OBJ_ROOT)/complex-float-fixed-word/vectors.hex \
		> $(OBJ_ROOT)/complex-float-fixed-word/vectors.json
	$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j $(or $(BUILD_JOBS),8) \
		--top-module tb_npu_complex_float_to_fixed_word \
		--Mdir $(OBJ_ROOT)/complex-float-fixed-word/obj \
		complex/arithmetic/npu_complex_float_to_fixed_lane.sv \
		complex/arithmetic/npu_complex_float_to_fixed_word_pipeline.sv \
		tb/tb_npu_complex_float_to_fixed_word.sv
	@count=$$(python3 -c 'import json; print(json.load(open("$(OBJ_ROOT)/complex-float-fixed-word/vectors.json"))["beats"])'); \
		$(OBJ_ROOT)/complex-float-fixed-word/obj/Vtb_npu_complex_float_to_fixed_word \
		+vectors=$(OBJ_ROOT)/complex-float-fixed-word/vectors.hex +count=$$count

complex-mixed-fma-stream:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j 8 \
		--top-module tb_npu_complex_mixed_fma_stream \
		--Mdir $(OBJ_ROOT)/complex-mixed-fma-stream \
		$(PKG) complex/arithmetic/npu_mixed_fma_helpers_pkg.sv ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/arithmetic/npu_mixed_fma_pipeline.sv complex/arithmetic/npu_mixed_fma_word_pipeline.sv complex/arithmetic/npu_complex_shared_fma_pipeline.sv \
		complex/arithmetic/npu_complex_float_to_fixed_lane.sv \
		complex/arithmetic/npu_complex_float_to_fixed_word_pipeline.sv \
		complex/streams/npu_complex_mixed_fma_stream.sv \
		tb/npu_pipelined_memory_model.sv tb/tb_npu_complex_mixed_fma_stream.sv
	$(OBJ_ROOT)/complex-mixed-fma-stream/Vtb_npu_complex_mixed_fma_stream
	$(OBJ_ROOT)/complex-mixed-fma-stream/Vtb_npu_complex_mixed_fma_stream +stall
	$(OBJ_ROOT)/complex-mixed-fma-stream/Vtb_npu_complex_mixed_fma_stream +add
	$(OBJ_ROOT)/complex-mixed-fma-stream/Vtb_npu_complex_mixed_fma_stream +add +stall
	$(OBJ_ROOT)/complex-mixed-fma-stream/Vtb_npu_complex_mixed_fma_stream +f2i
	$(OBJ_ROOT)/complex-mixed-fma-stream/Vtb_npu_complex_mixed_fma_stream +f2i +stall

complex-shared-fma-stream:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j 8 \
		--top-module tb_npu_complex_mixed_fma_stream -GSHARE_FMA=1 \
		--Mdir $(OBJ_ROOT)/complex-shared-fma-stream \
		$(PKG) complex/arithmetic/npu_mixed_fma_helpers_pkg.sv ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/arithmetic/npu_mixed_fma_pipeline.sv complex/arithmetic/npu_mixed_fma_word_pipeline.sv complex/arithmetic/npu_complex_shared_fma_pipeline.sv \
		complex/arithmetic/npu_complex_float_to_fixed_lane.sv \
		complex/arithmetic/npu_complex_float_to_fixed_word_pipeline.sv \
		complex/streams/npu_complex_mixed_fma_stream.sv \
		tb/npu_pipelined_memory_model.sv tb/tb_npu_complex_mixed_fma_stream.sv
	$(OBJ_ROOT)/complex-shared-fma-stream/Vtb_npu_complex_mixed_fma_stream
	$(OBJ_ROOT)/complex-shared-fma-stream/Vtb_npu_complex_mixed_fma_stream +stall
	$(OBJ_ROOT)/complex-shared-fma-stream/Vtb_npu_complex_mixed_fma_stream +add
	$(OBJ_ROOT)/complex-shared-fma-stream/Vtb_npu_complex_mixed_fma_stream +add +stall

complex-scalar-add-equivalence:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j 8 \
		--top-module tb_npu_complex_scalar_add_equivalence \
		--Mdir $(OBJ_ROOT)/complex-scalar-add-equivalence \
		$(PKG) complex/arithmetic/npu_mixed_fma_helpers_pkg.sv complex/arithmetic/npu_fp32_add_pipeline.sv complex/arithmetic/npu_mixed_fma_pipeline.sv \
		tb/tb_npu_complex_scalar_add_equivalence.sv
	$(OBJ_ROOT)/complex-scalar-add-equivalence/Vtb_npu_complex_scalar_add_equivalence

complex-quant-row-stream:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j 8 \
		--top-module tb_npu_complex_quant_row_stream \
		--Mdir $(OBJ_ROOT)/complex-quant-row-stream \
		$(PKG) ../common/npu_sync_sdp_ram.sv \
		complex/arithmetic/npu_complex_quant_pair_pkg.sv \
		complex/arithmetic/npu_complex_quant_pair_pipeline.sv \
		complex/streams/npu_complex_quant_stream.sv \
		tb/npu_quant_block_reference.sv tb/npu_quant_fault_memory_model.sv \
		tb/tb_npu_complex_quant_row_stream.sv
	$(OBJ_ROOT)/complex-quant-row-stream/Vtb_npu_complex_quant_row_stream

complex-throughput:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j 8 -Itb \
		+define+COMPLEX_PIPELINED_TEST --top-module tb_npu_complex_engine \
		--Mdir $(OBJ_ROOT)/complex-throughput $(COMPLEX_SRCS) \
		../control/system/npu_numeric_monitor.sv tb/npu_complex_control_snapshot_monitor.sv tb/npu_complex_rms_pipeline_monitor.sv tb/npu_complex_quant_pipeline_monitor.sv tb/npu_complex_online_pipeline_monitor.sv \
		$(MEM) tb/npu_pipelined_memory_model.sv tb/tb_npu_complex_engine.sv
	$(OBJ_ROOT)/complex-throughput/Vtb_npu_complex_engine
	$(OBJ_ROOT)/complex-throughput/Vtb_npu_complex_engine +stall

mixed-fma-pipeline:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_mixed_fma_pipeline \
		--Mdir $(OBJ_ROOT)/mixed-fma-pipeline \
		complex/arithmetic/npu_mixed_fma_helpers_pkg.sv \
		complex/arithmetic/npu_mixed_fma_pipeline.sv \
		complex/arithmetic/npu_complex_fma_pair_share.sv \
		tb/tb_npu_mixed_fma_pipeline.sv
	$(OBJ_ROOT)/mixed-fma-pipeline/Vtb_npu_mixed_fma_pipeline

dma: dma-engine dma-stream dma-axis-rx-stream

dma-engine:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) $(DMA_TEST_ARGS) --top-module tb_npu_dma_engine \
		--Mdir $(OBJ_ROOT)/dma \
		$(PKG) $(DMA_SRCS) $(MEM) tb/tb_npu_dma_engine.sv
	$(OBJ_ROOT)/dma/Vtb_npu_dma_engine

dma-stream:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_dma_system_to_l1_stream \
		--Mdir $(OBJ_ROOT)/dma-stream \
		$(PKG) ../common/npu_sync_sdp_ram.sv \
		../common/npu_sync_fifo.sv dma/streams/npu_dma_system_to_l1_stream.sv \
		tb/tb_npu_dma_system_to_l1_stream.sv
	$(OBJ_ROOT)/dma-stream/Vtb_npu_dma_system_to_l1_stream

dma-stream-prefetch:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_dma_system_to_l1_stream_prefetch \
		--Mdir $(OBJ_ROOT)/dma-stream-prefetch \
		$(PKG) ../common/npu_sync_sdp_ram.sv \
		../common/npu_sync_fifo.sv dma/streams/npu_dma_system_to_l1_stream.sv \
		tb/tb_npu_dma_system_to_l1_stream_prefetch.sv
	$(OBJ_ROOT)/dma-stream-prefetch/Vtb_npu_dma_system_to_l1_stream_prefetch

dma-axis-rx-stream:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_dma_axis_rx_stream \
		--Mdir $(OBJ_ROOT)/dma-axis-rx-stream \
		dma/streams/npu_dma_axis_rx_stream.sv tb/tb_npu_dma_axis_rx_stream.sv
	$(OBJ_ROOT)/dma-axis-rx-stream/Vtb_npu_dma_axis_rx_stream

eth-udp-parser:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_eth_udp_axis_parser \
		--Mdir $(OBJ_ROOT)/eth-udp-parser \
		dma/streams/npu_eth_udp_axis_parser.sv tb/tb_npu_eth_udp_axis_parser.sv
	$(OBJ_ROOT)/eth-udp-parser/Vtb_npu_eth_udp_axis_parser

matrix:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_engine \
		--Mdir $(OBJ_ROOT)/matrix \
		../npu_rtl_pkg.sv $(PKG) \
		../control/frontend/npu_inline_desc_decode_pkg.sv \
		../control/frontend/npu_inline_complex_desc_decode.sv \
		../control/frontend/npu_inline_desc_decode.sv \
		$(MATRIX_SRCS) \
		$(MEM) tb/tb_npu_matrix_engine.sv
	$(OBJ_ROOT)/matrix/Vtb_npu_matrix_engine

matrix-array-context:
	mkdir -p $(OBJ_ROOT)/matrix-array-context
	$(VERILATOR) $(VFLAGS) --assert --top-module tb_npu_reconfigurable_matrix_vector_array \
		-GPHYSICAL_PE_COUNT=$(MATRIX_PHYSICAL_PE_COUNT) \
		--Mdir $(OBJ_ROOT)/matrix-array-context \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		matrix/array/npu_matrix_base_mul4x8.sv matrix/array/npu_matrix_segmented_adder64.sv \
		matrix/array/npu_matrix_outer_pe.sv matrix/array/npu_matrix_parallel_pkg.sv matrix/array/npu_matrix_parallel_pe_bank.sv matrix/array/npu_matrix_time_multiplexed_array.sv matrix/array/npu_reconfigurable_matrix_vector_array.sv \
		tb/tb_npu_reconfigurable_matrix_vector_array.sv
	$(OBJ_ROOT)/matrix-array-context/Vtb_npu_reconfigurable_matrix_vector_array

matrix-direct-array:
	mkdir -p $(OBJ_ROOT)/matrix-direct-array
	iverilog -g2012 -s tb_npu_matrix_direct_array_engine \
		-Ptb_npu_matrix_direct_array_engine.W4A8_PROFILE=$(MATRIX_DIRECT_ARRAY_W4A8_PROFILE) \
		-Ptb_npu_matrix_direct_array_engine.PHYSICAL_PE_COUNT=$(MATRIX_PHYSICAL_PE_COUNT) \
		-o $(OBJ_ROOT)/matrix-direct-array/tb_npu_matrix_direct_array_engine.vvp \
		$(PKG) \
		../common/npu_sync_sdp_ram.sv \
		../common/npu_sync_fifo.sv \
		matrix/array/npu_matrix_base_mul4x8.sv \
		matrix/array/npu_matrix_segmented_adder64.sv \
		matrix/array/npu_matrix_outer_pe.sv \
		matrix/array/npu_matrix_parallel_pkg.sv matrix/array/npu_matrix_parallel_pe_bank.sv matrix/array/npu_matrix_time_multiplexed_array.sv matrix/array/npu_reconfigurable_matrix_vector_array.sv \
		matrix/direct/npu_matrix_result_tile_store.sv \
  matrix/direct/npu_matrix_direct_array_datapath.sv \
		matrix/direct/npu_matrix_requant_pipeline.sv \
		matrix/direct/npu_matrix_direct_array_pkg.sv \
		matrix/direct/npu_matrix_direct_command_geometry.sv \
		matrix/direct/npu_matrix_direct_command_config.sv \
		matrix/direct/npu_matrix_direct_requant_issue.sv \
		matrix/direct/npu_matrix_direct_l1_interface.sv \
		matrix/direct/npu_matrix_direct_array_status.sv \
		matrix/direct/npu_matrix_direct_quant_output_pack.sv \
		matrix/direct/npu_matrix_direct_profile_store.sv \
		matrix/direct/npu_matrix_direct_array_controller.sv \
	../common/npu_signed_byte_sum_pipeline.sv \
		matrix/tiles/npu_matrix_plane_reduce_pipeline.sv matrix/memory/npu_matrix_parallel_group_buffer.sv matrix/memory/npu_matrix_parallel_group_feeder.sv matrix/tiles/npu_matrix_parallel_row_merge.sv \
	matrix/memory/npu_matrix_parallel_tile_buffer.sv \
	matrix/direct/npu_matrix_parallel_tile_decode.sv \
	matrix/direct/npu_matrix_parallel_tile_engine.sv \
	matrix/group_requant/descriptor/npu_matrix_group_requant_direct_desc.sv \
	matrix/direct/npu_matrix_parallel_execution.sv \
	matrix/direct/npu_matrix_direct_array_engine.sv \
		tb/npu_pipelined_memory_model.sv \
		tb/tb_npu_matrix_direct_array_engine.sv
	vvp $(OBJ_ROOT)/matrix-direct-array/tb_npu_matrix_direct_array_engine.vvp \
		$(DIRECT_ARRAY_PLUSARGS)

# Equivalent Direct regression for hosts without Icarus. Simulation worker
# threads remain at the Verilator default; callers may set -j for build jobs.
matrix-direct-array-verilator:
	mkdir -p $(OBJ_ROOT)/matrix-direct-array-verilator
	$(VERILATOR) $(VFLAGS) --assert -CFLAGS "-O3" \
		--top-module tb_npu_matrix_direct_array_engine \
		-GW4A8_PROFILE=$(MATRIX_DIRECT_ARRAY_W4A8_PROFILE) \
		-GPHYSICAL_PE_COUNT=$(MATRIX_PHYSICAL_PE_COUNT) \
		-GL1_BASE_OFFSET=$(MATRIX_L1_BASE_OFFSET) \
		--Mdir $(OBJ_ROOT)/matrix-direct-array-verilator \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		matrix/array/npu_matrix_base_mul4x8.sv matrix/array/npu_matrix_segmented_adder64.sv \
		matrix/array/npu_matrix_outer_pe.sv matrix/array/npu_matrix_parallel_pkg.sv matrix/array/npu_matrix_parallel_pe_bank.sv matrix/array/npu_matrix_time_multiplexed_array.sv matrix/array/npu_reconfigurable_matrix_vector_array.sv \
		matrix/direct/npu_matrix_result_tile_store.sv \
  matrix/direct/npu_matrix_direct_array_datapath.sv matrix/direct/npu_matrix_requant_pipeline.sv \
		matrix/direct/npu_matrix_direct_array_pkg.sv \
		matrix/direct/npu_matrix_direct_command_geometry.sv \
		matrix/direct/npu_matrix_direct_command_config.sv \
		matrix/direct/npu_matrix_direct_requant_issue.sv \
		matrix/direct/npu_matrix_direct_l1_interface.sv \
		matrix/direct/npu_matrix_direct_array_status.sv \
		matrix/direct/npu_matrix_direct_quant_output_pack.sv \
		matrix/direct/npu_matrix_direct_profile_store.sv \
	../common/npu_signed_byte_sum_pipeline.sv \
		matrix/direct/npu_matrix_direct_array_controller.sv matrix/tiles/npu_matrix_plane_reduce_pipeline.sv matrix/memory/npu_matrix_parallel_group_buffer.sv matrix/memory/npu_matrix_parallel_group_feeder.sv matrix/tiles/npu_matrix_parallel_row_merge.sv \
	matrix/memory/npu_matrix_parallel_tile_buffer.sv \
	matrix/direct/npu_matrix_parallel_tile_decode.sv \
	matrix/direct/npu_matrix_parallel_tile_engine.sv \
	matrix/group_requant/descriptor/npu_matrix_group_requant_direct_desc.sv \
	matrix/direct/npu_matrix_parallel_execution.sv \
	matrix/direct/npu_matrix_direct_array_engine.sv \
		tb/npu_pipelined_memory_model.sv tb/tb_npu_matrix_direct_array_engine.sv
	$(OBJ_ROOT)/matrix-direct-array-verilator/Vtb_npu_matrix_direct_array_engine \
		$(DIRECT_ARRAY_PLUSARGS)

matrix-direct-array-w4a8-profile:
	$(MAKE) matrix-direct-array \
		MATRIX_DIRECT_ARRAY_W4A8_PROFILE=1 \
		DIRECT_ARRAY_PLUSARGS=+only_grouped_profile \
		OBJ_ROOT=$(OBJ_ROOT)/w4a8-profile

matrix-cache-credit:
	@set -e; mkdir -p $(OBJ_ROOT)/matrix-cache-credit; \
	for pe in 4 16; do for depth in 2 8; do \
	iverilog -g2012 -s tb_npu_matrix_direct_cache_credit \
		-Ptb_npu_matrix_direct_cache_credit.PHYSICAL_PE_COUNT=$$pe \
		-Ptb_npu_matrix_direct_cache_credit.OPERAND_FIFO_DEPTH=$$depth \
		-o $(OBJ_ROOT)/matrix-cache-credit/credit_$${pe}_$${depth}.vvp \
		$(PKG) \
		../common/npu_sync_sdp_ram.sv \
		../common/npu_sync_fifo.sv \
		matrix/array/npu_matrix_base_mul4x8.sv \
		matrix/array/npu_matrix_segmented_adder64.sv \
		matrix/array/npu_matrix_outer_pe.sv \
		matrix/array/npu_matrix_parallel_pkg.sv matrix/array/npu_matrix_parallel_pe_bank.sv matrix/array/npu_matrix_time_multiplexed_array.sv matrix/array/npu_reconfigurable_matrix_vector_array.sv \
		matrix/direct/npu_matrix_result_tile_store.sv \
  matrix/direct/npu_matrix_direct_array_datapath.sv \
		tb/tb_npu_matrix_direct_cache_credit.sv; \
	vvp $(OBJ_ROOT)/matrix-cache-credit/credit_$${pe}_$${depth}.vvp; \
	done; done

matrix-requant:
	mkdir -p $(OBJ_ROOT)/matrix-requant
	iverilog -g2012 -s tb_npu_matrix_requant_pipeline \
		-o $(OBJ_ROOT)/matrix-requant/tb_npu_matrix_requant_pipeline.vvp \
		matrix/direct/npu_matrix_requant_pipeline.sv \
		tb/tb_npu_matrix_requant_pipeline.sv
	vvp $(OBJ_ROOT)/matrix-requant/tb_npu_matrix_requant_pipeline.vvp

matrix-requant-zero-a:
	verilator --binary --timing -Wno-fatal \
		--top-module tb_npu_matrix_requant_zero_a_equiv \
		-Mdir $(OBJ_ROOT)/matrix-requant-zero-a \
		matrix/direct/npu_matrix_requant_pipeline.sv \
		tb/tb_npu_matrix_requant_zero_a_equiv.sv
	$(OBJ_ROOT)/matrix-requant-zero-a/Vtb_npu_matrix_requant_zero_a_equiv

matrix-group-requant-scale:
	mkdir -p $(OBJ_ROOT)/matrix-group-requant-scale
	iverilog -g2012 -s tb_npu_matrix_group_requant_scale_mul \
		-o $(OBJ_ROOT)/matrix-group-requant-scale/tb_npu_matrix_group_requant_scale_mul.vvp \
		matrix/group_requant/datapath/npu_matrix_group_requant_scale_mul.sv \
		tb/tb_npu_matrix_group_requant_scale_mul.sv
	vvp $(OBJ_ROOT)/matrix-group-requant-scale/tb_npu_matrix_group_requant_scale_mul.vvp

matrix-group-requant-scale-align:
	mkdir -p $(OBJ_ROOT)/matrix-group-requant-scale-align
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_group_requant_scale_align \
		--Mdir $(OBJ_ROOT)/matrix-group-requant-scale-align \
		matrix/group_requant/datapath/npu_matrix_group_requant_scale_align_pkg.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_scale_align.sv \
		tb/tb_npu_matrix_group_requant_scale_align.sv
	$(OBJ_ROOT)/matrix-group-requant-scale-align/Vtb_npu_matrix_group_requant_scale_align

matrix-group-requant-exec:
	mkdir -p $(OBJ_ROOT)/matrix-group-requant-exec
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_group_requant_engine \
		-GL1_BASE_OFFSET=$(MATRIX_L1_BASE_OFFSET) \
		-GPHYSICAL_PE_COUNT=$(MATRIX_PHYSICAL_PE_COUNT) \
		--Mdir $(OBJ_ROOT)/matrix-group-requant-exec \
		../npu_rtl_pkg.sv $(PKG) \
		../control/frontend/npu_inline_desc_decode_pkg.sv \
		../control/frontend/npu_inline_complex_desc_decode.sv \
		../control/frontend/npu_inline_desc_decode.sv \
		$(MATRIX_SRCS) ../control/system/npu_numeric_monitor.sv tb/npu_pipelined_memory_model.sv tb/npu_matrix_group_requant_final_pipeline_monitor.sv tb/tb_npu_matrix_group_requant_engine.sv
	$(OBJ_ROOT)/matrix-group-requant-exec/Vtb_npu_matrix_group_requant_engine

matrix-group-requant-final-rne-stream:
	mkdir -p $(OBJ_ROOT)/matrix-group-requant-final-rne-stream
	$(VERILATOR) $(VFLAGS) --assert -j 32 --top-module tb_npu_matrix_group_requant_final_rne_stream \
		--Mdir $(OBJ_ROOT)/matrix-group-requant-final-rne-stream \
		matrix/group_requant/datapath/npu_matrix_group_requant_final_rne.sv \
		tb/tb_npu_matrix_group_requant_final_rne_stream.sv
	$(OBJ_ROOT)/matrix-group-requant-final-rne-stream/Vtb_npu_matrix_group_requant_final_rne_stream

matrix-group-requant-final-stream: matrix-group-requant-exec
	$(OBJ_ROOT)/matrix-group-requant-exec/Vtb_npu_matrix_group_requant_engine +l1_stalls
	$(OBJ_ROOT)/matrix-group-requant-exec/Vtb_npu_matrix_group_requant_engine +l1_stalls +final_fault=0
	$(OBJ_ROOT)/matrix-group-requant-exec/Vtb_npu_matrix_group_requant_engine +l1_stalls +final_fault=3
	$(OBJ_ROOT)/matrix-group-requant-exec/Vtb_npu_matrix_group_requant_engine +l1_stalls +final_fault=15

matrix-group-requant-profile:
	mkdir -p $(OBJ_ROOT)/matrix-group-requant-profile
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_group_requant_profile_stream \
		--Mdir $(OBJ_ROOT)/matrix-group-requant-profile \
		../npu_rtl_pkg.sv $(PKG) \
		matrix/group_requant/control/npu_matrix_group_requant_numeric_events.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_scale_align_pkg.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_store_pack_pkg.sv \
		matrix/group_requant/descriptor/npu_matrix_group_requant_desc_decode.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_l1_port.sv \
		matrix/group_requant/descriptor/npu_matrix_group_requant_direct_desc.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_scale_mul.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_final_pipeline.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_final_rne.sv \
		../common/npu_sync_sdp_ram.sv \
		../common/npu_sync_fifo.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_accum_pipeline.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_parallel_accum.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_tile_max_pipeline.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_scale_align.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_store_pack.sv \
		matrix/group_requant/descriptor/npu_matrix_group_requant_profile_decode.sv \
		matrix/group_requant/descriptor/npu_matrix_group_requant_context_pkg.sv \
		matrix/group_requant/descriptor/npu_matrix_group_requant_address_pkg.sv \
		matrix/group_requant/descriptor/npu_matrix_group_requant_address.sv \
		matrix/group_requant/descriptor/npu_matrix_group_requant_context.sv \
		matrix/group_requant/control/npu_matrix_group_requant_control_pkg.sv \
		matrix/group_requant/control/npu_matrix_group_requant_setup_step.sv \
		matrix/group_requant/control/npu_matrix_group_requant_accum_step.sv \
		matrix/group_requant/control/npu_matrix_group_requant_reduce_step.sv \
		matrix/group_requant/control/npu_matrix_group_requant_final_step.sv \
		matrix/group_requant/control/npu_matrix_group_requant_control_registers.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_high_word_check.sv \
  matrix/group_requant/control/npu_matrix_group_requant_profile_retire_step.sv \
  matrix/group_requant/memory/npu_matrix_group_profile_buffer.sv \
  matrix/group_requant/control/npu_matrix_group_requant_controller.sv \
		tb/tb_npu_matrix_group_requant_profile_stream.sv
	$(OBJ_ROOT)/matrix-group-requant-profile/Vtb_npu_matrix_group_requant_profile_stream

matrix-group-requant-bubble-bench:
	mkdir -p $(OBJ_ROOT)/matrix-group-requant-bubble-bench
	$(VERILATOR) $(VFLAGS) -j 1 --top-module tb_npu_matrix_group_requant_bubble_bench \
		--Mdir $(OBJ_ROOT)/matrix-group-requant-bubble-bench \
		../npu_rtl_pkg.sv $(PKG) \
		$(MATRIX_SRCS) \
		tb/npu_pipelined_memory_model.sv \
		tb/npu_matrix_group_requant_final_pipeline_monitor.sv \
		tb/tb_npu_matrix_group_requant_bubble_bench.sv
	$(OBJ_ROOT)/matrix-group-requant-bubble-bench/Vtb_npu_matrix_group_requant_bubble_bench
	$(OBJ_ROOT)/matrix-group-requant-bubble-bench/Vtb_npu_matrix_group_requant_bubble_bench +l1_stalls

matrix-group-requant-group-pipeline:
	mkdir -p $(OBJ_ROOT)/matrix-group-requant-group-pipeline
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_group_requant_group_pipeline \
		--Mdir $(OBJ_ROOT)/matrix-group-requant-group-pipeline \
		../npu_rtl_pkg.sv $(PKG) \
		matrix/group_requant/control/npu_matrix_group_requant_numeric_events.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_scale_align_pkg.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_store_pack_pkg.sv \
		matrix/group_requant/descriptor/npu_matrix_group_requant_desc_decode.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_l1_port.sv \
		matrix/group_requant/descriptor/npu_matrix_group_requant_direct_desc.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_scale_mul.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_final_pipeline.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_final_rne.sv \
		../common/npu_sync_sdp_ram.sv \
		../common/npu_sync_fifo.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_accum_pipeline.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_parallel_accum.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_tile_max_pipeline.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_scale_align.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_store_pack.sv \
		matrix/group_requant/descriptor/npu_matrix_group_requant_profile_decode.sv \
		matrix/group_requant/descriptor/npu_matrix_group_requant_context_pkg.sv \
		matrix/group_requant/descriptor/npu_matrix_group_requant_address_pkg.sv \
		matrix/group_requant/descriptor/npu_matrix_group_requant_address.sv \
		matrix/group_requant/descriptor/npu_matrix_group_requant_context.sv \
		matrix/group_requant/control/npu_matrix_group_requant_control_pkg.sv \
		matrix/group_requant/control/npu_matrix_group_requant_setup_step.sv \
		matrix/group_requant/control/npu_matrix_group_requant_accum_step.sv \
		matrix/group_requant/control/npu_matrix_group_requant_reduce_step.sv \
		matrix/group_requant/control/npu_matrix_group_requant_final_step.sv \
		matrix/group_requant/control/npu_matrix_group_requant_control_registers.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_high_word_check.sv \
  matrix/group_requant/control/npu_matrix_group_requant_profile_retire_step.sv \
  matrix/group_requant/memory/npu_matrix_group_profile_buffer.sv \
  matrix/group_requant/control/npu_matrix_group_requant_controller.sv \
		tb/tb_npu_matrix_group_requant_group_pipeline.sv
	$(OBJ_ROOT)/matrix-group-requant-group-pipeline/Vtb_npu_matrix_group_requant_group_pipeline

matrix-group-requant-accum-pipeline:
	mkdir -p $(OBJ_ROOT)/matrix-group-requant-accum-pipeline
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_group_requant_accum_pipeline \
		--Mdir $(OBJ_ROOT)/matrix-group-requant-accum-pipeline \
		../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv matrix/group_requant/datapath/npu_matrix_group_requant_scale_mul.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_accum_pipeline.sv tb/tb_npu_matrix_group_requant_accum_pipeline.sv
	$(OBJ_ROOT)/matrix-group-requant-accum-pipeline/Vtb_npu_matrix_group_requant_accum_pipeline
	mkdir -p $(OBJ_ROOT)/matrix-group-requant-accum-backpressure
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_group_requant_accum_pipeline \
		--Mdir $(OBJ_ROOT)/matrix-group-requant-accum-backpressure \
		../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_scale_mul.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_accum_pipeline.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_parallel_accum.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_tile_max_pipeline.sv \
		tb/tb_npu_group_requant_accum_pipeline.sv
	$(OBJ_ROOT)/matrix-group-requant-accum-backpressure/Vtb_npu_group_requant_accum_pipeline

matrix-group-requant-scale-stream:
	mkdir -p $(OBJ_ROOT)/matrix-group-requant-scale-stream
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_group_requant_scale_stream \
		--Mdir $(OBJ_ROOT)/matrix-group-requant-scale-stream \
		matrix/group_requant/datapath/npu_matrix_group_requant_scale_mul.sv tb/tb_npu_matrix_group_requant_scale_stream.sv
	$(OBJ_ROOT)/matrix-group-requant-scale-stream/Vtb_npu_matrix_group_requant_scale_stream

matrix-group-requant-long-group:
	mkdir -p $(OBJ_ROOT)/matrix-group-requant-long-group
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_group_requant_long_group \
		--Mdir $(OBJ_ROOT)/matrix-group-requant-long-group \
		../npu_rtl_pkg.sv $(PKG) ../control/frontend/npu_inline_desc_decode_pkg.sv \
		../control/frontend/npu_inline_complex_desc_decode.sv \
		../control/frontend/npu_inline_desc_decode.sv \
		$(MATRIX_SRCS) $(MEM) tb/tb_npu_matrix_group_requant_long_group.sv
	$(OBJ_ROOT)/matrix-group-requant-long-group/Vtb_npu_matrix_group_requant_long_group +K=256
	$(OBJ_ROOT)/matrix-group-requant-long-group/Vtb_npu_matrix_group_requant_long_group +K=896
	$(OBJ_ROOT)/matrix-group-requant-long-group/Vtb_npu_matrix_group_requant_long_group +K=4864

# Compare identical Matrix data/arithmetic under two L1 service contracts.
# Default serial model is intentionally retained by the normal regression.
matrix-group-requant-supply-profile: matrix-group-requant-long-group
	mkdir -p $(OBJ_ROOT)/matrix-group-requant-supply-profile
	$(VERILATOR) $(VFLAGS) -O3 -CFLAGS "-O3" -j 8 +define+GROUP_REQUANT_PIPELINED_L1_TEST \
		--top-module tb_npu_matrix_group_requant_long_group \
		--Mdir $(OBJ_ROOT)/matrix-group-requant-supply-profile \
		../npu_rtl_pkg.sv $(PKG) ../control/frontend/npu_inline_desc_decode_pkg.sv \
		../control/frontend/npu_inline_complex_desc_decode.sv \
		../control/frontend/npu_inline_desc_decode.sv \
		$(MATRIX_SRCS) $(MEM) tb/npu_pipelined_memory_model.sv \
		tb/tb_npu_matrix_group_requant_long_group.sv
	$(OBJ_ROOT)/matrix-group-requant-supply-profile/Vtb_npu_matrix_group_requant_long_group +K=4864


matrix-group-requant-desc:
	mkdir -p $(OBJ_ROOT)/matrix-group-requant-desc
	iverilog -g2012 -s tb_npu_matrix_group_requant_desc_decode \
		-o $(OBJ_ROOT)/matrix-group-requant-desc/tb_npu_matrix_group_requant_desc_decode.vvp \
		matrix/group_requant/descriptor/npu_matrix_group_requant_desc_decode.sv \
		tb/tb_npu_matrix_group_requant_desc_decode.sv
	vvp $(OBJ_ROOT)/matrix-group-requant-desc/tb_npu_matrix_group_requant_desc_decode.vvp

matrix-width-contract:
	mkdir -p $(OBJ_ROOT)/matrix-width-contract
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_width_contract \
		--Mdir $(OBJ_ROOT)/matrix-width-contract \
		$(PKG) matrix/array/npu_matrix_base_mul4x8.sv \
		matrix/array/npu_matrix_segmented_adder64.sv \
		matrix/array/npu_matrix_outer_pe.sv tb/tb_npu_matrix_width_contract.sv
	$(OBJ_ROOT)/matrix-width-contract/Vtb_npu_matrix_width_contract

matrix-quant-output-width:
	mkdir -p $(OBJ_ROOT)/matrix-quant-output-width
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_quant_output_width \
		--Mdir $(OBJ_ROOT)/matrix-quant-output-width \
		$(PKG) matrix/direct/npu_matrix_direct_quant_output_pack.sv \
		tb/tb_npu_matrix_quant_output_width.sv
	$(OBJ_ROOT)/matrix-quant-output-width/Vtb_npu_matrix_quant_output_width

matrix-w4a8-lane-width:
	mkdir -p $(OBJ_ROOT)/matrix-w4a8-lane-width
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_w4a8_lane_width \
		--Mdir $(OBJ_ROOT)/matrix-w4a8-lane-width \
		$(PKG) matrix/array/npu_matrix_base_mul4x8.sv \
		matrix/array/npu_matrix_segmented_adder64.sv \
		matrix/array/npu_matrix_outer_pe.sv tb/tb_npu_matrix_w4a8_lane_width.sv
	$(OBJ_ROOT)/matrix-w4a8-lane-width/Vtb_npu_matrix_w4a8_lane_width

matrix-segmented-adder:
	mkdir -p $(OBJ_ROOT)/matrix-segmented-adder
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_segmented_adder64 \
		--Mdir $(OBJ_ROOT)/matrix-segmented-adder \
		$(PKG) matrix/array/npu_matrix_segmented_adder64.sv \
		tb/tb_npu_matrix_segmented_adder64.sv
	$(OBJ_ROOT)/matrix-segmented-adder/Vtb_npu_matrix_segmented_adder64

outer-pe-packed:
	mkdir -p $(OBJ_ROOT)/outer-pe-packed
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_outer_pe_packed \
		--Mdir $(OBJ_ROOT)/outer-pe-packed \
		$(PKG) matrix/array/npu_matrix_base_mul4x8.sv \
		matrix/array/npu_matrix_segmented_adder64.sv \
		matrix/array/npu_matrix_outer_pe.sv \
		tb/tb_npu_matrix_outer_pe_packed.sv
	$(OBJ_ROOT)/outer-pe-packed/Vtb_npu_matrix_outer_pe_packed

outer-pe-w4a8-compact:
	mkdir -p $(OBJ_ROOT)/outer-pe-w4a8-compact
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_outer_pe_w4a8_seed \
		--Mdir $(OBJ_ROOT)/outer-pe-w4a8-compact \
		$(PKG) matrix/array/npu_matrix_base_mul4x8.sv \
		matrix/array/npu_matrix_segmented_adder64.sv \
		matrix/array/npu_matrix_outer_pe.sv \
		tb/tb_npu_matrix_outer_pe_w4a8_seed.sv
	$(OBJ_ROOT)/outer-pe-w4a8-compact/Vtb_npu_matrix_outer_pe_w4a8_seed

vector:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_vector_engine \
		--Mdir $(OBJ_ROOT)/vector \
		$(PKG) \
		tb/tb_npu_vector_packed_mul_model.sv \
		tb/tb_npu_vector_pe_model.sv \
		vector/npu_vector_controller_pkg.sv \
		vector/npu_vector_exec_pipeline.sv \
		vector/npu_vector_datapath.sv \
		vector/npu_vector_controller.sv \
		vector/npu_vector_engine.sv \
		$(MEM) tb/tb_npu_vector_engine.sv
	$(OBJ_ROOT)/vector/Vtb_npu_vector_engine

vector-fast: vector

vector-serial:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_vector_engine \
		-GFAST_MUL_ENABLE=0 \
		--Mdir $(OBJ_ROOT)/vector-serial \
		$(PKG) \
		tb/tb_npu_vector_packed_mul_model.sv \
		tb/tb_npu_vector_pe_model.sv \
		vector/npu_vector_controller_pkg.sv \
		vector/npu_vector_exec_pipeline.sv \
		vector/npu_vector_datapath.sv \
		vector/npu_vector_controller.sv \
		vector/npu_vector_engine.sv \
		$(MEM) tb/tb_npu_vector_engine.sv
	$(OBJ_ROOT)/vector-serial/Vtb_npu_vector_engine

complex-input-cache:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert --top-module tb_npu_complex_input_cache \
		--Mdir $(OBJ_ROOT)/complex-input-cache \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/arithmetic/npu_complex_math_seq_pkg.sv complex/arithmetic/npu_fp32_add_pipeline.sv $(EXP_SRCS) \
		complex/arithmetic/npu_complex_i32_to_fp32_seq.sv complex/arithmetic/npu_complex_math_seq.sv \
		complex/arithmetic/npu_complex_math_dispatch.sv \
		complex/arithmetic/npu_complex_datapath.sv tb/tb_npu_complex_input_cache.sv
	$(OBJ_ROOT)/complex-input-cache/Vtb_npu_complex_input_cache

complex-rope-pipeline:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_complex_rope_pipeline \
		--Mdir $(OBJ_ROOT)/complex-rope-pipeline \
		complex/arithmetic/npu_complex_rope_pipeline.sv \
		tb/tb_npu_complex_rope_pipeline.sv
	$(OBJ_ROOT)/complex-rope-pipeline/Vtb_npu_complex_rope_pipeline

complex-rope-stream:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_complex_rope_stream \
		--Mdir $(OBJ_ROOT)/complex-rope-stream \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/arithmetic/npu_complex_rope_pipeline.sv \
		complex/streams/npu_complex_rope_stream.sv \
		tb/npu_pipelined_memory_model.sv \
		tb/tb_npu_complex_rope_stream.sv
	$(OBJ_ROOT)/complex-rope-stream/Vtb_npu_complex_rope_stream

fp32-add-pipeline:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_fp32_add_pipeline \
		--Mdir $(OBJ_ROOT)/fp32-add-pipeline \
		$(PKG) complex/arithmetic/npu_fp32_add_pipeline.sv \
		tb/tb_npu_fp32_add_pipeline.sv
	$(OBJ_ROOT)/fp32-add-pipeline/Vtb_npu_fp32_add_pipeline

complex-fp32-mac-stream:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_complex_fp32_mac_stream \
		--Mdir $(OBJ_ROOT)/complex-fp32-mac-stream \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/arithmetic/npu_mixed_fma_helpers_pkg.sv \
		complex/arithmetic/npu_mixed_fma_pipeline.sv \
		complex/arithmetic/npu_complex_fma_pair_share.sv \
		complex/streams/npu_complex_fp32_mac_stream.sv \
		tb/npu_pipelined_memory_model.sv \
		tb/tb_npu_complex_fp32_mac_stream.sv
	$(OBJ_ROOT)/complex-fp32-mac-stream/Vtb_npu_complex_fp32_mac_stream

.PHONY: complex-l1-row-reader
complex-l1-row-reader:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert -O3 -j 32 $(ROW_READER_TEST_ARGS) --top-module tb_npu_complex_l1_row_reader \
		--Mdir $(OBJ_ROOT)/complex-l1-row-reader \
		../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/memory/npu_complex_l1_row_reader.sv \
		tb/npu_pipelined_memory_model.sv tb/tb_npu_complex_l1_row_reader.sv
	$(OBJ_ROOT)/complex-l1-row-reader/Vtb_npu_complex_l1_row_reader

complex-pv-value-store:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert -O3 -j 32 --top-module tb_npu_complex_pv_value_store \
		--Mdir $(OBJ_ROOT)/complex-pv-value-store \
		../common/npu_sync_sdp_ram.sv complex/arithmetic/npu_complex_scaled_i16_pkg.sv complex/memory/npu_complex_pv_value_store.sv \
		tb/tb_npu_complex_pv_value_store.sv $(abspath tb/npu_pv_value_store_reference.cpp)
	$(OBJ_ROOT)/complex-pv-value-store/Vtb_npu_complex_pv_value_store

.PHONY: complex-pv-numerator-bypass
complex-pv-numerator-bypass:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert -O3 -j 32 --top-module tb_npu_complex_pv_numerator_bypass \
		--Mdir $(OBJ_ROOT)/complex-pv-numerator-bypass \
		complex/control/npu_complex_pv_numerator_bypass.sv tb/tb_npu_complex_pv_numerator_bypass.sv
	$(OBJ_ROOT)/complex-pv-numerator-bypass/Vtb_npu_complex_pv_numerator_bypass

complex-online-softmax-pv:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert -O3 -j 32 $(ONLINE_PV_TEST_ARGS) --top-module tb_npu_complex_online_softmax_pv \
		--Mdir $(OBJ_ROOT)/complex-online-softmax-pv \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/arithmetic/npu_complex_math_seq_pkg.sv complex/arithmetic/npu_fp32_add_pipeline.sv $(EXP_SRCS) \
		complex/arithmetic/npu_complex_i32_to_fp32_seq.sv complex/arithmetic/npu_complex_math_seq.sv \
		complex/arithmetic/npu_complex_math_dispatch.sv \
		complex/arithmetic/npu_mixed_fma_helpers_pkg.sv \
		complex/arithmetic/npu_mixed_fma_pipeline.sv \
		complex/arithmetic/npu_complex_fma_pair_share.sv \
		complex/memory/npu_complex_l1_row_reader.sv \
		complex/arithmetic/npu_complex_scaled_i16_pkg.sv \
		complex/control/npu_complex_pv_sum_prepare.sv \
		complex/control/npu_complex_pv_numerator_bypass.sv \
		complex/memory/npu_complex_pv_value_store.sv \
		complex/memory/npu_complex_pv_value_frontend.sv \
		complex/streams/npu_complex_online_softmax_pv.sv \
		tb/npu_online_pv_activity_monitor.sv tb/npu_pipelined_memory_model.sv tb/tb_npu_complex_online_softmax_pv.sv
	$(OBJ_ROOT)/complex-online-softmax-pv/Vtb_npu_complex_online_softmax_pv
	$(OBJ_ROOT)/complex-online-softmax-pv/Vtb_npu_complex_online_softmax_pv +stall

complex-fp32-sum-stream:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_complex_fp32_sum_stream \
		--Mdir $(OBJ_ROOT)/complex-fp32-sum-stream \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/arithmetic/npu_fp32_add_pipeline.sv \
		complex/streams/npu_complex_fp32_sum_stream.sv \
		tb/npu_pipelined_memory_model.sv \
		tb/tb_npu_complex_fp32_sum_stream.sv
	$(OBJ_ROOT)/complex-fp32-sum-stream/Vtb_npu_complex_fp32_sum_stream

complex:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert -Itb --top-module tb_npu_complex_engine \
		--Mdir $(OBJ_ROOT)/complex \
		$(COMPLEX_SRCS) ../control/system/npu_numeric_monitor.sv tb/npu_complex_control_snapshot_monitor.sv tb/npu_complex_rms_pipeline_monitor.sv tb/npu_complex_quant_pipeline_monitor.sv \
		$(MEM) tb/npu_pipelined_memory_model.sv tb/tb_npu_complex_engine.sv
	$(OBJ_ROOT)/complex/Vtb_npu_complex_engine $(COMPLEX_PLUSARGS)

mv-infra: mv-bypass-cache mv-l1-request-fifo mv-engine

mv-bypass-cache:
	mkdir -p $(OBJ_ROOT)/mv-bypass-cache
	iverilog -g2012 -s tb_npu_mv_bypass_cache \
		-o $(OBJ_ROOT)/mv-bypass-cache/tb_npu_mv_bypass_cache.vvp \
		context/npu_mv_bypass_cache.sv tb/tb_npu_mv_bypass_cache.sv
	vvp $(OBJ_ROOT)/mv-bypass-cache/tb_npu_mv_bypass_cache.vvp

mv-l1-request-fifo:
	mkdir -p $(OBJ_ROOT)/mv-l1-request-fifo
	iverilog -g2012 -s tb_npu_mv_l1_request_fifo \
		-o $(OBJ_ROOT)/mv-l1-request-fifo/tb_npu_mv_l1_request_fifo.vvp \
		context/npu_mv_l1_request_fifo.sv tb/tb_npu_mv_l1_request_fifo.sv
	vvp $(OBJ_ROOT)/mv-l1-request-fifo/tb_npu_mv_l1_request_fifo.vvp

mv-engine:
	mkdir -p $(OBJ_ROOT)/mv-engine
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_vector_engine \
		--Mdir $(OBJ_ROOT)/mv-engine \
		$(PKG) $(MV_ENGINE_SRCS) $(MEM) \
		tb/npu_two_port_banked_memory_model.sv \
		tb/tb_npu_matrix_vector_engine.sv
	$(OBJ_ROOT)/mv-engine/Vtb_npu_matrix_vector_engine

mv-infra-lint:
	$(VERILATOR) --lint-only -Wall --Wno-fatal \
		--top-module npu_mv_bypass_cache \
		context/npu_mv_bypass_cache.sv
	$(VERILATOR) --lint-only -Wall --Wno-fatal \
		--top-module npu_mv_memory_path \
		context/npu_mv_bypass_cache.sv context/npu_mv_l1_request_fifo.sv \
		context/npu_mv_memory_path.sv
	$(VERILATOR) --lint-only -Wall --Wno-fatal \
		--top-module npu_mv_l1_request_fifo \
		context/npu_mv_l1_request_fifo.sv
	$(VERILATOR) --lint-only -Wall --Wno-fatal --Wno-UNUSEDPARAM \
		--top-module npu_matrix_vector_engine \
		$(PKG) $(MV_ENGINE_SRCS)

lint: mv-infra-lint
	$(VERILATOR) --lint-only -Wall --Wno-fatal --Wno-UNUSEDPARAM \
		--top-module npu_dma_engine $(PKG) $(DMA_SRCS)
	$(VERILATOR) --lint-only -Wall --Wno-fatal --Wno-UNUSEDPARAM \
		--top-module npu_matrix_engine $(PKG) $(MATRIX_SRCS)
	$(VERILATOR) --lint-only -Wall --Wno-fatal --Wno-UNUSEDPARAM \
		--top-module npu_vector_engine $(PKG) \
		vector/npu_vector_controller_pkg.sv \
		vector/npu_vector_exec_pipeline.sv vector/npu_vector_datapath.sv \
		vector/npu_vector_controller.sv vector/npu_vector_engine.sv
	$(VERILATOR) --lint-only -Wall --Wno-fatal --Wno-UNUSEDPARAM \
		--top-module npu_complex_engine $(COMPLEX_SRCS)

clean:
	rm -rf $(OBJ_ROOT)

# Full public seed width must survive generic context storage compression.
matrix-pe-seed-accum:
	mkdir -p $(OBJ_ROOT)/matrix-pe-seed-accum
	$(VERILATOR) $(VFLAGS) -O3 -CFLAGS "-O3" -j 8 \
		--top-module tb_npu_matrix_pe_seed_accum \
		--Mdir $(OBJ_ROOT)/matrix-pe-seed-accum \
		$(PKG) matrix/array/npu_matrix_base_mul4x8.sv \
		matrix/array/npu_matrix_segmented_adder64.sv matrix/array/npu_matrix_outer_pe.sv \
		tb/tb_npu_matrix_pe_seed_accum.sv
	$(OBJ_ROOT)/matrix-pe-seed-accum/Vtb_npu_matrix_pe_seed_accum

.PHONY: complex-fma-pair-share
complex-fma-pair-share:
	mkdir -p $(OBJ_ROOT)/complex_fma_pair_share
	$(VERILATOR) $(VFLAGS) --assert --Mdir $(OBJ_ROOT)/complex_fma_pair_share \
		--top-module tb_npu_complex_fma_pair_share \
		complex/arithmetic/npu_complex_fma_pair_share.sv tb/tb_npu_complex_fma_pair_share.sv
	$(OBJ_ROOT)/complex_fma_pair_share/Vtb_npu_complex_fma_pair_share
	$(OBJ_ROOT)/complex_fma_pair_share/Vtb_npu_complex_fma_pair_share +steady

# 通用任务模式捕获/保持门禁：全 opcode、量化配置位和两种 generic 参数。
complex-task-modes:
	mkdir -p $(OBJ_ROOT)/complex-task-modes
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_complex_task_mode_registers \
		--Mdir $(OBJ_ROOT)/complex-task-modes $(PKG) \
		complex/control/npu_complex_controller_pkg.sv \
		complex/control/npu_complex_task_mode_registers.sv \
		tb/tb_npu_complex_task_mode_registers.sv
	$(OBJ_ROOT)/complex-task-modes/Vtb_npu_complex_task_mode_registers

# 固定 64-bit 字接口、物理分片流水和旧四 lane 数值合同的实际对照。
mixed-fma-word-pipeline:
	@set -e; for lanes in 1 2 4; do \
		mkdir -p $(OBJ_ROOT)/mixed-fma-word-pipeline_$$lanes; \
		$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j 8 \
			--output-split 10000 --output-split-cfuncs 5000 \
			--top-module tb_npu_mixed_fma_word_pipeline -GFP16_ELEMENTS=$$lanes \
			-GNATIVE_INPUT_FAST_PATH=$(NATIVE_FMA_TEST_FAST_PATH) \
			--Mdir $(OBJ_ROOT)/mixed-fma-word-pipeline_$$lanes \
			-MAKEFLAGS "OBJCACHE= VK_PCH_I_FAST= VK_PCH_I_SLOW=" \
			complex/arithmetic/npu_mixed_fma_helpers_pkg.sv \
			complex/arithmetic/npu_mixed_fma_pipeline.sv \
			complex/arithmetic/npu_mixed_fma_word_pipeline.sv \
			tb/tb_npu_mixed_fma_word_pipeline.sv; \
		$(OBJ_ROOT)/mixed-fma-word-pipeline_$$lanes/Vtb_npu_mixed_fma_word_pipeline; \
	done

.PHONY: complex-field-write-contract
complex-field-write-contract:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert --top-module tb_npu_complex_field_write_contract \
		--Mdir $(OBJ_ROOT)/complex-field-write-contract $(COMPLEX_SRCS) \
		tb/reference/npu_complex_control_admission_step_reference.sv \
		tb/reference/npu_complex_control_load_step_reference.sv \
		tb/reference/npu_complex_control_compute_step_reference.sv \
		tb/reference/npu_complex_control_math_step_reference.sv \
		tb/reference/npu_complex_control_retire_step_reference.sv \
		tb/tb_npu_complex_field_write_contract.sv
	$(OBJ_ROOT)/complex-field-write-contract/Vtb_npu_complex_field_write_contract


.PHONY: matrix-result-tile-store
matrix-result-tile-store:
	mkdir -p $(OBJ_ROOT)/matrix-result-tile-store
	@set -e; for bits in 33 34; do \
	  $(VERILATOR) $(VFLAGS) --assert --top-module tb_matrix_result_tile_store -GBITS=$$bits \
	    --Mdir $(OBJ_ROOT)/matrix-result-tile-store/bits$$bits \
	    ../common/npu_sync_sdp_ram.sv matrix/direct/npu_matrix_result_tile_store.sv tb/tb_npu_matrix_result_tile_store.sv; \
	  $(OBJ_ROOT)/matrix-result-tile-store/bits$$bits/Vtb_matrix_result_tile_store; \
	done

# 连续 group 计算组件；完整 NPU 接入与外存供数需要单独验证。
STREAM_TILE_BUILD_JOBS ?= 8
STREAM_TILE_SHAPES ?= "2 4" "8 16"
.PHONY: matrix-stream-tile
matrix-stream-tile:
	$(MAKE) -C $(PROJECT_ROOT)/cmodel build/libnpu_cmodel.a
	mkdir -p $(OBJ_ROOT)/matrix-stream-tile-reference
	$(CC) -std=c11 -O3 -Wall -Wextra -Werror -I$(PROJECT_ROOT)/cmodel/include \
		$(PROJECT_ROOT)/compiler/tests/matrix_stream_tile_cmodel_reference.c \
		$(PROJECT_ROOT)/cmodel/build/libnpu_cmodel.a -lm \
		-o $(OBJ_ROOT)/matrix-stream-tile-reference/runner
	$(OBJ_ROOT)/matrix-stream-tile-reference/runner $(OBJ_ROOT)/matrix-stream-tile-reference/results.hex
	@set -e; for shape in $(STREAM_TILE_SHAPES); do \
		set -- $$shape; rows=$$1; columns=$$2; \
		object_dir=$(OBJ_ROOT)/matrix-stream-tile_$${rows}_$${columns}; \
		mkdir -p "$$object_dir"; \
		$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j $(STREAM_TILE_BUILD_JOBS) --threads 2 \
			--output-split 10000 --output-split-cfuncs 5000 --unroll-count 16 --unroll-stmts 128 \
			-MAKEFLAGS "OBJCACHE= VK_PCH_I_FAST= VK_PCH_I_SLOW=" \
			--top-module tb_npu_matrix_stream_tile -GROWS=$$rows -GCOLUMNS=$$columns \
			--Mdir "$$object_dir" $(PKG) \
			../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
			matrix/array/npu_matrix_base_mul4x8.sv matrix/array/npu_matrix_segmented_adder64.sv \
			matrix/array/npu_matrix_outer_pe.sv matrix/tiles/npu_matrix_stream_tile.sv \
			tb/tb_npu_matrix_stream_tile.sv; \
		"$$object_dir/Vtb_npu_matrix_stream_tile" +cmodel_reference=$(OBJ_ROOT)/matrix-stream-tile-reference/results.hex; \
	done

# 两个完整 64-bit FMA 字并行；与旧单流水使用相同算子、数据和故障检查。
COMPLEX_STREAM_SLOTS ?= 8
.PHONY: complex-parallel-fma-stream
complex-parallel-fma-stream:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j 8 \
		--top-module tb_npu_complex_mixed_fma_stream -GSHARE_FMA=1 \
		-GPHYSICAL_PIPELINES=2 -GFP16_ELEMENTS=4 -GSTREAM_SLOTS=$(COMPLEX_STREAM_SLOTS) \
		--Mdir $(OBJ_ROOT)/complex-parallel-fma-stream \
		$(PKG) complex/arithmetic/npu_mixed_fma_helpers_pkg.sv ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/arithmetic/npu_mixed_fma_pipeline.sv complex/arithmetic/npu_mixed_fma_word_pipeline.sv complex/arithmetic/npu_complex_shared_fma_pipeline.sv \
		complex/arithmetic/npu_complex_float_to_fixed_lane.sv \
		complex/arithmetic/npu_complex_float_to_fixed_word_pipeline.sv \
		complex/streams/npu_complex_mixed_fma_stream.sv \
		tb/npu_pipelined_memory_model.sv tb/tb_npu_complex_mixed_fma_stream.sv
	$(OBJ_ROOT)/complex-parallel-fma-stream/Vtb_npu_complex_mixed_fma_stream
	$(OBJ_ROOT)/complex-parallel-fma-stream/Vtb_npu_complex_mixed_fma_stream +stall
	$(OBJ_ROOT)/complex-parallel-fma-stream/Vtb_npu_complex_mixed_fma_stream +add
	$(OBJ_ROOT)/complex-parallel-fma-stream/Vtb_npu_complex_mixed_fma_stream +add +stall

.PHONY: complex-parallel-fma
complex-parallel-fma:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j 8 --threads 2 \
		--top-module tb_npu_complex_parallel_fma \
		--Mdir $(OBJ_ROOT)/complex-parallel-fma \
		$(PKG) complex/arithmetic/npu_mixed_fma_helpers_pkg.sv ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/arithmetic/npu_mixed_fma_pipeline.sv complex/arithmetic/npu_mixed_fma_word_pipeline.sv \
		complex/arithmetic/npu_complex_shared_fma_pipeline.sv tb/tb_npu_complex_parallel_fma.sv
	$(OBJ_ROOT)/complex-parallel-fma/Vtb_npu_complex_parallel_fma

.PHONY: dma-l1-convert-banked
dma-l1-convert-banked:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) $(DMA_TEST_ARGS) -Itb --top-module tb_npu_dma_l1_convert_banked \
		--Mdir $(OBJ_ROOT)/dma-l1-convert-banked ../npu_rtl_pkg.sv $(PKG) $(DMA_SRCS) \
		../memory/npu_l1_bank_arbiter.sv ../memory/npu_l1buf.sv tb/tb_npu_dma_l1_convert_banked.sv
	$(OBJ_ROOT)/dma-l1-convert-banked/Vtb_npu_dma_l1_convert_banked $(DMA_BANKED_PLUSARGS)

.PHONY: dma-l1-segments-banked
dma-l1-segments-banked: DMA_BANKED_PLUSARGS=+segments
dma-l1-segments-banked: dma-l1-convert-banked

.PHONY: dma-l1-transpose-banked
dma-l1-transpose-banked: DMA_BANKED_PLUSARGS=+transposes
dma-l1-transpose-banked: dma-l1-convert-banked

.PHONY: matrix-tile-decode
matrix-tile-decode:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_tile_decode_equivalence \
		--Mdir $(OBJ_ROOT)/matrix-tile-decode ../npu_rtl_pkg.sv $(PKG) \
		matrix/direct/npu_matrix_parallel_tile_decode.sv tb/tb_npu_matrix_tile_decode.sv
	$(OBJ_ROOT)/matrix-tile-decode/Vtb_tile_decode_equivalence

.PHONY: dma-l1-convert-admission
dma-l1-convert-admission:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_dma_l1_convert_admission \
		--Mdir $(OBJ_ROOT)/dma-l1-convert-admission $(PKG) \
		dma/datapath/npu_dma_l1_convert_admission.sv tb/tb_npu_dma_l1_convert_admission.sv
	$(OBJ_ROOT)/dma-l1-convert-admission/Vtb_npu_dma_l1_convert_admission

.PHONY: matrix-group-requant-final-rne-stream

COMPLEX_REQUANT_SCALE_REUSE ?= 1
.PHONY: complex-fp32-requant-stream
complex-fp32-requant-stream:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j 32 \
		--top-module tb_npu_complex_fp32_requant_equivalence -GSCALE_REUSE=$(COMPLEX_REQUANT_SCALE_REUSE) \
		--Mdir $(OBJ_ROOT)/complex-fp32-requant-equivalence $(COMPLEX_SRCS) \
		tb/npu_quant_fault_memory_model.sv tb/tb_npu_complex_fp32_requant_equivalence.sv
	$(OBJ_ROOT)/complex-fp32-requant-equivalence/Vtb_npu_complex_fp32_requant_equivalence
	$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j 32 \
		--top-module tb_npu_complex_fp32_requant_asymmetric \
		--Mdir $(OBJ_ROOT)/complex-fp32-requant-asymmetric \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/arithmetic/npu_complex_fp32_to_int_pipeline.sv \
		complex/arithmetic/npu_complex_exact_requant_pipeline.sv \
		complex/streams/npu_complex_fp32_requant_stream.sv \
		tb/npu_quant_fault_memory_model.sv tb/tb_npu_complex_fp32_requant_asymmetric.sv
	$(OBJ_ROOT)/complex-fp32-requant-asymmetric/Vtb_npu_complex_fp32_requant_asymmetric

# 原生cmd128展开必须与共享宽阵列入口兼容；不只验证手写descriptor。
.PHONY: matrix-parallel-native-decode
matrix-parallel-native-decode:
	mkdir -p $(OBJ_ROOT)/matrix-parallel-native-decode
	$(VERILATOR) $(VFLAGS) --assert --top-module tb_npu_matrix_parallel_native_decode \
		--Mdir $(OBJ_ROOT)/matrix-parallel-native-decode \
		../npu_rtl_pkg.sv $(PKG) \
		../control/frontend/npu_inline_desc_decode_pkg.sv \
		../control/frontend/npu_inline_complex_desc_decode.sv \
		../control/frontend/npu_inline_desc_decode.sv \
		matrix/direct/npu_matrix_parallel_tile_decode.sv \
		tb/tb_npu_matrix_parallel_native_decode.sv
	$(OBJ_ROOT)/matrix-parallel-native-decode/Vtb_npu_matrix_parallel_native_decode

# 同一数值合同下比较四路与单路 ACCUM，包含背压、尾列与异常排空。
.PHONY: matrix-group-requant-parallel-accum
matrix-group-requant-parallel-accum:
	mkdir -p $(OBJ_ROOT)/matrix-group-requant-parallel-accum
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_group_requant_parallel_accum \
		--Mdir $(OBJ_ROOT)/matrix-group-requant-parallel-accum \
		../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_scale_mul.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_accum_pipeline.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_parallel_accum.sv \
		matrix/group_requant/datapath/npu_matrix_group_requant_tile_max_pipeline.sv \
		tb/tb_npu_group_requant_parallel_accum.sv
	$(OBJ_ROOT)/matrix-group-requant-parallel-accum/Vtb_npu_group_requant_parallel_accum

.PHONY: matrix-group-requant-tile-max-stream
matrix-group-requant-tile-max-stream:
	mkdir -p $(OBJ_ROOT)/matrix-group-requant-tile-max-stream
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_group_requant_tile_max_pipeline \
		--Mdir $(OBJ_ROOT)/matrix-group-requant-tile-max-stream \
		matrix/group_requant/datapath/npu_matrix_group_requant_tile_max_pipeline.sv \
		tb/tb_npu_group_requant_tile_max_pipeline.sv
	$(OBJ_ROOT)/matrix-group-requant-tile-max-stream/Vtb_npu_group_requant_tile_max_pipeline

.PHONY: matrix-operand-credit-stream
matrix-operand-credit-stream:
	@set -e; for group in 0 1; do \
		mkdir -p $(OBJ_ROOT)/matrix-operand-credit-stream-$$group; \
		$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_operand_credit_stream \
			-GGROUP_BUFFER=$$group -CFLAGS -O3 \
			--Mdir $(OBJ_ROOT)/matrix-operand-credit-stream-$$group \
			../npu_rtl_pkg.sv $(PKG) matrix/array/npu_matrix_parallel_pkg.sv \
			../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
			matrix/memory/npu_matrix_parallel_tile_buffer.sv \
			matrix/memory/npu_matrix_parallel_group_buffer.sv \
			tb/tb_npu_matrix_operand_credit_stream.sv; \
		$(OBJ_ROOT)/matrix-operand-credit-stream-$$group/Vtb_npu_matrix_operand_credit_stream; \
	done

.PHONY: matrix-parallel-pe-bank
matrix-parallel-pe-bank:
	mkdir -p $(OBJ_ROOT)/matrix-parallel-pe-bank
	$(VERILATOR) $(VFLAGS) --assert -CFLAGS -O3 \
		--top-module tb_npu_matrix_parallel_pe_bank \
		--Mdir $(OBJ_ROOT)/matrix-parallel-pe-bank \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		matrix/array/npu_matrix_base_mul4x8.sv matrix/array/npu_matrix_segmented_adder64.sv \
		matrix/array/npu_matrix_outer_pe.sv matrix/array/npu_matrix_parallel_pkg.sv \
		matrix/array/npu_matrix_parallel_pe_bank.sv matrix/tiles/npu_matrix_plane_reduce_pipeline.sv \
		tb/tb_npu_matrix_parallel_pe_bank.sv
	$(OBJ_ROOT)/matrix-parallel-pe-bank/Vtb_npu_matrix_parallel_pe_bank

# 真实16-bank L1与128PE联测：读取信用、反压、尾列、错误排空与连续计算。
MATRIX_GROUP_DATA_W ?= 256
MATRIX_GROUP_BANKS ?= 16
.PHONY: matrix-parallel-group-feeder
matrix-parallel-group-feeder:
	mkdir -p $(OBJ_ROOT)/matrix-parallel-group-feeder
	cd $(PROJECT_ROOT) && $(VERILATOR) $(VFLAGS) --assert -CFLAGS -O3 \
		--top-module tb_npu_matrix_parallel_group_feeder \
		-GDATA_W=$(MATRIX_GROUP_DATA_W) -GBANKS=$(MATRIX_GROUP_BANKS) \
		--Mdir $(OBJ_ROOT)/matrix-parallel-group-feeder \
		-f soc/rtl/filelists/npu_rtl.f \
		rtl/engines/tb/tb_npu_matrix_parallel_group_feeder.sv
	$(OBJ_ROOT)/matrix-parallel-group-feeder/Vtb_npu_matrix_parallel_group_feeder

# 验证原生浮点短前端与保留I2F长前端的有序切换、反压和clear。
NATIVE_FMA_TEST_FAST_PATH ?= 0
.PHONY: mixed-fma-native-input
mixed-fma-native-input:
	@set -e; for lanes in 1 4; do \
		mkdir -p $(OBJ_ROOT)/mixed-fma-native-input_$$lanes; \
		$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j 32 \
			--top-module tb_npu_mixed_fma_native_input -GFP16_LANES=$$lanes \
			--Mdir $(OBJ_ROOT)/mixed-fma-native-input_$$lanes \
			complex/arithmetic/npu_mixed_fma_helpers_pkg.sv \
			complex/arithmetic/npu_mixed_fma_pipeline.sv \
			tb/tb_npu_mixed_fma_native_input.sv; \
		$(OBJ_ROOT)/mixed-fma-native-input_$$lanes/Vtb_npu_mixed_fma_native_input; \
	done

# 精确RNE的独立有理数向量与真实L1流检查；生成器不复用CModel整数算法。
.PHONY: complex-exact-requant
complex-exact-requant:
	mkdir -p $(OBJ_ROOT)/exact-vectors
	python3 ../../compiler/tests/generate_exact_requant_vectors.py --output $(OBJ_ROOT)/exact-vectors
	$(CC) -std=c11 -O3 -Wall -Wextra -Werror -Wpedantic -I../../cmodel/include \
		../../compiler/tests/npu_exact_requant_vector_runner.c -o $(OBJ_ROOT)/exact-vectors/cmodel_integer_check
	$(OBJ_ROOT)/exact-vectors/cmodel_integer_check $(OBJ_ROOT)/exact-vectors/exact_vectors.txt
	$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j 32 \
		--top-module tb_npu_complex_exact_requant_pipeline --Mdir $(OBJ_ROOT)/exact-leaf \
		complex/arithmetic/npu_complex_exact_requant_pipeline.sv tb/tb_npu_complex_exact_requant_pipeline.sv
	$(OBJ_ROOT)/exact-leaf/Vtb_npu_complex_exact_requant_pipeline +vectors=$(OBJ_ROOT)/exact-vectors/exact_vectors.txt
	$(OBJ_ROOT)/exact-leaf/Vtb_npu_complex_exact_requant_pipeline +vectors=$(OBJ_ROOT)/exact-vectors/exact_vectors.txt +skip_reset +continuous
	$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j 32 \
		--top-module tb_npu_complex_exact_requant_stream --Mdir $(OBJ_ROOT)/exact-stream \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/arithmetic/npu_complex_fp32_to_int_pipeline.sv \
		complex/arithmetic/npu_complex_exact_requant_pipeline.sv complex/streams/npu_complex_fp32_requant_stream.sv \
		tb/npu_quant_fault_memory_model.sv tb/tb_npu_complex_exact_requant_stream.sv
	$(OBJ_ROOT)/exact-stream/Vtb_npu_complex_exact_requant_stream +rows=$(OBJ_ROOT)/exact-vectors/exact_rows.txt

# CModel-vs-RTL 0-LSB Matrix parity (Direct W4A8 zp=0..15 & MQR2/3/4).
VERILATOR_BUILD_JOBS ?= 1
MATRIX_PARITY_SRCS := \
	../npu_rtl_pkg.sv $(PKG) \
	../control/frontend/npu_inline_desc_decode_pkg.sv \
	../control/frontend/npu_inline_complex_desc_decode.sv \
	../control/frontend/npu_inline_desc_decode.sv \
	$(MATRIX_SRCS) \
	tb/npu_pipelined_memory_model.sv

.PHONY: matrix-parity-vectors matrix-direct-w4a8-parity matrix-mqr-parity matrix-cmodel-rtl-parity
matrix-parity-vectors:
	mkdir -p $(OBJ_ROOT)/matrix-parity
	$(MAKE) -C $(PROJECT_ROOT)/cmodel build/libnpu_cmodel.a
	$(CC) -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror \
		-I$(PROJECT_ROOT)/cmodel/include \
		$(PROJECT_ROOT)/cmodel/tools/gen_cmodel_rtl_matrix_parity.c \
		$(PROJECT_ROOT)/cmodel/build/libnpu_cmodel.a -lm \
		-o $(OBJ_ROOT)/matrix-parity/gen_cmodel_rtl_matrix_parity
	$(OBJ_ROOT)/matrix-parity/gen_cmodel_rtl_matrix_parity $(OBJ_ROOT)/matrix-parity/direct_w4a8_vectors.txt $(OBJ_ROOT)/matrix-parity/mqr_vectors.txt

matrix-direct-w4a8-parity: matrix-parity-vectors
	mkdir -p $(OBJ_ROOT)/matrix-direct-w4a8-parity
	$(VERILATOR) $(VFLAGS) --assert -j $(VERILATOR_BUILD_JOBS) \
		--top-module tb_npu_cmodel_rtl_direct_w4a8_parity \
		-GPHYSICAL_PE_COUNT=$(MATRIX_PHYSICAL_PE_COUNT) \
		--Mdir $(OBJ_ROOT)/matrix-direct-w4a8-parity \
		$(MATRIX_PARITY_SRCS) tb/tb_npu_cmodel_rtl_direct_w4a8_parity.sv
	$(OBJ_ROOT)/matrix-direct-w4a8-parity/Vtb_npu_cmodel_rtl_direct_w4a8_parity \
		+vectors=$(OBJ_ROOT)/matrix-parity/direct_w4a8_vectors.txt
	$(OBJ_ROOT)/matrix-direct-w4a8-parity/Vtb_npu_cmodel_rtl_direct_w4a8_parity \
		+vectors=$(OBJ_ROOT)/matrix-parity/direct_w4a8_vectors.txt +l1_stalls

matrix-mqr-parity: matrix-parity-vectors
	mkdir -p $(OBJ_ROOT)/matrix-mqr-parity
	$(VERILATOR) $(VFLAGS) --assert -j $(VERILATOR_BUILD_JOBS) \
		--top-module tb_npu_cmodel_rtl_mqr_parity \
		-GPHYSICAL_PE_COUNT=$(MATRIX_PHYSICAL_PE_COUNT) \
		--Mdir $(OBJ_ROOT)/matrix-mqr-parity \
		$(MATRIX_PARITY_SRCS) tb/tb_npu_cmodel_rtl_mqr_parity.sv
	$(OBJ_ROOT)/matrix-mqr-parity/Vtb_npu_cmodel_rtl_mqr_parity \
		+vectors=$(OBJ_ROOT)/matrix-parity/mqr_vectors.txt
	$(OBJ_ROOT)/matrix-mqr-parity/Vtb_npu_cmodel_rtl_mqr_parity \
		+vectors=$(OBJ_ROOT)/matrix-parity/mqr_vectors.txt +l1_stalls

matrix-cmodel-rtl-parity: matrix-direct-w4a8-parity matrix-mqr-parity

# CModel-vs-RTL Complex Engine 0-LSB 位级一致性回归（覆盖 ONLINE_SOFTMAX_PV/DYNAMIC_A8/FP32_MAC/RMSNORM/ROPE/QACT/EXACT_REQUANT）。
.PHONY: complex-cmodel-parity
complex-cmodel-parity:
	mkdir -p $(OBJ_ROOT)/complex-cmodel-parity
	$(MAKE) -C ../../cmodel build/libnpu_cmodel.a
	$(CC) -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror \
		-fno-fast-math -ffp-contract=off -fexcess-precision=standard \
		-I../../cmodel/include -I../../cmodel/src \
		../../cmodel/tools/gen_cmodel_rtl_complex_parity.c \
		../../cmodel/build/libnpu_cmodel.a -lm \
		-o $(OBJ_ROOT)/complex-cmodel-parity/gen_cmodel_rtl_complex_parity
	$(OBJ_ROOT)/complex-cmodel-parity/gen_cmodel_rtl_complex_parity \
		$(OBJ_ROOT)/complex-cmodel-parity/complex_parity_vectors.txt
	$(VERILATOR) $(VFLAGS) --assert -O2 -CFLAGS -O2 -j $(VERILATOR_BUILD_JOBS) -Itb \
		--top-module tb_npu_cmodel_rtl_complex_parity \
		--Mdir $(OBJ_ROOT)/complex-cmodel-parity/obj \
		$(COMPLEX_SRCS) $(MEM) tb/npu_pipelined_memory_model.sv \
		tb/tb_npu_cmodel_rtl_complex_parity.sv
	$(OBJ_ROOT)/complex-cmodel-parity/obj/Vtb_npu_cmodel_rtl_complex_parity \
		+vectors=$(OBJ_ROOT)/complex-cmodel-parity/complex_parity_vectors.txt
	$(OBJ_ROOT)/complex-cmodel-parity/obj/Vtb_npu_cmodel_rtl_complex_parity \
		+vectors=$(OBJ_ROOT)/complex-cmodel-parity/complex_parity_vectors.txt +stall
