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
DIRECT_ARRAY_PLUSARGS ?=
MATRIX_DIRECT_ARRAY_W4A8_PROFILE ?= 0
export OBJCACHE :=

PKG := npu_engine_pkg.sv
MEM := tb/npu_single_beat_memory_model.sv
DMA_SRCS := \
	../common/npu_sync_sdp_ram.sv \
	../common/npu_sync_fifo.sv \
	dma/npu_dma_datapath.sv \
	dma/npu_dma_axis_rx_stream.sv \
	dma/npu_dma_system_to_l1_stream.sv \
	dma/npu_dma_l1_copy_pipeline.sv \
	dma/npu_dma_controller.sv \
	dma/npu_dma_engine.sv
MATRIX_SRCS := \
	../common/npu_sync_sdp_ram.sv \
	../common/npu_sync_fifo.sv \
	matrix/npu_matrix_mqr4_desc_decode.sv \
	matrix/npu_matrix_mqr4_scale_mul.sv \
	matrix/npu_matrix_mqr4_accum_pipeline.sv \
	matrix/npu_matrix_mqr4_controller.sv \
	matrix/npu_matrix_mqr4_summary_reduce.sv matrix/npu_matrix_mqr4_final_rne.sv \
	matrix/npu_matrix_base_mul4x8.sv \
	matrix/npu_matrix_scalar_local_psum_ram.sv \
	matrix/npu_matrix_scalar_datapath.sv \
	matrix/npu_matrix_scalar_engine.sv \
	matrix/npu_matrix_segmented_adder64.sv \
	matrix/npu_matrix_outer_pe.sv \
	matrix/npu_reconfigurable_matrix_vector_array.sv \
	matrix/npu_matrix_direct_array_datapath.sv \
	matrix/npu_matrix_requant_pipeline.sv \
	matrix/npu_matrix_direct_array_controller.sv \
	matrix/npu_matrix_direct_array_engine.sv \
	matrix/npu_matrix_engine.sv
MV_ENGINE_SRCS := \
	$(MATRIX_SRCS) \
	vector/npu_vector_exec_pipeline.sv \
	vector/npu_vector_datapath.sv \
	vector/npu_vector_controller.sv \
	vector/npu_vector_engine.sv \
	context/npu_mv_l1_request_fifo.sv \
	context/npu_mv_bypass_cache.sv \
	context/npu_mv_memory_path.sv \
	context/npu_matrix_vector_engine.sv

COMPLEX_SRCS := \
	$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
	complex/npu_complex_math_seq.sv \
	complex/npu_complex_datapath.sv \
	complex/npu_mixed_fma_pipeline.sv \
	complex/npu_fp32_add_pipeline.sv \
	complex/npu_complex_shared_fma_pipeline.sv \
	complex/npu_complex_fma_pair_share.sv \
	complex/npu_complex_fp32_add_stream.sv \
	complex/npu_complex_fp32_mac_stream.sv \
	complex/npu_complex_fp32_sum_stream.sv \
	complex/npu_complex_fp16_sum_stream.sv \
	complex/npu_complex_mixed_fma_stream.sv \
	complex/npu_complex_dynamic_a8_stream.sv \
	complex/npu_complex_rms_a8_stream.sv \
	complex/npu_complex_rope_pipeline.sv \
	complex/npu_complex_rope_stream.sv \
	complex/npu_complex_int8_lut_stream.sv \
	complex/npu_complex_int8_argmax_stream.sv \
	complex/npu_complex_quant_stream.sv \
	complex/npu_complex_online_softmax_pv.sv \
	../common/npu_byte_lookup_table.sv \
	complex/npu_complex_controller.sv \
	complex/npu_complex_engine.sv

.PHONY: all test lint dma dma-engine dma-stream dma-stream-prefetch matrix matrix-direct-array matrix-requant matrix-mqr4-wide matrix-mqr4-scale matrix-mqr4-exec matrix-mqr4-final-stream matrix-mqr4-profile matrix-mqr4-group-pipeline matrix-mqr4-accum-pipeline matrix-mqr4-scale-stream matrix-mqr4-long-group matrix-mqr4-supply-profile matrix-pe-seed-accum matrix-mqr4-desc \
	matrix-cache-credit matrix-array-context matrix-direct-array-verilator base-mul \
	outer-pe-packed outer-pe-w4a8-compact vector vector-fast vector-serial complex \
	complex-input-cache complex-rope-pipeline complex-rope-stream fp32-add-pipeline \
	fp32-mul-pipeline mixed-fma-pipeline complex-fp32-add-stream complex-fp32-mac-stream \
	complex-online-softmax-pv complex-mixed-fma-stream complex-shared-fma-stream complex-throughput complex-scalar-add-equivalence dma-axis-rx-stream eth-udp-parser \
	mv-infra mv-bypass-cache matrix-direct-array-w4a8-profile \
	mv-l1-request-fifo mv-engine mv-infra-lint clean

all: test

test: dma matrix matrix-array-context matrix-direct-array matrix-cache-credit matrix-requant matrix-mqr4-wide matrix-mqr4-scale matrix-mqr4-exec matrix-mqr4-group-pipeline matrix-mqr4-accum-pipeline matrix-mqr4-scale-stream matrix-mqr4-long-group matrix-mqr4-supply-profile matrix-pe-seed-accum matrix-mqr4-desc base-mul outer-pe-packed \
	vector vector-serial complex complex-input-cache complex-rope-pipeline \
	complex-rope-stream fp32-add-pipeline fp32-mul-pipeline mixed-fma-pipeline \
	complex-fp32-add-stream complex-fp32-mac-stream complex-mixed-fma-stream complex-shared-fma-stream complex-throughput complex-scalar-add-equivalence eth-udp-parser mv-infra

fp32-mul-pipeline:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_fp32_mul_pipeline \
		--Mdir $(OBJ_ROOT)/fp32-mul-pipeline \
		$(PKG) complex/npu_fp32_mul_pipeline.sv \
		tb/tb_npu_fp32_mul_pipeline.sv
	$(OBJ_ROOT)/fp32-mul-pipeline/Vtb_npu_fp32_mul_pipeline

complex-mixed-fma-stream:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j 8 \
		--top-module tb_npu_complex_mixed_fma_stream \
		--Mdir $(OBJ_ROOT)/complex-mixed-fma-stream \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/npu_mixed_fma_pipeline.sv complex/npu_complex_shared_fma_pipeline.sv \
		complex/npu_complex_mixed_fma_stream.sv \
		tb/npu_pipelined_memory_model.sv tb/tb_npu_complex_mixed_fma_stream.sv
	$(OBJ_ROOT)/complex-mixed-fma-stream/Vtb_npu_complex_mixed_fma_stream
	$(OBJ_ROOT)/complex-mixed-fma-stream/Vtb_npu_complex_mixed_fma_stream +stall

complex-shared-fma-stream:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j 8 \
		--top-module tb_npu_complex_mixed_fma_stream -GSHARE_FMA=1 \
		--Mdir $(OBJ_ROOT)/complex-shared-fma-stream \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/npu_mixed_fma_pipeline.sv complex/npu_complex_shared_fma_pipeline.sv \
		complex/npu_complex_mixed_fma_stream.sv \
		tb/npu_pipelined_memory_model.sv tb/tb_npu_complex_mixed_fma_stream.sv
	$(OBJ_ROOT)/complex-shared-fma-stream/Vtb_npu_complex_mixed_fma_stream
	$(OBJ_ROOT)/complex-shared-fma-stream/Vtb_npu_complex_mixed_fma_stream +stall

complex-scalar-add-equivalence:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j 8 \
		--top-module tb_npu_complex_scalar_add_equivalence \
		--Mdir $(OBJ_ROOT)/complex-scalar-add-equivalence \
		$(PKG) complex/npu_fp32_add_pipeline.sv complex/npu_mixed_fma_pipeline.sv \
		tb/tb_npu_complex_scalar_add_equivalence.sv
	$(OBJ_ROOT)/complex-scalar-add-equivalence/Vtb_npu_complex_scalar_add_equivalence

complex-throughput:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --assert -O3 -CFLAGS -O3 -j 8 -Itb \
		+define+COMPLEX_PIPELINED_TEST --top-module tb_npu_complex_engine \
		--Mdir $(OBJ_ROOT)/complex-throughput $(COMPLEX_SRCS) \
		$(MEM) tb/npu_pipelined_memory_model.sv tb/tb_npu_complex_engine.sv
	$(OBJ_ROOT)/complex-throughput/Vtb_npu_complex_engine
	$(OBJ_ROOT)/complex-throughput/Vtb_npu_complex_engine +stall

mixed-fma-pipeline:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_mixed_fma_pipeline \
		--Mdir $(OBJ_ROOT)/mixed-fma-pipeline \
		complex/npu_mixed_fma_pipeline.sv \
		complex/npu_complex_fma_pair_share.sv \
		tb/tb_npu_mixed_fma_pipeline.sv
		tb/tb_npu_complex_fma_pair_share.sv
	$(OBJ_ROOT)/mixed-fma-pipeline/Vtb_npu_mixed_fma_pipeline

dma: dma-engine dma-stream dma-axis-rx-stream

dma-engine:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_dma_engine \
		--Mdir $(OBJ_ROOT)/dma \
		$(PKG) $(DMA_SRCS) $(MEM) tb/tb_npu_dma_engine.sv
	$(OBJ_ROOT)/dma/Vtb_npu_dma_engine

dma-stream:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_dma_system_to_l1_stream \
		--Mdir $(OBJ_ROOT)/dma-stream \
		$(PKG) ../common/npu_sync_sdp_ram.sv \
		../common/npu_sync_fifo.sv dma/npu_dma_system_to_l1_stream.sv \
		tb/tb_npu_dma_system_to_l1_stream.sv
	$(OBJ_ROOT)/dma-stream/Vtb_npu_dma_system_to_l1_stream

dma-stream-prefetch:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_dma_system_to_l1_stream_prefetch \
		--Mdir $(OBJ_ROOT)/dma-stream-prefetch \
		$(PKG) ../common/npu_sync_sdp_ram.sv \
		../common/npu_sync_fifo.sv dma/npu_dma_system_to_l1_stream.sv \
		tb/tb_npu_dma_system_to_l1_stream_prefetch.sv
	$(OBJ_ROOT)/dma-stream-prefetch/Vtb_npu_dma_system_to_l1_stream_prefetch

dma-axis-rx-stream:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_dma_axis_rx_stream \
		--Mdir $(OBJ_ROOT)/dma-axis-rx-stream \
		dma/npu_dma_axis_rx_stream.sv tb/tb_npu_dma_axis_rx_stream.sv
	$(OBJ_ROOT)/dma-axis-rx-stream/Vtb_npu_dma_axis_rx_stream

eth-udp-parser:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_eth_udp_axis_parser \
		--Mdir $(OBJ_ROOT)/eth-udp-parser \
		dma/npu_eth_udp_axis_parser.sv tb/tb_npu_eth_udp_axis_parser.sv
	$(OBJ_ROOT)/eth-udp-parser/Vtb_npu_eth_udp_axis_parser

matrix:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_engine \
		--Mdir $(OBJ_ROOT)/matrix \
		../npu_rtl_pkg.sv $(PKG) \
		../control/frontend/npu_inline_desc_decode.sv \
		$(MATRIX_SRCS) \
		$(MEM) tb/tb_npu_matrix_engine.sv
	$(OBJ_ROOT)/matrix/Vtb_npu_matrix_engine

matrix-array-context:
	mkdir -p $(OBJ_ROOT)/matrix-array-context
	$(VERILATOR) $(VFLAGS) --assert --top-module tb_npu_reconfigurable_matrix_vector_array \
		--Mdir $(OBJ_ROOT)/matrix-array-context \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		matrix/npu_matrix_base_mul4x8.sv matrix/npu_matrix_segmented_adder64.sv \
		matrix/npu_matrix_outer_pe.sv matrix/npu_reconfigurable_matrix_vector_array.sv \
		tb/tb_npu_reconfigurable_matrix_vector_array.sv
	$(OBJ_ROOT)/matrix-array-context/Vtb_npu_reconfigurable_matrix_vector_array

matrix-direct-array:
	mkdir -p $(OBJ_ROOT)/matrix-direct-array
	iverilog -g2012 -s tb_npu_matrix_direct_array_engine \
		-Ptb_npu_matrix_direct_array_engine.W4A8_PROFILE=$(MATRIX_DIRECT_ARRAY_W4A8_PROFILE) \
		-o $(OBJ_ROOT)/matrix-direct-array/tb_npu_matrix_direct_array_engine.vvp \
		$(PKG) \
		../common/npu_sync_sdp_ram.sv \
		../common/npu_sync_fifo.sv \
		matrix/npu_matrix_base_mul4x8.sv \
		matrix/npu_matrix_segmented_adder64.sv \
		matrix/npu_matrix_outer_pe.sv \
		matrix/npu_reconfigurable_matrix_vector_array.sv \
		matrix/npu_matrix_direct_array_datapath.sv \
		matrix/npu_matrix_requant_pipeline.sv \
		matrix/npu_matrix_direct_array_controller.sv \
		matrix/npu_matrix_direct_array_engine.sv \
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
		--Mdir $(OBJ_ROOT)/matrix-direct-array-verilator \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		matrix/npu_matrix_base_mul4x8.sv matrix/npu_matrix_segmented_adder64.sv \
		matrix/npu_matrix_outer_pe.sv matrix/npu_reconfigurable_matrix_vector_array.sv \
		matrix/npu_matrix_direct_array_datapath.sv matrix/npu_matrix_requant_pipeline.sv \
		matrix/npu_matrix_direct_array_controller.sv matrix/npu_matrix_direct_array_engine.sv \
		tb/npu_pipelined_memory_model.sv tb/tb_npu_matrix_direct_array_engine.sv
	$(OBJ_ROOT)/matrix-direct-array-verilator/Vtb_npu_matrix_direct_array_engine \
		$(DIRECT_ARRAY_PLUSARGS)

matrix-direct-array-w4a8-profile:
	$(MAKE) matrix-direct-array \
		MATRIX_DIRECT_ARRAY_W4A8_PROFILE=1 \
		DIRECT_ARRAY_PLUSARGS=+only_grouped_profile \
		OBJ_ROOT=$(OBJ_ROOT)/w4a8-profile

matrix-cache-credit:
	mkdir -p $(OBJ_ROOT)/matrix-cache-credit
	iverilog -g2012 -s tb_npu_matrix_direct_cache_credit \
		-o $(OBJ_ROOT)/matrix-cache-credit/tb_npu_matrix_direct_cache_credit.vvp \
		$(PKG) \
		../common/npu_sync_sdp_ram.sv \
		../common/npu_sync_fifo.sv \
		matrix/npu_matrix_base_mul4x8.sv \
		matrix/npu_matrix_segmented_adder64.sv \
		matrix/npu_matrix_outer_pe.sv \
		matrix/npu_reconfigurable_matrix_vector_array.sv \
		matrix/npu_matrix_direct_array_datapath.sv \
		tb/tb_npu_matrix_direct_cache_credit.sv
	vvp $(OBJ_ROOT)/matrix-cache-credit/tb_npu_matrix_direct_cache_credit.vvp

matrix-requant:
	mkdir -p $(OBJ_ROOT)/matrix-requant
	iverilog -g2012 -s tb_npu_matrix_requant_pipeline \
		-o $(OBJ_ROOT)/matrix-requant/tb_npu_matrix_requant_pipeline.vvp \
		matrix/npu_matrix_requant_pipeline.sv \
		tb/tb_npu_matrix_requant_pipeline.sv
	vvp $(OBJ_ROOT)/matrix-requant/tb_npu_matrix_requant_pipeline.vvp

matrix-requant-zero-a:
	verilator --binary --timing -Wno-fatal \
		--top-module tb_npu_matrix_requant_zero_a_equiv \
		-Mdir $(OBJ_ROOT)/matrix-requant-zero-a \
		matrix/npu_matrix_requant_pipeline.sv \
		tb/tb_npu_matrix_requant_zero_a_equiv.sv
	$(OBJ_ROOT)/matrix-requant-zero-a/Vtb_npu_matrix_requant_zero_a_equiv

matrix-mqr4-wide:
	mkdir -p $(OBJ_ROOT)/matrix-mqr4-wide
	iverilog -g2012 -s tb_npu_matrix_mqr4_wide_reduce \
		-o $(OBJ_ROOT)/matrix-mqr4-wide/tb_npu_matrix_mqr4_wide_reduce.vvp \
		matrix/npu_matrix_mqr4_summary_reduce.sv matrix/npu_matrix_mqr4_final_rne.sv \
		tb/tb_npu_matrix_mqr4_wide_reduce.sv
	vvp $(OBJ_ROOT)/matrix-mqr4-wide/tb_npu_matrix_mqr4_wide_reduce.vvp

matrix-mqr4-scale:
	mkdir -p $(OBJ_ROOT)/matrix-mqr4-scale
	iverilog -g2012 -s tb_npu_matrix_mqr4_scale_mul \
		-o $(OBJ_ROOT)/matrix-mqr4-scale/tb_npu_matrix_mqr4_scale_mul.vvp \
		matrix/npu_matrix_mqr4_scale_mul.sv \
		tb/tb_npu_matrix_mqr4_scale_mul.sv
	vvp $(OBJ_ROOT)/matrix-mqr4-scale/tb_npu_matrix_mqr4_scale_mul.vvp

matrix-mqr4-exec:
	mkdir -p $(OBJ_ROOT)/matrix-mqr4-exec
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_mqr4_engine \
		--Mdir $(OBJ_ROOT)/matrix-mqr4-exec \
		../npu_rtl_pkg.sv $(PKG) \
		../control/frontend/npu_inline_desc_decode.sv \
		$(MATRIX_SRCS) tb/npu_pipelined_memory_model.sv tb/tb_npu_matrix_mqr4_engine.sv
	$(OBJ_ROOT)/matrix-mqr4-exec/Vtb_npu_matrix_mqr4_engine

matrix-mqr4-final-stream: matrix-mqr4-exec
	$(OBJ_ROOT)/matrix-mqr4-exec/Vtb_npu_matrix_mqr4_engine +l1_stalls
	$(OBJ_ROOT)/matrix-mqr4-exec/Vtb_npu_matrix_mqr4_engine +l1_stalls +final_fault=0
	$(OBJ_ROOT)/matrix-mqr4-exec/Vtb_npu_matrix_mqr4_engine +l1_stalls +final_fault=3
	$(OBJ_ROOT)/matrix-mqr4-exec/Vtb_npu_matrix_mqr4_engine +l1_stalls +final_fault=15

matrix-mqr4-profile:
	mkdir -p $(OBJ_ROOT)/matrix-mqr4-profile
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_mqr4_profile_stream \
		--Mdir $(OBJ_ROOT)/matrix-mqr4-profile \
		../npu_rtl_pkg.sv $(PKG) \
		matrix/npu_matrix_mqr4_desc_decode.sv \
		matrix/npu_matrix_mqr4_scale_mul.sv \
		matrix/npu_matrix_mqr4_final_rne.sv \
		../common/npu_sync_sdp_ram.sv \
		../common/npu_sync_fifo.sv \
		matrix/npu_matrix_mqr4_accum_pipeline.sv \
		matrix/npu_matrix_mqr4_controller.sv \
		tb/tb_npu_matrix_mqr4_profile_stream.sv
	$(OBJ_ROOT)/matrix-mqr4-profile/Vtb_npu_matrix_mqr4_profile_stream

matrix-mqr4-group-pipeline:
	mkdir -p $(OBJ_ROOT)/matrix-mqr4-group-pipeline
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_mqr4_group_pipeline \
		--Mdir $(OBJ_ROOT)/matrix-mqr4-group-pipeline \
		../npu_rtl_pkg.sv $(PKG) \
		matrix/npu_matrix_mqr4_desc_decode.sv \
		matrix/npu_matrix_mqr4_scale_mul.sv \
		matrix/npu_matrix_mqr4_final_rne.sv \
		../common/npu_sync_sdp_ram.sv \
		../common/npu_sync_fifo.sv \
		matrix/npu_matrix_mqr4_accum_pipeline.sv \
		matrix/npu_matrix_mqr4_controller.sv \
		tb/tb_npu_matrix_mqr4_group_pipeline.sv
	$(OBJ_ROOT)/matrix-mqr4-group-pipeline/Vtb_npu_matrix_mqr4_group_pipeline

matrix-mqr4-accum-pipeline:
	mkdir -p $(OBJ_ROOT)/matrix-mqr4-accum-pipeline
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_mqr4_accum_pipeline \
		--Mdir $(OBJ_ROOT)/matrix-mqr4-accum-pipeline \
		../common/npu_sync_fifo.sv matrix/npu_matrix_mqr4_scale_mul.sv \
		matrix/npu_matrix_mqr4_accum_pipeline.sv tb/tb_npu_matrix_mqr4_accum_pipeline.sv
	$(OBJ_ROOT)/matrix-mqr4-accum-pipeline/Vtb_npu_matrix_mqr4_accum_pipeline

matrix-mqr4-scale-stream:
	mkdir -p $(OBJ_ROOT)/matrix-mqr4-scale-stream
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_mqr4_scale_stream \
		--Mdir $(OBJ_ROOT)/matrix-mqr4-scale-stream \
		matrix/npu_matrix_mqr4_scale_mul.sv tb/tb_npu_matrix_mqr4_scale_stream.sv
	$(OBJ_ROOT)/matrix-mqr4-scale-stream/Vtb_npu_matrix_mqr4_scale_stream

matrix-mqr4-long-group:
	mkdir -p $(OBJ_ROOT)/matrix-mqr4-long-group
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_mqr4_long_group \
		--Mdir $(OBJ_ROOT)/matrix-mqr4-long-group \
		../npu_rtl_pkg.sv $(PKG) ../control/frontend/npu_inline_desc_decode.sv \
		$(MATRIX_SRCS) $(MEM) tb/tb_npu_matrix_mqr4_long_group.sv
	$(OBJ_ROOT)/matrix-mqr4-long-group/Vtb_npu_matrix_mqr4_long_group +K=256
	$(OBJ_ROOT)/matrix-mqr4-long-group/Vtb_npu_matrix_mqr4_long_group +K=896
	$(OBJ_ROOT)/matrix-mqr4-long-group/Vtb_npu_matrix_mqr4_long_group +K=4864

# Compare identical Matrix data/arithmetic under two L1 service contracts.
# Default serial model is intentionally retained by the normal regression.
matrix-mqr4-supply-profile: matrix-mqr4-long-group
	mkdir -p $(OBJ_ROOT)/matrix-mqr4-supply-profile
	$(VERILATOR) $(VFLAGS) -O3 -CFLAGS "-O3" -j 8 +define+MQR4_PIPELINED_L1_TEST \
		--top-module tb_npu_matrix_mqr4_long_group \
		--Mdir $(OBJ_ROOT)/matrix-mqr4-supply-profile \
		../npu_rtl_pkg.sv $(PKG) ../control/frontend/npu_inline_desc_decode.sv \
		$(MATRIX_SRCS) $(MEM) tb/npu_pipelined_memory_model.sv \
		tb/tb_npu_matrix_mqr4_long_group.sv
	$(OBJ_ROOT)/matrix-mqr4-supply-profile/Vtb_npu_matrix_mqr4_long_group +K=4864


matrix-mqr4-desc:
	mkdir -p $(OBJ_ROOT)/matrix-mqr4-desc
	iverilog -g2012 -s tb_npu_matrix_mqr4_desc_decode \
		-o $(OBJ_ROOT)/matrix-mqr4-desc/tb_npu_matrix_mqr4_desc_decode.vvp \
		matrix/npu_matrix_mqr4_desc_decode.sv \
		tb/tb_npu_matrix_mqr4_desc_decode.sv
	vvp $(OBJ_ROOT)/matrix-mqr4-desc/tb_npu_matrix_mqr4_desc_decode.vvp

outer-pe-packed:
	mkdir -p $(OBJ_ROOT)/outer-pe-packed
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_outer_pe_packed \
		--Mdir $(OBJ_ROOT)/outer-pe-packed \
		$(PKG) matrix/npu_matrix_base_mul4x8.sv \
		matrix/npu_matrix_segmented_adder64.sv \
		matrix/npu_matrix_outer_pe.sv \
		tb/tb_npu_matrix_outer_pe_packed.sv
	$(OBJ_ROOT)/outer-pe-packed/Vtb_npu_matrix_outer_pe_packed

outer-pe-w4a8-compact:
	mkdir -p $(OBJ_ROOT)/outer-pe-w4a8-compact
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_outer_pe_w4a8_seed \
		--Mdir $(OBJ_ROOT)/outer-pe-w4a8-compact \
		$(PKG) matrix/npu_matrix_base_mul4x8.sv \
		matrix/npu_matrix_segmented_adder64.sv \
		matrix/npu_matrix_outer_pe.sv \
		tb/tb_npu_matrix_outer_pe_w4a8_seed.sv
	$(OBJ_ROOT)/outer-pe-w4a8-compact/Vtb_npu_matrix_outer_pe_w4a8_seed

base-mul:
	mkdir -p $(OBJ_ROOT)/base-mul
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_base_mul \
		--Mdir $(OBJ_ROOT)/base-mul \
		matrix/npu_matrix_base_mul4.sv \
		tb/tb_npu_matrix_base_mul.sv
	$(OBJ_ROOT)/base-mul/Vtb_npu_matrix_base_mul

vector:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_vector_engine \
		--Mdir $(OBJ_ROOT)/vector \
		$(PKG) matrix/npu_matrix_base_mul4.sv \
		tb/tb_npu_vector_packed_mul_model.sv \
		tb/tb_npu_vector_pe_model.sv \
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
		$(PKG) matrix/npu_matrix_base_mul4.sv \
		tb/tb_npu_vector_packed_mul_model.sv \
		tb/tb_npu_vector_pe_model.sv \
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
		$(PKG) complex/npu_complex_math_seq.sv \
		complex/npu_complex_datapath.sv tb/tb_npu_complex_input_cache.sv
	$(OBJ_ROOT)/complex-input-cache/Vtb_npu_complex_input_cache

complex-rope-pipeline:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_complex_rope_pipeline \
		--Mdir $(OBJ_ROOT)/complex-rope-pipeline \
		complex/npu_complex_rope_pipeline.sv \
		tb/tb_npu_complex_rope_pipeline.sv
	$(OBJ_ROOT)/complex-rope-pipeline/Vtb_npu_complex_rope_pipeline

complex-rope-stream:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_complex_rope_stream \
		--Mdir $(OBJ_ROOT)/complex-rope-stream \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/npu_complex_rope_pipeline.sv \
		complex/npu_complex_rope_stream.sv \
		tb/npu_pipelined_memory_model.sv \
		tb/tb_npu_complex_rope_stream.sv
	$(OBJ_ROOT)/complex-rope-stream/Vtb_npu_complex_rope_stream

fp32-add-pipeline:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_fp32_add_pipeline \
		--Mdir $(OBJ_ROOT)/fp32-add-pipeline \
		$(PKG) complex/npu_fp32_add_pipeline.sv \
		tb/tb_npu_fp32_add_pipeline.sv
	$(OBJ_ROOT)/fp32-add-pipeline/Vtb_npu_fp32_add_pipeline

complex-fp32-add-stream:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_complex_fp32_add_stream \
		--Mdir $(OBJ_ROOT)/complex-fp32-add-stream \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/npu_fp32_add_pipeline.sv \
		complex/npu_complex_fp32_add_stream.sv \
		tb/npu_pipelined_memory_model.sv \
		tb/tb_npu_complex_fp32_add_stream.sv
	$(OBJ_ROOT)/complex-fp32-add-stream/Vtb_npu_complex_fp32_add_stream

complex-fp32-mac-stream:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_complex_fp32_mac_stream \
		--Mdir $(OBJ_ROOT)/complex-fp32-mac-stream \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/npu_mixed_fma_pipeline.sv \
		complex/npu_complex_fma_pair_share.sv \
		complex/npu_complex_fp32_mac_stream.sv \
		tb/npu_pipelined_memory_model.sv \
		tb/tb_npu_complex_fp32_mac_stream.sv
	$(OBJ_ROOT)/complex-fp32-mac-stream/Vtb_npu_complex_fp32_mac_stream

complex-online-softmax-pv:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_complex_online_softmax_pv \
		--Mdir $(OBJ_ROOT)/complex-online-softmax-pv \
		$(PKG) ../common/npu_sync_sdp_ram.sv complex/npu_complex_math_seq.sv \
		complex/npu_mixed_fma_pipeline.sv \
		complex/npu_complex_fma_pair_share.sv \
		complex/npu_complex_online_softmax_pv.sv \
		tb/npu_pipelined_memory_model.sv tb/tb_npu_complex_online_softmax_pv.sv
	$(OBJ_ROOT)/complex-online-softmax-pv/Vtb_npu_complex_online_softmax_pv
	$(OBJ_ROOT)/complex-online-softmax-pv/Vtb_npu_complex_online_softmax_pv +stall

complex-fp32-sum-stream:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_complex_fp32_sum_stream \
		--Mdir $(OBJ_ROOT)/complex-fp32-sum-stream \
		$(PKG) ../common/npu_sync_sdp_ram.sv ../common/npu_sync_fifo.sv \
		complex/npu_fp32_add_pipeline.sv \
		complex/npu_complex_fp32_sum_stream.sv \
		tb/npu_pipelined_memory_model.sv \
		tb/tb_npu_complex_fp32_sum_stream.sv
	$(OBJ_ROOT)/complex-fp32-sum-stream/Vtb_npu_complex_fp32_sum_stream

complex:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_complex_engine \
		--Mdir $(OBJ_ROOT)/complex \
		$(COMPLEX_SRCS) \
		$(MEM) tb/tb_npu_complex_engine.sv
	$(OBJ_ROOT)/complex/Vtb_npu_complex_engine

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
		context/npu_mv_bypass_cache.sv context/npu_mv_memory_path.sv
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
		$(PKG) matrix/npu_matrix_base_mul4x8.sv \
		matrix/npu_matrix_segmented_adder64.sv matrix/npu_matrix_outer_pe.sv \
		tb/tb_npu_matrix_pe_seed_accum.sv
	$(OBJ_ROOT)/matrix-pe-seed-accum/Vtb_npu_matrix_pe_seed_accum

.PHONY: complex-fma-pair-share
complex-fma-pair-share:
	mkdir -p $(OBJ_ROOT)/complex_fma_pair_share
	$(VERILATOR) $(VFLAGS) --assert --Mdir $(OBJ_ROOT)/complex_fma_pair_share \
		--top-module tb_npu_complex_fma_pair_share \
		complex/npu_complex_fma_pair_share.sv tb/tb_npu_complex_fma_pair_share.sv
	$(OBJ_ROOT)/complex_fma_pair_share/Vtb_npu_complex_fma_pair_share
	$(OBJ_ROOT)/complex_fma_pair_share/Vtb_npu_complex_fma_pair_share +steady
