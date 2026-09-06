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
export OBJCACHE :=

PKG := npu_engine_pkg.sv
MEM := tb/npu_single_beat_memory_model.sv
DMA_SRCS := \
	dma/npu_dma_datapath.sv \
	dma/npu_dma_system_to_l1_stream.sv \
	dma/npu_dma_controller.sv \
	dma/npu_dma_engine.sv
MATRIX_SRCS := \
	matrix/npu_matrix_scalar_local_psum_ram.sv \
	matrix/npu_matrix_scalar_datapath.sv \
	matrix/npu_matrix_scalar_engine.sv \
	matrix/npu_matrix_segmented_adder64.sv \
	matrix/npu_matrix_psum_pipeline.sv \
	matrix/npu_matrix_outer_accum_bank.sv \
	matrix/npu_matrix_outer_address_gen.sv \
	matrix/npu_matrix_outer_local_psum_ram.sv \
	matrix/npu_matrix_outer_psum_ram.sv \
	matrix/npu_matrix_outer_operand_buffer.sv \
	matrix/npu_matrix_outer_operand_packer.sv \
	matrix/npu_matrix_outer_operand_array_packer.sv \
	matrix/npu_matrix_outer_pe.sv \
	matrix/npu_matrix_outer_pe_array.sv \
	matrix/npu_matrix_outer_output_stage.sv \
	matrix/npu_matrix_multi_dtype_outer_datapath.sv \
	matrix/npu_matrix_multi_dtype_outer_controller.sv \
	matrix/npu_matrix_multi_dtype_outer_engine.sv \
	matrix/npu_matrix_direct_array_datapath.sv \
	matrix/npu_matrix_direct_array_controller.sv \
	matrix/npu_matrix_direct_array_engine.sv \
	matrix/npu_matrix_engine.sv
SHARED_MAC_SRCS := \
	matrix/npu_matrix_base_mul4.sv \
	matrix/npu_matrix_base_mul8.sv \
	shared_mac/npu_shared_mac_base_mul_stage.sv \
	shared_mac/npu_shared_mac_precision_compose.sv \
	shared_mac/npu_shared_mac_matrix_sum_tree.sv \
	shared_mac/npu_shared_mac_vector_product_pack.sv \
	shared_mac/npu_shared_mac_result_register.sv \
	shared_mac/npu_shared_mac_group.sv \
	shared_mac/npu_shared_mac_pe_array.sv \
	shared_mac/npu_mv_shared_mac_controller.sv \
	shared_mac/npu_mv_shared_mac_datapath.sv
OUTER_PE_SRCS := \
	matrix/npu_matrix_base_mul4.sv \
	matrix/npu_matrix_base_mul8.sv \
	matrix/npu_matrix_segmented_adder64.sv \
	matrix/npu_matrix_outer_pe.sv \
	matrix/npu_matrix_outer_pe_array.sv
DUAL_MATRIX_SRCS := \
	context/npu_matrix_context_dispatch.sv \
	context/npu_matrix_context_pe_router.sv \
	context/npu_matrix_context_l1_router.sv \
	context/npu_mv_l1_request_fifo.sv \
	context/npu_matrix_context_l1_request_stage.sv \
	context/npu_matrix_dual_context.sv
MV_ENGINE_SRCS := \
	$(MATRIX_SRCS) \
	$(SHARED_MAC_SRCS) \
	shared_mac/npu_mv_shared_mac.sv \
	vector/npu_vector_packed_mul.sv \
	vector/npu_vector_local_mul.sv \
	vector/npu_vector_exec_pipeline.sv \
	vector/npu_vector_datapath.sv \
	vector/npu_vector_controller.sv \
	vector/npu_vector_engine.sv \
	context/npu_mv_l1_arbiter.sv \
	context/npu_mv_l1_request_fifo.sv \
	context/npu_mv_bypass_cache.sv \
	context/npu_mv_memory_path.sv \
	context/npu_matrix_vector_engine.sv

.PHONY: all test lint dma matrix matrix-outer \
	matrix-psum-pipeline matrix-outer-accum matrix-outer-address \
	matrix-outer-packer \
	matrix-multi-dtype-outer matrix-multi-dtype-outer-8x8 \
	matrix-multi-dtype-outer-8x16 matrix-direct-array matrix-dual-context \
	matrix-context-l1-stage \
	shared-mac outer-pe outer-pe-4x4 outer-pe-packed \
	vector vector-fast vector-serial complex mv-infra \
	mv-l1-arbiter mv-bypass-cache mv-memory-path mv-l1-request-fifo \
	mv-shared-mac \
	mv-engine mv-infra-lint clean

all: test

test: dma matrix matrix-outer-address \
	matrix-multi-dtype-outer \
	matrix-context-l1-stage matrix-dual-context shared-mac outer-pe \
	outer-pe-4x4 outer-pe-packed vector \
	vector-serial complex mv-infra

dma:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_dma_engine \
		--Mdir $(OBJ_ROOT)/dma \
		$(PKG) $(DMA_SRCS) $(MEM) tb/tb_npu_dma_engine.sv
	$(OBJ_ROOT)/dma/Vtb_npu_dma_engine

matrix:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_engine \
		--Mdir $(OBJ_ROOT)/matrix \
		../npu_rtl_pkg.sv $(PKG) \
		../control/frontend/npu_inline_desc_decode.sv \
		$(MATRIX_SRCS) $(SHARED_MAC_SRCS) \
		$(MEM) tb/tb_npu_matrix_engine.sv
	$(OBJ_ROOT)/matrix/Vtb_npu_matrix_engine

matrix-dual-context:
	mkdir -p $(OBJ_ROOT)/matrix-dual-context
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_dual_context \
		--Mdir $(OBJ_ROOT)/matrix-dual-context \
		$(PKG) $(MATRIX_SRCS) $(SHARED_MAC_SRCS) \
		$(DUAL_MATRIX_SRCS) tb/npu_pipelined_memory_model.sv \
		tb/tb_npu_matrix_dual_context.sv
	$(OBJ_ROOT)/matrix-dual-context/Vtb_npu_matrix_dual_context

matrix-context-l1-stage:
	mkdir -p $(OBJ_ROOT)/matrix-context-l1-stage
	$(VERILATOR) $(VFLAGS) \
		--top-module tb_npu_matrix_context_l1_request_stage \
		--Mdir $(OBJ_ROOT)/matrix-context-l1-stage \
		context/npu_mv_l1_request_fifo.sv \
		context/npu_matrix_context_l1_router.sv \
		context/npu_matrix_context_l1_request_stage.sv \
		tb/npu_pipelined_memory_model.sv \
		tb/tb_npu_matrix_context_l1_request_stage.sv
	$(OBJ_ROOT)/matrix-context-l1-stage/Vtb_npu_matrix_context_l1_request_stage
	$(VERILATOR) $(VFLAGS) \
		--top-module tb_npu_matrix_context_l1_request_stage_random \
		--Mdir $(OBJ_ROOT)/matrix-context-l1-stage-random \
		context/npu_mv_l1_request_fifo.sv \
		context/npu_matrix_context_l1_router.sv \
		context/npu_matrix_context_l1_request_stage.sv \
		tb/tb_npu_matrix_context_l1_request_stage_random.sv
	$(OBJ_ROOT)/matrix-context-l1-stage-random/Vtb_npu_matrix_context_l1_request_stage_random

matrix-outer:
	mkdir -p $(OBJ_ROOT)/matrix-outer
	iverilog -g2012 -s tb_npu_matrix_outer_engine \
		-o $(OBJ_ROOT)/matrix-outer/tb_npu_matrix_outer_engine.vvp \
		$(PKG) matrix/npu_matrix_outer_psum_ram.sv matrix/npu_matrix_outer_engine.sv $(MEM) \
		tb/tb_npu_matrix_outer_engine.sv
	vvp $(OBJ_ROOT)/matrix-outer/tb_npu_matrix_outer_engine.vvp
	iverilog -g2012 -s tb_npu_matrix_outer_pipeline \
		-o $(OBJ_ROOT)/matrix-outer/tb_npu_matrix_outer_pipeline.vvp \
		$(PKG) matrix/npu_matrix_outer_psum_ram.sv matrix/npu_matrix_outer_engine.sv \
		tb/npu_pipelined_memory_model.sv \
		tb/tb_npu_matrix_outer_pipeline.sv
	vvp $(OBJ_ROOT)/matrix-outer/tb_npu_matrix_outer_pipeline.vvp

matrix-psum-pipeline:
	mkdir -p $(OBJ_ROOT)/matrix-psum-pipeline
	iverilog -g2012 -s tb_npu_matrix_psum_pipeline \
		-o $(OBJ_ROOT)/matrix-psum-pipeline/tb_npu_matrix_psum_pipeline.vvp \
		$(PKG) matrix/npu_matrix_segmented_adder64.sv \
		matrix/npu_matrix_psum_pipeline.sv \
		tb/tb_npu_matrix_psum_pipeline.sv
	vvp $(OBJ_ROOT)/matrix-psum-pipeline/tb_npu_matrix_psum_pipeline.vvp

matrix-outer-accum:
	mkdir -p $(OBJ_ROOT)/matrix-outer-accum
	iverilog -g2012 -s tb_npu_matrix_outer_accum_bank \
		-o $(OBJ_ROOT)/matrix-outer-accum/tb_npu_matrix_outer_accum_bank.vvp \
		$(PKG) matrix/npu_matrix_outer_accum_bank.sv \
		tb/tb_npu_matrix_outer_accum_bank.sv
	vvp $(OBJ_ROOT)/matrix-outer-accum/tb_npu_matrix_outer_accum_bank.vvp
	$(VERILATOR) --lint-only -Wall --Wno-fatal --Wno-UNUSEDPARAM \
		--top-module tb_npu_matrix_outer_accum_bank \
		--timing --timescale 1ns/1ps \
		$(PKG) matrix/npu_matrix_outer_accum_bank.sv \
		tb/tb_npu_matrix_outer_accum_bank.sv

matrix-outer-address:
	mkdir -p $(OBJ_ROOT)/matrix-outer-address
	iverilog -g2012 -s tb_npu_matrix_outer_address_gen \
		-o $(OBJ_ROOT)/matrix-outer-address/tb_npu_matrix_outer_address_gen.vvp \
		$(PKG) matrix/npu_matrix_outer_address_gen.sv \
		tb/tb_npu_matrix_outer_address_gen.sv
	vvp $(OBJ_ROOT)/matrix-outer-address/tb_npu_matrix_outer_address_gen.vvp
	$(VERILATOR) --lint-only -Wall --Wno-fatal --Wno-UNUSEDPARAM \
		--top-module tb_npu_matrix_outer_address_gen \
		--timing --timescale 1ns/1ps \
		$(PKG) matrix/npu_matrix_outer_address_gen.sv \
		tb/tb_npu_matrix_outer_address_gen.sv

matrix-outer-packer:
	mkdir -p $(OBJ_ROOT)/matrix-outer-packer
	iverilog -g2012 -s tb_npu_matrix_outer_operand_packer \
		-o $(OBJ_ROOT)/matrix-outer-packer/tb_npu_matrix_outer_operand_packer.vvp \
		$(PKG) matrix/npu_matrix_outer_operand_packer.sv \
		tb/tb_npu_matrix_outer_operand_packer.sv
	vvp $(OBJ_ROOT)/matrix-outer-packer/tb_npu_matrix_outer_operand_packer.vvp
	$(VERILATOR) --lint-only -Wall --Wno-fatal --Wno-UNUSEDPARAM \
		--top-module tb_npu_matrix_outer_operand_packer \
		--timing --timescale 1ns/1ps \
		$(PKG) matrix/npu_matrix_outer_operand_packer.sv \
		tb/tb_npu_matrix_outer_operand_packer.sv

matrix-multi-dtype-outer: matrix-psum-pipeline matrix-outer-accum \
	matrix-outer-packer matrix-multi-dtype-outer-8x8 \
	matrix-multi-dtype-outer-8x16
	mkdir -p $(OBJ_ROOT)/matrix-multi-dtype-outer
	iverilog -g2012 -s tb_npu_matrix_multi_dtype_outer_engine \
		-o $(OBJ_ROOT)/matrix-multi-dtype-outer/tb_npu_matrix_multi_dtype_outer_engine.vvp \
		$(PKG) \
		matrix/npu_matrix_segmented_adder64.sv \
		matrix/npu_matrix_psum_pipeline.sv \
		matrix/npu_matrix_outer_accum_bank.sv \
		matrix/npu_matrix_outer_address_gen.sv \
		matrix/npu_matrix_outer_local_psum_ram.sv \
		matrix/npu_matrix_outer_operand_buffer.sv \
		matrix/npu_matrix_outer_operand_packer.sv \
		matrix/npu_matrix_outer_operand_array_packer.sv \
		matrix/npu_matrix_segmented_adder64.sv \
		matrix/npu_matrix_outer_pe.sv \
		matrix/npu_matrix_outer_pe_array.sv \
		matrix/npu_matrix_outer_output_stage.sv \
		matrix/npu_matrix_multi_dtype_outer_datapath.sv \
		matrix/npu_matrix_multi_dtype_outer_controller.sv \
		matrix/npu_matrix_multi_dtype_outer_engine.sv \
		$(SHARED_MAC_SRCS) \
		$(MEM) tb/tb_npu_matrix_multi_dtype_outer_engine.sv
	vvp $(OBJ_ROOT)/matrix-multi-dtype-outer/tb_npu_matrix_multi_dtype_outer_engine.vvp

matrix-multi-dtype-outer-8x8:
	mkdir -p $(OBJ_ROOT)/matrix-multi-dtype-outer-8x8
	iverilog -g2012 -s tb_npu_matrix_multi_dtype_outer_engine \
		-Ptb_npu_matrix_multi_dtype_outer_engine.BASE_MUL_ROWS=8 \
		-Ptb_npu_matrix_multi_dtype_outer_engine.BASE_MUL_COLS=8 \
		-o $(OBJ_ROOT)/matrix-multi-dtype-outer-8x8/tb_npu_matrix_multi_dtype_outer_engine.vvp \
		$(PKG) \
		matrix/npu_matrix_segmented_adder64.sv \
		matrix/npu_matrix_psum_pipeline.sv \
		matrix/npu_matrix_outer_accum_bank.sv \
		matrix/npu_matrix_outer_address_gen.sv \
		matrix/npu_matrix_outer_local_psum_ram.sv \
		matrix/npu_matrix_outer_operand_buffer.sv \
		matrix/npu_matrix_outer_operand_packer.sv \
		matrix/npu_matrix_outer_operand_array_packer.sv \
		matrix/npu_matrix_outer_pe.sv \
		matrix/npu_matrix_outer_pe_array.sv \
		matrix/npu_matrix_outer_output_stage.sv \
		matrix/npu_matrix_multi_dtype_outer_datapath.sv \
		matrix/npu_matrix_multi_dtype_outer_controller.sv \
		matrix/npu_matrix_multi_dtype_outer_engine.sv \
		$(SHARED_MAC_SRCS) \
		$(MEM) tb/tb_npu_matrix_multi_dtype_outer_engine.sv
	vvp $(OBJ_ROOT)/matrix-multi-dtype-outer-8x8/tb_npu_matrix_multi_dtype_outer_engine.vvp

matrix-multi-dtype-outer-8x16:
	mkdir -p $(OBJ_ROOT)/matrix-multi-dtype-outer-8x16
	iverilog -g2012 -s tb_npu_matrix_multi_dtype_outer_engine \
		-Ptb_npu_matrix_multi_dtype_outer_engine.BASE_MUL_ROWS=8 \
		-Ptb_npu_matrix_multi_dtype_outer_engine.BASE_MUL_COLS=16 \
		-o $(OBJ_ROOT)/matrix-multi-dtype-outer-8x16/tb_npu_matrix_multi_dtype_outer_engine.vvp \
		$(PKG) \
		matrix/npu_matrix_segmented_adder64.sv \
		matrix/npu_matrix_psum_pipeline.sv \
		matrix/npu_matrix_outer_accum_bank.sv \
		matrix/npu_matrix_outer_address_gen.sv \
		matrix/npu_matrix_outer_local_psum_ram.sv \
		matrix/npu_matrix_outer_operand_buffer.sv \
	matrix/npu_matrix_outer_operand_packer.sv \
		matrix/npu_matrix_outer_operand_array_packer.sv \
		matrix/npu_matrix_outer_pe.sv \
		matrix/npu_matrix_outer_pe_array.sv \
		matrix/npu_matrix_outer_output_stage.sv \
		matrix/npu_matrix_multi_dtype_outer_datapath.sv \
		matrix/npu_matrix_multi_dtype_outer_controller.sv \
		matrix/npu_matrix_multi_dtype_outer_engine.sv \
		$(SHARED_MAC_SRCS) \
		$(MEM) tb/tb_npu_matrix_multi_dtype_outer_engine.sv
	vvp $(OBJ_ROOT)/matrix-multi-dtype-outer-8x16/tb_npu_matrix_multi_dtype_outer_engine.vvp

matrix-direct-array:
	mkdir -p $(OBJ_ROOT)/matrix-direct-array
	iverilog -g2012 -s tb_npu_matrix_direct_array_engine \
		-o $(OBJ_ROOT)/matrix-direct-array/tb_npu_matrix_direct_array_engine.vvp \
		$(PKG) \
		matrix/npu_matrix_base_mul4.sv \
		matrix/npu_matrix_base_mul8.sv \
		matrix/npu_matrix_outer_operand_buffer.sv \
		matrix/npu_matrix_outer_operand_array_packer.sv \
		matrix/npu_matrix_segmented_adder64.sv \
		matrix/npu_matrix_outer_pe.sv \
		matrix/npu_matrix_outer_pe_array.sv \
		matrix/npu_matrix_direct_array_datapath.sv \
		matrix/npu_matrix_direct_array_controller.sv \
		matrix/npu_matrix_direct_array_engine.sv \
		tb/npu_pipelined_memory_model.sv \
		tb/tb_npu_matrix_direct_array_engine.sv
	vvp $(OBJ_ROOT)/matrix-direct-array/tb_npu_matrix_direct_array_engine.vvp \
		$(DIRECT_ARRAY_PLUSARGS)

shared-mac:
	mkdir -p $(OBJ_ROOT)/shared-mac
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_shared_mac_pe_array \
		--Mdir $(OBJ_ROOT)/shared-mac \
		$(PKG) $(SHARED_MAC_SRCS) \
		tb/tb_npu_shared_mac_pe_array.sv
	$(OBJ_ROOT)/shared-mac/Vtb_npu_shared_mac_pe_array
	mkdir -p $(OBJ_ROOT)/shared-mac-16x16
	$(VERILATOR) $(VFLAGS) \
		--top-module tb_npu_shared_mac_pe_array_16x16 \
		--Mdir $(OBJ_ROOT)/shared-mac-16x16 \
		$(PKG) $(SHARED_MAC_SRCS) \
		tb/tb_npu_shared_mac_pe_array_16x16.sv
	$(OBJ_ROOT)/shared-mac-16x16/Vtb_npu_shared_mac_pe_array_16x16
	mkdir -p $(OBJ_ROOT)/shared-mac-8x16
	$(VERILATOR) $(VFLAGS) \
		--top-module tb_npu_shared_mac_pe_array_16x16 \
		-GBASE_MUL_ROWS=8 -GBASE_MUL_COLS=16 \
		--Mdir $(OBJ_ROOT)/shared-mac-8x16 \
		$(PKG) $(SHARED_MAC_SRCS) \
		tb/tb_npu_shared_mac_pe_array_16x16.sv
	$(OBJ_ROOT)/shared-mac-8x16/Vtb_npu_shared_mac_pe_array_16x16

outer-pe:
	mkdir -p $(OBJ_ROOT)/outer-pe
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_outer_pe_array \
		--Mdir $(OBJ_ROOT)/outer-pe \
		$(PKG) $(OUTER_PE_SRCS) \
		tb/tb_npu_matrix_outer_pe_array.sv
	$(OBJ_ROOT)/outer-pe/Vtb_npu_matrix_outer_pe_array

outer-pe-4x4:
	mkdir -p $(OBJ_ROOT)/outer-pe-4x4
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_outer_pe_array \
		-GPE_ROWS=4 -GPE_COLS=4 \
		--Mdir $(OBJ_ROOT)/outer-pe-4x4 \
		$(PKG) $(OUTER_PE_SRCS) \
		tb/tb_npu_matrix_outer_pe_array.sv
	$(OBJ_ROOT)/outer-pe-4x4/Vtb_npu_matrix_outer_pe_array

outer-pe-packed:
	mkdir -p $(OBJ_ROOT)/outer-pe-packed
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_outer_pe_packed \
		--Mdir $(OBJ_ROOT)/outer-pe-packed \
		$(PKG) matrix/npu_matrix_base_mul4.sv \
		matrix/npu_matrix_segmented_adder64.sv \
		matrix/npu_matrix_outer_pe.sv \
		tb/tb_npu_matrix_outer_pe_packed.sv
	$(OBJ_ROOT)/outer-pe-packed/Vtb_npu_matrix_outer_pe_packed

base-mul:
	mkdir -p $(OBJ_ROOT)/base-mul
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_base_mul \
		--Mdir $(OBJ_ROOT)/base-mul \
		matrix/npu_matrix_base_mul4.sv \
		matrix/npu_matrix_base_mul8.sv \
		tb/tb_npu_matrix_base_mul.sv
	$(OBJ_ROOT)/base-mul/Vtb_npu_matrix_base_mul

vector:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_vector_engine \
		--Mdir $(OBJ_ROOT)/vector \
		$(PKG) matrix/npu_matrix_base_mul4.sv matrix/npu_matrix_base_mul8.sv \
		vector/npu_vector_packed_mul.sv vector/npu_vector_local_mul.sv \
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
		$(PKG) matrix/npu_matrix_base_mul4.sv matrix/npu_matrix_base_mul8.sv \
		vector/npu_vector_packed_mul.sv vector/npu_vector_local_mul.sv \
		vector/npu_vector_exec_pipeline.sv \
		vector/npu_vector_datapath.sv \
		vector/npu_vector_controller.sv \
		vector/npu_vector_engine.sv \
		$(MEM) tb/tb_npu_vector_engine.sv
	$(OBJ_ROOT)/vector-serial/Vtb_npu_vector_engine

complex:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_complex_engine \
		--Mdir $(OBJ_ROOT)/complex \
		$(PKG) complex/npu_fp32_alu_seq.sv complex/npu_complex_math_seq.sv \
		complex/npu_complex_datapath.sv \
		complex/npu_complex_controller.sv \
		complex/npu_complex_engine.sv \
		$(MEM) tb/tb_npu_complex_engine.sv
	$(OBJ_ROOT)/complex/Vtb_npu_complex_engine

mv-infra: mv-l1-arbiter mv-bypass-cache mv-memory-path \
	mv-l1-request-fifo mv-shared-mac mv-engine

mv-l1-arbiter:
	mkdir -p $(OBJ_ROOT)/mv-l1-arbiter
	iverilog -g2012 -s tb_npu_mv_l1_arbiter \
		-o $(OBJ_ROOT)/mv-l1-arbiter/tb_npu_mv_l1_arbiter.vvp \
		context/npu_mv_l1_arbiter.sv tb/tb_npu_mv_l1_arbiter.sv
	vvp $(OBJ_ROOT)/mv-l1-arbiter/tb_npu_mv_l1_arbiter.vvp

mv-bypass-cache:
	mkdir -p $(OBJ_ROOT)/mv-bypass-cache
	iverilog -g2012 -s tb_npu_mv_bypass_cache \
		-o $(OBJ_ROOT)/mv-bypass-cache/tb_npu_mv_bypass_cache.vvp \
		context/npu_mv_bypass_cache.sv tb/tb_npu_mv_bypass_cache.sv
	vvp $(OBJ_ROOT)/mv-bypass-cache/tb_npu_mv_bypass_cache.vvp

mv-memory-path:
	mkdir -p $(OBJ_ROOT)/mv-memory-path
	iverilog -g2012 -s tb_npu_mv_memory_path \
		-o $(OBJ_ROOT)/mv-memory-path/tb_npu_mv_memory_path.vvp \
		context/npu_mv_l1_arbiter.sv context/npu_mv_bypass_cache.sv \
		context/npu_mv_memory_path.sv tb/tb_npu_mv_memory_path.sv
	vvp $(OBJ_ROOT)/mv-memory-path/tb_npu_mv_memory_path.vvp

mv-l1-request-fifo:
	mkdir -p $(OBJ_ROOT)/mv-l1-request-fifo
	iverilog -g2012 -s tb_npu_mv_l1_request_fifo \
		-o $(OBJ_ROOT)/mv-l1-request-fifo/tb_npu_mv_l1_request_fifo.vvp \
		context/npu_mv_l1_request_fifo.sv tb/tb_npu_mv_l1_request_fifo.sv
	vvp $(OBJ_ROOT)/mv-l1-request-fifo/tb_npu_mv_l1_request_fifo.vvp

mv-shared-mac:
	mkdir -p $(OBJ_ROOT)/mv-shared-mac
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_mv_shared_mac \
		--Mdir $(OBJ_ROOT)/mv-shared-mac \
		$(PKG) $(SHARED_MAC_SRCS) \
		shared_mac/npu_mv_shared_mac.sv tb/tb_npu_mv_shared_mac.sv
	$(OBJ_ROOT)/mv-shared-mac/Vtb_npu_mv_shared_mac

mv-engine:
	mkdir -p $(OBJ_ROOT)/mv-engine
	$(VERILATOR) $(VFLAGS) --top-module tb_npu_matrix_vector_engine \
		--Mdir $(OBJ_ROOT)/mv-engine \
		$(PKG) $(MV_ENGINE_SRCS) $(MEM) \
		tb/tb_npu_matrix_vector_engine.sv
	$(OBJ_ROOT)/mv-engine/Vtb_npu_matrix_vector_engine

mv-infra-lint:
	$(VERILATOR) --lint-only -Wall --Wno-fatal \
		--top-module npu_mv_l1_arbiter \
		context/npu_mv_l1_arbiter.sv
	$(VERILATOR) --lint-only -Wall --Wno-fatal \
		--top-module npu_mv_bypass_cache \
		context/npu_mv_bypass_cache.sv
	$(VERILATOR) --lint-only -Wall --Wno-fatal \
		--top-module npu_mv_memory_path \
		context/npu_mv_l1_arbiter.sv context/npu_mv_bypass_cache.sv \
		context/npu_mv_memory_path.sv
	$(VERILATOR) --lint-only -Wall --Wno-fatal \
		--top-module npu_mv_l1_request_fifo \
		context/npu_mv_l1_request_fifo.sv
	$(VERILATOR) --lint-only -Wall --Wno-fatal --Wno-UNUSEDPARAM \
		--top-module npu_mv_shared_mac \
		$(PKG) $(SHARED_MAC_SRCS) \
		shared_mac/npu_mv_shared_mac.sv
	$(VERILATOR) --lint-only -Wall --Wno-fatal --Wno-UNUSEDPARAM \
		--top-module npu_matrix_vector_engine \
		$(PKG) $(MV_ENGINE_SRCS)

lint: mv-infra-lint
	$(VERILATOR) --lint-only -Wall --Wno-fatal --Wno-UNUSEDPARAM \
		--top-module npu_dma_engine \
		$(PKG) $(DMA_SRCS)
	$(VERILATOR) --lint-only -Wall --Wno-fatal --Wno-UNUSEDPARAM \
		--top-module npu_matrix_engine \
		$(PKG) matrix/npu_matrix_base_mul4.sv \
		matrix/npu_matrix_base_mul8.sv $(MATRIX_SRCS)
	$(VERILATOR) --lint-only -Wall --Wno-fatal --Wno-UNUSEDPARAM \
		--top-module npu_matrix_dual_context \
		$(PKG) matrix/npu_matrix_base_mul4.sv \
		matrix/npu_matrix_base_mul8.sv $(MATRIX_SRCS) \
		$(DUAL_MATRIX_SRCS)
	$(VERILATOR) --lint-only -Wall --Wno-fatal --Wno-UNUSEDPARAM \
		--top-module npu_matrix_multi_dtype_outer_engine \
		$(PKG) \
		matrix/npu_matrix_base_mul4.sv \
		matrix/npu_matrix_base_mul8.sv \
		matrix/npu_matrix_segmented_adder64.sv \
		matrix/npu_matrix_psum_pipeline.sv \
		matrix/npu_matrix_outer_accum_bank.sv \
		matrix/npu_matrix_outer_address_gen.sv \
		matrix/npu_matrix_outer_local_psum_ram.sv \
		matrix/npu_matrix_outer_operand_buffer.sv \
		matrix/npu_matrix_outer_operand_packer.sv \
		matrix/npu_matrix_outer_operand_array_packer.sv \
		matrix/npu_matrix_outer_pe.sv \
		matrix/npu_matrix_outer_pe_array.sv \
		matrix/npu_matrix_outer_output_stage.sv \
		matrix/npu_matrix_multi_dtype_outer_datapath.sv \
		matrix/npu_matrix_multi_dtype_outer_controller.sv \
		matrix/npu_matrix_multi_dtype_outer_engine.sv
	$(VERILATOR) --lint-only -Wall --Wno-fatal --Wno-UNUSEDPARAM \
		--top-module npu_shared_mac_pe_array \
		$(PKG) $(SHARED_MAC_SRCS)
	$(VERILATOR) --lint-only -Wall --Wno-fatal --Wno-UNUSEDPARAM \
		--top-module npu_vector_engine \
		$(PKG) matrix/npu_matrix_base_mul4.sv matrix/npu_matrix_base_mul8.sv \
		vector/npu_vector_packed_mul.sv vector/npu_vector_local_mul.sv \
		vector/npu_vector_exec_pipeline.sv \
		vector/npu_vector_datapath.sv \
		vector/npu_vector_controller.sv \
		vector/npu_vector_engine.sv
	$(VERILATOR) --lint-only -Wall --Wno-fatal --Wno-UNUSEDPARAM \
		--top-module npu_complex_engine \
		$(PKG) complex/npu_fp32_alu_seq.sv complex/npu_complex_math_seq.sv \
		complex/npu_complex_datapath.sv \
		complex/npu_complex_controller.sv \
		complex/npu_complex_engine.sv

clean:
	rm -rf $(OBJ_ROOT)
