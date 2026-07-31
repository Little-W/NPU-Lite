VERILATOR ?= verilator
PYTHON ?= python3
OBJ_ROOT ?= /tmp/dip_verilator
STREAM_ROWS ?= 256
VECTOR_FILE ?= /tmp/dip_random_vectors_n2.txt
VECTOR_SEED ?= 20250727
TILES_PER_MODE ?= 2

VFLAGS := --binary --sv --timing --assert -Wall \
	--timescale 1ns/1ps

ARITH_SRCS := \
	dip_base_mul4.sv \
	dip_base_add4.sv \
	dip_simd_dot_product.sv \
	dip_segmented_adder64.sv

RTL_SRCS := \
	$(ARITH_SRCS) \
	dip_pe.sv \
	dip_systolic_array.sv \
	dip_data_preprocess.sv \
	dip_gemm_core.sv

.PHONY: all test random-vectors native16-vectors pe-test preprocess-test \
	gemm-test native16-test int8-test n1-test utilization-test lint clean

all: test

test: pe-test preprocess-test gemm-test n1-test

pe-test:
	mkdir -p $(OBJ_ROOT)/pe
	$(VERILATOR) $(VFLAGS) \
		--top-module tb_dip_pe \
		--Mdir $(OBJ_ROOT)/pe \
		$(ARITH_SRCS) dip_pe.sv tb/tb_dip_pe.sv
	$(OBJ_ROOT)/pe/Vtb_dip_pe

preprocess-test:
	mkdir -p $(OBJ_ROOT)/preprocess
	$(VERILATOR) $(VFLAGS) \
		--top-module tb_dip_data_preprocess \
		--Mdir $(OBJ_ROOT)/preprocess \
		dip_data_preprocess.sv tb/tb_dip_data_preprocess.sv
	$(OBJ_ROOT)/preprocess/Vtb_dip_data_preprocess

random-vectors:
	$(PYTHON) tb/gen_random_vectors.py \
		--array-n 2 \
		--tiles-per-mode $(TILES_PER_MODE) \
		--modes int16 \
		--seed $(VECTOR_SEED) \
		--output $(VECTOR_FILE)

native16-vectors:
	$(PYTHON) tb/gen_random_vectors.py \
		--array-n 16 \
		--tiles-per-mode 1 \
		--modes int16 \
		--seed $(VECTOR_SEED) \
		--output /tmp/dip_random_vectors_n16.txt

gemm-test: random-vectors
	mkdir -p $(OBJ_ROOT)/gemm
	$(VERILATOR) $(VFLAGS) \
		--top-module tb_dip_gemm_core \
		--Mdir $(OBJ_ROOT)/gemm \
		$(RTL_SRCS) tb/tb_dip_gemm_core.sv
	$(OBJ_ROOT)/gemm/Vtb_dip_gemm_core \
		+VECTOR_FILE=$(VECTOR_FILE)

native16-test: native16-vectors
	mkdir -p $(OBJ_ROOT)/gemm_n16
	$(VERILATOR) $(VFLAGS) \
		--top-module tb_dip_gemm_core \
		--Mdir $(OBJ_ROOT)/gemm_n16 \
		-GARRAY_N=16 \
		$(RTL_SRCS) tb/tb_dip_gemm_core.sv
	$(OBJ_ROOT)/gemm_n16/Vtb_dip_gemm_core \
		+VECTOR_FILE=/tmp/dip_random_vectors_n16.txt

int8-test:
	mkdir -p $(OBJ_ROOT)/int8
	$(VERILATOR) $(VFLAGS) \
		--top-module tb_dip_gemm_int8 \
		--Mdir $(OBJ_ROOT)/int8 \
		$(RTL_SRCS) tb/tb_dip_gemm_int8.sv
	$(OBJ_ROOT)/int8/Vtb_dip_gemm_int8

n1-test:
	mkdir -p $(OBJ_ROOT)/n1
	$(VERILATOR) $(VFLAGS) \
		--top-module tb_dip_gemm_n1 \
		--Mdir $(OBJ_ROOT)/n1 \
		$(RTL_SRCS) tb/tb_dip_gemm_n1.sv
	$(OBJ_ROOT)/n1/Vtb_dip_gemm_n1

utilization-test:
	mkdir -p $(OBJ_ROOT)/utilization
	$(VERILATOR) $(VFLAGS) \
		--top-module tb_dip_systolic_utilization \
		-GSTREAM_ROWS=$(STREAM_ROWS) \
		--Mdir $(OBJ_ROOT)/utilization \
		dip_base_add4.sv dip_pe.sv dip_systolic_array.sv \
		tb/tb_dip_systolic_utilization.sv
	$(OBJ_ROOT)/utilization/Vtb_dip_systolic_utilization

lint:
	$(VERILATOR) --lint-only --sv --timing --assert \
		-Wall --timescale 1ns/1ps \
		--top-module dip_gemm_core \
		$(RTL_SRCS)

clean:
	rm -rf $(OBJ_ROOT)
