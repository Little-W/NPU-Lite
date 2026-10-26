VERILATOR ?= verilator
PROJECT_ROOT := $(abspath ../..)
OBJ_ROOT ?= $(PROJECT_ROOT)/.work/common_verilator

.PHONY: test fifo lookup-table lookup-table-sync round-shift lint
test: fifo lookup-table lookup-table-sync round-shift

fifo:
	mkdir -p $(OBJ_ROOT)/fifo
	$(VERILATOR) --binary --timing -Wall --timescale 1ns/1ps \
		--top-module tb_npu_sync_fifo --Mdir $(OBJ_ROOT)/fifo \
		npu_sync_sdp_ram.sv npu_sync_fifo.sv \
		tb/npu_fifo_test_case.sv tb/tb_npu_sync_fifo.sv
	$(OBJ_ROOT)/fifo/Vtb_npu_sync_fifo

lint:
	$(VERILATOR) --lint-only -Wall --timescale 1ns/1ps --top-module npu_byte_lookup_table \
		npu_byte_lookup_table.sv
	$(VERILATOR) --lint-only -Wall --timescale 1ns/1ps --top-module npu_byte_lookup_table \
		-GREAD_PORTS=1 npu_byte_lookup_table.sv
	$(VERILATOR) --lint-only -Wall --top-module npu_sync_fifo \
		npu_sync_sdp_ram.sv npu_sync_fifo.sv
	$(VERILATOR) --lint-only -Wall --top-module npu_sync_fifo -GDEPTH=5 \
		npu_sync_sdp_ram.sv npu_sync_fifo.sv

lookup-table:
	mkdir -p $(OBJ_ROOT)/lookup-table
	$(VERILATOR) --binary --timing --assert -Wno-fatal --timescale 1ns/1ps \
		--top-module tb_npu_byte_lookup_table --Mdir $(OBJ_ROOT)/lookup-table \
		npu_byte_lookup_table.sv tb/tb_npu_byte_lookup_table.sv
	$(OBJ_ROOT)/lookup-table/Vtb_npu_byte_lookup_table

lookup-table-sync:
	mkdir -p $(OBJ_ROOT)/lookup-table-sync
	$(VERILATOR) --binary --timing --assert -Wno-fatal --timescale 1ns/1ps \
		--top-module tb_npu_byte_lookup_table_sync --Mdir $(OBJ_ROOT)/lookup-table-sync \
		npu_byte_lookup_table.sv tb/tb_npu_byte_lookup_table_sync.sv
	$(OBJ_ROOT)/lookup-table-sync/Vtb_npu_byte_lookup_table_sync

# 检查舍入辅助位与标量参考的数值一致性，包括全部 shift 编码。
round-shift:
	mkdir -p $(OBJ_ROOT)/round-shift
	$(VERILATOR) --binary --timing --assert -Wall --timescale 1ns/1ps \
		--top-module tb_npu_unsigned_round_shift --Mdir $(OBJ_ROOT)/round-shift \
		npu_unsigned_round_shift.sv tb/tb_npu_unsigned_round_shift.sv
	$(OBJ_ROOT)/round-shift/Vtb_npu_unsigned_round_shift

BUILD_JOBS ?= 2
test: ram-output-register
.PHONY: ram-output-register
ram-output-register:
	mkdir -p $(OBJ_ROOT)/ram-output-register
	$(VERILATOR) --binary --timing --assert -Wno-fatal --timescale 1ns/1ps \
		-O3 -CFLAGS -O3 --threads 2 -j $(BUILD_JOBS) --top-module tb_npu_sync_sdp_ram --Mdir $(OBJ_ROOT)/ram-output-register \
		npu_sync_sdp_ram.sv tb/tb_npu_sync_sdp_ram.sv
	$(OBJ_ROOT)/ram-output-register/Vtb_npu_sync_sdp_ram

.PHONY: reset-distribution
test: reset-distribution
reset-distribution:
	mkdir -p $(OBJ_ROOT)/reset-distribution
	$(VERILATOR) --binary --timing --assert -Wall --timescale 1ns/1ps \
		-O3 --threads 2 -j $(BUILD_JOBS) --top-module tb_npu_reset_distribution \
		--Mdir $(OBJ_ROOT)/reset-distribution \
		npu_reset_distribution.sv tb/tb_npu_reset_distribution.sv
	$(OBJ_ROOT)/reset-distribution/Vtb_npu_reset_distribution
