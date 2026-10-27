PROJECT_ROOT := $(abspath ../..)
OBJ_ROOT ?= $(PROJECT_ROOT)/.work/rtl_memory_width
VERILATOR ?= verilator
BUILD_JOBS ?= 2
SIM_CXX ?= clang++
SIM_COMPILER ?= clang
L1_READ_DATA_W ?= 4096
L1_READ_BANKS ?= 64

.PHONY: l1-panel-write-progress-test
l1-panel-write-progress-test:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) --binary --timing --assert -Wno-fatal -O3 -CFLAGS -O3 \
		-j $(BUILD_JOBS) --threads 2 --top-module tb_l1_panel_write_progress \
		--Mdir $(OBJ_ROOT)/l1-panel-write-progress \
		$(PROJECT_ROOT)/rtl/npu_rtl_pkg.sv $(PROJECT_ROOT)/rtl/common/npu_sync_fifo.sv \
		$(PROJECT_ROOT)/rtl/common/npu_sync_sdp_ram.sv $(CURDIR)/npu_l1_bank_read_port.sv $(CURDIR)/npu_l1_bank_arbiter.sv $(CURDIR)/npu_l1buf.sv \
		$(CURDIR)/tb_l1_panel_write_progress.sv
	$(OBJ_ROOT)/l1-panel-write-progress/Vtb_l1_panel_write_progress

# 与实际1R1W bank联测；并发写入、窄读竞争、反压及持续宽读返回。
.PHONY: l1-bandwidth-test l1-panel-wide-test
l1-bandwidth-test:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) --binary --compiler $(SIM_COMPILER) --timing --assert -Wno-fatal \
		-O3 -CFLAGS -O3 -j $(BUILD_JOBS) --threads 2 --output-split 12000 \
		--top-module tb_l1_wide_bandwidth -GDATA_W=$(L1_READ_DATA_W) -GBANKS=$(L1_READ_BANKS) \
		--Mdir $(OBJ_ROOT)/l1-bandwidth \
		$(PROJECT_ROOT)/rtl/npu_rtl_pkg.sv $(PROJECT_ROOT)/rtl/common/npu_sync_fifo.sv \
		$(PROJECT_ROOT)/rtl/common/npu_sync_sdp_ram.sv $(CURDIR)/npu_l1_bank_read_port.sv $(CURDIR)/npu_l1_bank_arbiter.sv $(CURDIR)/npu_l1buf.sv \
		$(PROJECT_ROOT)/rtl/top/interconnect/npu_l1_wide_port.sv $(CURDIR)/tb_l1_wide_bandwidth.sv
	$(OBJ_ROOT)/l1-bandwidth/Vtb_l1_wide_bandwidth

# 原生宽口错误、mask、回绕、信用耗尽与响应次序。
.PHONY: l1-native-order-test
l1-native-order-test:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) --binary --timing --assert -Wno-fatal -O3 -CFLAGS -O3 \
		-j $(BUILD_JOBS) --threads 2 --top-module tb_l1_native_read_order \
		--Mdir $(OBJ_ROOT)/l1-native-order \
		$(PROJECT_ROOT)/rtl/npu_rtl_pkg.sv $(PROJECT_ROOT)/rtl/common/npu_sync_fifo.sv \
		$(CURDIR)/npu_l1_bank_read_port.sv $(CURDIR)/npu_l1_bank_arbiter.sv $(CURDIR)/npu_l1buf.sv $(CURDIR)/tb_l1_native_read_order.sv
	$(OBJ_ROOT)/l1-native-order/Vtb_l1_native_read_order

l1-panel-wide-test:
	mkdir -p $(OBJ_ROOT)
	@set -e; for banks in 4 8 16 32 64; do \
		$(VERILATOR) --binary --timing --assert -Wno-fatal -O3 -CFLAGS -O3 \
			-j $(BUILD_JOBS) --threads 2 --top-module tb_l1_panel_address -GBANKS=$$banks \
			--Mdir $(OBJ_ROOT)/l1-panel-$$banks \
			$(PROJECT_ROOT)/rtl/npu_rtl_pkg.sv $(PROJECT_ROOT)/rtl/common/npu_sync_fifo.sv \
			$(PROJECT_ROOT)/rtl/common/npu_sync_sdp_ram.sv $(CURDIR)/npu_l1_bank_arbiter.sv $(CURDIR)/npu_l1buf.sv $(CURDIR)/tb_l1_panel_address.sv; \
		$(OBJ_ROOT)/l1-panel-$$banks/Vtb_l1_panel_address; \
	done
DMA_WIDTH_SRCS := $(PROJECT_ROOT)/rtl/npu_rtl_pkg.sv \
	$(PROJECT_ROOT)/rtl/common/npu_sync_sdp_ram.sv $(PROJECT_ROOT)/rtl/common/npu_sync_fifo.sv \
	$(PROJECT_ROOT)/rtl/common/npu_axi_pair_arbiter.sv \
	$(PROJECT_ROOT)/rtl/memory/npu_l1_bank_arbiter.sv $(PROJECT_ROOT)/rtl/memory/npu_l1buf.sv $(PROJECT_ROOT)/rtl/memory/npu_axi_mif_master.sv \
	$(PROJECT_ROOT)/rtl/top/interconnect/npu_l1_wide_port.sv \
	$(PROJECT_ROOT)/rtl/engines/dma/streams/npu_dma_burst_copy.sv \
	$(PROJECT_ROOT)/soc/rtl/alkaid/memory/ddr_sim_axi_controller.sv \
	$(PROJECT_ROOT)/soc/rtl/third_party/verilog_axi/axi_adapter.v \
	$(PROJECT_ROOT)/soc/rtl/third_party/verilog_axi/axi_adapter_rd.v \
	$(PROJECT_ROOT)/soc/rtl/third_party/verilog_axi/axi_adapter_wr.v \
	$(PROJECT_ROOT)/soc/rtl/alkaid/fabric/alkaid_axi_width_adapter.sv \
	$(PROJECT_ROOT)/soc/rtl/alkaid/fabric/alkaid_ddr_wide_fabric.sv \
	$(PROJECT_ROOT)/rtl/engines/tb/npu_wide_ddr_test_target.sv \
	$(PROJECT_ROOT)/rtl/engines/tb/tb_npu_dma_burst_copy.sv
DMA_WIDTH_FLAGS := --binary --compiler $(SIM_COMPILER) --timing --assert -Wno-fatal \
	-O3 -CFLAGS "-O3 -std=c++20" -j $(BUILD_JOBS) --threads 2 \
	--output-split 12000 --output-split-cfuncs 500 \
	-MAKEFLAGS "CXX=$(SIM_CXX) LINK=$(SIM_CXX)" --top-module tb_npu_dma_burst_copy

.PHONY: native-width-test native-fetch-test
native-width-test:
	mkdir -p $(OBJ_ROOT)
	@set -e; for width in 64 128 256; do \
		$(VERILATOR) --binary --timing --assert -Wno-fatal -O3 -CFLAGS -O3 \
			-j $(BUILD_JOBS) --threads 2 --top-module tb_npu_axi_mif_width \
			-GDATA_W=$$width --Mdir $(OBJ_ROOT)/mif_$$width \
			$(PROJECT_ROOT)/rtl/npu_rtl_pkg.sv \
			$(CURDIR)/npu_axi_mif_master.sv $(CURDIR)/tb_npu_axi_mif_width.sv; \
		$(OBJ_ROOT)/mif_$$width/Vtb_npu_axi_mif_width; \
	done

.PHONY: native-dma-test native-dma-dpi-test native-ddr-fabric-test
.PHONY: native-dma-decode-test
native-dma-decode-test:
	mkdir -p $(OBJ_ROOT)
	@set -e; for width in 64 128 256; do \
		$(VERILATOR) --binary --compiler $(SIM_COMPILER) --timing --assert -Wno-fatal \
			-O3 -CFLAGS "-O3 -std=c++20" -j $(BUILD_JOBS) --threads 2 \
			-MAKEFLAGS "CXX=$(SIM_CXX) LINK=$(SIM_CXX)" \
			--top-module tb_npu_dma_wide_decode -GDATA_W=$$width \
			--Mdir $(OBJ_ROOT)/decode_$$width \
			$(PROJECT_ROOT)/rtl/engines/npu_engine_pkg.sv \
			$(PROJECT_ROOT)/rtl/engines/dma/descriptor/npu_dma_wide_decode.sv \
			$(PROJECT_ROOT)/rtl/engines/tb/reference/npu_dma_wide_decode_reference.sv \
			$(PROJECT_ROOT)/rtl/engines/tb/tb_npu_dma_wide_decode.sv; \
		$(OBJ_ROOT)/decode_$$width/Vtb_npu_dma_wide_decode; \
	done

native-dma-test:
	mkdir -p $(OBJ_ROOT)
	@set -e; for width in 64 128 256; do \
		$(VERILATOR) $(DMA_WIDTH_FLAGS) -GDATA_W=$$width \
			--Mdir $(OBJ_ROOT)/dma_$$width $(DMA_WIDTH_SRCS); \
		$(OBJ_ROOT)/dma_$$width/Vtb_npu_dma_burst_copy; \
	done

native-ddr-fabric-test:
	mkdir -p $(OBJ_ROOT)
	@set -e; for width in 64 128 256; do \
		$(VERILATOR) $(DMA_WIDTH_FLAGS) -GDATA_W=$$width -GUSE_SYSTEM_FABRIC=1 \
			--Mdir $(OBJ_ROOT)/fabric_$$width $(DMA_WIDTH_SRCS); \
		$(OBJ_ROOT)/fabric_$$width/Vtb_npu_dma_burst_copy; \
	done

native-dma-dpi-test:
	mkdir -p $(OBJ_ROOT)
	$(VERILATOR) $(DMA_WIDTH_FLAGS) -GDATA_W=256 -DNPU_SOC_DDR_DPI \
		--Mdir $(OBJ_ROOT)/dma_dpi256 $(DMA_WIDTH_SRCS) \
		$(PROJECT_ROOT)/rtl/engines/tb/npu_ddr_width_test_dpi.cpp
	$(OBJ_ROOT)/dma_dpi256/Vtb_npu_dma_burst_copy

native-fetch-test:
	mkdir -p $(OBJ_ROOT)
	@set -e; for width in 64 128 256; do \
		$(VERILATOR) --binary --timing --assert -Wno-fatal -O3 -CFLAGS -O3 \
			-j $(BUILD_JOBS) --threads 2 --top-module tb_program_sequencer \
			-GMIF_DATA_W=$$width --Mdir $(OBJ_ROOT)/fetch_$$width \
			$(PROJECT_ROOT)/rtl/npu_rtl_pkg.sv $(PROJECT_ROOT)/rtl/common/npu_sync_sdp_ram.sv \
			$(PROJECT_ROOT)/rtl/control/frontend/npu_program_sequencer_pkg.sv \
			$(PROJECT_ROOT)/rtl/control/frontend/npu_program_command_store.sv \
			$(PROJECT_ROOT)/rtl/control/frontend/npu_program_sequencer.sv \
			$(PROJECT_ROOT)/rtl/control/tb/frontend/tb_program_sequencer.sv; \
		$(OBJ_ROOT)/fetch_$$width/Vtb_program_sequencer; \
	done

.PHONY: native-dma-dispatch-test
native-dma-dispatch-test:
	mkdir -p $(OBJ_ROOT)
	@set -e; for width in 64 128 256; do \
		cd $(PROJECT_ROOT) && $(VERILATOR) $(filter-out --top-module tb_npu_dma_burst_copy,$(DMA_WIDTH_FLAGS)) \
			--top-module tb_npu_dma_dispatch -GDATA_W=$$width -GUSE_SYSTEM_FABRIC=1 \
			--Mdir $(OBJ_ROOT)/dispatch_$$width \
			-f $(PROJECT_ROOT)/soc/rtl/filelists/integration_rtl.f \
			$(PROJECT_ROOT)/rtl/engines/tb/npu_wide_ddr_test_target.sv \
			$(PROJECT_ROOT)/rtl/engines/tb/tb_npu_dma_dispatch.sv; \
		$(OBJ_ROOT)/dispatch_$$width/Vtb_npu_dma_dispatch; \
	done

.PHONY: native-ddr-cross-width-test
native-ddr-cross-width-test:
	mkdir -p $(OBJ_ROOT)
	@set -e; for system in 64 128 256; do for width in 64 128 256; do \
		$(VERILATOR) $(DMA_WIDTH_FLAGS) -GDATA_W=$$width -GUSE_SYSTEM_FABRIC=1 \
			-GSYSTEM_DATA_W=$$system --Mdir $(OBJ_ROOT)/cross_$${width}_$${system} $(DMA_WIDTH_SRCS); \
		$(OBJ_ROOT)/cross_$${width}_$${system}/Vtb_npu_dma_burst_copy; \
	done; done
