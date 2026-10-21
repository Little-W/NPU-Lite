PROJECT_ROOT := $(abspath ../..)
OBJ_ROOT ?= $(PROJECT_ROOT)/.work/rtl_memory_width
VERILATOR ?= verilator
BUILD_JOBS ?= 2

.PHONY: native-width-test native-fetch-test
native-width-test:
	@set -e; for width in 64 128 256; do \
		$(VERILATOR) --binary --timing --assert -Wno-fatal -O3 -CFLAGS -O3 \
			-j $(BUILD_JOBS) --threads 2 --top-module tb_npu_axi_mif_width \
			-GDATA_W=$$width --Mdir $(OBJ_ROOT)/mif_$$width \
			$(PROJECT_ROOT)/rtl/npu_rtl_pkg.sv \
			$(CURDIR)/npu_axi_mif_master.sv $(CURDIR)/tb_npu_axi_mif_width.sv; \
		$(OBJ_ROOT)/mif_$$width/Vtb_npu_axi_mif_width; \
	done

native-fetch-test:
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
