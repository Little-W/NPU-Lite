PROJECT_ROOT := $(abspath ../..)
OBJ_ROOT ?= $(PROJECT_ROOT)/.work/rtl_memory_width
VERILATOR ?= verilator
BUILD_JOBS ?= 2

.PHONY: native-width-test
native-width-test:
	@set -e; for width in 64 128 256; do \
		$(VERILATOR) --binary --timing --assert -Wno-fatal -O3 -CFLAGS -O3 \
			-j $(BUILD_JOBS) --threads 2 --top-module tb_npu_axi_mif_width \
			-GDATA_W=$$width --Mdir $(OBJ_ROOT)/mif_$$width \
			$(PROJECT_ROOT)/rtl/npu_rtl_pkg.sv \
			$(CURDIR)/npu_axi_mif_master.sv $(CURDIR)/tb_npu_axi_mif_width.sv; \
		$(OBJ_ROOT)/mif_$$width/Vtb_npu_axi_mif_width; \
	done
