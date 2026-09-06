PROJECT_ROOT := $(abspath ..)
VERILATOR ?= verilator
PYTHON ?= python3
CC ?= cc
PIPELINE_TARGET_CLK_MHZ ?= 100
VERILATOR_BUILD_JOBS ?= 12
VERILATOR_THREADS ?= 2
VERILATOR_CFLAGS ?= -O3 -march=native \
	-DNPU_SOC_VERILATOR_THREADS=$(VERILATOR_THREADS)
VERILATOR_LDFLAGS ?= -O3 -march=native

ALKAID_FILELIST := soc/rtl/filelists/alkaid_rtl.f
NPU_FILELIST := soc/rtl/filelists/npu_rtl.f
INTEGRATION_FILELIST := soc/rtl/filelists/integration_rtl.f
WRITE_ADAPTER_RTL := soc/rtl/integration/npu_soc_write_adapter.sv
WRITE_ADAPTER_TB := soc/sim/verilator/tb_npu_soc_write_adapter.sv
WRITE_ADAPTER_OBJ := $(PROJECT_ROOT)/.work/soc_write_adapter_obj_make
PDRAM_OBJ := $(PROJECT_ROOT)/.work/soc_pdram_obj_make
PDRAM_TB := soc/sim/verilator/tb_pdram_axi_controller.sv
SOC_SMOKE_OBJ := $(PROJECT_ROOT)/.work/soc_npu_smoke_obj
SOC_SMOKE_TB := soc/sim/verilator/tb_npu_rv64_soc.sv
SOC_SMOKE_CPP := soc/sim/verilator/tb_npu_rv64_soc.cpp
SOC_SMOKE_APP := soc/sw/apps/tiny_aot
SOC_LLM_OBJ := $(PROJECT_ROOT)/.work/soc_npu_llm_obj
SOC_LLM_TB := soc/sim/verilator/tb_npu_rv64_soc_llm.sv
SOC_LLM_CPP := soc/sim/verilator/tb_npu_rv64_soc_llm.cpp
SOC_LLM_APP := soc/sw/apps/qwen3_checkpoint
SOC_CHAT_OBJ := $(PROJECT_ROOT)/.work/soc_npu_chat_obj
SOC_CHAT_TB := soc/sim/verilator/tb_npu_rv64_soc_chat.sv
SOC_CHAT_CPP := soc/sim/verilator/tb_npu_rv64_soc_chat.cpp
SOC_CHAT_APP := soc/sw/apps/qwen3_chat
NPU_SOC_QWEN_PACKAGE ?= $(PROJECT_ROOT)/.work/qwen3_static_complex/qwen3_mixed_group32_complex.npu

LINT_COMMON := --lint-only --sv --timing -Wall -Wno-fatal \
	-Wno-DECLFILENAME -Wno-TIMESCALEMOD -Wno-UNUSEDSIGNAL \
	-Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY --error-limit 50
ALKAID_DEFINES := -DXLEN=64 -DALKAID_RV64=1

.PHONY: all check manifest-check filelist-check npu-source-guard \
	lint lint-alkaid lint-integration lint-write-adapter sim-write-adapter \
	sim-pdram npu-header-check smoke-software lint-smoke sim-smoke \
	llm-software lint-llm sim-llm-package chat-software lint-chat \
	sim-chat-build sim-chat

all: check

check: manifest-check filelist-check npu-source-guard lint-write-adapter \
	sim-write-adapter sim-pdram npu-header-check lint-alkaid lint-integration

manifest-check:
	cd $(PROJECT_ROOT) && sha256sum --check soc/SOURCE_SHA256SUMS

filelist-check:
	cd $(PROJECT_ROOT) && $(PYTHON) soc/tools/check_filelists.py \
		--root $(PROJECT_ROOT) \
		$(ALKAID_FILELIST) $(NPU_FILELIST) $(INTEGRATION_FILELIST)

npu-source-guard:
	@test ! -d rtl/npu
	@test "$$(find rtl -type f \( -name 'npu_*.sv' -o -name 'npu_*.v' \) \
		! -path 'rtl/integration/npu_rv64_soc_top.sv' \
		! -path 'rtl/integration/npu_soc_write_adapter.sv' \
		! -path 'rtl/alkaid/fabric/npu_axi_master_boundary.sv' | wc -l)" -eq 0
	@grep -q '^rtl/top/npu_single_core_top.sv$$' \
		$(PROJECT_ROOT)/$(NPU_FILELIST)

lint: lint-integration

lint-write-adapter:
	cd $(PROJECT_ROOT) && $(VERILATOR) --lint-only --sv --timing -Wall \
		--top-module npu_soc_write_adapter $(WRITE_ADAPTER_RTL)

sim-write-adapter:
	@mkdir -p $(WRITE_ADAPTER_OBJ)
	cd $(PROJECT_ROOT) && $(VERILATOR) --binary --sv --timing -Wall -j 1 \
		--top-module tb_npu_soc_write_adapter \
		--Mdir $(WRITE_ADAPTER_OBJ) \
		$(WRITE_ADAPTER_RTL) $(WRITE_ADAPTER_TB)
	$(WRITE_ADAPTER_OBJ)/Vtb_npu_soc_write_adapter

sim-pdram:
	@mkdir -p $(PDRAM_OBJ)
	cd $(PROJECT_ROOT) && $(VERILATOR) --binary --sv --timing -Wall -j 1 \
		-Wno-fatal -Wno-DECLFILENAME -Wno-PINCONNECTEMPTY \
		-Wno-UNUSEDSIGNAL \
		-Isoc/rtl/alkaid/cpu --top-module tb_pdram_axi_controller \
		--Mdir $(PDRAM_OBJ) \
		soc/rtl/alkaid/memory/pdram_axi_controller.sv \
		soc/rtl/alkaid/memory/gnrl_ram_pseudo_dual.sv \
		soc/rtl/alkaid/memory/gnrl_ram_pseudo_dual_axi.sv $(PDRAM_TB)
	$(PDRAM_OBJ)/Vtb_pdram_axi_controller

npu-header-check:
	cd $(PROJECT_ROOT) && $(CC) -std=c11 -Wall -Wextra -Werror \
		-I soc/sw/bsp/include -include npu_soc.h \
		-fsyntax-only -x c /dev/null

smoke-software:
	$(MAKE) -C $(PROJECT_ROOT)/$(SOC_SMOKE_APP) all

lint-smoke: smoke-software
	cd $(PROJECT_ROOT) && $(VERILATOR) $(LINT_COMMON) $(ALKAID_DEFINES) \
		--top-module tb_npu_rv64_soc -f $(INTEGRATION_FILELIST) \
		$(SOC_SMOKE_TB)

sim-smoke: smoke-software
	@mkdir -p $(SOC_SMOKE_OBJ)
	cd $(PROJECT_ROOT) && $(VERILATOR) --cc --exe --build --sv --timing \
		-Wall -Wno-fatal -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		-Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
		--error-limit 50 $(ALKAID_DEFINES) \
		-j $(VERILATOR_BUILD_JOBS) --threads $(VERILATOR_THREADS) \
		--top-module tb_npu_rv64_soc --Mdir $(SOC_SMOKE_OBJ) \
		-f $(INTEGRATION_FILELIST) $(SOC_SMOKE_TB) $(SOC_SMOKE_CPP) \
		-CFLAGS "$(VERILATOR_CFLAGS)" -LDFLAGS "$(VERILATOR_LDFLAGS)"
	cd $(PROJECT_ROOT) && $(SOC_SMOKE_OBJ)/Vtb_npu_rv64_soc

llm-software:
	$(MAKE) -C $(PROJECT_ROOT)/$(SOC_LLM_APP) all

lint-llm: llm-software
	cd $(PROJECT_ROOT) && $(VERILATOR) $(LINT_COMMON) $(ALKAID_DEFINES) \
		-DNPU_SOC_DDR_DPI --top-module tb_npu_rv64_soc_llm \
		-f $(INTEGRATION_FILELIST) $(SOC_LLM_TB)

sim-llm-package: llm-software
	@test -f "$(NPU_SOC_QWEN_PACKAGE)"
	@mkdir -p $(SOC_LLM_OBJ)
	cd $(PROJECT_ROOT) && $(VERILATOR) --cc --exe --build --sv --timing \
		-Wall -Wno-fatal -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		-Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
		--error-limit 50 $(ALKAID_DEFINES) -DNPU_SOC_DDR_DPI \
		-j $(VERILATOR_BUILD_JOBS) --threads $(VERILATOR_THREADS) \
		--top-module tb_npu_rv64_soc_llm --Mdir $(SOC_LLM_OBJ) \
		-f $(INTEGRATION_FILELIST) $(SOC_LLM_TB) $(SOC_LLM_CPP) \
		-CFLAGS "$(VERILATOR_CFLAGS)" -LDFLAGS "$(VERILATOR_LDFLAGS)"
	cd $(PROJECT_ROOT) && NPU_SOC_QWEN_PACKAGE="$(NPU_SOC_QWEN_PACKAGE)" \
		$(SOC_LLM_OBJ)/Vtb_npu_rv64_soc_llm

chat-software:
	$(MAKE) -C $(PROJECT_ROOT)/$(SOC_CHAT_APP) all

lint-chat: chat-software
	cd $(PROJECT_ROOT) && $(VERILATOR) $(LINT_COMMON) $(ALKAID_DEFINES) \
		-DNPU_SOC_DDR_DPI --top-module tb_npu_rv64_soc_chat \
		-f $(INTEGRATION_FILELIST) $(SOC_CHAT_TB)

sim-chat-build: chat-software
	@test -f "$(NPU_SOC_QWEN_PACKAGE)"
	@mkdir -p $(SOC_CHAT_OBJ)
	cd $(PROJECT_ROOT) && $(VERILATOR) --cc --exe --build --sv --timing \
		-Wall -Wno-fatal -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		-Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
		--error-limit 50 $(ALKAID_DEFINES) -DNPU_SOC_DDR_DPI \
		-j $(VERILATOR_BUILD_JOBS) --threads $(VERILATOR_THREADS) \
		--top-module tb_npu_rv64_soc_chat --Mdir $(SOC_CHAT_OBJ) \
		-f $(INTEGRATION_FILELIST) $(SOC_CHAT_TB) $(SOC_CHAT_CPP) \
		-CFLAGS "$(VERILATOR_CFLAGS)" -LDFLAGS "$(VERILATOR_LDFLAGS)"

sim-chat: sim-chat-build
	cd $(PROJECT_ROOT) && NPU_SOC_QWEN_PACKAGE="$(NPU_SOC_QWEN_PACKAGE)" \
		$(SOC_CHAT_OBJ)/Vtb_npu_rv64_soc_chat

lint-alkaid:
	cd $(PROJECT_ROOT) && $(VERILATOR) $(LINT_COMMON) $(ALKAID_DEFINES) \
		--top-module alkaid_soc_top -f $(ALKAID_FILELIST)

lint-integration:
	cd $(PROJECT_ROOT) && $(VERILATOR) $(LINT_COMMON) $(ALKAID_DEFINES) \
		--top-module npu_rv64_soc_top -f $(INTEGRATION_FILELIST)
