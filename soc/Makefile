PROJECT_ROOT := $(abspath ..)
VERILATOR ?= verilator
PYTHON ?= python3
CC ?= cc
PIPELINE_TARGET_CLK_MHZ ?= 200
NPU_AXI_DATA_WIDTH ?= 256
SYSTEM_AXI_DATA_WIDTH ?= 256
SOC_AXI_BUILD_TAG := npu$(NPU_AXI_DATA_WIDTH)_sys$(SYSTEM_AXI_DATA_WIDTH)
NPU_MATRIX_PHYSICAL_PE_COUNT ?= 128
NPU_COMPLEX_ONLINE_LANES ?= 8
SOC_CHAT_COMPUTE_BUILD_TAG := $(SOC_AXI_BUILD_TAG)_pe$(NPU_MATRIX_PHYSICAL_PE_COUNT)_pv$(NPU_COMPLEX_ONLINE_LANES)
SOC_CHAT_COMPUTE_TOP_PARAMS := -GNPU_MATRIX_PHYSICAL_PE_COUNT=$(NPU_MATRIX_PHYSICAL_PE_COUNT) \
	-GNPU_COMPLEX_ONLINE_LANES=$(NPU_COMPLEX_ONLINE_LANES)
SOC_AXI_TOP_PARAMS := -GNPU_AXI_DATA_WIDTH=$(NPU_AXI_DATA_WIDTH) \
	-GSYSTEM_AXI_DATA_WIDTH=$(SYSTEM_AXI_DATA_WIDTH)
VERILATOR_BUILD_JOBS ?= 32
VERILATOR_THREADS ?= 2
# Optional Verilator top-module parameter overrides for controlled SoC
# performance experiments, e.g. -GNPU_MIF_READ_OUTSTANDING=16.  Empty by
# default so the functional build retains its frozen eight-burst contract.
SOC_CHAT_TOP_PARAMS ?=
VERILATOR_OPT_FLAGS ?= -O3 --output-split 20000 \
	--output-split-cfuncs 10000
VERILATOR_ARCH_FLAGS ?= -march=native -mtune=native
VERILATOR_CFLAGS ?= -O3 $(VERILATOR_ARCH_FLAGS) -flto=auto \
	-fuse-linker-plugin -DNDEBUG \
	-DNPU_SOC_VERILATOR_THREADS=$(VERILATOR_THREADS) \
	-DNPU_SOC_SIM_CLOCK_HZ=$(PIPELINE_TARGET_CLK_MHZ)000000ULL
VERILATOR_LDFLAGS ?= -O3 $(VERILATOR_ARCH_FLAGS) -flto=auto \
	-fuse-linker-plugin
VERILATOR_MAKE_FLAGS ?= OPT_FAST=-O3 OPT_GLOBAL=-O3
VCS ?= vcs
VCS_BUILD_JOBS ?= 32
VCS_FGP_CORES ?= 3
VCS_OPT_FLAGS ?= -O4 +rad -mcg
VCS_ARCH_FLAGS ?= -march=native -mtune=native
VCS_CFLAGS ?= -std=c++17 -O3 $(VCS_ARCH_FLAGS) \
	-flto=auto -fuse-linker-plugin -DNDEBUG
VCS_LDFLAGS ?= -O3 -flto=auto -fuse-linker-plugin -pthread
VCS_LXC_CONTAINER ?= almalinux8
VCS_LXC_USER ?= yusen
VCS_SOC_MAX_CYCLES ?= 1000000000000
VCS_SOC_PROGRESS_CYCLES ?= 1000000

ALKAID_FILELIST := soc/rtl/filelists/alkaid_rtl.f
NPU_FILELIST := soc/rtl/filelists/npu_rtl.f
INTEGRATION_FILELIST := soc/rtl/filelists/integration_rtl.f
WRITE_ADAPTER_RTL := soc/rtl/integration/npu_soc_write_adapter.sv
WRITE_ADAPTER_TB := soc/sim/verilator/tb_npu_soc_write_adapter.sv
WRITE_ADAPTER_OBJ := $(PROJECT_ROOT)/.work/soc_write_adapter_obj_make
SOC_DMA_OBJ := $(PROJECT_ROOT)/.work/soc_dma_obj_make
SOC_DMA_RTL := soc/rtl/alkaid/memory/soc_dma_burst_buffer.sv \
	soc/rtl/alkaid/perip/apb_soc_dma.sv
SOC_DMA_TB := soc/sim/verilator/tb_apb_soc_dma.sv
PDRAM_OBJ := $(PROJECT_ROOT)/.work/soc_pdram_obj_make
PDRAM_TB := soc/sim/verilator/tb_pdram_axi_controller.sv
DDR_READ_QUEUE_OBJ := $(PROJECT_ROOT)/.work/soc_ddr_read_queue_obj_make
DDR_READ_QUEUE_TB := soc/sim/verilator/tb_ddr_sim_axi_read_queue.sv
SOC_SMOKE_DDR_SIM ?= 0
SOC_SMOKE_OBJ := $(PROJECT_ROOT)/.work/soc_npu_smoke_obj_$(SOC_AXI_BUILD_TAG)
SOC_SMOKE_TB := soc/sim/verilator/tb_npu_rv64_soc.sv
SOC_SMOKE_CPP := soc/sim/verilator/tb_npu_rv64_soc.cpp
SOC_SMOKE_APP := soc/sw/apps/tiny_aot
SOC_LLM_OBJ := $(PROJECT_ROOT)/.work/soc_npu_llm_obj_$(SOC_AXI_BUILD_TAG)
SOC_LLM_TB := soc/sim/verilator/tb_npu_rv64_soc_llm.sv
SOC_LLM_CPP := soc/sim/verilator/tb_npu_rv64_soc_llm.cpp
SOC_LLM_APP := soc/sw/apps/qwen3_checkpoint
SOC_CHAT_OBJ := $(PROJECT_ROOT)/.work/soc_npu_chat_obj_$(SOC_AXI_BUILD_TAG)
SOC_CHAT_PROFILE_OBJ := $(PROJECT_ROOT)/.work/soc_npu_chat_profile_obj_$(SOC_AXI_BUILD_TAG)
SOC_CHAT_TB := soc/sim/verilator/tb_npu_rv64_soc_chat.sv
SOC_CHAT_CPP := soc/sim/verilator/tb_npu_rv64_soc_chat.cpp
SOC_CHAT_APP := soc/sw/apps/qwen3_chat
SOC_QWEN25_STAGED_OBJ := $(PROJECT_ROOT)/.work/soc_qwen25_staged_obj_$(SOC_AXI_BUILD_TAG)
SOC_QWEN25_STAGED_APP := soc/sw/apps/qwen25_staged_token
NPU_SOC_QWEN25_PACKAGE ?= $(PROJECT_ROOT)/.work/qwen2_5_0_5b_int4/qwen25_soc_staged_token_v7.bin
QWEN25_STAGED_MAX_CYCLES ?= 50000000
QWEN25_STAGED_PROGRESS_CYCLES ?= 1000000
SOC_QWEN25_MQR4_OBJ := $(PROJECT_ROOT)/.work/soc_qwen25_mqr4_obj_$(SOC_CHAT_COMPUTE_BUILD_TAG)
SOC_QWEN25_MQR4_APP := soc/sw/apps/qwen25_mqr4_smoke
SOC_QWEN25_MQR4_APP_BUILD ?= $(PROJECT_ROOT)/$(SOC_QWEN25_MQR4_APP)/build
SOC_QWEN25_MQR4_IMAGE_PARAMS := \
	-GMATRIX_ITCM_FILE=\"$(SOC_QWEN25_MQR4_APP_BUILD)/qwen25_mqr4_smoke_itcm.mem\" \
	-GMATRIX_DTCM_FILE=\"$(SOC_QWEN25_MQR4_APP_BUILD)/qwen25_mqr4_smoke_dtcm.mem\"
QWEN25_MQR4_FIXTURE_DIR := $(PROJECT_ROOT)/.work/qwen25_mqr4_soc_fixture
NPU_SOC_QWEN25_MQR4_PACKAGE ?= $(QWEN25_MQR4_FIXTURE_DIR)/linear.q25m4s1
QWEN25_MQR4_MAX_CYCLES ?= 20000000
QWEN25_MQR4_PROGRESS_CYCLES ?= 1000000
PREFILL_LINEAR_ROOT ?= $(PROJECT_ROOT)/.work/soc_prefill_linear
SOC_QWEN25_FULL_OBJ := $(PROJECT_ROOT)/.work/soc_qwen25_full_obj_$(SOC_AXI_BUILD_TAG)
SOC_QWEN25_NUMERIC_OBJ := $(PROJECT_ROOT)/.work/soc_qwen25_numeric_obj_$(SOC_AXI_BUILD_TAG)
SOC_QWEN25_INTERACTIVE_OBJ := $(PROJECT_ROOT)/.work/soc_qwen25_interactive_obj_$(SOC_CHAT_COMPUTE_BUILD_TAG)
SOC_QWEN25_FULL_APP := soc/sw/apps/qwen25_static_full
SOC_QWEN25_INTERACTIVE_APP_BUILD := \
	$(PROJECT_ROOT)/soc/sw/apps/qwen25_static_full/build_interactive
NPU_SOC_QWEN25_FULL_PACKAGE ?= $(PROJECT_ROOT)/.work/qwen2_5_0_5b_int4/qwen25_static_full_three_turn.bin
NPU_SOC_QWEN25_INTERACTIVE_PACKAGE ?= $(NPU_SOC_QWEN25_FULL_PACKAGE)
NPU_SOC_QWEN25_FULL_MANIFEST ?= $(NPU_SOC_QWEN25_FULL_PACKAGE).json
QWEN25_FULL_ORACLE ?= $(PROJECT_ROOT)/compiler/tests/data/qwen25_awq_oracle_three_turn_long.json
QWEN25_FULL_ORACLE_SOURCE ?= $(PROJECT_ROOT)/.work/logs/qwen25_python_gpu_three_turn_1023_trace_20260910.log
QWEN25_FULL_MAX_CYCLES ?= 1000000000000
QWEN25_FULL_PROGRESS_CYCLES ?= 1000000
QWEN25_FULL_LOG ?= $(PROJECT_ROOT)/.work/logs/qwen25_soc_full_three_turn.log
QWEN25_FULL_REPORT ?= $(QWEN25_FULL_LOG).benchmark.json
QWEN25_32K_PACKAGE ?= $(NPU_SOC_QWEN25_FULL_PACKAGE)
QWEN25_32K_CONTEXT_TOKENS ?= 32768
QWEN25_32K_REPORT ?= $(PROJECT_ROOT)/.work/logs/qwen25_soc_32k_preflight.json
NPU_SOC_QWEN25_NUMERIC_PACKAGE ?= $(PROJECT_ROOT)/.work/qwen2_5_0_5b_int4/qwen25_static_numeric_position0.bin
QWEN25_NUMERIC_MAX_CYCLES ?= 150000000
QWEN25_NUMERIC_PROGRESS_CYCLES ?= 1000000
SOC_CHAT_VCS_DIR := $(PROJECT_ROOT)/.work/soc_npu_chat_vcs_$(SOC_AXI_BUILD_TAG)
SOC_CHAT_VCS_SIMV := $(SOC_CHAT_VCS_DIR)/simv
SOC_CHAT_VCS_FGP_DIR := $(PROJECT_ROOT)/.work/soc_npu_chat_vcs_fgp_$(SOC_AXI_BUILD_TAG)
SOC_CHAT_VCS_FGP_SIMV := $(SOC_CHAT_VCS_FGP_DIR)/simv
SOC_CHAT_VCS_TB := soc/sim/vcs/tb_npu_rv64_soc_chat_vcs.sv
SOC_CHAT_VCS_DPI := soc/sim/vcs/npu_soc_qwen_ddr_dpi.cpp
NPU_SOC_QWEN_PACKAGE ?= $(PROJECT_ROOT)/.work/qwen3_static_complex/qwen3_mixed_group32_complex.npu
SOC_LFM2_STATIC_OBJ := $(PROJECT_ROOT)/.work/soc_lfm2_static_decode_obj_$(SOC_AXI_BUILD_TAG)
SOC_LFM2_STATIC_TB := soc/sim/verilator/tb_npu_rv64_soc_lfm2_static.sv
SOC_LFM2_STATIC_CPP := soc/sim/verilator/tb_npu_rv64_soc_lfm2_static.cpp
SOC_LFM2_STATIC_APP := soc/sw/apps/lfm2_decode
LFM2_STATIC_DECODE_ROOT ?= $(PROJECT_ROOT)/.work/lfm2_static_decode_t17_20260909
LFM2_STATIC_DECODE_ARTIFACT ?= $(LFM2_STATIC_DECODE_ROOT)/lfm2.decode_t17.plan.json
LFM2_STATIC_DDR_LAYOUT ?= $(LFM2_STATIC_DECODE_ROOT)/lfm2.decode_t17.soc_ddr_layout.json
LFM2_STATIC_STREAMING_DIR ?= $(LFM2_STATIC_DECODE_ROOT)
LFM2_STATIC_DDR_MAP ?= $(LFM2_STATIC_DECODE_ROOT)/lfm2.decode_t17.soc_ddr_map.tsv
LFM2_STATIC_DDR_PACKAGE ?=
LFM2_STATIC_DDR_MANIFEST ?= $(LFM2_STATIC_DECODE_ROOT)/lfm2.decode_t17.ddr.manifest.json
LFM2_STATIC_DDR_MAP_TOOL := soc/tools/lfm2_static_decode_ddr_map.py
LFM2_STATIC_APP_BUILD_DIR ?= $(LFM2_STATIC_DECODE_ROOT)/soc_app_build_verify
LFM2_STATIC_APP_GENERATED_DIR ?= $(LFM2_STATIC_DECODE_ROOT)/soc_generated_verify
LFM2_STATIC_ITCM_IMAGE ?= $(LFM2_STATIC_APP_BUILD_DIR)/lfm2_decode_itcm.mem
LFM2_STATIC_DTCM_IMAGE ?= $(LFM2_STATIC_APP_BUILD_DIR)/lfm2_decode_dtcm.mem
LFM2_STATIC_VERILATOR_PARAMS := \
	-GITCM_INIT_FILE=\"$(LFM2_STATIC_ITCM_IMAGE)\" \
	-GDTCM_INIT_FILE=\"$(LFM2_STATIC_DTCM_IMAGE)\"
LFM2_STATIC_TELEMETRY_DEFINE := -DNPU_MIF_TELEMETRY
LFM2_STATIC_SMOKE_MAX_CYCLES ?= 5000000
LFM2_STATIC_SMOKE_PROGRESS_CYCLES ?= 500000
# Full-token RTL execution is intentionally opt-in.  The current CModel
# estimate is about 111 M cycles for the 112,020-command pipelined image;
# allow a margin for the independently timed SoC implementation while still
# making an accidental deadlock terminate with a diagnostic.
LFM2_STATIC_FULL_MAX_CYCLES ?= 200000000
LFM2_STATIC_FULL_PROGRESS_CYCLES ?= 1000000
ifneq ($(strip $(LFM2_STATIC_DDR_PACKAGE)),)
LFM2_STATIC_DDR_MAP_PACKAGE_ARG := --package "$(LFM2_STATIC_DDR_PACKAGE)"
else ifneq ($(strip $(wildcard $(LFM2_STATIC_DDR_MANIFEST))),)
LFM2_STATIC_DDR_MAP_PACKAGE_ARG := --image-manifest "$(LFM2_STATIC_DDR_MANIFEST)"
endif

LINT_COMMON := --lint-only --sv --timing -Wall -Wno-fatal \
	-Wno-DECLFILENAME -Wno-TIMESCALEMOD -Wno-UNUSEDSIGNAL \
	-Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY --error-limit 50
ALKAID_DEFINES := -DXLEN=64 -DALKAID_RV64=1

.PHONY: all check manifest-check filelist-check npu-source-guard \
	lint lint-alkaid lint-integration lint-write-adapter sim-write-adapter \
	sim-soc-dma sim-pdram sim-ddr-read-queue npu-header-check smoke-software lint-smoke sim-smoke \
	llm-software lint-llm sim-llm-package chat-software lint-chat \
	chat-profile-software lint-chat-profile sim-chat-profile-build \
	sim-chat-profile \
	qwen25-staged-software lint-qwen25-staged sim-qwen25-staged-build \
	sim-qwen25-staged \
	qwen25-mqr4-fixture qwen25-mqr4-package qwen25-mqr4-software lint-qwen25-mqr4 \
	sim-qwen25-mqr4-build sim-qwen25-mqr4 \
	qwen25-full-software qwen25-full-preflight lint-qwen25-full \
	qwen25-32k-check \
	sim-qwen25-full-build sim-qwen25-full qwen25-full-report \
	qwen25-interactive-software lint-qwen25-interactive \
	sim-qwen25-interactive-build sim-qwen25-interactive \
	sim-qwen25-numeric-build sim-qwen25-numeric \
	sim-chat-build sim-chat sim-chat-vcs-build sim-chat-vcs \
	sim-chat-vcs-fgp-build sim-chat-vcs-fgp \
	qwen-profile-tools-test \
	lfm2-static-smoke-software lfm2-static-smoke-ddr-map \
	lint-lfm2-static-smoke sim-lfm2-static-smoke-build \
	sim-lfm2-static-smoke sim-lfm2-static-full

all: check

check: manifest-check filelist-check npu-source-guard lint-write-adapter \
	sim-write-adapter sim-soc-dma sim-pdram sim-ddr-read-queue npu-header-check lint-alkaid \
	lint-integration qwen-profile-tools-test

qwen-profile-tools-test:
	cd $(PROJECT_ROOT) && $(PYTHON) -m unittest \
		soc.tools.test_analyze_qwen_profile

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
		$(VERILATOR_OPT_FLAGS) \
		--top-module tb_npu_soc_write_adapter \
		--Mdir $(WRITE_ADAPTER_OBJ) \
		$(WRITE_ADAPTER_RTL) $(WRITE_ADAPTER_TB) \
		-CFLAGS "$(VERILATOR_CFLAGS)" -LDFLAGS "$(VERILATOR_LDFLAGS)" \
		-MAKEFLAGS "$(VERILATOR_MAKE_FLAGS)"
	$(WRITE_ADAPTER_OBJ)/Vtb_npu_soc_write_adapter

sim-soc-dma:
	@mkdir -p $(SOC_DMA_OBJ)
	cd $(PROJECT_ROOT) && $(VERILATOR) --binary --sv --timing -Wall -j 1 \
		$(VERILATOR_OPT_FLAGS) -Wno-fatal -Wno-UNUSEDSIGNAL \
		-Wno-PROCASSINIT -Wno-SYNCASYNCNET \
		--top-module tb_apb_soc_dma --Mdir $(SOC_DMA_OBJ) \
		$(SOC_DMA_RTL) $(SOC_DMA_TB) \
		-CFLAGS "$(VERILATOR_CFLAGS)" -LDFLAGS "$(VERILATOR_LDFLAGS)" \
		-MAKEFLAGS "$(VERILATOR_MAKE_FLAGS)"
	$(SOC_DMA_OBJ)/Vtb_apb_soc_dma

sim-pdram:
	@mkdir -p $(PDRAM_OBJ)
	cd $(PROJECT_ROOT) && $(VERILATOR) --binary --sv --timing -Wall -j 1 \
		$(VERILATOR_OPT_FLAGS) \
		-Wno-fatal -Wno-DECLFILENAME -Wno-PINCONNECTEMPTY \
		-Wno-UNUSEDSIGNAL \
		-Isoc/rtl/alkaid/cpu --top-module tb_pdram_axi_controller \
		--Mdir $(PDRAM_OBJ) \
		soc/rtl/alkaid/memory/pdram_axi_controller.sv \
		soc/rtl/alkaid/memory/gnrl_ram_pseudo_dual.sv \
		soc/rtl/alkaid/memory/gnrl_ram_pseudo_dual_axi.sv $(PDRAM_TB) \
		-CFLAGS "$(VERILATOR_CFLAGS)" -LDFLAGS "$(VERILATOR_LDFLAGS)" \
		-MAKEFLAGS "$(VERILATOR_MAKE_FLAGS)"
	$(PDRAM_OBJ)/Vtb_pdram_axi_controller

sim-ddr-read-queue:
	@mkdir -p $(DDR_READ_QUEUE_OBJ)
	cd $(PROJECT_ROOT) && $(VERILATOR) --binary --sv --timing -Wall -j 1 \
		$(VERILATOR_OPT_FLAGS) -Wno-fatal -Wno-UNUSEDSIGNAL \
		-Wno-PINCONNECTEMPTY -Wno-PROCASSINIT -Wno-SYNCASYNCNET \
		--top-module tb_ddr_sim_axi_read_queue \
		--Mdir $(DDR_READ_QUEUE_OBJ) \
		soc/rtl/alkaid/memory/ddr_sim_axi_controller.sv \
		$(DDR_READ_QUEUE_TB) \
		-CFLAGS "$(VERILATOR_CFLAGS)" -LDFLAGS "$(VERILATOR_LDFLAGS)" \
		-MAKEFLAGS "$(VERILATOR_MAKE_FLAGS)"
	$(DDR_READ_QUEUE_OBJ)/Vtb_ddr_sim_axi_read_queue

npu-header-check:
	cd $(PROJECT_ROOT) && $(CC) -std=c11 -Wall -Wextra -Werror \
		-I soc/sw/bsp/include -include npu_soc.h \
		-fsyntax-only -x c /dev/null

smoke-software:
	$(MAKE) -C $(PROJECT_ROOT)/$(SOC_SMOKE_APP) all \
		SMOKE_DDR_WORKSPACE=$(SOC_SMOKE_DDR_SIM)

lint-smoke: smoke-software
	cd $(PROJECT_ROOT) && $(VERILATOR) $(LINT_COMMON) $(ALKAID_DEFINES) \
		--top-module tb_npu_rv64_soc $(SOC_AXI_TOP_PARAMS) -GENABLE_DDR_MODEL=$(SOC_SMOKE_DDR_SIM) -f $(INTEGRATION_FILELIST) \
		$(SOC_SMOKE_TB)

sim-smoke: smoke-software
	@mkdir -p $(SOC_SMOKE_OBJ)
	cd $(PROJECT_ROOT) && $(VERILATOR) --cc --exe --build --sv --timing \
		$(VERILATOR_OPT_FLAGS) \
		-Wall -Wno-fatal -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		-Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
		--error-limit 50 $(ALKAID_DEFINES) \
		-j $(VERILATOR_BUILD_JOBS) --threads $(VERILATOR_THREADS) \
		--top-module tb_npu_rv64_soc $(SOC_AXI_TOP_PARAMS) -GENABLE_DDR_MODEL=$(SOC_SMOKE_DDR_SIM) --Mdir $(SOC_SMOKE_OBJ) \
		-f $(INTEGRATION_FILELIST) $(SOC_SMOKE_TB) $(SOC_SMOKE_CPP) \
		-CFLAGS "$(VERILATOR_CFLAGS)" -LDFLAGS "$(VERILATOR_LDFLAGS)" \
		-MAKEFLAGS "$(VERILATOR_MAKE_FLAGS)"
	cd $(PROJECT_ROOT) && $(SOC_SMOKE_OBJ)/Vtb_npu_rv64_soc

.PHONY: sim-smoke-ddr
sim-smoke-ddr:
	$(MAKE) sim-smoke SOC_SMOKE_DDR_SIM=1 SOC_SMOKE_OBJ="$(SOC_SMOKE_OBJ)_ddr"

llm-software:
	$(MAKE) -C $(PROJECT_ROOT)/$(SOC_LLM_APP) all

lint-llm: llm-software
	cd $(PROJECT_ROOT) && $(VERILATOR) $(LINT_COMMON) $(ALKAID_DEFINES) \
		-DNPU_SOC_DDR_DPI --top-module tb_npu_rv64_soc_llm $(SOC_AXI_TOP_PARAMS) \
		-f $(INTEGRATION_FILELIST) $(SOC_LLM_TB)

sim-llm-package: llm-software
	@test -f "$(NPU_SOC_QWEN_PACKAGE)"
	@mkdir -p $(SOC_LLM_OBJ)
	cd $(PROJECT_ROOT) && $(VERILATOR) --cc --exe --build --sv --timing \
		$(VERILATOR_OPT_FLAGS) \
		-Wall -Wno-fatal -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		-Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
		--error-limit 50 $(ALKAID_DEFINES) -DNPU_SOC_DDR_DPI \
		-j $(VERILATOR_BUILD_JOBS) --threads $(VERILATOR_THREADS) \
		--top-module tb_npu_rv64_soc_llm $(SOC_AXI_TOP_PARAMS) --Mdir $(SOC_LLM_OBJ) \
		-f $(INTEGRATION_FILELIST) $(SOC_LLM_TB) $(SOC_LLM_CPP) \
		-CFLAGS "$(VERILATOR_CFLAGS)" -LDFLAGS "$(VERILATOR_LDFLAGS)" \
		-MAKEFLAGS "$(VERILATOR_MAKE_FLAGS)"
	cd $(PROJECT_ROOT) && NPU_SOC_QWEN_PACKAGE="$(NPU_SOC_QWEN_PACKAGE)" \
		$(SOC_LLM_OBJ)/Vtb_npu_rv64_soc_llm

chat-software:
	$(MAKE) -C $(PROJECT_ROOT)/$(SOC_CHAT_APP) all

chat-profile-software:
	$(MAKE) -C $(PROJECT_ROOT)/$(SOC_CHAT_APP) \
		BUILD_DIR=$(PROJECT_ROOT)/$(SOC_CHAT_APP)/build_profile \
		EXTRA_CFLAGS="-DQWEN_CHAT_PROFILE_LAYERS \
		-DQWEN_CHAT_PROFILE_ONLY -DQWEN_CHAT_PROFILE_LAYER_LIMIT=1" all

lint-chat: chat-software
	cd $(PROJECT_ROOT) && $(VERILATOR) $(LINT_COMMON) $(ALKAID_DEFINES) \
		-DNPU_SOC_DDR_DPI --top-module tb_npu_rv64_soc_chat $(SOC_AXI_TOP_PARAMS) \
		-f $(INTEGRATION_FILELIST) $(SOC_CHAT_TB)

lint-chat-profile: chat-profile-software
	cd $(PROJECT_ROOT) && $(VERILATOR) $(LINT_COMMON) $(ALKAID_DEFINES) \
		-DNPU_SOC_DDR_DPI -DNPU_SOC_QWEN_PROFILE \
		--top-module tb_npu_rv64_soc_chat $(SOC_AXI_TOP_PARAMS) \
		-f $(INTEGRATION_FILELIST) $(SOC_CHAT_TB)

sim-chat-build: chat-software
	@test -f "$(NPU_SOC_QWEN_PACKAGE)"
	@mkdir -p $(SOC_CHAT_OBJ)
	cd $(PROJECT_ROOT) && $(VERILATOR) --cc --exe --build --sv --timing \
		$(VERILATOR_OPT_FLAGS) \
		-Wall -Wno-fatal -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		-Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
		--error-limit 50 $(ALKAID_DEFINES) -DNPU_SOC_DDR_DPI \
		-j $(VERILATOR_BUILD_JOBS) --threads $(VERILATOR_THREADS) \
		--top-module tb_npu_rv64_soc_chat $(SOC_AXI_TOP_PARAMS) --Mdir $(SOC_CHAT_OBJ) \
		-f $(INTEGRATION_FILELIST) $(SOC_CHAT_TB) $(SOC_CHAT_CPP) \
		-CFLAGS "$(VERILATOR_CFLAGS)" -LDFLAGS "$(VERILATOR_LDFLAGS)" \
		-MAKEFLAGS "$(VERILATOR_MAKE_FLAGS)"

sim-chat: sim-chat-build
	cd $(PROJECT_ROOT) && NPU_SOC_QWEN_PACKAGE="$(NPU_SOC_QWEN_PACKAGE)" \
		$(SOC_CHAT_OBJ)/Vtb_npu_rv64_soc_chat

sim-chat-profile-build: chat-profile-software
	@test -f "$(NPU_SOC_QWEN_PACKAGE)"
	@mkdir -p $(SOC_CHAT_PROFILE_OBJ)
	cd $(PROJECT_ROOT) && $(VERILATOR) --cc --exe --build --sv --timing \
		$(VERILATOR_OPT_FLAGS) \
		-Wall -Wno-fatal -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		-Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
		--error-limit 50 $(ALKAID_DEFINES) -DNPU_SOC_DDR_DPI \
		-DNPU_SOC_QWEN_PROFILE \
		-j $(VERILATOR_BUILD_JOBS) --threads $(VERILATOR_THREADS) \
		--top-module tb_npu_rv64_soc_chat $(SOC_AXI_TOP_PARAMS) --Mdir $(SOC_CHAT_PROFILE_OBJ) \
		-f $(INTEGRATION_FILELIST) $(SOC_CHAT_TB) $(SOC_CHAT_CPP) \
		-CFLAGS "$(VERILATOR_CFLAGS)" -LDFLAGS "$(VERILATOR_LDFLAGS)" \
		-MAKEFLAGS "$(VERILATOR_MAKE_FLAGS)"

sim-chat-profile: sim-chat-profile-build
	cd $(PROJECT_ROOT) && NPU_SOC_QWEN_PACKAGE="$(NPU_SOC_QWEN_PACKAGE)" \
		$(SOC_CHAT_PROFILE_OBJ)/Vtb_npu_rv64_soc_chat

qwen25-staged-software:
	$(MAKE) -C $(PROJECT_ROOT)/$(SOC_QWEN25_STAGED_APP) all

lint-qwen25-staged: qwen25-staged-software
	cd $(PROJECT_ROOT) && $(VERILATOR) $(LINT_COMMON) $(ALKAID_DEFINES) \
		-DNPU_SOC_DDR_DPI -DNPU_SOC_QWEN25_STAGED \
		--top-module tb_npu_rv64_soc_chat $(SOC_AXI_TOP_PARAMS) \
		-f $(INTEGRATION_FILELIST) $(SOC_CHAT_TB)

sim-qwen25-staged-build: qwen25-staged-software
	@test -f "$(NPU_SOC_QWEN25_PACKAGE)"
	@mkdir -p $(SOC_QWEN25_STAGED_OBJ)
	cd $(PROJECT_ROOT) && $(VERILATOR) --cc --exe --build --sv --timing \
		$(VERILATOR_OPT_FLAGS) \
		-Wall -Wno-fatal -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		-Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
		--error-limit 50 $(ALKAID_DEFINES) -DNPU_SOC_DDR_DPI \
		-DNPU_SOC_QWEN25_STAGED \
		-j $(VERILATOR_BUILD_JOBS) --threads $(VERILATOR_THREADS) \
		--top-module tb_npu_rv64_soc_chat $(SOC_AXI_TOP_PARAMS) --Mdir $(SOC_QWEN25_STAGED_OBJ) \
		-f $(INTEGRATION_FILELIST) $(SOC_CHAT_TB) $(SOC_CHAT_CPP) \
		-CFLAGS "$(VERILATOR_CFLAGS) -DNPU_SOC_QWEN25_STAGED" \
		-LDFLAGS "$(VERILATOR_LDFLAGS)" \
		-MAKEFLAGS "$(VERILATOR_MAKE_FLAGS)"

sim-qwen25-staged: sim-qwen25-staged-build
	cd $(PROJECT_ROOT) && \
		NPU_SOC_QWEN25_PACKAGE="$(NPU_SOC_QWEN25_PACKAGE)" \
		NPU_SOC_MAX_CYCLES=$(QWEN25_STAGED_MAX_CYCLES) \
		NPU_SOC_PROGRESS_CYCLES=$(QWEN25_STAGED_PROGRESS_CYCLES) \
		$(SOC_QWEN25_STAGED_OBJ)/Vtb_npu_rv64_soc_chat

.PHONY: prefill-linear-fixture sim-prefill-linear
prefill-linear-fixture:
	@mkdir -p "$(PREFILL_LINEAR_ROOT)"
	cd $(PROJECT_ROOT) && $(PYTHON) -m compiler.tvm_backend.quantized_prefill_soc_package \
		--output "$(PREFILL_LINEAR_ROOT)/prefill.bin"

# DDR 时序模型、真实取指、PLIC/WFI 与逐字节 golden 检查；不替代完整模型语义验收。
sim-prefill-linear: prefill-linear-fixture
	$(MAKE) sim-qwen25-mqr4 \
		NPU_SOC_QWEN25_MQR4_PACKAGE="$(PREFILL_LINEAR_ROOT)/prefill.bin" \
		SOC_QWEN25_MQR4_APP_BUILD="$(PREFILL_LINEAR_ROOT)/firmware" \
		SOC_QWEN25_MQR4_OBJ="$(PREFILL_LINEAR_ROOT)/obj"

qwen25-mqr4-fixture:
	@mkdir -p $(QWEN25_MQR4_FIXTURE_DIR)
	cd $(PROJECT_ROOT) && $(PYTHON) -m \
		compiler.tests.generate_qwen25_mqr4_v2_soc_fixture \
		--work "$(QWEN25_MQR4_FIXTURE_DIR)/composition" \
		--output "$(NPU_SOC_QWEN25_MQR4_PACKAGE)" \
		--ddr-base 0x0000001000000000

qwen25-mqr4-package:
	@if [ "$(NPU_SOC_QWEN25_MQR4_PACKAGE)" = "$(QWEN25_MQR4_FIXTURE_DIR)/linear.q25m4s1" ]; then \
		$(MAKE) qwen25-mqr4-fixture; \
	elif [ ! -f "$(NPU_SOC_QWEN25_MQR4_PACKAGE)" ]; then \
			echo "missing Q25M4S1 package: $(NPU_SOC_QWEN25_MQR4_PACKAGE)" >&2; \
			exit 1; \
	fi

qwen25-mqr4-software:
	$(MAKE) -C $(PROJECT_ROOT)/$(SOC_QWEN25_MQR4_APP) \
		BUILD_DIR="$(SOC_QWEN25_MQR4_APP_BUILD)" \
		$(if $(CROSS_COMPILE),CROSS_COMPILE="$(CROSS_COMPILE)") \
		$(if $(RISCV_SYSROOT),RISCV_SYSROOT="$(RISCV_SYSROOT)") all

lint-qwen25-mqr4: qwen25-mqr4-software
	cd $(PROJECT_ROOT) && $(VERILATOR) $(LINT_COMMON) $(ALKAID_DEFINES) \
		-DNPU_SOC_DDR_DPI -DNPU_SOC_QWEN25_MQR4_SMOKE \
		--top-module tb_npu_rv64_soc_chat $(SOC_AXI_TOP_PARAMS) \
		$(SOC_CHAT_COMPUTE_TOP_PARAMS) $(SOC_QWEN25_MQR4_IMAGE_PARAMS) \
		-f $(INTEGRATION_FILELIST) $(SOC_CHAT_TB)

sim-qwen25-mqr4-build: qwen25-mqr4-package qwen25-mqr4-software
	@test -f "$(NPU_SOC_QWEN25_MQR4_PACKAGE)"
	@mkdir -p $(SOC_QWEN25_MQR4_OBJ)
	cd $(PROJECT_ROOT) && $(VERILATOR) --cc --exe --build --sv --timing \
		$(VERILATOR_OPT_FLAGS) \
		-Wall -Wno-fatal -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		-Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
		--error-limit 50 $(ALKAID_DEFINES) -DNPU_SOC_DDR_DPI \
		-DNPU_SOC_QWEN25_MQR4_SMOKE \
		-j $(VERILATOR_BUILD_JOBS) --threads $(VERILATOR_THREADS) \
		--top-module tb_npu_rv64_soc_chat $(SOC_AXI_TOP_PARAMS) \
		$(SOC_CHAT_COMPUTE_TOP_PARAMS) $(SOC_QWEN25_MQR4_IMAGE_PARAMS) \
		--Mdir $(SOC_QWEN25_MQR4_OBJ) \
		-f $(INTEGRATION_FILELIST) $(SOC_CHAT_TB) $(SOC_CHAT_CPP) \
		-CFLAGS "$(VERILATOR_CFLAGS) -DNPU_SOC_QWEN25_MQR4_SMOKE" \
		-LDFLAGS "$(VERILATOR_LDFLAGS)" \
		-MAKEFLAGS "$(VERILATOR_MAKE_FLAGS)"

sim-qwen25-mqr4: sim-qwen25-mqr4-build
	cd $(PROJECT_ROOT) && \
		NPU_SOC_QWEN25_MQR4_PACKAGE="$(NPU_SOC_QWEN25_MQR4_PACKAGE)" \
		NPU_SOC_MAX_CYCLES=$(QWEN25_MQR4_MAX_CYCLES) \
		NPU_SOC_PROGRESS_CYCLES=$(QWEN25_MQR4_PROGRESS_CYCLES) \
		$(SOC_QWEN25_MQR4_OBJ)/Vtb_npu_rv64_soc_chat

qwen25-full-software:
	$(MAKE) -C $(PROJECT_ROOT)/$(SOC_QWEN25_FULL_APP) \
		$(if $(TOOLCHAIN_ROOT),TOOLCHAIN_ROOT="$(TOOLCHAIN_ROOT)") \
		$(if $(RISCV_SYSROOT),RISCV_SYSROOT="$(RISCV_SYSROOT)") all

qwen25-interactive-software:
	$(MAKE) -C $(PROJECT_ROOT)/$(SOC_QWEN25_FULL_APP) \
		APP_MODE=interactive BUILD_DIR="$(SOC_QWEN25_INTERACTIVE_APP_BUILD)" \
		$(if $(TOOLCHAIN_ROOT),TOOLCHAIN_ROOT="$(TOOLCHAIN_ROOT)") \
		$(if $(RISCV_SYSROOT),RISCV_SYSROOT="$(RISCV_SYSROOT)") all

qwen25-full-preflight:
	@test -f "$(NPU_SOC_QWEN25_FULL_PACKAGE)"
	@test -f "$(NPU_SOC_QWEN25_FULL_MANIFEST)"
	@test -f "$(QWEN25_FULL_ORACLE_SOURCE)"
	cd $(PROJECT_ROOT) && $(PYTHON) -m \
		compiler.tvm_backend.qwen25_soc_three_turn_acceptance \
		--oracle "$(QWEN25_FULL_ORACLE)" \
		--package "$(NPU_SOC_QWEN25_FULL_PACKAGE)" \
		--manifest "$(NPU_SOC_QWEN25_FULL_MANIFEST)" \
		--oracle-source-log "$(QWEN25_FULL_ORACLE_SOURCE)"

# This is an inexpensive capability gate.  It intentionally does not belong
# to `check`, because existing Q25FUL1 images are position-specialized and
# should make the limitation visible instead of making unrelated RTL checks
# fail.  A nonzero result means a long simulation must not be started.
qwen25-32k-check:
	cd $(PROJECT_ROOT) && $(PYTHON) -m soc.tools.qwen25_soc_32k_acceptance \
		--package "$(QWEN25_32K_PACKAGE)" \
		--rtl-root "$(PROJECT_ROOT)/rtl" \
		--requested-context-tokens "$(QWEN25_32K_CONTEXT_TOKENS)" \
		--report "$(QWEN25_32K_REPORT)"

lint-qwen25-full: qwen25-full-software
	cd $(PROJECT_ROOT) && $(VERILATOR) $(LINT_COMMON) $(ALKAID_DEFINES) \
		-DNPU_SOC_DDR_DPI -DNPU_SOC_QWEN25_FULL -DNPU_MIF_TELEMETRY \
		--top-module tb_npu_rv64_soc_chat $(SOC_AXI_TOP_PARAMS) \
		-f $(INTEGRATION_FILELIST) $(SOC_CHAT_TB)

sim-qwen25-full-build: qwen25-full-software qwen25-full-preflight
	@mkdir -p $(SOC_QWEN25_FULL_OBJ)
	cd $(PROJECT_ROOT) && $(VERILATOR) --cc --exe --build --sv --timing \
		$(VERILATOR_OPT_FLAGS) \
		-Wall -Wno-fatal -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		-Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
		--error-limit 50 $(ALKAID_DEFINES) -DNPU_SOC_DDR_DPI \
		-DNPU_MIF_TELEMETRY \
		-DNPU_SOC_QWEN25_FULL \
		-j $(VERILATOR_BUILD_JOBS) --threads $(VERILATOR_THREADS) \
		--top-module tb_npu_rv64_soc_chat $(SOC_AXI_TOP_PARAMS) --Mdir $(SOC_QWEN25_FULL_OBJ) \
		-f $(INTEGRATION_FILELIST) $(SOC_CHAT_TB) $(SOC_CHAT_CPP) \
		-CFLAGS "$(VERILATOR_CFLAGS) -DNPU_SOC_QWEN25_FULL" \
		-LDFLAGS "$(VERILATOR_LDFLAGS)" \
		-MAKEFLAGS "$(VERILATOR_MAKE_FLAGS)"

sim-qwen25-full: sim-qwen25-full-build
	cd $(PROJECT_ROOT) && \
		NPU_SOC_QWEN25_FULL_PACKAGE="$(NPU_SOC_QWEN25_FULL_PACKAGE)" \
		NPU_SOC_MAX_CYCLES=$(QWEN25_FULL_MAX_CYCLES) \
		NPU_SOC_PROGRESS_CYCLES=$(QWEN25_FULL_PROGRESS_CYCLES) \
		$(SOC_QWEN25_FULL_OBJ)/Vtb_npu_rv64_soc_chat

lint-qwen25-interactive: qwen25-interactive-software
	cd $(PROJECT_ROOT) && $(VERILATOR) $(LINT_COMMON) $(ALKAID_DEFINES) \
		-DNPU_SOC_DDR_DPI -DNPU_SOC_QWEN25_INTERACTIVE -DNPU_MIF_TELEMETRY \
		--top-module tb_npu_rv64_soc_chat $(SOC_AXI_TOP_PARAMS) $(SOC_CHAT_COMPUTE_TOP_PARAMS) \
		-f $(INTEGRATION_FILELIST) $(SOC_CHAT_TB)

sim-qwen25-interactive-build: qwen25-interactive-software
	@mkdir -p $(SOC_QWEN25_INTERACTIVE_OBJ)
	cd $(PROJECT_ROOT) && $(VERILATOR) --cc --exe --build --sv --timing \
		$(VERILATOR_OPT_FLAGS) \
		-Wall -Wno-fatal -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		-Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
		--error-limit 50 $(ALKAID_DEFINES) -DNPU_SOC_DDR_DPI \
		-DNPU_SOC_QWEN25_INTERACTIVE -DNPU_MIF_TELEMETRY \
		-j $(VERILATOR_BUILD_JOBS) --threads $(VERILATOR_THREADS) \
		--top-module tb_npu_rv64_soc_chat $(SOC_AXI_TOP_PARAMS) $(SOC_CHAT_COMPUTE_TOP_PARAMS) $(SOC_CHAT_TOP_PARAMS) \
		--Mdir $(SOC_QWEN25_INTERACTIVE_OBJ) \
		-f $(INTEGRATION_FILELIST) $(SOC_CHAT_TB) $(SOC_CHAT_CPP) \
		-CFLAGS "$(VERILATOR_CFLAGS) -DNPU_SOC_QWEN25_INTERACTIVE" \
		-LDFLAGS "$(VERILATOR_LDFLAGS)" \
		-MAKEFLAGS "$(VERILATOR_MAKE_FLAGS)"

sim-qwen25-interactive: sim-qwen25-interactive-build
	@test -f "$(NPU_SOC_QWEN25_INTERACTIVE_PACKAGE)" || \
		{ echo "missing Q25FUL1/Q25FUL2 package: $(NPU_SOC_QWEN25_INTERACTIVE_PACKAGE)" >&2; \
		  echo "use a multi-position Q25FUL1 image or qwen25-static-reusable-package for Q25FUL2" >&2; exit 1; }
	cd $(PROJECT_ROOT) && \
		NPU_SOC_QWEN25_INTERACTIVE_PACKAGE="$(NPU_SOC_QWEN25_INTERACTIVE_PACKAGE)" \
		NPU_SOC_MAX_CYCLES=$(QWEN25_FULL_MAX_CYCLES) \
		NPU_SOC_PROGRESS_CYCLES=$(QWEN25_FULL_PROGRESS_CYCLES) \
		$(SOC_QWEN25_INTERACTIVE_OBJ)/Vtb_npu_rv64_soc_chat

sim-qwen25-numeric-build: qwen25-full-software
	@test -f "$(NPU_SOC_QWEN25_NUMERIC_PACKAGE)"
	@test -f "$(NPU_SOC_QWEN25_NUMERIC_PACKAGE).json"
	@mkdir -p $(SOC_QWEN25_NUMERIC_OBJ)
	cd $(PROJECT_ROOT) && $(VERILATOR) --cc --exe --build --sv --timing \
		$(VERILATOR_OPT_FLAGS) \
		-Wall -Wno-fatal -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		-Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
		--error-limit 50 $(ALKAID_DEFINES) -DNPU_SOC_DDR_DPI \
		-DNPU_MIF_TELEMETRY \
		-DNPU_SOC_QWEN25_FULL \
		-j $(VERILATOR_BUILD_JOBS) --threads $(VERILATOR_THREADS) \
		--top-module tb_npu_rv64_soc_chat $(SOC_AXI_TOP_PARAMS) --Mdir $(SOC_QWEN25_NUMERIC_OBJ) \
		-f $(INTEGRATION_FILELIST) $(SOC_CHAT_TB) $(SOC_CHAT_CPP) \
		-CFLAGS "$(VERILATOR_CFLAGS) -DNPU_SOC_QWEN25_FULL" \
		-LDFLAGS "$(VERILATOR_LDFLAGS)" \
		-MAKEFLAGS "$(VERILATOR_MAKE_FLAGS)"

sim-qwen25-numeric: sim-qwen25-numeric-build
	cd $(PROJECT_ROOT) && \
		NPU_SOC_QWEN25_FULL_PACKAGE="$(NPU_SOC_QWEN25_NUMERIC_PACKAGE)" \
		NPU_SOC_MAX_CYCLES=$(QWEN25_NUMERIC_MAX_CYCLES) \
		NPU_SOC_PROGRESS_CYCLES=$(QWEN25_NUMERIC_PROGRESS_CYCLES) \
		$(SOC_QWEN25_NUMERIC_OBJ)/Vtb_npu_rv64_soc_chat

qwen25-full-report:
	cd $(PROJECT_ROOT) && $(PYTHON) \
		soc/tools/analyze_qwen25_full_benchmark.py \
		"$(QWEN25_FULL_LOG)" --output "$(QWEN25_FULL_REPORT)"

# This deliberately stops after state init and the first decode instruction.
# Prefer the packager's contiguous image manifest when it is present.  Without
# one, real compiler artifacts are mapped independently through sparse mmap.
# LFM2_STATIC_DDR_PACKAGE remains a direct-image fallback for ad hoc packages.
lfm2-static-smoke-software:
	$(MAKE) -C $(PROJECT_ROOT)/$(SOC_LFM2_STATIC_APP) \
		BUILD_DIR="$(LFM2_STATIC_APP_BUILD_DIR)" \
		GENERATED_DIR="$(LFM2_STATIC_APP_GENERATED_DIR)" \
		LFM2_DECODE_ARTIFACT="$(LFM2_STATIC_DECODE_ARTIFACT)" \
		LFM2_DDR_LAYOUT="$(LFM2_STATIC_DDR_LAYOUT)" \
		LFM2_STREAMING_DIR="$(LFM2_STATIC_STREAMING_DIR)" all

lfm2-static-smoke-ddr-map:
	@test -f "$(LFM2_STATIC_DDR_LAYOUT)"
	cd $(PROJECT_ROOT) && $(PYTHON) $(LFM2_STATIC_DDR_MAP_TOOL) \
		--layout "$(LFM2_STATIC_DDR_LAYOUT)" \
		--output "$(LFM2_STATIC_DDR_MAP)" $(LFM2_STATIC_DDR_MAP_PACKAGE_ARG)

lint-lfm2-static-smoke: lfm2-static-smoke-software lfm2-static-smoke-ddr-map
	cd $(PROJECT_ROOT) && $(VERILATOR) $(LINT_COMMON) $(ALKAID_DEFINES) \
		-DNPU_SOC_DDR_DPI $(LFM2_STATIC_TELEMETRY_DEFINE) \
		$(LFM2_STATIC_VERILATOR_PARAMS) \
		--top-module tb_npu_rv64_soc_lfm2_static $(SOC_AXI_TOP_PARAMS) \
		-f $(INTEGRATION_FILELIST) $(SOC_LFM2_STATIC_TB)

sim-lfm2-static-smoke-build: lfm2-static-smoke-software lfm2-static-smoke-ddr-map
	@mkdir -p $(SOC_LFM2_STATIC_OBJ)
	cd $(PROJECT_ROOT) && $(VERILATOR) --cc --exe --build --sv --timing \
		$(VERILATOR_OPT_FLAGS) \
		-Wall -Wno-fatal -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		-Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
		--error-limit 50 $(ALKAID_DEFINES) -DNPU_SOC_DDR_DPI \
		$(LFM2_STATIC_TELEMETRY_DEFINE) \
		$(LFM2_STATIC_VERILATOR_PARAMS) \
		-j $(VERILATOR_BUILD_JOBS) --threads $(VERILATOR_THREADS) \
		--top-module tb_npu_rv64_soc_lfm2_static $(SOC_AXI_TOP_PARAMS) --Mdir $(SOC_LFM2_STATIC_OBJ) \
		-f $(INTEGRATION_FILELIST) $(SOC_LFM2_STATIC_TB) $(SOC_LFM2_STATIC_CPP) \
		-CFLAGS "$(VERILATOR_CFLAGS)" -LDFLAGS "$(VERILATOR_LDFLAGS)" \
		-MAKEFLAGS "$(VERILATOR_MAKE_FLAGS)"

sim-lfm2-static-smoke: sim-lfm2-static-smoke-build
	cd $(PROJECT_ROOT) && NPU_SOC_LFM2_DDR_MAP="$(LFM2_STATIC_DDR_MAP)" \
		NPU_SOC_MAX_CYCLES=$(LFM2_STATIC_SMOKE_MAX_CYCLES) \
		NPU_SOC_PROGRESS_CYCLES=$(LFM2_STATIC_SMOKE_PROGRESS_CYCLES) \
		$(SOC_LFM2_STATIC_OBJ)/Vtb_npu_rv64_soc_lfm2_static

# Unlike sim-lfm2-static-smoke, wait for all commands and the bare-metal
# UART token marker.  This is suitable for nohup/background use; the C++
# harness flushes every progress record so a redirected log remains live.
sim-lfm2-static-full: sim-lfm2-static-smoke-build
	cd $(PROJECT_ROOT) && NPU_SOC_LFM2_DDR_MAP="$(LFM2_STATIC_DDR_MAP)" \
		NPU_SOC_LFM2_FULL_TOKEN=1 \
		NPU_SOC_MAX_CYCLES=$(LFM2_STATIC_FULL_MAX_CYCLES) \
		NPU_SOC_PROGRESS_CYCLES=$(LFM2_STATIC_FULL_PROGRESS_CYCLES) \
		$(SOC_LFM2_STATIC_OBJ)/Vtb_npu_rv64_soc_lfm2_static

sim-chat-vcs-build: chat-software
	@test -f "$(NPU_SOC_QWEN_PACKAGE)"
	@mkdir -p $(SOC_CHAT_VCS_DIR)/csrc
	cd $(PROJECT_ROOT) && $(VCS) -full64 -sverilog $(VCS_OPT_FLAGS) -Mupdate \
		-j$(VCS_BUILD_JOBS) -timescale=1ns/1ps \
		+vcs+initreg+random \
		+define+XLEN=64 +define+ALKAID_RV64=1 \
		+define+NPU_SOC_DDR_DPI \
		+define+NPU_SOC_AXI_DATA_WIDTH=$(NPU_AXI_DATA_WIDTH) \
		+define+NPU_SOC_SYSTEM_DATA_WIDTH=$(SYSTEM_AXI_DATA_WIDTH) \
		-Mdir=$(SOC_CHAT_VCS_DIR)/csrc \
		-top tb_npu_rv64_soc_chat_vcs \
		-f $(INTEGRATION_FILELIST) $(SOC_CHAT_VCS_TB) \
		$(SOC_CHAT_VCS_DPI) \
		-CFLAGS "$(VCS_CFLAGS)" \
		-LDFLAGS "$(VCS_LDFLAGS)" -o $(SOC_CHAT_VCS_SIMV)

sim-chat-vcs: sim-chat-vcs-build
	@if [ "$$(sudo lxc-info -n $(VCS_LXC_CONTAINER) -sH)" != "RUNNING" ]; then \
		sudo lxc-start -n $(VCS_LXC_CONTAINER) -d; \
	fi
	cd $(PROJECT_ROOT) && sudo lxc-attach -n $(VCS_LXC_CONTAINER) \
		--clear-env \
		--set-var NPU_SOC_QWEN_PACKAGE="$(NPU_SOC_QWEN_PACKAGE)" -- \
		/usr/sbin/runuser -u $(VCS_LXC_USER) -- \
		$(SOC_CHAT_VCS_SIMV) +vcs+lic+wait +vcs+initreg+0 \
		+NPU_SOC_MAX_CYCLES=$(VCS_SOC_MAX_CYCLES) \
		+NPU_SOC_PROGRESS_CYCLES=$(VCS_SOC_PROGRESS_CYCLES)

sim-chat-vcs-fgp-build: chat-software
	@test -f "$(NPU_SOC_QWEN_PACKAGE)"
	@mkdir -p $(SOC_CHAT_VCS_FGP_DIR)/csrc
	cd $(PROJECT_ROOT) && $(VCS) -full64 -sverilog $(VCS_OPT_FLAGS) -Mupdate \
		-j$(VCS_BUILD_JOBS) -timescale=1ns/1ps \
		+vcs+initreg+random -fgp \
		+define+XLEN=64 +define+ALKAID_RV64=1 \
		+define+NPU_SOC_DDR_DPI \
		+define+NPU_SOC_AXI_DATA_WIDTH=$(NPU_AXI_DATA_WIDTH) \
		+define+NPU_SOC_SYSTEM_DATA_WIDTH=$(SYSTEM_AXI_DATA_WIDTH) \
		-Mdir=$(SOC_CHAT_VCS_FGP_DIR)/csrc \
		-top tb_npu_rv64_soc_chat_vcs \
		-f $(INTEGRATION_FILELIST) $(SOC_CHAT_VCS_TB) \
		$(SOC_CHAT_VCS_DPI) \
		-CFLAGS "$(VCS_CFLAGS)" \
		-LDFLAGS "$(VCS_LDFLAGS)" -o $(SOC_CHAT_VCS_FGP_SIMV)

sim-chat-vcs-fgp: sim-chat-vcs-fgp-build
	@if [ "$$(sudo lxc-info -n $(VCS_LXC_CONTAINER) -sH)" != "RUNNING" ]; then \
		sudo lxc-start -n $(VCS_LXC_CONTAINER) -d; \
	fi
	cd $(PROJECT_ROOT) && sudo lxc-attach -n $(VCS_LXC_CONTAINER) \
		--clear-env \
		--set-var NPU_SOC_QWEN_PACKAGE="$(NPU_SOC_QWEN_PACKAGE)" -- \
		/usr/sbin/runuser -u $(VCS_LXC_USER) -- \
		$(SOC_CHAT_VCS_FGP_SIMV) +vcs+lic+wait +vcs+initreg+0 \
		-fgp=single_socket_mode,num_cores:$(VCS_FGP_CORES) \
		+NPU_SOC_MAX_CYCLES=$(VCS_SOC_MAX_CYCLES) \
		+NPU_SOC_PROGRESS_CYCLES=$(VCS_SOC_PROGRESS_CYCLES)

lint-alkaid:
	cd $(PROJECT_ROOT) && $(VERILATOR) $(LINT_COMMON) $(ALKAID_DEFINES) \
		--top-module alkaid_soc_top -f $(ALKAID_FILELIST)

lint-integration:
	cd $(PROJECT_ROOT) && $(VERILATOR) $(LINT_COMMON) $(ALKAID_DEFINES) \
		--top-module npu_rv64_soc_top $(SOC_AXI_TOP_PARAMS) -f $(INTEGRATION_FILELIST)
