PROJECT_ROOT := $(abspath ..)
VERILATOR ?= verilator
PYTHON ?= python3

ALKAID_FILELIST := SOC/rtl/filelists/alkaid_rtl.f
NPU_FILELIST := SOC/rtl/filelists/npu_rtl.f
INTEGRATION_FILELIST := SOC/rtl/filelists/integration_rtl.f

LINT_COMMON := --lint-only --sv --timing -Wall -Wno-fatal \
	-Wno-DECLFILENAME -Wno-TIMESCALEMOD -Wno-UNUSEDSIGNAL \
	-Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY --error-limit 50
ALKAID_DEFINES := -DXLEN=64 -DALKAID_RV64=1

.PHONY: all check manifest-check filelist-check npu-source-guard \
	lint lint-alkaid lint-integration

all: check

check: manifest-check filelist-check npu-source-guard lint-alkaid lint-integration

manifest-check:
	cd $(PROJECT_ROOT) && sha256sum --check SOC/SOURCE_SHA256SUMS

filelist-check:
	cd $(PROJECT_ROOT) && $(PYTHON) SOC/tools/check_filelists.py \
		--root $(PROJECT_ROOT) \
		$(ALKAID_FILELIST) $(NPU_FILELIST) $(INTEGRATION_FILELIST)

npu-source-guard:
	@test ! -d rtl/npu
	@test "$$(find rtl -type f \( -name 'npu_*.sv' -o -name 'npu_*.v' \) \
		! -path 'rtl/integration/npu_rv64_soc_top.sv' \
		! -path 'rtl/alkaid/fabric/npu_axi_master_boundary.sv' | wc -l)" -eq 0
	@grep -q '^rtl/top/npu_single_core_top.sv$$' \
		$(PROJECT_ROOT)/$(NPU_FILELIST)

lint: lint-integration

lint-alkaid:
	cd $(PROJECT_ROOT) && $(VERILATOR) $(LINT_COMMON) $(ALKAID_DEFINES) \
		--top-module alkaid_soc_top -f $(ALKAID_FILELIST)

lint-integration:
	cd $(PROJECT_ROOT) && $(VERILATOR) $(LINT_COMMON) $(ALKAID_DEFINES) \
		--top-module npu_rv64_soc_top -f $(INTEGRATION_FILELIST)
