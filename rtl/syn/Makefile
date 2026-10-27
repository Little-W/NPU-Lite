SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c

DC_SHELL ?= dc_shell
SOURCE_RTL ?= $(abspath ..)
SYN_ENV_ROOT ?= /home/yusen/opt/xinyuan/syn_env
NPU_SYN_DIR ?= $(SYN_ENV_ROOT)/npu

.PHONY: vivado-syn vivado-clean sync syn clean

vivado-syn:
	$(MAKE) -C vivado_100mhz syn

vivado-clean:
	$(MAKE) -C vivado_100mhz clean

sync:
	mkdir -p "$(NPU_SYN_DIR)"
	cp -a filelist.f npu_l1buf_timing_wrapper.sv \
		npu_single_core_400mhz.sdc run_dc.tcl Makefile README.md .gitignore \
		"$(NPU_SYN_DIR)/"
	for group in frontend scheduler system; do \
		mkdir -p "$(NPU_SYN_DIR)/rtl_snapshot/control/$$group"; \
	done
	mkdir -p "$(NPU_SYN_DIR)/rtl_snapshot/engines/complex"
	mkdir -p "$(NPU_SYN_DIR)/rtl_snapshot/engines/dma"
	mkdir -p "$(NPU_SYN_DIR)/rtl_snapshot/engines/matrix"
	mkdir -p "$(NPU_SYN_DIR)/rtl_snapshot/engines/context"
	mkdir -p "$(NPU_SYN_DIR)/rtl_snapshot/engines/vector"
	mkdir -p "$(NPU_SYN_DIR)/rtl_snapshot/memory"
	mkdir -p "$(NPU_SYN_DIR)/rtl_snapshot/top"
	cp -a "$(SOURCE_RTL)/npu_rtl_pkg.sv" \
		"$(NPU_SYN_DIR)/rtl_snapshot/"
	for group in frontend scheduler system; do \
		cp -a "$(SOURCE_RTL)"/control/"$$group"/npu_*.sv \
			"$(NPU_SYN_DIR)/rtl_snapshot/control/$$group/"; \
	done
	cp -a "$(SOURCE_RTL)"/engines/npu_engine_pkg.sv \
		"$(NPU_SYN_DIR)/rtl_snapshot/engines/"
	for group in complex dma matrix context vector; do \
		cp -a "$(SOURCE_RTL)"/engines/"$$group"/*.sv \
			"$(NPU_SYN_DIR)/rtl_snapshot/engines/""$$group""/"; \
	done
	cp -a "$(SOURCE_RTL)"/memory/npu_axi_mif_master.sv \
		"$(SOURCE_RTL)"/memory/npu_l1_bank_read_port.sv \
		"$(SOURCE_RTL)"/memory/npu_l1_bank_arbiter.sv \
		"$(SOURCE_RTL)"/memory/npu_l1buf.sv \
		"$(NPU_SYN_DIR)/rtl_snapshot/memory/"
	cp -a "$(SOURCE_RTL)"/top/npu_*.sv \
		"$(NPU_SYN_DIR)/rtl_snapshot/top/"

syn:
	mkdir -p reports/baseline_400mhz
	$(DC_SHELL) -f run_dc.tcl | tee reports/baseline_400mhz/dc.log

clean:
	rm -rf WORK_baseline_400mhz alib-52 reports/baseline_400mhz
	rm -f command.log default.svf filenames.log
