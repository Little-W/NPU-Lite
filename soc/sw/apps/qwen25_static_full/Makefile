PROJECT_ROOT := $(abspath ../../../..)
BUILD_DIR ?= $(CURDIR)/build
TOOLCHAIN_ROOT ?= /media/proj_tmp/alkaid_simulator/deps/software-level/bin/gcc_open
CROSS_COMPILE ?= $(TOOLCHAIN_ROOT)/bin/riscv64-unknown-elf-
CC := $(CROSS_COMPILE)gcc
OBJCOPY := $(CROSS_COMPILE)objcopy
OBJDUMP := $(CROSS_COMPILE)objdump
PYTHON ?= python3

ORACLE ?= $(PROJECT_ROOT)/compiler/tests/data/qwen25_awq_oracle_three_turn_long.json
TOKENIZER ?= $(PROJECT_ROOT)/.work/models/qwen25_tokenizer
ORACLE_HEADER := $(BUILD_DIR)/qwen25_three_turn_oracle.h
TARGET := $(BUILD_DIR)/qwen25_static_full_chat
ELF := $(TARGET).elf
MAP := $(TARGET).map
VERILOG_IMAGE := $(TARGET).verilog
ITCM_IMAGE := $(TARGET)_itcm.mem
DTCM_IMAGE := $(TARGET)_dtcm.mem

ARCH := rv64im_zicsr
ABI := lp64
CFLAGS := -march=$(ARCH) -mabi=$(ABI) -mcmodel=medany -msmall-data-limit=0 \
	-O3 -g -std=c11 -ffreestanding -fno-builtin -fno-common \
	-ffunction-sections -fdata-sections -Wall -Wextra -Werror \
	-I$(BUILD_DIR) -I$(CURDIR) \
	-I$(PROJECT_ROOT)/driver/include \
	-I$(PROJECT_ROOT)/soc/sw/bsp/include \
	-I$(PROJECT_ROOT)/soc/sw/platform
LDFLAGS := -nostartfiles -nostdlib -static \
	-T$(PROJECT_ROOT)/soc/sw/bsp/npu_smoke.ld \
	-Wl,--gc-sections,-Map,$(MAP)
LIBS := -lgcc

SOURCES := \
	$(PROJECT_ROOT)/soc/sw/bsp/npu_smoke_startup.S \
	$(PROJECT_ROOT)/soc/sw/bsp/lib/uart.c \
	$(PROJECT_ROOT)/soc/sw/platform/npu_soc_platform.c \
	$(CURDIR)/qwen25_fixed_sampler.c \
	$(CURDIR)/qwen25_static_full_runtime.c \
	$(CURDIR)/qwen25_static_full_chat.c \
	$(PROJECT_ROOT)/driver/src/npu_driver_device.c
OBJECTS := $(addprefix $(BUILD_DIR)/,$(notdir $(SOURCES:.c=.o)))
OBJECTS := $(OBJECTS:.S=.o)

.PHONY: all clean check-toolchain layout-check
all: $(ITCM_IMAGE) $(DTCM_IMAGE) layout-check

check-toolchain:
	@test -x $(CC) || { echo "missing $(CC)" >&2; exit 1; }

$(BUILD_DIR):
	mkdir -p $@

$(ORACLE_HEADER): $(ORACLE) $(TOKENIZER)/tokenizer.json | $(BUILD_DIR)
	cd $(PROJECT_ROOT) && $(PYTHON) -m \
		compiler.tvm_backend.qwen25_soc_three_turn_acceptance \
		--oracle "$(ORACLE)" --tokenizer "$(TOKENIZER)" --emit-c-header "$@"

$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/soc/sw/bsp/%.S | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/soc/sw/bsp/lib/%.c | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/soc/sw/platform/%.c | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/driver/src/%.c | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(CURDIR)/%.c $(ORACLE_HEADER) | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@

$(ELF): $(OBJECTS) $(PROJECT_ROOT)/soc/sw/bsp/npu_smoke.ld
	$(CC) $(CFLAGS) $(OBJECTS) $(LDFLAGS) $(LIBS) -o $@
	$(OBJDUMP) -d $@ > $(TARGET).dump
	$(CROSS_COMPILE)readelf -S -l $@ > $(TARGET).layout

$(VERILOG_IMAGE): $(ELF)
	$(OBJCOPY) -O verilog $< $@

$(ITCM_IMAGE) $(DTCM_IMAGE) &: $(VERILOG_IMAGE)
	$(PYTHON) $(PROJECT_ROOT)/soc/tools/elf_verilog_to_tcm.py \
		--input $(VERILOG_IMAGE) --itcm $(ITCM_IMAGE) --dtcm $(DTCM_IMAGE)

layout-check: $(ELF)
	@$(CROSS_COMPILE)readelf -l $(ELF) | grep -q '0x0000000080000000'
	@$(CROSS_COMPILE)readelf -l $(ELF) | grep -q '0x000000008010e000'

clean:
	rm -rf $(BUILD_DIR)
