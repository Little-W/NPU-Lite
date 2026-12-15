PROJECT_ROOT := $(abspath ../../../..)
.DEFAULT_GOAL := all
APP_MODE ?= acceptance
ifeq ($(APP_MODE),interactive)
DEFAULT_BUILD_DIR := $(CURDIR)/build_interactive
TARGET_NAME := qwen25_static_full_interactive
APP_CPPFLAGS := -DQWEN25_SOC_INTERACTIVE
APP_GENERATED_HEADERS :=
else
DEFAULT_BUILD_DIR := $(CURDIR)/build
TARGET_NAME := qwen25_static_full_chat
APP_CPPFLAGS :=
APP_GENERATED_HEADERS := $(DEFAULT_BUILD_DIR)/qwen25_three_turn_oracle.h
endif
BUILD_DIR ?= $(DEFAULT_BUILD_DIR)
TOOLCHAIN_ROOT ?= /media/proj_tmp/alkaid_simulator/deps/software-level/bin/gcc_open
DEFAULT_CROSS_COMPILE := $(TOOLCHAIN_ROOT)/bin/riscv64-unknown-elf-
CROSS_COMPILE ?= $(if $(wildcard $(DEFAULT_CROSS_COMPILE)gcc),\
	$(DEFAULT_CROSS_COMPILE),/usr/bin/riscv64-unknown-elf-)
CC := $(CROSS_COMPILE)gcc
OBJCOPY := $(CROSS_COMPILE)objcopy
OBJDUMP := $(CROSS_COMPILE)objdump
PYTHON ?= python3
# Debian's bare-metal GCC package keeps picolibc headers/libraries outside the
# compiler's built-in sysroot.  Supplying this directory is optional and lets
# the same application build with /usr/bin/riscv64-unknown-elf-gcc.
RISCV_SYSROOT ?=

ORACLE ?= $(PROJECT_ROOT)/compiler/tests/data/qwen25_awq_oracle_three_turn_long.json
TOKENIZER ?= $(PROJECT_ROOT)/.work/models/qwen25_tokenizer
ORACLE_HEADER := $(BUILD_DIR)/qwen25_three_turn_oracle.h
ifeq ($(APP_MODE),acceptance)
APP_GENERATED_HEADERS := $(ORACLE_HEADER)
endif
TARGET := $(BUILD_DIR)/$(TARGET_NAME)
ELF := $(TARGET).elf
MAP := $(TARGET).map
VERILOG_IMAGE := $(TARGET).verilog
ITCM_IMAGE := $(TARGET)_itcm.mem
DTCM_IMAGE := $(TARGET)_dtcm.mem

ARCH := rv64im_zicsr
ABI := lp64
CFLAGS := -march=$(ARCH) -mabi=$(ABI) -mcmodel=medany -msmall-data-limit=0 \
	-O3 -g -MMD -MP -std=c11 -ffreestanding -fno-builtin -fno-common \
	-ffunction-sections -fdata-sections -Wall -Wextra -Werror \
	$(APP_CPPFLAGS) \
	-I$(BUILD_DIR) -I$(CURDIR) \
	-I$(PROJECT_ROOT)/driver/include \
	-I$(PROJECT_ROOT)/soc/sw/bsp/include \
	-I$(PROJECT_ROOT)/soc/sw/platform
ifneq ($(strip $(RISCV_SYSROOT)),)
CFLAGS += -isystem $(RISCV_SYSROOT)/include
LDFLAGS_EXTRA := -L$(RISCV_SYSROOT)/lib
else
LDFLAGS_EXTRA :=
endif
LDFLAGS := -nostartfiles -nostdlib -static \
	-T$(PROJECT_ROOT)/soc/sw/bsp/npu_smoke.ld $(LDFLAGS_EXTRA) \
	-Wl,--gc-sections,-Map,$(MAP)
LIBS := -lgcc

CHAT_SOURCE ?= qwen25_static_full_chat.c
SOURCES := \
	$(PROJECT_ROOT)/soc/sw/bsp/npu_smoke_startup.S \
	$(PROJECT_ROOT)/soc/sw/bsp/lib/uart.c \
	$(PROJECT_ROOT)/soc/sw/platform/npu_soc_platform.c \
	$(CURDIR)/qwen25_fixed_sampler.c \
	$(CURDIR)/qwen25_static_full_runtime.c \
	$(CURDIR)/$(CHAT_SOURCE) \
	$(PROJECT_ROOT)/driver/src/npu_driver_device.c \
	$(PROJECT_ROOT)/driver/src/npu_token_bytes.c \
	$(PROJECT_ROOT)/driver/src/npu_token_uart.c
OBJECTS := $(addprefix $(BUILD_DIR)/,$(notdir $(SOURCES:.c=.o)))
OBJECTS := $(OBJECTS:.S=.o)
-include $(OBJECTS:.o=.d)
$(OBJECTS): Makefile

.PHONY: all clean check-toolchain layout-check
all: $(ITCM_IMAGE) $(DTCM_IMAGE) layout-check

check-toolchain:
	@test -x $(CC) || { echo "missing $(CC)" >&2; exit 1; }

$(BUILD_DIR):
	mkdir -p $@

$(ORACLE_HEADER): $(ORACLE) $(TOKENIZER)/tokenizer.json \
		$(PROJECT_ROOT)/compiler/tvm_backend/qwen25_soc_three_turn_acceptance.py \
		| $(BUILD_DIR)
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

$(BUILD_DIR)/%.o: $(CURDIR)/%.c $(APP_GENERATED_HEADERS) | $(BUILD_DIR) check-toolchain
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
