PROJECT_ROOT := $(abspath ../../../..)
BUILD_DIR ?= $(CURDIR)/build
TOOLCHAIN_ROOT ?= /media/proj_tmp/alkaid_simulator/deps/software-level/bin/gcc_open
DEFAULT_CROSS_COMPILE := $(TOOLCHAIN_ROOT)/bin/riscv64-unknown-elf-
CROSS_COMPILE ?= $(if $(wildcard $(DEFAULT_CROSS_COMPILE)gcc),$(DEFAULT_CROSS_COMPILE),/usr/bin/riscv64-unknown-elf-)
RISCV_SYSROOT ?=
CC := $(CROSS_COMPILE)gcc
OBJCOPY := $(CROSS_COMPILE)objcopy
OBJDUMP := $(CROSS_COMPILE)objdump
PYTHON ?= python3

TARGET := $(BUILD_DIR)/qwen25_mqr4_smoke
ELF := $(TARGET).elf
VERILOG_IMAGE := $(TARGET).verilog
ITCM_IMAGE := $(TARGET)_itcm.mem
DTCM_IMAGE := $(TARGET)_dtcm.mem
CFLAGS := -march=rv64im_zicsr -mabi=lp64 -mcmodel=medany -msmall-data-limit=0 \
	-O3 -g -std=c11 -ffreestanding -fno-builtin -fno-common \
	-ffunction-sections -fdata-sections -Wall -Wextra -Werror \
	-I$(PROJECT_ROOT)/driver/include -I$(PROJECT_ROOT)/soc/sw/bsp/include \
	-I$(PROJECT_ROOT)/soc/sw/platform
ifneq ($(strip $(RISCV_SYSROOT)),)
CFLAGS += -isystem $(RISCV_SYSROOT)/include
endif
LDFLAGS := -nostartfiles -nostdlib -static \
	-T$(PROJECT_ROOT)/soc/sw/bsp/npu_smoke.ld -Wl,--gc-sections
SOURCES := $(PROJECT_ROOT)/soc/sw/bsp/npu_smoke_startup.S \
	$(PROJECT_ROOT)/soc/sw/bsp/lib/uart.c \
	$(PROJECT_ROOT)/soc/sw/platform/npu_soc_platform.c \
	$(PROJECT_ROOT)/soc/sw/apps/qwen25_mqr4_smoke/qwen25_mqr4_smoke.c \
	$(PROJECT_ROOT)/driver/src/npu_driver_device.c
OBJECTS := $(addprefix $(BUILD_DIR)/,$(notdir $(SOURCES:.c=.o)))
OBJECTS := $(OBJECTS:.S=.o)

.PHONY: all clean check-toolchain
all: $(ITCM_IMAGE) $(DTCM_IMAGE)

check-toolchain:
	@test -x $(CC) || { echo "missing $(CC)" >&2; exit 1; }

$(BUILD_DIR):
	mkdir -p $@

$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/soc/sw/bsp/%.S | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/soc/sw/bsp/lib/%.c | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/soc/sw/platform/%.c | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/soc/sw/apps/qwen25_mqr4_smoke/%.c | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/driver/src/%.c | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@

$(ELF): $(OBJECTS) $(PROJECT_ROOT)/soc/sw/bsp/npu_smoke.ld
	$(CC) $(CFLAGS) $(OBJECTS) $(LDFLAGS) -lgcc -o $@
	$(OBJDUMP) -d $@ > $(TARGET).dump

$(VERILOG_IMAGE): $(ELF)
	$(OBJCOPY) -O verilog $< $@

$(ITCM_IMAGE) $(DTCM_IMAGE) &: $(VERILOG_IMAGE)
	$(PYTHON) $(PROJECT_ROOT)/soc/tools/elf_verilog_to_tcm.py \
		--input $(VERILOG_IMAGE) --itcm $(ITCM_IMAGE) --dtcm $(DTCM_IMAGE)

clean:
	rm -rf $(BUILD_DIR)
