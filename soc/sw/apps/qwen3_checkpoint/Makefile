PROJECT_ROOT := $(abspath ../../../..)
BUILD_DIR := $(CURDIR)/build
TOOLCHAIN_ROOT ?= /media/proj_tmp/alkaid_simulator/deps/software-level/bin/gcc_open
CROSS_COMPILE ?= $(TOOLCHAIN_ROOT)/bin/riscv64-unknown-elf-
CC := $(CROSS_COMPILE)gcc
OBJCOPY := $(CROSS_COMPILE)objcopy
OBJDUMP := $(CROSS_COMPILE)objdump
PYTHON ?= python3
QWEN3_PACKAGE ?= $(PROJECT_ROOT)/.work/qwen3_int4/qwen3_mixed_group32.npu
GENERATED_DIR := $(CURDIR)/generated
GENERATED_SOURCES := \
	$(GENERATED_DIR)/qwen3_q_checkpoint_model_static_aot.c \
	$(wildcard $(GENERATED_DIR)/npu/*_model.c) \
	$(wildcard $(GENERATED_DIR)/npu/*.tvm_entry.c)

TARGET := $(BUILD_DIR)/qwen3_checkpoint
ELF := $(TARGET).elf
MAP := $(TARGET).map
VERILOG_IMAGE := $(TARGET).verilog
ITCM_IMAGE := $(TARGET)_itcm.mem
DTCM_IMAGE := $(TARGET)_dtcm.mem

ARCH := rv64im_zicsr
ABI := lp64
CFLAGS := -march=$(ARCH) -mabi=$(ABI) -mcmodel=medany -msmall-data-limit=0 \
	-O2 -g -std=c11 -ffreestanding -fno-builtin -fno-common \
	-ffunction-sections -fdata-sections -Wall -Wextra -Werror \
	-I$(PROJECT_ROOT)/driver/include \
	-I$(PROJECT_ROOT)/soc/sw/bsp/include \
	-I$(PROJECT_ROOT)/soc/sw/platform \
	-I$(GENERATED_DIR) -I$(GENERATED_DIR)/npu
LDFLAGS := -nostartfiles -nostdlib -static \
	-T$(PROJECT_ROOT)/soc/sw/bsp/npu_smoke.ld \
	-Wl,--gc-sections,-Map,$(MAP)
LIBS := -lm -lgcc

SOURCES := \
	$(PROJECT_ROOT)/soc/sw/bsp/npu_smoke_startup.S \
	$(PROJECT_ROOT)/soc/sw/platform/npu_soc_platform.c \
	$(PROJECT_ROOT)/soc/sw/apps/qwen3_checkpoint/qwen3_checkpoint.c \
	$(GENERATED_SOURCES) \
	$(PROJECT_ROOT)/driver/src/npu_driver_command.c \
	$(PROJECT_ROOT)/driver/src/npu_driver_device.c \
	$(PROJECT_ROOT)/driver/src/npu_driver_memory.c \
	$(PROJECT_ROOT)/driver/src/npu_driver_runtime.c \
	$(PROJECT_ROOT)/driver/src/npu_direct_panel.c \
	$(PROJECT_ROOT)/driver/src/npu_packed_int4.c \
	$(PROJECT_ROOT)/driver/src/npu_tvm_runtime.c
OBJECTS := $(addprefix $(BUILD_DIR)/,$(notdir $(SOURCES:.c=.o)))
OBJECTS := $(OBJECTS:.S=.o)

.PHONY: all clean check-toolchain generated-check generate layout-check
all: generated-check $(ITCM_IMAGE) $(DTCM_IMAGE) layout-check

generated-check:
	@test -f $(GENERATED_DIR)/qwen3_q_checkpoint_model_static_aot.c
	@test -n "$(wildcard $(GENERATED_DIR)/npu/*_model.c)"
	@test -n "$(wildcard $(GENERATED_DIR)/npu/*.tvm_entry.c)"

generate:
	$(PYTHON) $(CURDIR)/generate_q_projection.py \
		--package $(QWEN3_PACKAGE) --output $(GENERATED_DIR)

check-toolchain:
	@test -x $(CC) || { \
		echo "missing $(CC)" >&2; \
		echo "set CROSS_COMPILE to a RISC-V bare-metal toolchain prefix" >&2; \
		exit 1; \
	}

$(BUILD_DIR):
	mkdir -p $@

$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/soc/sw/bsp/%.S | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/soc/sw/apps/qwen3_checkpoint/%.c | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/soc/sw/platform/%.c | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(GENERATED_DIR)/%.c | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(GENERATED_DIR)/npu/%.c | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/driver/src/%.c | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@

$(ELF): $(OBJECTS) $(PROJECT_ROOT)/soc/sw/bsp/npu_smoke.ld
	$(CC) $(CFLAGS) $(OBJECTS) $(LDFLAGS) $(LIBS) -o $@
	$(OBJDUMP) -d $@ > $(TARGET).dump
	$(CROSS_COMPILE)readelf -S -l $@ > $(TARGET).layout

$(VERILOG_IMAGE): $(ELF)
	$(OBJCOPY) -O verilog $< $@

$(ITCM_IMAGE) $(DTCM_IMAGE) &: $(VERILOG_IMAGE)
	$(PYTHON) $(PROJECT_ROOT)/soc/tools/elf_verilog_to_tcm.py \
		--input $(VERILOG_IMAGE) \
		--itcm $(ITCM_IMAGE) --dtcm $(DTCM_IMAGE)

layout-check: $(ELF)
	@$(CROSS_COMPILE)readelf -l $(ELF) | grep -q '0x0000000080000000'
	@$(CROSS_COMPILE)readelf -l $(ELF) | grep -q '0x000000008010e000'

clean:
	rm -rf $(BUILD_DIR)
