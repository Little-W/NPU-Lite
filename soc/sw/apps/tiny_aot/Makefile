.DEFAULT_GOAL := all
PROJECT_ROOT := $(abspath ../../../..)
BUILD_DIR := $(CURDIR)/build
TOOLCHAIN_ROOT ?= /media/proj_tmp/alkaid_simulator/deps/software-level/bin/gcc_open
CROSS_COMPILE ?= $(TOOLCHAIN_ROOT)/bin/riscv64-unknown-elf-
CC := $(CROSS_COMPILE)gcc
OBJCOPY := $(CROSS_COMPILE)objcopy
OBJDUMP := $(CROSS_COMPILE)objdump
READELF := $(CROSS_COMPILE)readelf
PYTHON ?= python3
SMOKE_DDR_WORKSPACE ?= 0
GENERATED_DIR := $(CURDIR)/generated
GENERATED_SOURCES := \
	$(GENERATED_DIR)/tvm_static_model_generated.c \
	$(wildcard $(GENERATED_DIR)/npu/*_model.c) \
	$(wildcard $(GENERATED_DIR)/npu/*.generated_entry.c)

TARGET := $(BUILD_DIR)/npu_soc_smoke
ELF := $(TARGET).elf
MAP := $(TARGET).map
VERILOG_IMAGE := $(TARGET).verilog
ITCM_IMAGE := $(TARGET)_itcm.mem
DTCM_IMAGE := $(TARGET)_dtcm.mem

ARCH := rv64im_zicsr
ABI := lp64
CFLAGS := -march=$(ARCH) -mabi=$(ABI) -mcmodel=medany -msmall-data-limit=0 \
	-O2 -g -std=c11 -DNPU_SMOKE_DDR_WORKSPACE=$(SMOKE_DDR_WORKSPACE) -ffreestanding -fno-builtin -fno-common \
	-ffunction-sections -fdata-sections -Wall -Wextra -Werror \
	-I$(PROJECT_ROOT)/driver/include \
	-I$(PROJECT_ROOT)/soc/sw/bsp/include \
	-I$(PROJECT_ROOT)/soc/sw/platform \
	-I$(GENERATED_DIR) -I$(GENERATED_DIR)/npu
LDFLAGS := -nostartfiles -nostdlib -static \
	-T$(PROJECT_ROOT)/soc/sw/bsp/npu_smoke.ld \
	-Wl,--gc-sections,-Map,$(MAP)
LIBS := -lgcc

SOURCES := \
	$(PROJECT_ROOT)/soc/sw/bsp/npu_smoke_startup.S \
	$(PROJECT_ROOT)/soc/sw/bsp/lib/soc_dma.c \
	$(PROJECT_ROOT)/soc/sw/platform/npu_soc_platform.c \
	$(PROJECT_ROOT)/soc/sw/apps/tiny_aot/aot_smoke.c \
	$(GENERATED_SOURCES) \
	$(PROJECT_ROOT)/driver/src/npu_driver_command.c \
	$(PROJECT_ROOT)/driver/src/npu_driver_device.c \
	$(PROJECT_ROOT)/driver/src/npu_driver_memory.c \
	$(PROJECT_ROOT)/driver/src/npu_driver_runtime.c \
	$(PROJECT_ROOT)/driver/src/npu_direct_panel.c \
	$(PROJECT_ROOT)/driver/src/npu_packed_int4.c
OBJECTS := $(addprefix $(BUILD_DIR)/,$(notdir $(SOURCES:.c=.o)))
OBJECTS := $(OBJECTS:.S=.o)

.PHONY: FORCE
FORCE:

$(BUILD_DIR)/config.txt: FORCE | $(BUILD_DIR)
	@printf '%s\n' '$(CFLAGS)' > $@.tmp
	@if test -r $@ && cmp -s $@.tmp $@; then rm -f $@.tmp; else mv -f $@.tmp $@; fi

$(OBJECTS): $(BUILD_DIR)/config.txt

.PHONY: all clean check-toolchain generated-check generate layout-check
all: generated-check $(ITCM_IMAGE) $(DTCM_IMAGE) layout-check

generated-check:
	@test -f $(GENERATED_DIR)/tvm_static_model_generated.c
	@test -n "$(wildcard $(GENERATED_DIR)/npu/*_model.c)"
	@test -n "$(wildcard $(GENERATED_DIR)/npu/*.generated_entry.c)"

generate:
	$(PYTHON) $(CURDIR)/generate_model.py $(GENERATED_DIR)

check-toolchain:
	@test -x $(CC) || { \
		echo "missing $(CC)" >&2; \
		echo "extract the pinned offline toolchain into $(TOOLCHAIN_ROOT)" >&2; \
		exit 1; \
	}

$(BUILD_DIR):
	mkdir -p $@

$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/soc/sw/bsp/%.S | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/soc/sw/platform/%.c | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/soc/sw/bsp/lib/%.c | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/soc/sw/apps/tiny_aot/%.c | $(BUILD_DIR) check-toolchain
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
	$(READELF) -S -l $@ > $(TARGET).layout

$(VERILOG_IMAGE): $(ELF)
	$(OBJCOPY) -O verilog $< $@

$(ITCM_IMAGE) $(DTCM_IMAGE) &: $(VERILOG_IMAGE)
	$(PYTHON) $(PROJECT_ROOT)/soc/tools/elf_verilog_to_tcm.py \
		--input $(VERILOG_IMAGE) \
		--itcm $(ITCM_IMAGE) --dtcm $(DTCM_IMAGE)

layout-check: $(ELF)
	@$(READELF) -s $(ELF) | grep -Eq \
		'80106000[[:space:]].*__npu_dma_start'
	@$(READELF) -s $(ELF) | grep -Eq \
		'8010e000[[:space:]].*__npu_dma_end'

clean:
	rm -rf $(BUILD_DIR)
