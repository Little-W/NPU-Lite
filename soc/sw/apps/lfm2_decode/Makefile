PROJECT_ROOT := $(abspath ../../../..)
BUILD_DIR ?= $(CURDIR)/build
GENERATED_DIR ?= $(CURDIR)/generated
TOOLCHAIN_ROOT ?= /media/proj_tmp/alkaid_simulator/deps/software-level/bin/gcc_open
CROSS_COMPILE ?= $(TOOLCHAIN_ROOT)/bin/riscv64-unknown-elf-
CC := $(CROSS_COMPILE)gcc
OBJCOPY := $(CROSS_COMPILE)objcopy
OBJDUMP := $(CROSS_COMPILE)objdump
PYTHON ?= python3

# These are deployment artifacts, not ELF inputs.  The external DDR loader or
# SoC testbench maps them at the addresses described by LFM2_DDR_LAYOUT.
LFM2_DECODE_ARTIFACT ?= $(PROJECT_ROOT)/.work/lfm2_decode/lfm2_static_decode_token.artifact.json
LFM2_DDR_LAYOUT ?= $(PROJECT_ROOT)/.work/lfm2_decode/lfm2_soc_ddr_layout.json
LFM2_STREAMING_DIR ?= $(dir $(LFM2_DECODE_ARTIFACT))
# Leave both variables empty for the existing one-position smoke image.  A
# bounded multi-position stream is only enabled when the package manifest and
# the C selector emitted from that exact manifest are supplied together.
LFM2_STATIC_POSITION_PACKAGE ?=
LFM2_STATIC_POSITION_DISPATCH_DIR ?=
RUNNER_GENERATOR := $(PROJECT_ROOT)/compiler/tvm_backend/lfm2_soc_decode_runner.py
POSITION_CONTRACT_CHECKER := $(PROJECT_ROOT)/soc/tools/lfm2_static_position_app_contract.py
GENERATED_STAMP := $(GENERATED_DIR)/.generated.stamp
GENERATED_SOURCES := \
	$(GENERATED_DIR)/lfm2_350m_decode_soc_runner.c \
	$(GENERATED_DIR)/lfm2_350m_decode_soc_package.c \
	$(GENERATED_DIR)/lfm2_350m_decode_token_stream.c

ifneq ($(strip $(LFM2_STATIC_POSITION_PACKAGE)),)
ifeq ($(strip $(LFM2_STATIC_POSITION_DISPATCH_DIR)),)
$(error LFM2_STATIC_POSITION_DISPATCH_DIR is required with LFM2_STATIC_POSITION_PACKAGE)
endif
POSITION_DISPATCH_HEADER := $(LFM2_STATIC_POSITION_DISPATCH_DIR)/lfm2_350m_static_position_dispatch.h
POSITION_DISPATCH_SOURCE := $(LFM2_STATIC_POSITION_DISPATCH_DIR)/lfm2_350m_static_position_dispatch.c
POSITION_DISPATCH_ENABLED := 1
CFLAGS_POSITION_DISPATCH := -DLFM2_STATIC_POSITION_DISPATCH=1 -I$(LFM2_STATIC_POSITION_DISPATCH_DIR)
else
ifneq ($(strip $(LFM2_STATIC_POSITION_DISPATCH_DIR)),)
$(error LFM2_STATIC_POSITION_PACKAGE is required with LFM2_STATIC_POSITION_DISPATCH_DIR)
endif
POSITION_DISPATCH_ENABLED := 0
endif

TARGET := $(BUILD_DIR)/lfm2_decode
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
	-I$(PROJECT_ROOT)/driver/include \
	-I$(PROJECT_ROOT)/soc/sw/bsp/include \
	-I$(PROJECT_ROOT)/soc/sw/platform -I$(GENERATED_DIR) \
	$(CFLAGS_POSITION_DISPATCH) $(EXTRA_CFLAGS)
LDFLAGS := -nostartfiles -nostdlib -static \
	-T$(PROJECT_ROOT)/soc/sw/bsp/npu_smoke.ld \
	-Wl,--gc-sections,-Map,$(MAP)
LIBS := -lgcc

SOURCES := \
	$(PROJECT_ROOT)/soc/sw/bsp/npu_smoke_startup.S \
	$(PROJECT_ROOT)/soc/sw/bsp/lib/uart.c \
	$(PROJECT_ROOT)/soc/sw/platform/npu_soc_platform.c \
	$(CURDIR)/lfm2_decode.c \
	$(GENERATED_SOURCES) \
	$(PROJECT_ROOT)/driver/src/npu_driver_command.c \
	$(PROJECT_ROOT)/driver/src/npu_driver_device.c \
	$(PROJECT_ROOT)/driver/src/npu_driver_memory.c \
	$(PROJECT_ROOT)/driver/src/npu_driver_runtime.c \
	$(POSITION_DISPATCH_SOURCE)
OBJECTS := $(addprefix $(BUILD_DIR)/,$(notdir $(SOURCES:.c=.o)))
OBJECTS := $(OBJECTS:.S=.o)

.PHONY: all clean clean-generated check-toolchain generate generated-check layout-check
all: generated-check $(ITCM_IMAGE) $(DTCM_IMAGE) layout-check

check-toolchain:
	@test -x $(CC) || { echo "missing $(CC)" >&2; exit 1; }

$(GENERATED_STAMP): $(RUNNER_GENERATOR) $(LFM2_DECODE_ARTIFACT) $(LFM2_DDR_LAYOUT) \
	$(LFM2_STREAMING_DIR)/lfm2_350m_decode_token_stream.h \
	$(LFM2_STREAMING_DIR)/lfm2_350m_decode_token_stream.c
	@mkdir -p $(GENERATED_DIR)
	$(PYTHON) $(RUNNER_GENERATOR) \
		--artifact $(LFM2_DECODE_ARTIFACT) \
		--package-layout $(LFM2_DDR_LAYOUT) \
		--streaming-header $(LFM2_STREAMING_DIR)/lfm2_350m_decode_token_stream.h \
		--streaming-source $(LFM2_STREAMING_DIR)/lfm2_350m_decode_token_stream.c \
		--output-dir $(GENERATED_DIR)
	@touch $@

generate: $(GENERATED_STAMP)

generated-check: $(GENERATED_STAMP)
	@test -f $(GENERATED_DIR)/lfm2_350m_decode_soc_runner.h
	@test -f $(GENERATED_DIR)/lfm2_350m_decode_soc_package.h
	@test -f $(GENERATED_DIR)/lfm2_350m_decode_token_stream.h
ifeq ($(POSITION_DISPATCH_ENABLED),1)
	@test -f $(POSITION_DISPATCH_HEADER)
	@test -f $(POSITION_DISPATCH_SOURCE)
	$(PYTHON) $(POSITION_CONTRACT_CHECKER) \
		--manifest $(LFM2_STATIC_POSITION_PACKAGE) \
		--selector-header $(POSITION_DISPATCH_HEADER) \
		--selector-source $(POSITION_DISPATCH_SOURCE) \
		--layout $(LFM2_DDR_LAYOUT) \
		--runner-header $(GENERATED_DIR)/lfm2_350m_decode_soc_runner.h
endif

$(BUILD_DIR):
	mkdir -p $@

$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/soc/sw/bsp/%.S | $(BUILD_DIR) check-toolchain
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(CURDIR)/%.c | $(BUILD_DIR) check-toolchain generated-check
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/soc/sw/platform/%.c | $(BUILD_DIR) check-toolchain generated-check
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/soc/sw/bsp/lib/%.c | $(BUILD_DIR) check-toolchain generated-check
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(PROJECT_ROOT)/driver/src/%.c | $(BUILD_DIR) check-toolchain generated-check
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(GENERATED_DIR)/%.c | $(BUILD_DIR) check-toolchain generated-check
	$(CC) $(CFLAGS) -c $< -o $@

ifeq ($(POSITION_DISPATCH_ENABLED),1)
$(BUILD_DIR)/%.o: $(LFM2_STATIC_POSITION_DISPATCH_DIR)/%.c | $(BUILD_DIR) check-toolchain generated-check
	$(CC) $(CFLAGS) -c $< -o $@
endif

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

clean-generated:
	rm -rf $(GENERATED_DIR)
