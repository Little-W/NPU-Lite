CC ?= cc
PYTHON ?= conda run -n tf_2_18 python
MODEL_PROFILE ?= large
MODEL_DTYPE ?= int8
INT4_FRACTION_BITS ?= 2
INT8_FRACTION_BITS ?= 5
INT16_FRACTION_BITS ?= 8

ifeq ($(filter $(MODEL_DTYPE),int4 int8 int16),)
$(error MODEL_DTYPE must be int4, int8, or int16)
endif

ifeq ($(MODEL_DTYPE),int4)
DEFAULT_FRACTION_BITS := $(INT4_FRACTION_BITS)
else ifeq ($(MODEL_DTYPE),int16)
DEFAULT_FRACTION_BITS := $(INT16_FRACTION_BITS)
else
DEFAULT_FRACTION_BITS := $(INT8_FRACTION_BITS)
endif
FRACTION_BITS ?= $(DEFAULT_FRACTION_BITS)
L1_BASE ?= 0x1000
L1_BYTES ?= 1048576
DDR_BYTES ?= 2097152
MODEL_DDR_STORAGE_BYTES ?=
MODEL_MEMORY_CONFIG_HEADER ?=
MODEL_MEMORY_CONFIG_DEP := $(if $(strip $(MODEL_MEMORY_CONFIG_HEADER)),\
	$(MODEL_MEMORY_CONFIG_HEADER))

NPU_ROOT := ../../..
COMPILER_DIR := $(NPU_ROOT)/compiler
DRIVER_DIR := $(NPU_ROOT)/driver
CMODEL_DIR := ../..
BACKEND_DIR := ../common

BUILD_DIR ?= $(if $(filter int8,$(MODEL_DTYPE)),build,build-$(MODEL_DTYPE)-q$(FRACTION_BITS))
GENERATED_DIR := $(BUILD_DIR)/generated
MODEL := $(BUILD_DIR)/model.keras
FIXTURE := $(GENERATED_DIR)/large_transformer_fixture.h
MODEL_REPORT := $(GENERATED_DIR)/model_report.json
GENERATED_HEADER := $(GENERATED_DIR)/model_model.h
GENERATED_SOURCE := $(GENERATED_DIR)/model_model.c
MANIFEST := $(GENERATED_DIR)/model.manifest.json
COMPILE_REPORT := $(GENERATED_DIR)/compile_summary.json
RESULT_JSON := $(BUILD_DIR)/large_transformer_e2e_result.json
E2E_LOG := $(BUILD_DIR)/large_transformer_e2e.log
RUNNER := $(BUILD_DIR)/large_transformer_infer
RTL_FIXTURE_DIR ?= $(BUILD_DIR)/rtl_fixture
RTL_FIXTURE_FILES := \
	$(RTL_FIXTURE_DIR)/commands.hex \
	$(RTL_FIXTURE_DIR)/batches.hex \
	$(RTL_FIXTURE_DIR)/weights.hex \
	$(RTL_FIXTURE_DIR)/input.hex \
	$(RTL_FIXTURE_DIR)/expected_encoder.hex \
	$(RTL_FIXTURE_DIR)/expected_logits.hex \
	$(RTL_FIXTURE_DIR)/manifest.json

MODEL_COMPILER := $(COMPILER_DIR)/npu_model_compiler.py
MODEL_ARTIFACTS := $(COMPILER_DIR)/model_artifacts.py
ASSEMBLER := $(COMPILER_DIR)/npu_assembler.py
CONV_LOWERING := $(COMPILER_DIR)/conv_lowering.py
L1_MEMORY_SCHEDULER := $(COMPILER_DIR)/l1_memory_scheduler.py
MATRIX_SCHEDULER := $(COMPILER_DIR)/matrix_outer_product.py
FRONTEND_SOURCES := $(wildcard $(COMPILER_DIR)/frontends/*.py)
RTL_FIXTURE_VALIDATOR := \
	$(NPU_ROOT)/rtl/tb/models/run_large_transformer_e2e.py
DRIVER_LIB := $(DRIVER_DIR)/build/libnpu_driver.a
CMODEL_LIB := $(CMODEL_DIR)/build/libnpu_cmodel.a
DRIVER_SOURCES := $(DRIVER_DIR)/Makefile \
	$(wildcard $(DRIVER_DIR)/include/*.h) \
	$(wildcard $(DRIVER_DIR)/src/*.c)
CMODEL_SOURCES := $(CMODEL_DIR)/Makefile \
	$(wildcard $(CMODEL_DIR)/include/*.h) \
	$(wildcard $(CMODEL_DIR)/src/*.c)

CPPFLAGS := -I. -I$(DRIVER_DIR)/include -I$(CMODEL_DIR)/include \
	-I$(BACKEND_DIR) -I$(GENERATED_DIR)
ifneq ($(strip $(MODEL_DDR_STORAGE_BYTES)),)
CPPFLAGS += -DMODEL_DDR_BYTES=$(MODEL_DDR_STORAGE_BYTES)u
endif
ifneq ($(strip $(MODEL_MEMORY_CONFIG_HEADER)),)
CPPFLAGS += \
	-DMODEL_MODEL_MEMORY_CONFIG_HEADER=\"$(MODEL_MEMORY_CONFIG_HEADER)\"
endif
CFLAGS ?= -std=c11 -O2 -g -Wall -Wextra -Werror -Wpedantic \
	-fno-fast-math -ffp-contract=off -fexcess-precision=standard
LDFLAGS ?= -no-pie
LDLIBS ?= -lm
COMPILER_FLAGS := --model-dtype $(MODEL_DTYPE) \
	--fraction-bits $(FRACTION_BITS) \
	--l1-base $(L1_BASE) --l1-bytes $(L1_BYTES) \
	--ddr-bytes $(DDR_BYTES) --task-entries 8 \
	--mt 8 --kt 16 --nt 8 --emit-raw

.PHONY: all model compile check test rtl-fixture report static-check clean
.DELETE_ON_ERROR:

all: test

$(BUILD_DIR):
	mkdir -p $@

$(GENERATED_DIR):
	mkdir -p $@

$(MODEL) $(FIXTURE) $(MODEL_REPORT) &: build_model.py | $(BUILD_DIR) $(GENERATED_DIR)
	$(PYTHON) build_model.py \
		--model $(MODEL) \
		--fixture $(FIXTURE) \
		--report $(MODEL_REPORT) \
		--profile $(MODEL_PROFILE) \
		--model-dtype $(MODEL_DTYPE) \
		--fraction-bits $(FRACTION_BITS)

$(GENERATED_HEADER) $(GENERATED_SOURCE) $(MANIFEST) &: $(MODEL) Makefile $(MODEL_COMPILER) \
	$(MODEL_ARTIFACTS) $(ASSEMBLER) $(CONV_LOWERING) \
	$(L1_MEMORY_SCHEDULER) $(MATRIX_SCHEDULER) $(FRONTEND_SOURCES) | $(GENERATED_DIR)
	$(PYTHON) $(MODEL_COMPILER) $(MODEL) \
		--output-dir $(GENERATED_DIR) $(COMPILER_FLAGS)

$(COMPILE_REPORT): summarize_compile.py $(MODEL_REPORT) $(MANIFEST)
	$(PYTHON) summarize_compile.py \
		--model-report $(MODEL_REPORT) \
		--manifest $(MANIFEST) \
		--output $@

$(DRIVER_LIB): $(DRIVER_SOURCES)
	$(MAKE) -C $(DRIVER_DIR) BUILD_DIR=build build/libnpu_driver.a

$(CMODEL_LIB): $(CMODEL_SOURCES)
	$(MAKE) -C $(CMODEL_DIR) BUILD_DIR=build build/libnpu_cmodel.a

$(RUNNER): model_runner.c \
	$(BACKEND_DIR)/cmodel_driver_backend.c \
	$(BACKEND_DIR)/cmodel_driver_backend.h \
	$(MODEL_MEMORY_CONFIG_DEP) \
	$(FIXTURE) $(GENERATED_HEADER) $(GENERATED_SOURCE) \
	$(DRIVER_LIB) $(CMODEL_LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) \
		model_runner.c \
		$(BACKEND_DIR)/cmodel_driver_backend.c \
		$(GENERATED_SOURCE) \
		$(DRIVER_LIB) $(CMODEL_LIB) \
		$(LDFLAGS) $(LDLIBS) -o $@

model: $(MODEL) $(FIXTURE) $(MODEL_REPORT)

compile: $(GENERATED_HEADER) $(GENERATED_SOURCE) $(MANIFEST) \
	$(COMPILE_REPORT)

check: compile
	$(PYTHON) $(MODEL_COMPILER) $(MODEL) \
		--output-dir $(GENERATED_DIR) $(COMPILER_FLAGS) --check
	test -s $(GENERATED_HEADER)
	test -s $(GENERATED_SOURCE)
	test -s $(MANIFEST)
	test -s $(COMPILE_REPORT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -fsyntax-only $(GENERATED_SOURCE)

test: check $(RUNNER)
	$(RM) $(RESULT_JSON) $(E2E_LOG)
	status=0; \
	LARGE_TRANSFORMER_RESULT=$(RESULT_JSON) $(RUNNER) > $(E2E_LOG) 2>&1 || status=$$?; \
	cat $(E2E_LOG); \
	test $$status -eq 0
	test -s $(RESULT_JSON)

rtl-fixture: check $(RUNNER)
	mkdir -p $(RTL_FIXTURE_DIR)
	$(RM) $(RESULT_JSON) $(E2E_LOG) $(RTL_FIXTURE_FILES)
	status=0; \
	LARGE_TRANSFORMER_RESULT=$(RESULT_JSON) \
	LARGE_TRANSFORMER_RTL_DIR=$(RTL_FIXTURE_DIR) \
	$(RUNNER) > $(E2E_LOG) 2>&1 || status=$$?; \
	cat $(E2E_LOG); \
	test $$status -eq 0
	test -s $(RESULT_JSON)
	for fixture in $(RTL_FIXTURE_FILES); do test -s $$fixture; done

report: $(MODEL_REPORT) $(COMPILE_REPORT)
	$(PYTHON) -m json.tool $(MODEL_REPORT)
	$(PYTHON) -m json.tool $(COMPILE_REPORT)
	if test -f $(RESULT_JSON); then \
		$(PYTHON) -m json.tool $(RESULT_JSON); \
	fi

static-check:
	python3 -m py_compile build_model.py summarize_compile.py \
		$(RTL_FIXTURE_VALIDATOR)

clean:
	rm -rf $(BUILD_DIR)
