CC ?= cc
PYTHON ?= python3

NPU_DIR := ../../..
COMPILER_DIR := $(NPU_DIR)/compiler/traditional
DRIVER_DIR := $(NPU_DIR)/driver
CMODEL_DIR := ../..
COMMON_DIR := ../common
BUILD_DIR ?= build
GENERATED_DIR := $(BUILD_DIR)/generated
MODEL_SOURCE := model.json
MODEL_HEADER := $(GENERATED_DIR)/model_model.h
MODEL_C := $(GENERATED_DIR)/model_model.c
COMPILE_STAMP := $(GENERATED_DIR)/.compile.stamp
DRIVER_LIB := $(DRIVER_DIR)/build/libnpu_driver.a
CMODEL_LIB := $(CMODEL_DIR)/build/libnpu_cmodel.a
RUN_A := $(BUILD_DIR)/run_base_a
RUN_B := $(BUILD_DIR)/run_base_b
RESULT_A := $(BUILD_DIR)/result_a.txt
RESULT_B := $(BUILD_DIR)/result_b.txt

CPPFLAGS := -I$(DRIVER_DIR)/include -I$(CMODEL_DIR)/include \
	-I$(COMMON_DIR) -I$(GENERATED_DIR) -I.
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic
LDLIBS := -lm

.PHONY: test clean

$(GENERATED_DIR):
	mkdir -p $@

$(COMPILE_STAMP): $(MODEL_SOURCE) \
	$(COMPILER_DIR)/npu_model_compiler.py \
	$(COMPILER_DIR)/model_artifacts.py \
	$(COMPILER_DIR)/npu_assembler.py \
	$(COMPILER_DIR)/l1_memory_scheduler.py | $(GENERATED_DIR)
	$(PYTHON) $(COMPILER_DIR)/npu_model_compiler.py \
		$(MODEL_SOURCE) --output-dir $(GENERATED_DIR)
	touch $@

$(MODEL_HEADER) $(MODEL_C): $(COMPILE_STAMP)

$(DRIVER_LIB):
	$(MAKE) -C $(DRIVER_DIR) build/libnpu_driver.a

$(CMODEL_LIB):
	$(MAKE) -C $(CMODEL_DIR) build/libnpu_cmodel.a

$(RUN_A): model_runner.c memory_base_a.h \
	$(COMMON_DIR)/cmodel_driver_backend.c \
	$(COMMON_DIR)/cmodel_driver_backend.h $(MODEL_HEADER) $(MODEL_C) \
	$(DRIVER_LIB) $(CMODEL_LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) \
		-DMODEL_MODEL_MEMORY_CONFIG_HEADER=\"memory_base_a.h\" \
		model_runner.c $(COMMON_DIR)/cmodel_driver_backend.c \
		$(MODEL_C) $(DRIVER_LIB) $(CMODEL_LIB) \
		$(LDLIBS) -o $@

$(RUN_B): model_runner.c memory_base_b.h \
	$(COMMON_DIR)/cmodel_driver_backend.c \
	$(COMMON_DIR)/cmodel_driver_backend.h $(MODEL_HEADER) $(MODEL_C) \
	$(DRIVER_LIB) $(CMODEL_LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) \
		-DMODEL_MODEL_MEMORY_CONFIG_HEADER=\"memory_base_b.h\" \
		model_runner.c $(COMMON_DIR)/cmodel_driver_backend.c \
		$(MODEL_C) $(DRIVER_LIB) $(CMODEL_LIB) \
		$(LDLIBS) -o $@

$(RESULT_A): $(RUN_A)
	$(RUN_A) > $@

$(RESULT_B): $(RUN_B)
	$(RUN_B) > $@

test: $(RESULT_A) $(RESULT_B)
	cmp $(RESULT_A) $(RESULT_B)
	grep '^PASS command_hash=' $(RESULT_A)

clean:
	rm -rf $(BUILD_DIR)
