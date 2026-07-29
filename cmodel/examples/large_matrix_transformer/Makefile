BASE_DIR := ../large_transformer
MODEL_DTYPE ?= int8
INT4_FRACTION_BITS ?= 2
INT8_FRACTION_BITS ?= 5
INT16_FRACTION_BITS ?= 8
ifeq ($(MODEL_DTYPE),int4)
FRACTION_BITS ?= $(INT4_FRACTION_BITS)
else ifeq ($(MODEL_DTYPE),int16)
FRACTION_BITS ?= $(INT16_FRACTION_BITS)
else
FRACTION_BITS ?= $(INT8_FRACTION_BITS)
endif
MATRIX_BUILD_DIR := $(abspath $(if $(filter int8,$(MODEL_DTYPE)),build,build-$(MODEL_DTYPE)-q$(FRACTION_BITS)))
MATRIX_RTL_FIXTURE_DIR ?= $(MATRIX_BUILD_DIR)/rtl_fixture

.PHONY: all model compile check test rtl-fixture report static-check clean

all: test

model compile check test report static-check:
	$(MAKE) -C $(BASE_DIR) $@ \
		BUILD_DIR=$(MATRIX_BUILD_DIR) \
		MODEL_PROFILE=large_matrix

rtl-fixture:
	$(MAKE) -C $(BASE_DIR) $@ \
		BUILD_DIR=$(MATRIX_BUILD_DIR) \
		RTL_FIXTURE_DIR=$(MATRIX_RTL_FIXTURE_DIR) \
		MODEL_PROFILE=large_matrix

clean:
	$(MAKE) -C $(BASE_DIR) clean \
		BUILD_DIR=$(MATRIX_BUILD_DIR) \
		MODEL_PROFILE=large_matrix
