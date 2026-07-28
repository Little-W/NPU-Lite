BASE_DIR := ../large_transformer
MATRIX_BUILD_DIR := $(abspath build)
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
