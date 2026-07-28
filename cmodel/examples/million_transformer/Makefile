BASE_DIR := ../large_transformer
MILLION_BUILD_DIR := $(abspath build)
MILLION_RTL_FIXTURE_DIR ?= $(MILLION_BUILD_DIR)/rtl_fixture

.PHONY: all model compile check test rtl-fixture report static-check clean

all: test

model compile check test report static-check:
	$(MAKE) -C $(BASE_DIR) $@ \
		BUILD_DIR=$(MILLION_BUILD_DIR) \
		MODEL_PROFILE=million

rtl-fixture:
	$(MAKE) -C $(BASE_DIR) $@ \
		BUILD_DIR=$(MILLION_BUILD_DIR) \
		RTL_FIXTURE_DIR=$(MILLION_RTL_FIXTURE_DIR) \
		MODEL_PROFILE=million

clean:
	$(MAKE) -C $(BASE_DIR) clean \
		BUILD_DIR=$(MILLION_BUILD_DIR) \
		MODEL_PROFILE=million
