NPU_ROOT ?= /home/etc/FPGA/Transformer_NPU
CMODEL_DIR := $(NPU_ROOT)/cmodel
CMODEL_LIB := $(CMODEL_DIR)/build/libnpu_cmodel.a
REFERENCE_RUNNER := build/npu_cmodel_reference_runner
GENERATOR := models/generate_npu_model_e2e.py
MODEL_NAMES := transformer rnn gru lstm cnn finite_l1_exchange
BMS ?= bms
BMS_FLAGS ?= --lxc-run -w root_tvip -c -s 1
TEST_ROOT := /home/yusen/opt/axi_tvip_test/test_lib/axi

.PHONY: all cmodel-lib artifacts generator-test lint finite-l1-dma-e2e \
	finite-l1-model-e2e transformer-e2e rnn-e2e gru-e2e lstm-e2e \
	cnn-e2e model-e2e clean

all: artifacts

cmodel-lib:
	$(MAKE) -C "$(CMODEL_DIR)" build/libnpu_cmodel.a

build:
	mkdir -p $@

$(REFERENCE_RUNNER): models/npu_cmodel_reference_runner.c \
	cmodel-lib | build
	$(CC) -I"$(CMODEL_DIR)/include" \
		-std=c11 -O2 -Wall -Wextra -Werror -Wpedantic \
		$< "$(CMODEL_LIB)" -lm -o $@

generated_models/%/.stamp: models/%.json \
	models/npu_uvm_memory_config.h $(GENERATOR) \
	$(REFERENCE_RUNNER)
	PYTHONDONTWRITEBYTECODE=1 python3 $(GENERATOR) --model $* \
		--output-dir generated_models/$* \
		--reference-runner $(REFERENCE_RUNNER) \
		--npu-root "$(NPU_ROOT)"
	touch $@

artifacts: $(MODEL_NAMES:%=generated_models/%/.stamp)

generator-test:
	PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
		-s models -p 'test_*.py' -v

lint:
	$(MAKE) -C npu_rtl lint

finite-l1-dma-e2e:
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_finite_l1_dma/npu_finite_l1_dma \
		$(BMS_FLAGS)

finite-l1-model-e2e: generated_models/finite_l1_exchange/.stamp
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_finite_l1_model/npu_finite_l1_model \
		$(BMS_FLAGS)

transformer-e2e: generated_models/transformer/.stamp
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_transformer_e2e/npu_transformer_e2e \
		$(BMS_FLAGS)

rnn-e2e: generated_models/rnn/.stamp
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_rnn_e2e/npu_rnn_e2e \
		$(BMS_FLAGS)

gru-e2e: generated_models/gru/.stamp
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_gru_e2e/npu_gru_e2e \
		$(BMS_FLAGS)

lstm-e2e: generated_models/lstm/.stamp
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_lstm_e2e/npu_lstm_e2e \
		$(BMS_FLAGS)

cnn-e2e: generated_models/cnn/.stamp
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_cnn_e2e/npu_cnn_e2e \
		$(BMS_FLAGS)

model-e2e: finite-l1-model-e2e transformer-e2e rnn-e2e gru-e2e \
	lstm-e2e cnn-e2e

clean:
	$(RM) -r build generated_models
