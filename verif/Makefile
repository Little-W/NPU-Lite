NPU_ROOT ?= /home/etc/FPGA/Transformer_NPU
VERIF_ROOT := $(abspath .)
TEMP_ROOT := $(NPU_ROOT)/.work/tmp
$(shell mkdir -p "$(TEMP_ROOT)")
export TMPDIR := $(TEMP_ROOT)
export TMP := $(TEMP_ROOT)
export TEMP := $(TEMP_ROOT)
export SNPS_VCS_TMPDIR := $(TEMP_ROOT)
CMODEL_DIR := $(NPU_ROOT)/cmodel
CMODEL_LIB := $(CMODEL_DIR)/build/libnpu_cmodel.a
REFERENCE_RUNNER := build/npu_cmodel_reference_runner
GENERATOR := models/generate_npu_model_e2e.py
MODEL_NAMES := transformer rnn gru lstm cnn finite_l1_exchange
TVM_MODEL_NAMES := transformer rnn gru lstm cnn direct_gemm
TVM_FIXTURE_ROOT := $(NPU_ROOT)/.work/tvm_model_rtl/fixtures
TVM_UVM_ARTIFACT_ROOT := $(NPU_ROOT)/.work/tvm_model_rtl/uvm_artifacts
TVM_UVM_GENERATOR := models/generate_tvm_uvm_artifacts.py
BMS ?= bms
BMS_FLAGS ?= --lxc-run -c -s 1
TEST_ROOT := $(VERIF_ROOT)/test_lib/axi

.PHONY: all cmodel-lib artifacts generator-test lint finite-l1-dma-e2e \
	finite-l1-model-e2e transformer-e2e rnn-e2e gru-e2e lstm-e2e \
	cnn-e2e model-e2e clean

.PHONY: tvm-uvm-artifacts \
	tvm-uvm-transformer-e2e tvm-uvm-rnn-e2e tvm-uvm-gru-e2e \
	tvm-uvm-lstm-e2e tvm-uvm-cnn-e2e tvm-uvm-direct-gemm-e2e \
	tvm-uvm-model-e2e FORCE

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
	$(MAKE) -C "$(NPU_ROOT)/rtl" lint

finite-l1-dma-e2e:
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_finite_l1_dma/npu_finite_l1_dma \
		$(BMS_FLAGS) -w root_tvip_finite_l1_dma

finite-l1-model-e2e: generated_models/finite_l1_exchange/.stamp
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_finite_l1_model/npu_finite_l1_model \
		$(BMS_FLAGS) -w root_tvip_finite_l1_model

transformer-e2e: generated_models/transformer/.stamp
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_transformer_e2e/npu_transformer_e2e \
		$(BMS_FLAGS) -w root_tvip_transformer

rnn-e2e: generated_models/rnn/.stamp
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_rnn_e2e/npu_rnn_e2e \
		$(BMS_FLAGS) -w root_tvip_rnn

gru-e2e: generated_models/gru/.stamp
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_gru_e2e/npu_gru_e2e \
		$(BMS_FLAGS) -w root_tvip_gru

lstm-e2e: generated_models/lstm/.stamp
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_lstm_e2e/npu_lstm_e2e \
		$(BMS_FLAGS) -w root_tvip_lstm

cnn-e2e: generated_models/cnn/.stamp
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_cnn_e2e/npu_cnn_e2e \
		$(BMS_FLAGS) -w root_tvip_cnn

model-e2e: finite-l1-model-e2e transformer-e2e rnn-e2e gru-e2e \
	lstm-e2e cnn-e2e

tvm-uvm-artifacts: $(TVM_MODEL_NAMES:%=$(TVM_UVM_ARTIFACT_ROOT)/%/.stamp)

FORCE:

$(TVM_UVM_ARTIFACT_ROOT)/%/.stamp: FORCE $(TVM_UVM_GENERATOR)
	$(MAKE) -C "$(NPU_ROOT)/rtl" tvm-model-fixture-$*
	PYTHONDONTWRITEBYTECODE=1 python3 $(TVM_UVM_GENERATOR) \
		--fixture-dir "$(TVM_FIXTURE_ROOT)/$*" \
		--output-dir "$(TVM_UVM_ARTIFACT_ROOT)/$*"
	touch $@

tvm-uvm-transformer-e2e: $(TVM_UVM_ARTIFACT_ROOT)/transformer/.stamp
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_tvm_transformer_e2e/npu_tvm_transformer_e2e \
		$(BMS_FLAGS) -w root_tvip_tvm_transformer

tvm-uvm-rnn-e2e: $(TVM_UVM_ARTIFACT_ROOT)/rnn/.stamp
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_tvm_rnn_e2e/npu_tvm_rnn_e2e \
		$(BMS_FLAGS) -w root_tvip_tvm_rnn

tvm-uvm-gru-e2e: $(TVM_UVM_ARTIFACT_ROOT)/gru/.stamp
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_tvm_gru_e2e/npu_tvm_gru_e2e \
		$(BMS_FLAGS) -w root_tvip_tvm_gru

tvm-uvm-lstm-e2e: $(TVM_UVM_ARTIFACT_ROOT)/lstm/.stamp
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_tvm_lstm_e2e/npu_tvm_lstm_e2e \
		$(BMS_FLAGS) -w root_tvip_tvm_lstm

tvm-uvm-cnn-e2e: $(TVM_UVM_ARTIFACT_ROOT)/cnn/.stamp
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_tvm_cnn_e2e/npu_tvm_cnn_e2e \
		$(BMS_FLAGS) -w root_tvip_tvm_cnn

tvm-uvm-direct-gemm-e2e: $(TVM_UVM_ARTIFACT_ROOT)/direct_gemm/.stamp
	BMS_USE_DTL=0 $(BMS) \
		$(TEST_ROOT)/npu_tvm_direct_gemm_e2e/npu_tvm_direct_gemm_e2e \
		$(BMS_FLAGS) -w root_tvip_tvm_direct_gemm

tvm-uvm-model-e2e: tvm-uvm-transformer-e2e tvm-uvm-rnn-e2e \
	tvm-uvm-gru-e2e tvm-uvm-lstm-e2e tvm-uvm-cnn-e2e \
	tvm-uvm-direct-gemm-e2e

clean:
	$(RM) -r build generated_models
