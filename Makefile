PROJECT_ROOT := $(abspath .)
TRADITIONAL_COMPILER_DIR := $(PROJECT_ROOT)/compiler/traditional
TVM_COMPILER_DIR := $(PROJECT_ROOT)/compiler/tvm_backend
PYTHON_ENV_EXECUTABLE := $(shell conda run -n tf_2_18 python -c \
	"import sys; print(sys.executable)" 2>/dev/null | sed -n '/./p' | tail -n 1)
TVM_PYTHON_SITE := $(shell "$(PYTHON_ENV_EXECUTABLE)" -S -c \
	"import sysconfig; print(sysconfig.get_paths()['purelib'])" \
	2>/dev/null | sed -n '/./p' | tail -n 1)
TEMP_ROOT := $(PROJECT_ROOT)/.work/tmp
$(shell mkdir -p "$(TEMP_ROOT)")
export TMPDIR := $(TEMP_ROOT)
export TMP := $(TEMP_ROOT)
export TEMP := $(TEMP_ROOT)

.PHONY: test compiler-test cmodel-test driver-test relocation-test \
	rtl-lint rtl-test million-transformer-test tvm-aot-test \
	qwen3-int4-test qwen3-int8-test qwen3-deploy-package qwen3-chat-build qwen3-chat \
	qwen3-chat-rtl-build qwen3-rtl-sim-test \
	qwen3-rtl-sim-benchmark \
	qwen3-chat-python-build qwen3-chat-python qwen3-chat-force \
	qwen25-int4-test qwen25-deploy-package qwen25-cpu-chat-build qwen25-cpu-chat \
	qwen25-hardware-numerics-test qwen25-backend-parity \
	qwen25-cpu-float-package qwen25-cpu-float-chat \
	qwen25-cpu-float-multiturn-gate qwen25-cpu-quant-multiturn-gate \
	qwen25-cmodel-chat qwen25-cmodel-static-chat qwen25-cmodel-composition-diagnostic \
	qwen25-cmodel-session-chat qwen25-cmodel-session-three-turn \
	qwen25-cpu-open-three-turn \
	qwen25-cmodel-static-position0 qwen25-cmodel-static-decode \
	qwen25-python-gpu-build qwen25-python-gpu qwen25-python-cpu \
	qwen25-native-ir qwen25-awq-cpu-package qwen25-w4a8-calibrate qwen25-cmodel-first-token \
	qwen25-w4a8-channel-calibrate qwen25-channel-smooth-profile \
	qwen25-quant-cpu-first-token \
	qwen25-cmodel-full-token qwen25-cmodel-full-prompt-token \
	qwen25-static-reusable-package qwen25-static-32k-package \
	qwen25-static-prefill-cache-package \
	qwen25-cmodel-32k-dialogue qwen25-promote-32k-package \
	qwen25-soc-staged-package qwen25-soc-first-token qwen25-soc-numeric-package \
	qwen25-soc-numeric-performance-package qwen25-soc-chat-build qwen25-soc-chat \
	qwen25-soc-chat-q25ful2 \
	qwen25-soc-chat-uart-smoke \
	qwen35-native-plan \
	lfm2-reference-chat lfm2-cmodel-chat-build lfm2-cmodel-chat clean

QWEN3_MODEL ?= Qwen/Qwen3-0.6B
QWEN3_ARGS ?= --token-ids 151643 --compare-float --require-top1-match
QWEN3_DEPLOY_ARGS ?=
QWEN3_LINEAR_BITS ?= 4
QWEN3_PACKAGE ?= $(PROJECT_ROOT)/.work/qwen3_int8/qwen3.npu
QWEN3_CHAT_ARGS ?= --backend cmodel --max-new-tokens 1 --max-context-tokens 16
QWEN3_RTL_BENCH_ARGS ?= --rows 32 --inner 1024 --columns 384 --column-block 256
QWEN3_RTL_SIM_THREADS ?= 0
export QWEN3_RTL_SIM_THREADS
QWEN3_CHAT_PYTHON_ARGS ?= --max-new-tokens 8 --max-context-tokens 64
QWEN3_CHAT_PYTHON ?= $(PYTHON_ENV_EXECUTABLE)
QWEN3_CHAT_CXX ?= c++
QWEN3_CHAT_CC ?= cc
QWEN3_CHAT_CXXFLAGS ?= -std=c++17 -O3 -fopenmp -Wall -Wextra -Werror -Wpedantic
QWEN3_CHAT_ARCH_FLAGS ?= -march=native
QWEN3_CHAT_BIN := $(PROJECT_ROOT)/.work/qwen3_int8/qwen3_chat
QWEN3_CHAT_PYTHON_BIN := $(PROJECT_ROOT)/.work/qwen3_int8/qwen3_chat_python
QWEN3_CHAT_CMODEL_LIB := $(PROJECT_ROOT)/.work/qwen3_int8/libqwen3_cmodel.so
QWEN3_CHAT_RTL_SIM_LIB := $(PROJECT_ROOT)/.work/qwen3_int8/libqwen3_rtl_sim.so
QWEN3_CHAT_RTL_SIMV := $(PROJECT_ROOT)/.work/qwen3_int8/qwen3_rtl_simv
QWEN3_CHAT_RTL_SIMV_FGP := $(PROJECT_ROOT)/.work/qwen3_int8/qwen3_rtl_simv_fgp
QWEN3_CHAT_RTL_RUN_SIMV := $(if $(filter-out 0,$(QWEN3_RTL_SIM_THREADS)),$(QWEN3_CHAT_RTL_SIMV_FGP),$(QWEN3_CHAT_RTL_SIMV))
QWEN3_CHAT_C_SOURCES := \
	compiler/tests/tvm_mixed_host_cmodel_platform.c \
	cmodel/examples/common/cmodel_driver_backend.c \
	$(sort $(wildcard driver/src/*.c)) \
	$(sort $(wildcard cmodel/src/*.c))
QWEN3_CHAT_C_HEADERS := $(sort $(wildcard \
	driver/include/*.h driver/src/*.h cmodel/include/*.h cmodel/src/*.h \
	cmodel/examples/common/*.h))

# Qwen2.5-0.5B-Instruct uses the same native package ABI as Qwen3, but has a
# Qwen2 decoder profile (896-wide GQA and no per-head Q/K RMSNorm).  Keep its
# package and each reference executable in an independent work directory so
# a CPU/CModel/SoC result always identifies the exact compiled INT4 artifact.
QWEN25_AWQ_CHECKPOINT ?= $(PROJECT_ROOT)/.work/models/qwen25_awq
# Tokenizer assets are retained without model.safetensors; the only Qwen2.5
# model input is QWEN25_AWQ_CHECKPOINT.
QWEN25_TOKENIZER ?= $(PROJECT_ROOT)/.work/models/qwen25_tokenizer
QWEN25_AWQ_MANIFEST ?= $(PROJECT_ROOT)/.work/qwen2_5_0_5b_int4/qwen25_awq_safetensors_manifest.json
# One authenticated calibration document owns every Linear and Attention
# boundary.  Separate defaults previously allowed the composition and CPU
# reference package to bind different calibration generations.
QWEN25_AWQ_CALIBRATION ?= $(PROJECT_ROOT)/.work/qwen2_5_0_5b_int4/qwen25_w4a8_attention_calibration.json
QWEN25_ATTENTION_CALIBRATION ?= $(QWEN25_AWQ_CALIBRATION)
QWEN25_CALIBRATION_MESSAGES ?=
QWEN25_QUANT_PROFILE ?= llm-w4a8-token-dynamic-mqr4-v20
QWEN25_CHANNEL_CALIBRATION_MESSAGES ?= $(PROJECT_ROOT)/compiler/examples/qwen3_int8/qwen25_w4a8_calibration_corpus.json
QWEN25_CHANNEL_CALIBRATION ?= $(PROJECT_ROOT)/.work/qwen2_5_0_5b_int4/qwen25_w4a8_diverse_channel_stats.json
QWEN25_CHANNEL_SMOOTH_PROFILE ?= $(PROJECT_ROOT)/.work/qwen2_5_0_5b_int4/qwen25_channel_smooth_profile.json
QWEN25_ENABLE_CHANNEL_SMOOTH ?= 0
QWEN25_ACTIVE_CHANNEL_SMOOTH_PROFILE = $(if $(filter 1,$(QWEN25_ENABLE_CHANNEL_SMOOTH)),$(QWEN25_CHANNEL_SMOOTH_PROFILE))
QWEN25_OUTPUT_RECONSTRUCTION_PROFILE ?=
QWEN25_VALIDATION_PYTHON ?= python3
QWEN25_EXPORT_CONTEXT_TOKENS ?= 32768
QWEN25_LM_HEAD_SCALE_COLUMNS ?= 1
QWEN25_EMBEDDING_DTYPE ?= int8
QWEN25_LM_HEAD_BITS ?= 4
QWEN25_ACTIVATION_RESIDUAL_PASSES ?= 1
QWEN25_LM_HEAD_GROUP_PROFILE ?=
QWEN25_LM_HEAD_OUTPUT_DTYPE ?= int16
QWEN25_CHANNEL_SMOOTH_ALPHA ?= 0.5
QWEN25_CHANNEL_SMOOTH_MAX_FACTOR ?= 8.0
QWEN25_NPU_COMPOSITION ?= $(PROJECT_ROOT)/.work/qwen2_5_0_5b_int4/qwen25_awq_w4a8_composition_v8_perchannel_head
# Optional output-aware LM Head correction.  When the calibrated NPZ is
# present, both the CPU exporter and static SoC compositor use the same
# per-vocabulary scale-only correction while preserving W4 codes/zero-points.
QWEN25_LM_HEAD_SCALE_CORRECTION ?= $(PROJECT_ROOT)/.work/qwen2_5_0_5b_int4/nihao_lm_head_scale_correction.npz
QWEN25_ACTIVE_LM_HEAD_SCALE_CORRECTION = $(if $(wildcard $(QWEN25_LM_HEAD_SCALE_CORRECTION)),--lm-head-scale-correction "$(QWEN25_LM_HEAD_SCALE_CORRECTION)",)
QWEN25_PACKAGE ?= $(PROJECT_ROOT)/.work/qwen2_5_0_5b_int4/qwen25_v26_hardware_float_32k.npu
QWEN25_MQR4_PACKAGE ?= $(QWEN25_PACKAGE)
QWEN25_MQR4_QUANT_PROFILE ?= llm-w4a8-token-dynamic-mqr4-v20
QWEN25_FLOAT_CPU_PACKAGE ?= $(PROJECT_ROOT)/.work/qwen2_5_0_5b_int4/qwen25_awq_float_cpu_reference.npu
QWEN25_PRECISION_LOG_DIR ?= $(PROJECT_ROOT)/.work/logs
QWEN25_SOC_ACTIVATIONS ?= $(PROJECT_ROOT)/.work/qwen2_5_0_5b_int4/qwen25_soc_staged_activations_v5.json
QWEN25_SOC_PACKAGE ?= $(PROJECT_ROOT)/.work/qwen2_5_0_5b_int4/qwen25_soc_staged_token_v7.bin
QWEN25_SOC_NUMERIC_PACKAGE ?= $(PROJECT_ROOT)/.work/qwen2_5_0_5b_int4/qwen25_static_numeric_position0.bin
QWEN25_SOC_NUMERIC_EXPECTED_TOKEN ?= 49653
# VU13P chat uses the shared 1024-MAC bank and eight FP32 PV lanes.
# Capacity parameters are part of the path, so compact/expanded binaries cannot be confused.
NPU_MATRIX_PHYSICAL_PE_COUNT ?= 128
NPU_COMPLEX_ONLINE_LANES ?= 8
NPU_AXI_DATA_WIDTH ?= 256
SYSTEM_AXI_DATA_WIDTH ?= 256
QWEN25_SOC_COMPUTE_TAG := npu$(NPU_AXI_DATA_WIDTH)_sys$(SYSTEM_AXI_DATA_WIDTH)_pe$(NPU_MATRIX_PHYSICAL_PE_COUNT)_pv$(NPU_COMPLEX_ONLINE_LANES)
QWEN25_SOC_CHAT_SIMULATOR ?= $(PROJECT_ROOT)/.work/soc_qwen25_interactive_obj_$(QWEN25_SOC_COMPUTE_TAG)/Vtb_npu_rv64_soc_chat
QWEN25_SOC_CHAT_PACKAGE ?= $(QWEN25_STATIC_REUSABLE_PACKAGE)
QWEN25_SOC_CHAT_UART_SMOKE_PACKAGE ?= $(PROJECT_ROOT)/.work/qwen2_5_0_5b_int4/qwen25_static_numeric_position0.bin
QWEN25_SOC_CHAT_CONTEXT_TOKENS ?= 32768
QWEN25_SOC_CHAT_ARGS ?= --max-new-tokens 512 --max-context-tokens $(QWEN25_SOC_CHAT_CONTEXT_TOKENS)
QWEN25_SOC_CHAT_LOG ?= $(PROJECT_ROOT)/.work/logs/qwen25_soc_chat_interactive.log
QWEN35_MODEL ?= $(PROJECT_ROOT)/.work/models/qwen3_5_0_8b
QWEN35_PLAN_DIR ?= $(PROJECT_ROOT)/.work/qwen3_5_0_8b_int4
QWEN25_CHAT_ARGS ?= --max-new-tokens 512 --max-context-tokens 32768
QWEN25_FLOAT_CHAT_ARGS ?= --max-new-tokens 1 --max-context-tokens 64
# The checkpoint's generation_config.json uses these values.  Keep them in a
# separate variable so callers that only replace length/context arguments do
# not accidentally fall back to greedy decoding and enter repetition loops.
QWEN25_SAMPLING_ARGS ?= --do-sample --temperature 0.7 --top-p 0.8 --top-k 20 --repetition-penalty 1.1 --seed 42
QWEN25_CMODEL_FIRST_TOKEN_ARGS ?=
QWEN25_CMODEL_CHAT_ARGS ?= $(QWEN25_CHAT_ARGS)
QWEN25_CMODEL_THREADS ?= 12
QWEN25_CPU_THREADS ?= 32
QWEN25_CMODEL_PROMPT ?= 你好
QWEN25_CMODEL_CHAT_PROMPT ?=
QWEN25_STATIC_FULL_DIR ?= $(QWEN25_CHAT_DIR)/qwen25_static_full_position0
QWEN25_STATIC_REUSABLE_DIR ?= $(QWEN25_CHAT_DIR)/qwen25_static_full_q25ful2_32k
QWEN25_STATIC_REUSABLE_PACKAGE ?= $(QWEN25_STATIC_REUSABLE_DIR)/qwen25_static_full_q25ful2.bin
QWEN25_STATIC_ATTENTION_CHUNK_TOKENS ?= 128
QWEN25_CROSS_LAYER_Q_PREFETCH_BATCHES ?= 2
QWEN25_STATIC_FULL_RUNNER ?= $(QWEN25_CHAT_DIR)/qwen25_static_full_token_cmodel_runner
QWEN25_STATIC_FULL_INPUT_TOKEN ?= 151644
QWEN25_32K_PROMPT_TOKENS ?= $(PROJECT_ROOT)/compiler/tests/data/qwen25_nihao_chatml.tokens
QWEN25_32K_GENERATE_TOKENS ?= 8
QWEN25_32K_SEQUENCE_OUTPUT ?= $(QWEN25_STATIC_REUSABLE_DIR)/dialogue-token-outputs.u32.bin
QWEN25_PREFILL_KV_DUMP ?= $(QWEN25_STATIC_REUSABLE_DIR)/nihao-prefill-kv-prefix.bin
QWEN25_PREFILL_TOKEN_OUTPUT ?= $(QWEN25_STATIC_REUSABLE_DIR)/nihao-prefill-token.u32.bin
QWEN25_PREFILL_CACHE_PACKAGE ?= $(QWEN25_STATIC_REUSABLE_DIR)/qwen25_static_full_q25ful2_prefill.bin
QWEN25_PREFILL_CACHE_MANIFEST ?= $(QWEN25_STATIC_REUSABLE_DIR)/qwen25_static_full_q25ful2_prefill.json
QWEN25_32K_VALIDATION_LOG ?= $(QWEN25_STATIC_REUSABLE_DIR)/dialogue-validation.log
QWEN25_32K_EXPECTED_TOKENS ?= 108386 0 104139 26232 99663 26939 87026 11319
QWEN25_STATIC_PROMPT_DIR ?= $(QWEN25_CHAT_DIR)/qwen25_static_full_prompt_decode
QWEN25_STATIC_PROMPT_RUNNER ?= $(QWEN25_CHAT_DIR)/qwen25_static_prompt_cmodel_runner
# Size the shared DDR KV ring for the normal 32K session target.  The number
# of executable position records remains controlled separately by the prompt
# export; this avoids accidentally expanding a position-specialized graph to
# tens of thousands of records.
QWEN25_STATIC_KV_CAPACITY ?= 32768
QWEN25_CMODEL_SESSION_ARTIFACT ?= $(QWEN25_STATIC_PROMPT_DIR)
QWEN25_CMODEL_SESSION_CHAT_ARGS ?= --max-new-tokens 1
QWEN25_CMODEL_SESSION_THREE_TURN_ARGS ?= --max-new-tokens 341
QWEN25_CMODEL_SESSION_THREE_TURN_FILE ?= $(PROJECT_ROOT)/compiler/tests/data/qwen25_awq_oracle_three_turn_long.json
QWEN25_CPU_OPEN_THREE_TURN_FILE ?= $(PROJECT_ROOT)/compiler/tests/data/qwen25_open_three_turn_zh.txt
QWEN25_STATIC_DECODE_POSITIONS ?= 1
QWEN25_CHAT_PYTHON_ARGS ?= --max-new-tokens 8 --max-context-tokens 256
QWEN25_CHAT_PYTHON ?= $(PYTHON_ENV_EXECUTABLE)
QWEN25_CHAT_CXX ?= c++
QWEN25_CHAT_CC ?= cc
QWEN25_CHAT_CXXFLAGS ?= -std=c++17 -O3 -fopenmp -Wall -Wextra -Werror -Wpedantic
QWEN25_CHAT_ARCH_FLAGS ?= -march=native
QWEN25_CHAT_DIR := $(PROJECT_ROOT)/.work/qwen2_5_0_5b_int4
QWEN25_CHAT_BIN := $(QWEN25_CHAT_DIR)/qwen25_chat
QWEN25_CHAT_PYTHON_BIN := $(QWEN25_CHAT_DIR)/qwen25_chat_python
QWEN25_CHAT_CMODEL_LIB := $(QWEN25_CHAT_DIR)/libqwen25_cmodel.so
QWEN25_AWQ_STREAM_RUNNER := $(QWEN25_CHAT_DIR)/qwen25_awq_stream_cmodel_runner
QWEN25_QUANT_CPU_FIRST_TOKEN_REPORT ?= $(QWEN25_CHAT_DIR)/qwen25_quant_cpu_first_token.json
QWEN25_CMODEL_QUANT_REFERENCE_ARGS ?= --expected-quant-report "$(QWEN25_QUANT_CPU_FIRST_TOKEN_REPORT)"

# LFM2.5 development-host chat backends.  The reference target is native
# GGUF Q4_0/Q6_K decoded with PyTorch float32; it is an oracle, not the
# quantized static NPU graph.  The CModel target instead replays the bounded
# compiler-produced W4A8 position bank.
LFM2_MODEL ?= $(PROJECT_ROOT)/.work/models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf
LFM2_CHAT_PYTHON ?= python3
LFM2_REFERENCE_CHAT_ARGS ?= --device cpu --max-new-tokens 8
LFM2_CMODEL_CHAT_ARGS ?= --max-new-tokens 1
LFM2_CMODEL_CC ?= cc
LFM2_CMODEL_DIR ?= $(PROJECT_ROOT)/.work/lfm2_cmodel_chat_qlt1_ordered_20260909
LFM2_CMODEL_RUNNER := $(LFM2_CMODEL_DIR)/lfm2_static_decode_session_cmodel_runner
LFM2_CMODEL_POSITION_MANIFEST ?= $(LFM2_CMODEL_DIR)/position_package_p00_p11.json

test: compiler-test cmodel-test driver-test relocation-test rtl-test

compiler-test:
	python3 -m unittest discover -s compiler/tests -v

cmodel-test:
	$(MAKE) -C cmodel test

driver-test:
	$(MAKE) -C driver test

relocation-test:
	$(MAKE) -C cmodel/examples relocation-test

rtl-lint:
	$(MAKE) -C rtl lint

rtl-test:
	$(MAKE) -C rtl test

million-transformer-test:
	$(MAKE) -C cmodel/examples million-test

tvm-aot-test:
	conda run -n tf_2_18 env \
		TMPDIR="$(TEMP_ROOT)" TEMP="$(TEMP_ROOT)" TMP="$(TEMP_ROOT)" \
		PYTHONPATH="$(PROJECT_ROOT)/.work/tvm_ffi_runtime:$(PROJECT_ROOT)/compiler/apache-tvm/python:$(TVM_COMPILER_DIR):$(TRADITIONAL_COMPILER_DIR):$(PROJECT_ROOT)/compiler:$(TVM_PYTHON_SITE)" \
		LD_LIBRARY_PATH="$(PROJECT_ROOT)/.work/tvm_build/lib" \
		python -S -m unittest \
			compiler.tests.test_tvm_relax_partition \
			compiler.tests.test_qwen3_int8 \
			compiler.tests.test_qwen3_deployment \
			compiler.tests.test_tvm_static_aot \
			compiler.tests.test_tvm_mixed_host_cmodel_e2e \
			compiler.tests.test_tvm_large_matrix_cmodel_e2e \
			compiler.tests.test_tvm_direct_array_relax_e2e -v

qwen3-int8-test:
	conda run -n tf_2_18 env \
		TMPDIR="$(TEMP_ROOT)" TEMP="$(TEMP_ROOT)" TMP="$(TEMP_ROOT)" \
		PYTHONPATH="$(PROJECT_ROOT)/.work/tvm_ffi_runtime:$(PROJECT_ROOT)/compiler/apache-tvm/python:$(TVM_COMPILER_DIR):$(TRADITIONAL_COMPILER_DIR):$(PROJECT_ROOT)/compiler:$(TVM_PYTHON_SITE)" \
		LD_LIBRARY_PATH="$(PROJECT_ROOT)/.work/tvm_build/lib" \
		python -S compiler/examples/qwen3_int8/run.py \
			--model "$(QWEN3_MODEL)" --backend cmodel --linear-bits 8 $(QWEN3_ARGS)

qwen3-int4-test:
	conda run -n tf_2_18 env \
		TMPDIR="$(TEMP_ROOT)" TEMP="$(TEMP_ROOT)" TMP="$(TEMP_ROOT)" \
		PYTHONPATH="$(PROJECT_ROOT)/.work/tvm_ffi_runtime:$(PROJECT_ROOT)/compiler/apache-tvm/python:$(TVM_COMPILER_DIR):$(TRADITIONAL_COMPILER_DIR):$(PROJECT_ROOT)/compiler:$(TVM_PYTHON_SITE)" \
		LD_LIBRARY_PATH="$(PROJECT_ROOT)/.work/tvm_build/lib" \
		python -S compiler/examples/qwen3_int8/run.py \
			--model "$(QWEN3_MODEL)" --backend cmodel --linear-bits 4 $(QWEN3_ARGS)

qwen3-deploy-package:
	conda run -n tf_2_18 env \
		TMPDIR="$(TEMP_ROOT)" TEMP="$(TEMP_ROOT)" TMP="$(TEMP_ROOT)" \
		PYTHONPATH="$(PROJECT_ROOT)/.work/tvm_ffi_runtime:$(PROJECT_ROOT)/compiler/apache-tvm/python:$(TVM_COMPILER_DIR):$(TRADITIONAL_COMPILER_DIR):$(PROJECT_ROOT)/compiler:$(TVM_PYTHON_SITE)" \
		LD_LIBRARY_PATH="$(PROJECT_ROOT)/.work/tvm_build/lib" \
		python -S compiler/examples/qwen3_int8/export_deployment.py \
			--model "$(QWEN3_MODEL)" --output "$(QWEN3_PACKAGE)" \
			--linear-bits "$(QWEN3_LINEAR_BITS)" $(QWEN3_DEPLOY_ARGS)

$(QWEN3_CHAT_CMODEL_LIB): Makefile $(QWEN3_CHAT_C_SOURCES) $(QWEN3_CHAT_C_HEADERS)
	mkdir -p "$(dir $(QWEN3_CHAT_BIN))"
	$(QWEN3_CHAT_CC) -std=c11 -O3 -fPIC -shared \
		-DTEST_SYSTEM_MEMORY_BYTES='(32u * 1024u * 1024u)' \
		-Wall -Wextra -Werror -Wpedantic \
		-Idriver/include -Idriver/src -Icmodel/include -Icmodel/src \
		-Icmodel/examples/common $(QWEN3_CHAT_C_SOURCES) -lm -o "$@"

$(QWEN3_CHAT_BIN): qwen3-chat-force Makefile \
		compiler/examples/qwen3_int8/chat.cpp \
		compiler/examples/qwen3_int8/qwen3_chat_runtime.cpp \
		compiler/examples/qwen3_int8/qwen3_chat_runtime.hpp \
		compiler/examples/qwen3_int8/qwen_hardware_float_ops.hpp \
		$(QWEN3_CHAT_CMODEL_LIB)
	mkdir -p "$(dir $(QWEN3_CHAT_BIN))"
	$(QWEN3_CHAT_CXX) $(QWEN3_CHAT_CXXFLAGS) $(QWEN3_CHAT_ARCH_FLAGS) \
		-DQWEN3_CMODEL_PLATFORM \
		-Idriver/include -Icmodel/include -Icompiler/examples/qwen3_int8 \
		compiler/examples/qwen3_int8/chat.cpp \
		compiler/examples/qwen3_int8/qwen3_chat_runtime.cpp \
		-L"$(dir $(QWEN3_CHAT_CMODEL_LIB))" -lqwen3_cmodel \
		-Wl,-rpath,'$$ORIGIN' -lpcre2-8 -licuuc -ldl -o "$@"

qwen3-chat-force:

qwen3-chat-build: $(QWEN3_CHAT_BIN)

qwen3-chat-rtl-build: qwen3-chat-build
	$(MAKE) -C rtl $(if $(filter-out 0,$(QWEN3_RTL_SIM_THREADS)),qwen3-rtl-sim-fgp,qwen3-rtl-sim-plugin) \
		QWEN3_RTL_SIM_LIB="$(QWEN3_CHAT_RTL_SIM_LIB)" \
		QWEN3_RTL_SIMV="$(QWEN3_CHAT_RTL_SIMV)" \
		QWEN3_RTL_SIMV_FGP="$(QWEN3_CHAT_RTL_SIMV_FGP)"
	@test -x "$(QWEN3_CHAT_RTL_RUN_SIMV)"
	@test -f "$(QWEN3_CHAT_RTL_SIM_LIB)"

qwen3-rtl-sim-test: qwen3-chat-rtl-build
	conda run -n tf_2_18 env \
		TMPDIR="$(TEMP_ROOT)" TEMP="$(TEMP_ROOT)" TMP="$(TEMP_ROOT)" \
		PYTHONPATH="$(PROJECT_ROOT)/.work/tvm_ffi_runtime:$(PROJECT_ROOT)/compiler/apache-tvm/python:$(TVM_COMPILER_DIR):$(TRADITIONAL_COMPILER_DIR):$(PROJECT_ROOT)/compiler:$(TVM_PYTHON_SITE)" \
		LD_LIBRARY_PATH="$(PROJECT_ROOT)/.work/tvm_build/lib" \
		QWEN3_RTL_SIM_LIBRARY="$(QWEN3_CHAT_RTL_SIM_LIB)" \
		QWEN3_RTL_SIMV="$(QWEN3_CHAT_RTL_RUN_SIMV)" \
		QWEN3_CMODEL_LIBRARY="$(QWEN3_CHAT_CMODEL_LIB)" \
		QWEN3_RTL_SIM_TASK_POLL_LIMIT=1000 \
		python -S compiler/tests/test_qwen3_rtl_sim.py -v

qwen3-chat: qwen3-chat-build
	@test -f "$(QWEN3_PACKAGE)" || \
		{ echo "missing $(QWEN3_PACKAGE); run 'make qwen3-deploy-package' first" >&2; exit 1; }
	"$(QWEN3_CHAT_BIN)" --package "$(QWEN3_PACKAGE)" $(QWEN3_CHAT_ARGS)

qwen3-rtl-sim-benchmark: qwen3-chat-rtl-build
	conda run --no-capture-output -n tf_2_18 env \
		PYTHONPATH="$(PROJECT_ROOT)/.work/tvm_ffi_runtime:$(PROJECT_ROOT)/compiler/apache-tvm/python:$(TVM_COMPILER_DIR):$(TRADITIONAL_COMPILER_DIR):$(PROJECT_ROOT)/compiler:$(TVM_PYTHON_SITE)" \
		LD_LIBRARY_PATH="$(PROJECT_ROOT)/.work/tvm_build/lib" \
		QWEN3_RTL_SIM_LIBRARY="$(QWEN3_CHAT_RTL_SIM_LIB)" \
		QWEN3_RTL_SIMV="$(QWEN3_CHAT_RTL_RUN_SIMV)" \
		QWEN3_CMODEL_LIBRARY="$(QWEN3_CHAT_CMODEL_LIB)" \
		python -S compiler/examples/qwen3_int8/benchmark_rtl_sim.py $(QWEN3_RTL_BENCH_ARGS)

$(QWEN3_CHAT_PYTHON_BIN): Makefile compiler/examples/qwen3_int8/chat_python_frontend.cpp
	mkdir -p "$(dir $(QWEN3_CHAT_PYTHON_BIN))"
	$(QWEN3_CHAT_CXX) -std=c++17 -O3 -Wall -Wextra -Werror -Wpedantic \
		"$<" -o "$@"

qwen3-chat-python-build: $(QWEN3_CHAT_PYTHON_BIN)

qwen3-chat-python: qwen3-chat-python-build
	env \
		TMPDIR="$(TEMP_ROOT)" TEMP="$(TEMP_ROOT)" TMP="$(TEMP_ROOT)" \
		PYTHONPATH="$(PROJECT_ROOT)/.work/tvm_ffi_runtime:$(PROJECT_ROOT)/compiler/apache-tvm/python:$(TVM_COMPILER_DIR):$(TRADITIONAL_COMPILER_DIR):$(PROJECT_ROOT)/compiler:$(TVM_PYTHON_SITE)" \
		LD_LIBRARY_PATH="$(PROJECT_ROOT)/.work/tvm_build/lib" \
		"$(QWEN3_CHAT_PYTHON_BIN)" \
			--python "$(QWEN3_CHAT_PYTHON)" \
			--worker "$(PROJECT_ROOT)/compiler/examples/qwen3_int8/chat_python_worker.py" \
			--model "$(QWEN3_MODEL)" $(QWEN3_CHAT_PYTHON_ARGS)

qwen25-int4-test:
	PYTHONPATH="$(PROJECT_ROOT)" python3 -m unittest \
		compiler.tests.test_awq_safetensors_manifest \
		compiler.tests.test_awq_w4a8_lowering \
		compiler.tests.test_qwen25_awq_compositor

qwen25-w4a8-calibrate:
	conda run --no-capture-output -n tf_2_18 env \
		TMPDIR="$(TEMP_ROOT)" TEMP="$(TEMP_ROOT)" TMP="$(TEMP_ROOT)" \
		PYTHONPATH="$(PROJECT_ROOT)" \
		python compiler/tvm_backend/qwen25_w4a8_calibration.py \
			--model "$(QWEN25_AWQ_CHECKPOINT)" \
			--tokenizer "$(QWEN25_TOKENIZER)" --local-files-only \
			$(if $(strip $(QWEN25_CALIBRATION_MESSAGES)),--messages-json "$(QWEN25_CALIBRATION_MESSAGES)") \
			--output "$(QWEN25_AWQ_CALIBRATION)"

$(QWEN25_CHANNEL_CALIBRATION): \
		compiler/tvm_backend/qwen25_w4a8_calibration.py \
		$(QWEN25_CHANNEL_CALIBRATION_MESSAGES) \
		$(QWEN25_AWQ_CHECKPOINT)/model.safetensors \
		$(QWEN25_AWQ_CHECKPOINT)/config.json
	conda run --no-capture-output -n tf_2_18 env \
		TMPDIR="$(TEMP_ROOT)" TEMP="$(TEMP_ROOT)" TMP="$(TEMP_ROOT)" \
		PYTHONPATH="$(PROJECT_ROOT)" \
		python compiler/tvm_backend/qwen25_w4a8_calibration.py \
			--model "$(QWEN25_AWQ_CHECKPOINT)" \
			--tokenizer "$(QWEN25_TOKENIZER)" --local-files-only \
			--messages-json "$(QWEN25_CHANNEL_CALIBRATION_MESSAGES)" \
			--output "$@"

qwen25-w4a8-channel-calibrate: $(QWEN25_CHANNEL_CALIBRATION)

$(QWEN25_CHANNEL_SMOOTH_PROFILE): \
		compiler/tvm_backend/qwen25_channel_smooth_profile.py \
		$(QWEN25_CHANNEL_CALIBRATION) \
		$(QWEN25_AWQ_CHECKPOINT)/model.safetensors \
		$(QWEN25_AWQ_CHECKPOINT)/config.json
	conda run --no-capture-output -n tf_2_18 env \
		PYTHONPATH="$(PROJECT_ROOT)" \
		python compiler/tvm_backend/qwen25_channel_smooth_profile.py \
			--checkpoint "$(QWEN25_AWQ_CHECKPOINT)" \
			--calibration "$(QWEN25_CHANNEL_CALIBRATION)" \
			--alpha "$(QWEN25_CHANNEL_SMOOTH_ALPHA)" \
			--maximum-factor "$(QWEN25_CHANNEL_SMOOTH_MAX_FACTOR)" \
			--output "$@"

qwen25-channel-smooth-profile: $(QWEN25_CHANNEL_SMOOTH_PROFILE)

qwen25-deploy-package: $(QWEN25_NPU_COMPOSITION)/composition.json

$(QWEN25_NPU_COMPOSITION)/composition.json: \
		Makefile \
		$(QWEN25_AWQ_CHECKPOINT)/model.safetensors \
		$(QWEN25_AWQ_MANIFEST) $(QWEN25_AWQ_CALIBRATION) \
		compiler/tvm_backend/qwen25_awq_compositor.py \
		$(wildcard $(QWEN25_LM_HEAD_SCALE_CORRECTION))
	conda run -n tf_2_18 env \
		TMPDIR="$(TEMP_ROOT)" TEMP="$(TEMP_ROOT)" TMP="$(TEMP_ROOT)" \
		PYTHONPATH="$(PROJECT_ROOT)" \
		python compiler/tvm_backend/qwen25_awq_compositor.py \
			--checkpoint "$(QWEN25_AWQ_CHECKPOINT)" \
			--awq-manifest "$(QWEN25_AWQ_MANIFEST)" \
			--calibration "$(QWEN25_AWQ_CALIBRATION)" \
			$(QWEN25_ACTIVE_LM_HEAD_SCALE_CORRECTION) \
			--lm-head-output-dtype "$(QWEN25_LM_HEAD_OUTPUT_DTYPE)" \
			--output-dir "$(QWEN25_NPU_COMPOSITION)" --include-lm-head --replace-existing

$(QWEN25_PACKAGE): compiler/examples/qwen3_int8/export_awq_cpu_package.py \
		compiler/examples/qwen3_int8/export_deployment.py \
		compiler/examples/qwen3_int8/host_kernels.py \
		compiler/examples/qwen3_int8/run.py \
		compiler/traditional/integer_requant.py \
		compiler/tvm_backend/qwen25_awq_compositor.py \
		compiler/tvm_backend/qwen25_channel_smooth_profile.py \
		compiler/tvm_backend/qwen25_tokenizer.py \
		$(QWEN25_ACTIVE_CHANNEL_SMOOTH_PROFILE) \
		$(QWEN25_LM_HEAD_GROUP_PROFILE) \
		$(QWEN25_OUTPUT_RECONSTRUCTION_PROFILE) \
		$(QWEN25_LM_HEAD_SCALE_CORRECTION) \
		$(QWEN25_ATTENTION_CALIBRATION) \
		$(QWEN25_NPU_COMPOSITION)/composition.json \
		$(QWEN25_AWQ_CHECKPOINT)/model.safetensors \
		$(QWEN25_AWQ_CHECKPOINT)/config.json
	conda run -n tf_2_18 env \
		TMPDIR="$(TEMP_ROOT)" TEMP="$(TEMP_ROOT)" TMP="$(TEMP_ROOT)" \
		PYTHONPATH="$(PROJECT_ROOT):$(TVM_COMPILER_DIR):$(TRADITIONAL_COMPILER_DIR):$(TVM_PYTHON_SITE)" \
		python compiler/examples/qwen3_int8/export_awq_cpu_package.py \
			--awq-checkpoint "$(QWEN25_AWQ_CHECKPOINT)" \
			--calibration "$(QWEN25_ATTENTION_CALIBRATION)" \
			--composition "$(QWEN25_NPU_COMPOSITION)" \
			--tokenizer "$(QWEN25_TOKENIZER)" \
			--quant-profile "$(QWEN25_QUANT_PROFILE)" \
			--max-context-tokens "$(QWEN25_EXPORT_CONTEXT_TOKENS)" \
			--lm-head-scale-columns "$(QWEN25_LM_HEAD_SCALE_COLUMNS)" \
			--embedding-dtype "$(QWEN25_EMBEDDING_DTYPE)" \
			--lm-head-bits "$(QWEN25_LM_HEAD_BITS)" \
			--activation-residual-passes "$(QWEN25_ACTIVATION_RESIDUAL_PASSES)" \
			$(if $(strip $(QWEN25_LM_HEAD_GROUP_PROFILE)),--lm-head-group-profile "$(QWEN25_LM_HEAD_GROUP_PROFILE)") \
			$(if $(strip $(QWEN25_LM_HEAD_SCALE_CORRECTION)),--lm-head-scale-correction "$(QWEN25_LM_HEAD_SCALE_CORRECTION)") \
			$(if $(strip $(QWEN25_ACTIVE_CHANNEL_SMOOTH_PROFILE)),--channel-smooth-profile "$(QWEN25_ACTIVE_CHANNEL_SMOOTH_PROFILE)") \
			$(if $(strip $(QWEN25_OUTPUT_RECONSTRUCTION_PROFILE)),--output-reconstruction-profile "$(QWEN25_OUTPUT_RECONSTRUCTION_PROFILE)") \
			--output "$@"

qwen25-awq-cpu-package: $(QWEN25_PACKAGE)

ifneq ($(abspath $(QWEN25_MQR4_PACKAGE)),$(abspath $(QWEN25_PACKAGE)))
$(QWEN25_MQR4_PACKAGE): compiler/examples/qwen3_int8/export_awq_cpu_package.py \
		$(QWEN25_NPU_COMPOSITION)/composition.json \
		$(QWEN25_LM_HEAD_SCALE_CORRECTION) \
		$(QWEN25_AWQ_CHECKPOINT)/model.safetensors
	$(MAKE) qwen25-awq-cpu-package \
		QWEN25_PACKAGE="$@" \
		QWEN25_QUANT_PROFILE="$(QWEN25_MQR4_QUANT_PROFILE)" \
		QWEN25_LM_HEAD_SCALE_CORRECTION="$(QWEN25_LM_HEAD_SCALE_CORRECTION)"
endif

$(QWEN25_FLOAT_CPU_PACKAGE): \
		compiler/examples/qwen3_int8/export_awq_float_cpu_package.py \
		compiler/examples/qwen3_int8/export_deployment.py \
		compiler/examples/qwen3_int8/run.py \
		compiler/tvm_backend/awq_w4a8_lowering.py \
		compiler/tvm_backend/qwen25_tokenizer.py \
		$(QWEN25_AWQ_CHECKPOINT)/model.safetensors \
		$(QWEN25_AWQ_CHECKPOINT)/config.json
	conda run -n tf_2_18 env \
		TMPDIR="$(TEMP_ROOT)" TEMP="$(TEMP_ROOT)" TMP="$(TEMP_ROOT)" \
		PYTHONPATH="$(PROJECT_ROOT):$(TVM_COMPILER_DIR):$(TRADITIONAL_COMPILER_DIR):$(TVM_PYTHON_SITE)" \
		python compiler/examples/qwen3_int8/export_awq_float_cpu_package.py \
			--awq-checkpoint "$(QWEN25_AWQ_CHECKPOINT)" \
			--tokenizer "$(QWEN25_TOKENIZER)" --output "$@"

qwen25-cpu-float-package: $(QWEN25_FLOAT_CPU_PACKAGE)

qwen25-native-ir:
	PYTHONPATH="$(PROJECT_ROOT)" "$(QWEN25_CHAT_PYTHON)" \
		compiler/tvm_backend/llm_native_frontend.py \
		--qwen-config "$(QWEN25_AWQ_CHECKPOINT)/config.json" --require-awq --max-context 64 \
		--output "$(QWEN25_CHAT_DIR)/qwen25_decode_ir.json"

$(QWEN25_CHAT_CMODEL_LIB): Makefile $(QWEN3_CHAT_C_SOURCES) $(QWEN3_CHAT_C_HEADERS)
	mkdir -p "$(dir $(QWEN25_CHAT_BIN))"
	$(QWEN25_CHAT_CC) -std=c11 -O3 -fPIC -shared -fopenmp \
		$(QWEN25_CHAT_ARCH_FLAGS) \
		-DTEST_SYSTEM_MEMORY_BYTES='(32u * 1024u * 1024u)' \
		-Wall -Wextra -Werror -Wpedantic \
		-Idriver/include -Idriver/src -Icmodel/include -Icmodel/src \
		-Icmodel/examples/common $(QWEN3_CHAT_C_SOURCES) -lm -o "$@"

$(QWEN25_CHAT_BIN): Makefile compiler/examples/qwen3_int8/chat.cpp \
		compiler/examples/qwen3_int8/qwen3_chat_runtime.cpp \
		compiler/examples/qwen3_int8/qwen3_chat_runtime.hpp \
		compiler/examples/qwen3_int8/qwen_hardware_float_ops.hpp \
		$(QWEN25_CHAT_CMODEL_LIB)
	mkdir -p "$(dir $(QWEN25_CHAT_BIN))"
	$(QWEN25_CHAT_CXX) $(QWEN25_CHAT_CXXFLAGS) $(QWEN25_CHAT_ARCH_FLAGS) \
		-DQWEN3_CMODEL_PLATFORM -DQWEN25_REQUIRE_AWQ \
		-Idriver/include -Icmodel/include -Icompiler/examples/qwen3_int8 \
		compiler/examples/qwen3_int8/chat.cpp \
		compiler/examples/qwen3_int8/qwen3_chat_runtime.cpp \
		-L"$(dir $(QWEN25_CHAT_CMODEL_LIB))" -lqwen25_cmodel \
		-Wl,-rpath,'$$ORIGIN' -lpcre2-8 -licuuc -ldl -o "$@"

qwen25-cpu-chat-build: $(QWEN25_CHAT_BIN)

$(QWEN25_CHAT_DIR)/qwen25_hardware_float_test: \
		compiler/tests/qwen_hardware_float_ops_test.cpp \
		compiler/examples/qwen3_int8/qwen_hardware_float_ops.hpp \
		$(QWEN25_CHAT_CMODEL_LIB)
	$(QWEN25_CHAT_CXX) $(QWEN25_CHAT_CXXFLAGS) $(QWEN25_CHAT_ARCH_FLAGS) \
		-Idriver/include -Icmodel/include -Icmodel/src -Icompiler/examples/qwen3_int8 \
		compiler/tests/qwen_hardware_float_ops_test.cpp \
		-L"$(dir $(QWEN25_CHAT_CMODEL_LIB))" -lqwen25_cmodel \
		-Wl,-rpath,'$$ORIGIN' -o "$@"

qwen25-hardware-numerics-test: $(QWEN25_CHAT_DIR)/qwen25_hardware_float_test
	"$<" "$(QWEN25_CHAT_DIR)/hardware_float_reference.mem"

.PHONY: qwen25-exact-static-quant-test
QWEN25_EXACT_STATIC_TEST ?= $(QWEN25_CHAT_DIR)/qwen25_exact_static_quant_test
$(QWEN25_EXACT_STATIC_TEST): compiler/tests/qwen25_exact_static_quant_cmodel_test.cpp \
		compiler/examples/qwen3_int8/qwen_hardware_float_ops.hpp $(QWEN25_CHAT_CMODEL_LIB)
	mkdir -p "$(dir $@)"
	$(QWEN25_CHAT_CXX) $(QWEN25_CHAT_CXXFLAGS) $(QWEN25_CHAT_ARCH_FLAGS) \
		-Icmodel/include -Icompiler/examples/qwen3_int8 \
		compiler/tests/qwen25_exact_static_quant_cmodel_test.cpp \
		-L"$(dir $(QWEN25_CHAT_CMODEL_LIB))" -lqwen25_cmodel \
		-Wl,-rpath,"$(abspath $(dir $(QWEN25_CHAT_CMODEL_LIB)))" -o "$@"

qwen25-exact-static-quant-test: $(QWEN25_EXACT_STATIC_TEST)
	"$<"

qwen25-backend-parity: qwen25-cpu-chat-build
	$(QWEN25_VALIDATION_PYTHON) compiler/examples/qwen3_int8/qwen25_backend_parity.py \
		--chat "$(QWEN25_CHAT_BIN)" --package "$(QWEN25_PACKAGE)" \
		--output-dir "$(QWEN25_PRECISION_LOG_DIR)/qwen25_backend_parity" \
		--max-new-tokens 32 --threads "$(QWEN25_CMODEL_THREADS)"

qwen25-quant-cpu-first-token: $(QWEN25_CHAT_BIN) $(QWEN25_PACKAGE) \
		compiler/examples/qwen3_int8/qwen25_quant_cpu_first_token.py \
		$(QWEN25_TOKENIZER)/tokenizer.json
	conda run --no-capture-output -n tf_2_18 env PYTHONPATH="$(PROJECT_ROOT)" \
		python compiler/examples/qwen3_int8/qwen25_quant_cpu_first_token.py \
			--chat "$(QWEN25_CHAT_BIN)" --package "$(QWEN25_PACKAGE)" \
			--composition "$(QWEN25_NPU_COMPOSITION)" \
			--tokenizer "$(QWEN25_TOKENIZER)" --prompt "$(QWEN25_CMODEL_PROMPT)" \
			--output "$(QWEN25_QUANT_CPU_FIRST_TOKEN_REPORT)"

# Interactive launch consumes the last explicitly exported package.  Keeping
# package export as an implicit prerequisite made every compiler edit trigger
# a complete 0.5B weight recomposition before the terminal could open.
qwen25-cpu-chat: qwen25-cpu-chat-build
	@if [ "$(origin QWEN3_CHAT_ARGS)" = "command line" ]; then \
		echo "qwen25-cpu-chat uses QWEN25_CHAT_ARGS; QWEN3_CHAT_ARGS only configures qwen3-chat" >&2; \
		exit 2; \
	fi
	@test -f "$(QWEN25_PACKAGE)" || \
		{ echo "missing $(QWEN25_PACKAGE); run 'make qwen25-awq-cpu-package' first" >&2; exit 1; }
	"$(QWEN25_CHAT_BIN)" --package "$(QWEN25_PACKAGE)" --backend cpu \
		--model-label Qwen2.5-0.5B-Instruct --require-awq \
		$(QWEN25_SAMPLING_ARGS) $(QWEN25_CHAT_ARGS)

qwen25-cpu-float-chat: qwen25-cpu-chat-build
	@test -f "$(QWEN25_FLOAT_CPU_PACKAGE)" || \
		{ echo "missing $(QWEN25_FLOAT_CPU_PACKAGE); run 'make qwen25-cpu-float-package' first" >&2; exit 1; }
	"$(QWEN25_CHAT_BIN)" --package "$(QWEN25_FLOAT_CPU_PACKAGE)" --backend cpu \
		--model-label Qwen2.5-0.5B-Instruct-AWQ-Float --require-awq-float-reference \
		$(QWEN25_SAMPLING_ARGS) $(QWEN25_FLOAT_CHAT_ARGS)

qwen25-cpu-float-multiturn-gate: qwen25-cpu-chat-build
	@test -f "$(QWEN25_FLOAT_CPU_PACKAGE)" || \
		{ echo "missing $(QWEN25_FLOAT_CPU_PACKAGE); run 'make qwen25-cpu-float-package' first" >&2; exit 1; }
	conda run --no-capture-output -n tf_2_18 env PYTHONPATH="$(PROJECT_ROOT)" \
		python compiler/examples/qwen3_int8/qwen25_cpu_multiturn_precision_gate.py \
			--chat "$(QWEN25_CHAT_BIN)" --package "$(QWEN25_FLOAT_CPU_PACKAGE)" \
			--tokenizer "$(QWEN25_TOKENIZER)" --reference-kind float \
			--output "$(QWEN25_PRECISION_LOG_DIR)/qwen25_cpu_float_multiturn_precision.json"

qwen25-cpu-quant-multiturn-gate: qwen25-cpu-chat-build
	@test -f "$(QWEN25_PACKAGE)" || \
		{ echo "missing $(QWEN25_PACKAGE); run 'make qwen25-awq-cpu-package' first" >&2; exit 1; }
	conda run --no-capture-output -n tf_2_18 env PYTHONPATH="$(PROJECT_ROOT)" \
		python compiler/examples/qwen3_int8/qwen25_cpu_multiturn_precision_gate.py \
			--chat "$(QWEN25_CHAT_BIN)" --package "$(QWEN25_PACKAGE)" \
			--tokenizer "$(QWEN25_TOKENIZER)" --reference-kind quantized \
			--output "$(QWEN25_PRECISION_LOG_DIR)/qwen25_cpu_quant_multiturn_precision.json"

# Run the published open-dialogue acceptance prompts through the selected
# release package.  Keeping this target bound to QWEN25_PACKAGE avoids stale
# ad-hoc launch scripts silently selecting an older, rejected quantization
# package such as v20.
qwen25-cpu-open-three-turn: qwen25-cpu-chat-build
	@test -f "$(QWEN25_PACKAGE)" || \
		{ echo "missing $(QWEN25_PACKAGE); run 'make qwen25-awq-cpu-package' first" >&2; exit 1; }
	@test -f "$(QWEN25_CPU_OPEN_THREE_TURN_FILE)" || \
		{ echo "missing open-dialogue prompts: $(QWEN25_CPU_OPEN_THREE_TURN_FILE)" >&2; exit 1; }
	OMP_NUM_THREADS="$(QWEN25_CPU_THREADS)" OMP_DYNAMIC=FALSE \
	"$(QWEN25_CHAT_BIN)" --package "$(QWEN25_PACKAGE)" --backend cpu \
		--model-label Qwen2.5-0.5B-Instruct-open-three-turn --require-awq \
		$(QWEN25_SAMPLING_ARGS) --max-new-tokens 341 --max-context-tokens 32768 \
		< "$(QWEN25_CPU_OPEN_THREE_TURN_FILE)"

qwen25-cmodel-chat: qwen25-cpu-chat-build
	@test -f "$(QWEN25_MQR4_PACKAGE)" || \
		{ echo "missing MQR4 package: $(QWEN25_MQR4_PACKAGE)" >&2; exit 1; }
	OMP_NUM_THREADS="$(QWEN25_CMODEL_THREADS)" OMP_DYNAMIC=FALSE \
	"$(QWEN25_CHAT_BIN)" --package "$(QWEN25_MQR4_PACKAGE)" --backend cmodel \
		--model-label Qwen2.5-0.5B-Instruct-MQR4 --require-awq \
		$(QWEN25_SAMPLING_ARGS) $(QWEN25_CMODEL_CHAT_ARGS)

qwen25-cmodel-static-chat: $(QWEN25_STATIC_PROMPT_RUNNER)
	conda run --no-capture-output -n tf_2_18 env PYTHONPATH="$(PROJECT_ROOT)" \
		python compiler/examples/qwen3_int8/qwen25_static_cmodel_chat.py \
			--checkpoint "$(QWEN25_AWQ_CHECKPOINT)" \
			--tokenizer "$(QWEN25_TOKENIZER)" \
			--composition "$(QWEN25_NPU_COMPOSITION)" \
			--calibration "$(QWEN25_AWQ_CALIBRATION)" \
			--runner "$(QWEN25_STATIC_PROMPT_RUNNER)" \
			--work-root "$(QWEN25_CHAT_DIR)/static_cmodel_chat" \
			$(if $(strip $(QWEN25_CMODEL_CHAT_PROMPT)),--prompt "$(QWEN25_CMODEL_CHAT_PROMPT)",) \
			$(QWEN25_CMODEL_CHAT_ARGS)

# Unlike qwen25-cmodel-chat, this target never invokes the static-prompt
# generator.  The selected artifact is loaded once and kept by one CModel
# process across all terminal turns; it must therefore already contain enough
# position-specialized programs for the requested session.
qwen25-cmodel-session-chat: $(QWEN25_STATIC_PROMPT_RUNNER)
	@test -f "$(QWEN25_CMODEL_SESSION_ARTIFACT)/manifest.json" || \
		{ echo "missing resident CModel artifact: $(QWEN25_CMODEL_SESSION_ARTIFACT)" >&2; exit 1; }
	conda run --no-capture-output -n tf_2_18 env PYTHONPATH="$(PROJECT_ROOT)" \
		python compiler/examples/qwen3_int8/qwen25_static_cmodel_session_chat.py \
			--runner "$(QWEN25_STATIC_PROMPT_RUNNER)" \
			--artifact "$(QWEN25_CMODEL_SESSION_ARTIFACT)" \
			--tokenizer "$(QWEN25_TOKENIZER)" \
			$(QWEN25_CMODEL_SESSION_CHAT_ARGS)

qwen25-cmodel-session-three-turn: $(QWEN25_STATIC_PROMPT_RUNNER)
	@test -f "$(QWEN25_CMODEL_SESSION_ARTIFACT)/manifest.json" || \
		{ echo "missing resident CModel artifact: $(QWEN25_CMODEL_SESSION_ARTIFACT)" >&2; exit 1; }
	conda run --no-capture-output -n tf_2_18 env PYTHONPATH="$(PROJECT_ROOT)" \
		python compiler/examples/qwen3_int8/qwen25_static_cmodel_session_chat.py \
			--runner "$(QWEN25_STATIC_PROMPT_RUNNER)" \
			--artifact "$(QWEN25_CMODEL_SESSION_ARTIFACT)" \
			--tokenizer "$(QWEN25_TOKENIZER)" \
			--three-turn-file "$(QWEN25_CMODEL_SESSION_THREE_TURN_FILE)" \
			$(QWEN25_CMODEL_SESSION_THREE_TURN_ARGS)

qwen25-cmodel-composition-diagnostic: qwen25-deploy-package
	$(MAKE) -C cmodel build/libnpu_cmodel.a
	$(QWEN25_CHAT_CC) -std=c11 -O3 -Wall -Wextra -Werror -Wpedantic \
		-Icmodel/include compiler/tests/qwen25_awq_stream_cmodel_runner.c \
		cmodel/build/libnpu_cmodel.a -lm -o "$(QWEN25_AWQ_STREAM_RUNNER)"
	conda run --no-capture-output -n tf_2_18 env PYTHONPATH="$(PROJECT_ROOT)" \
		python compiler/examples/qwen3_int8/qwen25_awq_cmodel_decode.py \
			--model "$(QWEN25_AWQ_CHECKPOINT)" \
			--tokenizer "$(QWEN25_TOKENIZER)" \
			--composition "$(QWEN25_NPU_COMPOSITION)" \
			--runner "$(QWEN25_AWQ_STREAM_RUNNER)" \
			--prompt "$(QWEN25_CMODEL_PROMPT)" \
			--full-prompt-cmodel --official-sampling \
			$(QWEN25_CMODEL_CHAT_ARGS)

$(QWEN25_STATIC_FULL_DIR)/manifest.json: Makefile \
		compiler/tvm_backend/qwen25_static_full_token.py \
		$(QWEN25_NPU_COMPOSITION)/composition.json \
		$(QWEN25_AWQ_CALIBRATION) \
		$(QWEN25_AWQ_CHECKPOINT)/model.safetensors
	conda run --no-capture-output -n tf_2_18 env PYTHONPATH="$(PROJECT_ROOT)" \
		python compiler/tvm_backend/qwen25_static_full_token.py \
			--checkpoint "$(QWEN25_AWQ_CHECKPOINT)" \
			--composition "$(QWEN25_NPU_COMPOSITION)" \
			--calibration "$(QWEN25_AWQ_CALIBRATION)" \
			--output "$(QWEN25_STATIC_FULL_DIR)" \
			--kv-capacity "$(QWEN25_STATIC_KV_CAPACITY)"

# Emit the position-independent Q25FUL2 image explicitly.  This target is
# intentionally separate from the legacy Q25FUL1 position-0 export: producing
# a 32K ring materializes the full command graph and can take several minutes
# and hundreds of MiB of temporary storage.  Keep the package as the make
# target so an existing validated image is reused on subsequent invocations.
qwen25-static-reusable-package: $(QWEN25_STATIC_REUSABLE_PACKAGE)

# Build the exact ChatML "你好" prefix with the same quantized Q25FUL2 graph,
# export its first 30 positions of K/V, then install them in the package's
# reserved initial KV ring.  The package records the token hash and cached
# next token; SoC chat uses the cache only for an exact prefix match.
qwen25-static-prefill-cache-package: qwen25-static-reusable-package \
		$(QWEN25_STATIC_FULL_RUNNER)
	@set -eu; \
	mkdir -p "$(dir $(QWEN25_PREFILL_CACHE_PACKAGE))"; \
	cp --reflink=auto "$(QWEN25_STATIC_REUSABLE_PACKAGE)" "$(QWEN25_PREFILL_CACHE_PACKAGE)"; \
	kv_offset=$$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["kv_ring_file_offset"])' \
		"$(QWEN25_STATIC_REUSABLE_DIR)/manifest.json"); \
	weight_file=$$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["artifacts"]["weights"]["file"])' \
		"$(QWEN25_STATIC_REUSABLE_DIR)/manifest.json"); \
	QWEN25_CMODEL_SEQUENCE_FILE="$(QWEN25_32K_PROMPT_TOKENS)" \
	QWEN25_CMODEL_GENERATE_TOKENS=1 \
	QWEN25_CMODEL_KV_DUMP_PREFIX="$(QWEN25_PREFILL_KV_DUMP)" \
	"$(QWEN25_STATIC_FULL_RUNNER)" \
		"$(QWEN25_STATIC_REUSABLE_DIR)/full-token.structure.q25ful2.cmd128.bin" \
		"$(QWEN25_STATIC_REUSABLE_DIR)/full-token.embedding.i8.bin" \
		"$(QWEN25_STATIC_REUSABLE_DIR)/$$weight_file" \
		"$(QWEN25_STATIC_REUSABLE_DIR)/full-token.parameters-kv.bin" \
		"$(QWEN25_STATIC_REUSABLE_DIR)/full-token.layer-checkpoints.u32.bin" \
		"$$kv_offset" 151644 "$(QWEN25_PREFILL_TOKEN_OUTPUT)"; \
	next_token=$$(python3 -c 'import struct,sys; d=open(sys.argv[1],"rb").read(); n=sum(1 for x in open(sys.argv[2]) if x.strip()); print(struct.unpack_from("<I",d,(n-1)*4)[0])' \
		"$(QWEN25_PREFILL_TOKEN_OUTPUT)" "$(QWEN25_32K_PROMPT_TOKENS)"); \
	"$(QWEN25_CHAT_PYTHON)" compiler/tvm_backend/qwen25_prefill_cache.py \
		--package "$(QWEN25_PREFILL_CACHE_PACKAGE)" \
		--kv-dump "$(QWEN25_PREFILL_KV_DUMP)" \
		--tokens "$(QWEN25_32K_PROMPT_TOKENS)" --next-token "$$next_token" \
		--manifest-input "$(QWEN25_STATIC_REUSABLE_DIR)/manifest.json" \
		--manifest-output "$(QWEN25_PREFILL_CACHE_MANIFEST)"

# Explicit long-context entry point.  The exporter keeps this as a reusable
# ring graph rather than materializing one command image per position.
qwen25-static-32k-package: QWEN25_STATIC_KV_CAPACITY := 32768
qwen25-static-32k-package: qwen25-static-reusable-package

# Execute a real multi-position prompt followed by autoregressive decode in a
# single CModel process.  DDR/L1 backing memories remain live across every
# position, so this exercises the 32K KV ring rather than repeating a
# position-zero smoke test.
qwen25-cmodel-32k-dialogue: qwen25-static-32k-package $(QWEN25_STATIC_FULL_RUNNER)
	@kv_offset=$$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["kv_ring_file_offset"])' \
		"$(QWEN25_STATIC_REUSABLE_DIR)/manifest.json"); \
	weight_file=$$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["artifacts"]["weights"]["file"])' \
		"$(QWEN25_STATIC_REUSABLE_DIR)/manifest.json"); \
	QWEN25_CMODEL_SEQUENCE_FILE="$(QWEN25_32K_PROMPT_TOKENS)" \
	QWEN25_CMODEL_GENERATE_TOKENS="$(QWEN25_32K_GENERATE_TOKENS)" \
	"$(QWEN25_STATIC_FULL_RUNNER)" \
		"$(QWEN25_STATIC_REUSABLE_DIR)/full-token.structure.q25ful2.cmd128.bin" \
		"$(QWEN25_STATIC_REUSABLE_DIR)/full-token.embedding.i8.bin" \
		"$(QWEN25_STATIC_REUSABLE_DIR)/$$weight_file" \
		"$(QWEN25_STATIC_REUSABLE_DIR)/full-token.parameters-kv.bin" \
		"$(QWEN25_STATIC_REUSABLE_DIR)/full-token.layer-checkpoints.u32.bin" \
		"$$kv_offset" 151644 "$(QWEN25_32K_SEQUENCE_OUTPUT)" \
		2>&1 | tee "$(QWEN25_32K_VALIDATION_LOG)"

qwen25-promote-32k-package: qwen25-cmodel-32k-dialogue
	PYTHONPATH="$(PROJECT_ROOT)" python3 \
		compiler/tvm_backend/qwen25_promote_reusable_package.py \
		--artifact "$(QWEN25_STATIC_REUSABLE_DIR)" \
		--validation-log "$(QWEN25_32K_VALIDATION_LOG)" \
		--expected-generated-tokens $(QWEN25_32K_EXPECTED_TOKENS)

$(QWEN25_STATIC_REUSABLE_PACKAGE): Makefile \
		compiler/tvm_backend/qwen25_static_full_token.py \
		compiler/tvm_backend/token_byte_table.py \
		compiler/tvm_backend/qwen25_static_vertical_slice.py \
		compiler/tvm_backend/qwen25_static_full_package.py \
		$(QWEN25_NPU_COMPOSITION)/composition.json \
		$(QWEN25_AWQ_CALIBRATION) \
		$(QWEN25_AWQ_CHECKPOINT)/model.safetensors \
		$(QWEN25_TOKENIZER)/tokenizer.json
	conda run --no-capture-output -n tf_2_18 env PYTHONPATH="$(PROJECT_ROOT)" \
		python compiler/tvm_backend/qwen25_static_full_token.py \
			--checkpoint "$(QWEN25_AWQ_CHECKPOINT)" \
			--composition "$(QWEN25_NPU_COMPOSITION)" \
			--calibration "$(QWEN25_AWQ_CALIBRATION)" \
			--output "$(QWEN25_STATIC_REUSABLE_DIR)" \
			--kv-capacity "$(QWEN25_STATIC_KV_CAPACITY)" \
			--cross-layer-q-prefetch-batches "$(QWEN25_CROSS_LAYER_Q_PREFETCH_BATCHES)" \
			--reusable-context --tokenizer "$(QWEN25_TOKENIZER)" \
			--attention-chunk-tokens "$(QWEN25_STATIC_ATTENTION_CHUNK_TOKENS)"

$(QWEN25_STATIC_FULL_RUNNER): compiler/tests/qwen25_static_full_token_cmodel_runner.c \
		cmodel/build/libnpu_cmodel.a
	$(QWEN25_CHAT_CC) -std=c11 -O3 -Wall -Wextra -Werror -Wpedantic \
		-Icmodel/include $< cmodel/build/libnpu_cmodel.a -lm -o "$@"

qwen25-cmodel-static-position0: $(QWEN25_STATIC_FULL_DIR)/manifest.json \
		$(QWEN25_STATIC_FULL_RUNNER)
	@kv_offset=$$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["kv_ring_file_offset"])' \
		"$(QWEN25_STATIC_FULL_DIR)/manifest.json"); \
	weight_file=$$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["artifacts"]["weights"]["file"])' \
		"$(QWEN25_STATIC_FULL_DIR)/manifest.json"); \
	"$(QWEN25_STATIC_FULL_RUNNER)" \
		"$(QWEN25_STATIC_FULL_DIR)/full-token.structure.cmd128.bin" \
		"$(QWEN25_STATIC_FULL_DIR)/full-token.embedding.i8.bin" \
		"$(QWEN25_STATIC_FULL_DIR)/$$weight_file" \
		"$(QWEN25_STATIC_FULL_DIR)/full-token.parameters-kv.bin" \
		"$(QWEN25_STATIC_FULL_DIR)/full-token.layer-checkpoints.u32.bin" \
		"$$kv_offset" "$(QWEN25_STATIC_FULL_INPUT_TOKEN)" \
		"$(QWEN25_STATIC_FULL_DIR)/position0.out.bin"

qwen25-soc-numeric-package: $(QWEN25_STATIC_FULL_DIR)/manifest.json
	@test -f "$(QWEN25_STATIC_FULL_DIR)/position0.out.bin"
	conda run --no-capture-output -n tf_2_18 env PYTHONPATH="$(PROJECT_ROOT)" \
		python -m compiler.tvm_backend.qwen25_static_numeric_soc_package \
			--artifact "$(QWEN25_STATIC_FULL_DIR)" \
			--output "$(QWEN25_SOC_NUMERIC_PACKAGE)" \
			--cmodel-output "$(QWEN25_STATIC_FULL_DIR)/position0.out.bin" \
			--expected-output-token "$(QWEN25_SOC_NUMERIC_EXPECTED_TOKEN)"

qwen25-soc-numeric-performance-package: $(QWEN25_STATIC_FULL_DIR)/manifest.json
	@test -f "$(QWEN25_STATIC_FULL_DIR)/position0.out.bin"
	conda run --no-capture-output -n tf_2_18 env PYTHONPATH="$(PROJECT_ROOT)" \
		python -m compiler.tvm_backend.qwen25_static_numeric_soc_package \
			--artifact "$(QWEN25_STATIC_FULL_DIR)" \
			--output "$(QWEN25_SOC_NUMERIC_PACKAGE)" \
			--cmodel-output "$(QWEN25_STATIC_FULL_DIR)/position0.out.bin" \
			--expected-output-token "$(QWEN25_SOC_NUMERIC_EXPECTED_TOKEN)" \
			--continuous

$(QWEN25_STATIC_PROMPT_DIR)/manifest.json: Makefile \
		compiler/tvm_backend/qwen25_static_full_prompt.py \
		compiler/tvm_backend/qwen25_static_full_token.py \
		compiler/tvm_backend/qwen25_mqr4_mixed_image.py \
		$(QWEN25_NPU_COMPOSITION)/composition.json \
		$(QWEN25_AWQ_CALIBRATION) \
		$(QWEN25_AWQ_CHECKPOINT)/model.safetensors \
		$(QWEN25_TOKENIZER)/tokenizer.json
	conda run --no-capture-output -n tf_2_18 env PYTHONPATH="$(PROJECT_ROOT)" \
		python compiler/tvm_backend/qwen25_static_full_prompt.py \
			--checkpoint "$(QWEN25_AWQ_CHECKPOINT)" \
			--tokenizer "$(QWEN25_TOKENIZER)" \
			--composition "$(QWEN25_NPU_COMPOSITION)" \
			--calibration "$(QWEN25_AWQ_CALIBRATION)" \
			--output "$(QWEN25_STATIC_PROMPT_DIR)" \
			--prompt "$(QWEN25_CMODEL_PROMPT)" \
			--decode-positions "$(QWEN25_STATIC_DECODE_POSITIONS)" \
			--kv-capacity "$(QWEN25_STATIC_KV_CAPACITY)"

$(QWEN25_STATIC_PROMPT_RUNNER): compiler/tests/qwen25_static_prompt_cmodel_runner.c \
		cmodel/build/libnpu_cmodel.a
	$(QWEN25_CHAT_CC) -std=c11 -O3 -Wall -Wextra -Werror -Wpedantic \
		-Icmodel/include $< cmodel/build/libnpu_cmodel.a -lm -o "$@"

qwen25-cmodel-static-decode: $(QWEN25_STATIC_PROMPT_DIR)/manifest.json \
		$(QWEN25_STATIC_PROMPT_RUNNER)
	@kv_offset=$$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["kv_ring_file_offset"])' \
		"$(QWEN25_STATIC_PROMPT_DIR)/manifest.json"); \
	"$(QWEN25_STATIC_PROMPT_RUNNER)" \
		"$(QWEN25_STATIC_PROMPT_DIR)/full-prompt.cmd128.bin" \
		"$(QWEN25_STATIC_PROMPT_DIR)/full-prompt.embedding.i8.bin" \
		"$(QWEN25_STATIC_PROMPT_DIR)/mixed-weight-image/shared_weight_constants.bin" \
		"$(QWEN25_STATIC_PROMPT_DIR)/full-prompt.parameters-kv.bin" \
		"$(QWEN25_STATIC_PROMPT_DIR)/full-prompt.records.bin" \
		"$$kv_offset"

qwen25-cmodel-first-token: qwen25-deploy-package qwen25-quant-cpu-first-token
	$(MAKE) -C cmodel build/libnpu_cmodel.a
	$(QWEN25_CHAT_CC) -std=c11 -O3 -Wall -Wextra -Werror -Wpedantic \
		-Icmodel/include compiler/tests/qwen25_awq_stream_cmodel_runner.c \
		cmodel/build/libnpu_cmodel.a -lm -o "$(QWEN25_AWQ_STREAM_RUNNER)"
	conda run -n tf_2_18 env PYTHONPATH="$(PROJECT_ROOT)" \
		python compiler/examples/qwen3_int8/qwen25_awq_cmodel_decode.py \
			--model "$(QWEN25_AWQ_CHECKPOINT)" \
			--tokenizer "$(QWEN25_TOKENIZER)" \
			--composition "$(QWEN25_NPU_COMPOSITION)" \
			--runner "$(QWEN25_AWQ_STREAM_RUNNER)" \
			--prompt "$(QWEN25_CMODEL_PROMPT)" \
			$(QWEN25_CMODEL_QUANT_REFERENCE_ARGS) \
			$(QWEN25_CMODEL_FIRST_TOKEN_ARGS)

qwen25-cmodel-full-token: qwen25-deploy-package qwen25-quant-cpu-first-token
	$(MAKE) -C cmodel build/libnpu_cmodel.a
	$(QWEN25_CHAT_CC) -std=c11 -O3 -Wall -Wextra -Werror -Wpedantic \
		-Icmodel/include compiler/tests/qwen25_awq_stream_cmodel_runner.c \
		cmodel/build/libnpu_cmodel.a -lm -o "$(QWEN25_AWQ_STREAM_RUNNER)"
	conda run -n tf_2_18 env PYTHONPATH="$(PROJECT_ROOT)" \
		python compiler/examples/qwen3_int8/qwen25_awq_cmodel_decode.py \
			--model "$(QWEN25_AWQ_CHECKPOINT)" \
			--tokenizer "$(QWEN25_TOKENIZER)" \
			--composition "$(QWEN25_NPU_COMPOSITION)" \
			--runner "$(QWEN25_AWQ_STREAM_RUNNER)" \
			--prompt "$(QWEN25_CMODEL_PROMPT)" \
			--max-cycles 37037037 --cmodel-ddr-read-latency 6 \
			--full-cmodel-operators \
			$(QWEN25_CMODEL_QUANT_REFERENCE_ARGS) \
			$(QWEN25_CMODEL_FIRST_TOKEN_ARGS)

qwen25-cmodel-full-prompt-token: qwen25-deploy-package qwen25-quant-cpu-first-token
	$(MAKE) -C cmodel build/libnpu_cmodel.a
	$(QWEN25_CHAT_CC) -std=c11 -O3 -Wall -Wextra -Werror -Wpedantic \
		-Icmodel/include compiler/tests/qwen25_awq_stream_cmodel_runner.c \
		cmodel/build/libnpu_cmodel.a -lm -o "$(QWEN25_AWQ_STREAM_RUNNER)"
	conda run --no-capture-output -n tf_2_18 env PYTHONPATH="$(PROJECT_ROOT)" \
		python compiler/examples/qwen3_int8/qwen25_awq_cmodel_decode.py \
			--model "$(QWEN25_AWQ_CHECKPOINT)" \
			--tokenizer "$(QWEN25_TOKENIZER)" \
			--composition "$(QWEN25_NPU_COMPOSITION)" \
			--runner "$(QWEN25_AWQ_STREAM_RUNNER)" \
			--prompt "$(QWEN25_CMODEL_PROMPT)" \
			--max-cycles 1200000000 --cmodel-ddr-read-latency 6 \
			--full-prompt-cmodel \
			$(QWEN25_CMODEL_QUANT_REFERENCE_ARGS) \
			$(QWEN25_CMODEL_FIRST_TOKEN_ARGS)

qwen25-soc-staged-package: qwen25-deploy-package
	$(MAKE) -C cmodel build/libnpu_cmodel.a
	$(QWEN25_CHAT_CC) -std=c11 -O3 -Wall -Wextra -Werror -Wpedantic \
		-Icmodel/include compiler/tests/qwen25_awq_stream_cmodel_runner.c \
		cmodel/build/libnpu_cmodel.a -lm -o "$(QWEN25_AWQ_STREAM_RUNNER)"
	conda run -n tf_2_18 env PYTHONPATH="$(PROJECT_ROOT)" \
		python compiler/examples/qwen3_int8/qwen25_awq_cmodel_decode.py \
			--model "$(QWEN25_AWQ_CHECKPOINT)" \
			--tokenizer "$(QWEN25_TOKENIZER)" \
			--composition "$(QWEN25_NPU_COMPOSITION)" \
			--runner "$(QWEN25_AWQ_STREAM_RUNNER)" \
			--activation-bundle "$(QWEN25_SOC_ACTIVATIONS)" \
			--max-cycles 40000000
	PYTHONPATH="$(PROJECT_ROOT)" python3 \
		compiler/tvm_backend/qwen25_soc_staged_package.py \
			--composition "$(QWEN25_NPU_COMPOSITION)" \
			--activations "$(QWEN25_SOC_ACTIVATIONS)" \
			--output "$(QWEN25_SOC_PACKAGE)"

qwen25-soc-first-token: qwen25-soc-staged-package
	$(MAKE) -C soc sim-qwen25-staged \
		NPU_SOC_QWEN25_PACKAGE="$(QWEN25_SOC_PACKAGE)" \
		QWEN25_STAGED_MAX_CYCLES=50000000

qwen25-soc-chat-build:
	$(MAKE) -C soc sim-qwen25-interactive-build \
		NPU_MATRIX_PHYSICAL_PE_COUNT="$(NPU_MATRIX_PHYSICAL_PE_COUNT)" \
		NPU_COMPLEX_ONLINE_LANES="$(NPU_COMPLEX_ONLINE_LANES)" \
		NPU_AXI_DATA_WIDTH="$(NPU_AXI_DATA_WIDTH)" SYSTEM_AXI_DATA_WIDTH="$(SYSTEM_AXI_DATA_WIDTH)" \
		SOC_QWEN25_INTERACTIVE_OBJ="$(patsubst %/,%,$(dir $(QWEN25_SOC_CHAT_SIMULATOR)))"

# The default package is generated on demand.  An explicitly supplied package
# (for example a short 128-position regression image) must not trigger the
# expensive 32K export as an unrelated prerequisite.
ifeq ($(filter command line environment,$(origin QWEN25_SOC_CHAT_PACKAGE)),)
qwen25-soc-chat: qwen25-static-reusable-package
else
qwen25-soc-chat:
endif
	@test -f "$(QWEN25_SOC_CHAT_PACKAGE)" || \
		{ echo "missing Q25FUL1/Q25FUL2 package: $(QWEN25_SOC_CHAT_PACKAGE)" >&2; \
		  echo "select an existing package with:" >&2; \
		  echo "  make qwen25-soc-chat QWEN25_SOC_CHAT_PACKAGE=/absolute/path/model.bin" >&2; \
		  echo "one-position qwen25_static_numeric_*.bin files cannot run a ChatML prompt; use qwen25-static-reusable-package for 32K" >&2; exit 1; }
	@test -f "$(QWEN25_TOKENIZER)/tokenizer.json" || \
		{ echo "missing tokenizer: $(QWEN25_TOKENIZER)" >&2; exit 1; }
	@PYTHONPATH="$(PROJECT_ROOT)" python3 -m soc.tools.qwen25_soc_32k_acceptance \
		--package "$(QWEN25_SOC_CHAT_PACKAGE)" \
		--rtl-root "$(PROJECT_ROOT)/rtl" \
		--requested-context-tokens "$(QWEN25_SOC_CHAT_CONTEXT_TOKENS)" \
		--report "$(QWEN25_SOC_CHAT_LOG).preflight.json"
	$(MAKE) qwen25-soc-chat-build
	@test -x "$(QWEN25_SOC_CHAT_SIMULATOR)" || \
		{ echo "missing SoC chat simulator after build: $(QWEN25_SOC_CHAT_SIMULATOR)" >&2; exit 1; }
	"$(QWEN25_CHAT_PYTHON)" soc/tools/qwen25_soc_chat_frontend.py \
		--simulator "$(QWEN25_SOC_CHAT_SIMULATOR)" \
		--package "$(QWEN25_SOC_CHAT_PACKAGE)" \
		--tokenizer "$(QWEN25_TOKENIZER)" \
		--log "$(QWEN25_SOC_CHAT_LOG)" $(QWEN25_SOC_CHAT_ARGS)

# Build and launch the reusable 32K image without changing the legacy
# QWEN25_SOC_CHAT_PACKAGE default used by older position-specialized tests.
qwen25-soc-chat-q25ful2: qwen25-static-reusable-package
	$(MAKE) qwen25-soc-chat \
		QWEN25_SOC_CHAT_PACKAGE="$(QWEN25_STATIC_REUSABLE_PACKAGE)" \
		QWEN25_SOC_CHAT_ARGS="--max-new-tokens 512 --max-context-tokens $(QWEN25_STATIC_KV_CAPACITY)"

qwen25-soc-chat-uart-smoke: qwen25-soc-chat-build
	@test -f "$(QWEN25_SOC_CHAT_UART_SMOKE_PACKAGE)" || \
		{ echo "missing single-position Q25FUL1 smoke package: $(QWEN25_SOC_CHAT_UART_SMOKE_PACKAGE)" >&2; exit 1; }
	cd "$(PROJECT_ROOT)" && printf 'C\nX\n' | \
		NPU_SOC_QWEN25_INTERACTIVE_PACKAGE="$(QWEN25_SOC_CHAT_UART_SMOKE_PACKAGE)" \
		NPU_SOC_MAX_CYCLES=5000000 NPU_SOC_PROGRESS_CYCLES=1000000 \
		"$(QWEN25_SOC_CHAT_SIMULATOR)"

qwen35-native-plan:
	PYTHONPATH="$(PROJECT_ROOT)" python3 \
		compiler/tvm_backend/qwen35_native_npu_planner.py \
			--model "$(QWEN35_MODEL)" --context-tokens 1 \
			--output "$(QWEN35_PLAN_DIR)/decode_plan_ctx1.json"
	PYTHONPATH="$(PROJECT_ROOT)" python3 \
		compiler/tvm_backend/qwen35_native_npu_planner.py \
			--model "$(QWEN35_MODEL)" --context-tokens 4096 \
			--output "$(QWEN35_PLAN_DIR)/decode_plan_ctx4096.json"

$(QWEN25_CHAT_PYTHON_BIN): compiler/examples/qwen3_int8/chat_python_frontend.cpp Makefile
	mkdir -p "$(dir $(QWEN25_CHAT_PYTHON_BIN))"
	$(QWEN25_CHAT_CXX) -std=c++17 -O3 -Wall -Wextra -Werror -Wpedantic \
		-DQWEN25_REQUIRE_AWQ "$<" -o "$@"

qwen25-python-gpu-build: $(QWEN25_CHAT_PYTHON_BIN)

qwen25-python-gpu: qwen25-python-gpu-build
	env \
		TMPDIR="$(TEMP_ROOT)" TEMP="$(TEMP_ROOT)" TMP="$(TEMP_ROOT)" \
		PYTHONPATH="$(PROJECT_ROOT):$(PROJECT_ROOT)/.work/tvm_ffi_runtime:$(PROJECT_ROOT)/compiler/apache-tvm/python:$(TVM_COMPILER_DIR):$(TRADITIONAL_COMPILER_DIR):$(PROJECT_ROOT)/compiler:$(TVM_PYTHON_SITE)" \
		LD_LIBRARY_PATH="$(PROJECT_ROOT)/.work/tvm_build/lib" \
		"$(QWEN25_CHAT_PYTHON_BIN)" \
			--python "$(QWEN25_CHAT_PYTHON)" \
			--worker "$(PROJECT_ROOT)/compiler/examples/qwen3_int8/chat_python_worker.py" \
			--model "$(QWEN25_AWQ_CHECKPOINT)" \
			--tokenizer "$(QWEN25_TOKENIZER)" --require-awq \
			--device cuda \
			--model-label Qwen2.5-0.5B-Instruct \
			$(QWEN25_SAMPLING_ARGS) $(QWEN25_CHAT_PYTHON_ARGS)

qwen25-python-cpu: qwen25-python-gpu-build
	env \
		TMPDIR="$(TEMP_ROOT)" TEMP="$(TEMP_ROOT)" TMP="$(TEMP_ROOT)" \
		PYTHONPATH="$(PROJECT_ROOT):$(PROJECT_ROOT)/.work/tvm_ffi_runtime:$(PROJECT_ROOT)/compiler/apache-tvm/python:$(TVM_COMPILER_DIR):$(TRADITIONAL_COMPILER_DIR):$(PROJECT_ROOT)/compiler:$(TVM_PYTHON_SITE)" \
		LD_LIBRARY_PATH="$(PROJECT_ROOT)/.work/tvm_build/lib" \
		"$(QWEN25_CHAT_PYTHON_BIN)" \
			--python "$(QWEN25_CHAT_PYTHON)" \
			--worker "$(PROJECT_ROOT)/compiler/examples/qwen3_int8/chat_python_worker.py" \
			--model "$(QWEN25_AWQ_CHECKPOINT)" \
			--tokenizer "$(QWEN25_TOKENIZER)" --require-awq \
			--device cpu \
			--model-label Qwen2.5-0.5B-Instruct \
			$(QWEN25_SAMPLING_ARGS) $(QWEN25_CHAT_PYTHON_ARGS)

lfm2-reference-chat:
	@test -f "$(LFM2_MODEL)" || \
		{ echo "missing $(LFM2_MODEL)" >&2; exit 1; }
	PYTHONPATH="$(TVM_COMPILER_DIR):$(TRADITIONAL_COMPILER_DIR)" \
		"$(LFM2_CHAT_PYTHON)" \
			compiler/examples/lfm2_350m/lfm2_reference_chat.py \
			--model "$(LFM2_MODEL)" $(LFM2_REFERENCE_CHAT_ARGS)

cmodel/build/libnpu_cmodel.a:
	$(MAKE) -C cmodel build/libnpu_cmodel.a

$(LFM2_CMODEL_RUNNER): Makefile \
		compiler/tests/lfm2_static_decode_session_cmodel_runner.c \
		cmodel/build/libnpu_cmodel.a
	mkdir -p "$(dir $@)"
	$(LFM2_CMODEL_CC) -std=c11 -O3 -Wall -Wextra -Werror -Wpedantic \
		-Icmodel/include compiler/tests/lfm2_static_decode_session_cmodel_runner.c \
		cmodel/build/libnpu_cmodel.a -lm -o "$@"

lfm2-cmodel-chat-build: $(LFM2_CMODEL_RUNNER)

lfm2-cmodel-chat: lfm2-cmodel-chat-build
	@test -f "$(LFM2_MODEL)" || \
		{ echo "missing $(LFM2_MODEL)" >&2; exit 1; }
	@test -f "$(LFM2_CMODEL_POSITION_MANIFEST)" || \
		{ echo "missing $(LFM2_CMODEL_POSITION_MANIFEST)" >&2; exit 1; }
	PYTHONPATH="$(TRADITIONAL_COMPILER_DIR)" \
		"$(LFM2_CHAT_PYTHON)" \
			compiler/examples/lfm2_350m/lfm2_cmodel_chat.py \
			--model "$(LFM2_MODEL)" \
			--runner "$(LFM2_CMODEL_RUNNER)" \
			--position-manifest "$(LFM2_CMODEL_POSITION_MANIFEST)" \
			$(LFM2_CMODEL_CHAT_ARGS)

clean:
	$(MAKE) -C cmodel clean
	$(MAKE) -C driver clean
	$(MAKE) -C rtl clean
	rm -f "$(QWEN3_CHAT_BIN)" "$(QWEN3_CHAT_PYTHON_BIN)" \
		"$(QWEN3_CHAT_CMODEL_LIB)" "$(QWEN3_CHAT_RTL_SIM_LIB)" \
		"$(QWEN3_CHAT_RTL_SIMV)"
	rm -rf "$(QWEN3_CHAT_RTL_SIMV).daidir" \
		"$(PROJECT_ROOT)/.work/qwen3_int8/rtl_sim_gen"

include compiler/performance.mk
