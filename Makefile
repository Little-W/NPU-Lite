PROJECT_ROOT := $(abspath .)
TRADITIONAL_COMPILER_DIR := $(PROJECT_ROOT)/compiler/traditional
TVM_COMPILER_DIR := $(PROJECT_ROOT)/compiler/tvm_backend
TVM_PYTHON_SITE = $(shell conda run -n tf_2_18 python -S -c \
	"import sysconfig; print(sysconfig.get_paths()['purelib'])" \
	2>/dev/null | sed -n '/./p' | tail -n 1)
TEMP_ROOT := $(PROJECT_ROOT)/.work/tmp
$(shell mkdir -p "$(TEMP_ROOT)")
export TMPDIR := $(TEMP_ROOT)
export TMP := $(TEMP_ROOT)
export TEMP := $(TEMP_ROOT)

.PHONY: test compiler-test cmodel-test driver-test relocation-test \
	rtl-lint rtl-test million-transformer-test tvm-aot-test \
	qwen3-int8-test qwen3-chat-build qwen3-chat clean

QWEN3_MODEL ?= Qwen/Qwen3-0.6B
QWEN3_ARGS ?= --token-ids 151643 --compare-float --require-top1-match
QWEN3_CHAT_ARGS ?= --backend numpy --max-new-tokens 8 --max-context-tokens 64
QWEN3_CHAT_CXX ?= c++
QWEN3_CHAT_CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Werror -Wpedantic
QWEN3_CHAT_BIN := $(PROJECT_ROOT)/.work/qwen3_int8/qwen3_chat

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
			--model "$(QWEN3_MODEL)" --backend cmodel $(QWEN3_ARGS)

$(QWEN3_CHAT_BIN): compiler/examples/qwen3_int8/chat_frontend.cpp
	mkdir -p "$(dir $(QWEN3_CHAT_BIN))"
	$(QWEN3_CHAT_CXX) $(QWEN3_CHAT_CXXFLAGS) "$<" -o "$@"

qwen3-chat-build: $(QWEN3_CHAT_BIN)

qwen3-chat: qwen3-chat-build
	conda run --no-capture-output -n tf_2_18 env \
		TMPDIR="$(TEMP_ROOT)" TEMP="$(TEMP_ROOT)" TMP="$(TEMP_ROOT)" \
		PYTHONPATH="$(PROJECT_ROOT)/.work/tvm_ffi_runtime:$(PROJECT_ROOT)/compiler/apache-tvm/python:$(TVM_COMPILER_DIR):$(TRADITIONAL_COMPILER_DIR):$(PROJECT_ROOT)/compiler:$(TVM_PYTHON_SITE)" \
		LD_LIBRARY_PATH="$(PROJECT_ROOT)/.work/tvm_build/lib" \
		"$(QWEN3_CHAT_BIN)" \
			--worker "$(PROJECT_ROOT)/compiler/examples/qwen3_int8/chat_worker.py" \
			--model "$(QWEN3_MODEL)" $(QWEN3_CHAT_ARGS)

clean:
	$(MAKE) -C cmodel clean
	$(MAKE) -C driver clean
	$(MAKE) -C rtl clean
	rm -f "$(QWEN3_CHAT_BIN)"
