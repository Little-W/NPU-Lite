PROJECT_ROOT := $(abspath .)
TRADITIONAL_COMPILER_DIR := $(PROJECT_ROOT)/compiler/traditional
TVM_COMPILER_DIR := $(PROJECT_ROOT)/compiler/tvm_backend
TEMP_ROOT := $(PROJECT_ROOT)/.work/tmp
$(shell mkdir -p "$(TEMP_ROOT)")
export TMPDIR := $(TEMP_ROOT)
export TMP := $(TEMP_ROOT)
export TEMP := $(TEMP_ROOT)

.PHONY: test compiler-test cmodel-test driver-test relocation-test \
	rtl-lint rtl-test million-transformer-test tvm-aot-test clean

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
		PYTHONPATH="$(PROJECT_ROOT)/.work/tvm_ffi_runtime:$(PROJECT_ROOT)/compiler/apache-tvm-v0.24.0/python:$(TVM_COMPILER_DIR):$(TRADITIONAL_COMPILER_DIR):$(PROJECT_ROOT)/compiler" \
		LD_LIBRARY_PATH="$(PROJECT_ROOT)/.work/tvm_v024_build/lib" \
		python -m unittest \
			compiler.tests.test_tvm_static_aot \
			compiler.tests.test_tvm_mixed_host_cmodel_e2e \
			compiler.tests.test_tvm_large_matrix_cmodel_e2e \
			compiler.tests.test_tvm_direct_array_relax_e2e -v

clean:
	$(MAKE) -C cmodel clean
	$(MAKE) -C driver clean
	$(MAKE) -C rtl clean
