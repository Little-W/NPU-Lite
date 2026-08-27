PROJECT_ROOT := $(abspath ../..)
TEMP_ROOT := $(PROJECT_ROOT)/.work/tmp
$(shell mkdir -p "$(TEMP_ROOT)")
export TMPDIR := $(TEMP_ROOT)
export TMP := $(TEMP_ROOT)
export TEMP := $(TEMP_ROOT)

MODELS := rnn gru lstm cnn transformer
LARGE_MODELS := large_transformer
STRESS_MODELS := million_transformer large_matrix_transformer
MODEL_DTYPES := int8 int16

.PHONY: all test model compile check test-gcc test-clang \
	test-sanitize regress clean large-test large-model \
	large-compile large-check large-clean relocation-test \
	million-test million-model million-compile million-check \
	million-clean matrix-test matrix-model matrix-compile \
	matrix-check matrix-clean stress-test \
	dtype-test large-dtype-test stress-dtype-test \
	$(MODELS) $(LARGE_MODELS) $(STRESS_MODELS)

all: test

test: $(MODELS)

$(MODELS):
	$(MAKE) -C $@ test

$(LARGE_MODELS):
	$(MAKE) -C $@ test

$(STRESS_MODELS):
	$(MAKE) -C $@ test

large-test: $(LARGE_MODELS)

large-model:
	$(MAKE) -C large_transformer model

large-compile:
	$(MAKE) -C large_transformer compile

large-check:
	$(MAKE) -C large_transformer check

large-clean:
	$(MAKE) -C large_transformer clean

relocation-test:
	$(MAKE) -C relocation test

million-test:
	$(MAKE) -C million_transformer test

million-model:
	$(MAKE) -C million_transformer model

million-compile:
	$(MAKE) -C million_transformer compile

million-check:
	$(MAKE) -C million_transformer check

million-clean:
	$(MAKE) -C million_transformer clean

matrix-test:
	$(MAKE) -C large_matrix_transformer test

matrix-model:
	$(MAKE) -C large_matrix_transformer model

matrix-compile:
	$(MAKE) -C large_matrix_transformer compile

matrix-check:
	$(MAKE) -C large_matrix_transformer check

matrix-clean:
	$(MAKE) -C large_matrix_transformer clean

stress-test: $(STRESS_MODELS)

dtype-test:
	@for dtype in $(MODEL_DTYPES); do \
		$(MAKE) test MODEL_DTYPE=$$dtype || exit $$?; \
	done

large-dtype-test:
	@for dtype in $(MODEL_DTYPES); do \
		$(MAKE) large-test MODEL_DTYPE=$$dtype || exit $$?; \
	done

stress-dtype-test:
	@for dtype in $(MODEL_DTYPES); do \
		$(MAKE) stress-test MODEL_DTYPE=$$dtype || exit $$?; \
	done

model:
	@for model in $(MODELS); do \
		$(MAKE) -C $$model model || exit $$?; \
	done

compile:
	@for model in $(MODELS); do \
		$(MAKE) -C $$model compile || exit $$?; \
	done

check:
	@for model in $(MODELS); do \
		$(MAKE) -C $$model check || exit $$?; \
	done

test-gcc:
	@for model in $(MODELS); do \
		$(MAKE) -C $$model test-gcc || exit $$?; \
	done

test-clang:
	@for model in $(MODELS); do \
		$(MAKE) -C $$model test-clang || exit $$?; \
	done

test-sanitize:
	@for model in $(MODELS); do \
		$(MAKE) -C $$model test-sanitize || exit $$?; \
	done

regress:
	@for model in $(MODELS); do \
		$(MAKE) -C $$model regress || exit $$?; \
	done

clean:
	@for model in $(MODELS); do \
		$(MAKE) -C $$model clean || exit $$?; \
	done
	$(MAKE) -C large_transformer clean
	$(MAKE) -C relocation clean
	$(MAKE) -C million_transformer clean
	$(MAKE) -C large_matrix_transformer clean
