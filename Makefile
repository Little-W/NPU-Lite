.PHONY: test compiler-test cmodel-test driver-test relocation-test \
	rtl-lint rtl-test million-transformer-test clean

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

clean:
	$(MAKE) -C cmodel clean
	$(MAKE) -C driver clean
	$(MAKE) -C rtl clean
