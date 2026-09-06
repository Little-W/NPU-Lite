# Canonical NPU software sources remain in the repository root driver/ tree.
# Include this fragment from a target-specific bare-metal makefile.
NPU_DRIVER_ROOT ?= $(PROJECT_ROOT)/driver
NPU_DRIVER_INCLUDES := -I$(NPU_DRIVER_ROOT)/include
NPU_DRIVER_SRCS := \
	$(NPU_DRIVER_ROOT)/src/npu_driver_command.c \
	$(NPU_DRIVER_ROOT)/src/npu_driver_device.c \
	$(NPU_DRIVER_ROOT)/src/npu_driver_memory.c \
	$(NPU_DRIVER_ROOT)/src/npu_driver_runtime.c \
	$(NPU_DRIVER_ROOT)/src/npu_direct_panel.c \
	$(NPU_DRIVER_ROOT)/src/npu_tvm_runtime.c
