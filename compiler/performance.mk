# 快速性能筛选在远端运行；不编译、不启动完整模型仿真。
NPU_ESTIMATE_HOST ?= ua437-tcp-relay
NPU_ESTIMATE_REMOTE_ROOT ?= /media/proj_tmp/Transformer_NPU
NPU_ESTIMATE_DOCUMENT ?=
NPU_ESTIMATE_PROFILE ?= docs/logs/data/npu_task_service_vu13p_transpose_20261026.json
NPU_ESTIMATE_CONTEXT ?= 1024
NPU_ESTIMATE_OUTPUT ?= .work/npu_token_estimate.json
NPU_ESTIMATE_ARGS ?=

.PHONY: npu-token-estimate
npu-token-estimate:
	@test -n "$(NPU_ESTIMATE_DOCUMENT)" || { echo 'Set NPU_ESTIMATE_DOCUMENT to the exported .npuasm.json path on the remote host.'; exit 2; }
	ssh "$(NPU_ESTIMATE_HOST)" 'cd "$(NPU_ESTIMATE_REMOTE_ROOT)" && mkdir -p .work && python3 soc/tools/estimate_npu_token.py --document "$(NPU_ESTIMATE_DOCUMENT)" --cost-profile "$(NPU_ESTIMATE_PROFILE)" --context-tokens "$(NPU_ESTIMATE_CONTEXT)" --output "$(NPU_ESTIMATE_OUTPUT)" $(NPU_ESTIMATE_ARGS)'
