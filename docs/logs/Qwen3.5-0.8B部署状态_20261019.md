# Qwen3.5-0.8B 部署状态记录（2026-10-19）

本文件记录 Qwen3.5-0.8B INT4/Gated DeltaNet 部署工作的阶段状态。模型的稳定结构、递推方程、DDR 容量推导、硬件要求和验收条件见[部署设计文档](../Qwen3.5-0.8B-INT4与GatedDeltaNet部署设计.md)。下列状态仅表示本次记录时已有的实现与测试，不表示整模型部署通过。

## 已有规划器与测试

已新增 `compiler/tvm_backend/qwen35_native_npu_planner.py`。它读取官方配置并生成静态 operator inventory，列出 18 个 Gated DeltaNet 递推、6 个 Full Attention、MLP、LM Head 与所需硬件，同时对 context=1 和 context=4096 输出可机读周期预算。

已生成的本地规划文件：

```text
.work/qwen3_5_0_8b_int4/decode_plan_ctx1.json
.work/qwen3_5_0_8b_int4/decode_plan_ctx4096.json
```

规划器单元测试检查官方层型分布、752,393,024 个参数、每层 262,144 个元素的 Gated DeltaNet 状态、4K KV 流量和每层递推算子数量。

复现静态规划的命令：

```sh
python compiler/tvm_backend/qwen35_native_npu_planner.py \
  --model .work/models/qwen3_5_0_8b \
  --context-tokens 4096 \
  --output .work/qwen3_5_0_8b_int4/decode_plan_ctx4096.json
```

## 未完成的验收

截至本记录，真实权重量化、Gated DeltaNet 状态精度实验、完整 CModel token 与 SoC token 尚未完成。现有规划器与周期下界只证明静态工作量已被计算，不能证明量化精度、端到端正确性、长对话记忆或目标性能达标。
