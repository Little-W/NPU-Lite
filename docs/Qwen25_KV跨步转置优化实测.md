# Qwen2.5 KV 跨步转置优化实测

日期：2026-09-30

## 目标与变更

当前整机目标为 DDR timing SoC 在 100 MHz 等效频率下平均达到 2 个完整可见输出 token/s，即不超过 50,000,000 SoC 周期/输出 token；FPGA 侧继续要求 `xc7a200tfbg484-3` 在 120 MHz 约束下可综合，并以实现后的 setup WNS 作为时序验收证据。

Qwen2.5 可复用 Attention 的 K 历史以 512-byte 记录跨度存放，每行 K 数据为 128 byte。旧图先通过 `PACK` 收集 16 个非连续 K 行，再调用 `TRANSPOSE_2D` 写成 Direct B-panel。新路径扩展 `TRANSPOSE_2D`，允许指令内携带以 16 byte 为单位的可选源行跨度；对 16 行 tile 直接从 KV 环形区转置到连续 panel，跳过临时缓冲区和一次 L1 写读。跨度字段为零时保留原紧凑行 ABI。

转置读取范围按

\[
  S_{src}=(R-1)\cdot stride_{src}+rowBytes_{src}
\]

计算。本例为 \(15\cdot512+128=7,808\) byte；转置结果为 2,048 byte。assembler、RTL inline descriptor decoder 和 CModel 使用相同字段及边界检查，拒绝小于源行宽、非 16-byte 对齐或字段不可表示的 stride。

## 公平 CModel 对照

基线与候选使用同一导出流程、同一 AWQ 权重/量化参数和同一固定 30-token ChatML 输入；唯一开关是是否将密集 16 行 K tile 的 `PACK + TRANSPOSE_2D` 合为跨步 `TRANSPOSE_2D`。

| 项目 | 基线 | 跨步转置 | 变化 |
| --- | ---: | ---: | ---: |
| CModel 命令数 | 76,367 | 75,983 | -384（24 层各少 16 条） |
| 首位置周期 | 38,141,330 | 37,940,882 | -200,448（-0.53%） |
| 固定序列输出 | 30 个 token | 30 个 token | 逐 token 完全相同 |

30-token 输出文件 SHA-256 均为 `319607bb952654bad9f2234ff176f2ce6e2aba359649855e63b5f4ecf607bcb3`。按 100 MHz 将 CModel 首位置周期机械换算为约 2.63 token/s，只表示无 SoC DDR 时序模型的模型周期基线，不能替代 SoC 的 DDR 仿真测量，也不能证明目标达成。

## 验证与限制

远端编译器单测 76 项、CModel 单测 44 项通过；新增 inline RTL smoke 通过，SoC Verilator O3 构建通过。完整 RTL `control-test` 被既有 `tb_scheduler_join_fence` 双释放/新任务准入断言挡住，尚未运行到本次 inline smoke；本次专属 smoke 单独通过。

正在运行的 DDR SoC 长对话使用旧 v31 包，300M SoC 周期时仍在首轮 prefill，尚未产生 assistant token，因此本优化还没有整机周期或可见文字吞吐数据。当前测得的 0.53% CModel 收益很小，只证明移除冗余 L1 搬运在功能和 CModel 周期上正向；不应把它外推为 DDR SoC 提速。

120 MHz 全 SoC Vivado 作业尚未产出 utilization、timing summary 或最终 WNS；而且现有作业启动时的 RTL 快照早于跨步 stride decoder 更新。本变更仍需在最新 RTL 上完成 `xc7a200tfbg484-3` 120 MHz 全 SoC 综合/实现，才能确认可综合和时序余量。

下一步优化必须优先减少每输出 token 的 DDR 读周期与 DMA/L1 空窗，并以同一 SoC RTL、相同 ChatML、相同 DDR 时序模型进行 A/B 测量。目标验收按完整输出文字计时；位置吞吐、DDR active-window 带宽或单算子周期都不能代替完整 token/s。
