# LFM2.5性能预算串行与T17验证记录

### 3.1 当前静态片段的严格串行 CModel 基线（2026-09-09）

本节补充的是当前真实实现的反证基线，不能与第 9 节的流水目标混用。命令由
`lfm2_static_frontend.py` 的真实 GGUF/校准参数生成；参考模型使用
`npu_config_reference()`、1 MiB L1、16 bank、两周期 L1 读延迟和 32 项 task 表。
每个片段通过 `npu_model_submit_wire()` 提交并执行，`model.cycle` 是 CModel 总周期。
该模型的 weight image 位于 host memory，DMA 使用参考模型的理想 8 byte/cycle 和固定
读写延迟（读 25、写 17 cycle），**没有施加 SoC DDR 控制器的带宽、仲裁、bank 冲突或
命令取指时延**；因此下面是“现有 ordered cmd128 依赖链”的周期，既不是 DDR 性能结果，
也不是 FPGA/SoC 整 token 测量。

| 组件（真实静态片段） | 命令数，2K / 4K | CModel 周期，2K / 4K | 证据与范围 |
| --- | ---: | ---: | --- |
| token embedding + ShortConv 第 0 层完整层 | 4,405 / 4,405 | 4,346,903 / 4,346,903 | 真实 GGUF 第一个词条、FP32/INT8 residual 与 3,072 state 字节门禁 |
| 其余 9 个 ShortConv 完整层 | 39,568 / 39,568 | 39,096,566 / 39,096,566 | 9 个独立层的精确和；每层为 4,344,060～4,344,064 cycle |
| 6 个 Attention 完整层 | 163,789 / 302,797 | 39,602,570 / 54,685,322 | 含 front、分片 QK/Softmax/PV、O、residual 和同层 FFN |
| 末级 RMSNorm | 11 / 11 | 2,218 / 2,218 | 1,024 元素、8 个 Complex 分片；独立片段含窗口边界控制 |
| Q6_K LM Head | 20,488 / 20,488 | 31,322,132 / 31,322,132 | `1024×65536` 原生 Q6 Direct + FP32 Reduce 静态内核 |
| 65,536 logits FP32 Argmax | 256 / 256 | 18,688 / 18,688 | 255 个 partial + 1 个 final Complex `ARGMAX` |
| **组件串行和** | **228,517 / 367,525** | **114,389,077 / 129,471,829** | 自包含片段相加；连续 program 的边界控制最多只会消除极小常数，不能改变结论 |

4K 的 129,471,829 cycle 等于 1.29471829 s/token，只有 0.772 token/s；要达到
2 token/s 必须小于等于 50,000,000 cycle/token。因而当前还差 79,471,829 cycle，
现有“按层 ordered 拼接”的策略必须替换，不应继续在这一条串行序列上做微小压缩。

为避免只以命令数判断瓶颈，表中每个 task 的 `end_cycle-start_cycle` 也按引擎归集。
当前片段全部以完成事件串接，故 CModel 总周期恰好等于“各引擎 active 周期之和”再加
每条 inline command 的一个准入周期。该归因说明主要损失位于现有 DMA/L1 顺序通路，
不是 Matrix MAC 本身；它不代表未来流水设计中各引擎会继续串行占用这些周期。

| 引擎 | 4K 命令数 | task active 周期和 | 准入周期 | 当前串行归因周期 |
| --- | ---: | ---: | ---: | ---: |
| Control | 52 | 52 | 52 | 104 |
| DMA | 164,739 | 123,405,828 | 164,739 | 123,570,567 |
| Matrix | 141,952 | 567,808 | 141,952 | 709,760 |
| Vector | 2,944 | 67,712 | 2,944 | 70,656 |
| Complex | 57,838 | 5,062,904 | 57,838 | 5,120,742 |
| **合计** | **367,525** | **129,104,304** | **367,525** | **129,471,829** |

Attention core 的上下文长度缩放也已直接运行，而非按 FLOP 外推：单个 layer 在
T=17、2,048、4,096 时分别为 408/23,204/46,372 条命令和
23,233/2,514,757/5,028,549 cycle。第 4K 片段中一层完整 Attention 为
9,114,218～9,114,226 cycle，其中 DMA active 为 8,595,327 cycle、Matrix 为
85,504、Complex 为 379,606；ShortConv 完整层则为约 4.344M cycle（DMA active
4,165,999）。LM Head 的 31,322,132 cycle 中 DMA active 为 30,171,141，Matrix
16,384，Complex 1,114,112。这些数值是后文排优先级的直接依据。

可复核的已提交门禁在
[test_lfm2_static_frontend.py](../../compiler/tests/test_lfm2_static_frontend.py) 中：
`test_real_q6_embedding_kernel_matches_cmodel`、完整首层 CModel 门禁、
`test_attention_context_core_*` 与完整 Attention 层门禁生成相同类型的 cmd128。
本次总和用同一参考 CModel 对各自包含的真实命令 image 再运行一次；它在完整连续
program 合入前是严格的组件基线。完整 T=17 program 已在下一节另行实测，不能把两种
context、两种图像和两种边界条件混成同一项周期。

### 3.2 连续完整 token 的 T=17 CModel 门禁（2026-09-09）

`compiler/tests/test_lfm2_static_decode_cmodel.py` 以真实 GGUF 和 calibration 构造
`context_length=32, position=16` 的完整静态图，因此 `valid_tokens=17`。它导出 134 MiB
原生 Q6_K embedding image 和应用 Final QNorm patch 后的 265 MiB external weight image，
为 6 个 Attention layer 提供确定性的全零 KV backing store，然后运行完整 16-layer、
Final RMSNorm、Q6_K LM Head 和 FP32 Argmax image。这个测试不将“image 能 assemble”
当作通过：每批最多 32 项；每条 `SET_WEIGHT_WINDOW` 或 `SET_KV_WINDOW` 都独立
submit/run/query，避免后续 inline command 在旧 GADDR root 下被解码；每个 task 都查询并
acknowledge 后才允许 10-bit command ID 重用。

实际结果如下。

| 项目 | 实测值 |
| --- | ---: |
| 固定 position / valid tokens | 16 / 17 |
| 完整 cmd128 命令数 | 91,710 |
| submit batch 数 | 2,886 |
| `SET_WEIGHT_WINDOW` / `SET_KV_WINDOW` | 15 / 0 |
| isolated window batch 数 | 15 |
| accepted / task success / task failed | 91,710 / 91,710 / 0 |
| CModel cycle | 99,440,212 |
| 100 MHz 等效时间 / 吞吐 | 0.99440212 s/token / 1.005629 token/s |
| Argmax Host-L1 scalar | token 1,463，写入 `0x9e000` |
| DMA active / DMA–compute overlap | 95,507,120 / 0 cycle |
| DMA read / write | 263,733,504 / 6,144 byte |
| Matrix MAC / accumulate | 80,128 / 20,032 cycle |
| Complex / Vector active | 3,762,246 / 70,656 cycle |
| L1 bank / Matrix hazard / DMA stall | 0 / 0 / 0 cycle |

该结果没有 fault：runner 对任一 submit、run 或 query 非 `NPU_STATUS_SUCCESS` 都立即失败，
并在结束时检查 NPU idle、Argmax 覆盖 sentinel、token 小于 65,536。完整原始输出保存在
`.work/logs/lfm2_static_decode_cmodel_20260909_final.log`。

同一门禁现已输出完整 engine telemetry，复跑日志为
`.work/logs/lfm2_static_decode_cmodel_20260909_perf.log`。这组计数将问题收敛到一个可验证的
事实：完整图当前把 DMA 活跃的 95,507,120 cycle 与 Matrix、Complex 完全串行，DMA–compute
overlap 为零；L1 bank、DMA stall 和 Matrix hazard 又都为零。因此不能把当前 1.006 token/s
归因于 PE 算力不足或 L1 bank 冲突。首个性能修改必须让权重/scale/KV 的 DMA 在双缓冲 bank
中预取，并以 Event 只约束实际 RAW/WAR/WAW 边界；仅提升 Matrix 频率或削减少量运算无法填补
49,440,212-cycle 差距。该计数仍是 CModel 口径，不包含 SoC DDR 控制器、命令取指和 CPU 轮询。

**T=17 的 1.006 token/s 与 4K 的 0.772 token/s 不能直接当作同一个程序的线性缩放。**
前者是 91,710 条连续完整命令、17 个有效 KV token 的实际 CModel run；后者是 367,525 条
自包含静态片段在 4,096 个有效 KV token 下的保守串行和。4K 总数比 T=17 多 275,815 条
命令、30,031,617 cycle，其中主要增量来自随 `valid_tokens` 扩展的 6 个 Attention tiled
QK/Softmax/PV/KV 路径；单个 Attention core 已独立测得 T=17 为 23,233 cycle、4K 为
5,028,549 cycle。与此同时，ShortConv、各层固定权重投影和 31.322M-cycle LM Head 在两档
context 中基本不随 T 缩放，且组件和与连续图的 stage 边界不同。因此这两个数字共同说明
当前 ordered 实现尚未满足 50M-cycle 目标：T=17 仍超出 49,440,212 cycle，4K 组件基线则
超出 79,471,829 cycle；4K 连续整 token 的最终数字仍需动态长度/掩码语义和完整 CModel
门禁产生，不能从 1.006 token/s 外推。
