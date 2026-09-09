# LFM2.5-350M 100 MHz 下 2 token/s 精确性能预算

## 1. 结论与成立条件

稳态 decode 的目标是 100 MHz 下每个新 token 不超过 50,000,000 cycle，即至少 2 token/s。prefill 单独计量。

当前代码还不能证明已经达到目标。2026-09-09 对已能生成的真实静态片段逐段执行参考 CModel：4K context 的独立片段串行合计为 **129,471,829 cycle/token**，即 **0.772 token/s**；2K 为 **114,389,077 cycle/token**，即 0.874 token/s。它比 50,000,000-cycle 目标多 79,471,829 cycle。这个结果使用 CModel 的理想 8 byte/cycle DMA 估算和固定事务延迟，不接入 SoC DDR 控制器时序、仲裁或命令取指；它反映当前 cmd128 顺序、L1/engine 模型和任务依赖，已足以证明“把现有片段按当前 ordered 方式拼接”不能实现 2 token/s。

真实 GGUF 权重按旧 Q4/Q6 planner 全量展开后，Matrix 在无停顿的两周期 L1 测试模型中需要 18,207,872 cycle，Complex 归约需要 38,747,392 cycle。二者串行时已经达到 56,955,264 cycle；即使实现指令级 A 保留，仍为 53,643,354 cycle，尚未包括 Attention、ShortConv 非线性部分、DDR 等待和 CPU 工作。现在已有一份将 16 层、末级 Norm、LM Head 和 Argmax 连续汇编并实际执行的固定位置整 token program：T=17（编译 context=32、position=16）为 99,440,212 CModel cycle，即 1.006 token/s。它证明整条命令和数据路径连通，但同样不冒充 SoC 整 token 实测值；4K 的 129,471,829 仍是独立组件在另一工作负载上的严格串行和。

可实现方案采用以下五项强制条件：

1. DDR 64-bit 接口在 100 MHz 下持续达到至少 640 MB/s；
2. Q4_0/Q6_K 权重保持 GGUF 原生压缩存储，由 DMA 或 L1 入口完成解码；
3. 同一 K 段的 A 只装载一次，并连续服务全部 N tile；
4. Matrix partial 通过片上双缓冲直接交给 Complex，FP32 目标累加器跨 block 驻留，Complex 归约持续吞吐不低于 0.5 element/cycle；
5. 一个 token 由一份常驻静态 program 完成，CPU 每 token 只写 token id、position、valid context 并执行一次启动和一次完成处理。

旧版 40,436,132-cycle 预算只计入 83,456 条线性计划的 1,335,296-byte 命令图像。按目前已生成的完整片段相加，静态命令图像为 5,880,400 byte；在原生压缩权重、4K KV、640 MB/s 和 2,400,000-cycle 尾延迟假设下，修订的**数据流可达下界**为 **41,146,493 cycle/token（2.430 token/s）**。这不是当前实现的实测性能，成立前提是 DMA、Matrix 与 Complex 能真实流水重叠；当前 129.47M 串行 CModel 与该下界之间的差距正是后续调度工作要消除的部分。

表 1 给出数字的证据类型。

| 数字 | 类型 | 含义 |
| --- | --- | --- |
| tensor 数、形状、byte、MAC | 静态精确值 | 直接读取指定 GGUF |
| Matrix/Reduce 命令数 | 静态精确值 | 对每张实际权重执行现有 planner |
| Matrix/Complex 周期 | 局部 RTL 实测值 | 两周期 L1、无停顿、无其他引擎争用 |
| 99,440,212 cycle（T=17） | 连续整 token 参考 CModel 实测 | 91,710 条真实 cmd128、真实 GGUF/校准和 patch；未接入 SoC DDR 时序 |
| 129,471,829 cycle（4K） | 参考 CModel 串行组件实测和 | 采用理想 DMA 估算；未接入 SoC DDR 时序，尚非连续整 token 程序 |
| 640 MB/s、0.5 element/cycle、尾延迟 | 设计目标 | 尚需 RTL/SoC 计数器验证 |
| 41,146,493 cycle（4K） | 数据流下界推导 | 原生压缩权重、当前 5.88 MB 命令图像和 2.4M 尾延迟；不是实测 |
| SoC 整 token 周期 | 尚未实测 | 需要一份连续静态 program 和 DDR 性能计数器 |

## 2. 模型与硬件基线

- 模型：`.work/models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf`
- SHA256：`3d10b6ab8fc91a919534b9558e266255aca0bbc7f6d015963599aa9e74e05b1d`
- 文件大小：219,312,832 byte；tensor 数据为 216,923,136 byte
- 结构：16 层、hidden size 1024、FFN 4608、16 个 query head、8 个 KV head、head dim 64
- ShortConv 层：0、1、3、4、6、7、9、11、13、15
- Attention 层：2、5、8、10、12、14
- 权重：92 个 Q4_0 tensor、1 个共享 Q6_K embedding/LM Head tensor、55 个 F32 tensor
- 当前阵列：W4A8 为 128 MAC/cycle，W6A8 和 INT8 为 64 MAC/cycle
- 理想外存线率：8 byte/cycle，即 800 MB/s

每个 Attention 层保存 8 个 K head 和 8 个 V head。采用 INT8 KV 且不复制 GQA 数据时，6 层每个上下文 token 需要 6,144 byte 读取，新 token 的 KV 追加需要 6,144 byte。

## 3. 可重复的预算生成方法

预算工具为 [lfm2_decode_budget.py](../compiler/traditional/lfm2_decode_budget.py)，对应测试为 [test_lfm2_decode_budget.py](../compiler/tests/test_lfm2_decode_budget.py)。执行命令如下：

```bash
python3 compiler/traditional/lfm2_decode_budget.py \
  .work/models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf \
  --indent 2 > .work/lfm2_decode_budget.json

python3 -m unittest compiler.tests.test_lfm2_decode_budget -v
```

脚本校验模型摘要、逐层数据量、planner 命令数、局部 RTL 周期和 2048/4096 两档上下文预算。更换模型文件后，固定数据量不一致会立即报错，防止旧预算被误用于新模型。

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
[test_lfm2_static_frontend.py](../compiler/tests/test_lfm2_static_frontend.py) 中：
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

## 4. 逐层计算、命令和局部 RTL 周期

表 2 把 16 个 block 和共享 LM Head 按实际层型汇总。固定数据包括该层线性权重和 F32 参数；最终 4,096-byte norm 权重单列。命令图像下限按每条 Matrix 配置一条 code DMA、一条 scale DMA，再加 Reduce 命令计算。

| 阶段 | 数量 | 线性 MAC/token | 展开数据/byte | 原生数据/byte | Matrix 命令 | Reduce 命令 | 命令图像下限/条 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ShortConv block | 10 | 183,500,800 | 114,892,800 | 103,424,000 | 9,600 | 11,520 | 40,320 |
| Attention block 固定部分 | 6 | 103,809,024 | 64,932,864 | 58,444,800 | 5,376 | 6,528 | 22,656 |
| Q6_K LM Head | 1 | 67,108,864 | 83,886,080 | 55,050,240 | 4,096 | 8,192 | 20,480 |
| 最终 norm 参数 | 1 | 0 | 4,096 | 4,096 | 0 | 0 | 0 |
| 合计 | — | 354,418,688 | 263,715,840 | 216,923,136 | 19,072 | 26,240 | 83,456 |

一层 ShortConv 的固定值为 18,350,080 线性 MAC、11,489,280 byte 展开数据、10,342,400 byte 原生数据、960 条 Matrix 和 1,152 条 Reduce。一层 Attention 的固定值为 17,301,504 线性 MAC、10,822,144 byte 展开数据、9,740,800 byte 原生数据、896 条 Matrix 和 1,088 条 Reduce。

表 3 给出实际权重 planner 在当前 RTL 局部测试结果上的累计周期。

| 阶段 | Matrix 当前/cycle | Matrix 保留 A/cycle | Complex 当前/cycle |
| --- | ---: | ---: | ---: |
| 10 个 ShortConv block | 7,932,800 | 6,491,000 | 16,867,840 |
| 6 个 Attention block 固定部分 | 4,487,424 | 3,673,824 | 9,542,400 |
| LM Head | 5,787,648 | 4,731,138 | 12,337,152 |
| 合计 | 18,207,872 | 14,895,962 | 38,747,392 |

输入 embedding 的 6 条静态命令已用真实 GGUF 首行完成独立 CModel 数值门禁：
1,024/1,024 个 FP32 元素一致，计数为 2,527 cycle。该值占 50,000,000-cycle/token
目标的 0.0051%，但仍需在整 token program 中复测真实 DMA 仲裁；表 3 的线性周期
不包含这项一次性查表前导。

当前 planner 若用于完整模型，会产生 3,293,184 个 Matrix group、823,296 个 16-lane partial row 和 13,172,736 个 scale MAC 元素。完整 LFM lowerer 尚不存在，因此不能把这些命令称为已经生成的整模型程序。

## 5. ShortConv 是否已经硬件化

结论是：`in_proj` 和 `out_proj` 已能使用 Q4 Matrix 路径，3-tap Conv 权重也已经计入固定数据。TVM 后端现已能为 ShortConv 内核自动生成两次 gate MUL、三行状态更新、四片 Conv Reduce 和两次重量化命令，并通过真实 1,024 通道 CModel 数值与周期验证。该内核尚未接入完整 LFM GGUF 前端，因此“ShortConv 内核已硬件化”和“整模型已经执行 ShortConv”必须继续分开表述。

官方 LFM2 实现的单 token ShortConv 顺序为：`BCx=in_proj(h)`，拆分 B、C、x，计算 `u=B⊙x`，对 u 执行按通道 3-tap causal Conv，再计算 `y=C⊙conv(u)`，最后执行 `out_proj(y)`。参考实现见 [Hugging Face LFM2ShortConv](https://github.com/huggingface/transformers/blob/main/src/transformers/models/lfm2/modeling_lfm2.py)。

10 层的附加工作为：

| 项目 | 每层 | 全模型/token | 当前映射证据 |
| --- | ---: | ---: | --- |
| `B⊙x` | 1,024 MUL | 10,240 MUL | TVM 自动生成共享 PE MUL |
| 3-tap depthwise Conv | 3,072 MAC | 30,720 MAC | TVM 自动生成 4 条 `FP32_REDUCE_MAC` |
| `C⊙conv(u)` | 1,024 MUL | 10,240 MUL | TVM 自动生成共享 PE MUL |
| 合计乘积项 | 5,120 | 51,200 | CModel 1,024 通道数值通过 |

采用 INT32 三行状态时，10 层常驻状态为 `10×3×1024×4 = 122,880 byte`。当前 lowering 使用编译期固定的 `[4片,3行,256通道]` 布局，每片生成 `row1→row0`、`row2→row1`、`new→row2` 三条 L1 `COPY_1D`，每层共 12 条。每 token 的新状态数据是 40,960 byte，物理 L1 状态读写各为 122,880 byte；状态接入常驻 session 后不产生 DDR 状态流量。Conv 的 122,880-byte F32 权重已经包含在表 2 的 ShortConv 固定数据中。

现有 Matrix/Complex/DMA 硬件已能组成以下静态宏，不需要 CPU 浮点，也不依赖运行时计算状态地址：

1. Matrix 完成 `in_proj`，`FP32_REQUANTIZE` 生成 B、C、x 的 INT8 数据；
2. 共享 Matrix/Vector PE 执行 INT8 `B⊙x`，直接写 INT32 新状态；
3. 12 条 L1 `COPY_1D` 按编译器安排的固定地址更新三行状态；
4. 四条 `FP32_REDUCE_MAC(rows=3,length=256)` 完成 1,024 通道 3-tap Conv，激活尺度在编译期乘入 F32 Conv 权重；
5. `FP32_REQUANTIZE` 把 Conv 结果变为 INT8；
6. 共享 PE 执行 INT8 `C⊙conv(u)`，随后 `REQUANTIZE` 直接生成 `out_proj` 所需的紧凑 INT8 A；
7. Matrix 完成 `out_proj`。

旧的局部 RTL 算术下界为每层 15,556 cycle，全模型 155,560 cycle。现在由 TVM 生成的真实尺寸独立内核包含 93 条命令：两组各 32 条 MUL、12 条状态 COPY、1 条清零、4 条 Conv Reduce、1 条 FP32 重量化和 1 条最终重量化，另含独立 package 边界所需的输入、常量和输出 DMA。CModel 实测为每层 20,454 cycle，1,024/1,024 通道数值正确；10 层串行上界为 204,540 cycle/token，距离 300,000-cycle 预算尚有 95,460 cycle。整模型接入仍需把 `in_proj` 输出直接绑定到该内核、把最终紧凑 INT8 输出直接交给 `out_proj`，并把三行状态标记为跨 token 的 L1 常驻张量。

## 6. Matrix 与 Complex 的局部实测

表 4 的 Matrix 周期来自 Direct Engine 两周期 L1、无停顿测试。`compute cycle` 表示 PE 发射窗口，不包括 A 装载、partial 写回和任务切换。

| 数据路径 | K | 总周期 | compute cycle |
| --- | ---: | ---: | ---: |
| Q4 partial | 512 | 357 | 64 |
| Q4 partial | 1024 | 709 | 128 |
| Q4 partial | 4096 | 2,821 | 512 |
| Q6 partial | 1024 | 1,413 | 256 |
| Q6 partial | 2048 | 2,821 | 512 |
| 常规 INT8 QK | 64 | 32 | 16 |
| 常规 INT8 PV | 2048 | 528 | 512 |
| 常规 INT8 PV | 4096 | 1,040 | 1,024 |

令 `G` 为命令的 K group 数，`P` 为 partial row 数，当前 Q4/Q6 partial 命令周期满足：

`C_fill = 2G + 14P + 5`

保留已装载 A 后为：

`C_hit = G + 14P + 3`

每次命中节省 `G + 2` cycle。全模型当前 A 装载为 3,293,184 个 64-bit beat，即 26,345,472 byte；按 tensor/K 段保留后只有 109 次填充、18,963 次命中和 19,200 beat，即 153,600 byte，减少 99.417%，同时节省 3,311,910 Matrix cycle。Q/K/V 和 Gate/Up 进一步共用相同输入时可降至约 124,928 byte，但首个实现以 153,600 byte 为验收值。

Complex 局部实测为：16-row `FP32_REDUCE_MAC` 需要 754 cycle 和 512 次 L1 请求；32-row 需要 1,506 cycle 和 1,024 次 L1 请求。当前累计吞吐为 `13,172,736 / 38,747,392 = 0.340 element/cycle`。现有两条 FP 算术 lane 的算术上限为 2 element/cycle，因此 0.5 element/cycle 不要求新增 FP 乘加阵列，主要工作是取消逐行排空、old-dst 往返和 L1 仲裁等待。

## 7. 当前结构不能达到 2 token/s 的原因

823,296 个 partial row 每行写八个 64-bit word，产生 6,586,368 次 L1 写请求和 52,690,944 byte 片上流量。随后 Complex 每行发出 32 次源、scale 和目标访问，共 26,345,472 次 L1 请求。再加 3,293,184 次 Matrix B group 读取，即使不计 19,200 beat 的保留 A 填充，普通 L1 路径也至少承担 36,225,024 次请求。

这些访问和 DDR→L1 DMA 同时争用 bank，会使局部无停顿周期失效。增加 L1 真多端口会放大面积，正确修改是：

1. Matrix partial 进入两个固定深度的 16-lane FIFO；
2. Complex 从 FIFO 读取 partial，从 scale 流读取尺度值；
3. 每个 N tile 的 16-lane FP32 accumulator 在 Complex 内保存到最后一个 K block；
4. 完成一个 tile 后只写一次最终结果；
5. DMA 在另一组 B/scale 缓冲中预取下一 tile。

该修改把归约目标从当前 38,747,392 cycle 降到 0.5 element/cycle 对应的 26,345,472 cycle，并允许它与权重 DMA 和 Matrix 流水重叠。它同时删除 52,690,944 byte partial 写入及其后续读取，是达到 50M cycle 的必要条件。

## 8. DDR 流量和可达速度

当前展开数据为：Q4 code 143,654,912 byte、Q4 FP32 scale 35,913,728 byte、Q6 byte code 67,108,864 byte、Q6 FP32 effective scale 16,777,216 byte、F32 参数 261,120 byte。原生 GGUF tensor 数据为 216,923,136 byte，比展开数据少 46,792,704 byte；在 640 MB/s 下每 token 节省 7,311,360 cycle。

系统流量下限采用以下公式：

`byte_token = fixed_weight + 2,048 + 6,144L + 6,144 + 1,335,296`

其中 2,048 byte 是共享 Q6_K tensor 的编译期重排 embedding 记录，`6,144L` 是 6 层 INT8 KV 读取，6,144 byte 是 KV 追加，1,335,296 byte 是 83,456 条线性计划命令。该公式尚未计入 Attention、ShortConv 静态宏和非线性函数的额外命令，也未计入错误的数据回写，因此属于系统下限。

| context | 存储格式 | byte/token | 800 MB/s 周期 | 640 MB/s 周期 | 达到 2 token/s 的最低带宽 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2048 | 当前展开 | 277,641,032 | 34,705,129 | 43,381,412 | 555.282 MB/s |
| 2048 | 原生压缩 | 230,848,328 | 28,856,041 | 36,070,052 | 461.697 MB/s |
| 4096 | 当前展开 | 290,223,944 | 36,277,993 | 45,347,492 | 580.448 MB/s |
| 4096 | 原生压缩 | 243,431,240 | 30,428,905 | 38,036,132 | 486.862 MB/s |

[ddr_sim_axi_controller.sv](../soc/rtl/alkaid/memory/ddr_sim_axi_controller.sv) 在 `DDR_T_CCD=2` 且打开时序模型时，连续 beat 上限只有 4 byte/cycle，即 400 MB/s。此时 4K 的展开和原生数据分别至少需要 72,555,986 和 60,857,810 cycle，均无法达到 2 token/s。当前 Verilator 和 VCS chat testbench 把 `DDR_SIM_ENABLE_TIMING` 设为 0，只能证明功能和理想 RAM 情况，不能作为 DDR 性能证据。FPGA 验收必须使用实际 DDR 控制器计数器证明持续带宽，若物理接口低于约 580 MB/s，应提高 DDR 用户接口位宽或频率。

### 8.1 当前完整片段命令图像的保守 DDR 下界

表 6 的 1,335,296-byte 命令项是线性 planner 的最小图像，低于当前实际能导出的
ShortConv/Attention/Norm/Argmax 静态片段。本次串行 CModel 组件对应的完整命令图像为
5,880,400 byte（367,525 条 cmd128）。若该 program 每 token 都从 DDR 取入，则 4K
保守传输总量和下界如下；这次修订取代第 8 节旧表用于整 token 的 50M 判断。

| 项目 | 当前展开镜像 / byte | 原生 Q4_0/Q6_K / byte |
| --- | ---: | ---: |
| 模型权重及静态参数 | 265,502,720 | 216,923,136 |
| 6 层、4K context K/V 读取 | 25,165,824 | 25,165,824 |
| 新 token K/V append + Q6 embedding row | 8,192 | 8,192 |
| 367,525 条静态 cmd128 | 5,880,400 | 5,880,400 |
| **合计** | **296,557,136** | **247,977,552** |
| 640 MB/s 纯传输下界 | 46,337,053 cycle | 38,746,493 cycle |
| 加 2,400,000-cycle 非线性/收尾目标 | 48,737,053 cycle | **41,146,493 cycle** |
| 400 MB/s 纯传输下界 | 74,139,284 cycle | 61,994,388 cycle |

这里的 640 MB/s 是数据流假设，不是 CModel 设置。不能把 129,471,829 和
46,337,053 简单相加：真正的流水实现可把 DMA 与计算重叠；也不能用 46,337,053 代替
当前性能，因为它假定已有这种重叠。现有 ordered CModel 已给出至少 129.47M-cycle 的
实现上界/反证基线，而原生格式的 41.15M 是完成 P3/P4 后的可达下界。原生格式相对当前
镜像少 48,579,584 byte，即在 640 MB/s 下释放 7,590,560 cycle；这是必须落实的带宽收益。
若 program 可由片上 sequencer 常驻或流式预取，5,880,400-byte 命令传输还能再少
918,813 cycle，但它不能替代权重原生压缩和引擎流水。

## 9. 50M 周期设计预算

在 0.5 element/cycle 下，各层线性归约均可隐藏在本层原生权重读取时间内；4K Attention 的 QK/PV 局部实测 1,185,792 cycle，也可隐藏在 3,932,160-cycle KV 读取窗口内。尾延迟目标在 2K 为 2,000,000 cycle，在 4K 为 2,400,000 cycle，具体分配为：ShortConv 附加工作不超过 0.3M，其他非线性函数及 Softmax 尾部不超过 0.8M/1.2M，scheduler 和剩余 L1 冲突不超过 0.8M，CPU 不超过 0.1M。下表已采用第 8.1 节的 5,880,400-byte 当前完整片段命令图像，而不是旧的线性 planner 最小图像。

| context | 方案 | 总周期目标 | 预计 token/s | 距 50M 余量 |
| ---: | --- | ---: | ---: | ---: |
| 2048 | 当前展开、0.5 element/cycle | 46,370,973 | 2.157 | 3,629,027 |
| 2048 | 原生压缩、0.5 element/cycle | 38,780,413 | 2.579 | 11,219,587 |
| 2048 | 原生压缩、0.4 element/cycle | 40,664,573 | 2.459 | 9,335,427 |
| 4096 | 当前展开、0.5 element/cycle | 48,737,053 | 2.052 | 1,262,947 |
| 4096 | 原生压缩、0.5 element/cycle | 41,146,493 | 2.430 | 8,853,507 |
| 4096 | 原生压缩、0.4 element/cycle | 43,030,653 | 2.324 | 6,969,347 |

原生压缩、0.4 element/cycle 的逐层计算比简单的全局 `max(DDR, Complex)` 更保守。LM Head 的 4,194,304 个 scale MAC 在 0.4 element/cycle 下需要 10,485,760 cycle，高于其 8,601,600-cycle 原生权重读取时间，因此额外计入 1,884,160 cycle。0.5 element/cycle 时 LM Head 归约为 8,388,608 cycle，可以完全隐藏。

上述总周期仍是数据流设计预算。新增命令、实际 DDR 效率和剩余片上冲突必须由完整 program 的计数器复核。原生 4K 方案有 8.85M cycle 余量，可吸收约 56.7 MB 的额外 640 MB/s 等效流量；展开方案只有约 8.1 MB 等效余量，不适合作为最终方案。

## 10. 可实现的分阶段方案

### 10.0 先收敛串行调度：必须修改项及可量化收益

129.47M 不是算术 MAC 下界，而是 DMA→Matrix→Complex 在当前片段中被 completed event
逐项串接后的结果。下表的“可回收差额”用当前 CModel 片段减去可被 DDR 读取窗口隐藏的
上限计算，目的是排序，不可彼此相加：同一周期在最终数据流中只能重叠一次。验收应是完整
program 的关键路径，不是把这些差额相加后宣称得到的周期。

| 优先级 | 当前严格观测 | 为隐藏在 640 MB/s 窗口内的收敛目标 | 单元差额 / 全模型差额 | 必须的 RTL/编译器改动 |
| --- | --- | --- | ---: | --- |
| P0 | Attention core，4K：5,028,549 cycle/layer | K/V 读取 `4,194,304 B = 655,360 cycle/layer`，core ≤655,360 | 4,373,189 / **26,239,134** cycle | 编译器按 K tile 发射 DMA 预取，A/B 双缓冲；Matrix partial 写入两个固定 FIFO；Complex 保留每 head/tile accumulator，禁止每个 partial 写回 L1 后重新读取 |
| P1 | ShortConv 完整层：4,344,060～4,344,064 cycle/layer | 原生固定权重 `10,342,400 B = 1,616,000 cycle/layer`，阶段关键路径 ≤1,616,000 | 约 2,728,063 / **27,280,630** cycle | 原生 Q4 DMA 解包与 Matrix/Complex pipeline；in_proj、gate、Conv、out_proj 间保留 L1 tensor，删除 package 边界 DMA 和 ordered 全栅栏 |
| P2 | Q6 LM Head：31,322,132 cycle | 原生 Q6 数据 `55,050,240 B = 8,601,600 cycle`，关键路径 ≤8,601,600 | **22,720,532** cycle | Q6 block 在 DMA/L1 入口解码，固定 A 常驻，Matrix partial 流入 FP32 Reduce accumulator，最后片直接接 Argmax，不能一段权重完成后才启动下一段 |
| P3 | 当前展开镜像比原生压缩多 48,579,584 B | 部署 image 保持 Q4_0/Q6_K，不写回展开 code/scale | **7,590,560** DDR cycle | 编译期重排，运行期零 CPU 展开；DMA/Matrix 读取原生格式并验证数值一致 |
| P4 | 当前完整片段 cmd128 为 5,880,400 B | 静态 program 常驻/流式预取，不占 token DDR 关键路径 | 最多 918,813 DDR cycle | 一个 launch、事件 generation 重放和 program sequencer；CPU 不能逐条 doorbell/poll 367,525 条命令 |

P0～P2 的真正公共目标是把每一层的计算关键路径压入其权重或 KV 的 DMA 窗口，使整 token
由第 8.1 节的总外存流量而非组件周期和决定。完成后才有 41.146M-cycle 原生数据流预算；
在此之前，哪怕 DDR 达到 640 MB/s，也只能得到当前 129.47M 的串行基线。P3 与 P4 的
节省同样不能和 P0～P2 的“可回收差额”相加，因为后者已经以原生读取窗口为收敛目标。

实现顺序应先完成 P0 的单 Attention layer 4096-token 波形/计数器门禁，再完成 P2 的
LM Head 连续 K block 门禁，随后将同一 scheduler/event 规则推广到 ShortConv 与 FFN。
每项门禁必须报告 DMA read byte、连续 burst、DMA active/idle、Matrix issue、Complex
element/cycle 和 Matrix→Complex FIFO 空满周期；没有这些计数器的“周期下降”不应视为
达到 2 token/s。

### 10.1 P0：生成真实整 token 静态计划

新增 `compiler/tvm_backend/lfm2_static_frontend.py`，从 [lfm2_gguf.py](../compiler/traditional/lfm2_gguf.py) 的真实模型描述构造 16 层、M=1、固定形状的 decode 图。先用缩小层数和词表的 fixture 验证，再生成完整模型。

静态 AOT manifest 必须给出 CPU/NPU/copy step 数、NPU program 数、constant staging byte、state byte、每个 C symbol 和软浮点符号。TVM partition 已把量化 RMSNorm 的末轴上限从 256 放宽到下游支持的 4096，同时保留普通 LayerNorm 的 256 上限；1024-wide QDQ RMSNorm 可编译为 4 条 `REDUCE0` 和 4 条 `OUTPUT` 分片。LFM 每 token 的 33 个 1024 元素 RMSNorm 因而具备进入 NPU 的分区和命令生成路径。按 INT8 输入输出计算，这可删除 67,584 byte CPU 侧 copy；若两侧原本都经过 DDR，则可删除 135,168 byte DDR 读写。当前机器缺少可导入的完整 TVM 构建，因此真实 Relax 分区测试暂时只完成语法检查；下游 8 分片命令测试已经通过，完整 LFM frontend 接入后仍需由 manifest 证明 33 个节点全部进入 NPU。

ShortConv 内核的独立命令生成与 CModel 门禁已经建立。完整 LFM frontend 必须为 10 层实例化第 5 节的宏和状态区；manifest 需单列 gate MUL、Conv Reduce、状态更新、格式转换命令和周期，并验证不在算子边界回写 DDR，缺少任一项时不得通过性能构建。

### 10.2 P1：常驻 session 和一次启动

模型专属入口现已拆为 `generated_init()`、`generated_run_token()` 和 `generated_deinit()`：初始化只执行一次 arena 清零、常量和 program 复制、全区 cache clean、soft reset、地址配置和 core start；后续 token 只复制动态输入、生成紧凑 A、同步对应动态区间并执行同一静态程序。生成器从最终汇编指令分析程序结束时仍为 terminal 的 Event ID，编译期生成成批 `EVENT_REARM` 尾段；硬件在命令准入时解析当前 generation，因此无需复制 16 份程序或每 token soft reset。

独立 W8A8 投影的 CModel 门禁已经连续执行两个 token，数值均为 8/8 正确；第二轮没有再次填充 arena，也没有复制权重或程序，累计 CPU memory callback 只增加两轮输入和输出的 `2×(6+32)=76 byte`。这证明子图级常驻生命周期和事件重放语义已经打通。静态 AOT 整模型生成器进一步支持“一个大型 NPU 分区 + CPU/copy glue”的模型级 `init/run_token/deinit`；两轮中断模式测试在每轮执行编译器生成的 CPU bias glue 后仍得到 8/8 正确结果，arena fill、权重和 program 同样只发生一次。完整 LFM frontend 与跨 token `StaticTensor` 状态尚未完成，多个 NPU 分区也不能同时占用一个物理核，因此 LFM 主体必须合并成单个 NPU program。

`StaticTensor` 增加跨 token state 和外部模型常量存储类型；多输出改为 tuple 或显式 state 副作用。若当前展开常量每 token 被完整复制，常驻后可删除 263,715,840 byte 复制，即 DDR→DDR 情况下 527,431,680 byte 总事务；这项数字描述现有 runner 行为应用于完整 LFM 后的结果，不是已经测得的 LFM 流量。

### 10.3 P2：解决 16 MiB 指令地址窗口

每个 `AREF28` 的相对偏移只有 24 bit。现已新增 cmd128 field 44、内部 opcode `0x05` 的 `SET_WEIGHT_WINDOW`：payload `[79:76]` 指定 0～15 号 16 MiB 权重窗口，后续权重物理地址为 `WEIGHT_BASE + (window << 24) + byte_offset`。Sequencer 在窗口切换前排空前序任务与 ACK，窗口命令完成后才提交后继任务；TaskScheduler 也强制设置 ordered，因此窗口切换期间不存在旧、新地址根交叉使用。

实际 GGUF 的 Direct 权重与 scale 已按执行顺序和 32 KiB 对齐完成静态布局：镜像为 265,502,720 byte，占满 16 个窗口，距 256 MiB 上限还剩 2,932,736 byte；19,072 个 Matrix 分段都把 weight code 和对应 scale 放在同一窗口。线性执行序列的窗口切换含末尾恢复共 16 次，较“每个 tensor 先存全部 code、再存全部 scale”的 10,017 次减少 10,001 次。前端已能把单个真实 Q4_0/Q6_K 线性计划转换成 cmd128，在窗口变化时插入 `SET_WEIGHT_WINDOW` 并在结束时恢复窗口 0；Q4 `blk.0.shortconv.in_proj.weight[1024,3072]` 的 769 条命令通过真实权重 CModel 验证，3,072 个 FP32 输出逐位一致。当前保守 ordered 调度耗时 741,510 cycle，说明功能路径已经接通，但 DMA、Matrix 和 Reduce 流水仍是 P3 的必要性能工作。P2 剩余工作是把全部线性内核与其他算子连接成一个 program。验收要求 83,456 条线性基础命令和其他算子命令只执行一次 `program_launch`，程序末尾恢复窗口 0，地址越界、未对齐或分段跨窗口必须在编译期报错。

真实 GGUF 的权重镜像 codegen 已完成并通过全文件 SHA-256 复核。生成器只在模型编译期执行原生 Q4_0/Q6_K 重排，manifest 明确记录 `cpu_runtime_copy_required=false`；目标部署加载器可把产物直接放入 `WEIGHT_BASE` 对应 DDR 区域。当前 P2 剩余项为整模型 program 拼接和整体验证。

### 10.4 P3：A 保留和 Matrix→Complex 流水

Direct payload bit 6 和内部 Matrix flag bit 12 当前未占用，可用于 `reuse_a`。缓存签名至少包含 A 基址、K、数据格式、紧凑标志和分段范围；reset、异常或签名不一致时强制重装。该功能的精确收益为 3,311,910 Matrix cycle 和 26,191,872 byte A 读取。

随后增加 Matrix partial 双缓冲和 Complex 16-lane 常驻 accumulator，目标为：partial DDR byte=0、普通 L1 partial 往返=0、Complex 持续吞吐至少 0.5 element/cycle、Matrix 数据就绪窗口 PE issue 不低于 95%。

### 10.5 P4：原生权重和 LFM 必需算子

- Q4_0：DMA/L1 入口读取 packed nibble 与 FP16 scale，保持原生 block 数值规则；
- Q6_K embedding：已生成 128 MiB token-indexed 常驻镜像；`DMA_GATHER_ND`
  每 token 读取一条 2,048-byte 记录，DMA 符号扩展后由两条 32×16
  `FP32_MAC` 复用共享浮点乘法流水生成 1,024 个激活，CPU 只写 4-byte token ID；
- KV：编译器把 2K/4K context 分配为 12 个 layer-major K/V 区，并为每个 Attention 层生成两条 `DMA_SCATTER_ND`；CPU 只写 4-byte position，不计算大块地址也不搬运 KV。4K 的 25,165,824-byte KV 跨两个 16 MiB 窗口，由 ordered `SET_KV_WINDOW` 在静态程序中切换并恢复地址根；CModel 已验证窗口 0 和窗口 1 的 K/V 均为 1,024/1,024 byte 正确写回；
- Attention：QK/PV 使用共享 Matrix，GQA 的一个 KV head 广播给两个 query head，禁止复制完整 KV；
- Softmax：增加分片 valid-length 输入，未来位置不得参与 max、sum 和 normalize；
- ShortConv：沿用已通过 20,454 cycle/layer CModel 门禁的静态宏，接入完整 LFM 图并消除独立 package 边界 DMA；只有整 token 计数器超过 300,000-cycle 目标时再评估专用指令；
- LM Head：Q6 Direct、FP32 Reduce 与分片 Argmax 直连，不生成完整 65,536 项 FP32 logits。

Attention 的精确工作量为 `12,288L` MAC/token，INT8 理想发射下限为 `192L` cycle。当前 M=1 计划在 L=2048 时为 12,288 条 QK、384 条 PV、595,968 个局部无停顿周期；L=4096 时为 24,576 条 QK、384 条 PV、1,185,792 个周期。

### 10.6 P5：验证实际 DDR 和整 token

先在 context≤2048 完成一 token，再扩到 4096。DDR 计数必须包含真实控制器的 burst、停顿和读写冲突；不能继续用关闭时序的仿真 RAM 证明 2 token/s。若持续带宽无法达到 640 MB/s，应先修改 DDR 用户接口，继续压缩控制周期不能弥补 400 MB/s 的物理上限。

## 11. 编译器和系统验收项

完整 CModel 与 RTL/SoC 运行均需报告：

- 总 cycle、每层 cycle、首 token 延迟和稳态 token 周期；
- DDR read/write byte、平均 burst 长度、持续带宽；
- Matrix compute window、有效 issue cycle、PE 空间利用率；
- Complex 各 opcode 的 element、active cycle 和 element/cycle；
- A preload byte、填充次数、命中次数；
- Matrix→Complex partial 的 L1 和 DDR byte；
- ShortConv gate MUL、Conv Reduce、状态 byte 和完整附加周期；
- CPU retired cycle、软浮点符号调用和大块 copy byte；
- program launch、doorbell 和完成中断次数。

硬性条件为：context≤2048 先达到 50,000,000 cycle/token，随后在持续 DDR 带宽至少 640 MB/s 时验证 context=4096。两档都要求 CPU 大搬运为 0、CPU 软浮点为 0、每层 Runtime 启停为 0、每 token 启动为 1、完成中断为 1、Matrix 数据就绪窗口 PE issue 不低于 95%。

编译器允许为小型、不位于两段 NPU program 之间的工作生成模型专用 C，例如 tokenizer、UART 和采样策略。任何插在两段 NPU 计算之间的大算子 C fallback 都会破坏一次启动完成 token 的目标，性能构建应当直接报告未支持算子并停止。

## 12. Prefill 计算基线

prefill 长度为 `T` 时，乘积项近似为：

`Product_prefill = 287,361,024T + 6,144T(T+1) + 67,108,864`

其中 287,361,024 包含 Q4 线性层、ShortConv 的 3-tap Conv 和两次 gate MUL。当前原生 Q4 partial 只支持 M=1，不能跨 prompt 行复用 B。后续需要支持 M≤16 的原生 Q4 partial、B-major 调度和至少 4 result/cycle 的 scale 应用吞吐；这些数字只用于首 token 延迟规划，不替代稳态 decode 验收。
