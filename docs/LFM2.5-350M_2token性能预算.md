# LFM2.5-350M 100 MHz 下 2 token/s 性能预算

## 1. 目标与基线

本文把稳态 decode 的目标定义为：NPU/SoC 主频 100 MHz，平均每个新 token 不超过 50,000,000 cycle，即至少 2 token/s。prefill 单独计量，不把首 token 延迟混入稳态 decode 指标。

分析基于提交 `40c5e76` 和本地模型：

- 模型：`.work/models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf`
- SHA256：`3d10b6ab8fc91a919534b9558e266255aca0bbc7f6d015963599aa9e74e05b1d`
- 文件大小：219,312,832 byte；tensor payload 为 216,923,136 byte
- 结构：16 层、hidden size 1024、FFN 4608、6 个 Attention 层、10 个 ShortConv 层、词表 65536
- 当前阵列峰值：W4A8 为 128 MAC/cycle，W6A8 为 64 MAC/cycle，INT8 为 64 MAC/cycle
- 外存接口上限：64 bit × 100 MHz = 800 MB/s

2 token/s 是指定上下文长度下的系统指标。128K 上下文仅 6 层 INT8 KV 读取就约为 786.4 MB/token，已经超过本接口在 500 ms 内可传输的 400 MB，因此首轮验收采用 context ≤ 2048，context=4096 作为带宽利用率达到 80% 后的扩展验收点。

## 2. 实际模型计算量

每个 decode token 的固定线性计算为：

| 路径 | MAC/token | 峰值 MAC/cycle | 理想周期 | 理想时间 |
| --- | ---: | ---: | ---: | ---: |
| 92 个 Q4_0 线性权重，W4A8 | 287,309,824 | 128 | 2,244,608 | 22.446 ms |
| Q6_K LM Head，W6A8 | 67,108,864 | 64 | 1,048,576 | 10.486 ms |
| 固定线性合计 | 354,418,688 | — | 3,293,184 | 32.932 ms |

Attention 的 QK 与 PV 随上下文长度 `L` 增长，共 `12,288 × L` MAC；若使用 64 MAC/cycle 的 INT8 阵列，需要 `192 × L` cycle。`L=4096` 时为 786,432 cycle。

因此整 token 的 PE active 比例不可能达到 95%。利用率门禁定义为：A/B 数据就绪的 Matrix 计算窗口内，PE 有效发射周期占比至少 95%；DDR、Complex 和控制等待另行计数。

## 3. 当前展开布局的流量下限

当前 Direct 部署布局保留原生数值，但把量化码和 scale 展开为硬件直接消费格式：

| 数据 | byte/token |
| --- | ---: |
| Q4 code | 143,654,912 |
| Q4 FP32 block scale | 35,913,728 |
| Q6 byte-contained code | 67,108,864 |
| Q6 FP32 effective scale | 16,777,216 |
| F32 norm/conv 参数 | 261,120 |
| 固定合计 | 263,715,840 |

固定数据在 800 MB/s 理论峰值下需要 32,964,480 cycle，即 329.645 ms。仅这一项的 roofline 是 3.034 token/s，2 token/s 已占理论总线带宽的 65.93%。

6 个 Attention 层若对 GQA 的同一 K/V 只读取一次，INT8 KV 最小流量为 `6,144 × L` byte/token。因此：

`DDR_byte/token = 263,715,840 + 6,144 × L`

`DDR_cycle_min = 32,964,480 + 768 × L`

| context | 总流量 | 2 token/s 所需带宽 | 理论总线占用 |
| ---: | ---: | ---: | ---: |
| 2048 | 276.30 MB | 552.6 MB/s | 69.1% |
| 4096 | 288.88 MB | 577.8 MB/s | 72.2% |
| 8192 | 314.05 MB | 628.1 MB/s | 78.5% |

4K 上下文按 80% 有效带宽，即 640 MB/s 计算，需要 45,137,760 cycle，只留下 4,862,240 cycle 给不能被 DMA 覆盖的计算、调度和 CPU 工作。

## 4. 50M 周期分配

4K 上下文的目标分配如下。ShortConv、Attention 和 LM Head 的预算按 80% DDR 效率计入，Matrix 与 Complex 必须尽量隐藏在对应 DMA 窗口内。

| 阶段 | 目标周期/token | 时间 | 约束 |
| --- | ---: | ---: | --- |
| 10 个 ShortConv block | 17,952,000 | 179.520 ms | 权重只读一次，状态留在片上 |
| 6 个 Attention block | 14,077,920 | 140.779 ms | 包含 4K KV；GQA 复用 K/V |
| LM Head | 13,107,200 | 131.072 ms | W6A8 与 scale reduction 重叠 |
| embedding 与最终 norm | 1,000 | 0.010 ms | embedding 使用原生 Q6 gather |
| 非线性、Norm、RoPE、Softmax | 1,500,000 | 15.000 ms | 只计无法被 DMA 覆盖的尾延迟 |
| program/scheduler/L1 冲突 | 800,000 | 8.000 ms | 整 token 静态 program |
| CPU doorbell/IRQ | 100,000 | 1.000 ms | 每 token 一次启动、一次完成 |
| 余量 | 2,461,880 | 24.619 ms | 总线波动及尾部气泡 |
| 合计 | 50,000,000 | 500.000 ms | 2 token/s |

当前布局每 token 约有 19,072 条 Matrix 命令和 26,240 条 `FP32_REDUCE_MAC` 命令。它们必须由常驻 program sequencer 执行，不能逐条回到 CPU，也不能逐条 reset/start/stop Runtime。

## 5. A/B 与 partial 的调度合同

A/B 输入、输出和部分和的 L1BUF 基址、stride、region size、生存期与复用关系全部由编译器写入指令。模型大小不生成 `M1_A_CACHE_ROOTS` 一类 RTL 参数，同一份 bitstream 必须运行不同模型。

物理流水缓冲只提供固定架构上限；每条命令的实际装载量由 K 和数据格式确定。超过单条指令上限时，编译器静态切 K 段：W4A8 不超过 4096 K，W6A8 不超过 2048 K，并保持 Q4 的 64-K 和 Q6 的 256-K 地址对齐。当前 LFM2.5 LM Head 的 K=1024 只需装载 256 个 64-bit W6 compact-A root。

编译器必须按 K segment 外层、N tile 内层排列命令，使同一个 A segment 连续服务全部 N tiles，并通过指令标志保留 A。当前逐 N tile 重新装载 A 会产生约 26.35 MB/token 的 L1 读取；按矩阵保留 A 后约为 153.6 KB/token，进一步让 Q/K/V 与 Gate/Up 共享同一量化输入后约为 124.9 KB/token。

W6 compact A 每四个 K 使用一个 8-byte root，因此多 K 段的物理 A 偏移为 `2 × k_start`；不能直接使用逻辑元素偏移 `k_start`。

## 6. Complex 与片上数据流门禁

每 token 的 Q4 scale MAC 为 8,978,432 项，Q6 scale MAC 为 4,194,304 项，总计 13,172,736 项。若普通 L1 路径每两项执行三次读和一次写，理论下限已经达到 26,345,472 cycle。

为了把归约隐藏在 DDR 窗口内，`FP32_REDUCE_MAC` 的长期有效吞吐不得低于 0.4 element/cycle。实现应当满足：

1. Matrix partial 直接进入 Complex ping-pong buffer，不写回 DDR；
2. 16-lane FP32 目标累加跨 block 驻留，取消每行 old-dst 的 L1 读写；
3. 下一块 B/scale DMA 与当前 Matrix/Complex 同时运行；
4. RMSNorm 使用整数 sumsq 与每行一次 rsqrt；SwiGLU 融合 SiLU 和 gate 乘；Softmax 使用分片 max、sum、normalize 三阶段流水；
5. Complex decode 路径的总不可覆盖尾延迟不超过 1.5M cycle/token。

## 7. 编译器与硬件实施顺序

### P0：整模型静态程序

- 生成真正可执行的 LFM2.5 整 token program；
- 模型常量直接绑定 package/DDR 地址，禁止复制到 CPU arena；
- workspace 与命令常驻，每 token 只更新 token id、position 和 valid context；
- 每 token 一次 doorbell；出现 CPU 大搬运、CPU 软浮点或未 lower 的大算子时编译失败。

### P1：线性层数据流

- 将原生 Q4/Q6 planner lower 为 DMA 双缓冲、长 K Direct、片上 scale reduction 和下游消费；
- 用指令表达 A retain/reload，按 K segment 外层排列 N tile；
- Q/K/V 以及 Gate/Up 共用量化激活；
- Matrix partial 和 accumulator 不经过 DDR。

### P2：LFM 必需算子

- 原生 Q6_K embedding gather/dequant；
- KV append 的间接目的地址或 `DMA_SCATTER_ND`；
- `SHORTCONV_STEP`：in projection、B×x、3-tap depthwise state、C×y、out projection；
- QK/PV 到共享 Matrix 阵列的实际 lowering；
- LM Head W6A8、scale reduction 与分片 Argmax 直连，禁止落完整 65536 logits。

### P3：带宽余量

- Q4 scale 直接消费源 FP16；
- Q6 直接消费 packed 6-bit code、原生 FP16 delta 与 INT8 subgroup scale；
- 所有压缩保持原生量化数值语义，并通过逐层 checkpoint 和整 token 文本回归。

完全消费原生 GGUF 块时，固定模型流量可从 263.72 MB/token 降到 216.92 MB/token；4K 上下文、80% 总线效率下约需 37.83M cycle，能给 Complex 和控制留下约 12.17M cycle。

## 8. 验收计数器

首个完整 token 的 CModel 和 RTL/SoC 验证都应报告：

- 总 cycle 及每层 cycle；
- DDR read/write byte、平均 burst 长度和有效带宽；
- Matrix compute window、有效 issue cycle、PE 空间利用率；
- Complex 各 opcode 的 element 数、active cycle 和 element/cycle；
- A preload byte 与命令次数；
- Matrix→Complex 的 L1/DDR partial byte；
- CPU retired cycle、软浮点调用、大块 copy byte；
- program doorbell 和完成中断次数。

硬门禁为：context≤2048 时先达到 50M cycle/token；随后在 DDR 有效率至少 80% 时验证 context=4096。两档都要求 CPU 大搬运为 0、CPU 软浮点为 0、每层 Runtime 启停为 0、每 token doorbell 为 1、Matrix 数据就绪窗口内 PE issue ≥95%。

## 9. Prefill 边界

prefill 长度为 T 时，计算量近似为：

`MAC_prefill = 287,340,544 × T + 6,144 × T × (T+1) + 67,108,864`

当前原生 Q4 partial 只支持 M=1，不能跨 prompt 行复用 B，因而 prefill 会重复读取权重。后续需要支持 M≤16 的原生 Q4 partial、B-major 调度和至少 4 result/cycle 的 scale 应用吞吐。完成这些能力后，T=16 的纯 Matrix 下限约 0.370 s，T=128 约 2.899 s；这些数值作为 TTFT 优化基线，不替代稳态 2 token/s 验收。
