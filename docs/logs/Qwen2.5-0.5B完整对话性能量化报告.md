# Qwen2.5-0.5B NPU 性能量化报告

## 1 测试范围与条件

本次测量覆盖 Qwen2.5-0.5B AWQ INT4 权重、动态 A8 激活、MQR4 缩放、24 个 Decoder 层，以及
RMSNorm、RoPE、QK/PV、Softmax、残差、SwiGLU、LM Head 和 Argmax。计算频率按 100 MHz 换算。

SoC 测试使用 8 个 Matrix PE、1 MiB L1、8 个 DDR bank 和 timing 模型，参数为
`t_rcd=6`、`t_cl=6`、`t_rp=6`、`t_ccd=1`。测量值来自真实仿真日志；CModel 周期表示 NPU
计算模型的执行周期，SoC 周期包含 RV64 CPU、NPU、AXI 和 DDR timing 模型。

周期与速度按下式计算：

$$
t_\mathrm{token}=\frac{C}{100\times10^6},\qquad
R_\mathrm{token}=\frac{100\times10^6}{C}.
$$

其中 $C$ 是一个输出 token 的周期数，$R_\mathrm{token}$ 的单位为 token/s。仿真主机耗时不
代表 FPGA 或 ASIC 的运行时间。

## 2 已完成的 token 验证

| 路径 | 证据 | 周期 | 100 MHz 等效速度 | 输出检查 |
| --- | --- | ---: | ---: | --- |
| CModel v43 | `.work/logs/qwen25_cmodel_v43_weight_batch2_position0_20260914.log` | 36,520,378 | **2.7397 token/s** | `QWEN25_STATIC_FULL_CMODEL_PASS`，输出 token `50937` |
| SoC v41 + DDR timing | `.work/logs/qwen25_soc_v41_weight_ring3_ddr_position0_20260914.log` | 51,874,655 | **1.9277 token/s** | `SOC_QWEN25_FULL_PASS`，`token_id=50937` 且 `expected=50937` |
| v26 CPU 首词复核 | `.work/logs/qwen25_cpu_v26_nihao_recheck_20260914.log` | — | — | 输入“你好”输出“你好” |

CModel v43 已完成 24 层单 position 数值图，达到 2.7 token/s 的单 token 目标。SoC v41 在
DDR timing 打开时完成了一个 token 的完整数值程序并得到正确 token，但速度低于 2.1 token/s
目标。v26 当前导出的 `qwen25_static_numeric_v26_l1fix.bin` 仍是单 position 包，不能据此
宣称多轮交互已经完成。

```mermaid
xychart-beta
    title "单 token 等效速度"
    x-axis [CModel, SoC-DDR]
    y-axis "token/s" 0 --> 3
    bar [2.7397, 1.9277]
    line [2.7, 2.1]
```

## 3 CModel 阶段耗时

CModel v43 的总周期为 36,520,378。前 24 层主计算到第 24 层结束为 26,856,144 周期，
占 73.54%；Layer 输出、LM Head 和 Argmax 等后段为 9,664,234 周期，占 26.46%。计数器
允许并行阶段重叠，因此下表中的 active 项不能相加：

| 计数项 | cycles | 总周期占比 |
| --- | ---: | ---: |
| DMA active | 34,404,352 | 94.21% |
| Matrix MAC active | 16,623,416 | 45.51% |
| Complex active | 1,757,877 | 4.81% |
| DMA 与计算重叠 | 16,228,142 | 44.43% |
| DDR 读取估算周期 | 33,506,974 | 91.75% |

CModel 的主要耗时来自权重和参数读取，而不是 Complex 算子。`dma_stall=0`，说明 CModel
中的 DMA 阻塞已经被隐藏；它尚未包含真实 RTL 握手和 DDR bank 冲突的全部代价。

## 4 SoC DDR 阶段计数

SoC v41 最终日志中的周期计数如下。DMA、Matrix、Complex 可以并行，百分比仅表示各计数器
相对于 token 总周期的活跃时间：

| 计数项 | cycles | 总周期占比 |
| --- | ---: | ---: |
| DMA active | 44,429,541 | 85.65% |
| Matrix active | 38,858,176 | 74.91% |
| Complex active | 5,029,030 | 9.69% |
| DDR MIF active | 35,523,420 | 68.48% |
| DDR 请求间空闲 | 16,179,309 | 31.19% |
| DMA-Matrix 重叠 | 34,278,172 | 66.06% |
| Matrix 可用 PE slots | 27,157,504 | — |
| Matrix 已占用 PE slots | 26,834,944 | — |

PE 利用率由 issued/available slots 得到：

$$
U_\mathrm{PE}=\frac{26\,834\,944}{27\,157\,504}=98.8122\%.
$$

因此 8-PE 阵列的计算密度已经超过 95% 目标；当前短板是外部存储供数和请求间空洞，不能
通过继续减少 PE 数量解决。

## 5 DDR 流量与重复读取分析

SoC v41 一个 token 的 DDR 统计为：

| 项目 | 数值 |
| --- | ---: |
| DDR 读请求 | 160,687 |
| DDR 读取字节 | 265,535,632 B |
| DDR 写请求 | 1,536 |
| DDR 写入字节 | 12,288 B |
| AXI 读 beat | 33,191,954 |
| 首个读响应等待 | 1,076,004 cycles |
| 读数据间隔 | 768,089 cycles |
| 读回压 | 241,154 cycles |

按 64 bit、100 MHz 读口的 800 MB/s 理论带宽计算，读取有效带宽约为：

$$
B_\mathrm{read}=\frac{265\,535\,632}{51\,874\,655/(100\times10^6)}
\approx511.9\ \mathrm{MB/s},
$$

相对于 800 MB/s 为约 **64.0%**。以 MIF active/cycle 作为接口忙碌率时为 **68.48%**，
距离 90% 目标仍有明显差距。读取字节数接近 267.4 MB 的混合权重镜像大小，说明单 token
内部没有出现数量级的重复权重读取；主要损失来自 31.19% 的请求间空闲，以及多 token 时
每个 token 再次读取权重。

因此后续优化优先级为：

1. 将连续权重片段合并成更大的 DMA 请求，减少 160,687 次请求的调度空洞；
2. 让下一窗口预取与当前窗口写回同时进行，保持读写全双工；
3. 保留同层权重和 Q/K/V、SwiGLU 中间结果，跨 token 复用 L1，不重复从 DDR 读取；
4. 将请求提交队列保持在 8 项以上，并在窗口切换前填满下一批 descriptor；
5. 继续保留当前 PE 数量，因为 Matrix PE 利用率已经达到 98.81%。

## 6 目标差距与阶段结论

SoC 的 2.1 token/s 目标对应 47,619,048 cycles/token。当前 v41 结果多出：

$$
51\,874\,655-47\,619\,048=4\,255\,607\ \mathrm{cycles},
$$

即需在当前周期上减少约 **8.20%**。如果只减少 30% DMA active，仍不能保证达标，因为
DDR 请求间空闲和 CPU 提交开销会保留；必须同时缩短请求间空洞并复用权重。

当前已经确认的事实是：

- CModel 单 token 达到 2.7 token/s，并输出了可检查的 token；
- SoC 打开 DDR timing 后完成一个 token，并且 token ID 与期望值一致；
- 8-PE Matrix 的内部计算利用率达到 98.8122%；
- SoC 的 DDR 接口忙碌率只有 68.48%，有效读取带宽约为理论值的 64.0%；
- v26 首词修复已在 CPU 复核中生效，但尚未进入多 position SoC 包。

多轮中文对话、KV cache 长上下文、UART 输出与下一 token 推理重叠，仍需要多 position
Q25FUL1 包完成后在 SoC 上验证。当前单 position SoC 包不能作为三轮对话通过的证据。

## 7 可复核文件与命令

已导出的 v26 单 position SoC 包为：

`/media/proj_tmp/Transformer_NPU/.work/qwen2_5_0_5b_int4/qwen25_static_numeric_v26_l1fix.bin`

SHA-256 为 `f75f595c62807cdb34c4981329f39ef257e2626a91ab4a3eadf07ef8d63416a2`。

重新运行 SoC 数值验证：

```sh
make -C soc sim-qwen25-numeric \
  NPU_SOC_QWEN25_NUMERIC_PACKAGE=/media/proj_tmp/Transformer_NPU/.work/qwen2_5_0_5b_int4/qwen25_static_numeric_v26_l1fix.bin \
  QWEN25_NUMERIC_MAX_CYCLES=120000000 \
  VERILATOR_BUILD_JOBS=32 \
  VERILATOR_THREADS=2
```

该命令验证单 position 完整图；`make qwen25-soc-chat` 会拒绝该包，因为交互终端要求至少
两个 position 程序。

## 8 后台长对话任务

为继续检查 v26 在开放中文输入下的回答内容，已启动独立 session 的 CModel 三轮任务。任务
使用 v26 CPU 量化包、官方 temperature/top-p/top-k/repetition penalty/seed 参数，每轮最多
341 个 token，总上限 1023 个 token。

- PID：`3176632`
- 日志：`.work/logs/qwen25_cmodel_v26_open_three_turn_1023_background_20260914.log`
- 启动命令输入：`compiler/tests/data/qwen25_open_three_turn_zh.txt`

启动时进程仍处于运行状态，日志尚未出现第一轮完成标志；因此三轮回答内容和停止情况待
任务结束后再作判断。

## 9 v26 复核后的运行状态（2026-09-14）

v25/v26 首 token 对照先于 SoC 导出完成。相同采样参数和输入“你好”下，v25 包
`8bb7900988d21a1d2f06850a274ed86812c5a53fe6fa5aaaf67c630277ea4ae2` 输出 `Hello`，v26 包
`2b9b249fb155ac072581f8a3a482517448d2c50013484d4ca1448ac3dc29cc84` 输出 `你好`。因此 v26
修复了 v25 的首词候选排序问题，且没有改动 W4 code、zero point 或 group-128 布局。

随后导出的 SoC 数值包为
`.work/qwen2_5_0_5b_int4/qwen25_static_numeric_v26_l1fix.bin`，SHA-256 为
`f75f595c62807cdb34c4981329f39ef257e2626a91ab4a3eadf07ef8d63416a2`。包头的
`position_count=1`，所以它只验证一个完整数值 token 图和 DDR 加载 ABI，不具备交互 ChatML
所需的多 position 程序。

同一 v26 静态完整图在 CModel 中为 36,833,039 cycles，对应 100 MHz 下 2.714954 token/s；
这项结果是单 position 图的硬件等效周期，不能与包含完整 ChatML prefill 的交互 wall time
混用。交互 CModel 首轮测试使用
`.work/logs/qwen25_cmodel_v26_open_three_turn_1023_background_20260914.log`，已经输出中文
首轮并进入第二轮；第二轮出现“低延迟/低延时”重复，开放三轮语义门禁仍待最终停止标志确认。

SoC 已在 DDR timing 开启条件下后台执行同一 v26 单 position 图：PID `3192383`，日志为
`.work/logs/qwen25_soc_v26_l1fix_numeric_background_20260914_1819.log`。截至 40,000,000
simulation cycles，任务提交/完成计数为 `70389/70381`，仍有 8 个并行任务在运行；这表示
仿真持续推进而非死锁，最终通过标志和完整周期仍待进程结束。当前运行上限为 120,000,000
cycles，结束后必须检查 `SOC_QWEN25_FULL_PASS` 和输出 token `21467`，再更新 SoC 性能结论。

本轮硬件映射审查还确认：交互 CModel 的执行横幅仍为“Linear MQR4 + FP32 block”，
RMSNorm、残差、Attention/Softmax 和 SwiGLU 尚未通过 Complex SIMD 指令图执行；因此它可用于
量化数值和 MQR4 周期验证，但不能作为“全模型已硬件化”的证据。当前 SoC 单 position 图的
`position_count=1` 限制也必须在多 position 量化图完成后解除，不能用复制包头的方式绕过门禁。

## 10 v26 SoC DDR 数值图最终结果（2026-09-14）

后台任务已完成并产生 `SOC_QWEN25_FULL_PASS`。输入 token `151644` 的输出 token 为
`21467`，与 CModel 期望值一致；`81,405` 条命令全部接受，完整 24 层单 position 图在
DDR timing 模型下通过。最终日志：
`.work/logs/qwen25_soc_v26_l1fix_numeric_background_20260914_1819.log`。

有效 token 区间为 `51,337,681` cycles，因此 100 MHz 等效吞吐为 `1.9479 token/s`，距离
2.1 token/s 目标还差 `3,718,633` cycles（约 7.25%）。计数器如下：

| 指标 | 结果 |
| --- | ---: |
| DMA active | 44,331,649 cycles（86.35%） |
| Matrix active | 38,858,207 cycles（75.69%） |
| MIF busy | 35,454,309 cycles（69.06%） |
| MIF request idle | 15,779,562 cycles（30.74%） |
| PE active / available | 26,834,944 / 27,157,504（98.81%） |
| DMA-Matrix overlap | 35,010,552 cycles（68.20%） |
| DDR read | 265,521,040 bytes，160,574 requests |
| 有效 DDR 读带宽 | 约 517.2 MB/s（64-bit、100 MHz 折算） |

PE 利用率已经接近目标，主要缺口是 DDR 请求间空洞和 DMA/MIF 调度；下一步应合并连续
权重请求、提前填充 descriptor，并让下一窗口预取与当前写回保持全双工。该结果仍只覆盖
`position_count=1`，不能替代多 position KV cache 和三轮中文 SoC 对话验收。

## 11 MIF lookahead 归因实验

为排除仲裁器公平窗口造成的 DDR 空洞，使用同一 v27 两 panel batch 图分别运行默认两 burst
窗口和临时 8 burst 窗口。默认版本在 10,000,000 周期时 MIF active 为 `6,473,543`、
request idle 为 `3,474,926`；8 burst 版本在 5,000,000 周期时 MIF active 为 `3,236,277`、
request idle 为 `1,720,510`。归一化 MIF busy 为 **64.7354%** 与 **64.7255%**，PE 利用率
约为 **96.8%** 与 **96.78%**，没有可重复改善。两版 `mif_ar_stall` 都为 0，故当前约 35%
的请求间空闲主要来自 DDR bank/行时序、响应队列和 DMA 请求粒度，不能通过单纯扩大
arbiter lookahead 消除。该实验只保留为归因记录，未改变 release RTL。
