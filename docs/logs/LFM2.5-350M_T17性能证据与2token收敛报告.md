# LFM2.5-350M T17 性能证据与 2 token/s 收敛报告

## 1. 结论与适用范围

100 MHz 下 2 token/s 的稳态 decode 目标等价于每个新 token 不超过
`50,000,000 cycle`。当前最强的完整模型性能证据是 T17（`position=16`、
`valid_tokens=17`）静态程序的 burst-aware 参考 CModel：

| 指标 | 当前值 | 与目标的关系 |
| --- | ---: | --- |
| 完整命令数 | 112,020 | 包含 LM Head 双缓冲/Event 调度 |
| CModel cycle | 111,054,387 | 比 50,000,000 多 61,054,387 cycle |
| 100 MHz 等效时间 | 1.11054387 s/token | 仅是 CModel 等效时间 |
| 100 MHz 等效吞吐 | 0.900460 token/s | 距 2 token/s 还差 2.221 倍 |
| token / command 成功数 | 535 / 112,020 / 112,020 | 全部命令成功，未发生 task failure |

这证明真实 GGUF、校准、16 个 block、Final RMSNorm、Q6_K LM Head 和
Argmax 已能在同一参考模型中产生合法 token；它**不**证明 RTL SoC 在 100 MHz
下已经达到 0.900460 token/s，更不证明已达到 2 token/s。CModel 的 DMA 时间模型
刻意没有实例化 RTL MIF、AXI 仲裁、L1 FIFO 反压、命令取指或 RV64 轮询周期。

T17 仍是固定 position 的结构/性能门禁，KV backing store 为确定性零初始化测试
状态，不能将其解释为已完成的长上下文对话质量验证。4K context 的组件级预算、
输入模型统计和长期部署前提见
[LFM2.5-350M 100 MHz 下 2 token/s 精确性能预算](../LFM2.5-350M_2token性能预算.md)。

## 2. 证据层级与当前部署状态

下表严格区分三种证据，避免把局部测试或参考模型结果外推成 SoC 实测。

| 层级 | 产物或测试 | 已证明的事实 | 未证明的事实 |
| --- | --- | --- | --- |
| 参考 CModel | `lfm2_static_decode_cmodel_runner`，112,020 条 T17 pipeline cmd128 | 全部命令完成、token 合法、DMA/Compute 遥测和 burst 边界模型 | RTL 周期、DDR 控制器带宽、CPU 周期、SoC 吞吐 |
| RTL DMA 单元 | 8 KiB 对齐 `DDR→L1 COPY_1D`，专用 memory model | `ARLEN=63`、4 KiB 边界拆分、错误 drain，以及 16→64 beat 的相对改善 | 完整 LFM、真实 DDR 仲裁、端到端 token 时间 |
| RV64 SoC 有界 smoke | 当前已打包的 91,710 条 ordered T17 image | 裸机启动、10 条 ShortConv state-init 完成、首条 decode 命令被接收、单一 DDR image 映射正确 | 全部 decode 命令、Argmax、UART token、性能 |
| RV64 SoC A-cache 修复后探测 | 当前 ordered T17 image，3,000,000-cycle bounded probe | 已越过原 A-cache/FIFO 故障点，DDR 映射继续正确 | 全部 decode 命令、Argmax、UART token、性能 |

有界 SoC smoke 的通过记录为：`cycles=980638`、state-init `10/10`、首条 decode
命令已接收、`ddr_reads=66`、未映射 DDR 字节为零。它的 testbench 明确在这个
位置停止，故该 980,638 cycle 包含启动和初始化，不能摊入稳态 token 周期。

初次 full-token RTL 尝试曾在 cycle `1,437,424` 前后触发
`npu_matrix_direct_array_datapath.sv` 的 `Direct A-cache read exceeded the
two-entry array FIFO` 检查。此时 UART 仅输出 START，decode 已提交/完成 `12/4`
项，DMA done 为 14。该问题已由 datapath-owned A ingress reservation 和一个
64-bit response staging slot 修复；修复后 bounded probe 在 3,000,000 cycle 正常
停止，已接受 `861` 项、decode submitted/completed=`851/843`、DMA done=`411`、
DDR reads=`249,486`、unmapped=`0`，未再触发原检查。它仍只输出 UART START，
所以尚未产生任何 SoC token 或性能结论；完整长跑需要以独立日志和退出码重新验证。

### 2.1 Ordered 部署镜像与 pipeline CModel 镜像不是同一份文件

当前连续 DDR 部署包中的
`lfm2.decode_t17.cmd128.bin` 为 `91,710 × 16 = 1,467,360 byte` 的 ordered image；
其阶段命令分布如下。命令数是精确值，但不能按命令数比例分摊 cycle，因为 DMA
命令的搬运长度相差很大。

| 阶段 | 命令数 | 占 ordered image |
| --- | ---: | ---: |
| Embedding + position | 12 | 0.013% |
| 10 个 ShortConv block | 43,955 | 47.928% |
| 6 个 Attention block | 26,987 | 29.426% |
| Final RMSNorm + Q6_K LM Head + Argmax | 20,756 | 22.632% |
| **总计** | **91,710** | **100.000%** |

最新 CModel 采用的 LM Head pipeline image 为 `112,020 × 16 = 1,792,320 byte`。
它新增 20,310 条 `EVENT_REARM`，按每 50 个 Q6 segment 复用 248 个 Event ID；
两份 image 的 65,536 个 FP32 logits 已逐字节一致。CModel runner 为了在 inline
decode 时正确解析 Event generation，将 `EVENT_REARM` 作为硬提交边界，因此报告
23,211 个 runner batch；这**不是**裸机每 token 执行 23,211 次 CPU 提交。实际
bare-metal runner 对一个 token image 只执行一次 program launch 和一次完成等待。

pipeline image 还未替换当前 SoC DDR package 的 ordered command segment；因此
pipeline 的 CModel 数据是编译器调度证据，不能直接称为当前 SoC 部署性能。

## 3. 当前 CModel 的引擎时间账本

完整 T17 pipeline run 采用默认参考配置：读首响应延迟 `L_r=25 cycle`、DMA
burst 上限 64 beat。对满足对齐、同 dtype、rank-1 `DDR→L1 COPY` 的传输，CModel
显式计入每笔 burst 的地址接受和首响应延迟，并按 4 KiB 页边界切分；其它外部
访问仍按保守串行访问估算。

| CModel 遥测字段 | cycle 或字节 | 占 core cycle | 解释 |
| --- | ---: | ---: | --- |
| `core_active` | 111,054,387 cycle | 100.000% | 完整 T17 参考模型总周期 |
| `dma_active` | 108,155,644 cycle | 97.390% | 当前主导项，不等同于 RTL 总线 busy 周期 |
| `complex` | 3,762,246 cycle | 3.388% | Complex FP 活动计数 |
| `vector` | 70,656 cycle | 0.064% | 共享 PE Vector 活动计数 |
| `matrix_mac + matrix_accum` | 100,160 cycle | 0.090% | Matrix 局部活动计数，不是完整 Matrix task wall time |
| `dma_compute_overlap` | 1,074,969 cycle | 0.968% | 仅占 DMA active 的 0.994% |
| `matrix_complex_overlap` | 0 cycle | — | 当前没有该类重叠 |
| `dma_stall / l1_bank_stall / matrix_hazard` | 0 / 0 / 0 cycle | — | 仅说明参考模型未观察到这些条件 |
| DMA 读 / 写 | 263,733,504 / 6,144 byte | — | 一个 T17 decode 的外部数据计数 |

### 3.1 RTL 量化 SiLU 的实测基线

上述 `complex=3,762,246` 是 CModel 的参考计数，不是当前 RTL
`npu_complex_math_seq` 的逐拍时延。为把二者分开，Complex RTL testbench 新增
INT8、256 元素、量化 SiLU 任务：输入按 `2,6,10,14,18` 重复，使用标准 64-byte
QACT 参数 ABI；输出 progress=`256`，首五个 output 为
`-73,-95,-64,127,127`。从 command accept 后到 completion 实测为：

```text
C_QACT256,RTL = 122,136 cycle / 256 element
              = 477.09375 cycle/element
```

T17 的 16 个 layer 每层 FFN 宽度为 4,608，编译器以 256 元素切分；ordered profile
中的 `complex.ACT=18/layer` 因而对应 **288** 个 SiLU tile。若全部 tile 的实际数据
路径接近这一代表性基线，则 SiLU 单独占用：

```text
C_SiLU,projected = 16 * 18 * 122,136
                 = 35,175,168 cycle/token
                 = 70.350336% of the 50,000,000-cycle target
```

该投影并非整 token 的精确 RTL cycle：实际激活值会改变浮点近似子路径，且 SiLU 可与
DMA、Matrix 等不同引擎工作重叠。但 Complex 自身的这些 tile 不能相互并行；仅保留
14,824,832 cycle 给其余不可重叠 Complex、控制和尾部工作，无法形成 2 token/s 的安全
余量。把 Complex 的总独占预算先压至 10M cycle/token 是更可实施的门槛，对该 288 个
SiLU tile 意味着平均不超过 34,722 cycle/tile（135.6 cycle/element），至少约 3.52 倍
于当前基线；最终的连续 issue 流水应进一步接近“固定 fill + 每周期一元素”，以为 DMA
和其他 Complex 操作保留重叠空间。这个门槛必须用上述 quantized golden、完整 256 元素
进度和 SoC MIF 遥测共同验证，不能靠缩短张量、改变 QACT 参数或跳过写回获得。

为使账本可复算，令 `C_M` 为 Matrix MAC/accum、`C_C` 为 Complex、`C_V` 为
Vector、`C_ov` 为 DMA 与计算重叠，则未单列的 scheduler/control 残差为：

```text
C_residual = C_total - (C_DMA + C_C + C_V + C_M - C_ov)
           = 111,054,387
             - (108,155,644 + 3,762,246 + 70,656 + 100,160 - 1,074,969)
           = 40,650 cycle
```

因此本次总账本为：

```text
C_total = C_DMA + C_C + C_V + C_M - C_ov + C_residual
        = 111,054,387 cycle
```

`C_residual` 是由已报告计数推导出的余额，不能误认为硬件控制器的精确活动时间。
同样，`C_DMA` 与 `C_C` 的可重叠区已经从 wall time 中扣除；把表中各行直接相加会
重复计数。

在较旧、尚未计入 burst 首拍/页边界开销的 aggregate CModel 中，ordered image 为
99,440,212 cycle，pipeline image 为 98,405,863 cycle，后者减少 1,034,349 cycle
（1.0402%）。burst-aware CModel 将同一 pipeline image 修正为 111,054,387 cycle，
比旧 aggregate 估算多 12,648,524 cycle（12.853%）。这是一项模型保守性校正，
不是 RTL 回退；当前尚未执行同条件的 ordered/burst-aware 对照，不能把 111.054M
与 99.440M 直接解释为 pipeline 加速或减速。

## 4. DDR/DMA 的量化缺口

### 4.1 CModel aggregate 周期目标与 raw-DDR 口径

`dma_active` 是参考 scheduler 中 DMA task 的 wall-time 计数，其中包含 L1
destination、逐元素吞吐和固定控制的串行估算；它不是 AXI 读数据通道实际 busy
cycle。因此下面的商只能称为 **CModel aggregate DMA task rate**，不能称为实测
DDR 带宽：

```text
B_DMA,aggregate = 263,733,504 byte / 108,155,644 cycle
                = 2.438463 byte/cycle
```

若保持当前非 DMA 的**净**时间（已包含当前重叠效果），则：

```text
C_non_DMA_net = C_total - C_DMA
              = 2,898,743 cycle

C_DMA,target <= 50,000,000 - C_non_DMA_net
              = 47,101,257 cycle

B_DMA,aggregate,target >= 263,733,504 / 47,101,257
                       = 5.599288 byte/cycle
```

这要求 **CModel aggregate DMA task time** 至少压缩
`5.599288 / 2.438463 = 2.296` 倍。它不能直接推出物理 DDR 总线利用率。
即使完全忽略 Matrix、Complex、控制和写回，50,000,000 cycle 内搬完当前读流量的
绝对下限仍为 `263,733,504 / 50,000,000 = 5.274670 byte/cycle`，即 527.467 MB/s。
原性能预算提出的 640 MB/s 是较稳妥的系统验收目标，等价于 80% 的 64-bit 总线理论峰值；
它为实际页边界、读写冲突和调度空洞留下余量。

T17 telemetry 的读流量为外部 weight image `265,502,720 byte` 的 99.334%。这表明
当前 decode 基本每 token 流过一次已展开的权重镜像。它不能单独证明某一 address
range 被重复读取：现有计数没有按 weight/KV/embedding/命令区域分桶。相对于原 GGUF
参数数据 `216,923,136 byte` 的 121.579%，这个差额主要可能来自原生权重重排、对齐和
静态参数镜像；在没有地址直方图前，不应把它全部称为重复 DMA。

### 4.2 64-beat 的可达下界与为何仍不够

在极度乐观的假设下，若全部 263,733,504 byte 都是页对齐、连续、可走 64-beat
fast path 的读，且忽略写回、转换、Gather/Scatter、L1 反压和任何总线仲裁，则当前
CModel 的串行 transaction 公式为：

```text
C_read,ideal64 = ceil(263,733,504 / 8)
               + ceil(263,733,504 / 512) * (1 address + L_r)
               = 32,966,688 + 515,105 * 26
               = 46,359,418 cycle

C_total,ideal64+current-non-DMA
               = 46,359,418 + 2,898,743
               = 49,258,161 cycle
```

该数学下界距离 50M 只余 741,839 cycle，且没有计入 6,144 byte 写、非 streaming
操作、页/行碎片或实际 RTL 停顿。它说明两个事实：64-beat 是必要条件，但只有当大多数
权重传输都进入 fast path、并且流水能保留现有计算重叠时，T17 才有可能接近目标；仅靠
把 burst 从 16 改为 64 并不能留出安全余量。

### 4.3 已验证的 descriptor 级 DMA 分类

为避免把 aggregate DMA task time 错当成 DDR 空闲，CModel 在每一条已接受 DMA
descriptor 上记录了提交时的 transaction estimate。相同 T17 pipeline run 的结果如下；
这仍是 CModel 公式，不是 RTL MIF 或板级计数。

| 分类 | 数据量 / cycle | 在 descriptor estimate 中的比例 | 含义 |
| --- | ---: | ---: | --- |
| 对齐 rank-1 DDR→L1 stream | 263,729,920 byte、515,290 transactions、46,363,780 cycle | 99.998641% 的全部 DDR read byte | 已走 64-beat、4 KiB 边界切分的 fast path |
| scalar DDR read | 3,584 byte、96,768 cycle | 0.001359% 的 read byte | 对齐、转换或 layout 不能使用 stream 的尾项 |
| scalar DDR write | 6,144 byte、116,736 cycle | — | 当前 RTL 没有 L1→DDR write burst fast path |
| L1 source / destination estimate | 71,350 / 33,264,755 cycle | 30.834% 的分类 cycle | DMA task 内的 L1 端口/目的端串行成本 |
| element throughput estimate | 28,082,747 cycle | 25.975% 的分类 cycle | DMA task 内按元素推进的参考成本 |
| fixed estimate | 119,331 cycle | 0.110% 的分类 cycle | 每 descriptor 固定开销 |

这些分类项合计 `108,115,467 cycle`，与 scheduler 观察到的
`dma_active=108,155,644 cycle` 相差 `40,177 cycle`（0.037%）；两者的计数边界不同，
不应强行逐项相减。fast stream 本身的参考速率为
`263,729,920 / 46,363,780 = 5.688275 byte/cycle`，已高于上节把 aggregate task
time 换算出的 `5.599288 byte/cycle` 门槛。由此可以排除“六个 artifact 未合并或主权重
没有走连续 64-beat 读取”作为当前主要原因。

真正的收敛对象是 stream 与 L1 destination/element 之间的可重叠程度，以及 RTL
MIF 是否能在实际 DDR 中达到同样的连续 request 分布。不能把 `33.265M + 28.083M`
直接从 token cycle 中扣除：当前 CModel 有意按保守串行公式累计，实际硬件能否重叠必须
依靠 beat、L1 port、outstanding 和 task-overlap 计数验证。

### 4.4 命令图阶段归因

对同一 pipeline image 的离线 descriptor ledger 将 39,777 条 DMA 的估算成本按真实
命令边界分类如下。这里的 stage command 包含控制、Matrix 和 Complex 指令，DMA command
才进入最后两列；全部数字仍是 CModel reference estimator。

| 阶段 | pipeline command | DMA command | DDR→L1 stream byte | DMA estimate cycle |
| --- | ---: | ---: | ---: | ---: |
| Embedding + position | 12 | 6 | 64 | 57,320 |
| 10 × ShortConv | 43,955 | 19,530 | 114,838,400 | 47,010,630 |
| 6 × Attention | 26,987 | 12,042 | 65,004,288 | 26,820,930 |
| Final RMSNorm + LM Head + Argmax | 41,066 | 8,199 | 83,887,168 | 34,226,987 |
| **总计** | **112,020** | **39,777** | **263,729,920** | **108,115,867** |

final tail 的 command 数含 20,310 条 `EVENT_REARM`；它没有减少 DMA byte 或 descriptor
estimate，只带来 `1,074,969 cycle` 的 DMA/compute overlap。ShortConv 与 Attention
仍主要按 ordered 命令推进。38,431 条 `DDR→L1 COPY_1D` 都满足 rank-1、8-byte 对齐、
同 dtype 和无转换的 fast-path 条件；剩余外部非流式 read 只有 Gather 的 3,584 byte，
write 只有 Scatter 的 6,144 byte。最大的 payload 已经是 12,940 个 8 KiB INT8 panel、
4,096 个 16 KiB INT8 panel、1,024 个 32 KiB INT8 panel，以及紧凑 INT32 partial。

因此继续将六个 artifact 合并、填充或把普通 COPY 改 burst，对这一 T17 image 基本没有
可观测的空间。即使让 L1 destination 和 element 两项彼此完全并行、但都仍串在 DDR
stream 后，参考下界仍为

```text
46.364M + max(33.265M, 28.083M) = 79.629M cycle/token
```

即约 1.256 token/s。2 token/s 要求这两项大部分也被 DDR 接收和下游计算隐藏，而不是
仅通过命令数或文件数压缩获得。后续 RTL 以 `ΔR_beat * 8 / Δtoken_cycle`、MIF active、
L1 port busy 和 DMA/compute overlap 做独立验证；不可把这张 CModel 表当作 SoC 实测。

RTL DMA 单元基准对此给出了独立但范围很窄的证据：在 8 KiB 对齐 copy、首拍延迟 12
cycle、相邻 beat 间隔 2 cycle 的专用 memory model 中，16 beat 为 4,199 cycle，64
beat 为 3,383 cycle，减少 816 cycle（19.43%）。CModel 的 1,024-byte 定向回归在
`L_r=5` 时为 16 beat 437 cycle、64 beat 401 cycle（8.24%）。两项百分比不同是因为
memory model、传输长度和 latency 配置不同；二者都不能外推为 SoC 加速百分比。

当前 RTL 也仍有明确的结构上限：`npu_axi_mif_master` 仅在 `MIF_IDLE` 接收请求，读路径
必须经历 `READ_ADDR → READ_DATA → IDLE`；`npu_mif_arbiter` 在完整多 beat 响应结束前
保持 owner。因此一个 64-beat request 虽可持续传 beat，但下一个 AR 不能在首拍等待期间
提前发出。要稳定接近 5.6 byte/cycle，需要在功能验证后评估多 outstanding 读队列或
预取队列，而不能仅增加单笔 `ARLEN`。

## 5. CPU 参与、数据驻留与可量化缺口

当前固定 T17 生成物已经将大张量路径从 RV64 移除，artifact metadata 给出如下确定事实：

| 运行阶段 | CPU 已知工作 | 已知数据量 | NPU/DDR 工作 |
| --- | --- | ---: | --- |
| session 初始化 | 地址根和少量控制寄存器；一次启动 | 未提供 retired-cycle 计数 | 10 条 NPU DMA FILL 清零 122,880 byte ShortConv state |
| 每 token 输入 | 写入 token scalar | 4 byte 逻辑 token payload | 读取 embedding/weight/KV 等 |
| 每 token 执行 | 一次 program launch 与当前 `program_wait` 轮询 | 不搬运模型张量 | 静态 cmd128 执行全部算子 |
| 每 token 输出 | 读取 next-token scalar，查 tokenizer、立即 UART 输出 | 4 byte token result；artifact 汇总为 8 byte CPU scalar | Argmax 在 NPU L1 完成，CPU 不读取 logits |

生成 artifact 明确记录：`runtime_cpu_large_tensor_bytes_per_token=0`、
`intermediate_cpu_copy_bytes=0`、`runtime_cpu_float_math=false`、
`runtime_cpu_vector_math=false`。因此当前瓶颈不是 CPU 权重 pack 或 CPU 大块 copy。
不过 CPU **退休周期和轮询占用率尚未采样**：生成的 bare-metal runner 目前使用
`npu_drv_program_wait()`，尚未把 NPU 完成中断接到实际 LFM app 的 PLIC handler。不能
据此声称 CPU 时间占比为零。

下一轮 SoC 验证应同时记录 RV64 retired cycle、轮询 MMIO load 数、NPU IRQ 从断言到 ack
的周期、以及 CPU 对模型地址空间的 read/write byte。这样可以把“CPU 不做大算子”的
结构事实升级为可审计的时间占比；完成 IRQ 等待后，CPU 可在 NPU 执行期间 `wfi`，但这
主要降低 CPU 占用，不能替代 DMA 吞吐优化。

## 6. 阶段化收敛目标与优先级

| 优先级 | 修改方向 | 量化验收门槛 | 原因 |
| --- | --- | --- | --- |
| P0 | 保持 Direct A-cache 三项 ingress reservation 并完成 full-token 回归 | timed SoC 能完整执行 T17 并输出一个 UART token | 原 1.437M-cycle FIFO 边界已在 3M-cycle probe 越过，但仍无 token 证据 |
| P1 | 为 MIF/DDR 加 burst、beat、首拍空洞、outstanding、按 region byte 的计数器 | 可分开报告 command/weight/KV/embedding 的 read/write byte 与实际平均 burst | CModel 已证明 99.9986% read byte 是 fast stream；仍缺 RTL 实测分布和带宽 |
| P2 | 让 stream 与 L1 destination/element 流水重叠；评估至少双 outstanding 读 | CModel aggregate：`C_DMA <= 47,101,257`；RTL 另报 raw read bus byte/cycle | 连续 64-beat 格式已生效，剩余 2.296 倍是 aggregate task-time 与重叠问题 |
| P3 | 将双 bank DMA 预取扩展到 93 个 native linear，而非只覆盖 LM Head；只在真正 RAW/WAR 边界等待 Event | 保持 logits byte-identical；记录 DMA-compute overlap、每层 panel wait 和 PE issue | 当前 pipeline 在旧 aggregate 模型只节省 1.040%，最新计数中的 overlap 仅 1.075M cycle |
| P4 | 将静态 pipeline command image 打包进 SoC，开启 timed DDR model，采集 CPU/NPU/DDR 全量计数 | 一个 token 的 `cycle <= 50,000,000`、一次 program launch/一次完成、CPU 大搬运为 0 | 这是 2 token/s 的第一个端到端门槛，不可由 CModel 或单元 test 代替 |
| P5 | position variant/动态 mask 和真实 KV 前缀数值，扩展到连续 token 与长 context | 至少一个完整 chat token 流，随后以真实 context 单独报告稳态周期 | T17 的零 KV、固定 position 只验证结构和短上下文命令语义 |

P2 不能通过降低读取覆盖范围来达到数字。若流量不变，CModel aggregate DMA task time
必须达到上述上限；若编译器通过 A 保留、跨算子 L1 驻留或权重/scale 合并减少读取字节，
则应同时报告减少后的 `R` 并按同一公式重算 `R / (50M - C_non_DMA_net)`。RTL 另以
raw AXI read byte/cycle、平均 burst、outstanding 和 L1 port busy 说明真正的传输与重叠，
避免把“少读数据”“CModel 串行项减少”和“同样数据更快搬运”混为一项收益。

## 7. 可复核命令与证据文件

完整参考 CModel（需要本地 GGUF 与 calibration，耗时较长）：

```sh
NPU_RUN_LFM2_STATIC_DECODE_CMODEL=1 \
  PYTHONPATH=compiler/tvm_backend:compiler/traditional \
  python3 -m unittest compiler.tests.test_lfm2_static_decode_cmodel -v
```

DMA 64-beat 的 RTL 单元回归：

```sh
make -C rtl/engines dma
```

有界 SoC 集成 smoke：

```sh
make -C soc sim-lfm2-static-smoke
```

本报告使用的原始输出保存在：

- `.work/logs/lfm2_static_decode_cmodel_burst_timing_20260909.log`；
- `.work/lfm2_static_decode_t17_20260909/lfm2.decode_t17.pipeline.log`；
- `.work/logs/lfm2_static_probe_20260909_105104.log`（有界 SoC smoke）；
- `.work/logs/lfm2_static_full_mode_probe_20260909_105410.log`（当前 full-token
  历史 A-cache FIFO blocker）；
- `.work/logs/lfm2_static_full_credit_probe_20260909_111418.log`（修复后 3M-cycle
  bounded probe）；
- `.work/logs/lfm2_static_decode_t17_dma_profile_20260909.log`（descriptor 级 DMA
  CModel 分类）；
- 真实图像、manifest 和连续 DDR package 位于 `.work/lfm2_static_decode_t17_20260909/`。

关键实现位置为
`cmodel/src/npu_core.c`（burst-aware CModel 公式）、
`rtl/engines/tb/tb_npu_dma_engine.sv`（DMA 单元基准）、
`rtl/memory/npu_axi_mif_master.sv` 和 `rtl/memory/npu_mif_arbiter.sv`
（当前单 outstanding 结构）、以及
`soc/sim/verilator/tb_npu_rv64_soc_lfm2_static.{sv,cpp}`（SoC smoke 的停止条件）。
