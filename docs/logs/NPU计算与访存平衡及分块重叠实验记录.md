# NPU 计算与访存平衡及分块重叠设计

更新时间：2026-10-08。当前优先目标是 Matrix + Complex 不超过 70,000 LUT；性能验收仍需使用正确的完整对话、DDR 时序模拟和 UART 完整文字输出时间。本文的速率预算与调度模型不能代替 SoC 实测。

## 1. 实际硬件与速率预算

当前 `npu_reconfigurable_matrix_vector_array` 实际实例化 **4 个物理 PE**，每个 PE 为 8 个 4×8 乘法单元。16 个逻辑输出 lane 分四个物理 phase 执行；`BASE_MUL_ROWS/COLS` 不等于物理 PE 数，不能通过修改它们假定阵列已经缩小。峰值为 W4A8 32 MAC/cycle、W8A8/W6A8 16 MAC/cycle、W16A16 4 MAC/cycle。100 MHz 对应 6.4/3.2/0.8 GOPS，按一次 MAC 为两次运算计。

对 $C_{M\times N}=A_{M\times K}B_{K\times N}$，每组输入读取一次时：

$$
F=MKN,\qquad
V=\left\lceil MKb_A/8\right\rceil+
\left\lceil KNb_W/8\right\rceil+
\left\lceil MNb_C/8\right\rceil+V_{profile}+V_{extra}.
$$

令总线峰值 $B=8$ B/cycle、目标有效率 $\eta_B=0.9$、计算有效率 $\eta_P=0.95$，则：

$$
T_B\ge\left\lceil V/(B\eta_B)\right\rceil,\quad
T_P\ge\left\lceil F/(P\cdot r\cdot\eta_P)\right\rceil,\quad
T_{rate}\ge\max(T_B,T_P).
$$

$P$ 为物理 PE 数，W4A8 的 $r=8$ MAC/PE/cycle。该式没有加入 MQR4 归并、命令供给、尾块、L1 争用、Complex、UART 或全局归约开销，因此是下界。真实 DMA 字节应覆盖 padding、profile、KV、重复读取及写回，不能仅按权重文件体积估算。

以下为通用 W4A8 GEMM 的示例：K=896、N=4864、INT16 输出，不含额外 profile/KV 流量。2/8 PE 仅为尚未实现的设计备选。

| M | PE | MAC 下界周期 | 总传输下界周期 | 限制速率 |
|---:|---:|---:|---:|---|
| 1 | 2 | 286,720 | 304,125 | 访存；计算余量很小 |
| 1 | 4 | 143,360 | 304,125 | 访存 |
| 2 | 2 | 573,440 | 305,600 | 计算 |
| 2 | 4 | 286,720 | 305,600 | 接近平衡 |
| 16 | 2 | 4,587,520 | 326,258 | 计算 |
| 16 | 4 | 2,293,760 | 326,258 | 计算 |
| 16 | 8 | 1,146,880 | 326,258 | 计算 |

**单行 decode 与多行 prefill 必须分开决策。** M=1、只计 W4 权重时需要约 $8/0.5=16$ MAC/cycle；两 PE 有机会匹配总线。但 M=16 时每个权重被复用 16 次，理想计算需求大幅增加。四 PE 在上述 prefill 下，仅受计算下界限制的总线占用上限约为 $V/(8T_P)=12.8\%$；此时要求整体 DDR 90% 并不合理，继续削减 PE 还会降低 prefill 吞吐。PE 的 95% 门槛应按有效计算窗口统计，不能把整个 token 内的等待时间算成同一指标。

`compiler/traditional/compute_memory_balance.py` 提供上述预算及分块缓冲生命周期模型。调用者可输入实际传输字节；输出明确标记为估算。它目前是编译期分析工具，尚未接入正式指令生成器，不代表编译包已自动采用新调度。

## 2. 已有运行证据与瓶颈判断

《SoC吞吐木桶效应分析》记录的 1.54B-cycle **未完成运行快照**：DDR 整体读占用约 47.8%，MIF 活跃窗口约 94.3%，Matrix compute window 约占 10.6%，窗口内 PE slots 100%，Matrix/Complex 重叠约占 1.19%。这些数据表明已发出的 burst 服务效率较高，存在大量请求空窗；它们不证明当前完整模型的 token/s，也不证明首 token 语义正确。

完整 ChatML CModel 的 epilogue 双 bank A/B 曾保持同一输出 token，却让总周期增加约 0.32%：Matrix/Complex 重叠增加 15,072 周期，DMA/计算重叠反而减少 137,774 周期。**不能只优化两个计算引擎的 overlap 数值，必须同时比较完整输出周期和 DDR 流量。**

因此先检查各窗口的真实最后读者、MQR4 group merge、profile 供给和下块权重预取；减少 PE 必须有同版本、同输入、同 DDR 时序的 A/B 结果支持。扩大 cache、outstanding 或任务表，不会自动修复错误的依赖链。

### 2.1 不能把计算窗口 100% 当作完整引擎 100%

本轮同源 RTL W4A8 分组 profile 的 K=4,864、N=16、M=1 任务共 **3,585 cycles**；完成 77,824 MAC，理论最低 compute 为 **2,432 cycles**，因而完整任务的有效速度为 **21.71 MAC/cycle**，相对 32 MAC/cycle 峰值的总体利用率为 **67.84%**。报告中的 PE active/available=9,728/9,728 是有效计算窗口内统计；它没有包括 profile 读取、归并、重量化 issue/drain 和完成开销，不能用来证明引擎总体已经达到 95%。

同一任务的 `quant_issue=76`、`quant_drain=710`、`compute=2,090`、`compute_drain=456`。这些分类覆盖同一任务执行区间，不能将它们重复加到总周期以外。常规 grouped-MQR1 microbenchmark 也不能直接替代完整 MQR4 模型性能。当前 W4A8 八路重量化与 Matrix 峰值关系应按“每 group 128 个 K 的计算时间 vs. 16 个结果的两拍 issue 与 drain”比较，而不是要求每一拍都有 32 个重量化输出。

若减少为两个 PE，单此任务的 MAC 下界就增到 4,864 cycles；原有缩放/归并开销不会自动消失。因此减少 PE 必须同时验证这些开销是否能被下一组预取及 Complex 窗口隐藏，不能只由裸 DDR roofline 认定减半不损失实际性能。

## 3. 采用独立输入/输出槽生命周期

对已经完成完整 K reduction、且输出 scale 已确定的 tile，建立：

```text
LOAD(t) → MATRIX(t) → COMPLEX(t) → STORE(t)
LOAD(t)   等待 MATRIX(t-banks) 释放输入槽
MATRIX(t) 等待 STORE(t-banks) 释放输出槽
```

输入槽与输出槽必须是独立、不重叠的物理区域。下一块 LOAD 不需要等待上块 STORE；相同输出槽的下一次写入必须等待前一块最终读者结束。原图的生产者依赖、常量更新、地址窗口及事件生命周期仍须保留，不能仅按 tile 下标放松。

理想稳态可形成 `LOAD(t+1) || MATRIX(t) || COMPLEX(t-1) || STORE(t-2)`。读写 DMA 是否可并行还取决于实际 DMA、MIF、DDR 及 L1 bank 路径，分析工具默认把读写放到同一 DMA 资源；只有验证全双工链路后才打开独立资源估算。分块增多会增加任务开销，所以选择依据是端到端周期和 L1 容量，而不是越小越好。

## 4. 不可消除的归约屏障

以下依赖不能通过重排指令消除：

- Dynamic per-token A8 的 absmax 依赖整条 row；先归约再量化。可缓存 row，避免再次 DDR 读取。
- RMSNorm 的 sum-of-squares 依赖整条 row；分片提交部分统计，FINAL 后才应用归一化。
- Softmax 需要整条逻辑 row 的归一化；使用在线 max/sum/PV 递推可降低外存中间结果，但仍须保留跨片状态与最终归一化语义。
- MQR4 的动态 INT16 output scale 依赖同一 row 的全部输出摘要；先生成各 tile 宽域结果与摘要，再 REDUCE，再流水 FINAL/Complex。不能提前对每 group 舍入或给各 tile 使用不同 scale，却声称与原 per-token 合同等价。
- SwiGLU 是逐元素操作，可在同范围 gate/up 完成后分块执行；down projection 的输入 A8 scale 若为 per-token，仍有整条 SwiGLU row 的 absmax 屏障。

因此采用“两阶段归约 + 局部流水”，保留 quantization、一次最终 RNE、bias 与残差顺序。分析工具会拒绝把未完成 reduction 或未知 scale 的 tile 当成可立即消费的 elementwise tile。

## 5. 当前推进顺序与验收条件

1. 压缩重复/过宽的算术和控制通路，先保留四 PE 作为性能基线；通用 MQR1 的 16→8 路复用正在实验，W4A8 现有八路路径保持原节拍。
2. 将输入释放事件与输出释放事件分离，先在正确的完整可执行包中做 DMA、Matrix、Complex 窗口对照；历史 epilogue 双 bank 候选已被周期结果否定，不能直接当成完成方案。
3. 对 2/4 PE、不同 Complex 并行度建立相同精度合同的 OOC 与功能 A/B；缩减的额外计算时间必须能由访存/其他计算窗口隐藏，且真实 prefill 延迟单独达标。
4. 在同次 SoC DDR-timing 对话中记录 UART 文本完成周期、读写 bytes、读写重叠、请求空窗、Matrix/Complex busy overlap、有效 PE/lane 槽占用。
5. 最终仍需证明 Matrix + Complex ≤70K LUT、全 SoC FPGA 资源及时序通过、三轮 1024-token 中文对话语义及 ≥1.9 token/s；本轮 OOC 和速率预算不代替这些验收。

## 6. 本轮面积瓶颈与缩减优先级

远端同源通用 Matrix/Vector 基线为 63,059 LUT；Complex 树形前导检测候选为 60,441 LUT。这是两个模块的 OOC 资源数，不等于完整 SoC 综合总数，也不能计入此前已关闭功能的部署配置。两者仍明显高于 70K LUT 目标。

| 模块层级 | LUT | 对优化的含义 |
|---|---:|---|
| Matrix PE array（含阵列组织） | 21,000 | 仅占 Matrix/Vector 约三分之一；减少 PE 无法单独解决面积目标 |
| Matrix 通用 16-lane MQR1 | 10,667 | 相比合法单行输出规模配置偏大，优先测量八路复用 |
| Matrix MQR4 controller（含 scale/reduce） | 8,870 | 需要保持跨 group 宽域合并及一次最终舍入 |
| Matrix Scalar fallback | 4,483 | 关闭会减少指令能力；SoC 已关闭，不能重复计收益 |
| Vector 独立附加运算 | 3,000 | 要保持 ADD/MAX/CMP 等非 GEMM 操作 |
| Complex 通用 legacy controller | 17,485 | 大控制器是面积重点，不能把关闭它宣称为等价优化 |
| Complex legacy datapath | 2,762 | 含共享数学 sequencer，不应随意删除通用函数 |
| Complex mixed FMA stream 前端 | 4,815 | 两个共享 FMA 已独立计入 Complex，前端需压缩数据/tag 调度逻辑 |

表中每行使用互不包含的对应层级；不把父模块及其子模块重复相加。通用 Matrix 报告为零 LUTRAM；Complex 合计 466 LUTRAM，当前大面积主要是算术/选择/控制逻辑，而非大量分布式存储。后续裁剪应以功能集合、完整流水周期及同源资源对照决定，保留通用性。

## 7. Compact Matrix 输出后的消费块接入正式编译器

`make_direct_complex_tasks` 的 compact-C 分支原先将静态 Requantize/ACT 固定分成 256 元素。新的 `direct_pipeline_partition.py` 依据目标任务表容量与输入/输出位宽选择消费块：以一个 Direct producer 最多 16 列计，预留 consumer 和预取位置；块边界同时满足输入和输出 64-byte 对齐、16 列量子和 Complex 256 长度上限。对默认八项任务窗口，INT32→INT8 与 INT8→INT8 选择 64 元素；INT4 输出至少 128 元素以保持 packed-byte 起点对齐。若对齐要求超出窗口预算，优先保证地址正确，不能声称所有 dtype 均能一次容纳整个流水组。

此修改正式作用于通用 Direct compact-C 静态逐元素链，保持每块完整 K 归约及原有 read/write spans、event 依赖。它不放松动态 A8、RMSNorm、Softmax 或 MQR4 per-token output scale 的全行屏障，也没有改变 CPU/SoC 参数。原本已经分块的非 compact 16×16 panel 分支不变。

远端同源 CModel 对照使用 M=1、K=32、W4A8 Matrix→静态 affine INT8 Requantize→SiLU 链、相同输入及 constant image；两版输出逐元素完全一致。

| N | 固定 256 元素：总周期 | 窗口块：总周期 | Matrix/Complex overlap | DMA active（两版相同） | 指令数 |
|---:|---:|---:|---:|---:|---:|
| 256 | 6,876 | 6,653（−3.24%） | 0→396 | 5,586 | 37→39 |
| 512 | 13,474 | 13,029（−3.30%） | 132→924 | 11,026 | 69→75 |

较小消费块增加指令，但消除了等待全 256 列的部分空窗。DMA/compute overlap 仍为零，不能由这两个小图宣称全双工、DDR 90% 或完整模型达标。`test_direct_pipeline_partition`、`test_model_compilation`、`test_direct_outer_schedule` 共 80 项远端测试通过，覆盖全 dtype 起点对齐、合法长度、完整块生产者/消费者衔接和已有编译器行为。A/B 完整 JSON 及旧编译器快照位于 `.work/compact_post_tiles_20261007/`。CModel 周期只用于同合同 A/B，不代替 SoC DDR 时序模型实测。

同一分块策略随后对 K=896 复测：N=256 的 CModel 总周期 **27,902→27,374（−1.89%）**、Matrix/Complex overlap **0→699**；N=512 为 **54,788→54,260（−0.96%）**、overlap **761→1,631**。DMA active 分别维持 **19,700/39,146**，输出均逐元素一致。长 K 下 Matrix 持续占用增加，消费分块能隐藏的占比变小，这是正常的计算/传输/消费者平衡；结果文件为 `.work/compact_post_tiles_20261007/ab_extended.log`。


## 8. Direct B 面板预取解除整包 DMA 屏障

普通驻留 L1 的 Direct 路径原先一次搬入全部 packed B，Matrix 虽按列执行，却没有声明 A/B 的精确 read spans，所有输出块都等整包 B DMA 完成。改为在固定 L1 地址中顺序加载完整列面板窗口；Matrix 的 read spans 包含本次 A、B 和续算 C 的实际范围，因此只等待覆盖自己范围的 load。每个 packed B 字节仍恰好搬一次，没有复制权重、增加 L1 缓冲容量或改变模型码本。不同 M tile 继续共享同一驻留 B。

新增 `direct_weight_prefetch.py` 负责任务拆分，策略放在 `direct_pipeline_partition.py`。默认八项任务窗口每次搬四个 16-column B panel；如果该窗口小于 4 KiB，则保留一次 load，摊薄 DMA 启动/指令开销。4 KiB 是当前 CModel 对照得到的保守启发式，尚不是所有模型或真实 DDR 的最优解。最后一块只传实际 storage_bytes（包括既有 padding），两端起点保持 64-byte 对齐；常量参数仍提前供给，归约屏障不变。

| 形状 M/K/N | CModel 总周期 | 变化 | DMA/compute overlap | Matrix/Complex overlap |
|---|---:|---:|---:|---:|
| m1 / k32 / n256 | 6,653→6,653 | +0.00% | 0→0 | 396→396 |
| m1 / k32 / n512 | 13,029→13,029 | +0.00% | 0→0 | 924→924 |
| m1 / k128 / n256 | 8,690→8,269 | -4.84% | 0→669 | 699→516 |
| m1 / k128 / n512 | 16,988→16,337 | -3.83% | 0→993 | 1,631→1,448 |
| m1 / k256 / n256 | 11,804→10,973 | -7.04% | 0→1,053 | 699→516 |
| m1 / k896 / n256 | 27,374→24,597 | -10.14% | 0→2,973 | 699→516 |
| m1 / k896 / n512 | 54,260→49,665 | -8.47% | 0→4,833 | 1,631→1,448 |
| m16 / k128 / n256 | 385,145→383,583 | -0.41% | 0→1,626 | 15,600→15,600 |
| m1 / k4480 / n65 | 36,390→31,858 | -12.45% | 0→4,562 | 213→213 |

九组远端 CModel A/B 的输出全部逐元素一致。K=896/N=256 的 DMA active 是 19,700→19,712，N=512 是 39,146→39,200；有效 B payload 未增加，少量 active 开销来自额外 load 指令。小 K=32 两组命令/周期完全不变。多行 prefill 的变化仅 −0.41%，不能用 decode 的 −10.14% 收益推断 prefill 同样改善。K=4,480/N=65 覆盖 Direct 的 K 分片及尾列。

首次 82 项编译器回归发现：精确 spans 放松了续算对不相关 C 的等待，原 admission group 会把同一 M/N 的下一 K 段过早拉入，破坏 K-block→N-tile→M-tile 的权重复用顺序。现给多 K 段的 admission group 加上 K 起点，保留原 M 复用顺序，而不重新增加整张 C 的伪依赖。修复后 88 项编译器及 CModel 集成回归全部通过。实验快照、A/B JSON 和日志位于 `.work/direct_weight_prefetch_20261007/`。`ab_release.log` 记录最终工作树；`ab_staged.log` 使用 HEAD 与仅含本次修改的编译器快照重新对照，九组计数和输出相同，排除了既有未提交调度修改对本次收益的影响。该改动面向通用静态 Direct 图；完整 AWQ/MQR4 LLM 仍须另行接入和实测，不能据此报告完整对话 token/s。

### 8.1 全双工审查与剩余限制

`npu_dma_controller` 只在 ST_IDLE 拉高 task_ready，每次锁存一个 descriptor；`npu_dma_engine` 的快速读 stream 也是当前任务的子路径，并非第二条独立写任务。MIF/AXI 能同时有读写事务，不等于 DMA 可以并行接收两个不同方向的任务。当前模型必须继续把 LOAD/STORE 视为共享 DMA 资源，不能打开未实现的 full-duplex 估算。后续独立读写队列及完成关联需要 NPU RTL、scheduler、CModel 同步实现并用两个方向同时在途的测试证明。

四 PE 暂时保留。M=1 的理论速率有余量，但已测完整 Matrix 任务只有 21.71 MAC/cycle，有 profile/量化 drain 空窗；把 PE 减半后的额外计算时间可能反而超过访存窗口。先隐藏 supply/epilogue 空窗，再以完整模型 DDR-timing A/B 判定可缩减的 PE 和 Complex lane 数。不能用“PE active-window 100%”代替完整任务或完整 token 的利用率。


## 9. MQR4 的单 lane 缩放是裸 PE 峰值之后的短板

### 9.1 同源 RTL 计时与已合入重构

在冻结的实际 Matrix engine bench（L1 单 beat 延迟模型、并行 panel 接口，非 DDR/SoC）中，K=256、N=16 的 v3 ACCUM 为 665 cycles。本轮把只剩一路 scale 的旧两级 TILE_MAX lane reduction 去掉，每列少两拍，变为 **633 cycles**；v4 两行 1326→1262。全部宽域值、动态输出尺度、最终 INT16 结果及状态检查通过。完整通用 Matrix/Vector OOC **61,159→61,015 LUT**，100 MHz setup WNS +0.988 ns 不变。120 MHz 同一 DCP 约束复核 WNS −0.714 ns、hold −0.046 ns，两版相同，仍需修复时序；不能将 100 MHz setup 正值写成 FPGA 已通过。

候选的同一 16-column/2-group ACCUM：scale 状态占 **256 cycles**、tile max 占 **48 cycles**，逻辑 PE issue=32；每次逻辑 issue 包含四个物理 phase，裸 MAC 下界是 4096/32=128 cycles。scale、PE 和存取可部分重叠，不能将这些窗口直接相加。当前每个 group 的 16-column scale 仍为 **128 cycles**，即每输出列 8 cycles；FINAL 的 align/multiply/RNE 状态为 **160 cycles**，每输出列 10 cycles。FINAL 不执行 PE MAC，不能把其 active 算成 PE 利用率。

256-cycle Direct mock 能重叠 scale 和下组 context，两个版本的 child launch 间隔均为 259/260/260 cycles；本次只减少任务尾部 32 cycles。改用 64-cycle 理想 Direct child，两个版本的 context_overlap 均为 0，既有严格测试失败。这明确区分了“能够并行”与“能够按峰值稳态供给”。该失败不是本次去除两级摘要造成的回退，也不能用较慢 mock 的通过绕过。代码和日志见 `.work/mqr4_single_lane_summary_20261007/`。

### 9.2 与 DDR 的匹配不能只看 32 MAC/cycle

W4A8 group K=128、16 个输出有 2048 MAC，四 PE 的计算下界为 64 cycles。只计权重 1024 B，在 8 B/cycle×90% 下传输下界约为 143 cycles；叠加 profile、activation/KV 及实际 padding 会增加流量。当前 128-cycle scale 的理想稳态上限为 16 MAC/cycle，已经比裸峰值 32 减半；它只比权重流量需要的 14.4 MAC/cycle 高约 11%，再加 context、尾部、FINAL 和全行归约屏障，余量可能不足。单个短 tile 的实测 4096/633=6.47 MAC/cycle 包含启动和收尾，不能直接代替大模型稳态速率，但足以否定“峰值有余量就能无损砍半”的推理。

因此目前的结论分三层：单行 decode 的裸 PE 算力可匹配总线；完整 MQR4 路径的 scale/context/FINAL 存在计算与控制短板；真实 token 内仍有 DMA 供给空窗，尚不能仅凭局部数据证明整个模型纯内存受限。M>1 prefill 的权重复用会显著提高算术强度，必须单独比较 PE 下界。低整体 DDR 占用可能来自计算限制、依赖屏障或供给失衡，不能一概当作 DDR 控制器问题。

### 9.3 后续核心计算通路的吞吐合同

下一阶段保留现有共享 scale 乘法资源，优先将逐列“发起→等待→提交”的控制改为带 column tag 的 issue/retire 流水；静态 profile 与下组 partial 采用独立生命周期。要求对一个 16-column group，scale issue 的稳态 II 至少降到 4（16×4=64 cycles），若要为 context 和握手留出余量，目标是 II≤3。乘法 latency 可以大于 3，只要前后输入/tag/宽累加提交都持续供给；单改 ready_o 而不流水化 controller 不会改善当前吞吐。

必须同时保持：各 group 对齐后的宽域累加、溢出检查、一次最终 RNE、共用 token output scale，以及错误发生后在途 Direct/L1 请求排空。下一组 profile 的写入不能覆盖当前 scale 尚未消费的数据。内存用标准小 RAM/FIFO，不能用大 LUTRAM 或增加无界 slot 来隐藏生命周期错误。Matrix(t+1)、Complex(t) 和 DMA(t+2) 的窗口仍按第 3/4 节的独立槽及全行归约边界决定。

Core 瘦身顺序为去除上述缩放/供给空窗，再比较 2/4 PE 和不同 Complex lane 的完整 DDR-timing A/B；不依据孤立 active 百分比削减。Complex 共享 F2I 移位候选本轮功能通过但完整面积/时序判负，生产不变，详见面积日志 7.158。

### 9.4 CModel 估算的匹配缺口

功能模型没有因这次 TILE_MAX 去冗余改变数值合同。但 `npu_engine_data_prepare_compute` 对 tiled MQR4 的 scale_per_group 仍用 `ceil(tile_columns/4)×16`，16 列估为 64 cycles；实际单 lane scale 为 128 cycles。其 FINAL 也按四列粒度估算，不能当成逐周期 RTL 模型。该 CModel 还分别处理内存服务，不能简单拿 compute estimate 与全 RTL 任务周期相减。后续必须用这些逐阶段实测校正单 lane issue/drain 与 group overlap，再评价完整模型性能；本轮没有通过人为缩短 CModel 周期来宣称 2.7 token/s。


## 10. 共享 MQR4 列流水与 profile 生命周期解耦（2026-10-07）

### 10.1 实施结构与数值合同

将逐列串行的 ACC_MUL_REQ/WAIT/ADD/COMMIT 替换为 `npu_matrix_mqr4_accum_pipeline`。保留一个共享 scale multiplier，仍为两个 32×24 limb；新增的 PIPELINED 选项将乘法有效、符号、错误标记按固定四拍传递，能够每拍接收，默认选项保持旧握手。控制器每两拍准备/发起一列，使用深度 2、宽 82 bit 的标准 `npu_sync_fifo` 保存 column、已对齐旧宽和、指数差与错误标记。乘法返回、产品移位、65-bit 加法、提交分段注册，不增加每列独立乘法器，也没有额外宽移位器。

对于组部分和 $P_{g,j}$、signed zero $z_{g,j}$ 和激活整数和 $S_g$，先计算 $P'_{g,j}=P_{g,j}-z_{g,j}S_g$；所有已接受的列在公共指数域按原合同宽累加。仍在 FINAL 执行一次 RNE/饱和并使用全 row 的动态 INT16 scale。既有 multiplier 低七位为零、指数差不超过 15、产品/对齐/加法溢出检查均保留。这里不引入逐 group 舍入、FP32 回退或新的量化策略。

最后一列的输入与 metadata 全部捕获后，`released_o` 允许下一组 profile 覆盖原 16-entry 参数表，当前组的已接受乘积同时退休。复用原表，避免再复制参数 bank；`group_q`、activation sum 和 Direct scratch 的生命周期仍分别推进。L1 profile 出错、Direct 出错及缩放末列出错时均排空已接受的访问/子任务。RED2 的移位操作数借用原 TILE_MAX 寄存器，下一 MEM_REQ 时退休，从而截断 state→column mux→80-bit shift→overflow 长路径；没有额外 REDUCE 周期。新子模块 173 行、主控制器 1,918 行。

### 10.2 实际阵列的长 K A/B

同一完整 Matrix engine、驻留 L1、16 输出列、固定 compact profile v3；每组 K=128。权重含非零 affine zero，检查全部宽域值、摘要尺度及最终 INT16 输出的独立整数结果。该模型没有 DDR 时序，不是完整模型/token 测速。

| K / groups | 原 ACCUM cycles | 列流水 ACCUM cycles | REDUCE cycles | FINAL cycles |
|---|---:|---:|---:|---:|
| 256 / 2 | 601 | 459 | 115 | 275 |
| 896 / 7 | 1,486 | 1,074 | 117 | 275 |
| 4,864 / 38 | 6,973 | 4,887 | 119 | 275 |

长 K 下 ACCUM 减少 **29.92%**；ACCUM+REDUCE+FINAL 为 **7,367→5,281 cycles（−28.32%）**。组间 Direct launch 稳态由 177 cycles 降至 122–123 cycles。物理计算窗口仍为 **2,432 cycles**，logical steps 608，active/available slots 都为 9,728：有效窗口利用率 100%，但占完整 ACCUM 仅 **49.76%**，ACCUM 实际 **15.92 MAC/cycle**，完整三阶段 **14.74 MAC/cycle**。这是调度/供给尚未达到裸 32 MAC/cycle 的直接证据，不能将窗口内 100% 写成全任务 PE 忙碌 100%。

单行同一 group 的权重流量 1,024 B，8 B/cycle、90% 下需要约 143 cycles。122–123 的阵列稳态组间隔已小于这个仅权重传输下界；但 REDUCE/FINAL、profile/activation、DMA 指令启动与全行屏障仍可能消耗余量。因此单行 decode 接下来应同时改善 FINAL/consumer 分块和 DMA 供给，不宜先砍半 PE。多行 prefill 的算术强度提高，仍要单独验证 compute roofline，不能据此判为纯内存瓶颈。

### 10.3 功能与供给压力测试

远端测试通过：列流水 4,097 组独立参考（含指数差、符号、溢出、reset），连续乘法 3,133 个有效/无效/符号 tag，旧默认乘法 1,013 例；完整 Matrix v2/v3/v4、尾列、dense shift、profile 回读均通过。严格 64-cycle Direct mock 的三次间隔为 **67/76/74**，context_overlap=35、scale_overlap=32；保持既有不超过 76-cycle 的门槛，没有改慢 child 来掩盖供给问题。额外覆盖“最后一列数值溢出、下一 profile 和 Direct 已在途”，检查所有 L1 request/response 配对且无残留 busy 后才 DONE。

可在远端仓库复现新增测试：

```bash
make -C rtl/engines matrix-mqr4-accum-pipeline matrix-mqr4-scale-stream \
  matrix-mqr4-group-pipeline matrix-mqr4-profile matrix-mqr4-exec \
  matrix-mqr4-long-group
```

`matrix-mqr4-long-group` 一次构建、运行 K=256/896/4864，报告物理窗口和完整阶段周期。远端未安装 Icarus，因此旧 `matrix-mqr4-scale` 的现有 Icarus target 不能运行；用 Verilator 执行同一旧 TB 通过，详见 `production_final.log`。该环境限制不等于算术测试失败。

### 10.4 面积、时序与选择

同源完整通用 Matrix/Vector OOC，Vivado 2024.2、XC7A200T：选中版本 **61,015→61,457 LUT（+442，+0.72%）**，FF 43,539→43,841，DSP 47，BRAM 53 RAMB36+17 RAMB18，LUTRAM 0。100 MHz setup +0.988→+0.978 ns，hold −0.011 ns/16 endpoints 不变。120 MHz 约束复核 setup −0.714→−0.724 ns、hold −0.046 ns/32 endpoints；两者都没有通过 120 MHz，亦非布局布线结果。本次是吞吐重构，不宣称面积压缩；与当前通用 Complex 60,441 LUT 合计 **121,898 LUT**，仍未满足 70,000 预算。

裸 issue/retire 候选有跨 state 的 shared-shift 长路径，100 MHz setup −0.212 ns，拒绝。将宽和暂存移入 parent、metadata 收窄到 18 bit 的候选虽省 121 LUT，但 setup 余量降为 +0.377 ns，未采用。将固定 128-element activation sum/zero 分别收窄到 15/4 bit 的组合候选为 61,431 LUT，setup +0.890 ns；只省 26 LUT，却退化 120 MHz 的 setup/hold endpoint 数，未纳入选中流水。独立串行宽度候选为 60,948 LUT，保持 +0.988 ns，但尚未作为生产路径；它只证明规范内的宽度收紧可省面积，不证明流水的最终最优实现。

完整源码快照/原始报告见 `.work/mqr4_scale_issue_pipeline_20261007/`、`.work/mqr4_scale_context_pipeline_20261007/`、`.work/mqr4_scale_psum_reuse_20261007/`、`.work/mqr4_bounded_correction_20261007/`。控制器功能日志为 `production_final.log`，物理计数日志为 `production_physical.log`。

### 10.5 剩余工作与模型边界

CModel 的数值合同未变，但其粗粒度 MQR4 compute estimate 尚未表达这个两拍列 issue、固定四拍 multiplier、profile 提前释放和真实 child 启动/drain，不能只调小 scale 常数后报告 token/s。下一步应建立逐阶段、同形状 RTL→CModel 对照，再接入完整 LLM 与 DDR 时序，检查精度/语义、真实字节和完整 UART 输出时间。

既有编译器 Direct 权重分窗和逐元素 consumer 分块已提供通用并行入口（第 7/8 节），MQR4 的 row scale 归约屏障仍保留。DMA 当前单 descriptor/单任务语义也未改变，独立读写全双工仍是未完成项。当前优先处理量化 FINAL 供给、PE context RAM 周边逻辑与 Complex 通用面积；是否减少 PE/lane，必须由相同精度的完整 DDR-timing A/B 决定。


## 11. 利用率必须按物理 PE slots 计算（2026-10-07）

一个逻辑 step 经四个 phase 执行，`active_step_cycles` 实为逻辑 issue 数。四 PE 峰值的物理槽口径是：

$$
U_{window}=\frac{active\_pe\_slots}{available\_pe\_slots},\qquad
U_{task}=\frac{active\_pe\_slots}{4T_{task}},\qquad
available\_pe\_slots=4T_{window}.
$$

两个比例都计入尾部形状导致的空间空槽，必须同时报告 raw slots、窗口和任务周期。旧 Direct TB 中 `logical_steps/window` 的满窗口 25% 已纠正；并不是新 RTL 将利用率突然提高四倍。M=16/N=16/K=1024 的 INT8 Direct，原有实测 task=16401/window=16384/slots=65536，实际窗口 100%、完整任务 99.896%。M=1/N=13/K=65 的 native W4A8，task=98/window=38/active=117/available=152，窗口只有 76.97%，完整任务 29.85%；除了供给/drain，也有尾列的空间空槽。上述测试并未模拟 DDR，不能据此估算完整对话 token/s。

远端生产复现：

```bash
make -C rtl/engines matrix-array-context matrix-direct-array-verilator
make -C rtl/engines matrix-direct-array-verilator DIRECT_ARRAY_PLUSARGS=+panel_gaps
```

保留了独立输出与槽计数断言，修改仅修正观察口径。这是判断“减少 PE 是否可被窗口重叠隐藏”的前提：满窗口的长 prefill 有明确计算压力；单行小尾块低利用率须拆开空间填充、供给空窗和 FINAL/Complex 依赖，不能仅从逻辑 issue 计数判断计算资源过剩。


## 12. 结果缓存压缩保持吞吐与完整累加精度（2026-10-07）

四物理 PE 的累加结果仍为 signed 48 bit，vector 微操作直接使用该原值。Direct 缓存的两类消费者仅需要 raw low-32 或 SAT32，因而可用下式保存其足够信息：

$$
f_+(v)=\neg v_{47}\land\bigvee_{k=31}^{47}v_k,\quad
f_-(v)=v_{47}\land\neg\bigwedge_{k=31}^{47}v_k,
\quad E(v)=\{f_+(v),f_-(v),v_{31:0}\}.
$$

普通输出由标志选择 INT32_MAX/INT32_MIN 或 raw word；MQR4 始终读取 raw word。这是私有缓存编码，不改变 ISA、量化 profile、PE 或 CModel 数值合同。固定槽写入避免多个动态索引形成全缓存选择；拓扑仍支持 4×4/2×8/1×16，未插入流水气泡。

同源完整通用 OOC（综合前约束 120 MHz）为 61,652→54,063 LUT，FF 43,828→40,213，DSP/BRAM 不变。生产远端 Direct 默认、panel_gaps、saturate_int16 与完整 MQR4 回归通过；19 个扩展 Direct case 覆盖正负溢出、seed、INT16 饱和和未饱和部分和，A/B 周期均相同。100 MHz setup +0.662 ns，120 MHz −1.040 ns，原 hold 违例未解决；面积收益不等于完整 FPGA 时序/性能验收。

后续重构首先截断 MQR4 shared-shift 的高扇出状态控制路径，再评估 Complex 面积与分块 consumer 重叠。仅权重的带宽下界与真实 MQR4 group 间隔已接近，不能通过削减 PE 然后缩短 CModel 常数掩盖瓶颈；完整 DDR-timing 模型仍须分别报告有效字节、总线忙拍、等待原因和 UART 文本时间。


## 13. FINAL 整块预取与输出槽调度（2026-10-08）

将 FINAL 的「读本列 shift/宽值→乘法/RNE→再读下列」改为「一次预取本 tile 的 shift/宽值→连续归一化→写回」。复用已有 `wide_q/common_shift_q`，支持 v2 legacy、v3 compact、v4 多行、尾列、dense shift，数值合同不变。接受请求后即使遇到 L1 错误也先排空全部在途响应，才发布 DONE。

驻留 L1、同一真实四 PE Matrix engine 的对照：

| 工作负载 | 原 FINAL | 整块预取 FINAL | 完整三阶段 |
|---|---:|---:|---:|
| compact 16 列 | 275 | 233 | 依 K 决定 |
| legacy 16 列 | 307 | 265 | 依 K 决定 |
| compact v4 两行×16 列 | 546 | 462 | 依 K 决定 |
| K=4,864、38 group、16 列 | 275 | 233 | 5,281→5,239（−0.795%） |

最后一项 ACCUM=4,887、REDUCE=119 保持，物理 PE window=2,432、slots=9,728 保持；完整三阶段为 **14.85 MAC/cycle**。只计一次 W4 权重流量 38×1,024 B，在 DDR 8 B/cycle、目标 90% 下的传输下界为 5,405 cycles。计算与供给已接近平衡，但这不包含 profile/KV/其它 DMA 或调度开销；仍不能证明完整 decode 为纯 DDR 瓶颈或达到 token/s 目标。若 PE 减半，单计算 window 就变成 4,864 cycles，原 ACCUM 其它 2,455 cycles 若不被掩蔽，则完整路径约 7,671 cycles，已经超过仅权重的传输下界。该保守估算不是两 PE RTL 实测，不据此直接削减 PE。多行 prefill 更受算术量限制，须单独验收。

编译器改为以真实存储生命周期决定 FINAL/DMA 等待：不重叠的连续输出无需等待上一块 store；两输出槽在 t≥2 时只等待 store(t−2)；相同或重叠槽保留串行。FINAL(t) 始终等待 FINAL(t−1)，全行 REDUCE 屏障保持。DMA store 加前一 store 的依赖，使末尾完成也覆盖此前所有输出。只有一个 Complex widening/MAC scratch bank 时仍等待上块消费者；两 bank 的 epilogue 保持现有 Matrix/Complex/DMA 独立 last-reader 链。行级动态 scale、Norm、Softmax 等全局归约不能因为希望并行就擅自取消屏障。

新增图回归覆盖连续/双槽/单槽/地址部分重叠、两 event 上限、Matrix row-state 顺序、末尾 store 收敛及 Complex scratch 生命周期。31 项远端编译器测试通过；只含本轮改动的 HEAD 隔离模块也通过 4 项新回归。实际 DDR 模型下的窗口重叠和完整 token 改善尚待 A/B；依赖放宽本身不构成完整对话性能达标。

RTL 复现：`make -C rtl/engines matrix-mqr4-final-stream`。该回归使用六周期 L1、最多 16 在途请求，确定性周期 ready 停顿、首次/中间/最后 wide beat 错误注入，验证正确输出、fault 地址和 DONE 前完全排空；最大观测 7 个在途请求，完整 tile 的 shift/wide 读取为 2/16。另有 profile-stream、64-cycle Direct mock group-pipeline、长 K=256/896/4864 独立整数参考。通用 OOC 53,971 LUT，100 MHz setup +1.033 ns，120 MHz −0.669 ns，hold 未修复。测试和报告都在远端执行。


### 13.1 用真实 child 计时分离核心空窗

生产源码的长 K 回归增加 task acceptance→completion 计时和 panel 读握手计数。K=256/896/4864 均得到每个 Direct child **121 cycles、64-cycle PE window、16 个 panel read**；group 间隔仍为 122–123 cycles。K4864 的 38 child 合计 4,598 cycles，其中计算窗口 2,432、窗口之外 **2,166 cycles（47.11%）**。ACCUM 总计 4,887 cycles，说明该轮 II=2 scale 流水已经掩蔽在大部分 child 时间内；不能继续把当前主要空窗归咎于“每列串行 multiplier”。

这里的 panel 接口是一拍返回完整逻辑 panel 的测试模型，**不是 DDR 字节计数**；16 次 panel read 不能乘以接口 payload 宽度冒充真实 DDR 流量。非计算窗口尚未按取数、验证、输出/drain 分解，不应把全部 57 cycles 都称为 L1 仲裁阻塞。下一轮通用结构重点是保持分组 MAC 连续运行、由标签/FIFO 将 group partial/scale 处理与 child 启动和结果发布解耦；必须保留完整 group reduction、异常排空、兼容消费者与实际 DDR/L1 地址生命周期。先消除短命令重启/供给空窗，再由同精度多行 prefill 和完整 decode A/B 决定削减 PE；当前测量不支持先砍半并宣称不损失性能。

日志：远端 `.work/mqr4_final_prefetch_20261007/production.long.log`。计时 hook 在通用 Matrix TB 中，复现命令仍为 `make -C rtl/engines matrix-mqr4-long-group`。


### 13.2 生产目录综合复现

源码校正后，远端 `soc/vivado/run_matrix_vector_ooc_xc7a200t.tcl` 在真实生产目录完成通用配置（Scalar=1、Vector=1、W4A8-only=0），结果与冻结候选逐项一致：**53,971 LUT、39,713 FF、47 DSP、53 RAMB36+17 RAMB18、LUTRAM=0、120 MHz WNS −0.669 ns/TNS −28.338 ns/108 endpoints、WHS −0.046 ns/32 endpoints**。本机/远端 31 个输入 RTL 的 post-run SHA-256 相同。报告在 `.work/mqr4_final_prefetch_20261007/production_ooc/`；自动 source/config manifest 是 OOC 脚本本轮新增的后续运行功能，本次运行的哈希另存 `postrun_source_sha256.json`。

未使用旧 16-lane controller 的 57,366 LUT 报告推算收益，未改变 CPU/SoC 配置。生产 Direct 带 panel_gaps 及 K256/896/4864 Matrix 数值/计时回归通过；完整 DDR 对话的 token/s、Matrix/Complex overlap、DDR 利用率仍须用同版本完整模型重新测量，当前报告不构成这些验收。


## 14. 分离 L1 供给空窗与必要计算 drain（2026-10-08）

远端 `matrix-mqr4-supply-profile` 对同一真实 Matrix 和独立整数 oracle，仅改变 TB 的 L1 服务合同：默认 single-beat 每次只有一个请求；对照允许 16 在途、固定两拍响应、每拍接收，面板路径、数据及算术不变。两种模型都不是 DDR 时序模型，不能用这个对照宣称生产 DMA 或 token 性能已提高。

| M=1/K=4,864/N=16 | 单请求 L1 | 流水 L1 对照 |
|---|---:|---:|
| 每个 Direct child 总周期 | 121 | 101 |
| A-cache fill 状态 | 32 | 18 |
| COMPUTE 状态 | 55 | 55 |
| COMPUTE_DRAIN 状态 | 12 | 12 |
| 输出 store / wait 状态 | 15 / 1 | 8 / 2 |
| scalar L1 ready 停顿/child | 22 | 0 |
| 面板 ready 停顿/child | 0 | 0 |
| 实际 PE window/child | 64 | 64 |
| ACCUM / REDUCE / FINAL | 4,887 / 119 / 233 | 4,079 / 127 / 223 |
| 完整三阶段 | 5,239 | 4,429 |
| 38 child 的 PE window / task 周期 | 2,432 / 4,598 | 2,432 / 3,838 |

状态时长包含物理计算阶段的交叠：55 拍 COMPUTE 加 12 拍 drain 中仍有尾部乘积执行，所以不能把 12 拍全视为无效控制。供给模型改变使完整三阶段减少 15.46%，但生产 RTL 未获得这项收益。它明确支持优化真实 L1 接收/退休和 A 填充、结果输出的重叠；不支持优先削减乘法器。

新私有状态组织已落地：通用 PE 将 48-bit seed 合入原 64-bit context，去除重复保存和四读端加法。数学上旧输出为 `(seed + sum(delta)) mod 2^48`，新输出为 `((sign_extend(seed)+sum(delta)) mod 2^64) mod 2^48`，两者严格相同。Matrix/Vector 52,087 LUT、37.5 BRAM tile；不变的 32 MAC/cycle W4A8 峰值和完整数值/周期对照说明它是无吞吐损失的面积优化，尚不是完整模型速率优化。

### 14.1 后续流水线的明确边界

1. 优先审查 MQR4 的内部结果路由：当前父模块已捕获 registered Direct partial，仍可能存在没有消费者的 L1 scratch 写回。只可取消私有 workspace 的重复存储；独立 Direct 指令及 compatibility scratch reader 的输出合同必须保留。
2. 使 A-cache fill 与 B-panel/PE 的 producer-consumer 路径并行：B 请求必须同时获得已写入 A root 和入口 credit，不可只用请求距离猜测容量；错误时须停止发新请求、排空已接受的响应和乘积。
3. 完整 K 归约并确定 scale 后，依原图 read/write spans 与 last-reader 事件，形成 LOAD(t+1)、Matrix(t)、Complex(t−1)、STORE(t−2)。保持跨块输出 scale/Norm/Softmax 的全行屏障，不能把独立 Linear 误当成无依赖全 block。
4. 核查真实 DMA 的独立读写任务能力。当前 DMA 仍为共享 task resource；MIF 读写可同时在途不等于独立 LOAD/STORE 已全双工，预算不得先打开这一假设。

仅权重的 DDR 90% 下界约 5,405 cycles，已经高于流水 L1 对照的 4,429；单行 decode 的裸算力足够，但真实供给、重复流量及依赖空窗仍需完整 DDR A/B。M>1 prefill 重用权重后算术强度增加，可能直接成为 compute-bound，此时较低 DDR duty cycle 可以是正确结果，不应为了数字 90% 强行重复读权重。两 PE 的 MAC 下界就需 4,864 拍，还未加入控制和量化，因此本轮没有减半 PE。

日志 `.work/pe_seed_fold_20261008/production.supply.log`；硬件面积回归 `.work/pe_seed_fold_20261008/`。新增 phase/backpressure 观测不改变 DUT 或旧默认数值测试。


### 14.2 Complex 缩减资源之前的供给门槛

当前通用 Complex 在综合前 120 MHz 约束下为 60,975 LUT；原 60,441 是旧约束/源文件口径，不能当成新结构收益。shared-FMA 前端约 5,332 LUT，两个 mixed FMA 约 4,899/4,904 LUT，两路 online FP32-only FMA 约 1,203/1,202 LUT；去掉后两者的理论面积上限仅约 2,405 LUT，并不足以解决整个计算单元预算，还必须重排 online softmax/PV 的 issue/tag/退休。

64-bit L1 一拍最多承载两 FP32 或四 FP16 元素，三输入 FMA 若没有驻留/广播，实际操作供给还要除以源操作数数量。应按各指令的 operand reuse、读写总 beat、归约 latency、在途 tag 和有效 MAC/FMA 流水计数评价 lane 数，不能只由接口宽度认定所有指令可无损减半。每元素 SiLU/RoPE 等可在合法 tile 完成后消费；row 范围统计仍须等完整统计。当前没有完成少 lane Complex 的完整 DDR 对照，本轮不减少它的通用运算能力。


## 15. 私有部分和直通与流水控制候选（2026-10-08）

MQR4 的 `DIRECT_RESULT_BYPASS=1` 已使用注册的 16×32-bit Direct 结果。现有子任务仍将相同结果经 compact-C 写入 L1 scratch，每个 group 八个 64-bit beat；父模块在 bypass 配置下没有读取这些 beat。实验候选使用内部 `result_only_i`，在任务接收时锁存，仅由 Matrix 的 MQR4 路径置位。它在数据通路完成 output preparation 后发布 DONE，保留独立 Direct 的正常 C 存储、完整乘积退休、状态与异常排空。未改变外部 ISA、W4 code/zp、量化参数或模型专用分支。

同一 single-beat L1/真实四 PE engine、独立整数 oracle，K=4,864/N=16 的 38 个 group（最终合入的列索引拆分版本保持以下周期）：

| 指标 | 生产 seed-fold 基线 | 私有结果直通候选 |
|---|---:|---:|
| 每 child | 121 | 105 |
| PE window / child | 64 | 64 |
| ACCUM | 4,887 | 4,279 |
| REDUCE / FINAL | 119 / 233 | 119 / 233 |
| 完整三阶段 | 5,239 | **4,631（−11.61%）** |
| child scratch writes | 38×8 beat | **0** |
| group 间隔 | 122–123 | 106–107 |
| 物理 PE window / 有效槽 | 2,432 / 9,728 | 2,432 / 9,728 |

消除的是 **2,432 B 的 L1 内部重复写回**，不是 DDR 读写量下降；panel 读次数及数值保持。完整 Direct（gaps、INT16 饱和）、MQR4 v2/v3/v4/尾列/dense shift、长 K256/896/4864 均通过。额外断言要求 bypass 子任务无 L1 写请求，成功 DONE 前无在途乘积；FINAL 首/中/尾响应故障、ready 停顿、profile stream 与 group pipeline 的回归通过。原始候选与日志在 `.work/mqr4_private_result_20261008/`。

**面积和时序门禁不能省略。** 裸直通候选为 52,436 LUT，较生产 52,087 增加 349；120 MHz setup 从 −0.669 变为 −1.264 ns，100 MHz 为 +0.438 ns。因此尚不将该裸候选合入。独立注册共享缩放控制权的候选为 52,922 LUT、120 MHz −0.807 ns、100 MHz +0.895 ns，仍未通过面积/时序门禁；仅有驻留 L1 周期收益不能替代 FPGA 可部署要求。随后将 ACCUM 列选择与 FINAL/summary 列选择拆开，保留注册的共享算术控制权：最终候选为 **53,112 LUT、39,529 FF、47 DSP、37.5 BRAM tile、LUTRAM=0**，120 MHz setup −0.384 ns/TNS −12.737 ns，100 MHz setup +1.318 ns；hold 仍为 120 MHz −0.046 ns/32 endpoints、100 MHz −0.011 ns/16 endpoints。它比 seed-fold 版回增 1,025 LUT，但同时减少核心周期并改善 setup WNS/TNS，低于本轮初始 53,971 LUT；因此作为吞吐/面积折中合入，不能称为单独的面积下降，也不能称 120 MHz 已通过。31 个生产源文件与综合 manifest 的 SHA-256 全部一致，复核表在 `phase_ooc/production_source_match.json`。

远端生产源码另执行编译器/驱动/CModel 两项功能回归：`test_next_weight_prefetch_overlaps_matrix_execution` 数值通过，DMA/Matrix 重叠 542 cycles；`test_direct_matrix_panel_streams_into_complex` 数值通过，Matrix/Complex 重叠 98 cycles。日志 `compiler.overlap.log`。这是已有分块编译器在当前工作区的功能复核，没有新增 PE，也不是新旧性能 A/B 或完整 DDR 对话 token/s。它证明合法的 consumer 可以在下一 producer 执行时开始；不能推导 Norm/Softmax 或动态整行 scale 已取消屏障。

四 PE 的 W4A8 峰值为 32 MAC/cycle，而 DDR 一次流入 W4 权重、8 B/cycle 且 90% 有效时只能供给约 14.4 MAC/cycle。单行 decode 不可能同时保持 32 MAC/cycle 的整任务满负荷、零重复读取和这一外存供给上限；须分别报告活动计算窗口占用、完整任务占用和总线有效字节。候选的 77,824/4,631≈16.80 MAC/cycle 已高于仅权重的供给速率，后续应将预取/输出流水与控制开销一并实测，而不是继续增 PE。多行 prefill 因权重复用增加算术强度，必须独立判断，不可按 decode 结果直接减半 PE。

### 15.1 通用面积重构优先级

同源生产通用 OOC 的层级面积进一步约束了“先削减 PE”的判断：Matrix/Vector 52,087 LUT 中，Direct controller 含 requant 为 14,021（其中传统 requant 7,463），Direct datapath 18,955（其中阵列 14,796），MQR4 控制与流水共 9,037，legacy scalar 4,562，Vector 2,929。这些是父子包含关系，不能直接相加。rebuilt 层级中 4×8 基础乘法器实例归属约 5–11 LUT，但共享/融合逻辑可能归到父级或 context bank，不能视为独立乘法器 OOC 成本或据此预测删除收益。当前 PE 周边 context RAM 的读写/累加与输出组织需整体重构和同源实测。

Complex 通用 OOC 60,975 LUT 中，slow controller 17,214、slow datapath 2,597、mixed FMA stream 5,332、dynamic A8 stream 3,337、online Softmax/PV 2,523；两 mixed FMA 4,899/4,904，两 online FP32-only FMA 1,203/1,202。面积包含小型 tag/response FIFO 和统计 bank，未出现大型 LUTRAM；466 个 distributed RAM LUT 不应被误称为大容量 L1 映射失败。

据此后续结构应优先缩减控制译码、重复状态/输出缓存与不必要的结果搬运；在标准 FIFO/同步 RAM 中保存数据，以小的 issue/tag/retire 控制驱动共享算术流水。通用 scalar 或 slow fallback 虽占面积，但删除会丢失仍受支持的指令/输入布局，不能作为保持通用性的收益。只有实际 issue/退休和 L1 流量证明算术 lane 长期供给不足，且多行 prefill、归约和错误排空回归保持，才降低其数量。


### 15.2 真实 L1BUF 复核与旧测试修正

`make -C rtl direct-l1-test` 的旧默认用例仍发送已删除的 W4A4，当前硬件返回 BAD_DESC 正确；不是本轮 result-only 改动造成的算术失败。测试改为原生 W4A8：每 A root 八个 INT8、每 B group 八 K×十六列的 64 B nibble 面板，K511 最后一个 K 填零；点积 oracle 逐元素独立计算。取消旧八 PE 的逻辑 issue/窗口比例，以四物理 PE 的 MAC/slot 下界评价。计时改为 task acceptance→DONE，不再把测试 BFM 读取/验证输出的 32 cycles 算入执行耗时。

远端默认和四拍尾部响应延迟均通过：**command=343 cycles、64 个 A read、64 个 B-only panel、64 logical issue、256 physical-window cycles、1,024 有效 PE slot，窗口100%、完整任务74.6%**。延迟回归新增断言确认四拍停顿确实注入；它被缓冲掩蔽，不增加执行周期。独立 compact-C 的 INT8/K1/C seed 延续回归为 **57 cycles、八 C read、一 panel、一 logical issue**，全部输出符合 oracle。这里没有 DDR 或其它引擎竞争，也未运行完整模型，不能把窗口100%推广为系统95%。

这次实测把后续优先级进一步收敛到填充/启动/输出与其它 tile 的重叠，而非提高裸 PE 数量。最终日志 `.work/mqr4_private_result_20261008/production.direct_l1_w4a8.log`；首次旧 W4A4 的失败保存在 `production.direct_l1.log`，不隐藏失败记录。

通用模式补充验收：MQR4 engine/long-group 测试默认改为 `W4A8_ONLY=0`、启用 MQR1，保留参数可单独复核精简 profile。生产通用路径的 FINAL 停顿/故障、v2/v3/v4/尾列与 K256/896/4864 均通过；冻结的 seed-fold 通用基线和候选对照分别为 4,887/119/233 与 4,279/119/233 周期，完整 5,239→4,631，独立整数 oracle 一致。这排除了只在 W4A8 精简参数下取得周期收益的误判；日志 `baseline_generic_long.log` 与 `production.generic.log`。


## 16. 算力与 DDR 的匹配边界及本轮重构方向

令一个 tile 执行 $C$ 次 MAC、从 DDR 实际读取/写回共 $D$ 字节，峰值为 $P$ MAC/cycle，总线宽度 $B$ B/cycle、有效比例 $u$。资源下界为

$$T_{compute}\ge\lceil C/P\rceil,\quad T_{memory}\ge\lceil D/(Bu)\rceil,\quad T\ge\max(T_{compute},T_{memory}).$$

这个 max 只有依赖允许流水且工作充分重叠才可能逼近。当前硬件没有证明独立 DMA LOAD/STORE 都可并行 dispatch；不能仅凭 AXI R/W 独立就使用完全双工下界。实际 $D$ 必须包括 profile、指令、重复读取、KV、输出，不能只统计 W4 code。

按 8 B/cycle、90%、每 token 每权重一次读取的理想 W4 decode，权重供给上限 14.4 MAC/cycle；若每 group-128/output 额外读取 8 B scale/profile，降到 $7.2/(0.5+8/128)=12.8$ MAC/cycle（8 B 为分析假设，实际 profile 格式须从包流量取值）。

| 物理配置 | W4A8 峰值 | 仅 W4 decode 供给/算力 | 判断 |
| --- | ---: | ---: | --- |
| 当前四 PE | 32 MAC/cycle | 45% | 裸算力有余量，优化输入/控制/末端/跨引擎重叠优先 |
| 假设两 PE | 16 MAC/cycle | 90% | 仅有10%峰值余量，不能覆盖已测控制和量化开销，不直接合入 |

M 行 prefill 在 DDR 权重只读一次时，理想算术强度从 2 MAC/B 提升到 $2M$，而 peak 不变。四 PE 的纯权重边界在 $M>32/14.4\approx2.22$ 后可能成为计算瓶颈；该近似未计 A/C/KV 等流量。不能用 decode 的低 DDR duty cycle 证明所有场景可削减 PE，也不能要求权重复用后 compute-bound prefill 仍90%读总线。验收分别报告计算活动窗口95%、完整 token DDR有效利用率和实际字节，不能把三者混为一个指标。

历史 1.54B-cycle SoC 快照（未完成 token）DDR有效读利用率47.8%，活跃窗口约94.3%；Matrix compute window10.6%、窗口槽100%，Complex active22.6%、Matrix/Complex overlap仅1.19%。它表明大量时间没有外存请求，支持审查依赖、启动和串行算子，但不足以认定 DDR 为唯一瓶颈或换算实际token/s。

### 16.1 分块解除的依赖与不可解除的屏障

保持 tile 的唯一 owner 和 last-reader 事件，目标窗口为预取(t+1)、Matrix(t)、Complex(t−1)、写回(t−2)。逐元素激活、逐输出列静态缩放可立即消费已完成 tile；完整 K/group 未合并之前不能送最终激活。全行 absmax/RMS/Softmax 的统计则必须完整，之后才允许 apply 分片并与其它无关 tile 并行；为增加 overlap 不能提前使用尚未确定的 scale。

```mermaid
flowchart LR
  L0["LOAD tile t"] --> M0["Matrix tile t"]
  M0 --> C0["Complex apply tile t"]
  C0 --> S0["STORE tile t"]
  L1["LOAD tile t+1"] --> M1["Matrix tile t+1"]
  M1 --> C1["Complex apply tile t+1"]
  S0 -. "只有复用同一 L1 slot 时才等待 last reader" .-> L1
```

实线表示真数据依赖，不增加全局 engine fence；不同 tile 的 Complex/Matrix 可重叠，虚线只在地址 alias 时生效。当前通用编译器 span-dependency/admission 和已验收的短 CModel 流水具备这类能力，但静态 Q25FUL2 模型图仍需独立对照，不能把通用微基准直接当作全模型收益。

### 16.2 Complex 的共享算术和状态向量流水

候选取消 Online PV 独立 FMA2/3，让四逻辑请求通过两 pair 复用 mixed FMA0/1；保持普通两 FP32/八 FP16 并行能力。更关键的是 UPDATE 旧 numerator 的 max correction、FINAL 的 reciprocal multiply 不再每 lane 与 scalar ALU往返，而先装入已有四 bank PV RAM，沿同一 issue/tag/retire 向量通路写回已有 lane-num RAM。没有增加 PE、opcode、外部布局或大型 LUTRAM。

原生产故障已单独修复并提交 `e5b285c`；共享候选先后暴露并修复 PV RAM 在发射停顿时跳列，当前全64-lane、正负/零、INIT/UPDATE/FINAL回归通过。两物理候选 INT16 UPDATE 2,743→1,484，FINAL 1,946→655 周期，是单任务/单请求 L1的结果；不是 DDR 或完整 token 测量。变化 max 的解析 oracle 已通过；最终共享+状态流水+物理beat缓存修复通用OOC为58,583 LUT、120MHz setup+0.062ns，hold−0.052ns仍未解决。22源生产hash与最终报告一致。完整证据/负例见 [Complex通用算术复用与面积收敛实验](Complex通用算术复用与面积收敛实验.md)。


### 16.3 编译器准入修订的实际范围

通用调度器已依次合入 `b9e60e6` / `e41039f`：原子分片组→刚就绪的跨引擎计算consumer→最早使用的未来prefetch；一次投机DMA后，若有独立计算就让它先进入有限Task Table，防止远期load链占满窗口。跨度RAW/WAR/WAW与真实producer依赖不变，不把临时准入顺序当成任务已执行完成。远端81项（编译74、数值流水6、有限窗口1）通过，提交源码独立7项也通过。新的2-entry窗口回归证明8个未来load组成的链不会将独立Matrix留在窗外，且图仍完整拓扑有序。

完整LLM还有部署图上的限制：`direct_gemm_plans` 目前主要优化外部input→外部output（至多两个layout-invariant后处理）的分块链；它不能自动把任意Transformer中间值拓扑改成全block流水。Q25FUL2原生静态图也不直接由此通用准入函数生成。必须在其导出器中保留对应tile生命周期、prefix统计事件和消费者跨度后，做同包/相同DDR的完整token A/B；不能把通用CModel的98/162/542/528重叠窗口当作新LLM端到端收益。


prefill应另建成本口径：当前原生可复用position程序按token写KV时，每个prefill token仍会扫描模型权重；即使每次scan不重复，一个30-token前缀也不是“全部prefill权重只读一次”。在固定prefix KV以外，合理的高性能方向是分批多row prefill与跨row权重复用；它需要每row A8/输出scale、因果attention统计和MQR4宽累加的完整软件/RTL合同，不是单独调高DMA预取深度。当前没有证明该全模型批处理已实现，因此保留四Matrix PE来避免后续权重复用后算力变成短板。


### 16.4 长切片揭示的性能取舍与下一轮验收

128-score全engine INIT→UPDATE→FINAL，四FMA修复基线162,614cycles、两FMA共享向量状态流水168,734（+3.76%）；两者全64-lane oracle通过。尽管FINAL快66.34%，长切片仍被逐score读取/EXP/PV组织限制；共享面积下降3.92%，但不得宣称端到端吞吐无损。完整实验及失败证据见Complex实验文档。

下一轮实际性能验收应对同一量化包逐tile统计LOAD/STORE有效字节、重复weight/profile/KV读取、producer完成至consumer issue间隙、scalar EXP占用、FMA发射/在途/退休、L1 bank冲突以及同周期Matrix/Complex活跃交集。优先将score预取、EXP与前一score PV流水，并在原生静态图传递tile完成事件，保持全行归约屏障与RAM owner；只有完整DDR轨迹仍显示算术单元连续满载且数据排队，才增加lane。若删lane后造成待消费数据积压或长prefill算术瓶颈，不能用短decode供给上限为其辩护。当前未获得此新全模型轨迹，因此不声称全系统瓶颈已被唯一定位或目标token/s已达成。
