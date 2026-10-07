# NPU 计算与访存平衡及分块重叠设计

更新时间：2026-10-07。当前优先目标是 Matrix + Complex 不超过 70,000 LUT；性能验收仍需使用正确的完整对话、DDR 时序模拟和 UART 完整文字输出时间。本文的速率预算与调度模型不能代替 SoC 实测。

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
