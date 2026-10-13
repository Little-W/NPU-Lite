# MQR4 硬件落地缺口与分片执行审查

**审查日期：2026-09-12**  
**范围：** Qwen2.5 W4A8 `MQR4_GEMM` v2 的 RTL、CModel、指令前端及 LM-head 分片执行。本文只依据当前代码和已运行的单元测试；没有把 CModel 单体计算或 MQR4 算术原语通过等同于 SoC 可执行。

## 结论

MQR4 目前处于**指令编号、v2 描述符检查和宽定点归约原语已具备，但没有接入 Matrix 执行控制器**的状态。`PREP → ACCUM → REDUCE → FINAL` 四阶段均还不能作为一个 Matrix task 在 RTL 中运行。现有 Qwen SoC 数字首 token 基线属于旧 MQR3 路径，不能作为 MQR4/v20 的正确性或性能证据。

因此，MQR4 产物当前不能在 SoC 上完成一次端到端执行，更不能据此宣称 2.1 token/s。下一项工作应是补齐 Matrix 内的四阶段状态机和 DMA 分片编排，而不是继续调整 64/128 bit 算术原语。

## 已验证的基础能力

| 项目 | 代码证据 | 验证范围 | 结论 |
| --- | --- | --- | --- |
| 外部 opcode 48 | `rtl/npu_rtl_pkg.sv`：`6'd48 → NPU_OPCODE_MQR4_GEMM (8'h47)` | inline scheduler smoke | opcode 可被识别为 Matrix；128-bit inline 描述符显式拒绝，符合 descriptor-only 约束。 |
| v2 描述符边界检查 | `rtl/engines/matrix/group_requant/descriptor/npu_matrix_group_requant_desc_decode.sv` | `make -C rtl/engines matrix-mqr4-desc` | 检查 phase、tile 不超过 16 列、64 B state、32 B summary 和 Matrix 边界全 L1。 |
| 宽域摘要归约和最终 RNE | 历史 `summary_reduce` 原语与 `npu_matrix_mqr4_final_rne` | 历史 `make -C rtl/engines matrix-mqr4-wide` | 独立 reducer 没有生产实例，已按孤儿模块清理要求删除；`final_rne` 保留。 |
| 单体 CModel golden | `cmodel/src/npu_matrix.c:npu_matrix_mqr4_wide_dynamic_execute`、`cmodel/tests/test_matrix_mqr4.c` | CModel API fixture | 模拟了 FP32 source 的 absmax、A8 量化、W4 group 累加、128 bit 宽累加和一次 RNE；它不是 RTL task 时序模型。 |

上述 RTL make 命令是此前针对 decoder 和独立 reduce/final 原语的局部检查，没有编译 `npu_matrix_engine` 或 SoC。独立 summary reducer 后续已因无生产实例删除；Matrix 功能验证应使用当前的 `make -C rtl/engines matrix`。

## 四阶段实际可执行性

| 阶段 | 数值合同 | 已有部分 | 当前阻塞 | 必须补齐的控制功能 |
| --- | --- | --- | --- | --- |
| PREP | 对完整 token row 求 clip 后 absmax，得到一次 `activation_scale`；生成 A8 与每列/group 的 common shift，并累积全 N `row_shift` | v2 descriptor 字段、CModel 的 `fmax/fabs/nearbyint` 参考实现 | Matrix RTL 没有接收 0x47 的 controller；没有 FP32 扫描、clip、RNE A8、FP64 scale state | `PATH_MQR4` 的 task 接收；全 K 扫描/量化流水；64 B state 的 `activation_scale`、`prepared_tiles`、`global_row_shift` 读写；tile 顺序和 first/last 检查。 |
| ACCUM | 复用 8 PE 计算 W4×A8 group partial，按 common exponent 对齐到 signed 128-bit raw，写 tile raw 和 max summary | Direct array 的 W4A8 PE/面板读写；宽累加算术原语 | Direct controller 只接受 `NPU_MATRIX_DIRECT_GEMM`；没有 MQR4 profile/zero point/scale reader、Q31 multiplier/shift、128-bit scratch writer或 phase loop | MQR4 controller 把 0x47 路由至现有 array；按 N=16 tile、K=128 group 驱动 PE；从 staged profile 生成/读取 multiplier；写 common shift、raw 和 32 B summary。 |
| REDUCE | 仅由 NPU 归约所有 tile summary，得到全 row `global_max128`、`output_shift`、`output_scale` | controller 有 RED 状态与内部归约寄存器 | 独立 summary reducer 无生产实例，现已删除；全 row summary L1 扫描、state 更新和 done/event 协议仍未闭环 | Matrix phase controller 顺序读 summary，完成全 row reduce 后写 64 B state。禁止 CPU 参与数值归约。 |
| FINAL | 读 raw + shift，以全 row exponent 和 output scale 对齐，一次 nearest-even rounding、饱和，写 INT16 | `npu_matrix_mqr4_final_rne` | 原语未接 Matrix 输出写通路；无 wide/shift 读通路、tile 进度和 output writer | Matrix phase controller 对每个 tile 流式读取 scratch，驱动 FINAL 并写 INT16；维护 `finalized_tiles`。 |

### 路由证据

`npu_matrix_direct_array_controller.sv:258` 将输入资格限定为：

```systemverilog
wire incoming_direct_opcode = opcode_i == NPU_MATRIX_DIRECT_GEMM;
```

并在第 501 行只以该信号驱动 `task_supported_o`。`npu_matrix_direct_array_engine.sv` 只是将该控制器的 `task_supported_o` 传为 candidate；`npu_matrix_engine.sv` 当前只在 Scalar 与现有 Outer/Direct path 间选择。虽然 `npu_matrix_mqr4_controller` 定义了 RED/FINAL 状态，但它没有形成从 opcode 0x47 到 MQR4 子引擎的完整执行通路；独立 reducer 已因没有生产实例而删除。因此 opcode 0x47 当前不会启动完整 MQR4 运算。

## L1 和 DDR：LM-head 不能作为单个驻留任务

以 Qwen2.5 LM-head 的 `K=896`、`N=151936`、W4 group-128 和 8 PE 为例：

| 项目 | 计算 | 字节数 |
| --- | ---: | ---: |
| group 数 | `896 / 128` | 7 |
| N=16 tile 数 | `ceil(151936 / 16)` | 9,496 |
| W4 panel | `7 × 9,496 × 1,024` | 68,067,328 B（64.914 MiB） |
| MQR4 profile | `64 + 7 × 151936 × 8` | 8,508,480 B（8.114 MiB） |
| 全行 raw signed128 | `151936 × 16` | 2,430,976 B（2.318 MiB） |
| common shift | `151936 × 1` | 151,936 B |
| INT16 output | `151936 × 2` | 303,872 B |
| 32 B tile summary | `9496 × 32` | 303,872 B |

1 MiB L1 无法容纳全行 raw；但这不是不可实现，而是要求明确的三段流式协议。当前 decoder 的全 L1 边界是合理的 Matrix 保护：Matrix 端口只有 `l1_req`/panel 接口（见 `npu_matrix_engine.sv` 与 `npu_matrix_direct_array_engine.sv` 端口），没有独立 MIF/DDR master。DDR 数据必须由 NPU DMA 在每阶段前后搬入/搬出 L1，不能让 Matrix 私自直接访问 DDR。

全行分片的最低必要数据移动为：

1. **PREP：** source 与 activation L1；以 tile 顺序写 common-shift、summary 和 state。权重/profile 可按 tile DMA 至 L1。
2. **ACCUM：** 每 tile 的 W4/profile 读入 L1，raw 128-bit、shift、summary 写回 DDR scratch。
3. **REDUCE：** 每批 summary DMA 到 L1，由 Matrix 归约后更新 state，形成全行 scale。
4. **FINAL：** raw/shift 从 DDR 分批 DMA 回 L1，Matrix 做一次 RNE，INT16 输出写回 DDR。

仅为 raw 的回写与回读、shift、output、summary 所增加的流量为

$$
2\times 2{,}430{,}976+151{,}936+303{,}872+303{,}872
=5{,}621{,}632\ \text{B}.
$$

这个数不包括必需的权重/profile 流量，也不包括 descriptor、state 和 source。它是实现一次全行 RNE 的结构性成本，必须通过 DMA 与 PE 计算重叠隐藏一部分，而不是被误判为可以删除。

当前 CModel fixture 反而让 weights/profile/bias/raw 放在 DDR（`cmodel/tests/test_matrix_mqr4.c`），并由 CModel memory API 直接访问。该测试可证明算术结果，不能证明 RTL 的 L1-only Matrix boundary 或 DMA phase sequence 已实现。

## 2.1 token/s 的性能风险

2.1 token/s @100 MHz 的总预算约为 **47,619,048 cycles/token**。旧 MQR3 SoC position-0 数字 DDR 基线为 **89,884,253 cycles**，即约 **1.112 token/s**；它的 DDR 读取为 270,647,648 B、DMA/Matrix/Complex done 为 6,078/30,184/5,923。该实测基线已经是目标周期的约 1.89 倍，不能被 MQR4 单元测试抵消。

LM-head 自身有

$$
151936\times896=136{,}134{,}656
$$

个标量 MAC。在 8 个 PE 每周期各完成一个 MAC 的理想、不含搬运和控制下界为 **17,016,832 cycles**。这不是性能预测，只说明 LM-head 已占 47.6 Mcycle/token 预算的 35.7%；任何串行 PREP、ACCUM/FINAL scratch DMA、profile 解码或 Complex 等待都会压缩其余层的余量。

另一个建模风险来自 Complex。`cmodel/src/npu_core.c:npu_complex_timing` 用 element/lane groups 和固定 function latency 估时；此前同一 position 的实测记录显示 CModel Complex active 约 0.354 Mcycle，而 RTL SoC 约 23.679 Mcycle。MQR4 PREP 若依赖未流水化的 Complex FP32 操作，或 compiler 仍将 NORM/SOFTMAX/REQUANT/ACT 发送到标量 Complex path，CModel 不能作为 token/s 依据。必须在 RTL trace 中按 opcode 统计 active cycles 后再做性能结论。

## 当前阻塞清单与优先级

1. **P0：Matrix 0x47 任务接入。** 在 `npu_matrix_engine.sv` 新增 `PATH_MQR4`，实例化 descriptor decoder 和 MQR4 controller；controller 成为唯一的 PREP/ACCUM/REDUCE/FINAL owner，返回正常 done、progress 和 fault。没有此项，opcode 48 不能运行。
2. **P0：实现 phase state machine 和 L1 scratch contract。** 按 v2 state（64 B）与 summary（32 B）更新计数和 first/last 顺序；非顺序 tile、缺失 PREP/ACCUM 或不足 summary 应 fail-closed。必须验证 full-N 的一次 RNE，不允许按 N=16 tile 独立输出 scale。
3. **P0：编译器生成显式 DMA + phase descriptor 流。** 固定 L1 staging slots、双缓冲 W4/profile、state/summary/raw DMA 事件与 Matrix event dependency。禁止 CPU 归约，禁止 Matrix 描述符标记 DDR operand 直接执行。
4. **P1：把 Direct 8-PE 数据通路包装为 MQR4 ACCUM。** 需要 W4 affine zero-point、per-group static multiplier/shift、128-bit tile scratch 和 output panel 写回；复用 PE，不新建独立计算阵列。
5. **P1：PREP 的 FP32/A8 硬件合同。** 当前 golden 使用 FP64 activation scale（`double`），而现有 Complex/Matrix 接口还没有同等状态传递。应先确定可证明等价的 FP32/FP64 分界和舍入规则；否则 CModel 与 RTL activation code 会在边界不同。若由 Complex 提供该服务，必须有 L1 state handoff、事件依赖和吞吐测试，不能让 CPU 计算 scale。
6. **P1：RTL cycle model 校准。** 为 Complex opcode、MQR4 phase、DMA stall、PE issue 添加 SoC trace；用同一个 artifact 比较 CModel 与 RTL。尤其不得把现有 CModel monolithic MQR4 API 的主机循环计入“硬件 cycle”。
7. **P2：LM-head 专项端到端测试。** 先用 `N>16`、跨多个 summary 的缩小 fixture 验证四阶段与 DMA；再以 LM-head 的 9,496 tile artifact 做功能和带宽 profile。只在该 artifact 输出与 CPU v20 golden 一致后，才开始 2.1 token/s 优化。

## 建议验收门禁

- `make -C rtl/engines matrix-mqr4-desc matrix-mqr4-wide`：只保留为原语回归，不可作为执行通过。
- 新 Matrix TB：opcode 0x47 被 `task_supported` 接收；`K=256,N=17` 完整 PREP/ACCUM/REDUCE/FINAL 与 CModel monolithic golden 按 activation、common shift、raw、scale、INT16 output 全部比对。
- 新 DMA/Matrix integration TB：至少两个 N tile，state/summary/raw 在阶段间离开 L1 再回来，验证 event 依赖且 CPU 没有数值参与。
- CModel：实现 v2 staged command fixture，并与单体 `npu_matrix_mqr4_wide_dynamic_execute` bitwise 对照；DDR-only operand 必须由显式 DMA 后才向 Matrix 提交。
- 编译器 artifact 检查：每个 MQR4 Linear 都有 0/1/2/3 phase descriptors 和相应 DMA，没有 MQR3 fallback；LM-head `tile_cols` 不大于 16。
- SoC DDR 首 token：记录 expected/actual token、MQR4 每 phase cycles、DMA bytes、PE active/available、Complex 按 opcode active cycles。三轮 1024 token 和 2.1 token/s 仅在此门禁之后评估。
