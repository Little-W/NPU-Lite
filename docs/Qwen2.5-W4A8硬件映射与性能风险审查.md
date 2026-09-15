# Qwen2.5 W4A8 硬件映射与性能风险审查

日期：2026-09-12  
范围：`llm-w4a8-token-dynamic-wide-output-v11` 及其输出重构候选（v13--v18）的 CPU 量化参考路径；不把 Python/PyTorch 校准的离线开销计入推理周期。

## 结论

当前 CPU 路径是数值设计的有效参考，但还不是可在现有 NPU 上完整执行的程序。最严重的断层并非某个 Complex 算子缺失，而是 **v11 Matrix 数值合同尚未落到 Matrix RTL 与静态指令流**：CPU 对每个 Linear 执行动态 A8 量化、跨 AWQ group 的宽定点累加、跨输出列的动态 INT16 归一化；当前 Matrix RTL 则在每个 AWQ group 后经 32-bit requant 管线舍入并回写 `prior_result_q`。

因此，当前 CPU 长对话实验能够回答“该量化合同是否有精度潜力”，但不能证明 CModel 或 SoC 已具备同一数值行为，也不能用它证明 `2.7 token/s` 或 `2 token/s`。在把该断层补齐前，把输出重构 profile 导入 CModel/SoC 会同时产生精度偏差和额外调度/DMA 开销，难以定位性能瓶颈。

## 已具备的硬件基础

| CPU/导出合同 | RTL 证据 | 结论 |
| --- | --- | --- |
| W4 affine group-128 权重、A8 激活、M=1 decode | [`npu_matrix_direct_array_controller.sv`](../rtl/engines/matrix/npu_matrix_direct_array_controller.sv) 的 `incoming_w4a8`、`incoming_awq_grouped_valid`：要求 A=INT8、B=INT4，M=1、K 为 128 的倍数、`256<=K<=4864` | 基础 GEMM 形状覆盖 Qwen 的 128-group AWQ，down projection 的 K=4864 也在范围内。 |
| W4 zero-point 校正和每输出列 multiplier/shift | 同文件的 `activation_sum_q`、`weight_sum`、`weight_zero_point`，以及 [`npu_matrix_requant_pipeline.sv`](../rtl/engines/matrix/npu_matrix_requant_pipeline.sv) 的 affine 校正 | 能表示 affine AWQ 的单 group 乘加及静态 Q31 型缩放，不必把 W4 code 或 zero point 改为软件格式。 |
| INT4/INT8/INT16 结果类型和流水 requant | `npu_matrix_requant_pipeline.sv` 的 32 lane 输入/输出；controller 的 compact output packing | 常规 Linear 末端量化可由 Matrix 完成，且不必转给 Complex。 |
| RMSNorm、SiLU/SwiGLU、RoPE、Softmax、残差/乘法、统计/分片、FP32 ADD/SUM/MAC | [`npu_engine_pkg.sv`](../rtl/engines/npu_engine_pkg.sv) 的 Complex opcode；[`npu_complex_engine.sv`](../rtl/engines/complex/npu_complex_engine.sv) 的 `FP32_ADD/SUM/MAC` 路由 | 算子级能力已存在，适合成为静态指令图节点。是否达到吞吐仍需逐任务 CModel 周期测量。 |
| RoPE 连续数据流 | `npu_complex_engine.sv` 的 `stream_eligible` RoPE 分支 | Qwen 头维度和行数满足描述符约束时可走流式实现；其他布局会退回慢速控制器。 |

## CPU 合同与现有 RTL 的不一致

### 1. 宽 group 累加尚未硬件化（最高优先级）

CPU 的 [`qwen3_chat_runtime.cpp`](../compiler/examples/qwen3_int8/qwen3_chat_runtime.cpp) `execute_quantized_awq()` 为每一个输出元素收集所有 group 的 Q31 multiplier/shift，采用 `WideInteger` 对齐相加，最后只做一次 RNE；启用动态输出时再保留每列宽累加器，扫描该 token row 的最大绝对值并生成 2 的幂 INT16 scale。这正是 v11/v17 输出重构依赖的数值合同。

现有 RTL 的 AWQ group 继续路径不同：

1. `npu_matrix_direct_array_controller.sv` 在 `awq_group_intermediate` 下把 `quant_result` 写回 32-bit `prior_result_q`；
2. `npu_matrix_requant_pipeline.sv` 在每次输入时执行 fixed-point product、round 和 clip，`prior_result_i` 也只为 32-bit；
3. 下一 group 读取这个已经窄化的 `prior_result_q`。

这会在 K=4864 的 down projection 中执行 38 次 group 间窄化/舍入，不能等价于 CPU 的“宽域合并、一次 RNE”。这是精度和 ABI 的实际缺口，不是优化细节。

**实现建议**：为 AWQ group mode 增加独立的 `matrix_w4a8_wide_accum` 状态与每输出列宽累加寄存器（实际位宽依据 profile 极值证明后取 64--72 bit）。每 group 仅做 `INT32 partial × Q31 multiplier` 与对齐相加；仅在全部 group 完成后产生 RNE。保留现有 MQR1 作为普通 affine path，避免让非 AWQ 指令承担宽寄存器面积。

### 2. per-token dynamic A8 输入量化尚未进入 Matrix 数据路径

CPU `execute_quantized_awq()` 对每一 token row 遍历整行求 `absmax`，应用 profile 的 `activation_clipping_ratio`，再量化为 `[-128,127]`；这是 W4A8 的运行时操作，不是校准时操作。导出器会写出每 Linear 的 `weight:clip` tensor（[`export_awq_cpu_package.py`](../compiler/examples/qwen3_int8/export_awq_cpu_package.py)），但 Matrix controller 没有对应的 absmax、LZC/scale 生成或输入量化阶段。

Complex controller 具备带 clip 参数的逐元素 quant/requant 控制，但当前包只生成 host template，未导出“absmax -> scale -> Matrix panel”的静态依赖图。若由 CPU 对每个 Linear 写入 A8 panel，会造成额外读取、写入、同步和指令数，且不可能和目标 Matrix DMA 重叠。

**实现建议**：先实现一个流式 `A8_PREP` 前端，接收 INT16/FP32 producer tile，第一遍归约 row absmax，第二遍 clip/RNE 写入双缓冲 A8 panel；其 scale 写入与该 Matrix descriptor 关联的小参数表。M=1 decode 时 896/4864 元素的两遍本地 L1 读取可被下一个 weight DMA 覆盖。若面积限制不允许独立单元，应把 `STAT(absmax)` 与 `COMPLEX_REQUANTIZE` 组合为静态两条指令，并明确它们的 L1 临时区和 Matrix 依赖事件。

### 3. 动态 INT16 输出 scale 缺少跨 N tile 的归约/回填协议

CPU v11 在 `execute_quantized_awq()` 中先保存同一 row 的全部 `dynamic_output_accumulators`，再扫描最大幅值，最后按同一个 power-of-two scale 写入所有列。Matrix Direct 的单条命令最多 N=16；实际 896、4864 列会被编译器拆成多个 N tile。现有 controller 的 requant descriptor在 tile 内输出，不存在跨 tile 的 row maximum、等待全部 tile、再回填量化结果的状态。

**实现建议**：不要在每个 N=16 tile 独立选择 output scale。新增 descriptor 的“deferred row requant”模式：所有 N tile 把宽结果写入 L1 scratch，累加全 row absmax；结束后用一次 LZC 得到 scale，并流式压缩到 INT16 destination。该模式的 scratch 地址、row width、尾 tile 和完成事件必须由编译器显式分配。若短期不做硬件，应把 v11 标为 CPU-only，不能把它称为 CModel/SoC 量化合同。

### 4. 当前候选仍把主要 Transformer block 留在 CPU FP32

v11 profile flags 在 `export_awq_cpu_package.py` 中同时打开 `FP32_SWIGLU`、`FP32_ATTENTION`、`FP32_BLOCK_OPS`。CPU runtime 对应地保留浮点 RMSNorm、残差、attention/Softmax、SwiGLU 和层间状态；`feed_forward`/attention 仍在 C++ vector 循环中运行。更直接的是 `LinearEngine::linear()`：`awq_cpu_reference` 且 `use_npu_` 时显式报错，提示该包没有完整 NPU command graph。

因此，CPU 参考中出现的 FP32 不是“Complex 已经实际加速完成”，而是用于隔离 Matrix 量化误差的 reference boundary。离线 output-aware ridge、alpha 搜索、PyTorch STE 都只在编译/校准阶段运行，不应成为运行时负担；问题在于当前运行时 FP32 block 而非这些离线算法。

**实现建议**：把 v11 精度合同分成两个制品：`cpu-reference` 继续允许 FP32 block；`npu-candidate` 必须由 exporter 输出每层的 Direct GEMM、A8 prep、Complex、DMA 和 event/fence 依赖。先选一个 decoder layer 做 bit/scale 对照和周期测量，再扩展 24 层。

### 5. Attention/KV 目前没有完整静态 NPU 映射

CPU `attention()` 中以嵌套循环完成 QK dot、causal mask、softmax、PV 和 KV vector append。Complex 有 QNorm/RoPE/Softmax/STAT/FP32 MAC 等算子，但 `npu_complex_engine.sv` 规定所有 Complex task mutually exclusive；其注释显示两条 FP32 add 和两条 FP32 multiply lane 被所有 streaming/microcode path 共享。现有 host templates 只是独立算子模板，不能替代带 KV 地址、context 长度和依赖事件的整图程序。

这不说明 Complex 一定无法达到性能目标，但说明 2.7 token/s 不能仅凭 Matrix GOPS 推断。长上下文时 QK/PV 的 KV DDR/L1 搬运、Softmax 分段归约和 Complex 串行占用都必须进入逐层周期模型。

**实现建议**：优先输出 GQA-aware attention static schedule：Q/K/V 的 Matrix 完成后用 event 驱动 RoPE，KV append 使用 DMA，按 256-token slice 做 `STAT(max/sum)` 与 Softmax，再交错 PV MAC。对每层记录 Matrix busy、Complex busy、DMA read/write、L1 conflict 周期；只有这些计数相加或重叠关系可复核时，才能判断 2.7 token/s 的缺口。

## 性能风险分级

| 优先级 | 风险 | 对 2.7 token/s 的影响 |
| --- | --- | --- |
| P0 | v11 宽累加、dynamic output scale、per-token A8 prep 仅在 CPU | 没有同一 NPU 数值合同；CModel 成绩不具可比性，也无法将精度 profile 部署。 |
| P0 | `awq_cpu_reference` 无完整 NPU command graph | 当前完整 CPU 对话不能直接切换 CModel/SoC，必须先生成静态指令图。 |
| P1 | QK/Softmax/PV/KV cache 未按 static graph 调度 | 长上下文会产生可观且随序列增长的时间；没有周期数据不能承诺目标。 |
| P1 | Complex 任务互斥、部分算子走 microcode | 若逐 token 多次提交短任务，调度/L1 handshake 可能主导吞吐；需切片和双缓冲。 |
| P2 | Matrix N=16 tile 与动态 row scale 需要全行同步 | 若为每 tile DMA 回写/再读，带宽和命令数会抵消 W4 访存收益。 |
| P2 | tokenizer、sampling、UART | 保留在 CPU 合理；应采用 token FIFO/UART DMA 与 NPU decode 重叠，不应位于 NPU critical path。 |

## 建议的实施顺序与验收

1. **数值 ABI 测试先行**：同一 AWQ code/zp、A8 code、clip、每 group multiplier/shift 输入 RTL CModel；逐元素比较 Matrix partial、宽累加最终 code、dynamic row scale。禁止只比较 dequantized float 输出。
2. **实现 Matrix 的 W4A8 wide mode**：先覆盖 M=1、K=128..4864、N=16；再实现跨 N tile deferred dynamic INT16 output。该模式完成前，CPU v11 profile 标记为 CPU-only。
3. **导出单 layer 静态图**：DMA prefetch + A8 prep + Direct GEMM + Complex post-op，使用 event/fence 而非 CPU 轮询每个 group。CModel 应报告 Matrix/Complex/DMA/L1 stall 周期。
4. **实现 GQA KV schedule 与分段 Softmax**：以实际 context=1、512、1024、4096 分别测量。KV cache 的量化格式和 DDR burst 应作为编译产物固定。
5. **再执行完整 CModel token 基准**：仅当上述图对同一 CPU contract 通过 token/logit 对照，才以 DDR 模拟测 `token/s`；若低于目标，报告各引擎 busy 与等待占比后再改变阵列或缓存。

本审查不对当前设计能否达到 2.7 token/s 作数值断言，因为现有证据尚未覆盖完整同构 CModel 图和 DDR 条件下的引擎周期。

## 2026-09-12：Complex SIMD 的 CModel 同步复核

最新 mixed-FMA 合并已经同步了 **功能语义**。主仓库
`cmodel/src/npu_complex.c` 与 mixed-FMA 来源仓库对应文件的 SHA-256 均为
`fcefe4a0efd0b0bda726574f055dc28f4760d6d94280de5344e0e2dcd6a523c4`；CModel、
inline decoder、driver 和 assembler 都识别 `MIXED_FMA`、FP32/FP16
`ADD/SUM/MAC`、I2F/F2I 等格式。现有 CModel 优化构建的 44 项回归全部通过，
其中包括 `matrix_mqr4`、`complex`、`inline` 和 `wire_e2e`。因此新指令的解码与
数值参考不是当前缺口。

但是 **周期模型和尚未更新的 Qwen 静态图没有同步 SIMD 实际路由**：

1. `cmodel/src/npu_core.c:npu_complex_timing()` 仍把所有 Complex 函数统一按
   `ceil(elements / 4)` 计组，只对函数增加一个固定 latency。它没有复现 RTL 的
   descriptor eligibility、FP16×8/FP32×2 lane 数、QLT1 首次建表/命中状态，也没有
   区分 generic controller 和各 stream controller。
2. RTL 仅在描述符满足严格格式、步长、地址和不重叠条件时，把 RoPE、FP32
   ADD/SUM/MAC、MIXED_FMA/I2F 分流到专用 stream；普通 ACT、Softmax、Norm 和
   Requant 仍会进入兼容 controller。
3. 对 256 元素 INT8 SiLU，CModel 当前公式给出 `97` 周期。现有 RTL 回归的同一
   任务实测为：QAT1 legacy `122136` 周期，QLT1 首次建表 `122927` 周期，QLT1
   缓存命中 `1604` 周期。即使采用 QLT1 命中，当前 CModel 也仍乐观约 16.5 倍；
   legacy 路径则相差约 1259 倍。
4. 已生成的旧静态 Qwen position-0 图没有 opcode 47 `MIXED_FMA`。它仍大量使用
   ACT、Softmax、Norm、RoPE、ADD/MUL_RESCALE 和 standalone Requant；因此不能因
   RTL 已加入 mixed-FMA SIMD 就假定模型自动获得相应吞吐。

这会直接污染 token/s 判断。旧静态 CModel position 0 的 Complex active 约为
`0.354 Mcycle`，同一代 RTL SoC 数值回归在失败点累计约 `23.679 Mcycle`；虽然后者
还包含实际握手和任务等待，约 67 倍的差距已经足以否定现有 CModel Complex 周期作为
SoC 性能代理。后续验收必须先按 RTL route 重写周期模型，并让编译器显式生成满足
stream eligibility 的描述符；QLT1、Norm、Softmax 和 Requant 还要分别给出命中率、
切片长度与周期证据。

另一个独立的 P0 缺口是 MQR4：当前 v20 CModel 通过 C++ runtime 直接调用
`npu_matrix_mqr4_wide_dynamic_execute()`，并没有对应的 cmd128、driver 提交和 RTL
执行状态。因此这个入口可以做 CPU/CModel 数值对照，却不是 RTL 同构 CModel。现有
Direct MQR3 会在每个 AWQ group 后舍入并回写 32-bit 结果，Complex SIMD 也不能保留
PE 内部 partial 并等价完成 64--72 bit common-exponent 累加。完整 CModel/SoC 对话
必须在 MQR4 Direct profile mode 和上述 Complex 周期合同接通后重跑，旧 v7/MQR3
结果只保留为结构及性能基线。
