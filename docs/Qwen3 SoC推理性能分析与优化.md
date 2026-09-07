# Qwen3 SoC 推理性能分析与优化

## 1. 分析对象

本记录分析 2026-09-07 在远端运行的 RV64 裸机 Qwen3-0.6B RTL 仿真。模型包为 822,304,448 byte 的 K=32 分组 INT4/INT8 混合精度包；Attention Q/K/V/O 和 LM Head 使用 INT4，MLP gate/up/down 使用 INT8。NPU 工作频率目标为 100 MHz，外部 AXI 主口数据宽度为 64 bit。远端 Verilator 进程使用两个 Host 核，进度样本如下：

```text
VERILATOR_SOC_QWEN_CHAT_PROGRESS sim_cycles=528000000 host_wall_seconds=17259.646 accepted=7380 dma_done=136 matrix_done=3584 complex_done=104 pc=0x8000c2c0
```

该行对应的平均 RTL 仿真速度为 30,591.6 cycle/s。`pc=0x8000c2c0` 位于 RV64 libgcc 的 `__mulsf3`，表示无 FPU CPU 正在执行软件 FP32 乘法，不是 NPU 或 Verilator 死锁。

## 2. 为什么还没有首 token

固件只在 `forward_argmax()` 完成 28 层 Transformer、最终 RMSNorm 和全部词表投影以后调用 `emit_token()`。`SOC_QWEN_CHAT_PROGRESS:prefill` 与首 token 之间没有逐层 UART 文本，因此日志长时间只有仿真器周期行是正常的软件行为。

计数可以精确恢复当前执行位置：

1. 宽度 1024 的单行 RMSNorm 模板含 12 条命令，其中 4 个 DMA、8 个 Complex 任务。13 个 prompt token 因而产生 156 条命令、52 个 DMA 和 104 个 Complex 完成；远端在约 20M cycle 到达该点。
2. 16 行、K=32、N=2048 的 Matrix 模板含 258 条命令、3 个 DMA 和 128 个 Matrix tile。
3. 从 20M cycle 到当前样本，计数增量为 7,224 条命令、84 个 DMA 和 3,584 个 Matrix 完成，分别严格等于 `28×258`、`28×3` 和 `28×128`。
4. Q 投影的 K=1024 按 32 分组，共需 32 个 K group。当前只完成第 0 层 Q 投影的 28/32，尚未执行本层 K、V、O、Attention、MLP，更没有进入最终 LM Head。

按 20M～514M cycle 内完成 28 个 K group 计算，当前平均每组约 17.64M cycle。余下四组仍需约 70.6M target cycle。这个局部进度不能外推为“即将产生 token”，因为 Q 投影只是第 0 层七个线性投影中的第一个。

## 3. 当前软件浮点路径的成本

每个 K=32 Matrix group 完成后，固件在 CPU 上对每个输出执行：

```text
fp32_accum += int32_matrix_result × activation_scale × weight_scale
```

RV64 配置没有 FPU，乘、加、除、整数与 FP32 转换进入 `__mulsf3`、`__addsf3`、`__divsf3`、`__floatsisf` 等 libgcc 例程。当前 Q group 有 `13×2048=26,624` 个输出更新，实测约 17.64M cycle，即约 662.7 cycle/更新。

完整首轮 prefill 的逐组输出更新约为：

| 范围 | 输出更新数 |
| --- | ---: |
| 每层 7 个线性投影，13 行 | 6,389,760 |
| 28 层 | 178,913,280 |
| LM Head | 4,861,952 |
| 合计 | 183,775,232 |

只按当前软件 FP32 合并速度计算，首轮就约需 121.8B cycle，即目标 100 MHz 下 1,218 s，约 20.3 min；尚未计入 Complex、Attention、KV、命令提交和 DDR 等开销。以当前 30.6k simulated cycle/s 外推，仅这部分 RTL 仿真约需 46 天。

稳态 decode 每 token 仍需约 18,624,512 次逐组输出更新，对应约 12.34B cycle、123.4 s/token，只有约 0.0081 token/s。与 2 token/s 的 50M cycle/token 预算相差约 247 倍。因此继续等待当前远端程序无法形成有意义的完整性能验收。

## 4. 计算与带宽下限

部署包的 Matrix 张量包含 264,241,152 个 INT8 权重和 331,743,232 个 INT4 权重，合计每 token 需要 595,984,384 次 MAC。当前 INT4 峰值为 256 MAC/cycle，即 25.6 GMAC/s 或 51.2 GOPS；纯计算下限为 2,328,064 cycle、23.28 ms/token，理论上限约 42.95 token/s。PE 算力不是 2 token/s 的首要限制。

当前混合精度权重占 430,112,768 byte，FP32 group scale 占 74,498,048 byte。即使每项只从 DDR 读取一次，64-bit、100 MHz AXI 的理论峰值 800 MB/s 也只能得到：

| 数据方案 | 每 token 最少权重和 scale 流量 | 100% 总线利用率上限 |
| --- | ---: | ---: |
| 当前 INT4/INT8 + FP32 scale | 504.61 MB | 1.585 token/s |
| 全 INT4 + FP32 scale | 372.49 MB | 2.148 token/s |
| 全 INT4 + 16-bit scale | 335.24 MB | 2.386 token/s |

该表尚未计入激活、KV Cache、输出、命令和突发空拍。当前混合精度数据格式即使消除全部计算开销，也无法在 64-bit、100 MHz 外部接口上达到 2 token/s。全 INT4 加 16-bit scale 需要约 83.8% 的持续有效总线利用率，仍然很紧，但可以作为现有端口下的收敛方向。若精度要求必须保留 MLP INT8，则需要提高有效外部带宽；单纯增加 PE 不会提高 token/s。

## 5. 当前实现的额外流量与调度损失

当前裸机程序还没有达到上一节的“一次读取”下限：

- `build_constant_image()` 先由 CPU 把 package 权重复制到运行时 arena，NPU DMA 再从 arena 搬到 L1BUF，形成 package 读、arena 写和 NPU 再读。
- 每个 K=32 group 单独调用一次 `npu_tvm_runtime_invoke()`；Runtime 每次 soft reset、重新配置地址、提交命令并等待整个模板结束，无法跨 group 预取下一块权重。
- Matrix INT32 结果恢复到 DDR 后由 CPU 读取；CPU 同时读取 FP32 weight scale，并对 FP32 accumulator 做读改写。原始 C、scale 和 accumulator 流量随 K group 重复。
- 单个 decode token 含约 1,164,032 个 16 列 Matrix tile。现有模板还使用 EVENT_JOIN 归约 tile 完成事件，接受的总命令数约 2.72M/token。即使两拍提交一条 cmd128，命令入口本身也占至少约 5.45M cycle。
- RMSNorm、残差、SwiGLU、RoPE 和 Softmax 已调用 Complex，但固件仍在每个调用边界动态扫描 float 张量、量化、反量化，并为单行或单 head 重复启动 Runtime。
- Attention 的 QK 点积和 PV 加权和仍是 CPU FP32 循环；最终 151,936 维 logits 的 argmax 也由 CPU 扫描。

## 6. 优化顺序

### P0：消除 CPU 逐组 FP32 合并

使用已实现的 `COMPLEX_FP32_MAC` 完成 `INT32 C × scale + FP32 accumulator`。Matrix C、scale 和 FP32 accumulator 保持在 L1BUF；超过 256 元素由编译器静态分片。FP32_MAC 与其他 Complex 指令复用两条 FP32 乘法和两条 FP32 加法流水，不新增独立浮点核。

2026-09-07 已完成第一步编译链路：高层 `FP32Mac` 算子会先复制 FP32 累加初值，再生成按 256 元素自动分片的 `COMPLEX_FP32_MAC`；部署包新增 operation kind 9，C++ reference 与 RV64 裸机 loader 都按模板 binding 的真实 INT32/INT16 dtype 建立张量。该步骤已经消除“硬件有指令但模型编译器无法表达”的断点。下一步需要把动态 activation scale 作为每行广播输入，并把一个 N tile 的全部 K group 合并为一次静态提交；在此之前不能把 operation kind 9 单独插入当前逐 group runtime 并宣称达到性能目标，因为那会继续产生逐组启动和累加器往返 DDR。

动态 activation scale 不能由 CPU 扩展成完整 FP32 scale 向量。近期兼容方案是在 Complex 中复用同一乘法流水，先做 weight scale 向量与单个 activation scale 的广播乘法，再执行 FP32_MAC；最终方案使用校准得到的编译期 activation scale，把乘积 scale 直接固化到部署包。

### P1：把 K group 循环编译为一个静态 NPU 程序

一个线性层应由同一指令图连续执行 `next weight DMA → Matrix → FP32_MAC`，使用两块 L1 权重窗口 ping-pong。Runtime 每层或每个 Transformer block 只启动一次，不在每个 K group 做 soft reset 和全局地址重配。下一组 DMA 与当前 Matrix/Complex 重叠，最终只把一次累加结果交给后续 NPU 算子。

静态权重 DMA 应直接以 package 物理地址为源，取消 CPU `package→arena` staging。命令模板、scale、地址和事件全部由模型编译器生成；裸机只绑定输入、KV 和输出基址。

### P2：降低 64-bit DDR 端口的模型字节数

当前精度实验要求 MLP gate/up/down 保留 INT8，但该格式在 64-bit、100 MHz 下已经超过 2 token/s 的带宽预算。需要用多提示、长生成和困惑度重新试验 AWQ/GPTQ/SmoothQuant 类校准，使 MLP 也能使用 INT4；scale 改为 FP16、BF16 或经过误差验证的定点 16-bit。若精度仍不允许，则把 NPU 外部主口和 L1 填充通路扩为至少 128 bit，或让 DDR/UI 域以更高频率工作。

### P3：扩大 Matrix 任务粒度

Direct Matrix 当前一条任务只计算最多 16 个输出列。为 decode 增加编译期固定的 N-tile loop，让一个任务连续处理 128～256 列，或为同一 K group 提供批量 tile 描述符。这样可去掉大量 TaskScheduler 条目和 EVENT_JOIN，同时不减少 16 PE 的计算吞吐。目标是把每 token 约 116 万个 Matrix 完成降一个数量级。

### P4：保持 Transformer block 中间值在 NPU

Matrix 输出直接进入 RMSNorm、残差、SwiGLU 和下一 Matrix 输入，避免 DDR 与 CPU float 边界。RMSNorm/RoPE 按最多 32 行或多个 head 批处理。QK 和 PV 使用共享矩阵阵列的 1×16 模式或批量 dot 任务；KV 保持量化格式。增加 `ARGMAX` 或“带索引 MAX”归约，使 LM Head 的 logits 分块产生局部最大值后在 Complex 内继续归约，不把完整 logits 送回 CPU。

## 7. 验收计数

2 token/s 对应每个稳态 decode token 不超过 50M cycle。后续系统仿真必须至少报告：

- TTFT 与每个 decode token 的独立周期；
- DDR 读写 byte、有效 burst beat 和总线占用率；
- Matrix 有效 MAC、PE active cycle、panel 等待 cycle；
- 各引擎 active/overlap cycle；
- CPU 位于 NPU wait、内存复制、量化和软件浮点例程的周期；
- 每 token 的 DMA、Matrix、Complex、Control 和总命令数。

在 P0/P1 完成前，完整 RTL 对话仿真不应作为日常回归；先用单层、单 token 和完整 CModel 验证数值，再用 RTL 跑一个 Transformer block，确认周期模型后才启动整模后台任务。
