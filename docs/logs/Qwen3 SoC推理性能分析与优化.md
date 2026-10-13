# Qwen3 SoC 推理性能分析与优化

## 1. 分析对象

本记录分析 2026-09-07 在远端运行的 RV64 裸机 Qwen3-0.6B RTL 仿真。模型包为 822,304,448 byte 的 K=32 分组 INT4/INT8 混合精度包；Attention Q/K/V/O 和 LM Head 使用 INT4，MLP gate/up/down 使用 INT8。NPU 工作频率目标为 100 MHz，外部 AXI 主口数据宽度为 64 bit。远端 Verilator 进程使用两个 Host 核。重启后的最新进度样本如下：

```text
VERILATOR_SOC_QWEN_CHAT_PROGRESS sim_cycles=737000000 host_wall_seconds=24153.645 accepted=10347 dma_done=193 matrix_done=5056 complex_done=104 pc=0x80009e9c
```

该行对应的平均 RTL 仿真速度为 30,512 cycle/s。相邻采样中的 PC 多次落在 RV64 libgcc 的 `__mulsf3` 等软浮点例程，表示无 FPU CPU 正在执行软件 FP32 运算，不是 NPU 或 Verilator 死锁。

## 2. 为什么还没有首 token

固件只在 `forward_argmax()` 完成 28 层 Transformer、最终 RMSNorm 和全部词表投影以后调用 `emit_token()`。`SOC_QWEN_CHAT_PROGRESS:prefill` 与首 token 之间没有逐层 UART 文本，因此日志长时间只有仿真器周期行是正常的软件行为。

计数可以精确恢复当前执行位置：

1. 宽度 1024 的单行 RMSNorm 模板含 12 条命令，其中 4 个 DMA、8 个 Complex 任务。13 个 prompt token 因而产生 156 条命令、52 个 DMA 和 104 个 Complex 完成；远端在约 20M cycle 到达该点。
2. 16 行、K=32、N=2048 的 Matrix 模板含 258 条命令、3 个 DMA 和 128 个 Matrix tile。
3. 从 20M cycle 到当前样本，计数增量为 7,224 条命令、84 个 DMA 和 3,584 个 Matrix 完成，分别严格等于 `28×258`、`28×3` 和 `28×128`。
4. Q 投影的 K=1024 按 32 分组，共需 32 个 K group；每组产生 128 个 Matrix 完成。K 投影每组产生 64 个 Matrix 完成。最新样本的计数严格满足 `156 + 32×258 + 15×129 = 10,347` 条命令、`52 + 32×3 + 15×3 = 193` 个 DMA，以及 `32×128 + 15×64 = 5,056` 个 Matrix 完成。因此当前刚完成第 0 层 Q 投影和 K 投影的 15/32，尚未执行 V、O、Attention、MLP，更没有进入后续层或最终 LM Head。

Q 投影期间平均每组约 17.6M cycle。1M cycle 粒度的日志显示，一组的 128 个 Matrix 完成事件集中在同一个采样间隔内，之后连续约 16～17 个采样间隔没有新的 NPU 完成事件。因此旧路径每个 Q 分组至少约 94% 的周期位于 CPU 侧软浮点与搬运，Matrix 执行占比不超过约 6%。K 投影的输出减半后约每 9M cycle 完成一组，结论一致。这个局部进度不能外推为“即将产生 token”，因为当前仍在第 0 层七个线性投影中的第二个。

## 3. CPU 参考后端逐层实测

本机使用 `-O3 -march=native`、OpenMP 12 线程和同一混合精度包运行 13-token Prefill，随后在同一会话执行一次 `M=1` Decode。进程平均使用 957% CPU，峰值 RSS 1.105 GB。该结果用于判断算子构成和冷/热权重差异；它是 x86 Host 墙钟时间，不能替代 RV64 100 MHz 周期。

| 阶段 | 13-token Prefill，28 层 | 占层时间 | M=1 Decode，28 层 | 占层时间 |
| --- | ---: | ---: | ---: | ---: |
| Attention（含 Q/K/V/O） | 4,791.104 ms | 47.74% | 82.988 ms | 57.62% |
| MLP（含 gate/up/down） | 5,242.197 ms | 52.23% | 60.767 ms | 42.19% |
| 两次 Norm、两次残差 | 2.552 ms | 0.03% | 0.204 ms | 0.14% |
| 28 层合计 | 10,035.922 ms | 100% | 144.025 ms | 100% |

Prefill 首次接触每层权重时还会建立 CPU 点积布局，因此单层为 120.6～1,105.8 ms，受冷页、并行调度和权重转换影响很大。同一进程中的 Decode 复用该布局，平均 5.144 ms/层。CPU 参考结果反过来证明：旧 RTL SoC 的百亿级周期并非模型数学量本身导致，而是裸机 RV64 的软浮点逐组合并和运行时数据往返。

## 4. 当前软件浮点路径的成本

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

## 5. 计算与带宽下限

部署包的 Matrix 张量包含 264,241,152 个 INT8 权重和 331,743,232 个 INT4 权重，合计每 token 需要 595,984,384 次 MAC。当前 INT4 峰值为 256 MAC/cycle，即 25.6 GMAC/s 或 51.2 GOPS；INT8 峰值为 64 MAC/cycle，即 6.4 GMAC/s 或 12.8 GOPS。按包内真实混合精度分别计算，Matrix 纯计算下限为 5,424,640 cycle、54.246 ms/token，理论上限约 18.43 token/s。若全部线性层均为 INT4，下限才是 2,328,064 cycle、23.28 ms/token 和约 42.95 token/s。两者都明显高于 2 token/s 要求，因此 PE 峰值不是首要限制。

实际包中每个 Transformer 层的线性工作量如下，数据由 `soc/tools/analyze_qwen_package.py` 直接解析包内 tensor record 得到：

| 线性算子 | 精度 | MAC/层 | 权重+FP32 scale | 理想 Matrix cycle |
| --- | --- | ---: | ---: | ---: |
| Q | INT4 | 2,097,152 | 1,310,720 B | 8,192 |
| K | INT4 | 1,048,576 | 655,360 B | 4,096 |
| V | INT4 | 1,048,576 | 655,360 B | 4,096 |
| O | INT4 | 2,097,152 | 1,310,720 B | 8,192 |
| Gate | INT8 | 3,145,728 | 3,538,944 B | 49,152 |
| Up | INT8 | 3,145,728 | 3,538,944 B | 49,152 |
| Down | INT8 | 3,145,728 | 3,538,944 B | 49,152 |
| 合计 | 混合 | 15,728,640 | 14,548,992 B | 172,032 |

当前混合精度权重占 430,112,768 byte，FP32 group scale 占 74,498,048 byte。即使每项只从 DDR 读取一次，64-bit、100 MHz AXI 的理论峰值 800 MB/s 也只能得到：

| 数据方案 | 每 token 最少权重和 scale 流量 | 100% 总线利用率上限 |
| --- | ---: | ---: |
| 当前 INT4/INT8 + FP32 scale | 504.61 MB | 1.585 token/s |
| 全 INT4 + FP32 scale | 372.49 MB | 2.148 token/s |
| 全 INT4 + 16-bit scale | 335.24 MB | 2.386 token/s |

该表尚未计入激活、KV Cache、输出、命令和突发空拍。当前混合精度数据格式即使消除全部计算开销，也无法在 64-bit、100 MHz 外部接口上达到 2 token/s。全 INT4 加 16-bit scale 需要约 83.8% 的持续有效总线利用率，仍然很紧，但可以作为现有端口下的收敛方向。若精度要求必须保留 MLP INT8，则需要提高有效外部带宽；单纯增加 PE 不会提高 token/s。

## 6. 当前实现的额外流量与调度损失

当前裸机程序还没有达到上一节的“一次读取”下限：

- `build_constant_image()` 先由 CPU 把 package 权重复制到运行时 arena，NPU DMA 再从 arena 搬到 L1BUF，形成 package 读、arena 写和 NPU 再读。
- 每个 K=32 group 单独调用一次 `npu_tvm_runtime_invoke()`；Runtime 每次 soft reset、重新配置地址、提交命令并等待整个模板结束，无法跨 group 预取下一块权重。
- Matrix INT32 结果恢复到 DDR 后，再通过一个独立 FP32MAC Runtime 调用读回；weight scale、activation scale、FP32 accumulator 和最终输出也在每个 K group 往返 DDR。
- 单个 decode token 含 11,360 次 Matrix K-group/列块调用，并紧接 11,360 次独立 FP32MAC 调用，共 22,720 次 Runtime 启停。现有模板还使用 EVENT_JOIN 归约 tile 完成事件，精确命令数为 2,865,152 条/token。即使两拍提交一条 cmd128，命令入口本身也占至少 5.73M cycle。
- RMSNorm、残差、SwiGLU、RoPE 和 Softmax 已调用 Complex，但固件仍在每个调用边界动态扫描 float 张量、量化、反量化，并为单行或单 head 重复启动 Runtime。
- Attention 的 QK 点积和 PV 加权和仍是 CPU FP32 循环。2026-09-08 起最终 151,936 维 logits 改由 Complex raw-binary32 Argmax 扫描，CPU 只读取一个 INT32 token ID；当前实现仍把完整 logits 写入 DDR，再经 Runtime 搬到 L1BUF，因此尚有一次额外的约 594 KiB 数据往返。

`analyze_qwen_package.py` 同时解析每个 Matrix/FP32MAC 模板的精确 `region_bytes`。按当前两段 Runtime 实现统计，一个 decode token 的线性层至少产生下表流量；CPU 与 NPU AXI 最终共享同一外部存储带宽：

| 来源 | 每 token 字节数 |
| --- | ---: |
| NPU DMA：Matrix + 独立 FP32MAC | 803,038,208 B |
| CPU：package、临时常量、输入/输出 staging memcpy | 2,466,301,952 B |
| CPU：每次 Runtime 的 arena 清零 | 2,006,009,856 B |
| 外部存储总计 | 5,275,350,016 B |

这仍未计入非线性算子、KV Cache、命令 MMIO 和突发空拍。即使所有访问都达到 64-bit、100 MHz 接口的 800 MB/s 峰值，当前软件组织的上限也只有 0.152 token/s。把 CPU 逐元素乘加替换成单独的 FP32MAC 指令能修复软浮点热点，但无法达到性能目标；Matrix 与 FP32MAC 必须在同一个静态程序中通过 L1BUF 直接衔接，Runtime 也不能逐 K group 清空整个 arena。

本地 M=1 RTL 单层剖析在 16M cycle 样本时已完成首层 Q 投影的 12/32 个 K group。累计 CPU 退休 9,788,235 条指令；NPU 引擎并集活跃 4,197,071 cycle（26.23%），NPU 会话活跃 5,623,726 cycle（35.15%），会话内控制空洞 8.92%，调用之间的 CPU 阶段占 64.85%。其中 DMA 活跃 23.89%，Matrix 活跃仅 0.27%；3,072 次 PE issue 除以 43,008 个 Matrix active cycle，阵列发射利用率为 7.14%。稳定的单个 Q K-group+FP32MAC 约需 1.14M cycle，而其静态外存流量下限只对应约 61.5k cycle，说明当前主要损失来自 CPU staging、Runtime 启停、动态量化和细粒度任务控制。

全词表 raw-binary32 Argmax 模板包含 594 条 `COMPLEX_ARGMAX` 和 936 条总低层指令，1 MiB L1BUF 仍有 436,668 byte 余量。它消除了 RV64 对 151,936 个浮点值的软件比较以及每项循环控制，只写回 4 byte 索引。当前模板作为独立 Runtime 调用仍会复制 607,744 byte logits 并重新启动 NPU；最终收敛方案应把 LM Head 的 FP32MAC 输出与 Argmax 放入同一个静态程序，使每个词表块生成后直接更新 CME 的部分最大值，删除完整 logits 张量及其 DDR 往返。

## 7. 优化顺序

### P0：消除 CPU 逐组 FP32 合并

使用已实现的 `COMPLEX_FP32_MAC` 完成 `INT32 C × scale + FP32 accumulator`。超过 256 元素由编译器静态分片。FP32_MAC 与其他 Complex 指令复用两条 FP32 乘法和两条 FP32 加法流水，不新增独立浮点核。

2026-09-07 已完成行缩放编译与硬件链路：高层四输入 `FP32Mac` 接收 Matrix INT32 结果、单行 weight-scale 向量、每行 activation-scale 记录和 FP32 累加初值，编译器生成按 256 元素自动分片的 `COMPLEX_FP32_MAC`。CME 复用已有两条 FP32 乘法流水，先算 `INT32 C × weight_scale`，再算 `× activation_scale[row]`，最后进入共享加法流水；没有新增浮点乘法器或加法器。单元测试覆盖两行、512 特征、广播和跨片地址推进，并与逐级 binary32 舍入结果逐位相等。

Qwen C++ Runtime 和裸机程序现已切换到四输入模板，并增加 1/16 行模板与多行切片。16×4096 模板所需的 Runtime region 总量超过旧 512 KiB，裸机 DMA arena 已扩展到 1 MiB 并重新排布高 DDR 工作区。当前版本仍在每个 K group 后单独调用 operation kind 9，P0 只完成了数值运算卸载；下一步必须把一个 N tile 的全部 K group 合并为一次静态提交，并让 Matrix C、scale 和 accumulator 留在 L1BUF。完成前不能宣称达到 2 token/s。

### P1：把 K group 循环编译为一个静态 NPU 程序

一个线性层应由同一指令图连续执行 `next weight DMA → Matrix → FP32_MAC`，使用两块 L1 权重窗口 ping-pong。Runtime 每层或每个 Transformer block 只启动一次，不在每个 K group 做 soft reset 和全局地址重配。下一组 DMA 与当前 Matrix/Complex 重叠，最终只把一次累加结果交给后续 NPU 算子。

静态权重 DMA 应直接以 package 物理地址为源，取消 CPU `package→arena` staging。命令模板、scale、地址和事件全部由模型编译器生成；裸机只绑定输入、KV 和输出基址。

### P2：降低 64-bit DDR 端口的模型字节数

当前精度实验要求 MLP gate/up/down 保留 INT8，但该格式在 64-bit、100 MHz 下已经超过 2 token/s 的带宽预算。需要用多提示、长生成和困惑度重新试验 AWQ/GPTQ/SmoothQuant 类校准，使 MLP 也能使用 INT4；scale 改为 FP16、BF16 或经过误差验证的定点 16-bit。若精度仍不允许，则把 NPU 外部主口和 L1 填充通路扩为至少 128 bit，或让 DDR/UI 域以更高频率工作。

### P3：扩大 Matrix 任务粒度

Direct Matrix 当前一条任务只计算最多 16 个输出列。为 decode 增加编译期固定的 N-tile loop，让一个任务连续处理 128～256 列，或为同一 K group 提供批量 tile 描述符。这样可去掉大量 TaskScheduler 条目和 EVENT_JOIN，同时不减少 16 PE 的计算吞吐。目标是把每 token 约 116 万个 Matrix 完成降一个数量级。

### P4：保持 Transformer block 中间值在 NPU

Matrix 输出直接进入 RMSNorm、残差、SwiGLU 和下一 Matrix 输入，避免 DDR 与 CPU float 边界。RMSNorm/RoPE 按最多 32 行或多个 head 批处理。QK 和 PV 使用共享矩阵阵列的 1×16 模式或批量 dot 任务；KV 保持量化格式。`COMPLEX_ARGMAX` 已实现分片整数和 raw-binary32 归约。当前 Qwen C++ 与裸机路径会在所有词表块完成后提交一个 151,936 元素模板，CPU 不再扫描 logits；下一步把每个 LM Head 块的 FP32MAC 输出直接接入同一归约事务，删除完整 logits 的 DDR 暂存。

## 8. 验收计数

2 token/s 对应每个稳态 decode token 不超过 50M cycle。后续系统仿真必须至少报告：

- TTFT 与每个 decode token 的独立周期；
- DDR 读写 byte、有效 burst beat 和总线占用率；
- Matrix 有效 MAC、PE active cycle、panel 等待 cycle；
- 各引擎 active/overlap cycle；
- CPU 位于 NPU wait、内存复制、量化和软件浮点例程的周期；
- 每 token 的 DMA、Matrix、Complex、Control 和总命令数。

在 P0/P1 完成前，完整 RTL 对话仿真不应作为日常回归；先用单层、单 token 和完整 CModel 验证数值，再用 RTL 跑一个 Transformer block，确认周期模型后才启动整模后台任务。

本地单层剖析固件和 Verilator 计数器进一步区分 NPU core 会话周期、DMA/Matrix/Complex 活跃周期的并集、会话内无引擎工作的控制空洞、CPU `minstret`、CPU/NPU DDR byte、Matrix PE issue 以及各 L1 停顿。运行后用以下命令生成逐层表：

```bash
python soc/tools/analyze_qwen_profile.py /path/to/profile.log
python soc/tools/analyze_qwen_package.py /path/to/qwen3.npu
```

## 9. 纯 NPU 执行基线

性能剖析表明，减少 CPU 工作应先于局部 PE 优化。70M cycle 的 M=1 单层样本中，NPU 引擎并集只活跃 27.28%，Matrix 活跃 0.30%，NPU 会话外的 CPU 阶段占 58.41%，Matrix PE issue 利用率保持 7.14%。因此纯 NPU 后端采用一次 doorbell 启动一个静态 decode 程序，CPU 不再逐 K group 调用 Runtime，也不进行浮点、量化、面板整理、张量复制或 logits 扫描。

编译器已提供第一版完整静态图生成器：

```bash
python compiler/examples/qwen3_int8/pure_npu_schedule.py \
  --max-context 32 \
  --output .work/qwen3_pure_npu_decode_schedule.json
```

当前 Qwen3-0.6B 单 token 静态图共有 695 个 NPU 宏操作：234 个分组线性层任务、113 个复用后的激活打包任务、28 个 QK、28 个 PV、57 个 RMSNorm、28 个因果 Softmax、28 个 SwiGLU、56 个残差、56 个 head Norm+RoPE、28 个 KV append、1 个 embedding gather 和 38 个分片 Argmax。图中 `host_fallback_count=0`，模型尺寸、权重/scale 索引、精度、K-group、N-tile 和分片界限均为编译期常量；运行时标量只有 `token_id`、`position` 和 `valid_context`。113 个打包任务在层内按消费者精度复用：Q/K/V 共用 W4 激活，Gate/Up 共用 W8 激活，避免为每个线性层重复打包。

从该图到可执行纯 NPU 程序按以下依赖顺序实现：

1. `GROUPED_LINEAR` 硬件微序列器把一整个线性层的 K-group/N-tile 循环合并成一次任务；静态权重直接从部署包 DMA，Matrix C 与 FP32MAC accumulator 留在 L1，两块权重窗口交替预取。
2. `COMPLEX_REQUANTIZE` 与 `COMPLEX_FP32_REQUANTIZE` 已能使用编译期校准参数直接生成 INT4/INT8/INT16。INT4 在每行内按低半字节、再高半字节写入，奇数长度高半字节填零；M=1 输出可直接作为紧凑 Direct A，不经过 CPU pack 或 DDR 中转。
3. `DMA_GATHER_ND` 已在 RTL、CModel、驱动和传统汇编器中激活，可直接读取编译期预量化的 embedding；下一步让 KV append 直接保存 Matrix QK/PV 可消费的布局，QK/PV 复用现有 PE 阵列。
4. `COMPLEX_ARGMAX` 已在 RTL、CModel、驱动、传统编译器和 TVM Relax 后端实现。纯 NPU 静态图中的 38 个 LM Head 宏共覆盖 151,936 个整数 logits；Qwen 兼容部署包另生成一个覆盖全部 raw-binary32 logits 的 594 片模板。C++ 与裸机 Runtime 已切换到该模板并只读取 4-byte token ID；相等值固定选择首个索引。当前仍需把整幅 logits 经 DDR 重新装入 L1BUF，LM Head 融合后才能删除该往返。
5. 增加 AOT Program Sequencer，从 DDR 读取静态宏描述符并自主保持 TaskScheduler 队列有任务；每 token 的 CPU MMIO 从约 286 万条 cmd128 降为一次 doorbell。

纯 NPU 收敛验收不再只检查最终 token。单层 RTL 必须同时满足 CPU 软件浮点调用为 0、CPU panel pack/unpack 为 0、每个 Transformer layer 的 Runtime 启停为 0、Matrix→Complex 中间 DDR 字节为 0；整模则要求每 token 仅一次程序启动和一次完成通知。数值回归继续要求首 token、长生成终止 token 和 CModel/RTL 检查点一致。

### 9.1 全模型 Direct 紧凑面板

所有传统编译器和 TVM 前端生成的 `DIRECT_GEMM` 计划现统一设置 `compact_a=1`。INT4、INT8、INT16 每个 K group 的 A 占用分别从固定 128 byte 降为 `8M`、`8ceil(M/2)`、`8ceil(M/4)` byte；每个 16 行 tile 起始地址仍为 64 byte 对齐。Qwen 静态调度在 Norm、PV 和 SwiGLU 的 INT16 结果后显式生成 `PACK_ACTIVATION`，由 Complex `REQUANTIZE` 写出 INT4/INT8；Q/K/V 共用一次 W4 打包，Gate/Up 共用一次 W8 打包，全部 LM Head 块共用一次最终 W4 打包。由此把纯 NPU 路径的 CPU panel pack 降为 0。

常量 B 的补零和重排已完全移到模型编译或部署包导出阶段。目标 Runtime 直接搬运 K-group-major、N-tile-major 的连续权重区间，不再动态扫描或重排权重。该变化不减少每 token 必须读取的模型权重字节，但减少 A 的 L1/DDR 流量、CPU 准备和 L1 工作集：同一 Qwen shape 集合下，INT8 列块容量由 M=1 的 288 提高到 320、M=32 的 256 提高到 288、M=64 的 192 提高到 240。更大的列块减少模板数量、任务完成事件和固定启动开销，为后续整层 `GROUPED_LINEAR` 微序列器提供更大的连续工作粒度。

紧凑布局不会改变 16 个物理 PE 的 `16/4/1 MAC/PE/cycle` 算术峰值。其性能验收重点是：Direct 算术逐元素一致、无面板等待时 PE 稳态发射率为 100%、A/B backpressure 下无数据丢失，以及所有 K 分段的 A/B 命令地址保持 64 byte 对齐。INT4 尾 M tile 的组宽可能不是 64 byte 的整数倍，编译器因此根据尾块 M 调整 K 分段边界；例如 M=33、K=600 从 496+104 改为 384+216，保证第二段所有 A tile 地址合法。

Decode 的自然 packed INT4、M=1 路径进一步启用 `compact_c=1`。旧布局无论
实际 M/N 都为每个输出 tile 分配和写回 1,024 byte；新布局把 row 0 的 16 个 INT32
结果写成连续 64 byte，每 tile 减少 93.75% 的 C 工作区和写回跨度。K 分段续算也从
同一 64-byte 区域读取 seed。若后继是 Requantize，Complex 直接从该区域生成
packed INT4/INT8/INT16；若 Matrix 结果就是模型张量，NPU DMA 只复制逻辑 `4N`
byte。两种情况都不生成 Runtime Direct panel 记录，CPU A pack 和 C restore 均为 0。

RTL Direct Array 回归的新增测量如下：

| 用例 | 总周期 | 计算周期 | PE 稳态发射率 | 空间利用率 |
| --- | ---: | ---: | ---: | ---: |
| M=1、N=16、K=32，INT4 紧凑 C | 23 | 2 | 100% | 100% |
| M=1、N=13、K=17，INT4 紧凑 C、C 续算 | 39 | 2 | 100% | 81.2% |
| M=1、N=16、K=511，INT4 decode | 82 | 32 | 100% | 100% |
| M=16、N=16、K=511，INT4 满阵列 | 527 | 512 | 100% | 100% |

紧凑 C 已通过 RTL 正常/带 panel gap、CModel、驱动和 Matrix→Complex packed INT4
端到端回归；奇数 N 的末字节高半字节固定为 0。M=1、K=511 的 32 个计算拍
连续发射，但固定准备和写回使计算拍只占 82 总周期的 39.0%；满 M 时为
512/527，即 97.1%。该结果证明局部数据通路和稳态吞吐，也说明必须把多个 N tile
或 K group 合并为长任务才能摊薄 decode 命令边界。尚未给出新的整层、整 SoC 或
token 周期，因此不能用局部周期直接外推 2 token/s。

### 9.2 裸机 Qwen 大块内存操作转交 SoC DMA

兼容 Qwen 裸机程序原先自带逐字节/逐 64-bit 的 `memcpy` 和 `memset`，因此 Direct
权重窗口、FP32 结果缓冲、Complex 常量区和 KV 搬运即使不需要 CPU 计算，也仍由
RV64 执行循环。现在对不小于 256 byte 且完整位于 DTCM 或 DDR 可达区间的请求，
统一调用 SoC 通用 DMA 的 M3 AXI 主口；短结构体、命令数组和参数记录保留 CPU
处理，以免 APB doorbell 与轮询开销超过实际复制开销。地址范围在发起 DMA 前进行
溢出和窗口检查，DMA 错误时保留 CPU 回退并计数。

真实 823,384,832-byte Qwen INT4/INT8 包的模板级完整 SoC 验证通过 RMSNorm、INT4
Matrix 和 FP32MAC，结果如下：

| 项目 | 实测值 |
| --- | ---: |
| SoC 周期 | 2,686,574 |
| NPU 接受命令 | 69 |
| NPU DMA / Matrix / Complex 完成 | 13 / 24 / 10 |
| M3 通用 DMA copy byte | 19,968 |
| M3 通用 DMA fill byte | 9,184 |
| CPU 小块 copy / fill byte | 4,032 / 9,544 |
| 大块 DMA 回退次数 | 0 |

该测试输出 `SOC_QWEN_CHAT_TEMPLATE_SMOKE_PASS`，并保持既有 raw Matrix 结果哈希
一致。由于历史模板 smoke 使用的部署包和命令数不同，不能把两个周期值的差直接
作为严格加速比。逐层 profile 现在把 `soc_dma_copy_bytes`、`soc_dma_fill_bytes`、
`cpu_copy_bytes`、`cpu_fill_bytes` 和 `dma_large_fallbacks` 一并交给分析脚本，后续
可以直接核对“CPU 不执行大块搬运”门禁。

这个改动仍属于兼容 Runtime 的过渡优化。它消除了 RV64 搬运循环，却没有消除
DDR staging 本身，也没有减少每 K group 的 Runtime 启停；P1 的静态程序和
Matrix→FP32MAC L1 直连仍是把单 token 收敛到 50M cycle 的必要条件。

### 9.3 命令窗口跨 FIFO burst 预填充

命令入口一次固定 burst 最多携带 8 条 cmd128，但这不是 scheduler 在途任务数量的
上限。生成式入口和兼容 Runtime 原先把首发数量同时限制为 8；当硬件配置 16～32
个任务槽时，其余槽位要等 CPU 查询并 ACK 第一条任务后才开始填充，削弱跨引擎的
依赖调度和 DMA/Matrix/Complex 重叠。

执行器现在先取 `min(command_count, task_entries)` 作为窗口，并拆成若干个不超过 8
条的合法 FIFO burst 连续提交。后续每 ACK 一条仍补入一条，保持窗口占满。命令 ID
以 1024 为周期，而硬件任务槽最多为 32，因此同一在途窗口内不会因回绕发生重复；
含 EVENT_REARM 或显式 host-sync 边界的程序继续逐编译批次提交，不跨同步点预填充。

mock-driver 的 16 槽、18 命令回归确认首个状态查询前已经提交两批共 16 条命令；
整个程序的提交调用为 4 次。旧策略只能先发 8 条，随后逐条补入，总计需要 11 次，
本用例减少 63.6% 的提交调用。当前 SoC 默认 `TASK_SLOTS=8`，因此该优化不会改变
默认面积或默认配置周期；它修复了 16/32 槽配置无法被软件利用的问题，并为后续
根据系统综合结果扩大调度窗口保留了完整性能路径。

### 9.4 AOT 静态程序取指与完成回收

新增独立的 `npu_program_sequencer`，用于从系统内存连续读取编译器生成的 cmd128
静态程序，并把每条命令仍然送入现有 `npu_cmd_frontend`。因此 opcode、格式、依赖
和重复 command ID 检查保持一致，没有为 AOT 路径复制第二套译码和调度逻辑。
每条 cmd128 使用一个 2-beat、64-bit MIF 读 burst；sequencer 根据
`MAX_OUTSTANDING` 保持 scheduler 窗口有任务，并在 scheduler 返回终态时直接提交
task ACK。CPU 的控制职责由逐命令写入、查询和回收，缩减为设置程序地址/命令数并
触发一次 doorbell，程序完成后读取一次状态或等待一次中断。

独立 RTL 回归最初使用 12 条命令和 4 个在途槽验证窗口流动；随后扩展为 1,032 条
命令，覆盖一次 10-bit command ID 回绕和一条 `EVENT_REARM`。在禁止任务完成时，
取指和提交恰好停在 4 条；释放完成后，全部命令均提交、完成并 ACK，最大在途数
始终为 4。`EVENT_REARM` 提交前旧任务已全部完成并 ACK，重置命令自身完成并 ACK
后才允许后续命令进入，因此编译器原先依赖 Host 的事件代际隔离现在可由硬件完成。
回归同时覆盖未对齐程序地址、首个 MIF beat 总线错误、命令入口拒绝和任务终态错误；
总线错误路径会先接收并丢弃 burst 的第二个 beat，再结束程序，避免破坏共享 MIF 的
响应边界；受控 abort 同样先排空已经发出的 MIF burst，再进入任务排空状态，防止软
复位因残留响应永久等待。该阶段只验证 sequencer 本体；接入 LSC doorbell、NPU MIF 仲裁和顶层命令
选择后，才计入整机 CPU 周期及 token 性能收益。

程序取指与任务 DMA 通过 `npu_mif_arbiter` 共享 NPU 原有 M2 AXI 主口，不增加 SoC
interconnect master。仲裁器按完整 MIF transaction 锁定响应归属，多 beat 读期间不
切换客户端；两端同时请求时按 transaction 轮转。独立回归覆盖 2-beat 读、单 beat
读和 MIF 地址检查只返回一个内部错误响应的情况，确认错误返回也会正确释放归属。

LSC 已为该路径实现 `0x0300～0x0328` 的 program 地址、命令数、控制、状态和计数器
寄存器。doorbell 只在 Core 已启动且 NPU 内部完全空闲时接受，并在启动前验证整个
程序物理范围；程序 busy 计入 Core idle/正常 stop 条件，成功和失败分别复用现有
done/error IRQ 状态。因此 SoC 的 PLIC 接线仍维持单一 NPU 中断源，中断处理函数通过
`IRQ_STATUS` 和 `PROGRAM_STATUS` 判断原因。

顶层现已完成命令入口和 MIF 的实际整合。program busy 时静态程序独占现有 CFE
入口，CPU 命令口获得 backpressure；空闲时保持原 MMIO 命令路径。程序取指与任务
DMA 在 NPU 内部合并到原有 M2 AXI master，SoC 互连中的 M3 继续专供通用 DMA，
避免为同一个 NPU额外铺设第二套 AXI 主口。四命令系统回归让首条 DMA 与后续三个
NOP 同时驻留 scheduler，观测到 4/4 条提交、4/4 条完成、任务表最终占用为 0，DMA
结果与直接命令路径一致；总线共完成 8 个程序取指 beat 和 1 个 DMA burst 的 2 个
读 beat。

整合时发现并修复了 completion 与 ACK 的时序死锁。scheduler 在 completion 被接收
后才清除 notify，并从下一拍开始接受 task ACK；sequencer 原先要求同拍 completion
和 ACK 同时就绪，导致任务虽全部进入 SUCCESS 却无法释放。现在 sequencer 保存一级
已接收 completion ID，下一拍独立 ACK，并支持“上一条 ACK 与下一条 completion”
同拍交叠。12 命令/4 窗口单元回归和完整 `npu_single_core_top` 系统回归均通过。

驱动已同步提供 `npu_drv_program_launch/status/wait/clear`。launch 检查 16-byte 对齐、
非零命令数、40-bit 物理地址和整个命令映像的末地址，依次配置程序地址、命令数并
写 doorbell；wait 返回 sticky 完成状态、首错码以及 submitted/completed 计数。
因此编译器生成代码不需要了解 LSC 寄存器位域，也不需要再逐任务 QUERY/ACK。
等待循环每次只读取 `PROGRAM_STATUS`；submitted/completed 计数器仅在完成后读取，
避免长程序轮询期间把 CPU 和 AXI 控制访问放大为三倍。

编译器生成式入口现已真正接通上述 doorbell。对于只含 `EVENT_REARM` 隔离边界、
且命令数可由 32-bit program 计数表示的子图，生成器在连续 DMA arena 尾部为 cmd128 镜像
预留 256-byte 对齐区域；SoC 平台通过 M3 通用 DMA 把编译期命令表复制到该区域，
随后只调用一次 `npu_drv_program_launch` 并等待程序级完成。程序取指、scheduler
窗口补充、事件代际隔离和逐任务 ACK 全部由 NPU 完成，不再由 RV64 执行逐命令
MMIO 循环。无法由 `EVENT_REARM` 表达的显式 Host 同步边界仍使用分批提交。平台
能力字段保留 host-submit 兼容模式，因此 CModel 和尚未实现 program CSR 的目标
仍能执行同一份生成代码；该回退路径继续在 `EVENT_REARM` 前后由软件排空任务。

首次 SoC 回归发现命令常量默认位于 ITCM，而 M3 只访问 DTCM/DDR，导致命令镜像
DMA 永久等待。模型产物现分别把命令表和权重标记到 `.npu_model_commands` 与
`.npu_model_weights` DMA 可访问段，由裸机链接脚本放入 DTCM；大模型平台可把这两
个 section 放入 DDR。更新后的 4 命令 INT4
tiny-AOT 通过完整 RV64+M3+M2+NPU 仿真，输出 `SOC_NPU_AOT_PASS` 和
`SOC_NPU_SMOKE_PASS`，NPU 接受 4 条命令并完成 3 个 DMA、1 个 Matrix 任务。
总周期为 265,579，相对上一版生成式入口的 270,349 减少 4,770 周期（1.76%）。
该用例只有 4 条命令，主要用于证明一次 doorbell 的系统闭环；命令规模增大后，
节省的 CPU MMIO、状态查询和 ACK 次数才会按命令数增长。

### 9.5 长静态程序与事件代际隔离

Program Sequencer 现把 `EVENT_REARM` 作为硬件程序屏障。它可以预取屏障命令，但在
提交前等待已有任务和待发 ACK 全部排空；屏障任务完成并 ACK 后才恢复后续取指。
该行为与传统 Runtime 的 host-sync 合同一致，同时不唤醒 CPU。普通任务仍保持
`MAX_OUTSTANDING` 窗口，不因支持屏障而退化成逐条串行。

编译器取消了静态 program 的 1,024 条人为上限，使用硬件已有的 32-bit 命令计数。
10-bit command ID 可在最多 32 个在途槽之外安全复用；1,032 条 RTL 回归已经验证
第一次回绕。Qwen 分组线性层因此可以先展开为长 cmd128 序列并由一次 doorbell
执行，不必等待新的 grouped-linear opcode 才能消除 CPU 逐 K-group 提交。后续仍需
把权重双缓冲、Matrix C 和 FP32MAC accumulator 的地址规划落到低层命令，才能减少
DDR staging 并达到每 token 50M cycle 门限。
