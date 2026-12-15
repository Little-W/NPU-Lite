# NPU DMA 访存专项优化记录

## 1. 记录范围

本记录说明 Direct Matrix 数据进入 NPU 前的编排方式及其访存影响，覆盖编译器、部署包、CModel、驱动、L1BUF 和 Matrix RTL。当前阶段处理两类开销：常量 B 权重在目标端重复整理，以及逻辑 M 小于 16 时 A 面板保存大量无效行。设计保持 16 个物理 PE、三种整数数据格式的每拍乘加数量和 100 MHz 频率目标不变。

本次修改适用于传统模型编译器、TVM 前端及 Qwen 部署导出器生成的全部 `DIRECT_GEMM`。手工编写的旧指令仍可使用原 128 byte A group，以免既有程序在未修改数据格式时产生错误结果。

## 2. 修改前的数据组织

Direct Matrix 每条指令计算一个不超过 16×16 的逻辑输出 tile。修改前，每个 K group 的 A 区固定占 128 byte，相当于为 16 个输出行各保留一个 64-bit root。该方式在 M=16 时结构直接，但 M=1、M=2 等解码形状会保存 15 行或 14 行无效数据。

旧目标程序还可能接收普通行主序 B。Runtime 需要扫描权重、补齐 K/N 尾部并生成 Direct B panel，造成以下开销：

- CPU 读取原始权重并写入临时区；
- NPU DMA 再从临时区读取相同权重；
- 每次启动重复执行可在模型编译阶段确定的工作；
- 临时区扩大工作集，减少单次可驻留的 N tile 数量。

## 3. 编译期 B 权重编排

常量 B 现于模型编译或部署包导出阶段完成以下操作：

1. 按数据格式确定每个 K group 的元素数，INT4、INT8、INT16 分别为 16、4、1；
2. 对 K 末组和 N 末 tile 的无效元素填零；
3. 按 K group-major、N tile-major 顺序保存 Direct B panel；
4. 为每个 Matrix 模板记录连续权重区间及其字节数；
5. 目标 Runtime 直接把连续区间交给 DMA，不再扫描或重排常量权重。

Qwen3-0.6B 的部署包以 tensor kind 6/7 保存 Direct INT8/INT4 权重。兼容的旧 tensor kind 2/4 仍可由现有程序读取，但新导出包不依赖目标 CPU 完成权重编排。

## 4. 紧凑 A 面板

编译器为全部新生成的 Direct 计划设置 `compact_a=1`。设当前命令的逻辑行数为 $M_t$，则每个 K group 的 A 字节数为：

$$
S_A=\begin{cases}
8M_t, & \text{INT4},\\
8\lceil M_t/2\rceil, & \text{INT8},\\
8\lceil M_t/4\rceil, & \text{INT16}.
\end{cases}
$$

INT4 每行保存一个 64-bit root。INT8 将相邻两行的两个 32-bit root 放入一个 64-bit word。INT16 将相邻四行的四个 16-bit root 放入一个 64-bit word。每个 16 行 tile 的首地址仍按 64 byte 对齐，L1BUF 保持 64-bit 字地址和现有 bank 选择规则，无需增加半字节寻址或真多端口 RAM。

RTL 通过命令 payload bit 1 和 Matrix descriptor bit 8 传递 `compact_a`。L1BUF 使用控制器给出的 A group 地址；Matrix 数据通路在接收面板后恢复各行 root。`compact_a=0` 时仍按旧的 128 byte group 工作。

## 5. 小 M 直接复用输入

packed INT4 的一行数据每 16 个 K 元素正好占 8 byte，与 M=1 的紧凑 A group 相同。当 `M=1`、K 为 16 的倍数、K 不超过单条 INT4 Direct 指令上限且输入区字节数完全一致时，编译器令紧凑 A 直接引用源输入，不再分配 work 区，也不调用 CPU pack。

其他动态行主序 A 仍由生成程序或兼容 Runtime 转换。后续 TVM 整模型代码生成应让前一个 NPU 算子直接写出紧凑 A，使模型内部的 Matrix 间衔接不经过 CPU。

## 6. 地址对齐与 K 分段

Direct 命令的 A、B、C 起始地址必须为 64 byte 的整数倍。紧凑 A 的 group 宽度随尾 M tile 改变，因此 INT4 的 K 分段不能固定使用 496 个元素。编译器按尾 tile 的有效行数计算可用分段对齐：

$$
G_{\mathrm{align}}=\frac{8}{\gcd(M_{\mathrm{tail}},8)},\qquad
K_{\mathrm{align}}=16G_{\mathrm{align}}.
$$

例如 M=33、K=600 时，最后一个 tile 只有一行。若按 496+104 分段，第二段 A 地址相对 tile 首地址偏移 248 byte，不满足要求。新编译器改用 384+216，三个 M tile 的第二段地址均保持 64 byte 对齐。该调整不增加 Direct 命令数量。

## 7. 存储量变化

表 1 给出三组代表性 A 面板尺寸。旧尺寸包括所有 16 行物理位置，新尺寸只保存当前逻辑行。

表 1  紧凑 A 面板存储量

| 数据格式与形状 | 旧尺寸 | 紧凑尺寸 | 减少比例 |
| --- | ---: | ---: | ---: |
| INT4，M=1，K=32 | 256 byte | 16 byte | 93.75% |
| INT8，M=1，K=19 | 640 byte | 40 byte | 93.75% |
| INT16，M=17，K=3 | 768 byte | 152 byte | 80.21% |

M=16 时，INT4 尺寸不变；INT8 和 INT16 分别缩小为旧尺寸的 1/2 和 1/4。Qwen 使用的一组 INT8 shape 在 1 MiB L1BUF 中可选择的最大列块随之变化：M=1 从 288 列增至 320 列，M=32 从 256 列增至 288 列，M=64 从 192 列增至 240 列。更大的列块可减少模板数、命令数和固定启动周期。

## 8. 已测结果

编译期 B 编排已在同一个 822,304,448-byte Qwen3-0.6B 模型包和同一裸机模板 smoke 上完成前后比较。结果见表 2。

表 2  Qwen 模板 smoke 的 B 权重编排结果

| 项目 | 旧 B 格式 | 编译期 Direct B | 变化 |
| --- | ---: | ---: | ---: |
| SoC 周期 | 3,528,175 | 2,790,481 | -20.91% |
| DDR 读次数 | 63,179 | 27,851 | -55.92% |
| 完成命令 | 61 | 61 | 不变 |
| DMA 完成 | 7 | 7 | 不变 |
| Matrix 完成 | 24 | 24 | 不变 |
| Complex 完成 | 8 | 8 | 不变 |

紧凑 A 修改完成了以下验证：

- 编译器全套 294 项通过，41 项因可选环境缺失跳过；
- CModel 43 项通过；
- 驱动的命令编码、TVM 调用、Direct panel 和 packed INT4 测试通过；
- Direct RTL 覆盖三种数据格式、M/N/K 尾块、C 续算和面板 backpressure；
- 无人为访存间隙时，各 Direct 用例的 `pe_steady_x1000=1000`；
- A/B backpressure 测试保持逐元素结果一致且无请求丢失。

紧凑 A 尚未取得新的整 SoC 周期和 DDR 计数，因此表 2 的 20.91% 周期减少只归因于编译期 B 编排，不能作为紧凑 A 的实测加速结果。紧凑 A 的整模收益需在 TVM 生成的完整模型程序完成后重新测量。

## 9. 与 TVM 整模型代码生成的关系

TVM 将整图分为 NPU 子图和 CPU `call_tir`。静态 AOT 现已为每个 NPU 子图写出模型专属的地址配置、cache 操作、命令 burst 和完成等待代码，并在同一个整模型入口中调用 TVM 生成的 CPU C 函数。轮询方式使用 `npu_drv_wait_task()`；中断方式调用平台等待回调，随后查询终态、清除中断并执行 `npu_drv_ack_task_wait()`。生成入口不链接通用 `npu_tvm_runtime`。

紧凑 A 和编译期 B 使生成代码不再包含权重整理循环。各 NPU 子图复用一个按最大子图需求分配的 256-byte 对齐 DMA arena，避免将每个子图的临时空间相加。若 NPU 子图的输出紧接下一个 Direct Matrix，后续仍需把前一输出地址直接指定为下一条指令的紧凑 A 地址；当前跨 NPU 分区边界仍会经过整模型工作区。只有无法由现有 NPU 指令处理的算子才生成 CPU C 调用，并在该位置插入必要的 cache 同步和任务完成等待。

模型专属入口已完成以下验证：

- 手工构造的 INT8 Matrix 与 CPU bias 混合图在 CModel 上逐元素一致，中断等待路径可完成提交、查询、确认和清理；
- 真实 TVM Relax 混合图生成的 CPU C、NPU 指令和整模型入口可联合编译运行；
- 相关 TVM 联合测试 48 项中 47 项通过，1 项因本机缺少可选 TFLite 依赖跳过；
- 最终可执行文件的未定义符号表不含 `npu_tvm_runtime`、TVM 或 `tvm-ffi`。

## 10. 后续测量

后续整模型测试应分别记录：

- 每 token 的 DDR 读写 byte 和有效 burst beat；
- A、B、C 的 DMA byte；
- CPU 权重整理和 A pack 的调用次数；
- 每个 Direct tile 的 panel 等待周期和 PE 发射周期；
- 每层的命令数、Runtime 启停次数及 CPU 等待周期；
- 轮询和中断两种方式的 CPU 退休指令数；
- 100 MHz 下的 TTFT、单 token 周期和 token/s。

验收时，常量 B 整理次数应为 0；纯 NPU 相邻算子之间的 A pack 次数应为 0；无外部访存停顿的 Direct 计算窗口内，PE 稳态发射率应保持 100%。

## 11. 复核命令

```bash
python3 -m unittest discover -s compiler/tests -t .
make -C cmodel test
make -C driver test
make -C rtl -j2 direct-array-test memory-test matrix-stream-test
```

以上命令验证软件格式、参考模型、驱动 ABI 和 RTL 数据通路。Vivado 面积与全核 100 MHz 时序由独立综合任务复核；本次访存修改在取得新的综合结果前不计入面积优化结论。

## 12. SoC 通用 DMA 与中断收敛

为禁止 CPU 执行大规模内存搬运，SoC 在 `0x8400_8000` 新增 APB 槽位 8。
通用 DMA 接受 64 bit 源/目的地址和 32 bit 长度，常规对齐路径每次搬运 8 byte，
未对齐首尾自动使用 4/2/1 byte 传输。NPU DMA 直接使用 Alkaid 互连 M2，通用
DMA 直接使用 M3，在 DTCM/DDR 目标端按 CPU、NPU、通用 DMA 的固定优先级仲裁；
这避免在 NPU M2 前增加一级仲裁与握手逻辑。NPU 原有控制口和 L1BUF 搬运语义
不变。当前硬件允许任意 byte 地址和长度，但不提供重叠区间的 `memmove` 语义。

CPU 仅写入 DMA 描述寄存器并等待完成。CPU DCache 为 write-through，互连在任一
DMA 的写响应握手时自动使其失效；编译器和平台层仍在缓冲区所有权切换前后发出
顺序栅栏。后续整模型代码生成按以下次序选择搬运方式：

1. 相邻 NPU 算子能够复用同一地址时直接零拷贝；
2. 涉及 L1BUF 的搬运使用 NPU DMA；
3. 普通系统内存到系统内存的大块搬运使用 SoC 通用 DMA；
4. CPU 只允许初始化寄存器、短标量参数和无法摊销 DMA 启动成本的小块数据。

PLIC 源也同步收敛：源 11 对应通用 DMA，源 12 对应整个 NPU。NPU 的三类原因
不再分别占用 PLIC 输入；统一 ISR 调用 `npu_drv_irq_status()` 读取
`IRQ_STATUS[2:0]`，完成处理后调用 `npu_drv_irq_ack()` 按位 W1C。这样保持错误
分类信息，同时减少 SoC 顶层中断端口和 PLIC 仲裁项。

本阶段验证结果为：通用 DMA 非对齐 37 byte 搬运及中断清除通过；裸机完整 SoC
测试又通过 APB→M3→DTCM 路径搬运 37 byte，并继续完成 NPU INT4 MatMul，输出
`SOC_GENERAL_DMA_PASS` 和 `SOC_NPU_SMOKE_PASS`。Alkaid 顶层和 NPU 集成顶层
Verilator lint 无错误，驱动测试通过。此时尚未取得新增逻辑后的 Vivado 面积和
100 MHz 时序数据。
## 13. 编译器生成模型的 DMA 搬运接口

生成式静态 AOT 路径通过 `npu_generated_model_platform_t` 的
`copy_memory` 和 `fill_memory` 回调描述内存搬运与初始化。模型专属 NPU
入口中的权重、输入、输出 staging，arena 清零，以及整模型调度中的 copy
step 均不再内联 CPU `memcpy`/`memset`。CModel 的回调执行等价主机内存操作并
统计调用次数；RV64 SoC 平台已把回调绑定到通用 DMA，从而使编译器生成代码与
具体 APB/AXI 地址解耦。通用 DMA 同时增加固定字节填充模式，arena 清零时直接
产生 AXI 写，不读取零源缓冲区。

裸机 tiny-AOT smoke 已从兼容 `npu_tvm_runtime` 入口切换为生成式整模型入口，链接
结果不包含该 Runtime。模型权重由链接脚本放入 M3 可访问的 DTCM 段，arena 清零、
权重、输入和输出 staging 都经通用 DMA 完成，NPU 自身的 L1BUF 搬运仍经 M2。
完整 SoC 仿真输出 `SOC_NPU_AOT_PASS` 与 `SOC_NPU_SMOKE_PASS`，总周期从先前的
313,982 降至 270,349，减少 43,633 周期（13.90%）。这个数字是小型单算子 smoke
的端到端结果，主要证明接口闭环，不能直接外推 Qwen token/s。

## 14. 固定记录 Gather 硬件化

Embedding 查表原先需要 CPU 读取 token 索引、计算权重地址并搬运一整行，既增加
CPU 指令，也使数据在 DDR 与 L1BUF 之间多走一遍。现已激活软件 opcode 11
`DMA_GATHER_ND`，内部 DMA opcode 为 `0x28`。128-bit 命令直接携带全局源
`AREF28`、L1 UINT32 索引表 `LREF16`、L1 连续目标 `LREF16`、1～256 的块数和
1～4096 byte 的记录宽度，不需要外部描述符。

硬件对每个索引执行 `src + index[i] * block_bytes`，随后沿用 DMA 已有的 64-bit
MIF→L1 快速通路。地址乘法由 13 拍移位加法完成，没有引入通用乘法器；索引只从
L1 读取一次。每条记录独立检查 DDR 地址范围，目标按记录宽度连续推进。数据内容
采用同 dtype 原始字节复制，因此可以直接搬运 packed INT4；记录含奇数个 INT4
元素时，由模型编译器在末尾补齐到完整字节。Qwen 静态计划把 embedding 在编译期
预量化为 INT16，运行时 Gather 不再执行 BF16→INT16 动态转换。

一致性实现覆盖 RTL、CModel、驱动既有 payload 编码器和传统汇编器；
`ISA_FEATURE[0]` 置 1；随着 Scatter 和 KV 窗口指令接入，当前完整功能值为
`0x63`。验证包括 CModel 43 项完整回归、
RTL control 回归、RTL lint，以及 DMA 引擎中两条索引按 `[2, 0]` 顺序读取记录的
功能测试。上述验证均通过。Gather 消除了单次查表中的 CPU 地址计算和大块搬运，
整模型 token 周期收益仍需在 Qwen 裸机程序接通后测量。

## 15. TVM Gather lowering 与 DDR 常量驻留

TVM 序列化后端现在识别 `relax.take`、`gather` 和 `gather_nd`，并在
`axis=0、batch_dims=0`、rank-2 常量表、rank-1 INT32 索引的受限语义下生成
高层 `Gather`。模型编译器根据表的末维和 dtype 静态计算 `block_bytes`，再生成
`DMA_GATHER_ND`；运行时只提供索引值，不计算地址、记录宽度或量化参数。

仅由 Gather 使用的常量被标为 DDR-only。常量仍保留在统一部署镜像中，但不占用
L1 地址，也不会生成整表 `__load_constant_N`。非流式调度先把输入索引搬入 L1；
有限 L1 调度则把 Gather 作为具有 DDR 源、L1 索引和 L1 目标的特殊 DMA 任务，
可复用已经装入的索引，并在结果最后一次使用后复用 L1 空间。INT4 表按行分别补齐，
因此奇数末维也不会导致下一条记录从半字节地址开始。

新增回归覆盖两项场景：2 个索引访问 packed INT4 表时生成 opcode 11，且表没有
L1 副本；三个 400,000-byte Gather 输出迫使编译器进入有限 L1 模式，三个任务仍
保持 DDR→L1 方向并只装入一次共享索引。TVM 后端 32 项测试和传统汇编器/Direct
调度 37 项测试均通过。

## 16. SoC 通用 DMA 的 AXI 突发化

初版通用 DMA 虽然已经把大块搬运从 CPU 循环中移出，但对齐路径仍按每 8 byte
分别发出一次 AXI 读地址和一次 AXI 写地址。数据总量不变时，这会让地址握手、
写响应和互连仲裁开销随数据量线性增长，无法充分利用 64-bit 数据通路。

当前实现把自然 8-byte 对齐的 copy 和 fill 合并为最多 16 beat、128 byte 的
AXI INCR burst，并在源或目的 4 KiB 边界处自动截断 burst。非对齐首尾仍使用
1/2/4/8 byte 单次传输，因此 APB 寄存器 ABI、任意 byte 地址和任意长度语义均
保持不变。copy 路径先把一个读 burst 放入 16×64-bit 同步简单双端口 RAM，再发出
对应写 burst；RAM 数据不复位并显式采用 distributed RAM，避免综合成 1024 个
带复位的数据触发器。fill 路径直接生成重复字节，无需读取源缓冲区。

专项 RTL 测试得到以下结果：

| 场景 | 读 burst | 写 burst | 结果 |
| --- | ---: | ---: | --- |
| 37 byte 非对齐 copy | 保持自动拆分 | 保持自动拆分 | 逐 byte 一致 |
| 29 byte fill | 0 | 自动拆分 | 逐 byte 一致 |
| 256 byte 对齐 copy | 2 | 2 | 逐 byte 一致 |
| 256 byte copy，源地址跨 4 KiB | 3 | 3 | backpressure 下逐 byte 一致 |

其中 256 byte 对齐搬运原来需要 16 次读地址和 16 次写地址事务，现在只需 2 次读
和 2 次写，地址事务总数从 32 降到 4，减少 87.5%。跨界用例从源地址
`0x0fc0` 开始，按 8、16、8 beat 拆成三个 burst，没有产生越过 4 KiB 的 AXI
事务。

完整 RV64 SoC smoke 同时通过通用 DMA、生成式 INT4 AOT 和 NPU Matrix 路径，
输出 `SOC_GENERAL_DMA_PASS`、`SOC_NPU_AOT_PASS` 与 `SOC_NPU_SMOKE_PASS`。
Alkaid 和集成顶层 lint 没有新增来自 DMA 的告警；日志中仍有 CPU 原代码的位宽、
匿名 generate 和 reset 同步属性告警，需要另行收敛。

该优化减少的是事务控制与仲裁开销，不会降低模型必须读取的权重 byte 数。当前
copy 采用“完整读入一个 burst，再完整写出”的保守流水，读写阶段尚未重叠；若后续
测量显示通用搬运仍占显著比例，可以用两个同规格 RAM bank 做 ping-pong，在不改变
软件 ABI 的情况下重叠第 N 个 burst 的写和第 N+1 个 burst 的读。Qwen 达到
2 token/s 仍需要继续消除整层 staging、实现跨算子地址直连，并降低 INT8 权重流量。

## 17. KV Cache 索引写回

新增软件字段 45、内部 opcode `0x29` 的 `DMA_SCATTER_ND`，用于把 L1 中连续产生
的记录写到 DDR 稀疏槽位。其 payload 与 Gather 共用一个全局 `AREF28`、L1 UINT32
索引 `LREF16`、L1 连续区 `LREF16`、块数和记录宽度。第 `i` 条记录从
`src + i * block_bytes` 读取，写到 `dst + index[i] * block_bytes`。因此 LLM
decode 只需更新 4-byte token position，K/V 向量无需 CPU 逐项复制或计算 DDR
目标地址。

RTL 复用 Gather 的索引读取、13-cycle 移位加法乘法和已有 DMA 数据通路。有限 L1
编译调度把连续源与索引自动装入 L1，同时保持稀疏目标的 DDR 地址属性。CModel 与
RTL 都用索引 `[2, 0]` 验证记录落点；Driver、汇编器、CModel、DMA RTL 和完整
control 回归通过。当前写方向仍采用单个 64-bit beat 的保守 AXI 事务，功能闭环后
将结合 per-layer 计数决定是否增加 L1→DDR burst 聚合。

## 18. SoC 性能仿真的 DDR 时序门禁

所有用于报告模型 token/s 的 RV64 SoC 仿真统一打开 `ENABLE_DDR_SIM=1` 和
`DDR_SIM_ENABLE_TIMING=1`。Verilator Qwen/Qwen2.5、LFM2 静态模型、通用 LLM 以及
VCS chat 测试台采用相同的行为级 DDR 参数：8 bank、8192-byte row、
`tRCD/tCL/tRP=6 cycle`；突发首拍按 open-page 的 row hit/closed/conflict 状态等待，
后续 64-bit AXI beat 以 `tCCD=1 cycle` 连续返回。每次仿真启动打印
`SOC_DDR_MODEL enabled=1 timing=1 ...`，使日志能够直接证明性能测试没有退回理想 RAM。

Qwen2.5 v9 staged SoC 的 **46,484,238 cycle、2.151268 token/s@100 MHz** 结果原本已在
上述 DDR timing 模式下取得；本次修改把此前仍关闭 timing 的其他 SoC 测试台统一到同一
配置，不改变该结果。该模型包含 bank/row/突发延迟，但不包含具体 FPGA 板卡 DDR PHY、
MIG 校准、刷新和板级争用，因此报告中仍须标为行为级 DDR 仿真，不能写成板上实测带宽。

## 19. Qwen2.5 完整静态图恢复 DMA/计算事件流水

完整静态图合并曾删除 composition 的 `depends_on` 并强制 ordered，使 profile/weight 双
bank 预取完全失效。现按 Decoder layer 和 LM Head segment 分配局部 event ID，在生命周期
末尾用 `EVENT_REARM` 回收后跨层复用。388-segment position-0 CModel 的 DMA active 和 DDR
读取量均未改变，DMA/计算 overlap 从 0 增至 1,684,227 cycle，总周期从 52,977,375 降至
51,317,372（-3.13%），输出逐 byte 相同。完整日志为
`.work/logs/qwen25_static_full_current388_pipeline_position0_20260911.log`。

该结果说明事件依赖恢复有效，但 44,318,846 个 DMA active cycle 中仍只有约 1.68M cycle
被计算覆盖；后续要从相邻 segment/投影的提前预取和 MQR1 参数压缩继续扩大重叠窗口。

## 20. MQR3 重量化参数单槽搬运

MQR3 针对对称 W4A8 grouped requant 删除 MQR2 中不再需要的 16-bit `weight_sum`、重复
marker 以及 multiplier 的 9 个低有效位，把每 16 路记录从 128 byte 压到 64 byte。
multiplier 采用 nearest-even 舍入后存 22 bit，硬件读取时左移 9 位；shift 存储范围为
23～38。编译器仅在 zero point、clamp、通道数和 `weight_sum` 满足该紧凑契约时生成格式，
无法表达的记录会直接报错。

在相同 position-0 完整图、streaming feeder 和投影事件流水上重跑得到：

| 指标 | MQR2 | MQR3 | 变化 |
| --- | ---: | ---: | ---: |
| weight/profile repack 镜像 | 272,051,712 B | 260,694,400 B | -11,357,312 B（-4.17%） |
| DDR read bytes | 269,798,016 B | 258,581,888 B | -11,216,128 B（-4.16%） |
| DDR transactions | 135,113 | 129,992 | -5,121（-3.79%） |
| DDR estimated cycles | 37,237,690 | 35,702,528 | -1,535,162（-4.12%） |
| DMA active | 38,054,220 | 36,519,058 | -1,535,162（-4.03%） |
| DMA/compute overlap | 7,354,108 | 7,346,886 | -7,222 |
| total cycles | 39,422,765 | **37,894,841** | -1,527,924（-3.88%） |

两版输出文件逐 byte 相同，说明周期收益来自参数搬运量下降。MQR3 日志为
`.work/logs/qwen25_static_full_mqr3_position0_recheck_20260911.log`，SHA-256 为
`94248d6c427268719f1b086934dd708d96595a5f036be0164beec843f2337b11`；同条件 MQR2
日志为 `.work/logs/qwen25_static_full_mqr2_prefetch_position0_recheck_20260911.log`，
SHA-256 为 `012b7ce1bc2c08c3aa4b574e4d84694ab74a1ad19e004b4c9eb357816af7103a`。

## 21. MQR4 静态 composer 的 layer-major KV 连续读取 ABI

为消除 decode 中随历史长度线性增加的 `COPY index + GATHER_ND` 短事务，静态
composer 的 KV ring 改用 `layer_major_token_interleaved_kv`：第 `l` 层、第 `t`
个 token 的相邻 K/V 记录地址为

$$
\operatorname{offset}(l,t)=(l\cdot C+t)\cdot512\ \mathrm{B},
$$

其中 $C$ 是 KV capacity。现有 `SCATTER_ND` 仍写入相邻 K/V 记录，因此不需要新
DMA opcode 或 CPU 搬运；读取端可以由一条 `COPY_1D` 将同一层连续 history 搬到
L1。1 MiB L1 的 history arena 固定为 `0xF0000..0xFFFFF`，容量 64 KiB，即 128
token 的 K/V 对。

生成器单测覆盖 position 0、16、1023：position 0 和 16 分别生成一条 resident
DMA；position 1023 被规划为 8 个 128-token QK 连续 burst 与 Softmax 后重读的 8 个
PV burst，共 16 条，每条不超过 64 KiB。这样长上下文增长按 128-token 边界增加，而
不是每个 token、每层增加 indexed transaction。

该布局已接入现有静态 composer 的短上下文路径，并通过 assembler 与 12 项 Python
单测。它是 MQR4 static command ABI 的访存基础；当前 MQR4 仍缺少 cmd128 Matrix
opcode/descriptor 和 RTL 同构 CModel 路径，故本节不将旧 MQR1/MQR3 CModel 周期作为
MQR4 性能结果，也不声称已完成 1024-token 全图执行。

长上下文进一步增加独立的 tiled Attention dependency planner。每个 QK chunk 的连续
`COPY_1D` 后接 `MATRIX_QK` 与局部 `SOFTMAX_STAT`；所有统计完成后才允许
`SOFTMAX_FINALIZE`，PV chunk 的连续 DMA 和 `MATRIX_PV` 依赖该 finalize。这样不会
在 MQR4 opcode 尚未落地时伪造 Matrix 指令，却已固定了静态 event 图的正确偏序。对
1024-token、8 B/cycle 的传输下界为 131,072 cycle（1 MiB K/V 读取两次）；该值不含
DMA 启动、DDR 仲裁、Matrix 或 Complex，不能用于 token/s 宣称。

为判定“一次读取”是否可行，composer 加入确定性 Python reference，验证在线 recurrence

$$
m'=\max(m,\max s),\quad
z'=z e^{m-m'}+\sum_i e^{s_i-m'},\quad
n'=n e^{m-m'}+\sum_i e^{s_i-m'}v_i
$$

与完整 materialized Softmax-PV 在 $10^{-13}$ absolute tolerance 内一致。该算法要求为每个
head 持久保存 running max、sum 和 64-lane numerator，并在 max 更新时缩放已有 numerator。
现有 `COMPLEX_STAT` 只有独立 SUM/MAX/SUMSQ，sliced Softmax 也不导出可供 PV 合并的
numerator state；所以当前 RTL 不具备一次 KV read 的正确实现。MQR4 static composer 在此状态
硬件化前必须采用 QK/PV 两次连续读取，不能以错误的单读路径换取带宽数据。

## 2026-09-12：在线 Softmax–PV 单读 KV ABI（与 MQR4 共存）

为避免长上下文 Attention 在 QK 统计后重读同一块 V，候选 Complex 指令
`ONLINE_SOFTMAX_PV` 以 L1 状态记录保存 running max、normalizer 与 64-lane PV
numerator。每个 128-token 块依次执行连续 KV `COPY_1D`、QK 和状态 UPDATE；FINAL
仅归一化 64 lane。位置 1023 的传输下界因此从 16 次 64 KiB 读取降为 8 次，即
`131072 → 65536` cycle（8 B/cycle，仅传输下界）。

主线 MQR4 已占用 Matrix command field 48，Complex `MIXED_FMA` 已占用 field 47/
semantic opcode `0x8f`；为避免冲突，本 ABI 固定为 command field **49**、Complex
semantic opcode **`0x90`**。MQR4 descriptor 的 summary stride 保持 **32 B**。在线
PV 的 256 B 是独立的 64×FP32 value-row 物理 stride，不能误作 MQR4 summary stride。

`src0` 是 raw-FP32 QK score，`src1` 是 256-B stride 的 raw-FP32 V 行，`dst` 是 64-B
aligned 320-B L1 状态。CModel 周期模型分别计入 score max/exp、旧状态重标定、每项
64-lane FMA 与 final divide；不以普通 elementwise Complex 周期替代。该 ABI 仍需 RTL
Complex controller/datapath 接入后才能用于 SoC 性能宣称。

## 22. MQR4 宽累加结果驻留 L1

MQR4 v2 原图在每个 16-column tile 的 `ACCUM` 后把 128-bit 宽累加结果和公共移位
写回 DDR，`REDUCE` 后再读回给 `FINAL`。Qwen2.5 decoder 的最大输出宽度为 4864，完整
宽累加数组、shift 和 summary 合计约 92 KiB；加上 K=896 的 source/codes、单 tile 权重
和 profile 后，峰值仅 105,156 B，远小于 1 MiB L1。因此 decoder Linear 改为按全局
column offset 保存宽累加结果和 shift，跨 `ACCUM/REDUCE/FINAL` 一直驻留 L1。LM head
的 N=151936 超过容量，继续使用原 tile-local DDR spill，不改变其可执行范围。

24 层、168 个 decoder Linear 的静态 MQR4 图结果为：

| 指标 | 修改前 | L1 驻留后 | 变化 |
| --- | ---: | ---: | ---: |
| 总命令数 | 171,758 | 95,726 | -76,032（-44.27%） |
| DMA 命令数 | 133,392 | 57,360 | -76,032（-56.999%） |
| DDR 宽累加/shift 流量 | 10,340,352 B | 0 B | -9.861 MiB/token |
| decoder Linear 峰值 L1 数据 | tile-local | 105,156 B | 仍小于 1 MiB |

真实 `model.layers.0.self_attn.o_proj`（K=896、N=896、非零稀疏输入）的 Q25M4S1
CModel 包由 509 条命令缩减为 285 条；模型周期从 416,922 降至 117,770，减少
299,152（-71.75%）。896 个 INT16 输出和动态 output scale 与独立标量 golden 仍逐位
一致。该数据只代表一个真实 Linear；完整 token 还需计入其他 Linear、Complex、Attention、
KV cache 和调度重叠，不能据此单独宣称达到最终 token/s。

## 23. DDR→L1 双 AR lookahead 合同与并发边界

DDR→L1 连续快路径已经实现一条 following-burst lookahead：当前 burst 的 R 数据流入
两项返回 FIFO 时，DMA 可以提前提交下一笔合法 AR。两笔请求使用同一 AXI ID `0`，因此
返回仍按请求顺序；datapath 只在两笔 burst 全部写入 L1 后一次推进实际完成 beat 数。
下一笔 burst 会重新检查 row、source/destination region 和 4 KiB 页边界，不能把跨边界
流量错误合并。硬件最多保存当前和下一笔两个 burst，第三笔请求必须等待。

本轮补齐了此前缺少的并发门禁，并修复一个同拍边界：MIF arbiter 在接受第二笔 AR 的同一
周期也可能消费第一笔 R。原来两个非阻塞赋值会让 response decrement 覆盖新 burst 的 beat
增量，极端情况下会提前释放 response owner。现在同拍请求/响应用一次净增量更新
`responses_remaining`。回归明确在**任何 R 返回前**接受 `4-beat + 3-beat` 两笔 AR，逐拍核验
七个返回数据的顺序和两个 `RLAST` 边界；另一个 arbiter 用例覆盖第二笔请求与第一拍 R 同拍，
并证明 program client 在四拍全部返回前无法抢占 owner。读事务结束后的单拍写仍按原顺序完成。

CModel 精确周期测试把相同 1024-byte payload 的 `max_outstanding=1` 作为串行基线，确认只在
descriptor 与 MIF 都允许至少两个 outstanding 时应用双 AR 公式：

| burst 上限/地址 | 串行 AR | 一条 lookahead | 减少 |
| --- | ---: | ---: | ---: |
| 64 beat，4 KiB 对齐 | 143 cycle | **137 cycle** | 6 cycle |
| 16 beat，4 KiB 对齐 | 179 cycle | **155 cycle** | 24 cycle |
| 64 beat，从 `0xff0` 起、跨页 | 149 cycle | **143 cycle** | 6 cycle |

完整 position-0 历史基准保持输出 token `49653` 和输出 SHA-256
`ad96433c7fc22b2b41436617a2185a32e7a7ae6c2474bebb371cb25cb8a139af` 不变，总周期由
37,802,703 降为 36,144,657，100 MHz 估算由 2.645313 提升到 2.766661 token/s。该数字来自
旧 MQR3 图，只证明 DMA 合同的正向收益；MQR4 全图仍须单独重新测量，不能沿用这个 token/s。

这项修改没有改变 AXI AW/W/B 端口或写事务数值语义，但当前 `npu_axi_mif_master` 的单一事务
状态机仍会在活动读期间拒绝写请求。因此现状不能表述为“同一 MIF 上读写真正同时进行”；若
MQR4 要把结果写回与下一块权重读取完全重叠，后续仍需拆成独立读/写请求队列及 response owner。

## 24. MQR4 profile v3：无损减半参数搬运

MQR4 的 Q31 scale 来自规范化 FP32，实际 v20 profile 的 multiplier 均满足最高位固定为 1、
最低 7 bit 为 0；同一 tile 的 shift span 不超过 8。v3 用 header 保存 base shift，每个 4-byte
entry 保存 23-bit multiplier residue、4-bit signed zero point 和 4-bit shift delta，RTL 每个
64-bit L1 response 解码两列。它保持 W4 code/zp、24-bit scale 有效精度、common-exponent
宽累加和末端一次 RNE 不变。

| 项目 | legacy v2 | compact v3 | 变化 |
| --- | ---: | ---: | ---: |
| profile entry | 8 B | 4 B | -50% |
| 16-column/group L1 response | 16 beat | 8 beat | -50% |
| v20 首 token profile DDR bytes | 32,696,832 B | 17,260,544 B | -15,436,288 B |
| 8 B/cycle 理想传输周期 | 4,087,104 | 2,157,568 | -1,929,536 |

compiler、assembler、driver、CModel 和 RTL 已使用同一 `profile_entry_bytes=4` 合同；测试发现并
修复了 composer 生成 v3 payload、assembler 却仍按 8 B 计算 tile offset 的跨层错误。独立真实
Linear 包执行 15 条命令、2,640 cycle，compact-v3 与标量 golden 逐 bit 一致；CModel 44/44、
driver、compiler focused 和 RTL profile stream 均通过。

该改动只减少 profile 流量。当前 MQR4 runtime 已把 tile 计算与下一 tile weight/profile 预取放进
同一调度窗口，但 activation DMA、dynamic A8、首 tile weight/profile、REDUCE、FINAL、bias DMA
及 FP32 epilogue 仍串行。基于旧完整首 token 的乐观下界只有 2.410 token/s，说明达到 2.7 token/s
还需将这些阶段组成跨 tile/跨 Linear 的事件流水，并在 AXI MIF 中实现独立读写通道。DDR 90%
与 Matrix/Complex 95% 必须用带 DDR timing 的方向性 active-cycle 计数器验收，不能用 payload
字节减少比例代替。

## 25. 八 burst 有序读窗口

四项 AXI ID-0 读请求环继续扩展为八项；返回顺序和 DMA owner 语义不变。RTL 用例在任何
R 数据到达前接受八个 burst，并在首 burst 释放槽位后补入第九个请求。CModel 时序合同同步
采用 `min(descriptor_outstanding, mif_outstanding, 8)`；完整 44 项回归、MIF 两项定向回归与
memory smoke 全部通过。

Qwen2.5 v20 compact-v3 的 position-30 decode 保持 265,470,976 B DDR read，DMA active 从
36,040,146 降到 **35,405,070 cycle**；有效 64-bit 读带宽由 92.07% 提升到
**93.73%**。program cycles 从 38,641,343 降到 **38,011,623**，100 MHz 推算由
2.5879 提升到 **2.6308 token/s**。因此 DDR 90% 阶段门槛已经满足，但 token/s 仍低于 2.7；
剩余约 0.975M cycle 主要需要通过跨 Linear 的命令波前和 Matrix/Complex 尾部重叠回收。

资源代价经 `xc7a200t-3`、10 ns、0.2 ns uncertainty 的 OOC 量化：MIF master 为
**597 LUT / 774 FF / WNS +2.105 ns**，arbiter 为 **211 LUT / 19 FF / WNS +5.751 ns**；
相对四项窗口合计增加 126 LUT、203 FF。当前读写仍互斥；后续全双工必须拆分读写请求队列、
响应 credit 和 owner，不能仅靠继续增加读 outstanding 得到。

## 26. MQR4 宽累加状态 64-bit 紧凑 ABI

descriptor v3 将 MQR4 每输出列的外置 common-exponent state 从“low64 + 符号扩展 high64”
收缩为一个 signed 64-bit beat。编译器按 8 B/列分配 L1 resident/spill 区，RTL ACCUM 只写
low64，FINAL 只读 low64；旧 descriptor v2 的 16 B/列格式继续兼容。真实 profile 的范围证明
和运行时越界拒绝共同保证该变化不会把 128-bit 数值静默截断。

16 列 RTL 微基准中，ACCUM 的状态写回减少 48 cycle，FINAL 的状态读取减少 48 cycle；两端
均为每列 3 cycle。完整 Qwen2.5 decode 中，流水重叠后净减少 **1,378,080 cycle**，程序周期
从 38,011,623 降为 **36,633,543**，达到 **2.7297 token/s**。DDR payload 没有变化：仍读取
265,470,976 B，DMA active 为 35,405,070 cycle；收益来自 L1 状态访问和 Matrix 控制尾部缩短。

按完整程序周期计，DDR 有效吞吐为 **7.247 B/cycle（90.58%）**；按 DMA active 区间计仍为
7.498 B/cycle（93.73%）。前者用于全 token DDR 利用率门禁，后者用于读引擎自身效率诊断。
当前 decode 没有 DDR write，因此这项结果不能验证读写全双工。后续必须在含 KV/result writeback
的 SoC workload 上验证独立 AR/R 与 AW/W/B 队列，并继续以方向性字节和 active-cycle 计数器验收。

## 27. Compact-v3 奇数列 profile 的 group beat 对齐

MQR4 profile 的两个 4-byte entry 共用一个 64-bit L1 response，但每个 weight group 是独立的
读取序列。若 tile 列数为奇数，上一版 packer 会把下一 group 的首 entry 紧接到上一 group 的
末 entry，导致两者共享一个 beat；RTL 按 group 地址递增时则会跳到下一 beat。`N=17` 的一列尾
tile 因此读错 group 1 multiplier/zero/shift。

新 ABI 在每个奇数列 group 尾部增加一个 4-byte 零填充，group stride 为

$$
B_{profile,group}=8\left\lceil\frac{N_{tile}}{2}\right\rceil .
$$

编译器 packer/allocator、assembler 边界检查、driver 常量、CModel entry 寻址、RTL descriptor
与 controller 长度检查及 SoC 装载程序已经统一使用该公式。`K=256,N=17` fixture 的 profile
由错误的 264 B 修正为 **272 B**，仅增加两个 group 各 4 B 的必要填充；wide spill 同时按 v3
从错误的 272 B 修正为 **136 B**。带 DDR timing 的 SoC 执行 15 条命令后 17 个输出逐字节匹配
golden，日志为 `.work/logs/qwen25_soc_mqr4_v3_ddr_timing_20260913.log`。

该用例测得 `dma_matrix_overlap_cycles=0`。这不是硬件并行能力的正向结果，而是下一步编译器
调度需要消除的串行证据：完整模型应预填充命令 FIFO，以事件依赖约束真实数据边，同时让下一
tile/Linear 的 DDR read 与当前 Matrix/Complex 执行重叠。

## 28. MQR4 激活组和跨输出 tile 驻留

同一 Linear 的所有 N tile 使用同一条 per-token A8 activation。旧控制器每个 tile 都重新读取
每个 128-element group 的 A8 数据并计算 $\sum_i q^A_i$，仅用于 affine W4 zero-point 修正；
Direct 阵列随后又读取相同 A 数据完成实际 MAC。新控制器在 `first_tile` 时把每组 INT32 和写入
64×32-bit 简单双端 RAM，后续 tile 在 K 相同且 `first_tile=0` 时直接读取。`first_tile` 是编译器
显式给出的 Linear generation 边界，因此 L1 地址复用不会误命中旧模型数据。

`K=256,N=17` RTL 对照中，首个 16-column ACCUM 保持 **653 cycle**；第二个 1-column 尾 tile
从基线 **470 cycle** 降为 **376 cycle**，减少 94 cycle（20.0%）。请求计数证明尾 tile 仍保留
Direct MAC 必需的 32 个 A 请求周期，同时消除了另 32 个只服务组和的请求周期。MQR4 execute、
profile stream 和 group pipeline 回归通过。

`xc7a200t-3`、10 ns、0.2 ns uncertainty 的 fresh Matrix OOC 为 **76,324 LUT、60,826 FF、
5 RAMB36、1 RAMB18、46 DSP，WNS +0.355 ns**。相对 compact-wide 基线增加 496 LUT、29 FF
和 1 RAMB18，时序裕量不变。该缓存减少的是 L1 重读和 Matrix 尾部周期，不直接减少 DDR bytes；
完整模型收益仍需在 CModel 估算器同步该驻留合同后复测。Matrix 面积仍超过 60k LUT，后续面积
压缩不能删除这项已验证的数据复用语义。

## 29. 静态 MQR4 尾处理三引擎波前

24 层静态图补齐与 native runtime 相同的奇偶 FINAL、widened 和 FP32 output buffer，并用事件
表达跨两 tile 的最后读者寿命。数值输出保持 token `51080` 不变；总周期由 38,831,647 降到
**37,222,519**，DMA/计算重叠由 15,580,804 增到 **16,701,652 cycle**，Matrix/Complex
首次得到 **486,696 overlap cycle**。DDR read 和 DMA active 分别保持 260,993,216 B 与
35,254,414 cycle，说明 4.14% 收益来自隐藏尾处理延迟，没有删除搬运或改变 DDR 模型。

DMA 活跃窗口带宽为 **7.403 B/cycle（92.54%）**；按整 token 墙钟为
**7.012 B/cycle（87.65%）**。后者仍未达到整程序 90%，而当前 workload 没有 DDR write，
因此也不构成全双工验收。全双工仍须拆分 MIF 的 AR/R 与 AW/W/B owner、响应 credit 和 DMA
上下文，并在含 KV/result writeback 的 DDR timing SoC 程序上测量。

## 30. 无 bias Linear 的按层零向量驻留

Qwen2.5 每层的 `o_proj/gate_proj/up_proj/down_proj` 均无 bias。静态 MQR4 epilogue 过去仍把
每个输出 tile 的零 bias 声明为 DDR 输入，使 FP32 MAC 产生大量 64 B 短读。新布局在 L1
`0xF19C0` 保留 64 B 零向量：每层 `o_proj` 通过一次 DMA 装入，随后 gate/up/down 复用；真实
有 bias 的 Q/K/V 保持原路径。L1 最大声明地址仍为 990,272 B，满足 1 MiB 物理容量。

完整 24 层 CModel 的数值输出保持 token `51080`。DDR read 从 260,993,216 B 降到
**259,888,832 B（-1,104,384 B）**，DDR transaction 从 172,562 降到
**155,851（-9.68%）**，DMA active 从 35,254,414 降到 **35,047,966 cycle（-0.59%）**。
DMA 活跃窗口吞吐由 7.403 提高到 **7.415 B/cycle（92.69%）**；按完整 token 周期则为
6.982 B/cycle（87.28%），仍未达到 90%。

总周期只从 37,222,519 降到 **37,220,503**，因为 `dma_compute_overlap` 同时减少 206,112
cycle。由此确认短事务删除本身不足以提高端到端吞吐；下一阶段必须让常量/下一投影预取保持在
当前 Matrix/Complex 计算窗口内。整图无依赖常驻候选造成第 0 层数值损坏，已拒绝。验证日志为
`.work/logs/qwen25_static_full_mqr4v3_wave_layer_constants_run_20260913.log`。

## 31. 无 bias 尾处理删除零预装与目的读取

无 bias MQR4 tile 不再先把零向量搬入 FP32 output buffer。新增的
`COMPLEX_FP32_MUL_SCALE` 在 FP32 MAC stream 内把目的输入隐式设为零，编译器删除对应 DMA
预装、L1 零 scratch 和跨 tile ready 依赖。完整 24 层图减少 **51,000** 条命令，输出 token
保持 `51080`；程序周期由 37,220,503 降到 **37,144,159**。DMA active 由 35,047,966
降到 **34,597,774 cycle**，DDR transaction 由 155,851 降到 **155,281**，DDR read 为
259,887,296 B。

DMA 活跃窗口吞吐提高到 **7.512 B/cycle（93.90%）**，但完整程序仍只有
**6.997 B/cycle（87.46%）**。这说明读引擎自身已经越过 90%，当前 90% 全程序目标要靠回收
层间和尾部约 1.049M 个无 DDR 传输周期，而不是继续删除少量零数据。下一步调度应把下一
projection 的权重预取跨过当前 Matrix/Complex 尾处理，并把最后 lm_head 的前后处理与 DMA
波前重叠。验证日志为 `.work/logs/qwen25_static_full_fp32_mul_scale_run_20260913.log`。

## 32. 用批量 Event 换代回收非 DMA 墙钟间隙

`EVENT_REARM_RANGE` 没有改变 DDR 字节数和 DMA 本体：完整 24 层图仍读取
259,887,296 B，DMA active 仍为 34,597,774 cycle，DMA 活跃窗口有效带宽保持
**7.512 B/cycle（93.90%）**。它把 127,816 条逐项 rearm 合并为 604 条范围指令，使总周期
由 37,144,159 降到 **37,017,551**；按完整 token 墙钟计算的有效载荷带宽因而从
6.997 提升到 **7.021 B/cycle（87.76%）**。

本结果说明静态控制开销已经足以影响 2.7 token/s 边界，但 DDR 整程序 90% 目标仍未完成。
按 8 B/cycle 峰值计算，当前周期还需减少约 **922,093 cycle** 才能达到 90%；后续收益必须
来自下一 projection 权重/profile 预取、KV/result 写回与读取并行，以及层尾/lm_head 波前，
不能把 Event 控制压缩解释为 DDR bytes 已经减少。实测日志为
`.work/logs/qwen25_static_full_rearm_range_build_run_20260913.log`。

## 33. MQR4 profile 按 Linear 整段常驻

旧图把同一 Linear 的连续 compact-v3 profile 切成多个输出 tile 的短 DMA。新 lowering 在
生成阶段先证明 profile DDR 区间稠密连续，再发出一次整段 DDR→L1 copy；全部 tile 通过地址
别名读取同一 L1 常驻副本。首 tile 的 Matrix 和第二个 weight ping-pong refill 都显式等待
profile ready，避免仅凭命令顺序形成数据竞争。L1 常驻窗口为 `0x53000..0x9ffff`，最大实际
对象 155,648 B，仍满足 1 MiB 容量。

完整 24 层静态 CModel 的 DDR payload 保持 **259,887,296 B**，profile DMA 命令收敛为每个
Linear 一条，共 168 条；DDR transaction 从 155,281 降到 **139,233（-10.33%）**，估算
DDR 周期从 33,718,988 降到 **33,246,620**。总周期从 37,017,551 降到
**36,451,415**，按完整 token 墙钟计算的 payload 带宽从 7.021 提高到
**7.130 B/cycle（89.12%）**；DMA 活跃 DDR 窗口为 **7.817 B/cycle（97.71%）**。

距离整程序 90% 目标只剩约 **355,957 cycle**，但当前静态 workload 仍没有 DDR write，
所以不能据此宣称读写全双工完成。下一步应从层尾/lm_head 的无传输窗口和下一 Linear 权重
提前预取中回收剩余间隙，并在含 KV/result writeback 的 DDR timing SoC 测试中单独验证
AR/R 与 AW/W/B 并行。数值输出保持 `51080`，因此该优化没有新增误差；现有高精度门禁失败
仍需由 v20 数值合同同步解决。

## 34. 静态图物理区间重读审计与 COPY 元素计数修复

为区分“DDR 活跃时带宽高”与“整个 token 内持续有有效数据传输”，新增
`soc/tools/analyze_qwen25_ddr_traffic.py`。工具逐条解析静态图的 DMA 操作，按源张量数据类型
把 `COPY_1D.count` 从元素数换算为字节数，跟踪 `SET_WEIGHT_WINDOW`/`SET_KV_WINDOW`，并对
每个物理窗口分别计算传输区间并集。它同时把命令流和 MQR4 外置 descriptor 计入 SoC 读流量，
因此可以和 RTL 的 DDR 计数器闭合，而不再用权重文件大小近似总流量。

对既有 SoC 实包 `qwen25_static_full_position0_qlt1_reload_v2_20260913` 的审计结果为：显式 DMA
读取 260,031,040 B，命令流 1,294,368 B，descriptor 9,799,680 B，预测总读取
**271,125,088 B**，与 DDR timing RTL 实测完全相同。247,014,656 B 权重载荷的物理区间并集
也为 247,014,656 B，说明 15 个 weight window 内没有权重重读。发现的重复区间只有
172,608 B，全部位于 KV/参数窗口；另有 13,632 B 是越过声明对象尾部、但没有和其他对象重叠
的无效读取。

根因是 145 条聚合参数搬运以及 24 条 KV history 搬运把“字节数”直接写入 `COPY_1D.count`，
同时源/目的仍声明为 INT16 或 INT32。由于该字段的 ABI 单位是元素，实际搬运量被扩大 2 倍或
4 倍。修复后，聚合原始记录通过 INT8 byte-view 搬运，typed alias 只供 Norm、Attention、
requant 和 FFN 消费；KV history 同样使用 INT8 byte-view。编译器新增静态门禁：任一
`count × dtype_bits` 超过源或目的 `region_bytes` 都立即拒绝导出。

新包的区间审计结果为：显式 DMA 读取 **259,844,800 B**，物理唯一区间同为
**259,844,800 B**，重复读取 **0 B**，宽类型越界 **0 B**；含命令和 descriptor 的预测 SoC
总读取为 **270,938,848 B**。相对旧包减少 186,240 B，按 64-bit 满带宽最多只节省 23,280
cycle，因此这是必要的正确性修复，但不是 DDR 57% 到 90% 的主要性能来源。新包 CModel 输出
token 保持 `99771`，周期为 **36,510,565**，对应 100 MHz 下 **2.739 token/s**；日志为
`.work/logs/qwen25_dma_count_fix_cmodel_20260913.log`，机器可读审计为
`.work/logs/qwen25_dma_count_fix_ddr_audit_20260913.json`。

既有 DDR timing SoC 实测为 59,323,034 program cycle：DDR read 271,125,088 B、MIF active
36,674,416 cycle、请求间 idle 22,496,306 cycle。活跃窗口读利用率为 **92.41%**，但按完整
token 墙钟仅为 **57.13%**。这证明当前主要问题不是 DDR 返回阶段吞吐不足，也不是权重物理
重读，而是计算、窗口切换、程序/descriptor 供给及层尾阶段没有持续产生可与计算重叠的 DDR
请求。按新包 270,938,848 B 计算，完整 token 达到 90% 的周期上限为 **37,630,396 cycle**；
该门槛比 2.1 token/s 的 47,619,048 cycle 更严格。

RTL 读写并行审查也确认当前尚未实现全双工：`npu_axi_mif_master` 用一个状态机在
`MIF_READ_*` 与 `MIF_WRITE_*` 间互斥，`npu_mif_arbiter` 只保存一个 `active_q/owner_q`，写请求
必须等有序读窗口完全排空。首 token 只有 12,288 B 写流量，因此仅拆分写通路对本次首 token
收益很小；长上下文 KV/result 写回仍需独立 AR/R 与 AW/W/B 队列、独立响应 credit 和 owner，
并通过同周期 read/write active 计数器验收。下一阶段先以带 DDR timing 的新 SoC 包测量
MIF-idle 与 DMA/Matrix/Complex 各 active 组合，再针对占比最大的无请求窗口做跨 Linear 预取和
层尾波前，目标是整 token 有效 DDR payload 利用率不低于 90%。

## 35. 按执行顺序单调排布权重窗口

混合镜像原先用按对象大小降序的 first-fit packing，虽然把离线镜像空洞压到约 640 KiB，却让
运行中的 168 个 decoder Linear 和 LM-head segment 在 weight window 间反复跳转。既有静态图
因此包含 **117 条 `SET_WEIGHT_WINDOW`**；该指令必须等待有序读取窗口排空，形成无法被后续
DMA 隐藏的硬屏障。该问题不会表现为同一物理权重被重读，但会降低整 token 的请求连续性。

新布局按 decoder Linear 索引和 LM-head segment 索引顺序单调放置，只在当前 16 MiB window
剩余空间不足时进入下一 window。247,014,656 B 有效权重载荷保持不变，实际占用 16 个 window，
执行中的 window 转换只有 15 次；加上程序结束恢复 window 0，静态图只需 **16 条窗口设置
指令**。总命令数由 80,898 降到 **80,797**。代价是共享镜像末地址增至 268,253,504 B，
离线 padding 为 21,238,848 B；这些 padding 不产生 DDR DMA 流量，且镜像仍满足 256 MiB
寻址上限。编译器 manifest 增加 `execution_order_monotonic` 布局标记，单元测试要求 window
编号单调且转换次数严格为 `window_count-1`。

完整 CModel 门禁输出 token 仍为 `99771`。周期由 byte-count 修复基线 36,510,565 降到
**36,385,997（-124,568，-0.34%）**，命令/descriptor/显式 DMA 的预测 DDR 总读取为
**270,937,232 B**，有效载荷不变且物理区间重读仍为 0 B。日志为
`.work/logs/qwen25_execution_order_weights_cmodel_20260913.log`，机器可读审计为
`.work/logs/qwen25_execution_order_weights_ddr_audit_20260913.json`。

该结果说明消除 101 个窗口屏障是低风险正向优化，但不足以单独闭合 90% 目标。剩余主要空洞
仍位于每层 MQR4 `REDUCE/FINAL`、重量化尾部和下一 Linear 尚未发起读取的阶段；后续必须让
下一组可安全覆盖的权重/profile 预取跨越这些阶段，并提高 MQR4 末端的列吞吐。带 DDR timing
的 SoC 对照仍以整 token `payload_bytes/(program_cycles×8)` 为唯一利用率结论。

## 36. 跨 Linear 的双 panel 与 profile 尾部预取

MQR4 的 L1 生命周期审查确认：一个 Linear 的最后一条 `ACCUM` 完成后，两个 weight
ping-pong bank 和 resident profile 区已经没有读者；后续 `REDUCE`、`FINAL` 和 Complex
epilogue 只使用 state、wide accumulator、shift、summary、output scale 和输出 scratch。旧图却
把下一 Linear 的全部起始 DMA 串在前一 Linear 的最终输出之后，使每层七个 Linear 之间出现
重复的无 DDR 请求尾部。

新调度以“前一 Linear 最后一条 `ACCUM` 完成”为显式释放事件，把下一 Linear 的
`weight_0`、完整 resident profile 和 `weight_1` 搬到前一条 `REDUCE` 之前。三个 DMA 保持
严格链式依赖，分别填充两个 panel bank 和 profile 区；下一 Linear 的 state、共享 A8 codes、
动态量化及首条 Matrix 仍留在原位置，必须等待前一输出与本次预取同时完成。相同转换覆盖层内
Q→K→V→O→gate→up→down 以及相邻层 down→Q，共 **167 个 Linear 边界**。这既避免覆盖仍在
使用的定点状态，也让较长的 FINAL/FP32/F2I 尾部成为权重读取窗口。

完整 24 层 CModel 输出 token 保持 `99771`，DDR 显式读取保持 **259,844,800 B**，物理区间
重读保持 **0 B**，命令数保持 80,797。总周期由执行顺序布局基线 36,385,997 降到
**36,039,053（-346,944，-0.95%）**，DMA/计算重叠由 16,202,604 增至
**16,600,783 cycle**；100 MHz 吞吐由 2.7483 提高到 **2.7748 token/s**。按完整 CModel
周期和 64-bit 总线计算的显式载荷利用率为 **90.13%**，首次超过 90% 软件调度门槛。日志为
`.work/logs/qwen25_cross_linear_prefetch_cmodel_20260913.log`，区间审计为
`.work/logs/qwen25_cross_linear_prefetch_ddr_audit_20260913.json`。

这个结果不能替代 SoC DDR timing 验收：CModel 的 DDR 延迟估算为 33,195,644 cycle，而真实
SoC 还包含逐请求时序、命令 feeder 和窗口屏障。新的数值 SoC 包必须在相同 DDR 配置下与
byte-count 修复、执行顺序布局两条基线并行比较；只有 RTL `ddr_read_bytes/program_cycles/8`
达到 90%，且输出 token 与 `99771` 一致，才算完成整 token DDR 利用率目标。

## 37. 跨 Linear 预取的 SoC DDR timing 实测

跨 Linear 双 panel/profile 预取候选已在完整 RV64 SoC、DDR timing 打开的 Verilator 平台完成
一个数值 token。程序共执行 80,797 条 NPU 命令，输出 token 为 `99771`，与 CModel golden
一致；被测包 SHA-256 为
`8c0c6a8536a80820418d7b846eaf8c928a8a2e403d1840a5465f42b683b18940`。有效 token 区间为
**55,825,340 cycle**，100 MHz 下只有 **1.7913 token/s**，已经超过 2.1 token/s 所允许的
47,619,048 cycle 上限 **8,206,292 cycle（17.23%）**。完整日志为
`.work/logs/qwen25_cross_linear_soc_ddr_resume_20260914.log`，其 SHA-256 为
`852646b02a169551ea63bc40f311eab6d8ef532e1f05261b3a01c51d9276b048`。

本次 RTL 实测读取 270,937,232 B，与静态区间审计预测一致；weight/KV/程序/descriptor 均未
发现物理区间重读。因此，低吞吐不能归因于重复搬运。关键利用率如下：

| 指标 | 实测 | 目标/含义 |
| --- | ---: | --- |
| DDR payload beat / token cycle | **60.66%** | 目标 90%，未通过 |
| 有效 DDR 带宽 | **485.33 MB/s** | 64-bit、100 MHz 理论 800 MB/s |
| MIF active / NPU session | **65.88%** | 返回或协议正在活动 |
| MIF inter-request idle / session | **33.84%** | 18,878,597 个无下一请求周期 |
| Matrix PE active / available slot | **98.812%** | 目标 95%，通过 |
| DMA/Matrix overlap / Matrix active | **90.86%** | 大部分 Matrix 已被 DMA 覆盖 |

同一图的 CModel 为 36,039,053 cycle，而 SoC 多出 **19,786,287 cycle（54.90%）**；该差值
与 18,878,597 个 MIF 请求间空闲高度接近。要达到 2.1 token/s，至少要回收 8,206,292 cycle，
相当于消除现有请求间空洞的 **43.47%**。因此下一轮不再削减 PE 或继续压缩已无重读的权重
载荷，而是优先处理命令 feeder、依赖头阻塞、LM-head segment 边界和 Matrix/Complex 尾部没有
及时发起下一笔 DDR read 的问题。90% 整 token DDR 利用率仍是更严格门禁；达到该门禁时，
270,937,232 B 的理论传输周期约为 37.63M cycle。

## 38. Q/K 原位重量化流水消除 DDR 请求间计算空洞

逐任务时间线确认，当前最大的一类非 DMA 空洞来自每层 Q/K 输出后的原位 INT16→INT16
`REQUANTIZE`。这些命令不增加 DDR 字节，但旧地址路由把完全同址的安全操作判为重叠，迫使
每层三条 256-element Q 分片和两条 128-element K 分片走标量控制器。在 packed 流只开放
“相同基址、相同总字节数”的严格原位合同后，长分片由 4,041 降至 790 cycle，短分片由
2,121 降至 406 cycle；24 层合计回收 **316,392 cycle**。

完整 MQR4 token 的结果如下，DDR 传输量和 transaction 数均未改变：

| 指标 | 修改前 | 原位 packed 流 | 变化 |
| --- | ---: | ---: | ---: |
| 总周期 | 37,044,999 | **36,728,607** | **-316,392（-0.854%）** |
| 100 MHz token/s | 2.699420 | **2.722673** | +0.023253 |
| Complex active | 1,586,061 | **1,269,669** | -316,392 |
| DMA active / 墙钟 | 92.04% | **92.83%** | +0.79 percentage point |
| DDR estimated cycles / 墙钟 | 89.61% | **90.38%** | +0.77 percentage point |
| 有效 DDR payload / 墙钟 | 87.68% | **88.43%** | +0.75 percentage point |

DDR read 保持 **259,843,904 B / 136,991 transactions**，输出镜像与修改前逐字节一致。虽然
DDR timing 估算活跃比例已经超过 90%，整 token 的有效 payload 比例仍低于 90%；以相同字节量
计算，还需从当前墙钟回收约 **639,176 cycle** 才能达到严格 payload 门槛。下一优先项是融合
每层 19 组 SiLU+QMUL 和后续 Dynamic-A8，或让这些 Complex 尾部与下一笔 DDR 读取继续重叠。
本节使用的 v20 token 只作为确定性性能载荷，其开放三轮语义已经判负。

## 39. SwiGLU 显式事件链与 down 状态并行预取

原静态图把每层 19 组 `ACT`/`MUL_RESCALE` 全部标为 `ordered`，使它们成为全局调度
屏障。编译器现仅在识别出完整、连续且形状固定的 SwiGLU 序列时，将这 38 条命令改写为
逐任务 Event 依赖链；同时把 down projection 的 64 B Dynamic-A8 状态搬运移到链首，令
DMA 与 SwiGLU Complex 流水并行。最后一条 `MUL_RESCALE` 与状态 DMA 在 down
`DYNAMIC_A8` 处双依赖汇合。转换采用 fail-closed 检查，任何 opcode、tile 数、相邻关系或
原始依赖不匹配都会拒绝导出，普通 ordered 语义保持不变。

远端完整编译器测试 **15/15** 通过。1 MiB L1、80,797-command 的 position-0 CModel
输出 token 保持 `99771`，完整输出镜像 SHA-256 仍为
`09619e6833a13ac2b4ed0a624eb8d2105c418e904fe9551bf83dd7c60b6a2b98`。总周期由
36,728,607 降为 **36,728,583**，仅减少 **24 cycle（每层 1 cycle，0.000065%）**；DDR
读取保持 259,843,904 B，严格 payload 利用率只由 88.43376% 增至 **88.43382%**。

该实验验证了显式 Event 链可以解除 DMA/Complex 的全局屏障，且不改变数值；但 64 B 状态
本身不是性能瓶颈，绝不能把这 24 cycle 解释为有效闭合性能缺口。后续要回收每层约 12.9k
cycle 的 SwiGLU 空档，必须融合 `SiLU×up→Dynamic-A8` 的中间读写，或在该窗口预取更大的
安全数据块。带 DDR timing 的 SoC 结果仍以正在运行的完整数值 token 为准。

## 40. MQR4 部分和绕过普通 L1 scratch 回读

MQR4 ACCUM 的 Direct child 原先先把 16 个 INT32 group partial 写成 8 个 compact-C beat，
MQR4 再从普通 L1 端口读回。这些访问不增加 DDR payload，却占用 L1 仲裁和 Matrix 串行窗口；
当编译器只能配置一个 scratch bank 时，下一 group 也必须等待读回完成。新的集成路径直接在
Direct 完成边界捕获完整 16 列结果，并在同一时刻启动下一 group。L1 scratch 协议作为默认
兼容路径保留，独立 Direct 的结果写回也未删除。

两周期 L1 的 RTL 微基准中，K=256 两个 group 的 16-column ACCUM 从 463 降到 **431 cycle**，
1-column tail 从 337 降到 **305 cycle**；即每 group 去除 8 次 read request/response，共回收
16 cycle。v2/v3、dense shift、tail、Direct dtype 与 backpressure 数值回归通过。该阶段只消除
片上重读，还没有减少 Direct 的 8 次 scratch 写，也没有改变 DDR 字节数；下一步必须用完整
SoC DDR timing 重新测量请求间空洞和输出 token，禁止把本地微基准直接计入整 token 90% 门禁。

## 41. MQR4 描述符续接消除固定外存读取

完整 token 中 38,184 条 MQR4 tile 原先各自从 DDR 读取 256-byte descriptor。相邻 ACCUM
或 FINAL tile 只有四个 L1 地址、tile base/columns 和派生 region 大小发生变化，因此字段 54
`MQR4_CONTINUE` 只传递 weight/profile/wide/output 地址，其余字段由 frontend 从上一条已验证
的 v2/v3 descriptor 推导。每个阶段首 tile 与 REDUCE 保持完整 descriptor，避免跨阶段继承
错误状态。

该变换把完整 MQR4 descriptor 数从 38,184 降到 **504**，每 token 固定少读
**37,680×256 = 9,646,080 B**。CModel 的 DMA payload 统计不包含 frontend descriptor fetch，
所以 `ddr_read_bytes=259,843,904` 指标保持不变；Matrix/frontend 计时和后续真实 SoC MIF 统计
才会反映这部分收益。相同 runner 的 A/B 对照为：

| 指标 | 完整描述符基线 | descriptor continuation | 变化 |
| --- | ---: | ---: | ---: |
| token 周期 | 36,728,607 | **36,441,725** | **-286,882（-0.781%）** |
| 100 MHz token/s | 2.722673 | **2.744107** | +0.021434 |
| MQR4 完整 descriptor | 38,184 | **504** | -37,680 |
| 总 external descriptor | 38,280 | **600** | -37,680 |

输出镜像逐字节一致，RTL/CModel/driver/compiler 定向回归均通过。真实 SoC 的 descriptor DDR
字节下降、总周期与 payload 利用率仍需 DDR timing 回归确认；语义质量由独立量化门禁处理。

## 42. 利用 SwiGLU 计算窗口预取 down projection 权重

逐任务时间线显示，每层 `up_proj` 最后一组 Matrix 运算结束后，SwiGLU 和 down 输入动态 A8
占用 Complex，而 DMA 在 down 首块权重到来前空闲约 34,860 cycle。由于此时 Attention 概率、
Q/K/V 临时区已经死亡，编译器可在不扩大 1 MiB L1 的前提下，把原来的双缓冲扩展为 9 槽
权重环。每槽恰好容纳一个 38 KiB down 面板：前两块保持原有预取，块 2～8 在 SwiGLU 期间连续
读取；块 9 以后等待同槽的块 $i-9$ 完成后再回填。地址分配完全由编译器控制，没有新增硬件
cache 参数或 DDR 搬运量。

汇合点使用 ordered 状态快照，同时排空此前独立的 DMA 和 Complex 队列。它替代 7 条额外 event
依赖，避免完整图超过 255 个公开事件。完整 24 层结果如下：

| 指标 | v33 双缓冲 | v35 9 槽环 | 变化 |
| --- | ---: | ---: | ---: |
| 总周期 | 37,335,719 | **36,504,599** | **-831,120（-2.226%）** |
| 100 MHz token/s | 2.678399 | **2.739381** | +0.060982 |
| DMA/计算重叠 | 15,756,773 | **16,587,701** | +830,928 |
| DDR payload | 264,064,064 B | **264,064,064 B** | 0 |
| DDR payload/理论带宽 | 88.411% | **90.4215%** | +2.0105 pp |
| 外部 DMA 区间重读 | 0 B | **0 B** | 0 |

新旧输出镜像 SHA-256 同为
`e6d57766d7868d2e856c07550b444d471afc2a61e237b7ba9be94b0f4d54d51c`。编译器与汇编器
70 项回归、静态 prompt 4 项回归全部通过。CModel 日志为
`.work/logs/qwen25_static_v35_down_prefetch_position0_20260914.log`，区间审计报告为
`.work/logs/qwen25_static_v35_ddr_traffic_20260914.json`。该结果已满足 position-0 的
2.7 token/s 和整 token DDR 90% 两项门禁；较长 position 仍需继续回收 LM Head segment 边界空档。

## 43. LM Head Argmax 覆盖下一分段首面板预取

词表被拆成 66 个 LM Head 分段，每个标准分段末尾有 10 条 Complex Argmax。旧调度必须等本段
全部 Argmax 完成后才发起下一段首笔 weight/profile DMA；简单把 DMA 前移但让下一段 Matrix
保持 ordered，又会阻止第二笔 weight DMA 与首个 Matrix 并行。最终实现使用显式事件汇合：本段
最后一条 Argmax 生产事件，下一段首个 Matrix 同时依赖该事件和 profile DMA，第二笔 weight DMA
仍可随 Matrix 继续流水。

事件 ID 按下一分段的本地事件池分配，而不是为全部分段使用固定上限。下一分段的 rearm 范围恰好
覆盖其稠密本地事件和边界汇合事件；首段不 rearm 尚未生产的初始 join generation，词表尾部短段
也不会清理不存在的事件。该规则已由合成边界测试和完整 82,317-command 导出共同验证。

| 指标 | v35 down 预取 | v37 LM Head 边界并行 | 变化 |
| --- | ---: | ---: | ---: |
| 总周期 | 36,504,599 | **36,462,804** | **-41,795（-0.1145%）** |
| 100 MHz token/s | 2.739381 | **2.742521** | +0.003140 |
| DMA/计算重叠 | 16,587,701 | **16,629,561** | +41,860 |
| DDR payload | 264,064,064 B | **264,064,064 B** | 0 |
| DDR payload/理论带宽 | 90.4215% | **90.5251%** | +0.1036 pp |
| 外部 DMA 区间重读 | 0 B | **0 B** | 0 |

输出镜像与 v35 逐字节相同，SHA-256 为
`e6d57766d7868d2e856c07550b444d471afc2a61e237b7ba9be94b0f4d54d51c`。验证日志为
`.work/logs/qwen25_static_v37_lmhead_event_join_position0_20260914.log`，流量审计为
`.work/logs/qwen25_static_v37_ddr_traffic_20260914.json`。该优化只改变任务重叠，不增加 DDR
字节、命令或数值近似。

## 44. 普通 K=896 投影的 8 槽权重环

Q/K/V/O/Gate/Up 的每个 W4 tile 都需要一个 7 KiB 面板。双缓冲只允许 DMA 比 Matrix 提前
一个 tile，在 DDR 首拍延迟和 task FIFO 回填之间会反复失去请求连续性。最大 gate/up resident
profile 占用 `0x53000..0x79000`，而 Attention 概率面板从 `0xA0000` 开始；编译器将中间空闲区
分配为 6 个额外面板槽，与原 `0x16000`、`0x38000` 两槽组成 8 槽环。该分配按 tensor 生命周期
生成，不改变 1 MiB L1 RTL 参数。

初始 tile 2～7 在 `ACCUM 1` 后进入任务窗口；此后 DMA tile $t$ 等待
`ACCUM(t-8)` 释放同一槽，并紧随 `ACCUM(t-6)` 进入命令流。这使 8-entry scheduler 中同时保留
当前 Matrix、六个未来 DMA 和下一个 Matrix，防止大量 DMA task 把 Matrix 挤出窗口。完整结果为：

| 指标 | v37 双缓冲 | v39 8 槽环 | 变化 |
| --- | ---: | ---: | ---: |
| 总周期 | 36,462,804 | **36,224,189** | **-238,615（-0.6544%）** |
| 100 MHz token/s | 2.742521 | **2.760586** | +0.018065 |
| DMA/计算重叠 | 16,629,561 | **16,869,328** | +239,767 |
| DDR payload | 264,064,064 B | **264,064,064 B** | 0 |
| 输出 token | 50937 | **50937** | 相同 |

24 个层检查点和最终输出镜像逐字节相同，SHA-256 为
`e6d57766d7868d2e856c07550b444d471afc2a61e237b7ba9be94b0f4d54d51c`；19 项编译器回归通过。
CModel 日志为 `.work/logs/qwen25_cmodel_v39_weight_ring_position0_20260914.log`。本表的重叠收益
属于理想 CModel 调度结果；带 DDR timing 的 SoC 仍需验证实际 MIF 请求空档是否同步下降。

## 45. 普通投影相邻权重面板批量 DMA（v27 候选）

在 8 槽权重环的基础上，普通 K=896 投影的相邻两个 7 KiB W4 panel 在 DDR 中是连续的，
编译器将其合并为一次 14 KiB `COPY_1D`，并在两个 L1 batch 槽之间交替使用。每个 batch
仍由两个互不重叠的 Matrix tile 消费；后续 batch 只等待上一轮复用同一槽的最后一个
`ACCUM`，没有改变 RTL 的缓存容量或增加硬件参数。该方法同时减少 DMA task 和 event
依赖数量，保留下一批 panel 的预取窗口。

独立 v27 图生成结果：

| 指标 | v26/v43 单 panel | v27 两 panel batch | 变化 |
| --- | ---: | ---: | ---: |
| 命令数 | 81,405 | **73,437** | **-7,968（-9.79%）** |
| CModel 总周期 | 36,833,039（v26）/36,520,378（v43） | **36,520,378** | 与 v43 相同 |
| CModel 输出 token | 21,467（v26）/50,937（v43） | **50,937** | 与 v43 相同 |
| DDR 读 payload | 同一权重镜像 | 同一权重镜像 | 0 |

v27 完整 24 层 CModel 命令图通过，日志为
`.work/logs/qwen25_static_batch2_v27_cmodel.log`；输出镜像与 v43 基线一致。CModel 周期
未下降，说明在无 DDR timing 的模型中合并 task 主要减少前端事件而不是带宽周期；SoC DDR
timing 任务已在后台运行，待最终 `FULL_PASS` 后补充 MIF request gap 和 token 周期对比。
在 SoC 结果确认前，该候选不替换已验证的 v26 包。

## 46. MIF DMA lookahead 窗口实验：8-burst 未改善 DDR 空洞

为确认 SoC 的 `mif_inter_request_idle` 是否由仲裁器在 client1 等待时只允许两个
DMA burst 引起，进行了独立 RTL 编译实验。实验通过编译开关把
`DMA_WINDOW_WHILE_CLIENT1_WAITS` 临时扩大到 8，未改变 AXI 协议、读环深度或响应顺序；默认
实现和正在运行的 v27 基线均保持两 burst。

两个版本都使用相同的 v27 两 panel batch 图、DDR timing 模型和 `-O3` Verilator。默认版本在
10,000,000 周期的计数为 MIF active `6,473,543`、request idle `3,474,926`；8-burst 版本在
5,000,000 周期的计数为 MIF active `3,236,277`、request idle `1,720,510`。归一化后 MIF
busy 分别为 **64.7354%** 和 **64.7255%**，PE slot 利用率分别约为 **96.8%** 和
**96.78%**，差异在仿真窗口噪声内。两版 `mif_ar_stall` 都为 0，`first_r_wait` 和
`r_gap` 按周期线性缩放，说明当前空洞不是两-burst公平窗口造成的。

8-burst 版本的 arbiter 定向测试通过，但 SoC 短窗口没有带来周期或 DDR 利用率收益，因此
没有合入该开关，也没有改变默认仲裁策略。下一步应针对 DDR bank/行切换、MIF 两项响应队列和
DMA 请求粒度做 trace 级优化；仅继续放大 arbiter lookahead 不会把当前约 65% 的 MIF busy 推到
90%。实验日志为 `.work/logs/qwen25_soc_batch2_la8_10m_20260914.log`。

## 47. MIF 读写全双工：单写上下文覆盖读窗口

此前 `npu_axi_mif_master` 在 `MIF_READ_ADDR/MIF_READ_DATA` 状态完全拒绝写请求，
因此 Matrix/Complex 结果回写必须等待所有 DDR 读完成。新增一个独立的单写上下文：当
读环未满且没有其他写上下文时，接受一个单拍写请求，AW/W 与当前读 burst 并行发出；
B 响应暂存到共享响应口，读 R beat 始终优先返回，写响应在读队列排空后提交。读环满时
仍拒绝写入，避免超过既有八个有序读槽；写上下文完成前也不接受新的读，保持请求/响应
接口顺序不变。该路径只增加少量控制寄存器，不复制数据缓冲，也不改变 AXI 地址和 burst
合同。

新增回归场景在第一个读 burst 尚未返回 R beat 时发出写请求，检查 AW/W 已被接受、B
响应可独立完成，随后验证九个有序读 burst 的数据顺序。远端 Verilator 5.048 结果为：

```text
TB_MIF_READ_LOOKAHEAD_PASS ar=9 ordered_r=16 write=1
MIF_TELEMETRY ar=5 r_beats=8 active=24 inter_request_idle=1
PASS: L1BUF and direct physical-address AXI MIF signature=0
```

SoC 集成 lint 也通过；原有读窗口满载保护和 L1 memory smoke 保持通过。该改动的收益
只有在编译器安排“下一段权重读取”和“上一段结果写回”重叠时才能体现，后续应在 SoC
DDR trace 中比较 `mif_inter_request_idle`、读写同时有效周期和 token 周期。

## 48. MIF 全双工仲裁的时序回归与响应计数覆盖

本轮把全双工路径加入 `tb_npu_mif_arbiter.sv` 的协议回归，而不是只依赖上层 SoC
日志推断。测试先接受一个两拍 DMA 读 burst，再在第一拍 R response 返回的同周期发出
单拍 DMA 写回，检查以下合同：

* 写请求在读所有权保持期间能够握手，地址、数据和字节使能不被读响应覆盖；
* 两个读 R beat 先按原顺序返回，随后才返回写 B response；
* 读/写三项 response 均归属于 client0，累计 response 计数耗尽后才释放 MIF；
* 后续 client1 仍可取得所有权，原有公平窗口和地址错误响应不变。

验证结果：

```text
MIF_ARBITER_TELEMETRY c0_req=12 c1_req=2 c0_owner=48 c1_owner=4 c1_wait=35
PASS: MIF arbiter transaction ownership and fairness
TB_MIF_READ_LOOKAHEAD_PASS ar=9 ordered_r=16 write=1
MIF_TELEMETRY ar=5 r_beats=8 active=24 inter_request_idle=1
PASS: L1BUF and direct physical-address AXI MIF signature=0
```

这证明新增的写上下文不会破坏既有读环和响应路由；它本身不改变 DDR payload，只有
在编译器将下一块读取与上一块写回重叠时才会减少等待。SoC 级收益仍需在启用 DDR
timing 的完整 token trace 中以 `read/write simultaneous` 周期和 token wall cycles
确认，不能用该单元测试结果替代 1.9 token/s 验收。
## 2026-09-16：32K KV 流量按语义角色审计

`soc/tools/analyze_qwen25_ddr_traffic.py` 增加 `bytes_by_role` 统计，区分 reusable
Q25FUL2 图中复用 `kv` selector 的参数记录和真正的 `*_kv_ring_ddr_chunk*` 数据。对
`.work/qwen25_reusable_32k_current_20260915/full-token.structure.npuasm.json` 的审计
确认 32K KV ring 读流为 402,653,184 B，传输区间并集相同，`kv_ring_reread_bytes=0`；
其余权重/参数流量为 263,926,784 B。此前按 selector 汇总的结果容易把参数流误判为
KV 重读，现已改为同时保留 selector 和 semantic role 两套视图。

该结果说明当前 32K 的主要约束是 INT16 KV 的固有字节量，而不是编译器重复搬运：在
64 bit、100 MHz DDR 理论 800 MB/s 下，单 token 读流约 666.6 MB，对应带宽上限约
1.20 token/s；实际历史 1,024 token 时约 276.5 MB，对应理论上限 2.89 token/s。
因此短上下文应继续优化 DMA/Matrix 重叠和 MIF 请求间空洞；若要求历史填满 32K 仍
达到 1.9 token/s，则需要 INT8 KV（附带硬件可解码 scale）或提高 DDR 有效带宽。

## 49. 双 look-ahead 预取 SoC 复测：当前分块不适合继续扩展

为验证跨 4 KiB 页时再增加一个 look-ahead burst 是否能减少 MIF 请求间空洞，临时将
stream 的预取计数从 1 扩展为 2，并在 datapath 中计算第二段合法的页内长度。RTL
`engine-test`、DMA stream 独立回归和 `-O3` SoC 交互仿真均通过；随后用同一份
`q25ful2_32k` 包、同一 DDR timing 参数执行 1 token 对照。

| 指标 | 原实现 | 双 look-ahead 实验 | 变化 |
| --- | ---: | ---: | ---: |
| token wall cycles | 172,335 | 172,335 | 0 |
| MIF active cycles | 95,696 | 95,696 | 0 |
| MIF inter-request idle | 64,306 | 64,306 | 0 |
| AXI read requests | 572 | 572 | 0 |
| Matrix PE slots | 37,632/37,632 | 37,632/37,632 | 0 |
| first look-ahead fires | — | 189 | — |
| second look-ahead fires | — | 0 | — |

日志为 `.work/logs/qwen25_soc_q25ful2_two_prefetch_one_token_20260916.log`。第二段没有
触发，表明当前实际的 COPY 分块在首段预取后通常已经到达行或 descriptor region
边界；继续增加预取级数只会扩大控制和验证成本，不能改善请求连续性。因此该实验
没有合入主线，相关临时代码已撤回。当前应优先优化跨 DMA descriptor 的任务窗口和
编译器依赖，使下一条权重读取能够在前一条结果写回期间进入 DMA，而不是继续堆叠
同一 stream 内的 look-ahead 数量。

## 50. DDR 仿真读请求队列：提升模型保真度但未形成 SoC 吞吐收益

为避免仿真 DDR 的单个 pending 槽位掩盖 AXI MIF 的八项读环，本轮将
`ddr_sim_axi_controller` 的读 look-ahead 改为参数化 FIFO，默认深度为 8，数据仍严格按
AR 接收顺序返回。`READ_QUEUE_DEPTH` 限制在 1--16，队列中的首字延迟可以和当前 R burst
并行推进；新增 `tb_ddr_sim_axi_read_queue.sv` 覆盖活动 burst 后连续 4 项排队请求、RLAST
和 RID 顺序。

协议回归及 `-O3` SoC 交互构建通过。使用同一 Q25FUL2 32K 包、同一 DDR timing 参数执行
单 token 对照时，读队列深度从原来的单 pending 槽位扩大到 8 的结果为：

| 指标 | 原实现 | 读队列深度 8 | 变化 |
| --- | ---: | ---: | ---: |
| token wall cycles | 172,335 | 172,335 | 0 |
| SoC sim cycles | 212,568 | 212,414 | -154（-0.0725%） |
| MIF active cycles | 95,696 | 95,696 | 0 |
| MIF inter-request idle | 64,306 | 64,306 | 0 |
| AXI read requests / beats | 572 / 86,905 | 572 / 86,905 | 0 |
| Matrix PE slots | 37,632 / 37,632 | 37,632 / 37,632 | 0 |

将顶层 MIF request FIFO 从 2 项扩大到 4 项、将 DMA 公平窗口从 4 项扩大到 8 项也得到
完全相同的周期和遥测值。由此确认当前空洞来自 DMA descriptor/任务之间的发起间隔与
编译器依赖，而不是 DDR 模型的 pending 深度；本改动只改善了仿真模型对真实 AXI 读环的
表达，不应宣称为 1.9 token/s 性能优化。保留该队列以便后续 trace 分析，真正的带宽优化
仍需在不破坏 L1 缓冲生命周期的前提下扩大跨任务读写重叠窗口。
## 2026-09-18：扩展系统到 L1 流的返回缓冲

SoC telemetry 显示，当前 DDR timing 仿真中的主要空泡并不来自 Matrix 的 L1 请求：在
`qwen25_soc_q25ful2_l1limit_fix_20260916_full_pkg2.log` 的前 15,000,000 个周期内，
`matrix_l1_stalls=0`、`complex_l1_stalls=249`，而 MIF 的 `inter_request_idle` 达到
9,660,252 周期；DMA 返回路径还出现 1,928,740 周期的 R-channel backpressure。原来的
`npu_dma_system_to_l1_stream` 只有两个数据寄存器，DDR 返回稍快于 L1 应答时就会把
backpressure 传回 MIF，破坏读写流水。

本轮将该路径改为参数化的 RAM-backed FIFO，默认深度为 8 beat。FIFO 允许 AXI R 通道在
L1 写响应等待期间继续填充，并允许同周期 push/pop；传输完成条件仍同时检查读 beat 数、
L1 发出数和 L1 完成数，因此不改变错误 beat 排空、地址递增或 prefetch 语义。8 beat
只增加 64 B 的暂存，后续可在不同 SoC 配置中通过 `FIFO_DEPTH` 复用同一模块。

验证结果：`make -C rtl/engines dma-stream` 和 `make -C rtl/engines dma-engine` 均通过，
其中 256 beat 错误排空测试仍接受全部 256 个 R beat，并完成 255 个有效 L1 写；DMA
8 KiB 流测试的 16-beat/256-beat 对比仍通过。该结果证明 FIFO 扩展没有改变 DMA 数据和
错误处理协议。SoC 级 DDR 利用率需要用同一 Q25FUL2 包重新运行才能量化，当前不把单元
测试结果当作 90% DDR 或 1.9 token/s 的证明。
## 2026-09-19：SPLIT 字节流增加源行缓存

Q25FUL2 的 descriptor 统计显示，主要搬运不是对齐的 `COPY_1D`，而是
`SPLIT(segment_count=64, segment_bytes=2, segment_stride=8)`。该模式从 DDR 连续取
128 B，再将每两个字节写入 L1 中相隔 8 B 的位置。原实现每处理一个源字节都会按
64-bit 总线重新读取所在 DDR beat；一个源 64-bit 行最多被重复读取 8 次，既扩大了
DDR 流量，也把 RMW 等待传播到了后续计算。

DMA datapath 现加入一个任务内有效的 64-bit source-line cache：缓存
`current_src_addr[48:3]` 和整条返回数据。字节模式命中同一行时，控制器直接跳过
`ST_READ_REQ/ST_READ_RSP`，在 `ST_PREP` 从缓存选取字节；新 task 接收时清空 valid 位，
不会跨 descriptor 泄漏数据。该缓存同时覆盖 DDR 和 L1 源空间；DMA 的 region-overlap
检查保证写入不会使缓存中的源行失效。L1 非目标字节仍由原写 strobe 保留。

新增 directed SPLIT 回归：64 个两字节记录、8 B 目标步长的 128 B 源区，在目标行的
其余 6 B 预填 `0xaa`。回归确认每个记录和填充字节正确，并确认 DDR 读请求从理论上的
128 个单字节访问降为 **16 个 64-bit source-line 访问**。`make -C rtl/engines dma`
通过，输出仍为 `tb_npu_dma_engine PASS` 和 `tb_npu_dma_system_to_l1_stream PASS`。

该变化证明了 SPLIT 的重复读可被消除；L1 源路径的 directed test 也确认 128 个字节只
发出 16 次源行读。尚未把单元测试读请求直接换算成 SoC token 加速。下一步在远端重建
交互 SoC，并用相同完整首 token 窗口比较
`ddr_reads`、`mif_inter_request_idle` 和 DMA 活动周期，再决定是否合入长期的 DDR
带宽预算。

### 2026-09-19：Q25FUL2 首 token 的 L1 源缓存实测

远端使用相同的 Q25FUL2 32K 包、相同 DDR timing 和相同输入“你好”，对比仅缓存
DDR 源行与同时缓存 DDR/L1 源行的首 token。后者的 `SPLIT(64,1,8)` 命中 L1 源行缓存，
不再因每个字节重复读取同一 64-bit 行。观测到：

| 配置 | `wall_cycles` | 说明 |
| --- | ---: | --- |
| 旧实现（仅 DDR 源行缓存） | 20,461,154 | 同包首 token 基线 |
| 当前实现（DDR/L1 源行缓存） | 17,973,646 | 首 token 完成，`generated_tokens=1` |

周期下降 `2,487,508`，约 **12.2%**。这项收益确认 Q25 的重复搬运包含 L1→L1
字节流，而不是只有 DDR→L1 权重搬运。该数据仍是单 token 仿真结果，不能替代 32K
三轮长对话和 90% DDR 利用率验收；后续需在修复当前 `EVENT_REARM_RANGE` 控制命令
错误后，重新采集多 token 的 DMA/MIF/Matrix/Complex 遥测。
### 2026-09-20：L1 物理别名依赖替代全局串行链

此前 finite-L1 工作集调度只要发现一个地址被多个逻辑张量复用，就把整个任务流标记为
`ordered`，并给每个 DMA、Matrix 和 Complex 任务串接同一个前驱。该策略保证了缓冲区生命
周期，却把互不相干的读写也串行化，遥测中表现为 MIF 空档和 DMA/Matrix 重叠不足。

编译器现在在完成 L1 地址分配后按物理区间建立最小依赖集：读操作依赖重叠区间的最后写者，
写操作依赖最后写者和仍在使用该区间的读者（RAW/WAW/WAR）；无重叠的任务不再继承全局
`ordered` 标志。DMA 改写和计算改写也会清除 stale 的 `ordered` 标志，避免旧状态把新的
依赖图重新串成一条链。事件合并只在确有多个区间前驱时插入。

当前单元验证结果：`python3 -m unittest compiler.tests.test_model_compilation` 的 73 个测试
全部通过；finite-L1 transformer 用例从旧版 147 个全 ordered 操作变为 147 个可依赖调度的
操作（另含必要的 6 个 event-join），前两个独立输入 DMA 可无等待同时进入，所有地址复用
仍保留事件依赖。该改动尚未宣称 SoC token/s 收益，需在正在运行的 DDR timing SoC 完整
对话上重新采集 `mif_inter_request_idle`、DMA/Matrix overlap 和每 token 字节数。

### 2026-09-29：MQR4 批量权重预取跨到前一层尾部

现有编译器已经把相邻两个 7 KiB 权重 panel 合并为 `weight_batch_N`，但跨层预取 pass 仍
只查找旧版逐 panel 名称 `dma_weight_0/1`。真实 Q25FUL2 32K v31 命令图因此无法匹配
该 pass：下一层 Q projection 的前两个 batch 和常驻 profile 留在前一层完整 REDUCE、
FINAL 与 Complex epilogue 之后才提交，错过了前一层最后 MQR4 ACCUM 结束后的权重缓冲空窗。

修复后 pass 同时识别批量命令，将下一层 Q projection 的 batch 0、常驻 profile 和 batch 1
移到前一层 down projection 最后一个 ACCUM 之后。三者保持 DMA 顺序依赖；权重读取不再错误
依赖下一层的动态 A8 state，首个 Q ACCUM 仍等待自己的 profile、state snapshot 和数据依赖。
由现有 L1 合同可知，down 最后 ACCUM 之后其权重与 profile 已不再被消费，而 REDUCE/FINAL
使用不同的 summary/state/output 暂存，因此预取可与该层尾部并行。

验证：`test_qwen25_static_full_token` 21 项通过；用真实 v31 输入重新导出后，assembler 生成
79,535 条命令、1,272,560 B 指令映像。23 个层间 Q-to-Q 边界中，prefetch producer 均被移到前一层
down 最后 ACCUM 之后，
在 command order 上紧邻 REDUCE/FINAL 窗口，形成约 14 KiB 权重、profile、再约 14 KiB
权重的早期传输链。这个结果证明调度图和指令 ABI 可编译；尚未运行相同包的 CModel/SoC
周期 A/B，因此暂不声称具体 token/s 或 DDR 利用率收益。
随后用相同 calibration、权重、静态参数和 embedding 在远端正式导出独立候选包，路径为
`.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k_prefetch_candidate_20260929/`。
候选 command image SHA 从 v31 的 `01ad078f...37d97a` 变为
`9bc1b0c4...d6aa`，command count 保持 79,535；权重、静态参数和 embedding SHA 均与基线一致，
完整 package SHA 为 `c2c3edaafc3a216f60e6c0463e21641aa97de22fa144784a8c0529eef4edd34b`。
同输入“你好”、同一 2-thread Verilator binary 和 DDR timing 模型的 SoC 周期 A/B 已后台启动：
候选日志 `.work/logs/qwen25_soc_nihao_prefetch_candidate_20260929.sim.log`，UART 过滤文件
`.work/logs/qwen25_soc_nihao_prefetch_candidate_20260929.stdout`；v31 基线继续运行于
`.work/logs/qwen25_soc_nihao_uncached_20260926.sim.log`。两者仍在真实 prefill，尚未完成首 token，
所以暂不报告调度收益；按相同 `INPUT_READY` 索引比较累计周期和 MIF/Matrix/Complex 计数，最终再比
首 token 周期。

### 2026-09-29：短前缀 Attention chunk 调整的 CModel A/B

Q25FUL2 原来固定每个 attention loop 处理 128 个 KV token。真实“你好”ChatML prefill 有
30 个输入 token，因此每个位置都只进入一次 128-token loop，却仍发出 8 个 16-row QK tile。
加入 `--attention-chunk-tokens` 编译期选项后，候选将每个 loop 设为 32 tokens：loop 的尾长
仍由运行时有效上下文 patch 提供，QK 只生成两个 tile。模型权重、embedding、calibration 和
MQR4 schedule 均不变；Q25FUL2 默认导出仍为 128，实验参数不会静默改变现有包。

先试的 16-token chunk 在 CModel 的同一完整 prompt 上产生错误首 token `4102`（NBSP），而
128-token 基线为 `108386`（“你好”），因此判负并停止对应 SoC 仿真。32-token 候选则以相同
30-token ChatML 输入完成 CModel 对照，30 个位置的 argmax 全部与 128-token 基线一致，首个
生成 token 仍为 `108386`。末位置实际执行命令由 79,103 降到 72,143，周期由
38,416,766 降到 36,815,534，减少 1,601,232 cycle（4.168%）。按 120 MHz 换算，单位置模型
图估算由 3.124 提升到 3.260 token/s；这只是 CModel 命令/周期模型结果。

候选 Q25FUL2 包为
`.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k_chunk32_20260929/`，包 SHA-256
`6182bfba25b8397fcd97c6dba80d68bc59bcf612b3e744f5fa22fc6ff389b2d9`。CModel 基线和候选日志分别为
`.work/logs/qwen25_cmodel_prefill_chunk128_nihao_20260929.log` 与
`.work/logs/qwen25_cmodel_prefill_chunk32_nihao_20260929.log`。DDR timing SoC 候选正在运行，日志
为 `.work/logs/qwen25_soc_nihao_chunk32_20260929.sim.log`，UART 输出为
`.work/logs/qwen25_soc_nihao_chunk32_20260929.stdout`；在它完成首 token 前，不把 4.168% CModel
降幅外推成 SoC token/s，也不宣称已达到 1.5 token/s。

复建候选时应给它独立输出目录，避免覆盖默认 128-token 包：

```sh
make qwen25-static-reusable-package \
  QWEN25_STATIC_REUSABLE_DIR=.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k_chunk32 \
  QWEN25_STATIC_REUSABLE_PACKAGE=.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k_chunk32/qwen25_static_full_q25ful2.bin \
  QWEN25_STATIC_ATTENTION_CHUNK_TOKENS=32
```

32-token chunk 每 32K 历史最多要执行 1,024 次 loop，而 128-token 需要 256 次；总 QK 行数和
KV 字节数不变，控制迭代与较短 DMA burst 的额外开销可能抵消短前缀收益。长上下文 SoC A/B
仍需进一步计量。当前 SoC 遥测显示每个输入位置都会再次流过约 267 MB 权重，而 MQR4
descriptor 将 `rows_o` 限制为 1；因此要把真实 SoC prefill 推近 1.5 token/s，主要下一步仍是
MQR4 多行权重共享执行，chunk 调整只是已验证的低风险增益。

### 2026-09-29：真实 prefill 的请求供给瓶颈与多行复用优先级

重新按 SoC 遥测拆分 AXI 活动、DDR 返回间隙和无请求周期后，瓶颈不支持继续盲目增加
MIF outstanding 或 PE 数量。32K Q25FUL2 v31 在累计 3.3B SoC 周期时读取
638,028,543 个 64-bit beat；MIF DMA owner 活动约 671M 周期，而 inter-request idle 为
2.620B 周期（79.40%）。AR 被拒绝/等待仅 676 周期，首个 R beat 等待累计 22.09M 周期，
R beat gap 为 11.47M 周期，分别只占总周期约 0.00002%、0.67%、0.35%。因此 DDR 在实际
读 burst 内能持续返回数据，主要空档发生在两个可发起的 DMA 流之间，而非 AXI AR 队列
太浅或每个 burst 内传输断续。

同一检查点 Matrix compute window 只占总周期 4.27%，窗口内 PE 槽位利用率为 100%；Complex
活动占 58.26%，DMA 活动占 39.47%。当前优先事项是让独立 DMA 与 Complex/Matrix 的依赖窗口
重叠，并减少真实 prefill 对同一组静态权重的重复读取；在每 token 仍完整重读约 267 MB
权重的单行图上增加 PE，会扩大硬件但不会消除这一主成本。

下一项主架构优化为 **prefill 多行 MQR4 权重共享**：将同一层的一批 prompt rows 一起送入
Q/K/V、O、gate/up/down 投影，权重 panel 在该批 rows 间只从 DDR 读取一次。该功能不是只把
descriptor `rows` 从 1 改大：RTL 还必须保存每行的 A8 scale 与未舍入 group partial，支持
`M×N` 宽累加和每行最终量化；编译器要改成按 decoder layer 的 prefill 图，正确生成 causal
attention、KV 写入及残差/NORM 次序。应先完成 2-row/4-row 小批量功能原型，再按 L1 容量、
Matrix PE、Complex 与 DDR 实测选择批量，不能把权重复用倍数直接当作端到端加速比。

性能门槛按 120 MHz 计：1.5 prefill position/s 对应最多约 80M SoC 周期/position。当前
真实 SoC 遥测估计约 165–174M 周期/position，需至少约 2.1×改善。按每 position 267 MB
外存权重流量，目标要求约 400 MB/s（约 42% 的 64-bit、120 MHz 理论峰值），低于硬件峰值；
所以多行权重复用和把现有 79.4% 请求空档填满是可行方向。CModel chunk32 的 4.168% 只影响
短历史 attention 控制开销，不能替代此项，也不能证明 SoC 已达到目标。

SoC 上的跨层 Q 预取、attention chunk32 与未修改 v31 基线仍分别运行于上文列出的独立日志中。
必须等同输入、DDR timing 下出现首 token 并比较 token 前周期、每 position AXI beat、MIF idle、
DMA/Complex/Matrix overlap 后，才能判断两项局部候选在 SoC 上是否有收益。

### 2026-09-29：为真实 prefill 空洞区分请求供给来源

现有 `mif_inter_request_idle` 只能说明 MIF 当前没有执行 burst，不能区分 DMA 尚未准备好、程序
取指没有请求，或两边都空闲。为使下一轮 RTL/调度优化有明确靶点，在 `NPU_MIF_TELEMETRY`
仿真宏下新增三类 64-bit 计数器：MIF 空闲时 DMA valid、program-fetch valid，以及双方均无
valid 的周期。前两类独立计数，因此两个 client 同时等待时会同时加一；这不会把未被仲裁到的
请求错误归到另一侧。计数器只存在于仿真遥测宏下，不进入综合网表。

远端定向 MIF arbiter 回归通过，观测到
`dma_valid_idle=4 program_valid_idle=3 no_request_idle=2`，包括同时请求周期的重叠计数；
`sim-qwen25-interactive-build` 在独立对象目录构建通过，Verilator 报告 191 个模块、构建耗时
31.671 秒。带 DDR timing、32K Q25FUL2 v31、真实 30-token ChatML“你好”前缀和 1-token 输出
上限的遥测仿真已在远端后台启动：
`.work/logs/qwen25_soc_nihao_mif_idle_20260929.sim.log`，PID 文件为
`.work/logs/qwen25_soc_nihao_mif_idle_20260929.pid`。它与现有基线使用相同输入和模型，输出新增
`mif_dma_valid_idle`、`mif_program_valid_idle`、`mif_no_request_idle`，但在首个位置完成前还没有
可报告的 prefill 收益。远端仿真速度很慢，需按相同 `INPUT_READY` 索引读取这些分类计数后，才
能判断空洞主要应由 DMA 提前发起、程序预取/队列供给，还是跨算子依赖调度解决。

为避免从长日志中手工比对累计量，`soc/tools/analyze_qwen25_ddr_traffic.py --soc-log`
现会解析最后两个不同 SoC 周期点的进度快照，输出区间 DDR peak fraction、MIF 活动/请求空闲
来源、DMA/Matrix/Complex 活动、DMA-Matrix 重叠和 PE 利用率。镜像 UART 重复打印的同一周期
快照会去重；DMA-valid 与 program-valid 空闲比例允许重叠，不会错误相加成总空闲。5 项日志解析
回归在本机和远端都通过。随着后台仿真产生新的周期快照，可直接运行该工具检查真实 prefill 区间。

短窗口仿真首个 10M 周期快照已生成，尚在处理第一个输入位置，故只作启动区诊断：DDR 返回
3,012,235 个 64-bit beat（24,097,880 B），全区间理论峰值利用率 30.12%；但 MIF active 的
3,198,534 周期内利用率为 94.18%。MIF inter-request idle 为 6,750,852 周期，其中 DMA valid
只有 6,965 周期、program-fetch valid 1,457 周期、双方都未请求 6,769,547 周期。该快照说明
DDR 有请求时的返回率接近饱和，首要机会是把 DMA 发起窗口覆盖到 Matrix/Complex 正在计算的
时段，而不是先增加 outstanding 或改变 DDR latency。Matrix compute window 仅占该段 387,072
周期（3.87%），但窗口内 PE 槽位利用率为 100%；Complex active 为 2,495,359 周期（24.95%）。
这些是位置开头样本，待完整 layer mix 的后续快照复核后再决定 DMA 预取跨度和是否需要增加
计算资源。

后续 telemetry 在 host testbench 增加了 MIF 无请求周期的引擎重叠分桶：mask bit0/1/2 分别
表示 DMA/Matrix/Complex active。mask0 是三类单元都不活跃的真正供给空洞；其他桶用于区分
Matrix 或 Complex 正在消耗 L1 中已有数据、DMA 正在做 L1 内部变换，以及多个引擎同时工作。
该计数由 Verilator host 依据 RTL 累计的 `mif_no_request_idle` 增量归类，只进入仿真日志，不
进入可综合 RTL 数据通路。需在完整输入位置或完整层区间比较桶计数，避免把启动位置的混合
阶段当成稳定占比。

远端 10M-cycle mask 快照中，无请求的 6,769,547 周期分布为：mask0（三引擎皆闲）119,588；
mask1（仅 DMA）3,431,385；mask2（仅 Matrix）522,336；mask3（DMA+Matrix）350,615；
mask4（仅 Complex）2,110,141；mask5（DMA+Complex）157,616；mask6（Matrix+Complex）7,979；
mask7（三引擎都忙）87,295。换言之约 59.5% 的 MIF 无请求周期 DMA 仍活跃，而真正三引擎皆闲约
占 1.8%。这指向 DMA 在 L1 本地重排/拷贝期间没有外部读请求，符合单 DMA 引擎串行执行本地变换
与 DDR stream 的结构；但这是输入位置 0 的启动窗口，必须由后续长测确认是否同样出现在稳定层区间。

静态图审计又找到一项可先由编译器降低的重复本地搬运：可复用 Attention 的 QK body 对每个
16-token K tile 都从同一 RoPE 后 Q 向量做 14 个 `SPLIT`，把 14 个 query head 复制到同一个
临时 Q panel。单层一个 128-token body 因此发出 112 个重复 Q split；Q 在整段 KV history 内不变。
候选改法是在进入 context loop 前将 14 个压缩 Q head 分别写入一个 1,792-byte L1 cache，之后
每个 QK GEMM 直接读取对应 head，移除 loop body 中的 Q split。以 32K context（256 个 128-token
chunk）计，每层的 Q split 从理论上的 `112×256` 降为 14；24 层合计最多少做 687,792 次本地
变换，另加静态图命令减少 2,352 条。L1 cache 计划放在 `0xA1000..0xA16FF`，与两个 K staging
buffer `0xA0000..0xA0FFF` 分开，后续 PV 阶段才复用 staging 区。当前为待验证候选：要先通过编译器
结构/地址边界、CModel 数值一致性，再用 SoC DDR timing 比较 MIF/周期与真实 prefill 输出时间。

首个完整导出包的跨层审计发现模板命名不匹配：Q cache 预取只出现在 layer0，而 23 个后续层的
QK GEMM 已改读该 cache。该包判为无效，未运行或交给 SoC；修复为使用 layer-zero 模板名，使
`_namespace_layer_document` 将每层的 cache 填充命令和 QK body 一起复制。已增加专门回归检查，
需以新包确认最终每层都有 14 个 cache 填充命令。

这一改动是测量工具，不是性能优化。当前经 SoC 验证的 prefill 仍约 165–174M 周期/position，
距 120 MHz 下 1.5 position/s 的 80M 周期预算约差 2.1 倍。恢复有效 Q25FUL2 prefetch 或做
新的调度改动时必须先检查生成的物理地址不越过 DDR image；此前一个 prefetch 候选越界，不能
作为有效性能对照。硬件结构方向仍是按层批量处理多个 prefill row、让 MQR4 panel 跨 rows 复用
权重；仅增加 outstanding 或 PE 并未解决已观测到的主要 MIF 无请求窗口。

### 2026-09-29：Q-head L1 cache 数值回归失败，撤回默认调度

对每个 KV chunk 重做 Q-head `SPLIT` 看起来可省掉 L1 变换，但把结果留存在跨 chunk Q cache 的候选没有通过真实序列数值门禁。两个独立布局分别测试：候选 A 使用 `0xA9800`，候选 B 使用 `0xA9000..0xA9700` 的空隙。二者在 position 0 都复现 v31 基线输出 `38941`，但 position 1 已输出 `287`（基线为 `14`）；A 的完整 30-token ChatML 输入最终生成 `21690`，而 v31 基线生成 `108386`。B 在第 5 个位置前已持续分叉。候选 B CModel 记录为 `.work/logs/qwen25_qcache_gap_cmodel_nihao_20260929.log`，候选 A 记录为 `.work/logs/qwen25_qcache_live_cmodel_nihao_20260929.log`。候选包没有交给 SoC。

当前证据只说明跨 chunk/cache 调度改变了后续位置数值；两个 cache 地址都在声明的 Q cache 范围内，且空隙地址不与 down-weight ring 声明区重叠，尚不足以断言具体是 DMA 顺序、未建模 alias 还是另一处生命周期冲突。因此已从默认编译器恢复每个 QK tile 显式生成 Q panel 的原始图，并将结构测试改为检查每个 QK GEMM 都有对应的 tile-local Q-panel producer。该路径需在远端重新跑 compiler unittest 与 baseline 包 CModel 首 token/多位置门禁后再用于 SoC。

这项试验也说明它不是达成首 token/pre-fill 目标的主优化：位置级 CModel 约 38.35M 周期，而被省去的是 attention 内 L1→L1 Q-panel 整理；其周期占比远小于权重矩阵重载。当前编译器及 RTL 均将 MQR4 限定为 `rows=1`，所以 prompt 中每个输入位置都单独发出 Q/K/V、O、gate/up/down 投影并重新搬入静态 W4 权重。要显著降低真实 prefill wall time，应实现有每行动态 A8 scale 和独立输出/累加状态的多行 MQR4，让一组 prompt rows 共享同一权重 panel；须同时覆盖因果 attention/KV 写入和多行投影的数值合同。旧式逐 position graph 的理论 DDR payload 约 267 MB/位置、SoC 约 165–174M 周期/位置；120 MHz 下 1.5 position/s 预算约 80M 周期/位置，尚差至少约 2.1 倍。多行方案尚未实现或验收，不将权重流量的理论复用倍数等同端到端加速比。

Q cache 回退后的验证补充：远端 `python3 -m unittest compiler.tests.test_qwen25_static_vertical_slice compiler.tests.test_qwen25_static_full_token` 为 **39 项通过**。从回退后的编译器重新导出 Q25FUL2，manifest `command_count=79535`，实际 CModel sequence 每次 materialize 为 `79103` commands；同一 30-token ChatML“你好”输入完成 prefill，首个生成 token 为 `108386`，与 v31 发布参考一致。日志：`.work/logs/qwen25_prefill_qcache_rollback_cmodel_20260929.log`；包 SHA-256：`c2c3edaafc3a216f60e6c0463e21641aa97de22fa144784a8c0529eef4edd34b`。

该次 CModel 单 position 约 `38,416,766` 周期，其中 DMA active `35,550,832` 周期、Matrix MAC active `17,224,520` 周期；按 100 MHz 折算的理想模型执行率约 `2.60 token/s`，不包含 SoC DDR timing 的额外停顿，不能替代真实 SoC 速度。两种 Q-cache candidate 的 CModel 首个生成 token 分别为 `21690`，故明确判负。当前只完成 CModel prefill 末端 token 的数值检查，没有完成长对话逐层 KV 对照或 SoC 性能验收；Q cache 相关编译器回退尚未作为 SoC package promotion。

### 2026-09-30：L1 本地复制独立流水子模块

把 DMA `COPY_1D` 的 L1→L1 快速路径从通用 DMA 控制器的状态机中拆成
`npu_dma_l1_copy_pipeline`，使用 `npu_engine_pkg` 定义的 packed command/read/write
request/response 类型，数据暂存改用通用 `npu_sync_fifo` 双项 FIFO。控制器负责识别合法的
L1→L1 对齐复制并路由握手；子模块独立维护最多两个未完成读、两个未完成写和错误排空。DMA
控制器为 860 行，复制子模块为 146 行，均低于 2,000 行，且局部复制状态、缓存和地址推进不再
混在通用 DMA FSM 中。

功能与吞吐回归：`make -C rtl/engines dma-engine` 通过，64B 复制为 61 周期；`make -C rtl
engine-test` 通过真实 banked L1，64B 为 61 周期、1KiB 为 241 周期（约 4.25B/周期），两种情况
都观察到读写请求重叠。模块级 Vivado OOC 目标器件为 XC7A200T，时钟约束 120MHz：1,576 LUT、
2,372 FF，WNS `+0.806ns`。原始无 L1-copy 快速路径的控制器基线约 937 LUT；因此这是用约 639 LUT
换本地复制吞吐的面积/性能权衡，不能计作面积下降。DMA OOC 小于 2,000 LUT；整核资源与 SoC
时序仍需另行综合，不由本结果推断。

### 2026-10-08：消除分块 Matrix→Complex 中间结果的 DDR 往返

128行GEMM→SiLU原调度虽已无全局ordered chain，但Matrix先把两个完整输出块写到DDR，Complex随后再读回；L1中相邻staging/output scratch立即复用，又形成物理WAR屏障。问题属于编译器发布边界和驻留安排，不能通过增加PE解决。

本轮在通用finite-L1编译路径加入完整连续输出块转发：完成全部K累加后，Complex直接读取Matrix staging，下一块Matrix使用另一驻留地址；DMA继续处理操作数和最终输出。中间张量必须无外部输出/alias/额外fanout，且全部ACT区间精确覆盖；归约及strided列块不改变语义。L1不足时回退紧凑寿命分配，事件依赖仍保护地址复用。没有改变CPU/SoC、硬件端口、数据类型或量化策略。

| 同输入完整CModel指令运行 | 128行原路径 | 128行驻留转发 | 256行原路径 | 256行驻留转发 |
| --- | ---: | ---: | ---: | ---: |
| 完整周期 | 135,923 | 96,320 | 271,233 | 191,996 |
| DDR读有效载荷byte | 4,368 | 2,320 | 8,480 | 4,384 |
| DDR写有效载荷byte | 4,096 | 2,048 | 8,192 | 4,096 |
| Matrix/Complex重叠周期 | 0 | 131 | 0 | 393 |
| Matrix active周期 | 578 | 578 | 1,156 | 1,156 |
| DMA active周期 | 134,724 | 95,152 | 269,386 | 190,242 |
| 峰值L1驻留byte | 3,840 | 4,928 | 5,888 | 6,976 |

输出分别2048/4096元素逐位一致，DDR总有效载荷减少48.39%/49.14%，总周期减少29.14%/29.21%；64行原驻留路径不变。DMA/compute overlap绝对周期550→450、1650→1350，不能把消除DMA任务后更小的绝对重叠计数误判为性能倒退。有效载荷来自指令端点统计，未计DDR burst填充/descriptor/总线空窗；DMA active也不是有效beat计数。本轮为指令级CModel证据，不替代DDR时序SoC完整token/三轮对话验收。Q25FUL2独立静态LLM导出路径仍需单独接入。

实现：`compiler/traditional/resident_matrix_consumers.py`、`l1_memory_scheduler.py`；远端89项测试通过。报告：`.work/core_overlap_20261008/{forward_comparison.json,regression.log}`。

### 2026-10-08：驻留静态重量化参数，去掉行块间的重复小 DMA

通用 finite-L1 scheduler 识别只通过 `aux1` 引用、被至少两个 Matrix/Complex 任务读取且无 writer/alias 的小型常量表。每表 ≤4KiB，按 64B 对齐计入可用 L1 1/64 的软件驻留预算；容量不足回退旧 scratch/reload 路径。首次消费者前 DMA 加载一次，所有后续消费者使用同一只读 L1 区域，原有物理 RAW/WAR/WAW 事件仍生效。未修改 DDR/INT4 ABI、动态 state、CPU 或硬件 RAM 容量。

| 可执行配对样例 | 指标 | 行块转发基线 | 加参数驻留 |
| --- | --- | ---: | ---: |
| GEMM→SiLU，128 行 | DDR 读有效载荷 B | 2320 | 2312 |
| 同上 | 参数 reload / 总指令数 | 1 / 15 | 0 / 14 |
| 同上 | Matrix/Complex overlap cycle | 131 | 162 |
| 同上 | 完整 CModel cycle | 96320 | 96320 |
| GEMM→SiLU，256 行 | DDR 读有效载荷 B | 4384 | 4360 |
| 同上 | 参数 reload / 总指令数 | 3 / 29 | 0 / 26 |
| 同上 | Matrix/Complex overlap cycle | 393 | 486 |
| 同上 | 完整 CModel cycle | 191996 | 191996 |

两例所有输出逐位相同；512B scratch 对齐/寿命浪费消除后，峰值 L1 各减少 512B（4928→4416、6976→6464），并不代表 8B 参数本身占用 512B。更复杂通用 Transformer 的编译检查重载 11→2、指令147→138；完整执行基线另有 status −4，未用它做数值/性能通过声明。

过细的 16 行 publication 候选增加 task/参数装载次数并降低 Matrix/Complex overlap，判负为默认调度；冻结候选与比较记录在 `.work/core_overlap_20261008`，正式版本保留既有 64 行 staging 的寿命重叠。97 项远端回归通过。本轮不改变 GEMM→SiLU 总周期，不把任务 active 或更多 overlap 当作 whole-token DDR90% 或 token/s 提升。精确数据为 `resident_parameters_comparison.json`，测试为 `final_parameter.tests.log`。


### 2026-10-08：完整行归约的驻留发布与字节区间依赖修复

将通用 Matrix→Complex 驻留发布从 ACT 扩展到 RMSNorm、LayerNorm 和无 mask Softmax。一个块必须完成全部 K、覆盖每行全部 feature、具有确定输出 scale，才允许发布；Complex 消费该块时，Matrix 可以在另一驻留区处理后续行块。gamma/beta 仍为普通不可变常量，装载和地址复用受事件保护。保留原行块大小，不以细切 feature、改变 token scale 或放松归约屏障制造重叠。当前准入限于单指令完整行长度 ≤256；更宽的分片 Norm、causal/外部 mask Softmax、partial state 均回退，不能据此声称 Qwen 的 896-wide RMSNorm 已接入。

先修复两项在有限 L1 路径暴露的正确性问题，再进行配对计时：

1. 多行 NORM/SOFTMAX 的输出 DMA 曾以整个张量为搬运范围，未生成的 scratch 尾部会覆盖其它块；现在连续行块只搬运 rows×length×element_bytes，strided 情况保留原保守路径。
2. 小范围写入曾删除整个重叠旧范围的 writer/reader 记录。Matrix 写 `4096..5120` 后 gamma 加载 `4096..4112`，原代码移除整个 Matrix owner，beta 加载 `4160..4176` 就可能提前运行并被 Matrix 覆盖。逻辑 storage-root 与物理 L1 两级依赖统一使用 `memory_access_hazards.subtract_access_interval`，只更新被写的字节，剩余范围保留 RAW/WAR/WAW owner；部分 in-place 读同样保留未写区间的 reader。

下表的“原路径”已包含上述正确性修复，仅关闭驻留发布；没有用错误 baseline 作性能对照。输入/权重/scale/舍入相同，三个算子各测试128/256行，所有2048/4096元素逐位一致；另与32行纯L1参考拼接逐位一致，并与独立FP64公式对照误差≤1个INT8 LSB。

| 完整指令运行（16列） | 原周期 | 驻留周期 | 周期下降 | DDR读+写有效载荷 B | 载荷下降 | Matrix/Complex overlap cycle | 峰值L1 B |
| --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| softmax，128行 | 136,920 | 97,348 | 28.90% | 8,456 → 4,360 | 48.44% | 0 → 419 | 3392 → 4416 |
| softmax，256行 | 273,196 | 194,052 | 28.97% | 16,648 → 8,456 | 49.21% | 0 → 1257 | 5440 → 6464 |
| rmsnorm，128行 | 137,016 | 97,444 | 28.88% | 8,520 → 4,424 | 48.08% | 0 → 411 | 3392 → 5440 |
| rmsnorm，256行 | 273,388 | 194,244 | 28.95% | 16,776 → 8,584 | 48.83% | 0 → 822 | 5440 → 7488 |
| layernorm，128行 | 137,144 | 97,572 | 28.85% | 8,584 → 4,488 | 47.72% | 0 → 411 | 3392 → 5440 |
| layernorm，256行 | 273,644 | 194,500 | 28.92% | 16,904 → 8,712 | 48.46% | 0 → 822 | 5440 → 7488 |

DMA active 也下降约29%，但 active 周期不是 AXI 有效 beat。DDR 载荷按实际 COPY/SPLIT 端点统计，未包含 burst padding、descriptor、延迟和方向切换；总周期来自当前指令级 CModel 调度模型。该结果证明通用编译路径的流量消除、正确性和跨引擎重叠，不是 DDR-timing SoC 性能。减少搬运后 DMA/compute overlap 的绝对计数可以降低，不据此判退。

远端 `ua437-tcp-relay` 108 项回归通过；证据 `.work/core_row_reductions_20261008/{comparison.json,final_comparison.log,final_regression.log}`。测试覆盖正常发布、feature/mask/alias/partial 拒绝、DMA块范围及逻辑/物理部分区间的依赖保留。Q25FUL2 独立静态 LLM linker 尚未迁移；没有新增 RTL、PE 或硬件 RAM，也没有宣称完整 token 的 DDR90%、PE95% 或 token/s 目标已达成。

### DDR 时序模型参数与审查边界记录

2026-09-09 的 MIF 窗口审查曾用 `DDR_T_CCD=2` 且关闭 LFM static DDR timing 的参数估算连续传输上限，该估算为 4 byte/cycle，不能用于 2 token/s 性能证明。后续模型 SoC 性能测试要求启用 `ENABLE_DDR_SIM=1`、`DDR_SIM_ENABLE_TIMING=1`、`DDR_T_CCD=1`，启动日志应打印 `SOC_DDR_MODEL enabled=1 timing=1 ... t_ccd=1`。该配置下仿真模型的连续数据拍上限为 8 byte/cycle；完整 token 周期仍须计入首拍、换行、仲裁和回压。此记录说明模型参数与估算边界，不表示板级 DDR 的实测带宽。
