# NPU 设计与验证交接

本文件用于接续 Transformer_NPU 的 VU13P 开发工作，说明当前硬件与软件结构、已经验证的功能，以及推理正确性、性能和时序的后续检查要求。

## 1 项目状态

| 项目 | 当前进度 | 完成条件 |
| --- | --- | --- |
| 对话正确性 | QFR2 版 CPU 和 CModel 通过三轮短事实测试。长记忆测试的第三轮未回答问题。旧 SoC 长对话出现内容重复和答非所问 | 同一模型和采样设置下，三轮中文回答切题，能保留指定实体和数值，并正常结束 |
| 32K 上下文 | Q25FUL2 支持配置 32,768 token 的 KV 容量，并复用位置程序 | 验证接近容量末端的实际填充、检索和继续生成。另行验证 32K 容量下约 1,024 个生成 token 的三轮性能 |
| SoC 吞吐 | 历史长对话已完成的轮次约为 2.75～2.78 token/s | 启用 DDR 时序模型，在 200 MHz 下按 UART 完整文字输出计时，目标 10 token/s |
| 单元利用率 | 历史计数显示矩阵供数、分组缩放和写回占用较多周期 | 在完整 token 区间检查 90% DDR 利用率目标，在各引擎有效计算窗口检查 95% 利用率目标 |
| FPGA | 部分算术模块有 200 MHz 独立实现结果，历史 L1 和 Complex 完整模块仍有违例 | XCVU13P-2FHGB2104I 上的最终 SoC 完成布局布线，setup、hold 均通过，存储和资源符合设计要求 |

## 2 总体设计

### 2.1 数据、指令与控制

RV64 CPU 负责 ChatML、会话、启动和 UART 输入输出。编译器生成模型权重、布局、参数和静态指令。NPU 从外存成批自主取指，命令前端解析指令和参数，任务调度器按事件依赖向 DMA、Matrix 和 Complex 分发工作。CPU 经 PLIC 响应电平中断，通过寄存器读取并显式清除 NPU 状态。软件等待目标程序停止工作且任务已退休。执行中途的短暂排空不能作为程序完成标志。

VU13P 配置的系统和 NPU 外存接口均为 256 bit，CPU 数据宽度为 64 bit。NPU 外存接口支持 64、128 和 256 bit 配置。DDR 仿真的单接口按 256 bit、200 MHz 计，原始数据率为 6.4 GB/s。板上两路 DDR4 的并行能力须根据控制器配置另行核实。L1BUF 容量为 2 MiB，采用分 bank 块 RAM。编译器安排 bank、缓存窗口和数据可被访问的区间，并用事件保护复用。宽读口为 Matrix 提供连续的打包数据，兼容端口服务 DMA 和 Complex。提高供给能力时须同时检查逐 bank 仲裁、等待、读写冲突与布线扇出。

### 2.2 计算单元与分块执行

Matrix/Vector 共用可配置阵列。VU13P 默认 128 个物理 PE，W4A8、W8A8、W16A16 的理论峰值分别为 1,024、512、128 MAC/cycle。200 MHz 下，按一次 MAC 计两次运算，W4A8 理论峰值为 409.6 GOPS。批量 prefill 利用 M 方向复用权重，单序列解码利用列和 K 方向并行。实际吞吐受有效行列、L1 供给和分组输出限制。

Matrix 在 L1 预取 A、B 和逐列缩放参数。分组部分和经乘数与移位转换到公共指数后宽位累加，完成所有组后进行一次舍入和饱和。前一组操作数完成捕获后即可开始读下一组参数。编译器通过事件控制 DMA 预取、当前计算和结果写回的重叠。跨层 Q 权重默认预取两批，四批配置须复查高地址缓存窗口的占用期间和性能收益。

Complex 负责 Norm、SiLU、指数、Softmax、在线注意力及类型转换等运算。两条物理混合 FMA 流水理论上每拍接收 2 个 FP32 或 8 个 FP16 元素。反馈更新和 L1 读写限制整条指令的实际吞吐。分块后，可交错独立注意力头及数据行，并在 Matrix 交付完整数据块后尽早启动后处理。用事件维护从分块准备到结果交付的顺序，并分别测量 DMA 读写、Matrix 与 Complex 同时工作的周期。

### 2.3 可重复执行的 32K 程序

Q25FUL2 使用一份静态位置程序和持久 KV 数据区，逐步更新 token 和位置。位置程序记录数为 1 时，执行位置数由 KV 容量和可复用配置决定。Q25FUL1 的位置专用记录按其自身格式检查。真实对话从空 KV 开始处理 ChatML，轮次之间只增加新的前缀。每个 token 解码后经 UART 发送文本，UTF-8 跨 token 时以完整字符输出为准。

接口、模块和程序细节见 [总体规格](<NPU 指令与硬件架构设计 Spec.md>)、[模块设计分册](module_spec/README.md)、[VU13P 扩容设计](VU13P_200MHz_NPU扩容设计.md)和 [32K 对话设计](Qwen2.5-SoC-32K完整对话设计与验收报告.md)。

## 3 性能问题与诊断方法

| 运行条件 | 测量项 | 结果 |
| --- | --- | ---: |
| 旧版 128 PE、四个在线 PV lane，真实“你好” | UART 整轮输出，包含 prefill | 3.221 token/s |
| 同一次运行 | UART 解码 | 8.408 token/s |
| 三个历史长对话任务已完成的轮次，上下文 666 | UART 整轮输出，包含 prefill | 2.746～2.785 token/s |
| 同一批历史长对话轮次 | UART 解码 | 3.711～3.760 token/s |
| 旧版“你好”内部 308,000,000-cycle 解码区间 | DDR 有效读写字节数占接口峰值比例 | 35.08% |
| 同一区间 | Matrix 与 Complex 同时工作周期比例 | 5.15% |
| 同一区间 | Matrix 计算期间有效 PE 槽位比例 | 25.26% |

短问候数据来自 [SoC 对话与吞吐记录](logs/SoC三轮对话修复与吞吐优化_20261103.md)。长对话数据来自远端 `soc_scaleup_1024mac_8pv_20261024`、`soc_scaleup_fused_1024mac_8pv_20261024` 与 `soc_timing_three_turn_20261025` 的 `.stdout`。三个任务最终均以退出码 1 结束，部分回答重复文本。这些数字只代表已完成的单轮。

10 token/s 的平均预算为 20,000,000 cycle/token。旧长对话仅解码约需 53～54 million cycle/token。在 256 bit 接口上，目标周期内最多传输 640 MB，按 90% 效率为 576 MB。应将权重、指令、参数、KV 和写回字节全部纳入预算。若单序列解码每个四位权重只读取和使用一次，DDR 每拍仅能送达 64 个权重。此时持续支撑 1,024 MAC/cycle 需要约 16 倍的权重复用或相应的片上驻留。应先测量供数和计算窗口，再决定是否增加 PE。

1. **固定运行条件。** 保存修订、权重和模型包哈希、构建命令、实际 PE 和 PV lane 数、位宽及 DDR 参数。在 30、256 和 1,024 个历史 token 等位置分别检查。区分首字延迟、完整轮次速率、解码速率与宿主仿真速度。UART 解码速率取两个实际文字完成时刻间的 token 数和时间差。
2. **核算 DDR 流量。** 依据 AXI 握手统计读、写及同时发生的周期，按地址范围分开权重、参数、指令、描述参数、KV 和结果。优先检查同一 token 内重复读取权重面板和描述参数的次数。工具为 `soc/tools/analyze_qwen25_ddr_traffic.py` 与 `soc/tools/analyze_qwen25_chat_cycles.py`。
3. **缩短 Matrix 等待。** 分别测量 L1 等待、有效计算、组参数准备、宽累加和结果写回。K=128 时，满阵列平均每拍形成 8 列分组部分和。缩放服务速率应匹配此平均值，最终写回速率还取决于完整 K 长度。继续比较计算、下一组预取和前一组输出的重叠时间。
4. **缩短 Complex 等待。** 按操作统计供数、有效算术、反馈等待和写回时间。对 32、64 和 128 token 分片测量分段注意力。保留因果掩码，以及在线 Softmax 的最大值、分母与分子更新顺序。无数据依赖的 Matrix 和 Complex 操作可在不同分片上同时执行。
5. **先测短程再跑完整对话。** 使用 `make npu-token-estimate NPU_ESTIMATE_DOCUMENT=… NPU_ESTIMATE_CONTEXT=1024` 及同配置短程 RTL 周期校准任务成本。估算后再运行完整 SoC 测试。统计总时间时使用周期区间的并集，分别列出重叠时间，避免把同一周期多次相加。

关联资料为 [性能估计方法](NPU短程性能估计与窗口调度设计.md)、[引擎吞吐分析](Matrix与Complex吞吐匹配分析.md)和 [真实 prefill 设计](Qwen2.5真实Prefill流水与性能优化设计.md)。

## 4 推理精度与待验证方案

### 4.1 数值设计与已有检查

原生 AWQ Decoder 使用分组 W4 code、zero point 和 scale。动态 A8 按 token 选择激活尺度，Matrix 分组合并后只执行一次最终舍入。QFR2 通过现有 `FP32_REQUANTIZE` 操作对 binary32 输入值和尺度执行整数运算，最后以最近偶数舍入并裁剪至 INT8 或 INT16。该原语已通过独立有理数参考、CModel、RTL 流水和完整 Complex 检查。QFR1 用于兼容之前的模型包。其余浮点计算使用 Complex 支持的精度和顺序，关键环节包括全行 RMSNorm、融合乘加、SiLU、RoPE 及在线注意力分片更新。

LM Head 是已测得的敏感位置。固定 46-token 历史、保持浮点 Decoder 时，单独替换 W4 Head 后 logits KL 为 0.260823，top-32 交集为 28。C++ 浮点激活 AWQ 参考相对 Python AWQ 的 KL 约为 1.08×10⁻¹¹。原生导出提供逐组逐列权重尺度，默认输出 INT16 logits，列间排名使用统一输出尺度。INT16 出口可保留更小的 logit 差异，权重本身的量化误差仍需单独处理。

CPU/CModel 高精度候选保留 FP16 嵌入，使用有效 W8 Head 与双 A8。双 A8 对首遍量化残差再次编码并合并计算结果，需要证明 RTL 能让两遍计算复用同一片上权重。有效 W8 Head 增加的外存读取也应计入预算。该候选的配置与原生 INT16 出口不同，比较时须核实包清单。资料见 [RTL 数值方案](高精度量化策略RTL适配设计.md)、[LM Head 设计](LMHead逐列尺度与高精度输出设计.md)和 [逐层精度测量](logs/CModel长对话精度排查与修复_20261108.md)。

### 4.2 三轮对话结果

短事实测试使用空 KV、真实 prefill 和采样。QFR2 版 CPU 与 CModel 的 49,104 个内部检查点、24 份 logits 记录和 24 个 token 一致。两端都保留了名称和校验数字，实际历史最大为 120 token。两端共用部分 Complex 功能实现，仍需以独立 RTL 检查排除共同误差。详见 [QFR2 验证记录](logs/精确整数重量化RTL与CModel验证_20261108.md)。

同候选的长记忆测试设置 32K 容量、每轮最多 341 个新 token、temperature 0.7、top-p 0.8、top-k 20、repetition penalty 1.1、seed 42。两次程序均以退出码 0 完成，但第三轮都回答“对不起，我无法继续这个对话。”，未完成记忆和阐述任务。结果位于远端 `/home/yusen/opt/npu_precision_20261108/exact_checks/` 下的 `memory_cpu.stdout`、`memory_cmodel.stdout` 及相应的 `.result.json`。原生 Python AWQ 也曾错误解释 DDR。模型本身的知识局限应通过同输入的原生参考检查。

### 4.3 后续检查顺序

1. 让 Python、CPU 和 CModel 使用同一 ChatML、输入 token、权重和固定实际历史。依次比较嵌入、Norm、Q/K/V、注意力、MLP、残差和 Head。记录 logits KL、top-k 交集、关键候选差值与饱和比例。
2. 分别更换 Head、A8 或 Complex 实现，观察误差变化。核查 Matrix 原始四位码、zero point、尺度、偏置、累加位宽和最终舍入。参考路径中超出硬件支持的操作须改用可执行指令，随后重新比较。
3. 同时运行事实记忆和开放解释。用 `compiler/tests/data/qwen25_open_three_turn_zh.txt` 复核开放回答，记录逐轮完整文字、停止原因和实际 KV 长度。先运行短时 SoC 数值测试，再运行真实长对话。
4. 32K 验证覆盖容量末端、KV 分片边界、RoPE 限制、事实检索和继续生成。填写最大实际 KV 长度，单独记录容量为 32K 与实际历史接近 32K 的测试。

## 5 面积与时序检查要求

### 5.1 最终 FPGA 实现

VU13P 目标周期为 5 ns。使用布局布线报告检查 setup WNS、hold WHS、TNS、未约束路径，以及 LUT、FF、BRAM、URAM 和 DSP 用量。历史生产 packed FP16 独立实现的 setup WNS 为 +0.220 ns，hold WHS 为 +0.011 ns。独立整数重量化流水的 setup WNS 为 +2.052 ns。历史 L1 兼容仲裁及 Complex 八 lane 的完整模块布线 setup WNS 分别为 −5.851 ns、−1.006 ns。使用最终 SoC 源码和配置重新测量集成结果。

优先检查 L1 地址分发、bank 授权到请求弹出的反馈路径，以及 Complex 请求、返回标记和状态的反馈路径。结合路径逻辑和布线时间决定是否局部保存控制或增加流水级。用连续供数、背压、复位、清除和并发仲裁测试验证修改后的周期行为。详见 [200 MHz 时序记录](logs/200MHz时序收敛_20261028.md)、[SoC 综合记录](logs/SoC仿真与200MHz综合核验_20261028.md)与 [Vivado 入口](../soc/vivado/README.md)。

### 5.2 容器内的 Yosys 前后比较

每项 RTL 修改使用相同综合脚本分别运行参考实现和候选实现。固定 Yosys、ABC 和 SystemVerilog 前端版本、顶层、源码清单、宏、参数、RAM 处理方式及综合选项。先保存参考版本的结果，再计算候选的变化。记录 Git 修订、命令、报告、网表和最长路径。Yosys 用于判断面积和组合级数是否恶化，目标器件的时钟周期仍由布局布线报告验证。

NPU 参考版本取每项 RTL 修改之前的可复现修订。以同一配置测量 NPU 单核及发生变化的子模块。面积与时序优化使用下表约束。只有明确变更 PE、总线位宽或存储容量时，才为该配置单独记录资源预算。

| 检查维度 | 检查方式 | 通过条件 |
| --- | --- | --- |
| 电路结构 | `hierarchy -check`、`check -assert`、`scc -expect 0` | 无组合环、多驱动及未驱动信号 |
| 锁存器 | `stat` 及网表中的 `$dlatch`、`$_DLATCH_*`、`LDCE` 等 | 数量为 0 |
| 负沿时钟触发器 | 核查 `$_DFF_N_*`、`FDRE_1`、`FDCE_1`、触发器时钟极性及反相时钟参数 | 数量为 0。低有效异步复位可以保留 |
| NPU 单核组合深度 | 展平后对通用 6-LUT 网表运行 `ltp -noff` | 相对参考结果，增加级数为 0 |
| 子模块组合深度 | 独立综合被修改的 Matrix、Complex、L1BUF 或控制模块 | 既有模块的组合深度不得增加。新增模块需按具体数据通路分配级数预算 |
| 逻辑面积 | 通用流程统计 `$lut`，器件流程统计 LUT1 至 LUT6，并单列存储和 DSP | 常规优化的逻辑 LUT 数不得增加，两种流程分别比较 |
| 存储实现 | 对照 RAM 容量、bank 数、端口及综合网表 | 大容量 RAM 保留为存储原语或黑盒，禁止因展开而产生大型 LUT RAM 或触发器阵列 |

SystemVerilog 可使用锁定版本的 `sv2v` 或 `read_slang` 处理，确保两次读取相同的源码清单和参数。以下通用流程假设 `design.v` 已包含所需模块和一致的 RAM 黑盒声明。NPU 模块运行时替换顶层名。

```tcl
read_verilog -sv design.v
hierarchy -check -top npu_single_core_top
proc
flatten
opt
fsm
opt
memory -nomap
check -assert
scc -expect 0
techmap
opt
abc -lut 6
clean
check -assert
scc -expect 0
stat
ltp -noff
write_json mapped.json
```

Artix-7 可使用 `synth_xilinx -family xc7 -top npu_single_core_top -flatten`，再执行结构检查、`stat` 和 `ltp -noff`。VU13P 的器件原语检查使用支持 `xcup` 的版本，结果单独建立参考值。器件网表中 `CARRY4` 会被计作路径节点。须使用同流程比较最长组合路径，并在明细中分别统计实际经过的 LUT、进位单元与 BRAM 读出后的逻辑级数。确认工具将触发器及同步 RAM 端口作为时序路径端点，必要时使用网表辅助统计。

NPU L1BUF 和其他大容量 SRAM 不得通过 `memory_map` 展开成触发器。器件流程须核实预期的 `RAMB36E1`、`RAMB18E1` 或相应系列原语已实现。通用流程可对 SRAM 包装模块 使用黑盒，保留外围端口寄存器，并在双方采用同样处理。报告需分别列出存储容量、bank 和端口数、逻辑 LUT、分布式存储与块 RAM 数。

## 6 运行入口与远端资料

交接检查中，CModel 49 项全部通过，驱动、QFR2 的 96 个数值用例、INT16 Argmax 的连续输入和背压测试通过。编译器定向检查执行 87 项，其中 2 项跳过，其余通过。完整编译器回归执行 857 项，报告 6 个失败、15 个错误和 52 个跳过，涉及 LFM2.5 校准文件与周期期望、Qwen 编译测试和部分旧 INT4 激活用例。Matrix 流式系统测试在交接前的 `940afd7` 与交接版本上均停在接收 12 项、完成 11 项。继续修改 Matrix 时，需先构造短任务序列定位最后一个未完成任务。

| 对象 | 命令 |
| --- | --- |
| 编译器、CModel、驱动 | `make compiler-test`、`make cmodel-test`、`make driver-test` |
| QFR2 和整数 Argmax | `make qwen25-exact-static-quant-test`、`make -C rtl/engines complex-exact-requant`、`make -C rtl integer-argmax-test` |
| Matrix 数据流 | `make -C rtl matrix-stream-test`、`make -C rtl matrix-int16-requant-test` |
| Qwen2.5 对照 | `make qwen25-python-cpu`、`make qwen25-cpu-chat`、`make qwen25-cmodel-chat`、`make qwen25-backend-parity` |
| 32K 模型和 SoC | `make qwen25-static-32k-package`、`make qwen25-cmodel-32k-dialogue`、`make qwen25-soc-chat-q25ful2` |

复用已有模型包时，在 `make qwen25-soc-chat` 设置 `QWEN25_SOC_CHAT_PACKAGE`，以 `QWEN25_SOC_CHAT_CONTEXT_TOKENS=32768` 指定容量。设置 PE、PV lane 和总线位宽后，核对实际构建参数。远端 `ua437-tcp-relay` 可使用 `VERILATOR_BUILD_JOBS=32 VERILATOR_THREADS=2`。复用远端已有权重和模型，记录 SHA-256。配置详情见 [编译器说明](../compiler/README.md)和 [Qwen2.5 部署说明](Qwen2.5-0.5B-INT4原生NPU部署与验证.md)。

远端工程 `/media/proj_tmp/Transformer_NPU/.work/logs/` 下，`.stdout` 保存 UART 对话，`.sim.log` 保存周期及带宽统计，`.sim.log.stderr` 保存仿真器诊断，`.exit` 保存任务退出状态。2026 年 12 月 15 日检查时，先前跟踪的五个旧 SoC 进程均已停止。其中四个的退出码为 1，`l1_postgrant_20261027/three_turn_1023` 无退出状态文件。接手时可使用旧对话输入复现问题，并用同一候选程序、模型包和硬件设置重新测量正确性与速度。
