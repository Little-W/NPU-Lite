# RTL 模块化重构与清理记录

## 目标与统计口径

本轮重构以综合 RTL 为范围：单个模块最多 1,000 行可执行/声明代码，不计注释与空行；重复的大组信号用 SystemVerilog `package` 中的类型组织；状态机按职责拆分并保持握手及周期语义；删除确认无用的模块和未连接逻辑；控制信号及关键内部信号使用准确中文注释。测试平台、综合探针和生成目录不纳入模块行数限制。

检查入口：

```sh
make -C rtl module-line-audit
```

该检查当前按要求对超限模块返回失败，直到全部 RTL 模块收敛到 1,000 行以内。

## 2026-10-11 当前基线（本轮复核）

自动审计统计 109 个 RTL 模块，5 个超过 1,000 行：

| 模块 | 非注释代码行 | 拆分优先级 |
| --- | ---: | --- |
| `npu_complex_controller` | 2,951 | 最高：控制状态机、写回决策与访存控制仍集中 |
| `npu_task_scheduler` | 2,684 | 高：拆分依赖跟踪及完成回收 |
| `npu_complex_engine` | 2,621 | 高：拆分共享运算/访存路由和子引擎实例组 |
| `npu_matrix_mqr4_controller` | 1,779 | 高：分层配置、分片调度和归约阶段 |
| `npu_single_core_top` | 1,395 | 中：拆分子系统连接和外设/中断适配 |

当前代码树已将 program sequencer、vector controller、mixed-FMA helpers、RMS/A8 和 Complex math sequence 的部分接口/辅助逻辑放入独立子模块或 package；这些改变先满足局部层级清晰和可复用性，尚未使全树行数门禁通过。

本轮清理 Complex engine 中未使用的 write-intent 影子信号、未使用 FIFO 空状态输出和局部别名。写冲突判断使用已注册的 L1 写请求队列头，移除的信号不参与仲裁、状态推进或对外端口；仍被复用模块接口保留的输出改为显式空连接。另为任务所有权、执行路由锁定和 FMA outstanding 计数补充中文注释。

验证在远端 `ua437-tcp-relay` 执行：`make -C rtl/engines lint` 和 `make -C rtl/engines complex-throughput` 均通过；完整 Complex 测试覆盖普通与回压流，FP32/FP16/fixed 长混合流分别为 3,604/1,058/3,358 周期，最终 `tb_npu_complex_engine PASS`。此项是未连接 RTL 清理和结构可读性改进，不宣称带来 LUT 净下降。

Complex 面积目标另行跟踪：最新可比 OOC 生产折叠实现约 40.7k LUT，距 35k 目标约 5.7k；仅通过删减未连接信号不能产生所需面积收益。后续每个算术复用或 lane 精简候选必须同时提供同源 OOC、功能回归、持续吞吐/回压数据和时序结果。降低吞吐的串行量化候选不作为达标方案。

### 2026-10-11 Complex 控制辅助逻辑拆分

将 `npu_complex_controller` 中 opcode/function 合法性检查、元素地址计算、L1 长度边界、总线 beat 边界、有符号 dtype 范围和 QADD 舍入除法等无状态函数移入 `npu_complex_controller_pkg.sv`。功能配置通过函数参数显式传入；没有改变状态机、请求握手或算术周期。controller 非注释代码由 3,438 行降到 3,305 行。SoC、VCS、Complex OOC 与引擎 Makefile 均加入 package 源文件，保持 package 先于引用模块编译。

同步修正 `npu_complex_controller`、`npu_complex_mixed_fma_stream` 与在线 Softmax 的信号声明顺序；RoPE 系数寄存器收窄到实际读写的 16 bit。远端 `make -C rtl/engines lint` 通过，`complex-throughput` 在正常与回压模式均通过，FP32/FP16/fixed 长流周期分别为 3,604/1,058/3,358。

包含 controller package 的 Complex OOC 已在 XC7A200T-3 完成：22,541 LUT、17,925 FF、66 DSP48E1、8 个 RAMB36；报告的 worst setup slack 为 +2.275 ns，hold slack 为 +0.019 ns，综合 0 errors/0 critical warnings。该 OOC 在最后一次把 `convert_operand` 声明前移同步到远端之前已经读入源文件，故日志仍记录这一条 8-6901 声明顺序提示；修正后的版本已通过后续远端 lint。该日志为 `.work/complex_refactor_20261011/ooc_final.log`，报告在同目录 `ooc_final/`。

当前整树审计仍有 7 个超限模块（详见表格；`npu_complex_controller` 已降至 3,305 行），因此模块行数门禁尚未通过。此次 OOC 结果只说明该 Complex 配置综合成功，不代表全 SoC 面积/时序验收。

### 2026-10-11 Inline descriptor 派生字段重构

将 `npu_inline_desc_decode` 的 dtype/存储布局/引用地址工具函数提取到 `npu_inline_desc_decode_pkg.sv`。AREF 的输入、权重、工作区、输出和 KV 基址作为显式参数传入，去掉了对模块端口的隐式捕获。随后将 direct GEMM 的 M/N/K、group/profile 地址、GATHER 范围与常规矩阵尺寸、尾块、行跨度和 tile 字节数打包为 `npu_inline_predecode_t`，由纯函数一次生成；主指令译码仍负责 opcode 合法性与 2 KiB descriptor 字段填充。模块非注释代码由 1,651 降至当前审计的 1,361 行，地址与尺寸计算集中在一个有类型的记录中。

更新了 RTL、SoC、VCS、Matrix OOC 与 scheduler OOC 源清单。远端 `make -C rtl control-test` 通过；较深的 packed-predecode 版本随后单独运行 `make -C rtl external-desc-integration-test`，覆盖 opcode 48/50 与 external descriptor admission，最终 `TB_EXTERNAL_DESC_SCHEDULER_INTEGRATION_PASS`。之后继续按指令族拆分 Complex inline decoder，记录见下节。


Vector 专用回归发现 testbench 仍把 W4A4 当成可执行指令，而控制器已明确把 INT4 输入乘法标记为 `DTYPE_UNSUPPORTED`。更新两个偶数/奇数 W4A4 用例，检查错误在任何 L1/PE 请求前返回，保留 INT8、INT16、W4A8 及地址边界覆盖。远端 `make -C rtl/engines vector` 通过，`tb_npu_vector_engine PASS pe_requests=44`。这修正的是测试与当前合同的偏差，没有重新启用 W4A4。

同步修复后在远端重跑 Matrix/Vector XC7A200T-3 OOC。RTL elaboration 和综合通过，综合 0 errors/0 critical warnings；`opt_design` 后为 41,426 LUT、37,237 FF、21 RAMB36、17 RAMB18、71 DSP。10 ns OOC setup slack 为 +1.254 ns；hold 有 16 个端点失败，最差 -0.011 ns。OOC clock port 未设置 `HD.CLK_SRC`，报告不包含顶层时钟网络延迟，因此这些数字用于当前源码结构比较，不能代替 SoC place-and-route 时序验收。报告位于 `.work/module_refactor_20261011/matrix_ooc_retry/`。综合阶段有大量普通 unused/unconnected port 警告，虽然没有 critical warning，仍需逐类核实并清理。

### 2026-10-11 DMA burst 与游标计算拆分

从 `npu_dma_datapath` 抽出 `npu_dma_fast_burst_window`，独立计算行/region/page 边界、当前 burst 长度和二/三段 lookahead 资格；将 opcode 对应的游标推进决策抽出到 `npu_dma_cursor_advance`；把 region 地址边界比较函数移到 `npu_dma_address_pkg`。寄存器更新仍保留在 datapath，子模块均为组合逻辑。主模块从 1,097 行降到 976 行，功能算法和时序状态推进未改写。同步移除了已无消费者的四个 fast-window limit 保存寄存器，清除了无负载状态。SoC、RTL Makefile、引擎 Makefile 与 VCS filelist 均加入新源文件。远端 `make -C rtl/engines dma` 最终回归通过，覆盖 DMA engine、system-to-L1 stream 与 AXI-Stream RX；burst bench 的 8 KiB 对照仍为 3,959 周期（16-beat）与 3,173 周期（256-beat）。

DMA 最终验证日志为 `.work/module_refactor_dma_final_20261011.log`，控制回归和 Vector 回归分别记录在 `.work/module_refactor_control_latest_20261011.log` 与 `.work/module_refactor_vector_20261011.log`。Matrix/Vector OOC 结果见 `.work/module_refactor_20261011/matrix_ooc_retry/`。上述长时间仿真和综合均在远端 `ua437-tcp-relay` 完成。

### 2026-10-11 Complex inline descriptor 解码拆分

将 opcode 26–51 中属于 Complex 引擎的合法性检查和 descriptor 展开逻辑迁入
`npu_inline_complex_desc_decode.sv`。主 `npu_inline_desc_decode` 保留公共 header、opcode/engine 输出，
并仅在 Complex opcode 时选择子模块结果；cmd128 编码、descriptor 字段和指令周期未改变。主模块从
1,361 行降至 786 行，子模块为 641 行；拆分时全树由 91 个模块/8 个超限项变为 92 个模块/7 个超限项。

已更新 RTL、SoC、VCS、Matrix OOC 和 scheduler 探针使用的源清单；历史综合快照
`rtl/syn/filelist.f` 仍指向独立的 `rtl_snapshot`，不属于当前 RTL 构建。远端
`make -C rtl control-test` 完成，日志为 `.work/module_refactor_inline_complex_20261011.log`：
33 条 `PASS`、0 条 `FAIL/%Error`，覆盖 inline 指令进入 scheduler 并展开 Complex command。
随后 `make -C rtl/engines matrix` 完成，日志为
`.work/module_refactor_inline_complex_matrix_20261011.log`，最终 `tb_npu_matrix_engine PASS`。
控制回归仍报告既有 decoder package 的 `UNUSEDSIGNAL` 提示；本次 Complex 子模块未增加警告。
该拆分只确认层级、行数与功能回归改善，尚无面积收益数据，不能据此声称 Matrix/Complex 面积目标已达成。

### 2026-10-11 移除未接入执行层的 MQR4 summary reducer

生产层级引用扫描确认 `npu_matrix_mqr4_summary_reduce` 没有任何实例，只有其独立 testbench 调用；
MQR4 controller 使用自己的 RED 状态与寄存器完成控制路径。该孤儿原语曾被 SoC/VCS/OOC 源清单和
默认 `engines test` 收入，容易造成“已经集成 summary reduce”的错误印象。现删除原语、专用
testbench 和对应测试目标，并从生产及 OOC filelist 移除引用；实际在用的
`npu_matrix_mqr4_final_rne` 保留。MQR4 功能完整性不因此提升，独立实现缺口仍需单独验收。

删除后审计为 91 个 RTL 模块、7 个超限模块。此项是死代码/源清单清理，不会降低综合 LUT：未实例化
模块本来不会进入综合网表。同步远端并删除旧文件后，`make -C rtl/engines matrix` 通过，最终
`tb_npu_matrix_engine PASS`；日志为 `.work/module_refactor_orphan_mqr4_matrix_20261011.log`。
顶层 lint 首次发现通用源清单把 Complex math 与 Vector package 排在使用它们的 module 后面；将全部
engine package 放到 `PKG_SRCS`，并从 wildcard module 集合排除重复项后，远端
`make -C rtl lint` 通过，日志为 `.work/module_refactor_orphan_mqr4_toplint_20261011.log`。lint 仍报告
Matrix PE 的未驱动/未使用 generate 分支信号、若干空 FIFO/子引擎端口、unused package 常量以及
L1 常量比较提示；这些是后续待清理项，本次没有用 lint suppression 隐藏。RAM 属性检查新增对
`npu_byte_lookup_table` 2-Kibit async standalone fallback 的精确豁免；SoC 生产实例使用同步 BRAM
模式，豁免只作用于不在 SoC 层级的配置分支。

## 后续拆分顺序

继续拆 `npu_complex_controller`、`npu_complex_engine`、`npu_task_scheduler`、`npu_matrix_mqr4_controller`、`npu_matrix_scalar_engine` 和 SoC top。Direct Array controller 已在 2026-10-11 收尾到 998 行。每次拆分后运行对应远端 Verilator lint/回归，并用 `module-line-audit` 复查行数。只有代码树全部通过行数门禁、死代码扫描无误报遗漏、功能/性能不回退并完成目标 FPGA 综合后，才可标记本轮重构完成。

### 2026-10-11 Direct Matrix 命令几何校验拆分

新增 `npu_matrix_direct_command_geometry`，集中计算 Direct GEMM 的 M/N/K 形状支持、W4A8/W6A8 特例、输出拓扑与最后 A/B 分组，并在命令接收前给出合法性结果。子模块只组合读取解码后的 descriptor 字段；控制器仍持有命令寄存器、任务状态和所有访存/PE 握手，因此没有新增时钟周期或改变请求顺序。控制器仅保留后续寄存器装载需要的窄字段（M/N 5 bit、K 13 bit），并通过显式参数传递 MQR1 requant 能力。

新源已加入 RTL 总 Makefile、引擎专项 Makefile、SoC filelist、VCS filelist 与 Matrix/Vector OOC Tcl。远端 `make -C rtl/engines matrix` 通过，包含 Direct-only 路由拒绝、W4A4 边界拒绝、Scalar fallback 与 `tb_npu_matrix_engine PASS`；`make -C rtl/engines matrix-direct-array-verilator` 也通过，覆盖 W4A8/MQR2/MQR3 量化、分组 profile、K=4864 down projection 与 PE 利用率场景，最终 `TB_NPU_MATRIX_DIRECT_ARRAY_ENGINE_PASS`。编译仍提示 PE generate 分支与空端口等既有警告，未隐藏这些提示。本次拆分使审计模块总数从 91 增至 92，超限数仍为 7；Direct controller 降至约 1,387 行，仍需继续拆分量化输出和访存仲裁逻辑，不能宣称该模块或全树行数门禁已通过。

### 2026-10-11 Direct Matrix 重量化发射通路拆分

从 Direct Array controller 中抽出 `npu_matrix_direct_requant_issue`，集中处理 MQR1 profile 参数合法性检查、requant lane/scale 拼装、输出类型对应的分块计数，以及 `npu_matrix_requant_pipeline` 实例。父控制器继续拥有任务状态、参数/profile 访存、输出缓存和完成握手；发射使能与 flush 条件保持原状态译码，因此没有增加流水周期。子模块只保留配置的 `ROW_REQUANT_LANES` 宽度，避免把未使用的高位临时总线留在新层级。测试中依赖内部调试信号的层级引用同步改为经过 `u_requant_issue`。

新文件已加入 RTL/Engine Makefile、SoC/VCS filelist 和 Matrix/Vector OOC Tcl。远端 `make -C rtl/engines matrix-direct-array-verilator` 通过，覆盖 Direct GEMM、MQR1/2/3、compact row、AWQ 分组 profile、K=4864 分块及 PE 利用率用例，最终 `TB_NPU_MATRIX_DIRECT_ARRAY_ENGINE_PASS`；`make -C rtl/engines matrix` 通过，最终 `tb_npu_matrix_engine PASS`；`make -C rtl lint` 通过。lint 仍显示 PE generate 分支、空连接、未使用 package 常量及 L1 常量比较等既有提示，没有用 suppression 隐藏。

当前 `module-line-audit` 为 93 个模块、7 个超限模块。Direct controller 从几何校验拆分后的 1,387 行降至 1,202 行，新增 requant 子模块为 246 行；这次仍未将 Direct controller 压到 1,000 行以内，后续需继续分离访存接口/输出缓存职责。验证结果证明功能回归通过，不等同于 OOC 面积或 FPGA 时序结果；新层级的 LUT/WNS 变化尚未综合测量。

### 2026-10-11 Direct Matrix 面板与 L1 路由拆分

将 Direct Array controller 的面板请求仲裁、响应 ready、紧凑 C 与量化结果的 L1 地址/写数据选择、A-cache 同步读写握手移入 `npu_matrix_direct_l1_interface`。请求生成保持组合逻辑，controller 仍负责所有计数器、状态推进和错误处理；profile 预取只在原有的组间窗口触发，B-only 面板请求仍要求先拿到 A-cache 读响应 credit。FSM 类型移入 `npu_matrix_direct_array_pkg`，controller 与路由子模块共用同一枚举定义，避免复制状态编码。新子模块的量化写数据与 cache 索引端口按实际消费者收窄，未保留未用的高位。

新 package 和接口模块已加入 RTL、Engine、SoC、VCS、Matrix/Vector OOC 与单模块综合探针的源清单。远端 `make -C rtl/engines matrix-direct-array-verilator`、`make -C rtl/engines matrix` 及 `make -C rtl lint` 均通过；Direct 回归覆盖 profile prefetch、compact C、缓存 A 和各量化模式，Matrix 回归通过，顶层 lint 仍有既有未使用信号、空端口及 PE generate 分支提示。

本次接口拆分减少约 94 行，使 Direct controller 从 1,202 行降至 1,108 行；全树审计为 94 个模块、7 个模块超限。Direct controller 仍需继续拆分约 108 行，行数门禁没有通过。本次没有运行 OOC 综合，因此不能据结构拆分推断 LUT 或 WNS 改善。

### 2026-10-11 Direct Array 控制器模块化收尾与验证

继续将 Direct Array controller 的状态/输出映射、静态命令配置寄存器、requant 输出打包，以及 profile 预取和紧凑 profile 展开拆为 `npu_matrix_direct_array_status`、`npu_matrix_direct_command_config`、`npu_matrix_direct_quant_output_pack` 和 `npu_matrix_direct_profile_store`。FSM 状态和握手所有权仍留在 controller；子模块通过显式字段传递配置与数据，不增加任务周期或改变 L1/PE 请求顺序。共享 FSM 与整数求和辅助函数放在 `npu_matrix_direct_array_pkg`。RTL、SoC、VCS、OOC 及探针 filelist 均加入新源。

拆分期间 Direct Array 回归曾捕获状态子模块面板端口过窄造成的 W4A8 输出错误；将面板及操作数数据总线恢复为 2048 bit 后回归通过。随后把几何模块输入从整条 descriptor 收窄为显式尺寸字段，收窄未用的状态/响应字段并清理子模块未用信号。当前 `npu_matrix_direct_array_controller` 为 998 行非注释代码，满足 1,000 行门限。

远端 `ua437-tcp-relay` 验证：`make -C rtl/engines matrix-direct-array-verilator` 通过，覆盖 MQR1/2/3、AWQ 分组 profile、compact C/A、K=4864 和 PE 利用率检查；改变面板间隙后的复测通过。`make -C rtl/engines matrix` 通过，包含 MQR4 路由拒绝、W4A4 Direct 拒绝、Scalar fallback 与局部 PSUM 检查。随后补跑完整 `make -C rtl control-test`，外部 descriptor admission、scheduler prefetch/依赖等待、双 Matrix 调度、命令前端和 inline scheduler 用例通过。最后 `make -C rtl lint` 通过并编译 105 个 RTL 模块；Direct Array 新层级没有新增 lint 警告，其他历史模块仍有未驱动/未使用、宽表达式和 reset 风格混用等提示，没有通过全局 suppression 隐藏。此前分模块日志为 `.work/module_refactor_direct_narrow_ports_20261011.log`、`.work/module_refactor_direct_panel_gaps_final_20261011.log`、`.work/module_refactor_matrix_narrow_ports_20261011.log`、`.work/module_refactor_rtl_lint_narrow_ports_20261011.log`；本轮完整控制回归和 lint 是直接在远端同步工作树执行。

当时的全树行数审计包含 98 个模块、6 个超限项：Complex controller/engine、task scheduler、MQR4 controller、Matrix scalar engine 和 SoC top。后续 Scalar 拆分结果见下一节。功能回归和 lint 通过不等同于 LUT/WNS 改善；该次未运行 OOC 或 SoC 综合。各节记录的模块数均是对应时间点的快照。

### 2026-10-11 Scalar Matrix 描述符校验拆分

将 `npu_matrix_scalar_engine` 中的 descriptor 合同检查抽为无状态组合模块
`npu_matrix_scalar_validate`；共享 FSM 枚举及 beat/PE 协议小函数移入 `npu_matrix_scalar_pkg`；
L1 请求地址/数据选择和 response-ready 状态译码移入 `npu_matrix_scalar_l1_issue`。主状态机仍拥有
状态推进、地址寄存器、PE 与 L1 事务握手。另将 17 处重复的错误码/故障地址/local-psum 失效收尾
收敛到组合任务 `scalar_fail`。这些改动不新增状态或等待周期，不改变对外握手和 datapath 时序。
新 package/module 已加入 Engine/RTL/SoC/VCS/OOC 清单。

Scalar controller 从 1,626 行非注释代码降至 **965 行**，满足 1,000 行门限；校验模块 171 行，L1
译码模块 80 行。全树审计为 100 个 RTL 模块、5 个模块超限。远端源树曾落后本机，初次远端运行未包含
新 helper，故不计入验证；同步当前 RTL 源码后，强制重编译的 `make -B -C rtl/engines matrix` 通过：
MQR4 路由拒绝、W4A4 Direct 边界、INT8/INT16 scalar fallback、local-psum 顺序/错误/溢出和 requant
用例均通过，最终 `tb_npu_matrix_engine PASS`。随后完整 `make -B -C rtl lint` 通过，Verilator 编译
108 个模块；lint 命令行确认新 package 与两个 helper 均进入 SoC 顶层清单。Scalar validator 仍有
一条 `UNUSEDSIGNAL` 提示，指向它不负责校验、但父控制器/数据通路仍使用的 descriptor 字段；其余
新 helper 未产生缺失模块错误。全局既有宽度、空端口、未使用和 PE generate 分支告警继续保留。
日志：`.work/logs/module_refactor_scalar_final_20261011.log`、
`.work/logs/module_refactor_rtl_lint_final_20261011.log`。
本次是功能与层级重构，没有 OOC/SoC 综合数据，不能据此声称面积或时序改善。

### 2026-10-11 Direct Array 控制器拆分收尾与验证

继续将 Direct Array controller 的状态/输出映射、静态命令配置寄存器、requant 输出打包，以及 profile 预取和紧凑 profile 展开拆为 `npu_matrix_direct_array_status`、`npu_matrix_direct_command_config`、`npu_matrix_direct_quant_output_pack` 和 `npu_matrix_direct_profile_store`。FSM 状态与握手所有权仍留在 controller；子模块通过显式字段传递配置与数据，不增加任务周期或改变 L1/PE 请求顺序。共享 FSM 与整数求和辅助函数放在 `npu_matrix_direct_array_pkg`。RTL、SoC、VCS、OOC 及探针 filelist 均加入新源。

拆分期间 Direct Array 回归捕获状态子模块面板端口过窄造成的 W4A8 输出错误；将面板及操作数数据总线恢复为 2048 bit 后回归通过。随后把几何模块输入从整条 descriptor 收窄为显式尺寸字段，收窄未用的状态/响应字段并清理子模块未用信号。当前 `npu_matrix_direct_array_controller` 为 998 行非注释代码，满足 1,000 行门限。

远端 `ua437-tcp-relay` 验证：`make -C rtl/engines matrix-direct-array-verilator` 通过，覆盖 MQR1/2/3、AWQ 分组 profile、compact C/A、K=4864 和 PE 利用率检查；改变面板间隙后的复测通过。`make -C rtl/engines matrix` 通过，包含 MQR4 路由拒绝、W4A4 Direct 拒绝、Scalar fallback 与局部 PSUM 检查。`make -C rtl lint` 通过并编译 105 个 RTL 模块；Direct Array 新层级没有新增 lint 警告，其他历史模块仍有未驱动/未使用和空端口提示。日志为 `.work/module_refactor_direct_narrow_ports_20261011.log`、`.work/module_refactor_direct_panel_gaps_final_20261011.log`、`.work/module_refactor_matrix_narrow_ports_20261011.log`、`.work/module_refactor_rtl_lint_narrow_ports_20261011.log`。

最新全树行数审计包含 98 个模块、6 个超限项：Complex controller/engine、task scheduler、MQR4 controller、Matrix scalar engine 和 SoC top。功能回归和 lint 通过不等同于 LUT/WNS 改善；本轮未运行 OOC 或 SoC 综合。此前各节记录的模块数是对应时间点的历史快照。

### 2026-10-11 MQR4 共用 L1 端口选择拆分

将 MQR4 状态机中的共用 L1 请求源选择和响应 ready 合并逻辑抽到
`npu_matrix_mqr4_l1_port`。控制器仍产生各状态的有效条件、地址、写数据和字节使能；子模块负责
互斥源的掩码合并，不新增寄存器或等待周期。Profile 流、scratch、激活求和、wide 累加、最终
wide 读取和普通单笔事务仍共用原来的 L1 接口，因此响应排空与错误状态推进由原状态机管理。

新模块已加入 RTL/Engine Makefile、SoC/VCS filelist 和 Matrix/Vector OOC Tcl。远端强制重编译
`make -B -C rtl/engines matrix-mqr4-exec` 通过，覆盖 MQR4 v2/v3/v4、K=256/多行累加、紧凑和
legacy wide、最终阶段预取，以及测试台报告的 Direct reuse 与 PE issue 统计。该测试使用现有完整
MQR4 引擎 testbench；本次没有单独新增仿真用例。MQR4 主控制器减少约 35 行，仍超过 1,000 行，
该拆分是分阶段重构的一部分，不代表行数目标已经完成。完整 RTL lint 和 SoC/OOC 综合尚未在本次
复测。

在 MQR4 接口拆分后、Complex 数学译码拆分前的行数审计快照中，超限 synthesizable module 为 5 项：scheduler（2,818 行）、Complex controller（3,305 行）、Complex engine（2,618 行）、MQR4 controller（1,782 行）和 SoC top（1,594 行）。Scalar engine 为 965 行，Direct Array controller 为 998 行。后续仍需继续拆分 Complex 控制阶段和 scheduler 事件/派发边界。

### 2026-10-11 Complex 数学请求译码拆分

将标量 Complex controller 的数学动作枚举、phase 编码和请求/响应字段打包到
`npu_complex_controller_pkg`，并将 `math_action_q` 到浮点操作码及两个操作数的组合译码移入
`npu_complex_math_request_decode`。状态机仍控制请求发起、响应接收和状态推进；译码子模块无寄存器，
不改变共享数学流水的握手周期。把 `npu_complex_math_seq_pkg` 放到 controller package 之前，确保
操作码定义和 package import 顺序明确。

远端 `make -B -C rtl/engines complex` 通过，覆盖 Online Softmax、INT8 Argmax/QACT、RMSNorm、
QADD/QMUL 和各类 requant，最终 `tb_npu_complex_engine PASS`。测试目标原先漏掉其 testbench 实际
实例化的 `npu_pipelined_memory_model`，补齐源清单后才得到有效回归。远端 `make -B -C rtl lint`
通过，Verilator 编译 110 个模块；保留原有空端口、位宽和未使用信号告警。当前 Complex controller
由 3,305 行降至 **3,111 行**，新译码器为 180 行；二者仍未满足 1,000 行门限，后续需按算子类别
拆分控制阶段。该重构没有 OOC/SoC 综合数据，不据此声称 LUT 或时序改善。

### 2026-10-11 Scheduler 纯状态分类拆分

把 task state/status 映射、engine 结果与 mask 判定、错误信息编码和 Event wait 分类移入
`npu_task_scheduler_pkg`。这些函数只依赖输入字段，不持有状态；`EVENT_COUNT` 仍由模块参数提供，
并按 8 bit 显式传入，因此不同 Event 表深度继续使用相同的边界检查。调度器保留任务队列、事件
读端口、派发仲裁和状态寄存器，未改状态转移或握手时序。RTL、SoC、VCS、综合文件列表和 scheduler
探针均加入新 package。

远端 `make -B -C rtl control-test` 通过，覆盖程序序列器、外部 descriptor 集成、调度器派发预取、
`TASK_SLOTS=1/3/5` 的等待事件扫描、join/fence、结果存储、双矩阵派发和 inline 指令调度；随后
`make -B -C rtl lint` 通过，Verilator 编译 111 个模块。lint 仍显示历史未使用信号/参数、位宽、
常量比较和同步/异步 reset 混用告警，本次拆分没有新增 fatal。调度器从 2,818 行降至 **2,737 行**，
仍远大于 1,000 行；本次只完成纯转换逻辑的首层拆分。此项是层级整理，不宣称 LUT 或时序改善，
也没有以 lint 通过替代 FPGA 综合验收。

### 2026-10-11 Complex RMS/A8 父子接口同步与全树回归

RMS/A8 数据通路改为整数归约和定点输出后，不再使用共享 FMA0 的请求握手和结果；父级
`npu_complex_engine` 仍保留三条过期的命名端口连接，造成 elaboration `PINNOTFOUND`。移除过期连接后，
FMA1 和 math 流水仍按原握手使用。为避免把不完整的信号打包误记为有效重构，本轮撤销了此前试验的
Complex 子引擎 packed struct 转换；它曾破坏完成路由和 L1 ready/valid 选择，不能作为已完成成果。

本机 Verilator 5.040 强制回归通过：`make -B -C rtl/engines complex`（online PV、ARGMAX、QACT、
RMS/A8、QADD/QMUL 和 requant，最终 `tb_npu_complex_engine PASS`）；`make -B -C rtl/engines matrix`
（MQR4 路由拒绝、INT4 边界、INT8/INT16 fallback、local-psum 和 requant，最终
`tb_npu_matrix_engine PASS`）；`make -B -C rtl control-test`（program sequencer、external descriptor、
参数化 wait-scan、双 Matrix 调度、命令前端、LSC/CRG/WDT、join/fence 和 inline scheduler）；以及
`make -B -C rtl lint`（完整 SoC RTL 展开 111 个模块，退出码 0）。lint 保留历史 unused、空端口、
位宽和 PE generate 分支提示，未通过全局 suppression 隐藏。

`ua437-tcp-relay` 当前没有同步后的 RTL 源码树，只有旧 `.work` 结果目录，因此此检查点在本机执行。
当前行数审计为 102 个模块、5 个超限模块：Complex controller 3,111 行、Complex engine 2,655 行、
MQR4 controller 1,782 行、SoC top 1,593 行、task scheduler 2,737 行。下一步继续按独立的数据通路、
译码或控制职责拆分这 5 个模块，并逐次运行对应 testbench。功能回归和 lint 通过不代表模块行数目标
已完成，也没有本检查点的 OOC/SoC LUT 或 WNS 数据。

### 2026-10-11 SoC 外存请求仲裁层级拆分

将 SoC 顶层中的两级 MIF 仲裁（DMA/程序请求仲裁，以及描述符请求并入）抽为
`npu_mif_request_arbiter`。原仲裁器参数、来源优先/等待窗口配置、响应路由和 129 bit 请求 FIFO
接口均保留；helper 只暴露三个请求源与一个 MIF 请求/响应接口。看门狗进度脉冲仍在同一请求接受和
响应完成握手点产生，再由 `activity_o` 返回顶层。FIFO 载荷仍由顶层打包，字段次序未变。模块加入
SoC、VCS 和 DC 同步文件清单。

新增长期回归目标 `mif-request-arbiter-wrapper-test`，依次向 DMA、程序和 descriptor 三个请求口
发起事务，检查 MIF 地址/控制字段、request-ready、响应数据/状态归属及活动脉冲；测试通过，并已
纳入 `memory-test`。本机 `make -B -C rtl lint` 完整展开 SoC 顶层通过，`make -B -C rtl memory-test`
通过 MIF 仲裁所有权/公平性仿真、AXI read lookahead 与 L1BUF/AXI MIF memory smoke。该层级拆分不
改变状态、握手时序或性能配置，不含 FPGA 综合数据。顶层由 1,685 行降为 1,636 行，仍超过
1,000 行；全树 5 个超限模块尚未全部拆完。

### 2026-10-11 Complex RMS/A8 接口清理与 Matrix 重复驱动修复

进一步核对 RMS/A8 stream 的真实数据路径后，确认该单元只通过整数归约路径和 `math` 请求接口工作，
其 FMA0/FMA1 请求、响应端口在单元内没有消费者。移除这些悬空端口、父级 tie-off/路由以及因此
失效的 `dynamic_rms_q` 分支，不改 RMS/A8 数值计算、L1 握手或完成路由。Complex engine 从 2,655
降至 2,621 行，RMS/A8 stream 从 980 降至 945 行，后者现满足单模块 1,000 行门限。强制
`make -B -C rtl/engines complex` 回归通过，最终 `tb_npu_complex_engine PASS`，包含 RMS/A8 与
其他 Complex 算子路径。

Matrix OOC 的 `opt_design` 曾因 MQR4 requant profile 项多驱动失败。Profile header/entry 由
`npu_matrix_direct_profile_store` 输出后，controller 仍残留旧的清零/装载循环，对相同寄存器再次
赋值。删除这些已由 profile-store 接管的旧写入；profile-store 在任务 admission 时清理，并由预取
响应填充有效字段。`make -B -C rtl/engines matrix` 通过，最终 `tb_npu_matrix_engine PASS`。完整
RTL `make -B -C rtl lint` 通过，`git diff --check` 通过。Matrix/Vector XC7A200T OOC 已针对该修复
重新运行并完成，MDRV 已消失，`synth_design` 与 `opt_design` 均成功，0 errors/0 critical warnings。
`opt_design` 后为 41,147 LUT、37,257 FF、21 RAMB36、17 RAMB18、71 DSP48E1；LUT RAM 为 0，说明
当前缓存/部分和存储映射到 BRAM。10 ns OOC setup slack 为 +1.764 ns；hold 有 16 个端点失败，
最差 −0.011 ns、总违例 −0.171 ns。该 OOC 未设置 `HD.CLK_SRC`，且尚未做 place/route，所以结果
只确认综合完成与 setup 裕量，不能代替完整 FPGA 时序验收。报告在
`.work/area_budget_20261011/matrix_profile_store_fixed/`。

本轮行数审计仍有 5 个超限模块：Complex controller（3,111）、Complex engine（2,625）、MQR4
controller（1,782）、SoC top（1,557）和 task scheduler（2,737）。全树行数门禁尚未通过；本轮
`make -B -C rtl control-test` 已完成并通过，覆盖 program sequencer、外部 descriptor、调度预取、
`TASK_SLOTS=1/3/5` 依赖扫描、双 Matrix 派发、scheduler WAIT/FENCE/join 和 inline scheduler；
`git diff --check` 通过。没有删除仅因静态引用扫描未发现而疑似“无用”的生产模块。全树行数门禁
尚未通过，下一步继续按独立控制职责拆分这 5 个超限模块，并在每个切分后完成对应功能回归与综合检查。

### 2026-10-11 MQR4 RNE 未使用状态接口清理

检查 MQR4 最终 RNE 路径后确认，`saturated_o` 只镜像 INT16 饱和状态；饱和值本身已直接写入
`code_o`，controller 从未消费该标志。移除 RNE 子模块的该输出及其寄存器，controller 仍依据
`overflow_o` 报告数值异常。同步删除 controller 中仅有写入、没有读取的 `shift_byte_address`。
改动不改变舍入、饱和编码、错误判定或握手周期。

强制重编译 `make -B -C rtl/engines matrix-mqr4-exec` 后通过，覆盖 MQR4 v2/v3/v4、紧凑宽累加、
最终 shift/wide 预取和合法 shift 范围；随后 `make -B -C rtl/engines matrix` 完整通过，覆盖 MQR4
路由拒绝、W4A4 Direct 拒绝、Scalar fallback、INT4 Direct 边界和 local-psum。随后完整
`make -B -C rtl/engines complex` 的 Complex 全引擎回归、`make -B -C rtl control-test` 和
`make -B -C rtl lint` 均通过，`git diff --check` 通过。此项只移除未使用状态，不宣称 LUT 改善；
全树仍有 Complex controller、Complex engine、MQR4 controller、SoC top 与 task scheduler 五个
超 1,000 行模块。

### 2026-10-11 Scheduler oldest-candidate 扫描拆分

将 scheduler 中 completion、Event publication、Control execution 共用的最老候选选择组合逻辑抽到
`npu_task_scheduler_oldest_scan`。子模块负责扫描槽当前有效性、按 task age 更新候选、检测扫描轮
期间输入变化，以及在扫描末槽给出稳定候选；原有扫描寄存器、扫描位置推进、abort 处理和选择结果
消费仍保留在 scheduler，未增加状态或改变握手周期。新模块已加入 RTL、SoC、VCS 和两份 scheduler
Vivado OOC 文件清单。

完整 `make -B -C rtl control-test` 通过，覆盖参数化扫描槽数 1/3/5、双 Matrix 调度、WAIT/FENCE/join
和 inline scheduler。清理了拆分后只用于观察子模块内部扫描状态、父级不再消费的三个中间信号。随后
`make -B -C rtl lint` 完整展开 113 个模块并通过；保留现有 unused、位宽、常量比较及同步/异步复位
风格警告，未通过全局屏蔽消除。`git diff --check` 通过。

行数审计为 104 个模块、5 个超限：Complex controller 3,111 行、Complex engine 2,621 行、MQR4
controller 1,779 行、SoC top 1,557 行、task scheduler 2,693 行。此次拆分没有综合面积数据，不据此
宣称 LUT 改善；全树模块行数目标仍未完成。

### 2026-10-11 SoC 外存系统路径封装

继续拆分 SoC 顶层，将三路 DMA/程序/descriptor 请求仲裁、129 bit ready 隔离 FIFO 和 AXI MIF
master 封装为 `npu_mif_system_path`。三路请求与响应总线按 `[0]=DMA、[1]=程序、[2]=descriptor`
打包，地址范围、AXI 信号、错误状态、空闲状态和 watchdog 活动脉冲均沿用原握手关系；没有新增
缓冲级或更改仲裁策略。同步更新 RTL、SoC 和 VCS 文件清单，并把 SoC testbench 的 AXI master
层级诊断引用改到新封装层级。

验证结果：`make -B -C rtl lint` 通过；`make -C rtl system-test` 完成，报告
`TB_SYSTEM_PASS static_commands=20 system_reads=42 system_writes=1 matrix_l1=37 vector_l1=60`，
软复位检查也通过。随后强制重编译的 `make -B -C rtl/engines matrix`、
`make -B -C rtl/engines complex` 和 `make -B -C rtl control-test` 均通过，分别以
`tb_npu_matrix_engine PASS`、`tb_npu_complex_engine PASS` 和目标成功退出结束。顶层非注释行从
1,557 降至 1,439；新封装为 154 行。全树仍有 5 个超过
1,000 行的模块，因此模块行数目标尚未完成；本次没有 OOC 综合或 LUT 数据，不据此声称面积变化。

### 2026-10-11 Matrix 写冲突选择与写后追踪拆分

把 SoC 顶层的四源 L1 写冲突候选选择及最近一次已接受写事务追踪抽为
`npu_matrix_write_hazard`，并新增 `npu_write_event_pkg::npu_write_event_t` 统一打包 valid、地址和
byte strobe。子模块保留原候选优先级（Complex intent、DMA copy、DMA L1、AXI 前端）、多写冲突检测、
已接受写优先级（AXI 前端、DMA copy、DMA L1、Complex 双口）和同步复位语义。新 package/helper
加入 RTL、SoC、综合与 VCS 清单；标准 RTL Makefile 中 package 放在 wildcard top 文件前编译，避免
同一 package 重复定义。

`make -B -C rtl lint` 通过，完整 `make -B -C rtl system-test` 通过并报告
`TB_SYSTEM_PASS static_commands=20 system_reads=42 system_writes=1 matrix_l1=37 vector_l1=60`，
软复位保留任务检查通过。SoC 顶层非注释行从 1,439 减至 1,395，新 package 为 7 行、helper 为
64 行。全树仍有 Complex controller、Complex engine、MQR4 controller、SoC top、task scheduler 五个
超限模块；这次结构拆分没有 OOC/LUT 数据，不据此声称面积改善。

### 2026-10-11 Scheduler 派发扫描拆分与回归

继续把 scheduler 的派发候选组合逻辑抽到 `npu_task_scheduler_dispatch_scan`。子模块集中处理当前槽
快照选择、最老候选比较、轮末实时资格复核、pending task 身份校验，以及 command RAM 读请求生成；
任务状态、dispatch engine ready 和扫描寄存器仍由 scheduler 管理，原扫描快照及控制状态转移保持不变。
同步更新 RTL Makefile、SoC/VCS filelist 和 scheduler Vivado OOC filelist。

`make -B -C rtl control-test` 通过，覆盖 `TASK_SLOTS=1/3/5`、双 Matrix 派发、WAIT/FENCE/join、
外部 descriptor、inline scheduler 等调度路径；`make -B -C rtl lint` 通过；完整
`make -B -C rtl system-test` 通过，结果为 `submitted=20 completed=20`、`system_reads=42`、
`system_writes=1`，软复位保留任务检查通过。lint 仍报告项目已有的 unused、位宽、常量比较和同步/异步
复位风格告警，本轮没有屏蔽这些警告。`git diff --check` 通过。

当前 RTL 共审计 107 个模块，按去除注释和空行后的模块代码行数，仍有 5 个超过 1,000 行：Complex
controller（3,111）、task scheduler（2,684）、Complex engine（2,621）、MQR4 controller（1,779）和
SoC top（1,395）。因此模块行数门禁仍未完成；本轮没有 OOC 或 LUT 数据，不据此声称资源改善。

### 2026-10-11 Complex FP32 转整数流水拆分

将 Complex controller 内的 FP32→整数逐级转换拆到 `npu_complex_fp32_to_int_pipeline`。子模块用打包记录传递符号、舍入模式、零点和异常标志，并以有效位逐级推进 PREP、ALIGN、ROUND、MAG、SIGN、OFFSET；controller 保留目标地址/类型、溢出策略、QFP32 激活裁剪、LUT 写入及故障处理。输入捕获单独占一拍，保持旧状态机从数学响应到写回的周期数；转换舍入、特殊值标记和零点偏移由现有 FP32/FP16 F2I 与 QACT 回归覆盖。

后续针对 Vivado 的 `Synth 8-7137` 复核，将 PREP 至 OFFSET 的宽 payload 寄存器从带异步复位的 valid 控制过程移出，改为无复位的数据寄存过程；各级 valid 仍异步清零并保持原有推进周期，异常输出标志仍有复位。这样无效 payload 不再经过复位选择逻辑，消除宽数据通路的复位扇出并避免综合器把数据寄存器解释为同优先级置位/复位。

新 RTL 已加入引擎 Makefile、主 RTL 源集、SoC/VCS filelist 与 Complex OOC Tcl。修改后的 `make -B -C rtl/engines complex` 通过，最终 `tb_npu_complex_engine PASS`；`make -B -C rtl lint` 通过，仍报告项目既有的 unused/unconnected/undriven 提示；强制重编译的 `make -B -C rtl system-test` 通过，`submitted=20 completed=20`、`system_reads=42`、`system_writes=1`，软复位保留任务检查通过。当前自动门禁统计为 108 个 RTL 模块、5 个超限模块，Complex controller 从拆分前审计的 3,111 行降至 2,951 行。`module-line-audit` 因这 5 个超限模块按预期返回失败；此次是功能和层级拆分，OOC 面积结果待当前源综合后补录，不宣称 LUT/WNS 改善。

本地当前树再次强制运行 `make -B -C rtl/engines complex`、`make -B -C rtl lint` 和 `make -B -C rtl system-test`，三者均通过；system-test 报告 `static_commands=20`、`system_reads=42`、`system_writes=1`，软复位保留任务检查通过。审计当前为 109 个模块，仍有 5 个超过 1,000 行。此前在远端跑出的 Complex generic OOC 为 42,422 LUT、29,421 FF、79 DSP、20.5 BRAM；10 ns setup WNS +2.157 ns，但 hold 54 个端点失败，最差 −0.041 ns。该次 OOC 读取的是 F2I payload 拆分前源码，日志对 `npu_complex_fp32_to_int_pipeline` 报出 `Synth 8-7137`，不能视为本轮修改的面积/时序结果。更新后的 F2I 文件 SHA-256 为 `0820e5b2b2f3b291f48205c66ce2d18af9c707f840d8a64ea30a4c26ac83b3d9`，已同步到远端并启动同配置 generic OOC，日志为 `.work/logs/complex_ooc_f2i_payload_norst_20261011.log`；待该次报告生成后补充同源结果。Matrix/Vector generic OOC 仍在远端综合，日志为 `.work/logs/matrix_ooc_refactor_20261011.log`，报告尚未生成。

该 Matrix/Vector generic OOC 现已完成：XC7A200T-3、10 ns、AreaOptimized_high、Scalar/Vector 均开启、W4A8-only 关闭，结果为 **38,829 LUT、36,698 FF、29.5 BRAM、74 DSP、LUTRAM=0**；setup WNS **−0.130 ns**（26 个失败端点），hold 最差 **−0.011 ns**。报告位于远端 `.work/area_refactor_20261011/matrix/`。为量化 SoC 可配置精简档，本轮另启动 Matrix/Vector `scalar=0, vector=0, W4A8_only=1` 的 OOC，日志为 `.work/logs/matrix_ooc_soc_compact_20261011.log`。该参数档不删除通用 RTL 能力，其他集成仍可启用；精简档是否满足面积和 100 MHz 时序，待报告确认。

F2I valid/payload 分离后的 Complex generic OOC 已完成，结果为 **42,495 LUT、29,429 FF、79 DSP、20.5 BRAM**，setup WNS **+2.130 ns**，hold 有 54 个失败端点、最差 **−0.041 ns**；LUT 相对旧源码的 42,422 增加 73，故不能称为面积优化，主要收益是 F2I payload 路径不再出现 `Synth 8-7137`。仍有同类告警来自其他 stream 的 slot 地址寄存器。该报告在远端 `.work/area_refactor_20261011/complex_f2i_payload_norst/`；后续 `npu_complex_engine` 将 `desc_route_q` 从 2048 位收窄到使用的 1632 位，发生在该次 OOC 读源之后。高位原本未被读取且子控制器也只接收低 1632 位，故预期综合网表不变，但要在下一次精简档 OOC 中用 source manifest 再确认。

与 Matrix 通用档 38,829 LUT 相加，当前可比完整功能 OOC 仍约 **81,324 LUT**，比 70,000 目标高 11,324；这两项独立 OOC 还不能替代 SoC 顶层综合。为确保报告配置和 SoC 可复核，`run_complex_ooc_xc7a200t.tcl` 新增 `fpga_compact` profile，逐项匹配 SoC 的可选 Complex 参数，同时保持 generic RTL 可被其他集成重新启用；Matrix/Vector 的对应 OOC 参数为 `0 0 1`。紧凑档两项 OOC 正在远端运行，报告完成前不宣称已达 70,000 LUT 或 100 MHz 通过。

`npu_complex_engine` 内部 descriptor 暂存宽度由 2048 位缩到 1632 位，对应子控制器实际接收宽度和已使用的最后 ABI 字节；每次任务只捕获 `desc_i[1631:0]`，未改变任何已读取字段。Matrix/Vector 引擎测试中发现 `vector_disabled_done_q` 虽在默认 `VECTOR_ENABLE=1` elaboration 中不活跃，但承担 `VECTOR_ENABLE=0` 时的 ILLEGAL_OPCODE 完成/ready 握手，因此保留，避免错误删除合法参数档行为。改动后远端 `make -B -C rtl/engines complex mv-engine` 通过：`tb_npu_complex_engine PASS`，Matrix/Vector 并发和 Vector 禁用路径拒绝检查通过。全树 lint 通过；仅 `desc_i[2047:1632]` 保留为未使用输入位告警，内部暂存寄存器的高位告警已消失。

### 2026-10-11 Complex 流式 L1 仲裁拆分

将共享 stream slot 中 ARGMAX、QACT、QUANT、RoPE 四路 L1 请求选择、ready 回传和响应 valid/ready 路由抽为 `npu_complex_stream_l1_router`。`npu_complex_l1_route_pkg` 将请求 valid、写标志、地址、数据和 byte strobe 打包为一个类型；router 保留 ARGMAX→QACT→QUANT→RoPE 的固定优先级，不增加寄存器、FIFO 或任务周期。父引擎继续控制 stream slot 所属任务、全局 L1 仲裁和响应数据/状态广播。

新 package/router 已加入 RTL、Engine、SoC、VCS、综合快照及 Complex OOC 源清单。`make -B -C rtl/engines complex` 通过，覆盖四类流式命令和共享 L1 握手；`make -B -C rtl lint` 通过；完整 `make -B -C rtl system-test` 通过，结果为 `submitted=20 completed=20`、`system_reads=42`、`system_writes=1`，软复位保留任务检查通过。自动审计为 109 个模块，5 个仍超过 1,000 行；本拆分旨在明确共享 L1 路由边界，不宣称带来 LUT/WNS 收益，需同源 OOC 综合确认。

### 2026-10-11 Matrix/MQR4 当前层级功能复核

在当前工作树上重新强制构建 Matrix 层级回归：`make -B -C rtl/engines matrix` 通过，覆盖 MQR4 dedicated route 拒绝、Direct W4A4 边界拒绝、标量 fallback、INT4 Direct-only 边界及本地部分和上下文场景，最终 `tb_npu_matrix_engine PASS`。随后 `make -B -C rtl/engines matrix-direct-array-verilator` 通过，最终 `TB_NPU_MATRIX_DIRECT_ARRAY_ENGINE_PASS`；测试中的 INT8 单 tile K=1024 达到 `pe_time_x1000=998`、`pe_steady_x1000=999`，INT16 单 tile达到 914/994。该利用率仅是测试平台统计，不等于 Qwen SoC 实际占用率或 DDR 带宽实测。

Direct Array 编译仍报告已有的 PE 多参数分支未驱动/未使用信号以及空端口、文件名不匹配提示。这些告警需要按实际综合参数拆分或清理，不能简单全局删除：部分存储状态只在非 BRAM 参数分支中使用。当前全树 109 个模块中仍有 5 个超过 1,000 行，因此回归通过不代表模块行数目标完成；本轮没有 OOC 综合，也没有 Matrix+Complex 的 LUT 数据。

面积门禁复核发现 `.work/area_budget_20261011/matrix_profile_store_fixed` 与 `complex_qwen_soc` 的历史快照分别报告 Matrix/Vector 41,147 LUT、Complex 22,490 LUT，合计 63,637 LUT；但对应源清单中的 MQR4 controller SHA-256 为 `6db1b485...`、Complex engine 为 `230c135e...`，与当前工作树的 `139924ec...`、`ab18e401...` 不同。因此该合计只能作为旧层级参考，不能证明当前 Matrix+Complex 已满足 70,000 LUT 门禁；需要将当前完整源集同步后重跑 OOC。

### 2026-10-11 外部描述符命令寄存器收窄与回归

`npu_external_desc_loader` 在命令接收后只使用 opcode、MQR4 inline phase 和 40-bit descriptor 地址。原先锁存完整 128-bit `command_q`，其中 80 位在本模块后续完全未读。现在改为分别锁存实际使用的 40+6+2 位字段，并删除 descriptor 组计数中间值等四个死信号；cache tag、opcode、inline phase 和地址比较保持同一字段与握手时点。该改动减少 80 个显式命令寄存位并消除该模块的对应 unused-signal lint 告警；尚未据此宣称 LUT 数有可测下降。

远端 `ua437-tcp-relay` 使用同步后的同一源码运行 `make -B -C rtl external-desc-integration-test external-desc-context-narrow-test`，两种 descriptor context 配置均通过，日志为 `.work/logs/external_desc_narrow_command_20261011.log`。随后强制运行 `make -B -C rtl lint` 通过并 elaboration 120 个模块；`npu_external_desc_loader` 不再产生 `UNUSEDSIGNAL` 告警，其他模块既有告警仍保留，日志为 `.work/logs/rtl_lint_external_desc_narrow_20261011.log`。完整强制 `make -B -C rtl control-test` 也已通过，最后的 inline scheduler 仿真报告 `PASS: 128-bit instructions directly expand all engine classes 1`，日志为 `.work/logs/control_test_dead_signal_cleanup_20261011.log`。

最终再以同一远端源码强制运行 `make -B -C rtl system-test`，完整单核 SoC testbench 通过：`submitted=20 completed=20`、`system_reads=42`、`system_writes=1`，并通过 `TB_SOFT_RESET_PASS retained_tasks=1`。日志为 `.work/logs/system_test_refactor_final_20261011.log`。

同时启动当前 SoC 精简参数的 Matrix/Vector 和 Complex 两项 XC7A200T OOC。Matrix 使用 `scalar=0, vector=0, W4A8-only=1`，Complex 使用 `fpga_compact` 参数档；这两个参数档不删除通用 RTL 能力。Complex 报告已生成，Matrix 报告仍待综合完成，精简版合计面积待后者补录。

Complex `fpga_compact` OOC 已完成：**31,515 Slice LUT、22,174 FF、14.5 BRAM、78 DSP**。10 ns setup WNS **+2.157 ns**，没有 setup 失败；但 hold 有 **54** 个失败端点，最差 **−0.041 ns**。该 profile 的面积低于 Complex generic OOC，主要来自 SoC 参数在 elaboration 时关闭的通用功能分支；这不表示通用 RTL 的功能被删除。报告位于远端 `.work/area_refactor_20261011/complex_fpga_compact/`。

Matrix/Vector 精简 OOC 随后完成：**27,141 Slice LUT、28,051 FF、17.5 BRAM、46 DSP，LUTRAM=0**。setup WNS **+1.111 ns**，hold 最差 **+0.048 ns**，均无失败端点，报告位于远端 `.work/area_refactor_20261011/matrix_soc_compact/`。两个精简参数档相加为 **58,656 LUT**，低于 Matrix+Complex 70,000 LUT 分项预算；这只是独立 OOC 的面积相加，不代表 SoC 顶层综合结果。Complex hold 仍有 54 个失败端点，因此全系统时序验收尚未完成。

### 2026-10-11 MQR4 profile/state 解码拆分及死状态输出清理

将 MQR4 profile header、legacy/compact entry 和 state header 的组合校验，以及 compact profile
的 multiplier/shift/zero-point 解包抽为 `npu_matrix_mqr4_profile_decode`。控制器仍负责 L1
响应握手、错误排空、profile 寄存器写入和 FSM 推进；新模块无时钟状态，不增加周期。参数字段
宽度显式匹配现行 MQR4 ABI，注释说明 compact 双列 beat 与 31-bit Q31 multiplier 的含义。新文件已
加入 RTL、Engine、SoC、VCS、Matrix/Vector OOC 和 DC 快照同步 filelist。

另外移除 MQR4 controller 从未被消费者读取的 `direct_active_o`。Direct 子引擎任务仍以
`direct_task_valid/ready` 和 `direct_done_valid/ready` 两组握手作为事务生命周期依据；该删改只去除
无消费者的诊断状态端口，不改变计算、访存或握手行为。它不构成已测得的 LUT 面积优化。

本地强制 `make -B -C rtl/engines matrix` 通过，覆盖 MQR4 任务、profile 格式及矩阵/标量边界，最终
`tb_npu_matrix_engine PASS`；`make -B -C rtl lint` 通过并 elaboration 121 个模块。lint 仍有项目原有的
空端口、位宽、未使用参数和复位风格提示；新 profile decoder 未产生独立 lint 告警。完整单核
`make -B -C rtl system-test` 也通过：`submitted=20 completed=20`、`system_reads=42`、
`system_writes=1`，并通过 `TB_SOFT_RESET_PASS retained_tasks=1`。日志为
`.work/logs/system_test_profile_decode_split_local_20261011.log`。当前全树为 110 个
模块，仍有 5 个超过 1,000 行：Complex controller 2,951、Complex engine 2,618、task scheduler
2,684、MQR4 controller 1,746、SoC top 1,395。行数门禁未完成；本次没有 OOC 综合，不据层级拆分推断
面积或时序变化。

### 2026-10-11 Complex 双 lane 共享 FMA 流水拆分

将 Complex engine 内共用的两条 `npu_complex_shared_fma_pipeline` 及各自两级响应 FIFO 抽为
`npu_complex_fma_pair_pipeline`，并新增 `npu_complex_fma_lane_pkg` 打包 lane 请求/响应字段。客户端
优先级、标量 ALU ownership、FP16 模式选择和 outstanding 计数仍留在父引擎；新模块仅拥有两条计算
流水和对应的返回 FIFO，清除条件、valid/ready、tag、算术位宽及 FIFO 深度保持不变。关键接口和 FIFO
隔离用途有中文注释。新源已加入 RTL/Engine/SoC/VCS、Complex OOC 与 DC 快照 filelist。

本地 `make -B -C rtl/engines complex` 通过，`tb_npu_complex_engine PASS`；`make -B -C rtl/engines
complex-throughput` 通过普通与回压两轮，覆盖 FP32/FP16 混合长流，结果均为 `tb_npu_complex_engine
PASS`；`make -B -C rtl lint` 通过并 elaboration 123 个模块。lint 保留原有 unused、位宽、空端口和
reset 风格提示；新模块只有 FIFO 的 `empty_after_o` 未连接提示，该状态不参与父级请求/响应合同。
Complex engine 为 **2,595 行有效代码**，仍未达到 1,000 行。当前四个超限模块为：Complex
controller 2,951、Complex engine 2,595、task scheduler 2,684、MQR4 controller 1,746；SoC top
为 604 行有效代码，已在行数门限内。功能回归和 lint 通过不代表 LUT/时序改善；本轮没有 OOC
综合，也未测得新的 Matrix+Complex LUT 合计。

随后强制执行本地 `make -B -C rtl system-test`，单核 SoC 回归通过：`submitted=20 completed=20`、
`system_reads=42`、`system_writes=1`，并通过 `TB_SOFT_RESET_PASS retained_tasks=1`；最终标记为
`TB_SYSTEM_PASS`。日志为 `.work/logs/system_test_complex_fma_pair_local_20261011.log`。该结果补足
了 FMA 拆分后的系统级功能检查，但四个超限模块的行数门禁和当前版本的面积/时序 OOC 仍未完成。

### 2026-10-11 MQR4 公共对齐数据通路拆分与功能复核

把 MQR4 controller 中跨 ACCUM、tile 最大值对齐、RED 归约和最终行输出共用的 80-bit 左移、幅值/溢出
判断及输出指数/scale 计算抽到 `npu_matrix_mqr4_scale_align`。请求/响应字段由
`npu_matrix_mqr4_scale_align_pkg` 打包；FSM 仍提供阶段译码和当前操作数，新模块为组合逻辑，不新增
寄存器或执行周期。新 package/module 已加入 RTL、Engine、SoC、VCS 和 Matrix/Vector OOC 源清单。
本次是层级与可读性整理，没有 OOC LUT 数据，不声称面积下降。

另新增 `tb_npu_matrix_mqr4_scale_align` 独立单元测试，检查共享移位器的累加模式、tile 最大值和
溢出、最终有符号对齐范围，以及指数到 FP32 scale 编码；测试加入 `rtl/engines` 的默认 `test` 目标。
`make -B -C rtl/engines matrix-mqr4-scale-align` 通过。

功能验证结果：`make -B -C rtl/engines matrix` 通过；独立 MQR4 执行测试覆盖 v2/v3/v4、不同列数、
紧凑 profile 及普通执行结果。`matrix-mqr4-profile` 通过紧凑 profile 读取和错误排空；在执行测试
二进制上追加 `+l1_stalls` 及 final fault index 0/3/15，回压、排空和故障路径均通过。
`make -B -C rtl lint` 通过，保留项目现有 lint 警告。完整 `make -B -C rtl control-test` 通过，外部
2048-bit descriptor 完整传递检查通过；尝试收窄 scheduler 对外 descriptor 位宽时该检查失败，因此该
改动已撤回。完整 `make -B -C rtl system-test` 通过：`submitted=20 completed=20`、
`system_reads=42`、`system_writes=1`、`TB_SOFT_RESET_PASS retained_tasks=1`。

`matrix-mqr4-group-pipeline` 的算术/任务执行并未失败，但 Direct/context 并行读取性能断言未通过：
要求 Direct 运算期间至少观测到 16 个上下文 L1 请求，实际为 9。该门槛未被放宽；因此该专项的
流水重叠验收仍待分析。当前 `rtl/tools/check_module_line_limit.py` 审计 112 个模块，按去注释、去空白行
统计仍有 5 个超限模块：Complex controller 2,951 行、Complex engine 2,595 行、scheduler 2,684 行、
MQR4 controller 1,699 行和 SoC top 1,395 行；它们仍需继续拆分到 1,000 行以内。当前工作树也没有与
这些修改对应的新 OOC 结果，不能据旧源综合数据宣称 LUT 或时序门槛已满足。

### 2026-10-11 MQR4 最终输出与 shift 元数据打包拆分

将 MQR4 controller 末端的两组纯组合逻辑抽为 `npu_matrix_mqr4_store_pack`：一组按 beat 将最多四个
INT16 输出码及 byte strobe 打包，另一组将最多 16 列的公共 shift 元数据分成两个 64-bit 写载荷。
请求/响应字段集中定义在 `npu_matrix_mqr4_store_pack_pkg`。控制器继续拥有 beat、输出码和 shift 寄存器，
该模块不引入状态、时钟周期或新的存储访问；无效列仍写零且关闭对应 strobe。关键字段和 lane/beat
含义有中文注释。新源已加入 RTL、Engine、SoC、VCS 与 Matrix/Vector OOC 文件清单。

功能验证：`make -B -C rtl/engines matrix-mqr4-exec` 通过 MQR4 v2/v3/v4、单列及多列执行；
`matrix-mqr4-profile` 通过 compact profile 读取与错误排空；`matrix-mqr4-scale-align` 通过。执行二进制
追加 `+l1_stalls` 和 `+final_fault=0/3/15` 均通过，故障路径分别在索引 0、3、15 正确排空已接受请求。
这次是组合逻辑层级整理；尚无新 OOC 综合数据，因此不推断 LUT 或时序改善。

本轮拆分后的完整回归补充通过：`make -B -C rtl/engines matrix` 最终 `tb_npu_matrix_engine PASS`，覆盖
MQR4 dedicated-route 拒绝、W4A4 Direct 边界、标量回退和本地部分和序列；`make -B -C rtl lint` 通过，
elaboration 127 个模块；`make -B -C rtl system-test` 通过，`submitted=20 completed=20`、
`system_reads=42`、`system_writes=1`、`TB_SOFT_RESET_PASS retained_tasks=1`。lint 仍报告若干既有
位宽、空端口、未驱动/未使用和同步/异步复位风格告警，本轮未扩大范围处理。

### 2026-10-11 移除未使用的 4×4 乘法器

生产 Matrix/Vector PE 实例化的是 `npu_matrix_base_mul4x8`，全树实例扫描未发现
`npu_matrix_base_mul4` 的生产实例。W4A4 已不属于当前支持路径，因此删除旧 4×4 乘法器 RTL、仅服务于它的
单元测试及 `base-mul` Make 目标；同时已将它从 SoC、VCS、综合快照、汇总仿真和 Vector 仿真源清单移除。
这项清理不会减少综合后的逻辑面积，因为旧单元本来就未被顶层实例化；目的是去除无效代码和维护入口。

删除前，旧乘法器的 1,024 组 signed/unsigned 操作数组合单测已通过。先从生产清单移除后，
`make -B -C rtl/engines vector` 通过（`pe_requests=44`），`make -B -C rtl system-test` 通过，
`submitted=20 completed=20`、`system_reads=42`、`system_writes=1`，并通过
`TB_SOFT_RESET_PASS retained_tasks=1`。完成源码删除后，`make -B -C soc filelist-check` 验证 3 份 SoC
文件清单，`make -B -C rtl lint` 通过并保留既有 lint 告警；`make -B -C rtl/engines matrix` 最终报告
`tb_npu_matrix_engine PASS`，覆盖 MQR4 dedicated-route 拒绝、W4A4 Direct 边界、标量回退和本地部分和序列。

### 2026-10-11 Scheduler 候选扫描逻辑拆分与集成验证

继续把调度器内的候选扫描职责拆成两个无状态子模块：`npu_task_scheduler_dispatch_scan` 组合计算
当前槽资格、最老候选和命令 RAM 读请求；`npu_task_scheduler_oldest_scan` 组合维护完成通知、事件发布和
控制查询三类共享扫描的候选及轮末快照复核条件。task state/status、engine result/mask 和 WAIT Event
分类函数放入 `npu_task_scheduler_pkg`。子模块不保存任务状态、不改变扫描轮次或握手周期，寄存器和
状态推进仍由 scheduler 独占；补充了中文职责、状态所有权和关键快照语义注释。

新 package/module 已加入 `rtl/Makefile`、综合 `rtl/syn/filelist.f` 和
`soc/rtl/filelists/npu_rtl.f`。本机 `make -B -C rtl control-test` 通过，覆盖 dispatch prefetch、
`TASK_SLOTS=1/3/5` Event wait 扫描、双 Matrix、result store、join/fence、inline scheduler 及
LSC/CRG/WDT；`make -B -C rtl lint` 退出码 0，Verilator 展开 126 个模块，保留项目已有的
unused/undriven、位宽、常量比较和 reset 风格告警；`make -B -C soc filelist-check` 验证 3 份清单。
随后 `make -B -C rtl system-test` 通过：`submitted=20 completed=20`、`system_reads=42`、
`system_writes=1`、`TB_SOFT_RESET_PASS retained_tasks=1` 和 `TB_SYSTEM_PASS`。

当前行数门禁仍未完成。最新审计统计 112 个 RTL 模块，5 个超过 1,000 行：Complex controller
2,951 行、Complex engine 2,595 行、MQR4 controller 1,695 行、SoC top 1,395 行、task scheduler
2,684 行。扫描拆分改善了职责边界，但当前审计没有显示 scheduler 已收敛到行数目标；后续仍需逐块
提取状态管理与接口适配，并为每次状态机拆分补充针对性回归。此次没有运行 FPGA 综合，不能据此判断
LUT 或时序变化。

### 2026-10-11 Matrix 死信号清理与功能回归

依据完整 RTL lint 的引用检查，删除 `npu_matrix_mqr4_controller` 中未使用的 `M4TS_READY`、
`npu_matrix_requant_pipeline` lane 中从未读取的 `guard_bit/sticky_bit`。MQR4 scale multiplier
中未参与行为的 `narrow_q` 一并删除；仅由串行 generate 分支使用的 `negative_q` 移入该分支，避免
流水化配置下出现无驱动/未使用告警。其余 PE 信号虽然在当前顶层参数下被常量分支裁剪，但仍供独立
或通用参数配置使用，因此保留。

`make -B -C rtl/engines matrix` 通过，最终 `tb_npu_matrix_engine PASS`，覆盖 MQR4 route 拒绝、
Direct 数据类型边界、矩阵/标量 fallback、本地部分和及 requant；`make -B -C rtl lint` 退出码为 0。
本次清理只针对已经不可达或无消费者的 RTL 描述，不宣称带来 LUT 收益：这些信号在综合时本就不形成
有效逻辑。当前面积仍须用同源 FPGA 综合报告判断。

### 2026-10-11 Complex INT8 查表旁路接口收窄

`npu_complex_engine` 对 `npu_complex_datapath` 返回的 L1 元素只把低 8 位送入 INT8 SiLU 查表；原接口
却跨模块传递 64 位，并产生高 56 位未使用告警。将专用旁路输出收窄为有符号 8 位，数据通路内部仍
保留 64 位解包值，标量 src0/src1/src2 继续从完整值的低 32 位取数，未改变它们的运算精度或握手。

本机 `make -B -C rtl/engines complex` 通过，最终 `tb_npu_complex_engine PASS`，包括 QACT/SILU、
RMS/A8、在线 Softmax/PV、Argmax、QADD/QMUL 和 requant；`make -B -C rtl lint` 退出码 0，展开 126 个
模块，且不再报告 Complex engine `source_response_element[63:8]` 未使用。此接口精简不代表已测得 LUT
收益；需以当前版本 OOC 综合确认映射变化。

### 2026-10-11 Complex 输入缓存接口与 Direct-array 回归修复

Complex 输入缓存单测仍按旧接口把元素响应当作 64 位同拍返回值检查；当前 datapath 已将专用于
INT8 SiLU 的旁路元素收窄为有符号 8 位，并把命中响应登记一拍以匹配 L1 miss 响应、切断控制器与
datapath 的组合环路。更新测试台按真实握手检查请求接受、待处理响应和进入 SRC0/SRC1/SRC2 的数据，
`make -B -C rtl/engines complex-input-cache` 通过。

engine-test 源清单补上 Complex/Matrix 包文件后通过（`TB_MODULE_ENGINES_PASS`）。外积 PE 定向
测试通过。Direct-array 的默认 Verilator 输出拆分会把一个静态时序过程拆进多个生成文件，导致链接
阶段重复定义；将该目标的分割阈值调高后，完整 `tb_npu_matrix_direct_array_engine` 通过，覆盖
MQR2/MQR3/MQR4、W4A8 分组 profile、长 K 累加、背压以及 PE 活跃率统计。该阈值仅影响仿真 C++
生成方式，不改变 RTL。

随后默认执行 `make -C rtl module-test` 全部通过；`make -C rtl lint` 退出码为 0，展开 126 个模块并
保留现有 lint 告警；`make -C soc filelist-check` 验证 3 份 SoC 清单；`make -C rtl system-test` 通过，
报告 `submitted=20 completed=20`、`system_reads=42`、`system_writes=1`，软复位保留任务检查通过。
当前 `make -C rtl module-line-audit` 仍报 5 个模块超限：Complex controller 2,951 行、Complex engine
2,595 行、MQR4 controller 1,695 行、SoC top 1,395 行、task scheduler 2,684 行；因此整体的 1,000 行
门禁尚未达成，后续应继续按独立职责拆分这些模块，再对每个新边界运行对应单测和系统回归。

### 2026-10-11 重构门禁复核与面积报告来源核对

重新执行 `python3 rtl/tools/check_module_line_limit.py --root rtl --limit 1000` 后，当前审计仍为
112 个模块、5 个超限：Complex controller 2,951 行、Complex engine 2,595 行、MQR4 controller
1,695 行、SoC top 1,395 行、scheduler 2,684 行。不得把已有的功能回归通过表述成结构行数门禁通过。
MQR4 状态枚举补充了中文阶段注释，明确 descriptor 校验、Direct 分组计算、公共指数累加、RED 合并和
最终舍入写回的职责；这仅改善维护性，不减少硬件或模块行数。

同时核验 `.work/area_budget_20261011/` 中可见的 OOC 报告与当前源文件 SHA-256，Matrix MQR4
controller、Complex engine 和 Complex controller 均不匹配报告记录的源快照。因此这些旧报告不能
证明当前工作树的 LUT/时序状态。Matrix/Vector 报告还存在 100 MHz setup WNS 为正但 hold WHS
`-0.171 ns`、16 个 hold 端点失败的情况；不能将其称为完整时序通过。结构拆分后必须重新运行相同器件、
约束与综合流程的 OOC/SoC 报告，再讨论面积预算和 FPGA 可部署性。

当前可复现的功能门禁基线为：`make -C rtl module-test`、`make -C rtl lint`、`make -C soc
filelist-check` 和 `make -C rtl system-test` 均已通过；system-test 报告 20 个任务全部完成，并覆盖
读写事务与软复位保留任务。剩余工作是继续拆分上述 5 个超限模块，给新层级补齐中文信号/握手注释，
并在每次结构变化后重跑受影响模块、lint、filelist 和系统级回归。当前尚未完成用户要求的全树 1,000
行门禁，也没有当前源树的综合面积及时序验收结果。

### 2026-10-11 Complex L1 请求仲裁与 FIFO 分层

将 Complex engine 的十类普通 L1 请求选择、响应归属和 2-entry 请求 FIFO 抽出为
`npu_complex_l1_request_mux`。模块用 `npu_complex_l1_route_pkg::npu_complex_l1_request_t` 将
valid/write/address/write-data/strobe 成组传递，优先级保持 dynamic A8/RMS、online Softmax、mixed FMA、
MAC、SUM、FP32、通用 stream、slow controller；stream 内部仍由原 router 选择 ARGMAX/QACT/QUANT/RoPE。
外部请求 FIFO 的清空条件、深度、cut-ready 和请求登记周期未改变，混合 FMA 的独立写通路仍保持独立。

新模块已纳入 RTL/Engine Makefile、SoC/VCS filelist、Matrix/Vector OOC 源集和 Complex OOC Tcl。
`make -C rtl/engines complex` 通过，覆盖在线 Softmax、Argmax、QACT/SILU、RMS/A8、QADD/QMUL、
requant 等路径；`make -C rtl lint` 通过（仍有既有未连接端口、未使用字段和 reset 风格告警）；
`make -C soc filelist-check` 通过 3 份 SoC 源清单；`make -C rtl system-test` 通过，20 个任务完成，
读写计数为 42/1，软复位保留任务通过。`git diff --check` 无空白错误。

当前行数审计为 113 个模块、5 个超限模块；Complex engine 从 2,595 降到 2,556 行，新仲裁模块为
84 行。功能等价与层级改善已验证，但 Complex engine 与其余四个超限模块仍未满足 1,000 行门槛。
该次是结构重构，不代表 LUT 下降；当前源快照的 OOC 和完整 SoC 综合尚未运行，不能据此声称面积或 FPGA
时序通过。

### 2026-10-11 MQR4 任务上下文寄存器分层

将 MQR4 controller 中 descriptor 执行字段、静态内存基址、profile/output 字节数和 batch 行 stride
归入 `npu_matrix_mqr4_context_t`，由独立 `npu_matrix_mqr4_context` 在任务接受时锁存配置，在 CHECK
阶段预计算 stride，并在 batch 边界推进工作区基址。Controller 继续拥有计算状态机、L1 请求/响应及
Direct 子引擎生命周期；新模块只负责任务上下文和行地址游标。新增信号组 package，以便结构字段在
模块间成组传递。中文注释说明了静态配置捕获与动态地址推进的时序边界。

新源已加入 RTL 仿真、综合快照清单、SoC/VCS 清单和 Matrix/Vector OOC 源列表。MQR4 profile 流测试、
MQR4 v2/v3/v4 执行测试和 K=896/4864 的长分组测试通过；`make -C rtl lint` 通过，现存 lint 告警仍在；
`make -C soc filelist-check` 验证 3 份 SoC 清单；`make -C rtl system-test` 通过，20 个任务完成，
`system_reads=42`、`system_writes=1`，软复位保留任务通过。专测 Direct/L1 重叠计数的 group-pipeline 用例报
`context_overlap=9`，低于 16 的测试门槛；将同一组字段捕获和 stride 更新临时还原为原内联寄存器后，
该用例仍报 9，确认不是本次拆分造成的功能回归，但该用例本身仍未通过，后续需单独修复/复核其重叠门禁。

本次将 MQR4 controller 可执行行数从 1,695 降到 1,643，新上下文模块约 50 行。全树审计仍为 114 个
模块、5 个超限模块：Complex controller 2,951 行、Complex engine 2,556 行、MQR4 controller 1,643 行、
SoC top 1,395 行、task scheduler 2,684 行。用户要求的每模块 1,000 行上限尚未达成；本次结构变更也未
运行 OOC/SoC 综合，面积和时序结论待后续验证。

### 2026-10-11 SoC L1 客户端 fabric 分层

将 SoC top 中七个 L1 客户端的请求总线拼接、响应总线拆分和 `npu_l1buf` 实例封装到
`npu_l1_client_fabric`。客户端次序和地址扩展规则保持原样：FE、DMA、Matrix/Vector 双端口、Complex、
DMA copy、Complex writeback；panel 通路、写入 pending 状态和 L1 idle 仍连接原信号。新 fabric 不含 FIFO、
仲裁状态或额外寄存器，`any_req_fire` 仅把此前 top 中的同一 valid/ready 归约移到层级边界。中文注释
标明客户端索引和模块的纯路由职责。

新文件已加入 RTL 通配源、SoC/VCS RTL 清单和标准单元综合快照清单。`make -C soc filelist-check` 通过；
`make -C rtl lint` 通过（保留既有非致命告警）；`make -C rtl system-test` 通过，报告
`submitted=20 completed=20`、`system_reads=42`、`system_writes=1`、软复位保留任务通过，最终
`TB_SYSTEM_PASS`；`git diff --check` 通过。当前全树行数审计为 115 个模块、5 个超限模块，分别是
Complex controller 2,951 行、Complex engine 2,556 行、MQR4 controller 1,643 行、SoC top 1,343 行、
task scheduler 2,684 行。SoC top 的分层有减少可执行逻辑，但仍超过 1,000 行；其余超限模块也待继续拆分。
本次仅验证 lint/功能与层级，未运行 OOC/SoC 综合，不能据此推断 LUT 或时序变化。

### 2026-10-11 Complex descriptor 字段打包与组合解码

将 `npu_complex_controller` 中从 1632-bit descriptor 直接切片得到的控制字段集中到
`npu_complex_desc_decode_pkg::npu_complex_desc_fields_t`，并由无状态的
`npu_complex_desc_decode` 组合模块完成字段解码。Controller 的状态机仍持有原始 descriptor，
执行阶段通过 packed struct 读取字段；没有增加寄存周期，也没有改变 descriptor ABI。字段注释说明了
功能码、dtype、量化参数、零点和地址步长的含义。该边界是控制字段解析，不承载运行时可变数据。

新 package/module 已加入 RTL 顶层与 Engine Makefile、SoC/VCS RTL 清单、综合源清单和 Complex OOC
Tcl。`make -B -C rtl/engines complex` 通过，`tb_npu_complex_engine PASS`，覆盖在线 Softmax、Argmax、
QACT/SiLU/LUT、RMS/A8、QADD/QMUL 和 requant 路径；`make -C soc filelist-check` 的三份清单检查通过；
`make -C rtl lint` 全核通过，保留既有非致命告警；`git diff --check` 通过。

当前全树行数脚本审计为 116 个模块、5 个超限：Complex controller 2,888 行、Complex engine
2,556 行、MQR4 controller 1,643 行、SoC top 1,343 行、task scheduler 2,684 行。SoC top 物理文件行数
已低于 1,000，但该门禁按模块可执行行统计，所以仍需继续拆分。功能和源清单门禁通过不代表面积及时序通过；
本次没有运行 OOC 或完整 SoC 综合，也未测得 LUT 变化。下一步应继续拆分 Complex 主控制状态机与引擎任务路由，
每次保留现有接口时序并运行相应模块回归、全核 lint、SoC filelist 检查和模块行数审计。

### 2026-10-11 Complex L1 请求编码器分层

将 Complex controller 中组合式 L1 请求选择拆为 `npu_complex_mem_request_encode`，并以
`npu_complex_mem_request_pkg` 中的 packed struct 成组传递阶段标志、源/目标地址、dtype、结果数据和响应
ready。新模块只负责将请求阶段编码为既有 kind/address/value/ready 接口，不含寄存器或握手状态；请求优先级
仍按原状态机互斥阶段确定。INT4 两元素打包、deferred write、QLT1 表预取 outstanding 和相应响应接收
逻辑保持原周期行为。中文注释说明 QLT1 的 32-bit 顺序读取及模块边界。

`make -B -C rtl/engines complex` 通过，Complex 全功能仿真报告 `tb_npu_complex_engine PASS`，其中覆盖
在线 Softmax、Argmax、QACT/SiLU/LUT、RMS/A8、QADD/QMUL 和多种 requant 路径；`make -C rtl lint` 全核
通过，仍有既有非致命告警；`make -C soc filelist-check` 验证 3 份 SoC 清单；`git diff --check` 通过。
模块行数审计仍有 5 个超限模块：Complex controller 2,850 行、Complex engine 2,556 行、MQR4 controller
1,643 行、SoC top 1,343 行、task scheduler 2,684 行。controller 相比请求编码拆分前减少 38 行，尚未满足
每模块 1,000 行限制。该结构调整没有 OOC/SoC 综合数据，不能据此认定 LUT 或时序改善。

### 2026-10-11 Scheduler AXI FENCE 扫描器拆分

将 AXI FENCE 的接收目标筛选、快照任务等待判断、逐槽完成状态扫描和最早失败状态归约抽到
`npu_task_fence_scan`。子模块只做组合扫描，任务状态、FENCE 快照和扫描游标仍由 scheduler 保存，
因此不增加寄存器周期，也不改变每拍扫描一个槽的行为。新模块接口使用 scheduler 的 task state/status
常量，并以数组端口传递任务槽信息；中文注释说明了快照语义和每槽扫描边界。

新文件加入 RTL、SoC、VCS 及 scheduler OOC 源清单。`make -B -C rtl control-test` 通过，覆盖程序序列、
外部 descriptor、派发预取、scheduler 参数化槽位、结果存储和双矩阵派发；`make -C rtl lint`、
`make -C soc filelist-check` 和 `git diff --check` 通过。当前模块审计为 118 个模块、5 个超限：
Complex controller 2,850 行、Complex engine 2,556 行、MQR4 controller 1,643 行、SoC top 1,343 行、
task scheduler 2,635 行。本次从 scheduler 减少约 49 行，但 1,000 行限制仍未达成；未运行综合，不能据此
声称 LUT 或时序改善。

### 2026-10-11 Scheduler Event 准入校验拆分

将命令提交阶段的 Event 引用解析和资源合法性检查抽到
`npu_task_event_admission_check`。模块负责补齐当前 generation、检查 WAIT 引用是否有效、检查 SIGNAL
是否可发布，以及 inline rearm 的约束；scheduler 仍持有 Event RAM、在途任务表和提交寄存器。输入只传递
Event entry 中的 generation/state 字段，producer ID 不进入该判定逻辑。控制路径的中文注释说明模块职责。

新模块已加入 RTL/SoC/VCS/综合 filelist 与 scheduler OOC Tcl。最终接口收窄后，`make -C rtl lint` 通过，
`make -C soc filelist-check` 通过三份 SoC 清单，`git diff --check` 通过。接口收窄前强制运行的
`make -B -C rtl control-test` 全部通过，覆盖程序序列、外部 descriptor、派发预取、参数化槽位、结果存储、
双矩阵派发、join/fence 和 inline scheduler；接口收窄后全核 lint 通过。当前审计为 119 个模块、5 个超限：
Complex controller 2,850 行、Complex engine 2,556 行、MQR4 controller 1,643 行、SoC top 1,343 行、
task scheduler 2,587 行。scheduler 本轮再减少 48 行，模块行数限制尚未达成；未做综合，面积及时序仍无结论。

### 2026-10-11 Scheduler Event 写端口仲裁拆分

将 Event RAM 单写端口的四路候选优先选择抽到 `npu_task_event_write_arbiter`，候选类型
`npu_task_event_write_req_t` 和复位表项常量放入 `npu_task_scheduler_pkg`。优先级保持为：新任务
reservation、单项 rearm、范围 rearm、完成事件 publish。grant 仍由被选中的请求类别产生；地址、表项
和有效信号按原有组合逻辑默认值驱动，没有增加寄存器或握手周期。scheduler 继续负责生成候选请求，
子模块只负责端口仲裁。

RTL Makefile、SoC/VCS filelist 和两个 scheduler OOC 探针已纳入新源文件；历史 `rtl/syn/filelist.f`
继续指向冻结的 `rtl_snapshot` 基线。验证：`make -B -C rtl control-test` 通过（33 个 PASS 标记，包含
EVENT_JOIN、FENCE、依赖扫描、槽位复用、inline scheduler 和外部 descriptor 集成）；`make -C rtl lint`
通过；`make -C soc filelist-check` 验证 3 份清单；`git diff --check` 通过。完整日志位于
`.work/module_refactor_control_20261011.log` 与 `.work/module_refactor_lint_20261011.log`。

当前 RTL 审计为 120 个模块，仍有 5 个模块超过 1,000 行：Complex controller 2,850 行、Complex engine
2,556 行、MQR4 controller 1,643 行、SoC top 1,343 行、task scheduler 2,571 行。此次只把仲裁边界
独立出来，scheduler 仍远超限制；没有运行 OOC 或 SoC 综合，因此不据此声称面积或时序改善。

随后补跑 Matrix/Complex 相关功能回归：`make -C rtl/engines complex` 的 `tb_npu_complex_engine PASS`，
`matrix-direct-array` 完整通过（含 W4A8 grouped requant、INT8/INT16 和多 tile 用例）；MQR4 执行通过，
累加流水通过 4,097 个用例（II=3），scale stream 通过 3,133 个检查（II=1）。Matrix direct-array
回归还暴露 Icarus 对 package enum 标签和 unpacked-array packed-struct 成员访问的兼容问题；现已显式限定
FSM enum 的 package scope，并将流水 tag 改为等价的 10-bit packed 位段，功能回归通过。

`matrix-mqr4-group-pipeline` 未通过性能重叠断言：计算与任务最终完成，但 Direct 运行期间仅观测到 9 次
profile/activation context L1 请求，bench 要求至少 16 次。该吞吐重叠缺口尚未修复，故当前只能确认
上述单元功能用例通过，不能宣称 MQR4 group pipeline 的并行重叠验收完成。日志分别位于
`.work/module_refactor_engines_20261011.log`、`.work/module_refactor_matrix_direct_debug_20261011.log`、
`.work/module_refactor_mqr4_20261011.log` 和 `.work/module_refactor_mqr4_remaining_20261011.log`。

### 2026-10-11 Scheduler 终态结果回读拆分

将 scheduler 的完成通知、任务查询和 AXI 控制查询共用的结果选择/状态编码逻辑抽到
`npu_task_result_readback`。该模块组合读取 task slot 的状态、engine、error stage 和结果 RAM 数据；
它只在引擎终态结果有效时转发 fault/progress/status，否则从错误阶段生成软件可见状态。结果 RAM 写入、
任务生命周期和查询槽位扫描仍由 scheduler 持有。新增模块没有寄存器，因而不改变结果可见周期或握手。

新文件加入 RTL 通用源集、SoC/VCS 清单和两个 scheduler OOC probe 源列表。验证：强制
`make -B -C rtl control-test` 通过全部控制用例；`make -B -C rtl lint` 通过，Verilator 展开 138 个
模块；`make -C soc filelist-check` 验证 3 份清单；`git diff --check` 通过。日志分别为
`.work/module_refactor_readback_control_20261011.log`、`.work/module_refactor_readback_lint_20261011.log`、
`.work/module_refactor_readback_filelists_20261011.log`。

全树行数审计为 121 个模块，仍有 5 个超限模块：Complex controller 2,850 行、Complex engine
2,556 行、MQR4 controller 1,643 行、SoC top 1,343 行、task scheduler 2,552 行；本次拆分使 scheduler
减少 19 行，结果回读子模块为 62 行。MQR4 group-pipeline 原始回归复跑仍失败：计算任务可运行，但 Direct
忙碌期间仅统计 9 次 profile/activation L1 请求，门槛为 16，详见
`.work/module_refactor_readback_mqr4_group_20261011.log`。这是既有的重叠验收缺口，不由本次 scheduler
改动引入，仍需独立解决。当前模块行数目标和 MQR4 overlap 功能门禁都未完成；没有运行 OOC/SoC 综合，
不能据此推断 LUT 或 FPGA 时序。

### 2026-10-11 Scheduler 引擎完成回配拆分

将 DMA、Matrix、Vector、Complex 的完成状态校验、Matrix 双活动槽 command ID 唯一匹配、完成握手条件和结果 RAM 写有效生成抽到 `npu_task_engine_completion`。多 Matrix 完成仍按 command ID 回配，不依赖派发顺序；重复/未匹配完成继续产生协议错误，终态任务不会重复写结果。共享输出通过 `npu_task_engine_completion_t` 打包在 `npu_task_scheduler_pkg` 中。子模块纯组合，无新增寄存器或周期，scheduler 保留任务槽和活动槽的所有权。

新源已加入 RTL Makefile、SoC/VCS 清单及两个 scheduler OOC probe。定向双 Matrix 回归通过，覆盖两个并行 Matrix 指令按 command ID 完成回配；强制 `make -B -C rtl control-test` 通过外部 descriptor、派发预取、`TASK_SLOTS=1/3/5` 依赖扫描、结果 RAM 并发访问、双 Matrix、EVENT_JOIN、FENCE、ACK 与 inline scheduler 用例。`make -B -C rtl lint` 成功展开 139 个模块，`make -C soc filelist-check` 验证 3 份 SoC 清单，`git diff --check` 通过。日志：

- `.work/module_refactor_engine_completion_final_20261011.log`
- `.work/module_refactor_engine_completion_control_20261011.log`
- `.work/module_refactor_engine_completion_lint_20261011.log`
- `.work/module_refactor_engine_completion_filelists_20261011.log`

当前审计为 122 个模块，仍有 5 个超过 1,000 行：Complex controller 2,850 行、Complex engine 2,556 行、MQR4 controller 1,643 行、SoC top 1,343 行、task scheduler 2,534 行。此次 helper 为 106 行，scheduler 仅比拆分前减少 18 行，仍需把状态/分派等更大的职责继续拆开。MQR4 group-pipeline 的重叠检查仍只有 9 次 profile/activation L1 请求，未达到 16 次门槛。此轮没有跑 OOC 或 SoC 综合，因此不宣称 LUT 或时序改善；模块行数与 MQR4 overlap 验收都未完成。

本轮随后为 package 结果记录及 helper 端口补充中文字段注释，说明活动槽、唯一命中、完成握手、状态码归一化和结果写保护的含义。注释修改后重新运行双 Matrix 定向回归、全核 lint 和 SoC filelist 检查，三项均通过。

### 2026-10-11 重构后功能回归复核

对当前工作区中的模块拆分和接口收窄重新执行集成回归。全树 `make -B -C rtl lint` 通过，Verilator 展开
146 个模块；`make -C soc filelist-check` 检查 3 份 SoC 源清单通过；`git diff --check` 通过。单核 SoC
`make -B -C rtl system-test` 报告 `TB_SYSTEM_PASS`：20 条静态命令完成、42 次 system read、1 次 system write，
并通过软复位期间保留任务的检查。Complex 的 `complex` 与 `complex-throughput` 均通过，后者分别在正常和
`+stall` 回压下覆盖在线 Softmax、RMS-A8、QACT/ARGMAX、量化算子和混合 FMA 长流。`matrix-mqr4-exec` 通过
MQR4 v2/v3/v4、宽 shift 表、Direct 复用以及 legacy 写回/读回用例。

这轮是回归复核，未新增 RTL 行为修改，也没有执行综合。当前 126 个 RTL 模块中仍有 4 个超过 1,000 行：
`npu_complex_controller` 2,475 行、`npu_complex_engine` 2,556 行、`npu_matrix_mqr4_controller` 1,625 行、
`npu_task_scheduler` 2,534 行。SoC top 已是 989 行。模块拆分目标尚未完成；后续继续按功能边界抽取，并为每次
接口/状态机移动重复相应的单元回归和 SoC 集成测试。

### 2026-10-12 MQR4 地址与 beat 生成拆分

将 MQR4 controller 中纯组合的地址、beat 数、列索引和累加元数据选择抽到
`npu_matrix_mqr4_address`，字段定义集中放入 `npu_matrix_mqr4_address_pkg`。controller 仍拥有
所有状态与计数器，helper 不含寄存器；地址公式和握手节拍保持原样。拆分涉及 profile、state、activation、
scratch、wide/final-wide 及 accumulation metadata 流。新增源加入 RTL、SoC、VCS、Matrix OOC 文件清单，
并纳入 MQR4 profile/execution 定向编译目标。

首轮独立构建发现 `state_req=0` 的地址 beat 被误映射到 7；修复为 0/1/3/6/7 对应 req 0/1/2/3/其余值，
随后在全新 Verilator 构建目录复验。`matrix-mqr4-profile` 通过 compact profile 16-entry/8-beat 与错误
profile 排空用例；`matrix-mqr4-exec` 通过 v2/v3/v4 路径、密集 MQR4 和 L1 stall/readback 用例。
`make -B -C rtl control-test` 及 `make -B -C rtl/engines complex` 通过；全核
`make -B -C rtl lint` 成功展开 141 个模块，仍有既有 WIDTH、未使用信号和 reset 混合使用告警；
`make -C soc filelist-check` 验证 3 份 SoC 清单，`git diff --check` 通过。

`matrix-mqr4-group-pipeline` 仍未通过重叠门限：Direct 忙碌期间只统计到 9 次 profile/activation L1 请求，
要求至少 16 次。该缺口在此前基线也已出现，本轮没有解决，不能宣称跨阶段重叠验收通过。日志：
`.work/module_refactor_mqr4_address_exec_final_20261012.log`、
`.work/module_refactor_mqr4_address_profile_final_20261012.log`、
`.work/module_refactor_regression_control_20261012.log`、
`.work/module_refactor_regression_complex_20261012.log`、
`.work/module_refactor_mqr4_address_group_final_20261012.log`、
`.work/module_refactor_mqr4_address_lint_final_20261012.log`、
`.work/module_refactor_mqr4_address_filelists_clean_20261012.log`。

当前 design RTL（排除 testbench）的审计为 127 个模块，仍有 5 个超过 1,000 行：Complex controller
2,850 行、Complex engine 2,556 行、scheduler 2,534 行、MQR4 controller 1,632 行、SoC top 1,344 行。
本次 helper 为 78 行，controller 减少 11 行；模块行数目标仍未完成。没有运行 OOC/SoC 综合，因此本次不报告
面积或时序改善。

### 2026-10-12 Complex descriptor 分阶段校验拆分

将 Complex controller 中 ST_CHECK、ST_CHECK_FUNCTION、ST_CHECK_MISC、ST_CHECK_ADDR、ST_CHECK_MODE 五个
阶段的纯组合 descriptor 规则抽到 `npu_complex_descriptor_validation`。输入/输出字段收进
`npu_complex_validation_pkg`，检查阶段仍由原 controller FSM 逐拍推进；错误状态码、fault 地址和各阶段
的优先级保持原顺序。该子模块不保存状态，因此没有新增等待周期，ST_CHECK_SLICE 的任务迭代器初始化和
分片会话校验仍留在 controller。

新 package/helper 已加入 RTL 通用源集、engine Complex 回归、SoC/VCS filelist 和 Complex OOC Tcl。
`make -B -C rtl/engines complex` 通过，覆盖 Complex engine 全量功能和已有 BAD_DESC、BAD_SHAPE、
ADDR_FAULT 错误路径；`make -B -C rtl lint` 通过，Verilator 展开 143 个模块；`make -C soc filelist-check`
通过 3 份 SoC 清单检查，`git diff --check` 通过。日志为 `.work/complex_validation_complex_20261012.log`、
`.work/complex_validation_lint_20261012.log` 和 `.work/complex_validation_lists_20261012.log`。

本次拆出的 helper 为 372 行非注释代码，Complex controller 从 2,850 降到 2,582 行非注释代码，仍未达到
1,000 行上限。当前 design RTL 排除 testbench 后共 128 个模块，仍有 5 个超限：Complex controller
2,582 行、Complex engine 2,556 行、scheduler 2,534 行、MQR4 controller 1,626 行、SoC top 1,344 行。
没有运行 OOC/SoC 综合，本次不宣称 LUT 或时序改善；Matrix+Complex 70,000 LUT 目标还需单独综合验证。

### 2026-10-12 Complex QPARAM 合同校验拆分

将量化参数记录的纯组合格式与数值范围检查抽到 `npu_complex_qparam_validation`，阶段编号和输入配置
集中在 `npu_complex_qparam_validation_pkg`。controller 继续持有 QPARAM 读取、检查阶段、错误状态/地址和
后续状态推进；helper 只返回 `fail_o`，不增加寄存器或等待周期。覆盖 QMUL、QREQUANT、FP32_REQUANT、
QSOFTMAX、QACT、QADD 与 QNORM。保留 QLT1 的合法非零 LUT 地址规则及 RNE 限制，避免把静态 SiLU 表
预载入路径误判为非法参数。

验证：`make -B -C rtl/engines complex` 通过，覆盖 QACT 普通/LUT、QADD、QMUL、REQUANT、QNORM 和既有
BAD_DESC/非法 scale 检查；`make -B -C rtl lint` 成功，Verilator 展开 145 个模块；`make -C soc filelist-check`
验证 3 份 SoC 清单，`git diff --check` 通过。当前全树模块行数审计为 125 个 design 模块、5 个超限：Complex
controller 2,477 行、Complex engine 2,556 行、scheduler 2,534 行、MQR4 controller 1,626 行、SoC top
1,343 行，详见 `.work/module_line_audit_20261012.txt`。这次检查拆分使 controller 再减少约 100 行，但距离
单模块 1,000 行上限仍有较大差距；后续继续拆分前端控制和逐元素执行职责。没有跑 OOC/SoC 综合，不据此声称
面积或时序改善。

### 2026-10-12 SoC top 未使用状态输出清理

移除 SoC top 中仅用于 XOR 消警的宽 `unused_config` 汇总。未启用的软件 task/event 查询输出、未接出的
诊断计数、未使用的 LSC 状态输出和 CRG 次级时钟/复位输出改为在实例端显式悬空；查询输入直接绑常量，
消除只为常量查询保留的内部信号。`task_occupancy` 保留为内部连线，因为现有 `tb_npu_single_core` 通过
层次路径检查它；程序任务 ACK 和调度配置仍保持原连接。

验证：第一次 system-test 编译揭示 testbench 对 `dut.task_occupancy` 的层次引用，恢复该观测信号后，
`make -B -C rtl system-test` 通过，输出 `TB_SYSTEM_PASS`（20 条静态命令、42 次 system read、1 次 write，
Matrix/Vector L1 访问检查通过）。`make -B -C rtl lint` 通过，`make -C soc filelist-check` 验证 3 份 SoC
清单，`git diff --check` 通过。模块行数审计中 SoC top 从 1,343 降到 1,271 行；当前仍有 5 个模块超过
1,000 行，详见 `.work/module_line_audit_current.txt`。本次只是去除无效连线和源代码噪声，不据此宣称综合
面积下降；仍需继续分拆超限模块，并以 OOC/全 SoC 综合验证 Matrix+Complex 70,000 LUT 和 FPGA 部署目标。

### 2026-10-12 MQR4/Complex 集成回归与未使用配置线清理

复核 Complex controller 的配置字段别名后，确认 `saturate_enable` 和 `scale_mode` 仅有声明、没有任何
消费者，删除这两个未使用内部信号；descriptor ABI 字段保持不变，未改动实际配置/数据通路。该清理解决了
Complex controller 对应的两个 `UNUSEDSIGNAL` 告警。其他 `UNUSEDSIGNAL`、位宽和同步/异步 reset 告警仍需逐项
判断后再清理，不能把 lint 总体通过等同于零告警。

随后移除 MQR4 controller 不使用的 `command_id_i` 子模块端口及其所有连接，并去掉仅供 XOR 消警使用的
`unused_command_id`。`output_bytes` 的完整上下文值直接用于双缓冲容量判定，不再保留被汇总器引用的本地别名；
上层 Matrix/Vector 与外部任务接口仍保留 command ID，只有内部 MQR4 控制器接口收窄。

回归结果：`make -B -C rtl/engines complex-throughput` 通过普通与 `+stall` 两种运行，覆盖在线 Softmax、
INT8 argmax/QACT、RMS-A8、QADD/QMUL/requant 和长混合 FMA；`make -B -C rtl/engines matrix-mqr4-exec`
在接口收窄后重新通过 MQR4 v2/v3/v4、dense shift 与 stall/readback 路径。`make -B -C rtl lint` 成功展开 145 个模块，
但仍报告已有其他类别告警；`git diff --check` 通过。

当前逐模块非注释行统计为 125 个 design 模块，其中 5 个仍超 1,000 行：Complex controller 2,475、
Complex engine 2,556、scheduler 2,534、MQR4 controller 1,625、SoC top 1,271，见
`.work/module_line_audit_current.txt`。本轮只做未使用信号清理和回归，没有综合结果，不能据此宣称 LUT 或时序
改善；后续仍需将这五个模块继续拆分，并对 Matrix/Complex 做 OOC 资源及时序验收。

### 2026-10-12 SoC 计算引擎集群抽取

将 DMA、矩阵/向量、Complex、共享 L1 客户端 fabric 和矩阵写后读旁路跟踪收进
`npu_single_core_engines`。顶层只保留调度器任务映射、DDR/MIF 路径、外设及中断集成；新增
`npu_engine_task_req_t` 与 `npu_engine_task_done_t`，把引擎任务载荷按 DMA、Matrix、Vector、Complex
顺序成组传递。子模块仍独立握手，任务字段顺序、L1 请求路由和完成状态映射保持原合同。写后读旁路继续
使用原先的 `crg_core_reset_n`，引擎与 fabric 则继续使用 `functional_reset_n`，保留软复位时的区别。

同步更新 SoC、综合 filelist 和系统 testbench 的层级探针。`make -C soc filelist-check`、
`git diff --check`、`make -B -C rtl lint` 均通过；Verilator `make -C rtl system-test` 最终通过，
报告 `TB_SYSTEM_PASS static_commands=20 system_reads=42 system_writes=1 matrix_l1=37 vector_l1=60`，
并通过软复位保留任务检查。lint 仍有既有位宽、未使用信号/参数、空端口和 reset 风格告警，需逐项处理。
补充回归 `make -B -C rtl/engines complex-throughput` 和 `make -B -C rtl/engines matrix-mqr4-exec`
均通过，覆盖 Complex 正常/回压长流、MQR4 v2/v3/v4、dense shift 和 readback。

模块行数审计为 126 个 RTL 模块，4 个仍超过 1,000 行：Complex controller 2,475、Complex engine
2,556、MQR4 controller 1,625、task scheduler 2,534。`npu_single_core_top` 已降至 **989 行**，新集群模块
337 行。审计快照保存在 `.work/module_line_audit_current.txt`，系统回归日志为
`.work/single_core_engine_cluster_system_final_20261012.log`。本次完成的是层级重构与功能回归，没有运行 FPGA
综合，不能据此声称 LUT、BRAM 或时序改善；下一步继续按职责拆分剩余四个超限模块，并复测各自引擎回归。

### 2026-10-12 MQR4 上下文与地址接口收窄

lint 显示 MQR4 上下文结构把五个仅由地址寄存器模块内部使用的 batch stride 一并导出，外部没有任何消费者；
同时地址生成响应将 `wide_stream_column` 暴露给 controller，但 controller 只使用它来生成另一个响应字段。
将五个 stride 改为 `npu_matrix_mqr4_context` 的私有寄存器，并把 wide 列索引设为地址模块内部组合信号，
收窄两个 package 接口，保留 descriptor 解码、batch 地址推进和 beat/列映射语义。

验证：`make -B -C rtl lint` 通过；原有 controller/context 的未使用打包位告警和地址响应未使用位告警消失，
descriptor 原始输入中未被该子模块消费的位仍由完整 descriptor validator 检查。命令
`make -B -C rtl/engines matrix-mqr4-exec` 通过 MQR4 v2/v3/v4、dense shift、Direct reuse 与 legacy readback。模块总行数仍有四项超过
1,000 行；该接口收窄是层级和信号清理，不宣称 LUT 或时序改善。


### 2026-10-11 Complex descriptor 路由快照拆分

将 `npu_complex_engine` 内 descriptor 的公共/专用格式检查、地址范围计算和引擎路由候选抽取为
`npu_complex_route_decode`。结果通过 `npu_complex_route_decode_pkg` 的 packed record 成组传递；
原有 `route_pending → validate_pending → launch` 两级快照和 QACT LUT 命中条件保持不变，未增加
任务发射周期。Complex engine 非注释行由 2,556 降到 1,986，新增 decoder 为 698 行。

新增 package/module 已登记到 RTL 与引擎 Makefile、SoC NPU filelist、VCS filelist 和 Complex OOC
Tcl。验证结果：`make -B -C rtl/engines complex` 通过；`complex-throughput` 的无回压与 `+stall`
两组都通过，FP32/FP16/fixed 长流周期分别为 3,600/1,049/3,329（回压下为 3,604/1,058/3,358）；
`make -B -C rtl system-test` 通过，20 条静态命令完成，系统读写为 42/1，软复位保留任务测试通过；
`make -B -C rtl lint`、`make -C soc filelist-check` 和 `git diff --check` 通过。Lint 仍有既存
unused/unconnected、未驱动 generate 分支和同步/异步复位混用告警；本轮没有通过抑制警告掩盖它们。

当前行数审计仍未通过：超限项为 `npu_complex_controller`（2,475）、`npu_complex_engine`
（1,986）、`npu_task_scheduler`（2,534）和 `npu_matrix_mqr4_controller`（1,625）行。本次是已回归的
局部层级整理，不是行数目标完成；也没有运行 FPGA 综合，因此不据此推断 LUT 或时序变化。

### 2026-10-11 MQR4 Direct descriptor 生成拆分

将 MQR4 controller 内给 Direct GEMM 子引擎生成的 2,048-bit 静态格式 descriptor 移入
`npu_matrix_mqr4_direct_desc`。controller 只传入当前 activation/weight/output 基址、group、tile 列数和
双 scratch 标志；字段偏移、固定格式常量、group 地址步进与输出地址选择保持原表达式，子模块不引入
寄存器或额外周期。controller 非注释行由 1,625 降为 1,607，新子模块为 35 行。descriptor 字段当前
仍由父级集成仿真验证，后续可增加逐字段 ABI 断言。

模块已加入 RTL/Engine Makefile、SoC NPU filelist、VCS filelist 和 Matrix/Vector OOC Tcl。
`make -B -C rtl/engines matrix-mqr4-exec` 通过 MQR4 v2/v3/v4、Direct reuse、dense shift 与 legacy
readback；`make -B -C rtl lint`、`make -B -C rtl system-test`、`make -C soc filelist-check` 和
`git diff --check` 均通过。系统回归报告 `TB_SYSTEM_PASS static_commands=20 system_reads=42
system_writes=1 matrix_l1=37 vector_l1=60`，并通过软复位保留任务测试。

行数快照 `.work/module_line_audit_current.txt` 显示 128 个 RTL 模块中仍有 4 个超出 1,000 行：Complex
controller 2,475、Complex engine 1,986、MQR4 controller 1,607、task scheduler 2,534。当前 Matrix+Complex
70,000 LUT 目标也尚未证明：最新留存的完整 SoC 综合日志 `.work/soc_fpga_100mhz_fp16_pair_joint_20261009/reports/vivado.log`
记录 Matrix/Vector 38,044、Complex 40,523、合计 78,567 LUT，超过预算 8,567。上述 MQR4 仅是组合逻辑
分层整理，没有新综合数据，不能计作面积收益或 FPGA 通过。

### 2026-10-11 四个超限模块完成职责拆分

本轮首先完成层级整理和功能回归，面积与 FPGA 时序仍须独立综合验收。按
`make -C rtl module-line-audit` 的口径统计（去除注释和空行），当前 **147 个模块、0 个超限**：

| 原父模块 | 拆分前有效行 | 拆分后有效行 | 新层级职责 |
| --- | ---: | ---: | --- |
| `npu_complex_controller` | 2475 | 906 | admission/load/compute/math/retire 组合阶段及集中寄存器提交 |
| `npu_complex_engine` | 1986 | 975 | task router、共享 arithmetic fabric、legacy path、L1 fabric |
| `npu_matrix_mqr4_controller` | 1607 | 966 | setup/accum/reduce/final 阶段及控制寄存器 |
| `npu_task_scheduler` | 2534 | 934 | event admission、dispatch frontend、control transaction、lifecycle |

新增 `npu_complex_control_step_pkg`、`npu_complex_engine_partition_pkg`、
`npu_matrix_mqr4_control_pkg`、`npu_task_scheduler_partition_pkg`，明确请求、返回和状态记录的
所有权。Scheduler 中槽数组及索引宽度仍由 `TASK_SLOTS` 派生，经参数化端口传递，不把槽数写死到
全局 package；任务状态镜像只保留在非综合分支。Complex/MQR4 的 packed 数组维度沿用原索引方向，
有符号量化参数的整元素读取显式使用 `$signed`，避免 unpacked→packed 转换改变负数解释。

各控制阶段只生成原同拍更新；没有为了分文件增加任务周期。MQR4 并行 profile/Direct 返回先生成
`control_base`，状态阶段再按原优先级覆盖，最后由唯一寄存器模块提交。Scheduler 的软件控制事务独立
保持 QUERY/WAIT/FENCE 响应，槽释放仍在 lifecycle 中按原响应握手条件执行。对 abort、软件 ACK、
同拍引擎完成与新任务接收保持原写入次序。

同步登记 RTL/Engine Makefile、SoC/VCS/综合 filelist 和对应 OOC Tcl；额外修复 Complex OOC
源列表的提前闭合及两个 scheduler probe 的依赖遗漏。4 个 Tcl 源列表通过独立 Tcl 解析和文件存在性检查，
SoC NPU filelist 也通过独立 Verilator lint。`engine-test` 改为复用
`RTL_SRCS`，消除手写源列表遗漏 package 的问题。被删除的只是 legacy `mem_req_write` 返回字段及
已移交控制寄存器所有权后留下的空语句；内部实际访存写控制仍保留。控制状态、profile 请求/响应计数、
Direct pending/inflight、软件响应保持及完成通知保留位补充了中文注释。

功能验证采用重构前文件构建 shadow reference，给两份实现输入相同响应及回压，在时钟下降沿比较
握手和有效载荷；MQR4 另外逐元素比较全部迁移的控制寄存器。临时 shadow 源和日志置于
`.work/refactor_checkpoint_20261011/`，不进入生产 filelist：

- `complex_equivalence_regression.log`：Complex controller 普通及回压对照通过。
- `complex_engine_equivalence_regression.log`：Complex engine 普通及回压对照通过。
- `mqr4_equivalence_regression.log`：MQR4 group 流水、数值错误和访存错误排空对照通过。
- `scheduler_equivalence_regression.log`：Scheduler 派发与同拍替换逐拍对照通过。
- `mqr4_regression.log`：MQR4 v2/v3/v4、dense shift、legacy-wide readback 主功能通过。
- `mqr4_pipeline_final.log`：profile 16 项/8 beats、非法 profile 排空、K=256/896/4864
  的宽累加与一次 RNE 精确结果通过；38 group 场景 PE issue=608。
- `complex_stream_regression.log`：输入缓存、混合 FMA、FP32 ADD/MAC 及 RoPE 流回归。
- `control_system_regression.log`：控制与完整 NPU 系统回归通过，`TB_SYSTEM_PASS` 显示 20 条命令全部完成、
  DDR 请求读/写为 42/1、Matrix/Vector L1 握手为 37/60；软复位保留任务检查通过。
- `engine_integration_regression.log`：多引擎集成通过，L1/MIF 握手为 305/4。
- `refactor_final_lint.log`、`synthesis_defines_lint.log`：普通和 `SYNTHESIS` 分支 lint 通过。

MQR4 的历史重叠测试在重构前也失败，旧程序在最后一个 Direct 刚接收时就要求累计至少 16 次
context 访存。完整任务结束后原版与重构版都只有 14 次，且 group 发射间隔都是 **67/92/90 拍**。
测试改为在任务完成后确认第 1～3 组各自均存在 Direct/context 重叠，保留全部数值、错误返回及
排空断言。旧 `DIRECT_LATENCY+12` 的吞吐目标通过 `+strict-performance` 独立检查，当前仍未达标；
默认功能回归通过不能替代此性能验收。本轮没有宣称吞吐提升，也没有宣称 FPGA 面积或时序通过。

Lint 仍有已有的位宽、未使用位/参数、空端口、Matrix scalar task 的多写者分析和 PE generate 分支
未驱动数组告警；本轮不通过新增告警屏蔽来隐藏它们。模块行数审计快照为
`.work/module_line_audit_current.txt`。

功能回归的常规复现命令（shadow 对照另外依赖本轮保存的原始源码快照）：

```bash
make -C rtl module-line-audit lint
make -C soc filelist-check
make -B -C rtl control-test engine-test system-test
make -B -C rtl/engines complex-throughput complex-input-cache \
  matrix-group-requant-exec matrix-group-requant-group-pipeline matrix-group-requant-profile matrix-group-requant-long-group
```

严格吞吐目标可单独执行（当前预期报告 group=2 间隔 92 拍超出 76 拍目标）：

```bash
.work/engine_verilator/matrix-group-requant-group-pipeline/Vtb_npu_matrix_group_requant_group_pipeline +strict-performance
```

### 2026-10-11 目录收尾与工具交叉验证

现用层级与命名以 [RTL目录组织与命名规范](../RTL目录组织与命名规范.md) 为准；上文旧名是历史
过程记录。生产模块总数 147，超限 0。新命名下远端 Verilator 5.048 已通过控制/引擎/系统
回归、Complex 连续流及回压、矩阵分组缩放重量化 v2/v3/v4 和 K=4864 长组。

跨工具检查额外修正 scale-align 的组合返回记录旧值依赖、关闭 mixed FP16 分支的多驱动，
以及 Vivado 通配包导入冲突；均保留原数值合同与流水握手。远端证据位于
`.work/organized_rtl_validation_20261011/`。严格 group 间隔目标仍保留独立门禁，未宣称吞吐达标。


### 2026-10-11 生产源清理与回归补充

`npu_fp32_mul_pipeline` 没有生产实例，只由数学参考测试调用；移至
`rtl/engines/tb/reference/`，同时修改两个 Makefile 的测试源路径。生产 FP32 乘法继续由共享 FMA
通路承担，不保留旧生产路径副本。当前生产模块审计为 **146 个模块，超过 1000 行为 0**。

远端 `reference_test.exit_status=0` 与 `math_reference.exit_status=0` 证明乘法参考及数学基准通过，
日志位于 `.work/area_acceptance_20261011_aad3585/`。该迁移仅清理生产源组织，不宣称减少综合 LUT。


### 2026-10-11 Scheduler 无复位 payload 与异步控制分离

生命周期模块的扫描候选 payload 原来与异步复位控制混写在一个过程，却没有对应的 reset 分支。
现统一 `decode_candidate_capture` 条件，将 engine/slot/opcode/command-id 移入纯时钟数据过程，
保留 `reset_n`、abort、单槽/末槽扫描和 live-valid 门控；valid 与扫描状态仍异步复位。
只合并两处相同的候选写入，不新增流水拍、不改变派发/完成优先级。补充中文说明有效位与载荷的关系。

父层 descriptor RAM 返回总线改为先声明再连接派发别名，消除 used-before-declaration 告警。
远端 control-test 全部通过（含 slot=1/3/5、预取回压/abort、双 Matrix 完成、FENCE/QUERY/ACK 和 inline 指令）；
改后的全 RTL lint 也通过。证据在 `.work/area_acceptance_20261011_aad3585/scheduler_payload/`。
冻结 Scheduler OOC 中原版出现四个 decode_pending Set/reset 同优先级告警，候选对应告警消失；
dispatch_frontend 等其他已有告警仍单独保留，不宣称整个工程已经无告警，也不以此宣称 LUT 净收益。


### 2026-10-11 DMA 准备流水的载荷与控制分离

DMA datapath 将行范围载荷放入独立时钟过程，在已有 `ST_FAST_LIMITS` 捕获，在下一选择阶段使用；
控制状态、握手和游标推进均不改变。中文注释明确快照生命周期和无复位载荷的有效条件。
远端 `dma`、`dma-stream-prefetch` 完整回归通过；非空非注释行数为 985，保持 1000 行限制。
冻结 OOC 同时获得 -164 LUT 与 setup +2.623 ns 的改善，但 setup/hold 仍失败，详见面积优化日志。


### 2026-10-11 验收时钟分级：模块 OOC 150 MHz，全 SoC 100 MHz

按最新要求，Matrix/Complex 模块 OOC 默认改为 **150 MHz / 6.666667 ns**，
全 SoC 仍为 **100 MHz / 10 ns**。保留共同 0.200 ns uncertainty 和综合前 XDC；
显式 100/120 MHz 覆盖仅用于历史对照，不替代 150 MHz 模块时序验收。
历史目录 `rtl/syn/vivado_100mhz` 名称保留以免破坏既有脚本引用，实际频率以配置和 XDC 为准。

远端 Tcl 配置测试退出 0，检查默认频率、100 MHz 历史覆盖、Matrix/Complex 综合前约束与 directive；
独立全 SoC 验收配置测试也退出 0，确认默认仍为 100 MHz。日志在
`.work/ooc_150mhz_20261011/{config_test,soc_config_test}.log`。新的 150 MHz 综合单独启动，
此前 100 MHz 面积 A/B 继续保存为历史结构比较，不宣称当前模块时序已通过。


### 2026-10-11 模块 OOC 目标调整为 125 MHz，面积优先

按最新要求，生产 OOC 默认频率由 150 MHz 调整为 **125 MHz / 8 ns**；
全 SoC 默认仍为 **100 MHz / 10 ns**。uncertainty 仍为 0.200 ns，综合前施加 XDC。
150 MHz 已启动实验继续保留原约束，不改时钟重写结果；后续模块验收使用 125 MHz。
Matrix/Vector 与 Complex 合计不超过 70,000 LUT 的目标不变，保留通用指令能力，
以冻结源码的面积 A/B 与功能回归决定是否合入；配置测试通过不代表硬件时序通过。
