# NPU 功能优化日志

## 2026-10-26：Complex分区复位、有效PV计数与新版完整SoC对话

新增15分区异步断言/同步释放，启动等待期禁止任务握手；10次释放和中途再次复位检查通过，
8-lane完整Complex正常/背压回归通过。物理复核针对上一轮−0.165ns、扇出13527的recovery
路径；新版200MHz OOC已启动，仍保留全局IO、setup/hold门禁，尚不能宣称时序通过。

修复PV监视器固定四lane计数与bank索引。4/8-lane完整回归正常/背压均通过，128×64的
窗口有效利用率分别88.35%/49.81%，八lane完整任务仅约9%收益，未达到95%。新版零KV、
DDR时序、32K容量的“你好”和三轮1023-token上限SoC会话已在远端并行运行。10token/s、
完整三轮语义仍未验收。详见[本轮核验记录](Complex复位分区与有效吞吐核验_20261026.md)。

## 2026-10-26：最新成本表与原程序/候选分离

最新组合 RTL 的3M-cycle SoC探针完成，稳定源码manifest通过。估计器默认改用流水组合表，
分别显示原程序和重排候选，防止把未部署重排的收益归给当前设计；54周期组基准不会重复扣除。
实际历史30/1024下原程序decode估计8.13/3.91 token/s，尚未达到10。
独立16-lane PV实验数值通过，但发射减少转为分子RAW等待，收益不足0.5%，因此未进入生产。
详见 [最新结果和等待分类](NPU短程性能估计与调度实验记录.md)。

## 2026-10-26：Matrix 连续半组与 Complex 行完成寄存边界

Matrix 在末拍 B 返回时预读前半，真实 L1 单组 55→54 周期，仍保持两拍全部 PE 连续发射；
操作数 stream 与完整 Matrix group-requant 回归通过。Complex 使用已有 VALUE_DONE 寄存
边界切断 PV 行换接的组合反馈，数值/吞吐回归通过，128-row UPDATE 最大增加两拍。
新 Matrix/Complex OOC 并行运行，尚未宣称时序通过。详见
[流水边界验证](Matrix与Complex流水边界验证_20261026.md)。

## 2026-10-26：短程性能估计与 L1 分段读写并行

增加远端 `make npu-token-estimate`，以真实 IR、有限调度窗口、短程 SoC 服务样本比较分块
和独立指令重排；拒绝把没有编码事件的推导内存边当作硬件等待。
详见 [筛选实验](NPU短程性能估计与调度实验记录.md) 和 [设计说明](../NPU短程性能估计与窗口调度设计.md)。

PACK/SPLIT 复用标准 L1 copy FIFO 与独立发射/退休游标，64×128 字节真实 16-bank L1
搬运从 19524 降至 1047 周期。数值、空洞、反压、边界、故障恢复及完整 DMA 回归通过。
详见 [DMA 分段流水验证](DMA分段L1流水验证_20261026.md)。10 token/s 尚未验收。

## 2026-10-26：Matrix 入口译码自然位宽与等价回归

入口跨度计算去除 DSP 级联，30,000 组描述符等价及完整 Direct 功能回归通过。
相同寄存父模块中译码 FF 路径 setup 从 −0.253 ns 改善为 +0.186 ns；
完整 OOC 尚未宣称通过。详见 [译码时序记录](Matrix入口译码时序优化_20261026.md)。

## 2026-10-11：矩阵分组缩放重量化命名与 RTL 目录整理

- 原 MQR4 硬件模块统一改为 `npu_matrix_group_requant_*`，中文名称为“矩阵分组缩放重量化”。
  module/package/类型/实例、测试目标及 SoC 观测接口同步修改，未添加旧名 wrapper。
  既有二进制 opcode、魔数和软件 ABI 保持兼容；重命名不要求重新导出模型。
- Matrix 按 array/direct/group_requant/scalar 分层；group_requant 再分 control/datapath/descriptor。
  Complex 按 control/descriptor/arithmetic/streams/memory 分层；Scheduler 按
  admission/dispatch/lifecycle/storage 分层；DMA 与顶层互连同步整理。
  详细目录及复现命令见 [RTL目录组织与命名规范](../RTL目录组织与命名规范.md)。
- 构建清单统一登记新路径和 package 顺序；修复 SoC chat/观测平台对拆分前内部层级的引用。
  `module-line-audit` 为 **147 个模块、0 个超限**，限制为每模块 1,000 行非注释代码。
- 远端 Verilator 5.048 复核发现：旧命名基线和新命名版本都存在 scale-align 返回记录跨两个
  组合过程的旧值依赖，导致 tile maximum 为零。合并为单组合过程，保持组合延迟/位宽和协议，
  v2/v3/v4 ACCUM→REDUCE→FINAL、K=256/896/4864 的宽累加与一次 RNE 断言已通过。
- Complex 禁用 mixed FP16 分支不再驱动算术 fabric 已拥有的响应记录；只将请求端置零。
  同时去除无关 math package 通配导入，消除 Vivado 的 ST_IDLE/state_t 命名冲突；FIFO payload
  在实例前声明，避免隐式 wire。未通过屏蔽工具警告替代修复。
- 远端 control-test/engine-test/system-test、Complex 普通及回压流、input-cache 与 SoC 集成 lint
  已通过；SoC chat 的 full/interactive/smoke 三种配置 lint 也均通过。验证证据根目录为
  `.work/organized_rtl_validation_20261011/`，工具运行于
  `ua437-tcp-relay`。功能通过不等同于严格吞吐、完整模型语义或全 SoC FPGA 部署验收。


## 2026-10-06：最终 RMSNorm 融合静态输出 A8 scale

- `RMS_A8` 增加 M4TS `flags=2` 的静态输出 scale 模式：Complex stream 从 QNorm 参数读取
  编译期确定的输出 scale，归一化后直接写出 INT8 LM-head 输入。动态 A8 的 `flags=0`
  合同保持不变；静态 scale 需满足硬件 Q31 范围检查。
- Qwen2.5 full-token 导出器在 MQR4 完整链接下将最终分片 `NORM + REQUANTIZE` 尾段替换为
  一条 `RMS_A8`（8 条 NORM 与 4 条 REQUANTIZE 合并为 1 条），减少尾段 command/window
  占用；把 256-byte Complex descriptor 放入现有参数映像并加入外部描述符重定位范围。没有
  真实 MQR4 物理参数区的合成测试链接仍保留原尾段，避免改变旧 package ABI。
- `COMPLEX_QWEN_PROFILE=2` 为 SoC 综合新增 stream-only 选项，可移除 legacy/NORM-only 慢控制器；
  `0/1` 原配置和 Makefile 默认值保持兼容。此模式只适用于最终输出已改成 `RMS_A8` 的程序。
- CModel 44 项测试、Complex RTL 测试及编译器/重定位/最终 token 定向测试通过。完整 Qwen
  package、逐位对照旧 `NORM + REQUANTIZE`、SoC 32K 语义尚待回归；stream-only 面积和 120 MHz
  顶层时序也仍待远端综合，当前不得视作部署验收完成。

## 2026-09-22：Q25FUL2 RMS_A8 描述符重放缓存

- 32K Q25FUL2 每个 token 都会重复使用相同的 `DYNAMIC_A8` RMSNorm 描述符。原先
  `npu_external_desc_loader` 每次都从 DDR/MIF 重新读取 256 字节描述符，在 DMA 正忙时
  增加仲裁和响应等待，异常时还可能在第二个 token 的 Complex 入口触发 `BAD_DESC`。
- 新增一项单项缓存，仅对 ABI 已确认的 `function=25`、`numeric_cfg=0x0001105f`
  RMS_A8 描述符生效；缓存命中仍检查 40 位物理指针和 `command_address_valid`，所以不会
  绕过保留位、未对齐指针或 MIF 错误。普通 Dynamic-A8 描述符继续走原始 DDR 路径，abort
  会清空缓存。
- 外部描述符调度回归新增“首次 DDR 读取、第二次零 MIF 请求”的 RMS_A8 重放测试，并覆盖
  注入 MIF 地址错误及非法命令字段；`make -C rtl external-desc-integration-test` 通过。
- 本地 DDR SoC 探针已重新编译（Verilator `-O3`），运行至 5,000,000 周期未再出现此前的
  `SOC_NPU_FIRST_TASK_ERROR ... opcode=145/BAD_DESC`；由于完整 Q25FUL2 首 token 仍需更长
  仿真，当前只记为链路修复候选，不能宣称 SoC 语义或性能验收完成。探针日志：
  `.work/logs/qwen25_soc_cache_probe_20260922.log`。

## 2026-09-15：修正 Q25FUL2 上下文元指令的 cmd128 线格式

- Program Sequencer 对 `CONTEXT_GUARD`/`CONTEXT_PATCH` 直接消费完整 cmd128
  记录，并要求 marker 字节之外的 dtype/timeout/flags、事件和命令号字段为零。
  编译器此前沿用了普通操作的 `ordered` 和默认事件值，实际 marker 会变成
  `0x11/0x12`，尾部字段也带有 `0xff`，导致 RTL 在长图启动后报 malformed metadata。
- 汇编器现在保留逻辑调度信息，但为这两类元指令清零 wire flags、wait/signal 和
  command-id；普通控制/引擎指令的事件编码不变。新增汇编器回归测试覆盖带 ordered
  文档属性的 `CONTEXT_PATCH`，并重新生成 128-token Q25FUL2 试包通过 Python、SoC
  host graph 和 RTL online Softmax/PV capability 预检。
- 这是启动 ABI 的功能修复，不代表数值推理已经完成。32K 包仍需真实 SoC DDR 首
  token、多轮 KV-cache 和语义对照；结构预检不能替代端到端验收。

## 2026-09-15：Q25FUL2 32K 可复用上下文图与 SoC 地址合同

- 编译器的 Qwen2.5 可复用 Attention 图将每个 128-token KV 分块绑定到固定的
  layer/ring slot 和 16 MiB KV window。运行时位置只通过 `CONTEXT_GUARD`、
  `CONTEXT_PATCH` 和 `PROGRAM_CONTEXT` 改变有效长度、RoPE 索引及当前写槽；不再给固定
  KV 源地址叠加一次动态 position，避免环回后重复加址读取错误槽位。每个分块保留
  `ONLINE_SOFTMAX_PV`，尾块通过紧随其后的 valid-length patch 处理。
- `qwen25_static_full_token.py --reusable-context` 现在可以把单一 cmd128 图和完整的
  embedding、weights、immutable constants、tokenizer、零填充 initial-KV section 打包为
  `Q25FUL2`。Q25FUL2 的 selector 3 覆盖不可变参数，selector 5 在 SoC 运行时以 constants
  为根并通过窗口连续覆盖 tokenizer gap 后的 KV ring；常量区不再重复携带数百 MiB 的 KV 空间。包描述符使用大于实际实现
  周期的上限，仍由 SoC 运行时检查超限。
- 裸机 `qwen25_static_full`、Verilator host 和 32K capability preflight 已统一接受
  Q25FUL2，并保持 CPU 只写 token/context 标量、NPU DMA 负责大数据搬运。新增根目录
  `make qwen25-static-reusable-package` 作为显式导出入口，避免普通 Q25FUL1 position-0
  构建误当作 32K 图。
- 本条是 ABI、编译器和运行时功能里程碑；真实 24 层 Q25FUL2 图仍需通过 CModel 数值
  token、SoC DDR 首 token 及 32K 多轮语义验收后才能标记为完成，当前不能把结构预检或包
  生成结果当作完整推理通过。

## 2026-09-12：修复 SoC 数值诊断尾段的事件代际错误

- Qwen2.5 position-0 DDR SoC 数值诊断已逐层通过全部 24 个 INT16 residual
  检查点，但最后的 RMSNorm、LM Head 与 ArgMax 尾段在 89,834,021 个仿真周期时返回
  `BAD_DESC`。命令检查确认尾段从 command 33533 开始，前 87 条均为上一连续程序代际的
  `EVENT_REARM`；诊断程序在每个 layer 的人工 `PROGRAM_CLEAR` 边界会跳过同类前缀，尾段却
  漏掉了该规则。
- 尾段现在也只跳过连续的前导 `EVENT_REARM`，并打印实际 command start、跳过数量与尾段
  周期。该修改只作用于逐层停机读回的诊断模式，不改变正式连续命令流。裸机程序以 RV64
  `-O3 -Wall -Wextra -Werror` 重新构建通过，numeric-package 与三轮 package 的 7 项单元测试
  通过；完整 DDR SoC 首 token 仍以重新仿真得到 token 输出作为最终门禁。

## 2026-09-12：将 SoC token UART 搬运放入下一次 NPU 执行窗口

- Q25FUL1 裸机程序增加一项 token 深度的 UART 队列。当前 token 完成后立即执行 oracle
  校验并保存待输出记录；下一 token 的 NPU program 成功 launch 后、CPU 进入中断等待前，
  才轮询 UART 发送上一 token。稳态下 UART 发送因此与 NPU 推理并行，首个输出增加一次启动
  延迟，但不会串入相邻 token 的 NPU program 周期。
- 每轮最后一个 token 没有后继 launch，程序会在 phase/turn summary 前显式清空队列。
  日志增加 `overlapped_with_npu` 字段以区分稳态重叠输出和轮尾同步输出；token 的 oracle
  判定仍在结果产生时完成，不受延迟打印影响。RV64 `-O3 -Wall -Wextra -Werror` 构建及现有
  三轮验收/性能报告 7 项单元测试通过。

本文件记录不以 LUT、BRAM、DSP 或静态时序收敛为目标的修改：RTL 功能、指令与 ABI、编译器 lowering、驱动、CModel、SoC、模型导出、部署和端到端验证。面积、资源分布和 Vivado 时序结论只记录在 [NPU面积优化日志](NPU面积优化日志.md)。

## 记录规则

- 每项经 A/B 验证为正向的优化必须在代码提交中同步更新对应日志，记录提交、基线与优化后
  周期、吞吐或资源结果、PE 利用率、100 MHz 时序、测试范围和适用边界；未取得终态证据的
  实验不得写成已完成结果。
- 每项应说明功能边界、运行时 CPU/NPU 分工、验证证据和已知限制；不能把 CModel、编译器结构检查或裸机构建误写为 RTL SoC 端到端通过。
- 模型相关常量、量化参数、L1 地址、DDR 映射和 cmd128 均在编译期生成；CPU 只做控制、标量 token 交接和串口输出。大张量搬运统一由 NPU DMA 或 SoC DMA 执行。
- 只有完整 SoC 仿真或板级实测才能声明 SoC 性能；CModel cycle 只说明参考模型中的指令/存储语义和周期口径。
- 本文于 2026-09-09 从原混合记录中迁入所有功能、编译器、RTL 功能、SoC/CModel 与部署条目。条目中的综合数字若出现，仅用于说明该功能变更的可实现性，不构成面积验收结论。

## 2026-09-12：L1BUF 收敛为 1 MiB

- 面向 K325T 的 SoC 顶层将 `NPU_L1_BYTES` 固定为 **1 MiB**，并把该值传入 NPU Core；
  LSC capability CSR 改为报告实例化容量，避免软件继续读取旧的固定 1536 KiB 数值。
- RTL 默认值与容量上限、CModel 三套 L1 配置、Driver 边界、传统编译器目标配置、AREF
  检查、Qwen2.5 runner/SoC package 边界和 Qwen3.5 planner 默认值统一为
  `1048576` bytes。L1 仍为 16 个 1R1W bank，软件可见地址范围为
  `0x00000..0xFFFFF`；bank 数、端口结构和 packed INT4 ABI 不变。
- Qwen2.5 当前 Attention 流式实现最多处理 32 个上下文 token，其 L1 K/V staging 位于
  `0xF0000..0xF3FFF`，可在 1 MiB 内执行；DDR 中的 1129-token KV ring 容量不因本次修改
  缩小。要完成 1024-token 持续会话，后续必须把 Attention 改为固定窗口的 DDR→L1 分块
  流水，不能把完整 K/V history 常驻 L1。
- 先前 1536 KiB 配置下得到的 2.638882 token/s CModel 数据只保留为历史对照。当前性能
  门禁必须重新生成 1 MiB artifact，并在相同 DDR 时序模型下复测后才能登记。

## 迁移索引

下表保留原记录主题，避免将早期功能事实藏在面积日志的历史版本中；后续更新应直接追加到对应日期的功能段。

| 日期 | 迁入主题 |
| --- | --- |
| 2026-09-06 | Complex 吞吐/Qwen 调用审计；Vector packed INT4 RTL；软件、Driver、CModel packed-INT4 ABI；Matrix packed INT4 生产恢复；统一 Matrix/逐元素流式前端；固定切片仿真告警清理；可变阵列 A/B 双缓冲；统一计算域接管和退役 RTL 清理；形状自适应 Direct 外积调度；M=1 INT4 紧凑 A 预取；L1 panel 零复制响应流水；静态 RoPE 指令和 Complex 弹性流水。 |
| 2026-09-07 | RoPE beat-stream/ping-pong 取数；FP32 ADD 流水、公开指令和 L1 前端；跨引擎指令流水与 FP32 SUM 分片；首次使用常量 DMA 预取；TVM 相连子图合并；Qwen RMSNorm、因果 Softmax、RoPE、Head Norm→RoPE 卸载；大指令图 Event 归约；Qwen 裸机 Complex 与 NPU DDR 修复；编译期 Direct 权重分组；Matrix→Complex、Requantize→Complex 流水；Complex FP32 算术复用；全 Direct 紧凑 A。 |
| 2026-09-08（Qwen/通用） | Complex 分片 Argmax 与 Qwen 全词表 Argmax；长静态程序 `EVENT_REARM`；Complex 直接生成 packed INT4 与 M=1 紧凑 A/C；W4A8 路径和 Native Q4/Q6 数据合同。 |
| 2026-09-08（LFM/TVM） | Q4_0 partial 与多行 FP32 scale reduce；Q6_K 无损 W6A8 导出和 Direct 运算；精确 decode 预算/ShortConv 审计；TVM ShortConv、宽 RMSNorm、persistent session、整模型 AOT 生命周期；LFM 导出规划、串口 token ABI、DDR 常驻权重。 |
| 2026-09-09（前端/存储） | LFM 静态 weight window 与镜像 codegen；weight/scale 分段交织；真实 Q4/Q6 linear；Q6 embedding Gather；Scatter、2K/4K KV、KV window；真实 ShortConv 系数、编译器 L1 地址、93 linear Sequencer 镜像和真实校准。 |
| 2026-09-09（整层/尾部） | 45 RMSNorm、embedding→Norm、ShortConv 和 FFN 串接；完整层、16 FFN、10 ShortConv、6 Attention 生成；SoC token 串口输出；GQA QK/Softmax/PV；固定位置整 token 编排；Attention mixer；Final RMSNorm/Q6_K LM Head/Argmax；L1 标量 ABI；Final QNorm export patch。 |
| 2026-09-09（部署验证） | 2 token/s 片段预算；ShortConv L1 state-init cmd image；固定位置裸机 Runner/package；完整 static-decode CModel gate 与 91,710 条真实命令的首次成功执行。 |

## 2026-09-06：计算域、INT4 与 L1 数据通路

### 多位宽 Matrix/Vector 功能合同

- 恢复 packed INT4 语义：每字节承载两个 signed INT4，偶数元素在低半字节、奇数元素在高半字节，奇数尾的未用高半字节填零；Vector 的 stride、row stride、mask、读改写和饱和语义在 RTL、编译器、Driver、CModel 中统一。
- Matrix Direct 同样恢复 packed INT4，并在唯一物理 PE 阵列上保持 INT4/INT8/INT16 的 `16/4/1 MAC/PE/cycle` 合同。INT4 Direct 支持 K=1/15/16/17/511，K>511 由编译器用 `accumulate_c` 分段；普通 Scalar Matrix INT4 继续拒绝，避免生成不可执行指令。
- 软件、Driver 和 CModel 的 packed-INT4 ABI 已接通：常量、模型 artifact、运行时输入输出和 Vector 任务按物理字节计数；DMA 只传输 byte view，不做半字节搬运。Matrix INT4 在生产 panel 合同完成前曾被 assembler/inline decode/CModel 明确拒绝，防止软件抢跑。
- Matrix Scalar 和 Vector 的 MUL/FMA/DOT 合并进入 `npu_reconfigurable_matrix_vector_array`，不再复制第二套乘法阵列；MAX/CMP/SELECT 保留轻量专用逻辑。退役了旧 outer、dual-context、shared-MAC、单端口 Matrix/Vector arbiter 和不可达测试/探针，生产 filelist 只引用当前层次。

### 形状自适应外积调度与供数

- Direct 命令按真实 M/N 选择 `1×16`、`2×8`、`4×4` context；M=1、N=16、K=511 从固定 4×4 调度的 512 个发射周期降为 32 个，32 拍全部 16 PE 有效。M=2、N=16、K=33 的 2×8 路径也无计算气泡。
- 编译器支持 packed-INT4 K group 和 `K block → N tile → M tile` 顺序，让同一 B tile 在相邻 M tile 间复用；K=600 被正确拆为 496+104，尾部仍保持 half-byte 填零和 `accumulate_c` 语义。
- M=1 INT4 加入仅保存实际 A 行的同步 RAM 预取，Direct panel 的 B-only 请求与 A cache/FIFO 重新配对。K=511 门禁观测 32 次 A 预取、32 次 B-only panel 和 32 个连续计算 step；完整命令的准备/回写时间不应被误报为计算窗口利用率。
- L1 panel 响应改为直接复用同步 BRAM 读出级；M=1 A-cache 可覆盖 L1 返回流水。真实 `npu_l1buf + npu_matrix_direct_array_engine` 联调确认 K=511 的 32 拍计算窗口持续满 PE，有反压时数据保持与恢复正确。单 bank 的长期平均带宽仍无法靠有限 FIFO 弥补，编译器必须优先 bank coloring、A/B 复用和完整 panel 平均供给。

### 指令/RTL 功能扩展

- 清除了 Icarus 在固定 part-select `always_comb` 上的 `constant selects` 提示，改用等价 `always @*`；这是仿真兼容性修复，不改变 ISA 或流水周期。
- `COMPLEX_ROPE` 使用静态 Q1.15 sin/cos，支持 split-half INT16 语义；后续 ping-pong beat-stream 使对齐块的读取、四拍运算和写回重叠。单 L1 客户端的物理上限仍为 `2/3 pair/cycle`。
- 新增五级 `npu_fp32_add_pipeline`，以及公开的 `FP32_ADD`（双 lane stream）和 `FP32_SUM`（静态 `REDUCE0_PARTIAL/FINAL` 分片）。这些指令统一 raw-binary32 ABI、特殊值、tag/backpressure 和 compiler/driver/CModel 合同；FP32_SUM 允许长度至 4096 的分段归约，CPU 不合并浮点中间值。
- Scheduler 的 Vector 原始 cmd 重解码曾完成等价检查，但综合 LUT 门禁失败，因此未接管生产路径。

## 2026-09-07：Complex、编译器流水与 Qwen 卸载

### Complex 吞吐与算术复用

- Complex 微例审计确认当时 ACT、Softmax、Norm 的大部分周期停留在数学请求/响应状态，不能将局部快速返回误作持续吞吐。RoPE 的 II=1 接口也不等同于全部 Complex 算子满拍。
- `FP32_ADD` 的 L1 流式前端在 30 元素门禁中执行 48 次必要访问、请求跨度 52 拍，达到 92.3% 单口请求占用；实际性能仍受二读一写端口比例约束。
- `FP32_SUM`、`FP32_MAC`、`FP32_REDUCE_MAC` 以及后续 Softmax/RMSNorm 复用同一组 FP32 乘法、加法和流水接口，不增加每个函数一套独立浮点单元。

### 指令图与数据驻留

- 编译器依赖从整 tensor 细化到 L1 byte range 的 RAW/WAR/WAW；Matrix 和 Complex 按生产/消费块交错准入，中间数据持续驻留 L1，Event 是写回可见边界。
- 常量 DMA 改为首次使用分块预取，先到的权重即可启动 Matrix；`task_entries=2` 的双投影 CModel 从 27,544 降到 25,978 cycle，并观测到 1,567 个 DMA/计算重叠周期。此数是特定参考模型的调度证据。
- Direct C panel 可原地交给 Complex；Direct→Requantize→Complex 支持窄输出 dtype，避免 Host 重新排布。所有 Direct 模型启用紧凑 A，编译器按 M、dtype 与 K 分段生成地址和对齐。

### Qwen 功能卸载与 SoC 通路

- Qwen 的 RMSNorm、因果 Softmax、RoPE、RMSNorm→RoPE 组合已按 Complex 分片静态 lowering；常量 sin/cos、量化参数和分片角色都在编译期固化。完整 Matrix→RMSNorm 当时仍受动态 scale 合并限制，不能误称为全图零 CPU。
- 大型静态指令图采用流式事件归约与 `EVENT_REARM`，解除 cmd/event generation 复用限制；Complex 可直接生成 packed INT4 激活及 M=1 紧凑 INT8 A。
- Qwen SoC 裸机模板修复了 NPU DDR 主通路。使用 822,304,448-byte Qwen3-0.6B INT4/INT8 包的 smoke 通过，输出 `SOC_QWEN_CHAT_TEMPLATE_SMOKE_PASS` 与 `VERILATOR_SOC_QWEN_CHAT_PASS`；这只覆盖 RMSNorm 与一个 INT4 Matrix 模板，不是完整对话验证。
- Qwen 权重改为编译期 Direct 分组布局后，同一 smoke 从 3,528,175 减至 2,790,481 SoC cycle、DDR reads 从 63,179 减至 27,851；是模板级端到端观测，不应外推为完整模型 token 性能。

## 2026-09-08：LFM2.5 原生量化、TVM 与持续会话

### 原生 Q4/Q6 和 W4A8/W6A8

- LFM2.5 的 GGUF v3 导入优先保留原生 Q4_0/Q6_K。Q6_K→Q4_0 只能由显式实验开关启用并带 `experimental_q6_k_to_q4_0` 标记，出现精度/终止异常时回退原生量化。
- `DIRECT_GEMM` 支持 W4A8：INT8 activation 与 packed INT4 weight 的每 PE 8 MAC/cycle，16 PE 合计 128 MAC/cycle；Q4 block partial 用每 32-K 的 INT32 partial 和 `FP32_REDUCE_MAC` 应用原生 FP16 scale，CPU 不读 partial/scale。
- Q6_K embedding/LM Head 采用无损 W6A8 格式：每 PE 4 MAC/cycle、阵列 64 MAC/cycle；Direct 使用既有 4×4 leaf 与累加器组合 8×6 乘法。K 上限、紧凑 A 偏移、尾部填充、分段和 bit5 合同在 assembler、driver、CModel、inline decode 与 RTL 中统一。
- Q4 block 路径的初期命令时间利用率仍受每 block L1 partial 写回限制；后续应以 Matrix→Complex ping-pong partial buffer 与 DMA/Matrix/Complex 重叠消除停顿。

### 精确预算、ShortConv 与 TVM

- `lfm2_decode_budget.py` 直接读取实际 GGUF，区分精确模型量、局部 RTL 周期和设计预测。线性路径为 354,418,688 MAC、19,072 Matrix、26,240 Reduce；ShortConv 缺口包含两次 gate MUL、depthwise Conv、状态更新和格式转换。
- TVM Relax/传统后端新增 `ShortConvStateUpdate`、`FP32ReduceMac`、`FP32Requantize`。1024 通道 ShortConv 内核自动生成 93 条 NPU 命令，CModel 验证 1024/1024 通道与三行 state，独立内核 20,454 cycle/layer。
- TVM 的量化 RMSNorm 分区上限放宽到 4096，1024 宽度使用四条 `REDUCE0` 与四条 `OUTPUT` 片段；33 个 RMSNorm 节点可消除估算的 67,584 byte/token CPU 边界 copy（若 fallback 双向落 DDR 为 135,168 byte/token）。完整 libtvm 缺失时该 Relax 分区用例仅记为依赖跳过。

### 静态 AOT 生命周期与交互输出

- 生成 C 增加 `init/run_token/deinit`：初始化只做一次 arena、常量/静态程序、地址根、IRQ 与 core start；`run_token` 只处理 token 可变区。事件 terminal generation 通过静态 `EVENT_REARM` 尾段修复，双 token CModel 两轮均正确且第二轮不重建 arena/weight/program。
- 整模型生成器可封装一个大 NPU 分区和有限 CPU glue；多个独立 NPU 分区仍不能同时持有同一物理核地址根，故只提供兼容单次入口。LFM 主体应合并为一个 NPU program。
- `lfm2_static_frontend.py` 建立 LFM2.5 全模型导出计划并在编译期检查 16 层、148 tensor、10 ShortConv、6 Attention。生成的 token stream 回调逐 token 立即查询 tokenizer 并通过 UART 写出，不缓存整句；这只是接口/导出进展。
- `external_weights=True` 使生成 C 直接绑定 DDR 常驻权重，不把巨大常量展开进 ELF；weight window、权重/scale 交织、静态 cmd128 与部署元数据均在编译期生成。

## 2026-09-09：通用 Qwen 原生导出与 Qwen2.5-0.5B

- `export_npu_package.py` 成为新的通用入口，兼容保留原
  `export_deployment.py`。导出器从 checkpoint `model_type` 自动识别 Qwen2/Qwen3，
  包头记录 Q/K RMSNorm 合同；Qwen2.5 运行时不会访问不存在的 `q_norm/k_norm`。
- Qwen2.5 tokenizer 的 BPE merge 使用 Hugging Face 字符串编码而非旧二元数组，导出器
  现同时解析两种格式。真实 tokenizer 表已读取为 151,936 vocab、151,387 merges、256
  byte token；此验证只覆盖 tokenizer/包前端，不是模型推理通过。
- Qwen2.5 的 4864-wide MLP 改用编译期 Direct-B `4096+768` 列 panel 和 Complex
  SwiGLU `4096+768` elementwise 指令切片。K-group 内面板仍连续，NPU 直接 DMA 该
  范围；不增加 CPU 重排。RMSNorm 仅为实际 896 hidden state（以及 Qwen3 head norm）
  生成模板，避免错误生成超出 4096 上限的 4864 RMSNorm。
- `--npu-complex-ops` 明确表示包内嵌的是 NPU Complex cmd128 模板（RMSNorm、残差、
  SwiGLU、Softmax、RoPE、FP32 MAC、Argmax）；`--integer-host-ops` 仅作为旧命令行别名。
  Qwen2.5 当前线性数据合同为 W4A4，不能标注为 W4A8。
- 新增 Make 目标：`qwen25-deploy-package`、`qwen25-cpu-chat`、`qwen25-cmodel-chat`、
  `qwen25-python-gpu`。CPU/GPU 用于参考；CModel 和后续 SoC 必须复用同一个 `.npu`。
  目标为 100 MHz **2 token/s（≤50,000,000 cycle/token）**；尚未完成真实包导出或 SoC
  token 验证时，不宣称达到该性能。
- `QWEN_NPU_LAYER_PROGRESS=1` 为长时间 CModel/RTL template run 输出逐层的
  `start/done` 行并立刻 flush；行中仅含 host elapsed time 和 RTL backend 可用时的
  cycle delta，不能将其当作 CModel 或 SoC cycle 性能数据。
- 新增 `compiler/tvm_backend/llm_native_frontend.py`。它将 Qwen2/Qwen3 的
  Hugging Face 配置和 LFM2 GGUF metadata 规范化为同一个 decode IR：所有数值节点
  都标为 DMA/Matrix/Complex macro，CPU glue 只含标量写入、doorbell、IRQ/poll、
  Argmax 读取与 UART。`make qwen25-native-ir` 生成 Qwen2.5 实例；该 IR 是接入
  TVM static-AOT cmd128 lowering 的前端合同，不等于已经完成整模型 SoC 执行。
- Python CUDA 原生 Qwen2.5 对话对“你好”、1 token 输出“你好”；当前对称 group-32
  W4A4 CPU package 输出 `izi`。因此现有包仅是格式/CModel 路径门禁，**质量不通过**；
  后续量化必须以 native token/logit 对照为 gate，优先 W4A8/AWQ 校准而不是宣称 W4A4
  可部署。

## 2026-09-09：LFM2.5 全静态 decode 组合

### 常驻镜像、Embedding、KV 和层内核

- LFM 权重按 32 KiB 对齐输出到 256 MiB 常驻镜像；Matrix scale 与 weight 分段交织，减少窗口切换。外部权重、embedding、KV/RoPE、tokenizer 与 command image 均是文件 artifact，不嵌入裸机 ELF。
- 真实 Q4/Q6 线性计划已产生 cmd128；Q6 embedding 使用 `DMA_GATHER_ND` 读取 token-indexed 原生 Q6 记录，再经 DMA sign-extend 与两条 FP32_MAC 形成 1024 元素输出。CModel 对真实首词条验证 1024/1024 FP32 输出一致，计数 2,527 cycle。
- `DMA_SCATTER_ND` 支持索引 Scatter，形成 KV cache 写回基础；2K 和 4K layer-major KV 静态布局、`SET_KV_WINDOW` 和 4K scatter 变体已生成。有效长度仍是编译期固定命令变体，尚未有动态长度/因果 mask 语义。
- ShortConv 使用真实系数、静态量化记录和 L1 常驻三行 history；线性内核 L1 基址由整图编译器分配，93 次线性调用可组合成一个 Sequencer 镜像。

### 真实层和 Attention

- 真实参考图校准折叠 W4A8 static scale；45 个 RMSNorm、Q6 embedding→首层 RMSNorm、ShortConv in/out projection、mixer residual、FFN Norm 和 SwiGLU 逐步连接。每项均以真实 GGUF/校准数据做局部 CModel 数值门禁，CPU 不参与向量或 FP32 计算。
- 第一个完整 Transformer 层、16 层 FFN 统一生成、10 个 ShortConv mixer 统一生成、10 个完整 ShortConv layer 和 6 个 Attention 前半段均已形成静态构造器。`one_token_soc_validated` 在这些阶段仍保持 false。
- Attention 支持短上下文以及 1～4096 token 固定分片 QK→Softmax→PV；T=17 layer-2 门禁验证 score/prob/context 及 KV tile 语义。Attention mixer 与完整 Attention layer 在 T=17 生成完整层程序，局部 CModel 可执行且 residual 更新；固定有效长度不是多轮聊天能力。

### 最终尾部与标量 ABI

- Final RMSNorm、Q6_K LM Head、FP32 Argmax 已硬件化。65,536 vocab 使用 4,096 条 Direct GEMM、8,192 条 scale reduce 和 256 条 Argmax slice；CPU 不读取 logits。Final Norm→LM Head 的 64-byte QNorm patch 由公共权重 exporter 在编译期只写一次。
- NPU AXI Slave 既有 L1 host window 的 Driver ABI 公开 `npu_drv_l1_host_access_enable()`、`npu_drv_l1_read64()` 和 `npu_drv_l1_write64()`。完整 decode 的 CPU/NPU 边界只有每 token 4-byte 输入 token 与 4-byte Argmax 输出，访问只在 sequencer idle 后发生。

### 固定位置整 token 命令镜像

- `build_static_decode_dispatch_manifest()` 与 `build_static_decode_token_kernel_document()` 组合 Q6 embedding、position fill、16 layer、final Norm、Q6_K LM Head 和 Argmax。残差使用 `embedding → A → B ...` ping-pong；10 个 ShortConv history 位于 L1 `0x80000..0x9e000`；tail 直接消费末层 residual 并把 next-token 放在 `0x9e000`。
- 真实 context=32、position=16 的镜像为 **91,710 条 cmd128、1,467,360 byte**：embedding 11、position 1、10 ShortConv 43,955、6 Attention 26,987、final tail 20,756。CPU 数据面 metadata 为 **8 byte/token**（4-byte token write + 4-byte result read），CPU bulk copy/vector/float 为零。
- 图像仍为 `single_fixed_position`：T=1/T=2048/T=4096 分别约 1.45/3.66/5.88 MiB；逐位置常驻集合将达到多 GiB。因此 `persistent_long_context_deployment_ready=false`，多轮对话需要动态长度/掩码硬件语义或有限 bucket 变体。

### 2 token/s 预算、状态初始化与裸机 Runner

- 参考 CModel 的严格片段预算：4K 为 367,525 条、129,471,829 cycle（0.772 token/s），2K 为 228,517 条、114,389,077 cycle（0.874 token/s）。其 DMA 是理想 8 B/cycle，未包含 SoC DDR 仲裁；瓶颈是 ordered DMA/Matrix/Complex 串接，不是单纯削减 Matrix MAC。
- 原生压缩权重和 640 MB/s DDR 假设下，纯传输下界加尾部为 41,146,493 cycle/token（2.430 token/s）是设计推算，不是实测。后续必须让 DMA、Matrix、Complex 对 K tile、权重 block 和 partial FIFO 重叠。
- 十个 ShortConv history 共 122,880 byte 由独立 NPU state-init image 在 session 首 token 前清零，不使用 CPU `memset`/Host-L1 bulk copy。真实 image 为 **10 条 cmd128、160 byte**，SHA-256 `6d982bef5c969b1111e53d939e0925b3ba357d34411a922dd34e744d293e9eb4`；CModel 预填 sentinel 后验证目标 122,880 byte 全零、其余 925,696 byte 不变，耗时 30,780 cycle。
- `lfm2_soc_decode_runner.py` 与 `soc/sw/apps/lfm2_decode` 生成 fixed-position RV64 裸机 runner。真实 T=17 package 使用 91,710 cmd、1,467,360-byte command、134,217,728-byte embedding、265,502,720-byte weight、245,760-byte KV/RoPE、1,445,911-byte tokenizer 和上述 state-init；`gcc_open` `rv64im_zicsr -O3` 构建成功。runner 强制 `maximum_new_tokens=1`，仅做一次 state-init 和每 token 一写一读 L1 标量，尚不是多轮聊天或 RTL SoC E2E 通过。
- LFM 静态裸机 target 进一步从链接集合排除了通用 `npu_tvm_runtime.c`、CPU panel/INT4 packing 和 SoC CPU-copy DMA helper，只保留 NPU command/device/memory/runtime driver 与编译器生成的 runner。对真实 T=17 以 `gcc_open` `rv64im_zicsr -O3` 重新全量构建后，ITCM image 仍为 9,440 byte、SHA-256 仍为 `ffa46c32a359125c5b6934acda227460cc32ba100858b7141b5482f37fb05c18`，说明该清理没有改变可达 bare-metal 指令；模型数据路径仍只含 NPU state-init、4-byte token 写入和 4-byte Argmax 读回。

### 单文件连续 DDR 镜像

- 初始六个 artifact 是编译器的生成、校验和增量重导出边界，并非六块物理 DDR；`lfm2.decode_t17.soc_ddr_layout.json` 已给出唯一的 M_AXI aperture 和每个 artifact 的固定物理地址。`soc/tools/lfm2_static_decode_ddr_image.py` 现在将该布局流式打成一个文件，镜像偏移严格为 `physical_address - m_axi.base`，不重写 cmd128、地址根或 16 MiB AREF 对齐。
- 打包文件用 sparse filesystem hole 表示所有对齐空洞以及初始为零的 `work/output`；逻辑上它仍是一段从 base 到 limit（含）的连续 DDR。打包/校验以 1 MiB 有界块读写，不会把完整模型镜像载入主机内存。manifest 记录单文件名、物理 base/limit、logical byte 数、六个段的物理地址/镜像偏移/byte/SHA-256，以及命名零区和其他零洞，供后续 DPI 一次 `mmap` 消费。
- 对真实 T=17 产物已生成 `lfm2.decode_t17.ddr.bin` 和 manifest：逻辑跨度为 **471,208,129 byte（449.379 MiB）**，六个不可变 payload 合计 **402,879,639 byte**；当前文件系统实际分配 **402,886,656 byte（384.223 MiB）**，其余 **68,328,490 byte** 经完整流式检查均为零。回读校验验证了全部六段 SHA-256 与所有零区；镜像是 `.work` 部署产物，不提交仓库。

```sh
python3 soc/tools/lfm2_static_decode_ddr_image.py pack \
  --layout .work/lfm2_static_decode_t17_20260909/lfm2.decode_t17.soc_ddr_layout.json \
  --image .work/lfm2_static_decode_t17_20260909/lfm2.decode_t17.ddr.bin \
  --manifest .work/lfm2_static_decode_t17_20260909/lfm2.decode_t17.ddr.manifest.json
python3 soc/tools/lfm2_static_decode_ddr_image.py verify \
  --manifest .work/lfm2_static_decode_t17_20260909/lfm2.decode_t17.ddr.manifest.json
```

### T=17 裸机 SoC 有界静态 decode smoke

- `soc/sim/verilator/tb_npu_rv64_soc_lfm2_static.{sv,cpp}` 新增了固定位置 LFM2 裸机集成入口。ITCM/DTCM 文件通过 Verilator `-GITCM_INIT_FILE` 与 `-GDTCM_INIT_FILE` 注入，默认指向已验证的 `soc_app_build_verify`，不依赖 `soc/sw/apps/lfm2_decode/build` 的固定目录。
- `lfm2_static_decode_ddr_map.py` 优先读取单文件 `.ddr.manifest.json`：从 manifest 取得 image 的物理 base、**含 limit** 的逻辑跨度和 image 文件，并与 compiler layout 逐项比对。六个真实 artifact 的物理地址、byte 数和 `image_offset = physical - base` 必须一致；随后 DPI 对单一 image 做一次只读 `mmap`，不把 449 MiB 镜像复制进主机内存。manifest 缺失时，原有的分段 artifact mmap 仍可用。
- 对真实 T=17 `lfm2.decode_t17.ddr.bin` 执行 `make -C soc sim-lfm2-static-smoke` 已通过：在 **980,638 SoC cycle** 看见 UART `SOC_LFM2_STATIC_DECODE_START`、state-init 的 **10/10** program completion 和 DMA completion，并已接受 token program 的第一条指令。该 program 的静态总数为 **91,710** 条。
- harness 对每个实际 DDR DPI 读写字节检查其是否位于 package/声明的零区；本次停止点前记录 **66 次 DDR read、0 次 DDR write、0 个未映射 read/write byte**。APB 事务是 CPU/NPU 寄存器控制面，不由 DDR image 承载；这里的覆盖结论仅针对已发生的 DDR AXI 访存。
- 同一 smoke 以 `LFM2_STATIC_DDR_MANIFEST=` 强制回退为分段 mmap 后也通过。该门禁刻意在 state-init 完成且第一条 decode descriptor 被接受后结束，**不**代表 91,710 条全部完成、没有生成 Argmax/token，也不能声明完整 RTL SoC 推理已通过。

### 完整 CModel 执行门禁

- `lfm2_static_decode_cmodel_runner.c` 将 embedding、weight、KV 映射到可重定位 GADDR，逐 task submit/run/query/ack，并在 `SET_WEIGHT_WINDOW`/`SET_KV_WINDOW` 前后建立提交边界，避免 inline address 绑定旧 root。轻量门禁覆盖 1,028 条命令和 command ID `0..1023→0` 回绕。
- 首个真实全图 CModel run 使用真实 GGUF、calibration、QNorm-patched 265 MiB weight、134 MiB Q6 embedding、context=32 零 KV 与 position=16，实际完成 **91,710/91,710** 条指令，`accepted == task_success == 91,710`、`task_failed == 0`、模型 idle，Argmax token 为 **1463**。最终报告为 2,886 batches、15 个 weight windows、0 个 KV window、15 次隔离窗口提交。
- 该 run 为 **99,440,212 cycle**，按 100 MHz 换算 **0.99440212 s/token、1.005629 token/s**。它证明静态命令、GADDR window、Q4/Q6、state、标量 handoff 的参考 CModel 功能闭环，但未达到 2 token/s，也不代表已有真实聊天前缀的数值质量或 RTL SoC 完整对话。
- 完整 decode 的性能 telemetry 为 core **99,440,212** cycle、DMA active **95,507,120** cycle、DMA/compute overlap **0**、Matrix MAC **80,128** cycle、Complex **3,762,246** cycle、Vector **70,656** cycle，L1/hazard stall 均为 0。该计数证明当前瓶颈是 ordered DMA 串行化，后续应建立 DMA、Matrix 和 Complex 重叠；它不构成面积或时序结论。

### LM Head 事件分组 DMA/计算流水

- `build_native_linear_kernel_document()` 增加编译器分配的双 bank weight/partial/scale workspace 和依赖图 lowering。一个 Q6 LM Head segment 的 weight DMA、scale DMA、`DIRECT_GEMM`、两条 `FP32_REDUCE_MAC` 通过 Event 精确连接；同一 bank 的下一次 DMA 仅等待两个 segment 之前的最终 reduce。不同 N segment 写入 `logits + n_start * 4` 的不重叠 64-byte 区间，段内两个 reduce 保持链式依赖。
- 词表共有 4,096 segments，不能一次占用超过 255 个 cmd128 Event。静态图采用 **50 segment/event group**：最多 248 个 Event ID（0..247），每组末尾为本组已使用 ID 插入 `EVENT_REARM`；静态 Program Sequencer 在 rearm 前排空旧任务与 ACK，下一组才解析新的 generation。真实 T=17 图形成 85 组、20,310 条 rearm；生成器在组闭合时断言所有 `depends_on` 均指向本组 producer，不允许跨组等待。L1 pipeline 使用释放后的 `0x70000..0x7c000`，不与 logits `0xc0000..0x100000`、ShortConv state `0x80000..0x9e000` 或 tail scratch 冲突。
- CModel 静态 runner 现在将 `EVENT_REARM` 与 weight/KV window control 一样作为独立 submit/run/query/ACK 边界，避免后续 cmd128 在 rearm 执行前绑定旧 generation。1,025 条 NOP 的 command-ID 回绕门禁额外覆盖 `EVENT_SIGNAL → waiter → EVENT_REARM → 同 ID 新 generation signal → waiter`；这条回归通过。

| 同一 T=17 package（input token=1） | Ordered 基线 | 50-segment Event group |
| --- | ---: | ---: |
| cmd128 | 91,710 | 112,020（含 20,310 rearm） |
| CModel cycle | 99,440,212 | 98,405,863 |
| DMA read / DMA active | 263,733,504 B / 95,507,120 cycle | 相同 |
| DMA/compute overlap | 0 | 1,074,969 cycle |
| Argmax token | 535 | 535 |

- 两次 run 的 65,536 个 FP32 logits（262,144 byte）逐字节相同，SHA-256 为 `5949d9ccf7395d82daed64e1f440de81a02b6baedb6dea1ac163a8854e12f181`。该调度在 CModel 计数口径中减少 **1,034,349 cycle（1.0402%）**，说明 Event/双缓冲语义正确，但 DMA active 和传输字节完全没有下降；它不能单独达到 2 token/s。CModel 周期不是 RTL cycle-exact 或 SoC DDR 性能结论，真实 64-bit/64-beat DMA 吞吐、AXI 仲裁和 Program Sequencer 实现仍需单独 RTL/SoC 测量。下一优先级是对 93 个 native linear 的 panel 连续化、DMA 合并和跨层流水，而非继续扩大尾部 Event 图。

### 有界多 position 静态程序包

- `compiler/tvm_backend/lfm2_static_position_package.py` 新增独立的部署编排器。它消费每个 position 已导出的 `lfm2_static_decode_token_cmd128` artifact，不重新 lowering 模型；逐项验证 `position`、`valid_tokens=position+1`、16-byte cmd128 长度、SHA-256、公共 ShortConv state-init、4-byte 输入/4-byte 输出标量 ABI，以及 embedding/weight/KV/tokenizer 的共享数据合同。position 必须覆盖一个连续有界范围，缺项、重复项或数据平面不一致均拒绝。
- 每个 position 的 cmd128 以流式 1 MiB I/O 写入单独的连续 command bank，生成 manifest 和 C 选择器。embedding、weight、KV/RoPE、tokenizer 和 state-init 保持原 `soc_ddr_layout` 物理地址、16 MiB AREF 对齐和原单文件 DDR image，不复制到每个 position。选择器要求在普通 SoC runner 初始化**之前**扩展 M_AXI limit；runner 完成一次 state-init 后，单 token 仅按 position 选择 `PROGRAM_ADDR/COUNT` 并执行既有 4-byte 写入和 4-byte 读取。
- 以当前 T=17 static dispatch lowering 对 position **0..31** 做完整 profile：共 **3,569,280 条 cmd128、57,108,480 byte（54.463 MiB）** command bank；单 position 为 **110,952..112,116 条、1,775,232..1,793,856 byte**。共享 immutable payload 为 **401,412,279 byte（382.817 MiB）**，所以增长只来自 command bank；若 bank 接在现有 aperture 后，15-byte 对齐空洞后新的逻辑 M_AXI span 为 **528,316,625 byte（503.842 MiB）**，其中 immutable payload（共享数据加 command bank）为 **458,520,759 byte（437.279 MiB）**。
- 已用仓库中现有的 position=16 实际 artifact 做 package sanity：其旧导出镜像为 **91,710 cmd、1,467,360 byte**，生成 bank 的物理地址为 `0x101c1610d0`、扩展 limit 为 `0x101c2c74b0`；真实生成的 selector 以现有 SoC runner header 和 `-Wall -Wextra -Werror -Wpedantic` 编译通过，Python focused test 还覆盖 command-bank 回读、空 position 拒绝、源 SHA 以及缺失 legacy tokenizer SHA 时的派生校验。
- 上述 0..31 profile 来自当前 lowering 的命令图统计；完整 bank 必须在所有对应 cmd128 image 重新导出后再由 package 工具按 image SHA 打包，不能把旧 position=16 image 与该 profile 混用。本实现只完成有限 position 的 artifact 选择/内存编排，**没有**实现动态有效长度、动态 causal mask、任意长上下文或已经数值验证的连续多 token 对话。

### 有界 position package 的裸机选择器接入

- `soc/sw/apps/lfm2_decode` 现在可选接收 `LFM2_STATIC_POSITION_PACKAGE` 和 `LFM2_STATIC_POSITION_DISPATCH_DIR`。两者同时给出时，Makefile 才链接由 `lfm2_static_position_package.py` 生成的 selector；默认变量为空，原有单 position T=17 编译和 smoke 入口不变。app 在 `lfm2_350m_decode_soc_init()` **之前**调用 `lfm2_350m_static_position_extend_config()`，随后仍由普通 runner 配置 GADDR 并仅执行一次 NPU ShortConv state-init。
- 流式回调从 position 0 开始，每次成功后才递增并选择下一份固定 cmd128 program；底层 layout 仍保持 `maximum_new_tokens=1` 的 fixed-position runner 合同，外层仅以完整连续 package 的 variant 数限定本次流。每个 token 的 CPU 数据面仍只有 4-byte L1 input 与 4-byte Argmax output，不新增 CPU 大张量搬运、panel packing、向量计算或浮点运算。
- 新增 `soc/tools/lfm2_static_position_app_contract.py`，构建期同时核对 manifest 的连续 `0..N` variant 表、cmd128 command-bank 偏移/物理地址、M_AXI extension、共享 layout、selector 程序表、L1 标量地址与 runner header。它明确拒绝 profile-only JSON、selector/manifest 不匹配、非零起始位置和底层 `maximum_new_tokens != 1`；非零 position 需要另一套 persistent L1/KV restore 合同，不能借由当前 zero-once state-init 伪装成连续会话。
- focused test 构造了真实生成器输出的 `0..1` 合成完整 package，并覆盖 selector 篡改拒绝；`gcc_open` `rv64im_zicsr -O3 -Werror` 已以该 package 完成可选路径的裸机链接。默认真实 T=17 路径也重新全量构建，ITCM 仍为 9,440 byte、SHA-256 `ffa46c32a359125c5b6934acda227460cc32ba100858b7141b5482f37fb05c18`，确认默认 smoke 二进制未变化。合成 package 只验证接口与编译，当前并不存在已导出、已映射、已数值验证的真实 `0..N` LFM command bank，故不能据此宣称多 token/聊天 SoC 通过。


### DDR→L1 64-beat fast DMA

- DDR→L1 的 fast COPY 描述符 `burst_beats_minus1` 合法范围扩展为 `0..63`，即单个 AXI 读 burst 最多 **64 beat / 512 byte**；`64` 被明确拒绝为 `BAD_DESC`，不会静默截断。Datapath、controller、engine 连接和 system-to-L1 两项计数器统一使用 7 bit，64 beat 映射为 `ARLEN=63`。
- 快路径仍只发起一个外部读事务；既有单 outstanding MIF 状态机和 stream 的两项 FIFO 背压结构没有改成多 outstanding。Datapath 仍以源地址剩余 page beat 限制切分，4 KiB 边界不跨越；`0x0f00` 起的 512 byte 在 RTL 回归中精确分成 `0x0f00/ARLEN=31` 和 `0x1000/ARLEN=31` 两笔。
- `make -C rtl/engines dma` 覆盖直接描述符的 8 KiB DDR→L1 COPY：显式强制旧合同 `h44=15` 得到 64 笔 `ARLEN=15`、`4,199` cycle；候选 `h44=63` 得到 16 笔 `ARLEN=63`、`3,383` cycle，减少 **816 cycle（19.43%）**，两次均逐 byte 校验 L1 数据。该 bench 使用首 beat 12 cycle、相邻 beat 2 cycle 的确定性读延迟，且 L1 为简单单元模型，因此是协议/相对周期证据，不是 SoC 吞吐测量。
- 新增独立 64-beat stream 错误回归，在第 17 个 R beat 注入 `SLVERR` 并人为制造 L1 写背压；断言错误后仍接收并 drain 全部 64 个 R beat，只写入其余 63 beat，故障地址为 `0x1088`，然后报告失败。`make -C rtl engine-test` 与 DMA 顶层 Verilator lint 同时通过。
- 上述回归直接驱动 DMA 描述符。随后 frontend 将普通 inline `DMA_COPY_1D/COPY_ND` 的 `h44` 默认值从 `7` 统一为 `63`；CModel 的 inline decoder、DMA、MIF cycle model 和 AXI memory target 同步采用最大 64 beat 合同。`tb_inline_scheduler_smoke` 直接断言展开后的 `h44=63`，CModel 全套 43 项和该 RTL smoke 均通过。本项未执行综合，未作 LUT 或时序结论。

## 当前功能边界

已完成的是固定 position 的整 token CModel 执行和可编译的裸机标量 ABI。待完成的是动态 context/causal-mask 语义、连续多 token token image、真实 KV 前缀数值验证、RTL SoC 全图执行，以及 DMA/Matrix/Complex 重叠达到 2 token/s 的实测闭环。

### CModel burst-aware DMA 时序校正

- 此前 `npu_core.c` 的 `npu_dma_timing()` 只按 DMA 的总 source/destination byte 数加入一次 DDR latency，没有读取 `desc->burst_beats`，因此不能区分 16 与 64 beat，也不会在 4 KiB 页面边界增加新的事务开销。现改为仅对满足 RTL fast-path 前提的对齐、同 dtype、rank-1 `DDR→L1 COPY` 计算 burst：每个 burst 计一次地址接受、配置的首响应 latency 和数据 beat，且按 4 KiB 边界切分；其他外部访问按串行单拍保守估算，当前没有 L1→DDR write-burst fast path。
- 针对性 CModel 回归固定 `ddr_read_latency=5`、1024-byte INT8 `COPY_1D`：64-beat 对齐传输为 **401 cycle**，16-beat 为 **437 cycle**；起址 `0x0ff0` 的 64-beat 传输被 4 KiB 边界切为三笔，为 **407 cycle**。这同时验证 burst 数量、地址/首拍开销与页面切分；完整 `make -C cmodel test` 的 **43 项**均通过。
- 对同一 T=17、112,020-command Event-group package（input token=1）重新执行完整 CModel，仍得到 token **535**、`accepted == task_success == 112020`、零失败；新模型为 **111,054,387 cycle**、DMA active **108,155,644 cycle**，100 MHz 的该保守估算为 **0.900460 token/s**。历史 aggregate 模型为 98,405,863 cycle，差额 **12,648,524 cycle（12.853%）**是原模型漏计多 burst 地址/首拍开销后的校正，**不是硬件性能回退**。
- 该 scheduler timing 有意不模拟 MIF outstanding、AXI 仲裁、L1 FIFO backpressure 或 DMA/写回的逐拍重叠，不能视作 RTL cycle-exact。RTL 直接 DMA bench 的 16→64 beat **19.43%**相对改善使用首 beat 12 cycle、相邻 beat 2 cycle 的专用 memory model；它不能与本 CModel 绝对周期或 SoC 吞吐直接换算。完整重跑日志位于 `.work/logs/lfm2_static_decode_cmodel_burst_timing_20260909.log`。

### CModel DMA descriptor 级归因

- `npu_perf_t` 新增 submission-time DMA transaction 分类账本，并在每条已接受的 DMA descriptor 上记录 fast stream、scalar DDR read/write、L1 source/destination、逐元素和固定开销。它只复用既有 `npu_dma_timing()` 的参考公式，不改变 task 排队、功能结果或 scheduler 的 `dma_active` wall-time 计数；`npu_engine_data_cycle` 的 delta/merge 也同步携带这些字段，保证 cycle-model 观察不会丢失分类。
- 定向 CModel 回归使用 1,024-byte 对齐 DDR→L1 copy（`ddr_read_latency=5`），确认两个 64-beat transaction、1,024 stream byte、140 stream cycle、130 L1 destination cycle、128 element cycle 和 3 fixed cycle；随后加入一个 unaligned signed-extend copy，确认 8 byte/56 cycle 走 scalar read，且各累计字段严格增加。`make -C cmodel test` 的 **43 项**通过。
- 相同 T17 pipeline 完整重跑仍输出 token **535**、112,020/112,020 task success、111,054,387 cycle。外部 DMA read 的 **263,729,920 / 263,733,504 byte（99.998641%）** 已走对齐 64-beat stream，计 **515,290** transactions、**46,363,780** reference cycle，即 **5.688275 byte/cycle**；scalar read/write 仅为 3,584/6,144 byte。当前 aggregate `dma_active=108,155,644` 还含 L1 destination **33,264,755** cycle 和 element **28,082,747** cycle等串行参考项，故 `total-read-bytes / dma_active` 不是实测 DDR bus bandwidth。
- 该归因表明连续 DDR image、主权重重排和 64-beat lowering 已在 CModel fast path 生效；后续应以 RTL MIF 的 beat、outstanding、L1 port 和 DMA/compute overlap 计数验证可重叠性，不能仅继续压缩 artifact 文件数量。完整原始输出位于 `.work/logs/lfm2_static_decode_t17_dma_profile_20260909.log`，其结论不替代 RTL SoC token 或板级吞吐验证。

### Direct INT8 紧凑 C 续算的 panel 死锁修复

- 完整 T=17 RTL SoC 长跑在越过 Cached-A 流控故障后，于约 27,000,000 cycle 停在 decode completed=`9666`；profile 对应的首个未完成候选为 layer 2 attention 的 `DIRECT_GEMM`，`M=1,N=16,K=1`、INT8×INT8、`compact_a=1`、`compact_c=1`、`accumulate_c=1`。这不是合法的大计算量等待：该形状只应发射一个 1×16 PE step；当时尚未生成 UART token。
- controller 原先在 `ST_TILE_SETUP` 对紧凑 C 的累加续算同时接受 scalar-L1 的旧 C 读取和首个 operand panel 请求。后者的 response 到达 `ST_ACCUM_LOAD` 时没有消费路径，因而可永久占住 panel channel，随后 `ST_PANEL_PRIME` 无法发出真正的首个 A/B panel。现在仅在**非** `accumulate_c` 的 tile setup 发首个 operand panel；续算在八个 C word 装载完成后，由既有 `ST_PANEL_PRIME` 发起，保持数据顺序、C 累加和后续满速 panel 预取不变。
- `make -C rtl/engines matrix-direct-array DIRECT_ARRAY_PLUSARGS='+only_int8_m1_k1'` 对精确 INT8 `M=1,N=16,K=1`、紧凑 A/C、非零 C seed 的场景通过：34 cycle、1 个 PE step，逐列 INT32 C 结果与 seed 加乘积一致。`make -C rtl direct-l1-test` 现同时在真实多 bank `npu_l1buf` 上运行同形状子回归：八个 scalar C read 完成后才接受唯一 operand panel，71 command cycle、1 个 PE step，十六个不同 C seed 输出均正确；原 K=511 cached-A 的 32/32 连续 issue 也保持通过。完整 `matrix-direct-array` 和 `make -C rtl/engines matrix-cache-credit` 同样通过。
- 上述结果只证明该 RTL 控制死锁已由最小场景复现并修正；完整 SoC 必须从新的 binary 重跑并越过 command 9666，随后才可判断是否存在后续阻塞或是否输出 token。

### K=1 修复后的整 token 长跑与 SiLU 基线

- 启用同一 MIF 遥测的新 full-token SoC binary 已在 **27,000,000 cycle** 到达 decode completed=`9857`，明确越过旧版永久停在 `9666` 的位置。40,000,000-cycle 有界运行最终为 accepted=`14929`、submitted=`14919`、completed=`14911`、DMA done=`6697`、DDR reads=`4,729,586`，且未映射 DDR 读写均为零；末段仍从 39M 的 completed=`14444` 增长至 `14911`，没有第二个永久冻结。
- 该长跑尚未完成 91,710 条静态 decode program，UART 只有 START、没有 token 或 PASS，故退出码 `2` 只是**有界 timeout**，不能称为整 token 通过。最终 MIF 样本为 AR=`88421`、R beat=`4,729,541`、AR stall=`0`、R backpressure=`0`、MIF active=`9,990,759`、closed inter-request idle=`29,680,210`；当前链路仍是单 outstanding，不能据此直接换算板级带宽。
- 为区分非 MIF 的长停顿，新建 Complex 真实行宽基线：`make -C rtl/engines complex` 在 INT8、256 元素、量化 SiLU（五值重复输入、标准 64-byte QACT 参数 ABI）上通过 progress=`256` 和五个 golden 输出 `-73,-95,-64,127,127`，从 task accept 到 completion 为 **122,136 cycle**，约 **477.1 cycle/element**。这解释了整层中多个 256-wide SiLU 任务可造成百万级非 MIF 停顿；它是当前串行 `npu_complex_math_seq` 的 RTL 基线，不是 DDR 性能。
- 后续 Complex 优化必须保持上述量化 golden 与 256-progress，目标是把元素级浮点子步骤改为可连续 issue 的流水，而不是以减少 SiLU、改变量化参数或跳过结果写回来缩短长跑。完整长跑原始输出位于 `.work/logs/lfm2_static_full_t17_k1_mif_20260909_1146.log`，Complex 基线位于 `.work/logs/complex_qact_silu_256_20260909.log`。

### Cached-A 流控与完整 SoC token 路径

- `NPU_SOC_LFM2_FULL_TOKEN=1` 将 T=17 裸机 SoC harness 从原有的“state-init 完成且首条 decode 被接受”有界 smoke 扩展为等待 **91,710** 条 token program 全部完成及 UART `SOC_LFM2_STATIC_DECODE_PASS tokens=1`。进度行同时记录 accepted、submitted/completed、DMA、DDR 读写、未映射访问、PC 和 host wall time；默认 smoke 行为不变。
- 首次真实 full-mode 尝试在 `.work/logs/lfm2_static_full_mode_probe_20260909_105410.log` 的 **1,437,424 SoC cycle** 触发 `Direct A-cache read exceeded the two-entry array FIFO`，当时 accepted=22、当前 decode submitted=12/completed=4、DMA done=14、DDR reads=344、unmapped=0，尚未输出 token。该结果是实际 RTL 功能阻塞，不能当作慢速仿真或已完成 token。
- 根因是 M=1 cached-A 的 B-only panel 请求只按 `request_group - compute_group` 估计预取距离；同步 A-cache 返回可在 PE 尚未 pop A root 时抵达，估算没有覆盖 FIFO 的真实占用。现将 admission 改为 datapath-owned reservation：两项 array A FIFO 加一个 **64-bit** synchronous-cache response staging slot，容量严格为三项；只有尚有 reservation 或同拍真实 A pop 时才接收 B-only/A-cache 对。该 staging slot按 FIFO 头优先转送，能在同拍将新的同步返回替换进去，保持 A/B 的命令顺序配对。
- 新增 `make -C rtl/engines matrix-cache-credit`：停止计算填满三项后拒绝第四读；满容量下同拍 A pop 与新读可替换；四组不同 A/B 值按顺序得到每 PE 累加 **129**，连续四个 PE step 无气泡。`make -C rtl direct-l1-test` 随后以真实 `npu_l1buf` 恢复 K=511 的 **32/32** 连续 issue window（command 117 cycle、A reads=32、B-only=32）。完整 T=17 SoC token 重跑仍是后续门禁，以上单元/L1 结果不等同于 token 已生成。

- 修复后的完整 SoC binary 以 3,000,000-cycle bounded probe 复查：`accepted=861`、decode submitted/completed=`851/843`、DMA done=`411`、DDR reads=`249,486`、unmapped=`0`，仅输出 UART START，且未再触发原 A-cache FIFO 检查。这证明此前阻塞点已越过，但不等同于完整 91,710 条 program、Argmax 或 token 已完成；长跑必须保留独立退出码和 progress 日志后才可作为端到端证据。

### MIF 读通路与仲裁旁路遥测

- `npu_axi_mif_master` 和 `npu_mif_arbiter` 在 `NPU_MIF_TELEMETRY` 编译开关下新增**仿真专用**计数器，没有新增生产 RTL 端口；未定义该宏时相关寄存器和逻辑完全不参与综合。LFM SoC Verilator harness 以层级引用导出计数，故不改变 MIF 请求、AXI 握手、仲裁优先级或功能时序。
- 每条 LFM smoke/full progress、PASS、FAIL 和 timeout 行现在包含：已接受 `AR`、已接受 `R` beat、`ARVALID&&!ARREADY`、AR 后至首个 R 的完整等待拍、后续 R beat 间 `RVALID=0` 空洞、R FIFO 背压、MIF active cycle，以及只在“前一事务完成→下一请求被接受”闭合时累计的 inter-request idle。后者不计复位前/最终尾部 idle。
- 仲裁侧分别记录 DMA（client0）与 static program sequencer（client1）的请求数、owner active cycle 和“valid 但前一事务仍 active”的等待 cycle；`mif_outstanding` 是当前单 outstanding 状态，`mif_owner_program` 仅在 outstanding 时表示当前 owner。因而 `busy=1 && mif_outstanding=0` 可以直接识别为非 MIF 当前事务，再结合 submitted/completed 判断为计算、L1/事件或调度等待；若 outstanding=1，则用 owner、AR/R、首拍/拍间等待和 client wait 定位外部读或仲裁压力。
- 回归 `make -C rtl mif-arbiter-test memory-test` 通过：已知 MIF trace 精确得到 **5 AR、8 R beat、0 AR stall、0 首拍等待、0 R gap、0 R FIFO backpressure**；仲裁 trace 得到 client0/client1 request=`2/1`、两类 owner 均有占用且 client1 wait 非零。真实 T=17 有界 SoC smoke 以独立 Verilator object 目录通过（980,638 cycle、DDR read=66、未映射访问=0）；state-init/首条 decode 前样本为 **11 AR、22 R beat、55 首拍等待、11 R gap、0 AR/R FIFO backpressure、110 MIF active cycle、740,029 已闭合 inter-request idle cycle**，且这 11 笔均由 program owner 发起、DMA owner 为零。该样本只覆盖 state-init 与首条 descriptor，不能外推为完整 token 的 DDR 吞吐；完整 full run 必须使用同一字段的长期增量。

### 生成 C glue 的设备侧动态搬运

- 通用 `tvm_generated_npu_runner.py` 的 persistent `init/run_token/deinit` 入口新增可选 `resolve_physical_address` 平台回调。回调只能为整段连续、NPU M_AXI 可见的 CPU 缓冲区返回物理地址；生成入口据此临时配置输入/输出 GADDR root，发射一个保留 command ID 的 `DMA_COPY_1D`，等待并 ACK 后恢复模型原有 root，再继续静态 program 或 host-submit 路径。它覆盖每 token 的动态输入写入和输出取回，不改变模型 cmd128 image、权重 root 或 session 生命周期。
- arena 初始化优先由同一生成入口发射 `DMA_FILL` 清零。默认只对不小于 256 byte 的范围建立临时映射，避免标量传输的配置开销；编译时可通过 `NPU_GENERATED_DEVICE_DMA_MIN_BYTES` 调整。物理地址回调缺失、地址不连续/超范围、输入输出物理范围重叠、无可保留 command ID 或小于阈值时，严格回退已有 `copy_memory`/`fill_memory` glue；设备或 Driver 错误不会伪装成 fallback。
- cache 语义按数据所有者处理：CPU 生产的外部输入和直接 panel restore 结果先 clean，NPU 生产的输出源先 invalidate，NPU 写入的目标在完成后 invalidate；每次临时 copy/fill 均恢复原 GADDR 根后再进入模型计算。常量 image、static command image、非 Direct panel pack/unpack 仍使用现有 CPU glue，因为其 C rodata 或布局尚无可证明的外部物理连续映射。
- 回归：`python3 -m unittest compiler.tests.test_tvm_static_aot.TvmStaticAotTests`（12 项）和 `python3 -m unittest compiler.tests.test_tvm_aot_cmodel_e2e.TvmAotCModelEndToEndTests.test_external_resident_weights_run_without_init_copy` 通过。CModel persistent mixed runner 将输入/输出放进可解析的 NPU-visible test memory，强制 1-byte 阈值后两轮 token 的 CPU copy 计数保持 init 值、arena CPU fill 计数为零；关闭回调后的第三轮仍数值正确，且明确增加输入与输出两次 CPU copy。这是生成 C/Driver/CModel 功能证据，不是 SoC 性能或 RTL 时序结论。

### LFM 静态 runner 的可选 Program IRQ 完成等待接口

- `lfm2_soc_decode_runner.py` 生成的 config/session ABI 新增 `wait_mode`、`interrupt_context` 和 `wait_for_interrupt`。默认零值 `LFM2_350M_DECODE_SOC_WAIT_POLL` 保留原来的 `npu_drv_program_wait(driver, poll_limit, ...)` 有界 MMIO 轮询；调用方只在 `LFM2_350M_DECODE_SOC_WAIT_INTERRUPT` 下提供回调。该回调接收固定的 `NPU_DRV_PROGRAM_COMPLETION_ID`，用于等待平台已经观察到的 NPU Program 完成中断或报告平台失败。
- IRQ 模式在 runner 初始化时清除并使能 NPU IRQ；每次 program launch 后先做一次单拍状态检查，避免 launch 与 sleep 间漏掉完成，再调用平台回调。每次唤醒都由 runner ACK NPU IRQ 并重新读取 `PROGRAM_STATUS`，因此错误、陈旧或无关 IRQ 不会直接当作 program 成功；状态检查/唤醒尝试次数受原 `poll_limit` 限制。退出和初始化失败路径均关闭已使能 IRQ。该接口尚未修改 SoC PLIC、trap/WFI 或应用启动代码，当前仍需要调用方在后续集成中提供实际等待回调。
- 此修改不改变 cmd128、program address/count、DDR package layout、GADDR 或每 token 的 4-byte L1 输入/4-byte Argmax 输出。`python3 compiler/tests/test_lfm2_soc_decode_runner.py` 的 8 项回归通过：默认模式执行 state-init 与 token program 时零次 IRQ 寄存器写、仍保持相同 program address/count；模拟 IRQ 模式实际经 callback 唤醒一次，验证 enable/ACK/disable 生命周期以及相同 token program launch。测试还逐字段比较生成 manifest 的 DDR layout 与 parser 结果，防止等待方式意外重排部署地址。

### 静态 INT8 SiLU QLT1 缓存路径

- Complex 的通用 `QAT1` 量化激活记录保持原有 FP 微码语义。新增同为 64 byte 参数格式的 `QLT1` magic，仅接受 `SiLU + INT8→INT8 + RNE + saturate` 的静态参数记录；它不改变现有描述符、L1 地址或普通动态量化 ABI。
- 对新的参数组，controller 先用**同一套既有 RTL FP 微码**枚举原始有符号 INT8 `-128..127`，写入 256×8 bit 分布式 LUT，并以参数记录前七个 word 作为 cache key。随后同 key 的 SiLU 分片将 L1 读出的 raw INT8 编码直接查表再走既有单元素写回，因此不会依赖 Python/libm 的 sigmoid 近似，也不会影响 `QAT1` 回退路径。
- `make -C rtl/engines complex` 以 256 个原始 byte 编码分别运行旧 `QAT1`、`QLT1` 首次构表和 `QLT1` cache hit；两次 QLT1 输出均逐字节等于旧路径。该 bench 的旧路径为 **122,671 cycle**，首次构表并完成同一分片为 **122,927 cycle**，同参数第二个 256 元素分片为 **1,604 cycle**（约 76.5 倍相对缩短）。这只是 Complex/L1 单元级周期证据。
- 已由同一份 T=17 已校准计划重建 QLT1 候选权重镜像：16/16 层 SiLU 参数记录均为 QLT1，命令 ABI、静态地址及 112,020 条 Event-group 命令图不变。完整 CModel 运行仍得到 token **535**、112,020/112,020 task success 和 **111,054,387** 参考 cycle；CModel 尚未建模 controller 内部 cache 的 hit 时延，所以该数值仅证明参数和命令功能闭环，不能用于衡量 QLT1 的加速幅度。
- 为隔离 RTL SoC 对照，还生成了保持旧有 **91,710** 条有序命令图、仅替换静态 QLT1 权重参数的候选包。六个开发 artifact 已流式打包为唯一的 `lfm2.decode_t17.ddr.bin`，逻辑跨度 **471,208,129 byte**，回读校验通过全部段 SHA-256 和 **68,328,490 byte** 的零洞；SoC map 只含一个 `package` segment，DPI 对该单一镜像 mmap。当前 RTL 冒烟在 **980,982 SoC cycle** 完成 10/10 state-init DMA/program，并接受第一条 decode 指令，DDR 未映射读写均为零。完整 91,710 条 RTL token 运行仍在单独进行，不能据此宣称 token/s。
- 受控 RTL SoC A/B 使用**同一**当前 Verilator 二进制、同一 cmd128 SHA-256 `efb11a58…acabcc215` 和同一 9,000,000-cycle 上限，只将单文件 DDR package 的 16 个 SiLU 参数从 QAT1 换为 QLT1。ordered 程序中 layer 0 的 SiLU 为 ordinal `2343..2360`：QLT1 在 7,000,000 cycle 时已完成 2,686 条 token 指令，覆盖整组；QAT1 在 8,000,000 cycle 时仅完成 2,356 条，仍未越过该组，到 9,000,000 cycle 才到 2,648 条。固定 9,000,000 cycle 时 QLT1 已完成 **3,709** 条、QAT1 为 **2,648** 条，二者均无 DDR 未映射访问或异常。这证明缓存路径在真实 SoC 时序模型中至少消除了 layer 0 SiLU 组超过 1,000,000 cycle 的阻塞；该有界 A/B 尚未执行完整 token，不能由此换算整体 token/s。

### LFM SoC 阵列供给遥测

- `tb_npu_rv64_soc_lfm2_static` 仅为 Verilator harness 导出了已有 Matrix/Vector context 的 PE issue、wait、conflict 和 idle 计数，不改 NPU 可综合逻辑。`make -C soc sim-lfm2-static-smoke-build` 使用 QLT1 ordered package 构建成功；同一 harness 的 12,000,000-cycle 有界运行无 program error、UART error 或 DDR 未映射访问。
- 去除 functional reset 持续期后，PE 计数的有效分母为 `matrix_issue + vector_issue + idle = 11,762,173` cycle：Matrix issue 为 **165,152**、Vector issue 为 **832**、idle 为 **11,596,189**，所以共享 PE issue 口径的占用只有 **1.4112%**，idle 为 **98.5888%**。Matrix/Vector wait 和 conflict 计数均为零；该计数衡量共享 PE 发射口被授予的周期，不能替代各个 4-bit lane 的有效 MAC 利用率。
- 同一时间窗的 MIF active 为 **3,515,974** cycle、inter-request idle 为 **8,211,744** cycle，DMA/program arbiter wait 分别仅为 **14/128** cycle。结合有序 91,710-command 图中未启用 backbone dependency schedule 的事实，当前主瓶颈是命令和 DMA/计算阶段的串行供给空洞，而不是 PE 冲突、AXI arbiter 抢占或 CPU 轮询。后续应优先把 native linear 的双 bank panel DMA、DIRECT_GEMM、reduce 改成显式 event 依赖流水，而不是继续扩大 PE 阵列。

### LFM 主干 FFN Gate 双 bank 依赖流水候选

- 编译器新增默认关闭的 `backbone_ffn_pipeline_layers` 选项。选中的层只对 `blk.<layer>.ffn_gate.weight` 启用 native-linear 的双 bank `DMA → Matrix → reduce` event 依赖图；其余 FFN、注意力、ShortConv 以及相邻 layer 仍保留有序边界。因此这不是解除整层排序的隐式开关，也不改变 RTL 的 L1 cache 参数。
- 首个候选只选 layer 0。它从导出计划推导 288 个 Q4 panel，复用尾部之后才使用的编译器管理 L1 arena：两个 bank 分别配置 weight=`0x70000/0x76000`、partial=`0x74000/0x7a000`、scale=`0x75000/0x7b000`；每 50 个 segment 回收 event，单组最多 198 个 public Event ID。该 lifetime 位于有序 layer 边界内，不触及 `0x6c400` 以下 residual 或 `0x80000` 起的 ShortConv 持久状态。
- 前端单元回归确认 layer 0 有且仅有 gate 的 **1,152** 条 DMA/Matrix/reduce 操作非有序，并插入 **1,140** 条必要的 `EVENT_REARM`；layer 1 仍完全有序，最大 signal event ID 为 197。生成镜像为 113,160 条 cmd128，命令 SHA-256 为 `ce2b3db3…75ec110c`。
- 完整 CModel 已执行 113,160/113,160 条命令，得到与基线相同的 token **535**，无任务错误；参考周期为 **111,020,429**，相对已有尾部流水候选的 111,054,387 少 **33,958 cycle（0.03%）**。CModel 尚未准确模拟 RTL 的 event/内部缓存时延，这一结果只证明 ABI、地址生命周期和数值路径正确，不能据此宣称 RTL 已获得等比例加速。下一步必须以单 DDR package 的受控 SoC 有界 A/B 量出 completed-command 与 PE/MIF 遥测差异，确认收益后才推广至其他 layer。

### LFM SoC 首 token 阶段级 profile harness

- 新增 `soc/tools/lfm2_static_decode_stage_map.py`，从编译器导出的 `lfm2_static_decode_dispatch_v1` manifest 生成紧凑的、累计 completed-command 边界表；它对 QLT1 ordered T=17 基线得到 embedding、position、16 个 layer 和 final tail 共 19 个有序 stage，最后边界严格为 **91,710**。生成器拒绝非连续 stage、非法 TSV 名称及 manifest metadata 总数不一致的情况；对应两项单元测试和 `py_compile` 通过。
- `tb_npu_rv64_soc_lfm2_static`/其 C++ runner 仅增加**仿真 harness**观测：从实际 task `valid&&ready` 与 `done_valid&&done_ready` 计数 DMA、Matrix、Vector、Complex 的 start/done，并输出 engine active、MIF、AXI read/write beat、PE issue/idle、NPU core active、CPU `minstret`。Matrix 用两个 outstanding entry 统计，覆盖该引擎可同时在飞行的两项任务；同拍 accept/done 保持占用不变，避免先前的单 bit 或非阻塞赋值少算。该修改不改变可综合 NPU、命令镜像或软件 ABI。
- profile 从 state-init 完成后 token program 的 `busy` launch 点开始计数；当前基线 launch 比首条提交早 18 cycle，故报告会单列 launch→first-submit，而不会误称 token profile 从首次提交开始。full-token 模式会在每个 manifest 边界打印该 stage 的增量，并分别给出 state-init→decode launch、launch→first submit、token program 及 program done→UART 的 phase 周期。完整 token 的成功仍必须同时看到 `VERILATOR_SOC_LFM2_STATIC_FULL_PASS` 和 UART `SOC_LFM2_STATIC_DECODE_PASS tokens=1`，有界 timeout 或 smoke 均不作为端到端通过。
- QLT1 ordered 基线的 profile smoke 已通过，原始日志为 `.work/logs/lfm2_static_qlt1_profile_smoke_20260909_140710.log`：state-init 在 **978,700** cycle 完成，decode launch 为 **980,964**，首条 token command 在 **980,982** 被接受，smoke marker 为 `VERILATOR_SOC_LFM2_STATIC_SMOKE_PASS`；state-init 到 launch 为 **2,264** cycle、launch 到首次提交为 **18** cycle。该 smoke 只接受第一条 token 指令，尚未完成 91,710-command program 或输出 UART token。
- 当前 harness 固定 `DDR_SIM_ENABLE_TIMING=0`。因此后续同一 profile 的周期可用于归因 command、MIF/L1/PE 和控制调度空洞，但不能直接报告为带真实 DDR 限制的 FPGA/板级 token/s；完整 first-token run 仍须以同一 artifact 和日志中的实际 stage 统计为依据。

### 裸机首 token 原始 ID 检查点

- `soc/sw/apps/lfm2_decode` 现用一个极小的 callback wrapper 接收生成 runner 已经返回的 `output_token` 标量，保留最后一个 token ID 和成功次数；tokenizer 查表、逐字节 UART 输出、NPU L1 读取、轮询/IRQ 语义及模型命令均仍由既有生成 C/runner 负责。它不增加张量 CPU copy、CPU 浮点或第二次 L1 访问。
- 成功流在既有文本 token 输出之后、PASS 行之前增加 `SOC_LFM2_STATIC_DECODE_TOKEN last_token_id=<id>`。裸机入口同时检查 `generated_tokens != 0` 且 callback 成功数与生成数相等，避免仅打印一个未由 NPU 返回的零值；固定单 token package 因而可直接把该字段与同一 artifact 的 CModel argmax 比较。
- 两种 ABI 均以 `rv64im_zicsr -O3 -Werror` 完成独立裸机链接：QLT1 ordered T=17 的 91,710-command package 输出 ITCM SHA-256 `d2f4bbf955def513588fec479f462c4850456ea5566d0034975481ff29021972`；`0..1` synthetic static-position selector package 也通过 `LFM2_STATIC_POSITION_APP_CONTRACT_PASS positions=0..1` 与完整链接。尚未以该新 image 完成整 token SoC 运行，不能在本条记录中宣称 raw ID 已由 RTL 验证。
- `soc/tools/analyze_lfm2_static_profile.py` 现同时拒绝任何 FAIL/TIMEOUT 混入的日志，并要求唯一的完整 UART PASS 行、`submitted=completed=token_program_commands`、full-pass 阶段边界、每类 engine 的 token start/done 对账、control+engine completed 总数和零未映射访问；新固件日志可用 `--expected-token 535` 将 `last_token_id` 作为机器可检验的 CModel 对照。其单元测试覆盖完整 profile、raw token 成功、错误值、未退休 task 和混入 timeout 拒绝，旧固件日志仍可生成不含 raw-ID 的性能报告。
- profile 报告按每个 compiler stage 给出 cycle、100 MHz 等效时间、命令数、engine residency、AXI 字节和 PE issue，并另按 `shortconv/attention/final tail` 等 stage kind 聚合；`program - stage retirement windows` 作为 tail drain 单列，避免将 drain 随意归给 final stage。engine active 可重叠，报告只以 `any_engine_active` 表示并集。
- 报告同时从 reset release 起单列 state-init、launch、首条提交、program completion 和 UART token 的完整首 token 时间线，并按 `100 MHz / (decode_program_cycles)` 给出仅供 RTL 调度对照的 token/s 与相对 2 token/s 的 cycle 差额；DDR timing disabled 的限制仍作为结论前提保留。

### LFM 静态多 position CModel session runner

- 新增 `compiler/tests/lfm2_static_decode_session_cmodel_runner.c`，独立于原有固定 position 单步 runner。它在一个 CModel 实例内一次映射 embedding、weight 与 KV/RoPE，先执行一次 NPU DMA state-init，随后按 position cmd128 顺序保持同一份 L1、DDR、KV 和 ShortConv 状态。prompt token 依序作为输入；最后一个 prompt position 的 Argmax 是首个生成 token，之后的位置把上一 Argmax 回灌为输入。
- runner 的命令行显式接收 state-init、三份共享映像、逗号分隔 prompt token、L1 Argmax 地址、词表大小和有序 position cmd128 列表。每一步输出 `position/source/input/output/commands/cycles`，失败只写 stderr 并返回非零；它不在 CModel 内做 tokenizer 或 CPU 张量搬运，前端使用共享 tokenizer image 将 raw ID 转为 UTF-8。
- `compiler.tests.test_lfm2_static_decode_session_cmodel` 构造一次 state-init 和三个各一条 `FILL` 的合成 position image，验证 state-init 只执行一次、prompt `7,8` 的两个 position 分别产生 `11,22`，第三个 position 的 `source=feedback input=22` 产生 `33`；4/4 条命令成功并输出 `prompt_tokens=2/generated_tokens=2`。该快速回归证明会话、回灌和任务 ACK 语义，不能替代真实 LFM prompt 的数值/语言质量验证。

### LFM CModel 对话的 ordered position bank 与终止语义

- `build_static_decode_dispatch_manifest()`、`build_static_decode_token_kernel_document()` 及两个 image/manifest writer 新增可选 `lm_head_pipeline_segment_count`。缺省 `None` 保持部署中的 4,096-panel Event-group LM Head 流水；明确传 `0` 才关闭尾部依赖图，生成全 ordered 的回放镜像。该选项只改变编译期指令调度，不改变权重、KV、L1 地址、ShortConv state-init 或运行时标量 ABI。
- 以 T17 `position=16` 实测，ordered 选项生成 **91,710** 条 cmd128、**1,467,360 byte**、SHA-256 `efb11a58c639f69a704cc9d3be1ff382c633d6122e89e00d8b3e4d8acabcc215`；它和保留的历史 ordered 图像逐字节一致。metadata 明确记录 `lm_head_pipeline_enabled=false`、segment/event/rearm count 均为 `0`、workspace/range 为 `null`。缺省流水路径仍由原回归保持 **112,020** 条命令和 20,310 个 `EVENT_REARM`。
- session runner 现在在 state-init、每条 `STEP` 和最终 `PASS` 后立刻 `fflush(stdout)`，因此 Python `Popen` 管道能逐 token 转发终端文本。它支持最多 16 个重复的 `--stop-token <id>`；只在最后一个 prompt position 的 Argmax（首个生成 token）及后续 feedback token 上匹配终止 ID，避免 prompt 内的特殊 token 提前截断。PASS 同时报告实际执行的 `programs`、可用 `available_programs` 与 `stopped=0|1`。
- runner 将三类 progress record 统一经 `emit_progress()` 写出，并检查 `vfprintf` 与 `fflush(stdout)` 的返回值。POSIX 回归用第二个 position 的命名管道阻塞 runner，在子进程仍存活时从 stdout pipe 读到 `STATE_INIT` 和 position 0 的 `STEP`；这排除了仅在进程退出时由 C 标准库清空 stdout 缓冲的假阳性。
- 快速回归扩展为两种会话：原 `7,8 → 11,22 → 33` 保留回灌检查；新增 terminal `22`，确认 runner 在第二个 position 后停止、不会提交第三个 program，且 task 对账为 3/3。前端 ordered-tail 回归检查 91,710 条、零 event/rearm/dependency 且全操作 ordered；原缺省 pipeline 回归同样通过。
- 历史单步 probe 的 `input=1 → token=535` 仅是固定位置数值/结构检查，既不是 ChatML “你好” prompt，也不是当前 SoC ordered package 的 `initial_token_id=0 → token=10053` 对照。真实对话验证必须从完整 tokenizer ChatML token 序列的 position 0 启动，并分别记录 QLT1 weight SHA、每步 input/output、EOS、总 CModel cycle 与 host wall time。

### LFM2.5 QLT1 ordered 静态首 Token 的完整 SoC 执行

- QLT1 ordered 静态 decode 已完成一次 RTL SoC 全程运行：token program 的 **91,710/91,710** 条命令均
  submitted/completed，19/19 stage 结束，DMA/Matrix/Vector/Complex task start 与 done 相等，DDR 未映射
  read/write 均为零；UART 和 harness 分别输出 `SOC_LFM2_STATIC_DECODE_PASS tokens=1` 与
  `VERILATOR_SOC_LFM2_STATIC_FULL_PASS`。完整原始日志为
  `.work/logs/lfm2_static_qlt1_ordered_profile_full_detached_20260909_141324.log`。
- 该镜像固定 input token ID=0、`position=16`、`valid_tokens=17`，KV backing store 为零，只运行单个
  token；它是静态程序、DDR 映射和任务退休的 SoC 证据，不是输入真实提示词后的连续对话，也不独立证明
  数值 Argmax token 与 CModel 一致。旧裸机镜像未打印 raw token ID，需用新镜像和会话化 CModel 另行对照。
- `DDR_SIM_ENABLE_TIMING=0` 下，token program 运行 **203,505,680 cycle**，按 100 MHz 调度换算为
  **0.491387 token/s**；profile launch 到 UART 为 203,853,518 cycle。DMA/Matrix/Complex active 分别为
  80,521,233/29,854,848/90,828,435 cycle，读/写流量为 265,200,864/6,144 byte；四个 engine active
  周期之和等于并集且 `matrix_two_inflight=0`，说明当前 ordered 图没有任务级跨引擎重叠。上述 token/s
  不含真实 DDR 时延、带宽和板级时序，不能称为板级性能。详见
  [LFM2.5-350M SoC首Token仿真性能分析](<LFM2.5-350M SoC首Token仿真性能分析.md>)。

### LFM 静态 linear backbone 镜像 golden 修正

- `test_all_real_linears_form_one_sequencer_program` 的命令数 **83,565**、镜像长度
  **1,337,040 byte** 和 16 条 `SET_WEIGHT_WINDOW` 均未变化；重新生成的确定性镜像 SHA-256 为
  `b5afb2ec144fbe053ff216a066a80f1ec37db190d2df99e366161e31ba173676`，原断言
  `60b317…` 已过期。
- 在当前树和会话化 ordered CModel 工作之前的 `8f82062` 上均可复现同一 SHA 不匹配，故此次只更新
  既有 golden，不改变 linear frontend、命令排序或 CModel 会话的功能行为。

### CModel 初始化完整清零

- `npu_model_init()` 现在在安装配置、L1 与 DDR backing store 之前清零整个 `npu_model_t`。此前
  `npu_model_reset()` 只重置架构可见状态，私有 Matrix partial-sum 与 Complex slice bookkeeping
  没有统一初始化；调用者把 model 放在未清零栈上时，首条任务可能受到残留状态影响。
- 新增 CModel 回归先用 `0xa5` 填满一个 model，再调用初始化并检查 Matrix/Complex 私有状态、诊断位和
  内部 trace/fault 指针均回到确定初值。`make -C cmodel -j12` 与 `./cmodel/build/test_npu_cmodel`
  均通过（43/43）。这修复 CModel execution-context 的初始化合同；它不代表 LFM 多 position
  ChatML 已经通过，连续 position 的 weight-window 状态仍由独立验证处理。

### LFM 静态 position bank 的权重窗口会话合同

- 连续静态 position 图共享同一个 NPU/CModel 会话，`SET_WEIGHT_WINDOW` 因而是跨 token 的架构状态。
  QLT1 ordered 图的 position 0 与 1 在起始 embedding 后的命令 6 都从 weight window 0 读取
  FP32 requant 参数，且自然结束于 window 15；图像不恢复该状态时，position 0 完成后 position 1
  会在早期 requant 路径读取错误窗口的数据并失败。独立执行 position 1 不会暴露这个状态传播问题。
- position-bank 导出保持单 token 图的默认行为不变，但对每个 bank variant 显式使用
  `restore_final_weight_window=True`。这在最终尾部追加一条有序 `SET_WEIGHT_WINDOW(0)`：QLT1
  position 0/1 分别由 **90,642** 条增加到 **90,643** 条，metadata 的
  `effective_final_weight_window` 为 0，而自然终态仍记录为 15。
- 两位置 CModel A/B 使用同一份 state-init、embedding、QLT1 weight 和 KV 映像，以及 prompt token
  `1,6`。恢复后的 p0/p1 连续执行得到 `1 → 535`、`6 → 1463`，共 **181,296** 条命令、
  **223,975,912** reference cycle，host wall **63.56 s**，并以 PASS 结束；原始记录为
  `.work/logs/lfm2_cmodel_session_p00_p01_restore_w0_20260909.log`。这只证明 window 状态和
  两 position 数值路径闭合，不构成完整“你好”对话质量结论。
- `lfm2_static_decode_position_package_v1` 现在把该要求作为 artifact ABI：packager 拒绝缺失或非零的
  `effective_final_weight_window`，并在 `runtime.weight_window_session_contract` 和每个 variant 中记录
  初始/有效终态均为 0；生成 selector 不在 token 间重置窗口，仍保留 ShortConv/KV 等会话状态。
  CModel session runner 的所有 command 失败也输出 `phase` 与外层 `position`，避免把 p1 的内部命令
  错误误标为 p0。`compiler.tests.test_lfm2_static_decode_session_cmodel`（4 项）及
  `compiler.tests.test_lfm2_static_position_package`（3 项）通过。

### LFM QLT1 CModel “你好”连续 position 验证

- 使用同一份 QLT1 weight（SHA-256 `6cbac7a512af67ddb2cbb4c8f889527f4a80a32d6f0eb40b24f1564cb3d22c8d`）
  和会话安全的 `position_package_p00_p11.json`，开发终端已完整执行一次 ChatML 用户输入“你好”。
  Prompt 的 position 0..10 输入 token 为
  `[1, 6, 6423, 708, 11754, 6400, 7, 708, 6, 64015, 708]`；position 10 输出首个生成 ID
  `37378`，position 11 将该 ID 回灌后输出 `7592`。终端的增量 ByteLevel 解码显示为 `wegen先`。
- runner 已提交并由前端验证 PASS：共执行 **12** 个 position（11 个 prompt 加 1 个 feedback），
  state-init 为 10 条命令、30,780 reference cycle；会话总计 **1,344,124,260** reference cycle，
  按 100 MHz 换算 **13.441243 s**，本机 wall time **370.235534 s**，未命中 EOS（按 2 token 上限结束）。
  原始终端日志为 `.work/logs/lfm2_cmodel_chat_hello_restore_w0_20260909.log`。
- 这证明真实 tokenizer、QLT1 数据平面、state-init、p0..p11 静态指令和 feedback 回灌能够在一份
  持久 CModel 状态中完成。两 token 文本尚不构成语义/量化质量通过，后续必须以更长生成和浮点/原生量化
  对照评估回答质量；当前终端日志只显示生成位置，不应倒推为已逐项保存每个 prompt 中间 Argmax。

### LFM CModel 对话终端的会话协议校验

- 聊天终端不再把 runner 的 `PASS` 当作单纯成功字符串：它逐个核对 `STEP` 的 position 连续性、prompt
  输入序列、feedback 输入是否等于上一 position 输出，并核对 PASS 的
  `prompt_tokens`、`generated_tokens`、`programs`、`available_programs` 和 `stopped`。因此截断、错位的
  position 图或错误回灌不能以聊天结果形式返回；正常界面仍只流式显示文本与最终汇总，不显示内部 `STEP`。
- 终端加载 position package 时还强制 `runtime.weight_window_session_contract` 的初始/要求终态为 0、禁止
  selector 在 token 间重置窗口，并要求每个 variant 显式声明
  `effective_final_weight_window=0`。缺失或非零的旧自然终态图像会在启动前被拒绝，避免再次进入跨 token
  window 15 残留路径。
- `PYTHONPATH=compiler/tvm_backend:compiler/traditional python3 -m unittest -v
  compiler.tests.test_lfm2_cmodel_chat` 通过 **15/15**；它覆盖合法流式会话、prompt/feedback/position
  违规、四个 PASS 计数不一致、缺失 PASS 字段以及缺失/非零 weight-window contract。配套 position-package
  与 CModel session runner 回归共 **7/7** 通过。

### LFM2 原生 GGUF float32 reference 对话后端

- `LFM2Reference` 现在将原有 calibration 与 `predict_next_token()` 收敛到同一份
  `_evaluate()` 原生 GGUF 执行图。前者保留所有 activation range 记录并生成 W4A8 calibration；后者只用
  no-op recorder 跳过这些统计，仍逐层读取 Q4_0/Q6_K tensor、执行相同 float32 方程并完成原生 LM-head
  Argmax。它不调用 CModel、cmd128 或 NPU runtime，避免 reference 与 calibration 的模型方程重复实现。
- 新增 `compiler/examples/lfm2_350m/lfm2_reference_chat.py`。它复用 CModel terminal 的
  `LFM2Tokenizer`、`ChatMessage`、ChatML render、完整 turn 裁剪和 ByteLevel incremental UTF-8 decoder，
  但逐 token 调用原生 `predict_next_token()`。每轮只在完整成功后把 raw assistant IDs 写回历史；EOS/
  `<|im_end|>` 会记入诊断 `raw_ids`，不会作为下一轮 assistant 内容。它支持 `--model`、`--device cpu|cuda`、
  `--prompt`、交互 `/help`/`/clear`/`/exit`，并报告首个 `next_token`、raw IDs、prompt/generated token 数和
  host wall time。
- 真实本机 GGUF 测试使用 `--device cpu --max-new-tokens 2 --prompt '你好'`：ChatML prompt 为
  `[1, 6, 6423, 708, 11754, 6400, 7, 708, 6, 64015, 708]`，原生 float32 reference 得到 raw IDs
  `6400,4491`，增量输出为 `好�`，host wall 为 **4.789662 s**。这是原生量化 checkpoint 的两 token
  数值基线，不构成语言质量通过，也不能与 QLT1 W4A8 CModel 的 `37378,7592` 视为应当相同的结果；后续可据此
  定位 tokenizer、native reference、W4A8 lowering 和 CModel 之间的差异。
- 同一“你好”前缀还直接比较了旧 calibration API 与新的无 range-collection predictor：两者均输出
  token **6400**，且 profile 的 `reference_next_token_id` 也是 **6400**。这验证共享 `_evaluate()` 在该真实
  GGUF 输入上的 Argmax 保持一致；它不是对更长上下文或语言质量的完整验证。
- `PYTHONPATH=compiler/tvm_backend:compiler/traditional python3 -m unittest -v
  compiler.tests.test_lfm2_reference_calibrate compiler.tests.test_lfm2_reference_chat` 通过 **10/10**。
  覆盖 shared evaluator 入口、原生 predictor contract、partial assistant prefix、跨轮 raw-ID ChatML、EOS 边界、
  UTF-8 分片流式输出、history rollback 和 context reservation。reference 每个 token 重算完整保留前缀，故它的
  host 时间不代表 CModel/RTL/SoC cycle 或 NPU token/s。

### LFM2 reference 对话上下文上限

- `lfm2_reference_chat.py` 不再把 1024 作为隐式保留上下文上限。未传
  `--max-context-tokens` 时，它读取 GGUF `lfm2.context_length`（当前模型为 128000）；
  显式传入的更小值仍用于开发期历史裁剪，超过 GGUF 架构上限会被拒绝。
- 因此 `--max-new-tokens 1024` 会为 ChatML prompt 保留实际模型上下文空间，而不再因
  `1024 - 1024 + 1` 只剩一个 prompt token 而拒绝“你好”。reference 仍按每个生成 token
  重算完整前缀，长生成的主机运行时间不应被解释为 NPU 或 SoC 性能。

### LFM2 对话 make 入口

- 根目录 `make lfm2-reference-chat` 运行原生 GGUF Python/CPU reference；
  `LFM2_REFERENCE_CHAT_ARGS` 可传 `--prompt`、`--device` 和生成长度。`make lfm2-cmodel-chat`
  则先以 `-O3` 构建 CModel session runner，再运行会话安全的 position package；
  `LFM2_CMODEL_CHAT_ARGS` 传递单轮 ChatML 参数。这两个入口保留原生 float32 reference 与静态
  W4A8 CModel 的数值边界，不能把前者当成后者的性能或精度结果。
- 已执行 `make -n lfm2-reference-chat`、`make -n lfm2-cmodel-chat`，并以
  `make lfm2-reference-chat LFM2_REFERENCE_CHAT_ARGS="--device cpu --max-new-tokens 1 --prompt '你好'"`
  得到原生 reference token `6400`（`好`）。

### LFM 静态 W4A8 CPU oracle（position 0 / layer 0）

- 新增 `compiler/tvm_backend/lfm2_static_quant_reference.py`，以原始 GGUF 和已校准的静态
  plan 为输入，逐静态边界复现 position 0 的 Q6_K embedding、INT8 RMSNorm、Q4_0
  INT8×INT4 block-dot、ShortConv、SwiGLU、整数 requant 和 FP32 residual。每个已实现边界均可输出
  dtype、shape、scale、取值范围、INT8 饱和数和 SHA-256，并可导出原始 little-endian buffer，便于把
  native/quantization-lowering/CModel 执行差异定位到第一处不匹配的边界。
- 当前范围刻意限制为 token position 0 的 embedding 加完整 layer 0（ShortConv + FFN）。未实现
  layer 1..15、跨 position ShortConv/KV 状态、Attention/RoPE/Softmax、final norm、Q6_K LM head 和
  argmax；trace manifest 明确标记 `whole_model_equivalent=false`，不能据此声称完整模型或对话 token
  等价。
- 对本地 Q4_0 GGUF、token `1` 和 `lfm2.first_complete_layer` 静态 image，oracle 输出
  **27** 个 trace，最终 layer-0 INT8 residual SHA-256 为
  `0fcb0a30b347a47ddbfb3ae67b75d329691bfb18eeef8d26155ed4747da814fd`。专属 opt-in test 将 oracle
  的 final FP32/INT8 residual 及 3,072 个 ShortConv state word 交给未修改的 complete-layer CModel
  runner，得到 1,024/1,024 FP32 和 INT8 输出以及 3,072/3,072 state word 的逐字节通过；该 image 为
  4,405 条命令、4,937,008 reference cycle。普通单元测试覆盖 FP32 nearest-even/saturation、gamma
  量化、Q6 group 顺序、Q4 block-dot 和 RMSNorm 边界；启用真实验证时共 7 项通过。

### LFM 静态 W4A8 CPU oracle（position 0 / 连续 layer 0--1）

- oracle 扩展为 `run_position_zero_through_layer1()` 和 CLI `--through-layer1`。它将 layer-0 的
  final FP32/INT8 residual 直接作为 layer-1 ShortConv mixer 输入，依照每层独立的 ShortConv state ABI
  在 position 0 为 layer 0、layer 1 分别建立零历史；整个两层前缀产生 **52** 个 trace。跨 token 的 state
  shift、layer 2..15、Attention/RoPE/Softmax、final norm、LM head 与 argmax 仍未实现，manifest 继续标记
  `whole_model_equivalent=false`。
- 新增 `compiler/tests/lfm2_p0_two_shortconv_layers_cmodel_runner.c`。它不使用隔离的 first-layer
  artifact，而是在同一个 CModel、L1 和 DDR 会话中先执行一次真实 NPU state-init（10 条命令），再截取并执行
  真实 `position_00.cmd128.bin` 的前 **8,803** 条命令：embedding 11 条、position handoff 1 条、layer 0
  的 `[12, 4407)` 共 4,395 条、layer 1 的 `[4407, 8803)` 共 4,396 条。因而 layer 1 从
  `residual_a`（FP32 `0x68000`、INT8 `0x6a000`）读取 layer-0 实际写入值，并保留独立 state0
  `0x80000` 和 state1 `0x83000`；layer-1 输出写入 `residual_b`（FP32 `0x69000`、INT8 `0x6a400`）。
- 对 token `1`，连续 runner 对 layer 0 和 layer 1 的各 1,024 个 FP32/INT8 residual 与各 3,072 个
  ShortConv state word 均逐字节通过；累计至 layer 0（含 state-init）为 **4,967,796** reference cycle，
  累计至 layer 1 为 **9,846,922** cycle。layer-1 最终 INT8 residual SHA-256 为
  `69ad8eb163615c19fba1ab095aa143e60fe01514be18c65d1dfa52cf2e759ef0`。启用真实 artifact 后
  `compiler.tests.test_lfm2_static_quant_reference` 共 **8/8** 通过；已有隔离 layer-0 门禁仍保留并通过。

### LFM Q6 LM Head 双缓冲 scale 预取

- LM Head 的两 bank Q6 panel 调度现在先提交对应 scale DMA、再提交较大的 weight-code DMA。DMA
  引擎单发射，因此 Matrix 等待 weight completion 时已经隐含等待同 bank 的 scale completion；第一个
  `FP32_REDUCE_MAC` 不再额外占用 scale producer event。这个依赖仅在两 bank 的非 ordered schedule
  启用，serial replay 保持原有命令顺序。
- cmd128 的 event 分组从 50 提高到 64 segment，每组最多使用 254 个 public event（保留 255
  sentinel）；T17 默认 pipeline 图由 112,020 条降到 **107,962** 条，`EVENT_REARM` 从 20,310 条降到
  **16,252** 条。数据量、L1 两 bank 地址和矩阵/Complex 数值语义不变。
- toy Q6 LM Head 的 CModel 将 serial、原双缓冲、原 rearm、scale-preload、scale-preload+rearm 五种
  指令图的全词表 logits 逐字节比较，结果一致，且所有预取版本均观察到 DMA/compute overlap。真实 T17
  的图结构和 artifact metadata 回归已通过；尚未据此声明 SoC cycle 改善，仍需用更新后的完整 RTL
  profile 测量。

### 统一仿射量化合同与 Matrix 重量化边界

- 新增模型无关的量化合同模块 `compiler/tvm_backend/quantization_contract.py`，统一采用
  `real=scale*(q-zero_point)`，显式记录 storage/expressed/scale dtype、channel/group
  axis、group size、舍入和溢出策略。官方 AWQ 的 UINT4 code 与 zero point 同时减 8，
  精确映射为 NPU signed INT4，不再丢弃非对称 zero point 或重新做 group-32 对称量化。
- Qwen/LFM 共用的 native decode IR 现在能够识别 AWQ `bits=4`、group size、
  `zero_point=true` 和 GEMM/GEMV packing，并把 W4A8、Matrix zero-point correction 与
  `requant_owner=matrix` 写入模型 IR。非法或无法精确表达的量化配置在前端直接拒绝。
- 定义 `MQR1` Matrix epilogue 二进制合同：64-byte header 加 per-output 8-byte entry，
  保存输出 dtype、输入/输出 zero point、clamp、group size、Q31 multiplier/shift、
  weight zero point 和预计算 weight sum。Spec 明确常规 GEMM 的最终重量化由 Matrix
  并行输出通路完成，Complex `REQUANTIZE` 不再作为 LLM Linear 的隐式后处理。
- `python3 -m unittest -v compiler.tests.test_llm_native_frontend` 通过 **4/4**，覆盖 AWQ
  规范化、UINT4→signed INT4 等值平移、Qwen AWQ IR 透传和 `MQR1` header/entry ABI。
  此项尚未证明 Direct RTL 已消费 `MQR1`，也没有形成 AWQ CModel/SoC 首 token 证据；
  后续必须完成 Matrix 参数读取、零点修正、并行重量化和 packed 写回后再做模型验收。

### Matrix 32 路仿射重量化流水原语

- 新增 `npu_matrix_requant_pipeline.sv`，默认提供与 Direct 阵列当前每拍两列、每列
  16 行输出相匹配的 **32 路**重量化通路。每路先执行 AWQ/W4A8 所需的仿射零点修正，
  再执行 Q31 定点乘法、右移 round-to-nearest-even、输出 zero point 和可配置区间饱和；
  流水线可连续每拍接收一组 32-lane INT32 结果，不占用 Complex 引擎。
- 零点修正暂按 Matrix INT32 累加器合同在乘 scale 前饱和到 INT32，参数乘法器要求正的
  31-bit 系数且 shift 为 1--63。该边界避免无界修正值隐式截断，也使后续 FPGA/ASIC
  实现可以明确评估 32 路乘法资源。
- `make -C rtl/engines matrix-requant` 通过，测试覆盖两拍连续输入、非零 activation/weight/
  output zero point、weight sum、RNE 和 INT8 输出范围。当前提交仅建立并验证流水原语；
  Direct 参数读取、指令选择和 packed 写回仍需接入后才能声明端到端 Matrix 重量化完成。

### Direct Matrix 重量化 profile 指令 ABI

- 复用已有 idle-only `PARAM_L1_BASE` 配置寄存器作为模型级 Matrix 参数窗口基址，
  未增加 Matrix 专用重复 CSR。`DIRECT_GEMM[11:6]` 从保留字段改为
  `matrix_requant_profile`：0 保持旧 INT32 写回，1～63 指向
  `PARAM_L1_BASE + profile×64` 的 `MQR1` 记录。旧命令编码保持兼容。
- Inline Decode 最初对非零 profile 生成 `matrix_flags.requant_enable`、`aux1` 参数地址、
  N 个 entry 和 `64+N×8` region bytes；后续 Direct 接入时收敛为固定 16 entry、
  192-byte 记录。驱动新增
  profile setter，assembler 新增 `requant_profile` 字段，并只在非零 profile 时允许
  Direct 的非 INT32 目标 tensor。
- 通过 `make driver-test`、assembler **44/44**、CModel **43/43** 和独立
  `tb_inline_scheduler_smoke`。这一步当时只证明命令编码和描述符展开一致；Direct RTL
  数据通路由下方“内建仿射重量化闭环”条目完成，完整 AWQ 模型仍需另行验收。

### Matrix 重量化跨组累加输入与流水参数对齐

- 32 路 Matrix 重量化流水新增同带宽的 `prior_result` 输入，使不同 AWQ K-group
  能先各自按 group scale 转入共同 INT32 域，再与上一个 group 的结果相加；这避免把
  不同 scale 的 raw PE accumulator 直接相加。
- multiplier、shift 和 prior result 现在与对应 accumulator 在第一级同时锁存，连续
  每拍输入时不会误用后一拍参数。`make -C rtl/engines matrix-requant` 的两拍连续测试通过。

### Direct Matrix 内建仿射重量化闭环

- Direct W4A8 的 M=1 紧凑输出路径已经在 RTL 和 CModel 中消费真实 `MQR1` 参数记录。
  Matrix 在读取两个 128-byte 参数 panel 后校验 magic、保留位、目标 dtype、K-group、
  entry 数量、Q31 multiplier/shift、zero point 与 clamp；参数错误在计算前返回错误，
  不会把截断值写入 L1。
- 一条 `MQR1` 记录固定占用 192 bytes，即三个 64-byte profile slot：64-byte header 加
  16 个 8-byte per-output entry。`DIRECT_GEMM[11:6]` 仍只传入 6-bit slot index，实际
  地址由 idle-only `PARAM_L1_BASE` 配置寄存器与该 index 形成。完整模型的记录常驻
  DDR，由静态 NPU DMA 图预取到 `1,4,...` 等少量无重叠 L1 slot，并用 Event 防止覆盖
  尚未消费的 slot；CPU 推理循环不计算 multiplier、zero point、地址或搬运参数。
- Matrix ingress 对 INT8 A 求和，epilogue 使用预计算 weight sum 完成标准非对称
  zero-point correction，再由 32 路流水执行 Q31 RNE、output zero point、clamp 和
  packed INT4/INT8/INT16/INT32 写回。`accumulate_c=1` 会先读取完整旧 INT32 C，并在
  当前 group 缩放后相加，因而不同 AWQ K-group 不会直接混加 raw accumulator。
- Panel 请求加入一项只保存读元数据的 skid buffer，使参数/A/B 请求在反压期间保持
  稳定，同时不复制 1024-bit 写数据。Direct RTL 在无间隙和随机 panel gap 下均通过；
  W4A8 重量化分别为 38/44 cycle，带旧 C 的续算为 47/54 cycle。CModel **43/43**、
  compiler/assembler **48/48** 和独立 Matrix requant 流水测试通过。这证明局部
  Direct RTL/CModel 数据通路闭环；尚未证明完整 Qwen2.5 AWQ `.npu` 首 token 或 SoC
  端到端结果。
### AWQ safetensors checkpoint 清单与整模型导出规划

- 新增模型无关的 `compiler/tvm_backend/awq_safetensors_manifest.py`。它只读取 safetensors
  header，可扫描单文件、未索引 shard 集及 Hugging Face `*.safetensors.index.json`；不会加载
  模型 tensor value，也不依赖 PyTorch/Transformers。它以确定性 JSON 输出每个 AWQ GEMM
  `qweight/qzeros/scales` 组及可选 `g_idx/bias`，校验 `K×(N/8)`、
  `group_count×(N/8)`、`group_count×N`、`g_idx[K]`、`bias[N]` 和 group size 合同。
- manifest 将未消费 tensor 完整列为保留项，并按 embedding、lm_head、norm、bias、other 和 dtype
  汇总字节数；同时给出量化 Linear 参数字节、每类组件字节、总 tensor accounting 与后续静态
  NPU 导出仍需的 calibration、DDR layout、output quantization、schedule 输入。它是整模型
  导出的输入清单，不读取或重排权重，也不构成 CModel、SoC 或精度通过结论。
- 新增合成单文件、跨 shard Linear、缺失 AWQ 组件和错误 scales shape 回归；本地
  `.work/models/qwen25_awq` 存在时追加只读结构门禁。当前 Qwen2.5-0.5B AWQ 实测为 **168** 个
  完整量化 Linear、**576** 个量化相关 tensor、72 个 Linear bias、无 `g_idx`；量化参数为
  **185,957,376 B**（qweight 178,913,280 B、qzeros 1,397,760 B、scales 5,591,040 B、bias
  55,296 B）。另有 **51** 个保留 FP16 tensor（embedding 1、lm_head 1、norm 49），共
  **544,626,432 B**；清单共 **627** tensor、**730,583,808 B**，量化与保留项逐字节完全对账。

### [已废弃] Qwen2.5 dense FP32 首 token 合同

- 此处曾固定 `tf_2_18` dense FP32 oracle；Qwen2.5 已切换为 AWQ-only 运行和校准门禁后，
  对应的未引用 reference 脚本已删除。`first_token_contract.py` 仍是通用日志比对器，但它不再
  从 dense Qwen2.5 生成 oracle。
- 新增首 token 日志验证器。CModel/SoC 必须报告 prompt UTF-8、token ID、输出 UTF-8 和
  cycle；验证器要求 ID 与解码字节同时等于 oracle，并可要求不超过 50,000,000 cycle。
  发出任意 token、只比较 logits 形状或只观察串口有输出不再算完整首 token通过。

### AWQ tied embedding/LM Head 安全静态 DDR 去重核算

- AWQ manifest 新增三套互不混淆的核算：checkpoint physical 记录 safetensors 文件大小、payload
  和容器开销；logical parameters 按解包后的 AWQ `qweight`、Linear bias 和保留 tensor 元素计数，
  不把 `qzeros/scales/g_idx` 当成模型参数；static DDR 则记录导出镜像中实际唯一 tensor 的字节数。
- 清单读取 `config.tie_word_embeddings`，但默认 metadata-only 路径只将同 shape/dtype 的
  `model.embed_tokens.weight`/`lm_head.weight` 记为 `candidate_unverified`，不会因配置声明而静默
  合并。CLI 的 `--verify-tied-weights` 显式以 1 MiB 块顺序读取两段 safetensors 原始数据并计算
  SHA-256，不会同时把两张大 tensor 物化到内存；只有 hash 相等才产生 static-DDR alias。
- 本地 Qwen2.5-0.5B AWQ checkpoint 的两张 `[151936, 896]` F16 tensor 已验证内容相同，SHA-256 为
  `d74257dc547b48be5ae7b93f1c9af072c0c42dbbb85503078e25c59cd09e68d0`。checkpoint physical 为
  **730,652,248 B**（payload **730,583,808 B**、container overhead **68,440 B**）；未去重 logical
  count 为 **630,167,424**，确认 alias 后为 **494,032,768**；静态 DDR 从 **730,583,808 B** 降到
  **458,314,496 B**，安全节省 **272,269,312 B**。这只是导出布局的内容身份门禁，不替代模型精度、
  CModel 或 SoC 推理验证。

### Matrix 重量化构建清单修正

- `rtl/engines/Makefile` 的 Matrix 通用源文件集和 Direct Array 独立回归源文件集均显式
  加入 `npu_matrix_requant_pipeline.sv`。这修复了从干净提交执行回归时控制器实例无法
  解析的问题，并确保 Matrix Engine 与 Direct Array 测试使用同一套重量化实现。
- 该修正只补齐构建依赖，不改变指令或数据通路语义；`make -C rtl/engines
  matrix-direct-array` 的完整功能回归重新通过。

### 周期级 Scheduler 补齐 Direct Matrix 操作码

- 修正周期级 CModel 的 Matrix 操作码准入上限：`DIRECT_GEMM (0x46)`
  已在 RTL 和 Wire Decode 中定义，但 Scheduler CModel 仍停留在
  `GEMM_ACCUM_HOLD (0x45)`，会将编译器生成的 Direct Matrix 指令错误拒绝为
  `ILLEGAL_OPCODE`，错误码为 `0x6001ff46`。
- 新增 Scheduler 回归，确认 `DIRECT_GEMM` 通过指令准入并进入描述符取数，
  同时保留非法操作码的拒绝检查。

### [已废弃] Qwen2.5-0.5B dense FP32 静态校准

- 以下是旧 `compiler/tvm_backend/qwen25_w4a8_calibration.py` 的历史记录，固定在 conda
  `tf_2_18` 中以 CPU FP32 执行官方 dense
  `Qwen/Qwen2.5-0.5B-Instruct`。校准输入是单轮用户“你好”的 30-token
  ChatML 序列，前向结束后以 greedy argmax 记录参考首 token。
- 工具覆盖 24 层的 `q/k/v/o/gate/up/down` 共 168 个量化 Linear，
  同时采集每个 Linear 的输入/输出以及 embedding、decoder layer、attention、
  RMSNorm、SiLU、MLP、final norm 和 logits 等关键边界，共 531 个张量记录。
  每条记录包含名称、层号、shape、有限值范围、binary32 per-tensor INT8 scale
  和对称 `zero_point=0`；量化范围为 `[-127,127]`，保留 5% headroom，
  零张量也使用有限正 scale。
- 输出为排序、无时间戳的
  `transformer_npu.qwen25_w4a8_calibration.v1` JSON，包含 checkpoint 文件
  SHA-256、格式/工具/运行库版本和整体 calibration SHA-256。本地真实校准的
  首 token 为 **108386**，文本为“你好”；产物写入
  `.work/qwen2_5_0_5b_int4/qwen25_w4a8_calibration.json`，连续两次运行的文件
  SHA-256 均为
  `dd4ce087812893fa13ffb32cd3ec525e40bc0305f641d74d45ed7b0b615b3a87`。
- 新增 5 项小型合成回归，覆盖 scale 边界、ChatML token 结构归一、
  7 类 Linear 与关键中间结果 hook 覆盖、非有限值拒绝、确定性 JSON 与 hash
  校验；`conda run -n tf_2_18 python -m unittest
  compiler.tests.test_qwen25_w4a8_calibration -v` 全部通过。

> 此 dense FP32 校准路径已不再是 Qwen2.5 运行或校准门禁；后续 Qwen2.5 产物只接受
> `.work/models/qwen25_awq`，并由 AWQ 数据来源建立 calibration/composition 合同。

### Qwen2.5 AWQ 整模 Linear 静态 compositor 第一阶段

- 新增 `compiler/tvm_backend/qwen25_awq_compositor.py`，同时硬校验
  `awq_safetensors_manifest` 的 4-bit `awq_gemm` checkpoint 和
  `qwen25_w4a8_calibration` 的完整 hash/同名 Linear 输入输出 scale。运行权重只来自
  AWQ INT4 checkpoint；dense FP32 只是离线 calibration 基线，不进入运行镜像，
  也不存在数值 fallback。
- 每个输出列 segment 保留该列的全部 K-group：NPU DMA 先加载整条 INT8
  activation，再以 INT32 bias tile 预填 C；每个 group 由 DMA 加载 Direct-packed
  W4 tile 和 192-byte MQR1，Matrix 全部使用 `accumulate_c=1`，最后由 DMA 写回
  INT8 输出。无 bias 投影使用真实的零 INT32 tile，避免未初始化 C；不使用 CPU
  搬运权重、activation、bias 或 MQR1。
- 因 assembler 的每文档 255 个自动依赖事件上限，compositor 只沿独立输出列分段，
  不拆分 K-group 归约。段内每个 DMA/Matrix 都依赖前一步，段间要求等待前段完成
  再提交；固定 L1 的 MQR1 参数窗口、activation、weight 和 64-byte C tile
  互不重叠。
- 真实 Qwen2.5-0.5B AWQ 生成覆盖 24 层、168 个 Linear 和 72 个 bias，
  产生 **2,352** 个可单独交给 `npu_assembler` 的 segment、**174,720** 条
  `DIRECT_GEMM` 和 **564,528** 条总命令。四个主产物为
  `weights.w4.bin` **178,913,280 B**、`parameters.mqr1_bias_i32.bin`
  **34,762,752 B**、`segments.npuasm.jsonl` **281,275,136 B** 和
  `segments.cmd128.bin` **9,032,448 B**；两次完整生成的四个镜像逐字节一致。
- 产物位于
  `.work/qwen2_5_0_5b_int4/qwen25_awq_w4a8_composition_v1/`，
  `composition.json` 的 composition SHA-256 为
  `d6f33a94eebc54050b36e44432c3d20efa083af31d37e5ff3d3dcf791b7ef44a`。
  `CompositionArtifactReader` 可按 segment 的 byte offset/SHA 读取 assembler 文档、
  cmd128 和 AWQ weight/work 基地绑定，CPU reference 无需加载整个大镜像。
- 新增合成和本地真实产物回归，检查 AWQ-only 门禁、168 Linear/24 层/
  72 bias 覆盖、地址区间不重叠、依赖只指向先前命令、所有首 group
  `accumulate_c=1`、镜像 reader 和确定性 hash；与 AWQ lowering 回归合计 **13/13**
  通过。该阶段只完成全部 AWQ Linear 的真实布局与调度，尚未组合 RMSNorm、
  RoPE、attention、MLP 元素运算、KV 状态和 LM Head，因此不构成完整 transformer 包，
  也不构成 AWQ 首 token 通过。

### AWQ W4A8 到 Direct Matrix 的静态 MQR1 lowering

- 新增模型无关的 `awq_w4a8_lowering.py`，按 AutoAWQ GEMM 的 nibble 顺序解包
  `qweight`/`qzeros`，并同时将 UINT4 code 和 zero point 减 8，保持
  `scale*(code-zero_point)` 数值不变。单文件和带 `model.safetensors.index.json` 的分片
  checkpoint 均可按 tensor prefix 读取；最终 Direct B 在编译期重排为 signed INT4。
- 每个输出 16-channel tile、每个 AWQ K-group 生成一条固定 **192 byte** `MQR1`：64-byte
  header 加 16 个 8-byte entry。entry 保存由 `activation_scale*weight_scale/output_scale`
  编译得到的 Q31 multiplier/shift、signed weight zero point 和该组 weight sum；最终组使用
  目标 dtype/zero point/clamp，前序组写 INT32。
- 不同 group scale 不再直接相加 raw accumulator。第一组设置 `accumulate_c=0`，后续组设置
  `accumulate_c=1`，由 Matrix 在每组重量化后读写同一个 INT32 C tile；最后一组才 packed
  写出 INT4/INT8/INT16。当前 lowering 对应硬件已实现的 M=1、compact A/C、W4A8 Direct 路径。
- 6-bit profile 字段按 64-byte slot 选址，但一条记录占三个 slot。常驻 allocator 只生成
  `1,4,7,...,61` 等不重叠起始 slot，并同时检查 `PARAM_L1_LIMIT`。完整模型的记录常驻 DDR，
  编译器默认用 profile 1/4 双缓冲：普通 NPU DMA `COPY_1D + CONVERT_NONE` 搬运 192 byte，
  Matrix 等待 DMA event；同一 slot 的下一次 DMA 等待上一个 Matrix consumer 完成后才覆盖。
- 参数 staging 固定要求 `PARAM_LOCK=0`，base/limit 仅在 NPU idle 时配置一次；CPU 不搬参数、
  不逐命令改 CSR，也不在推理中切换 lock。保护完全由编译器生成的 producer/consumer 与
  slot-reuse Event 依赖实现。
- 新增 7 项 lowering 测试，覆盖 AutoAWQ 顺序、UINT4 零点转换、三 slot 分配/越界、双缓冲
  覆盖依赖、跨组 post-scale 累加和 MQR1 二进制解释。另以本地官方 Qwen2.5-0.5B AWQ
  `q_proj` 做结构门禁，成功生成 392 条 Direct 命令、75,264 byte 参数和 401,408 byte
  Direct 权重。编译器生成的 192-byte fixture 又由真实 Direct CModel profile 1 执行，
  `make -C cmodel test` **43/43** 通过。该结果尚未包含模型校准得到的 activation/output
  scale、bias 衔接、完整命令 image 或首 token 数值对比，因此不构成 AWQ 整模型推理通过。

### 周期级 CModel 同步可配置 Matrix 参数窗口

- 修复 `npu_single_core_cycle` 与 `npu_core_top_cycle` 只把六组 DDR base
  同步给 Engine Adapter、却遗漏 `PARAM_L1_BASE` 的问题。Scheduler 能把 profile 1
  解码为 `PARAM_L1_BASE + 0x40`，Matrix Adapter 二次解码时却仍按复位值计算为
  `0x40`，因此在参数内容已经由 DMA 正确写入 `0x1040` 后仍返回
  `BAD_DESC (0x4002ff46)`。现在 TS 与全部 Engine Adapter 在同一周期使用 LSC
  给出的参数基址。
- 新增编译器生成的 32-byte `COPY_1D -> DIRECT_GEMM` 依赖指令 fixture，周期级
  单核回归先由 NPU DMA 把 192-byte MQR1 从 DDR 搬入非零参数窗口，再等待 event
  运行 `1x3x17` W4A8 Direct Matrix，并检查 DMA/Matrix terminal、完整参数记录和
  packed INT8 数值 `[-128,-128,127]`。Python 回归逐字节确认 fixture 仍由
  `npu_assembler` 生成，避免 C 测试常量偏离编译器编码。
- `conda run -n tf_2_18 python -m unittest
  compiler.tests.test_awq_w4a8_lowering` 8/8 通过；`make -C cmodel test`
  43/43 通过。该修复闭合了 AWQ 参数 DMA staging 到 Matrix consumer 的周期链路，
  不代表 Qwen2.5 整模型首 token 已通过。

### Qwen2.5 官方 AWQ 的 CPU/GPU 对话数值参考

- `qwen25-cpu-chat` 不再默认读取 dense checkpoint 二次对称量化得到的旧 W4A4 包。
  新增 AWQ-only CPU reference 导出器，只读取本地官方 AWQ safetensors 的 UINT4
  `qweight`、真实 `qzeros` 和 per-group scale；embedding、RMSNorm、Q/K/V bias 与 tied
  LM Head 同样直接来自该 AWQ checkpoint。tokenizer 通过独立的 `QWEN25_TOKENIZER`
  指定，不参与模型数值来源。运行时 `--require-awq` 会明确拒绝旧包，禁止静默回退。
- 修复 Qwen2.5 ChatML 在未显式传入 system prompt 时遗漏官方缺省 system 消息的问题；
  同时补入此前完全遗漏的 Q/K/V projection bias。旧 CPU Linear 还错误地根据 INT4
  weight dtype 把 activation 量化为 INT4，实际成为 W4A4；AWQ CPU oracle 现在直接按
  `scale * (UINT4 code - UINT4 zero point)` 执行官方 weight-only 数值，作为 W4A8
  激活量化误差分析前的模型语义基线。
- Python GPU 对话 worker 增加本地 AWQ 直接解包路径和独立 tokenizer 参数，不依赖
  AutoAWQ/GPTQModel，也不允许在 `--require-awq` 下加载 dense 模型。对输入“你好”，
  Python AWQ oracle 与纯 C++ AWQ reference 的 greedy 前 8 token 均为
  `[108386, 6313, 112169, 102804, 47874, 1773, 109194, 87026]`，连续文本均为
  “你好！很高兴为您服务。请问您”。旧 W4A4 路径补齐 ChatML 后首 token 仍为
  `68460`（`asti`），首次实质语义偏差位于第 0 层 Q projection：激活位宽错误且
  bias 缺失。
- `qwen25-deploy-package` 现在明确生成 AWQ W4A8 的 168-Linear NPU composition；
  `qwen25-native-ir` 直接读取 AWQ config。尚未组合完整 transformer NPU 图时，
  `qwen25-cmodel-chat` 会明确报错，不再把 CPU-only reference 包误称为完整 CModel
  支持。

### Qwen2.5 AWQ 真实 Matrix segment 的 CModel 数值与周期门禁

- 新增 `qwen25_awq_segment_cmodel_runner.c` 和对应 Python 回归，直接读取
  `composition.json` 指定的 cmd128、W4 权重与 MQR1/bias 字节范围。CModel 为 input、
  weight、work、output 配置四个独立 GADDR 根，未经重写提交编译器生成的命令，并逐条
  查询 terminal status。
- 首个门禁使用真实第 0 层 Q projection 的第一个 176-column segment。输入“你好”的
  最后一个 prompt 位置先按 AWQ embedding 与 RMSNorm 得到 activation，再按静态 scale
  量化为 INT8；期望值按同一 AWQ UINT4 code、zero point、MQR1 Q31 multiplier/shift、
  INT32 bias 和 nearest-even 规则独立计算。
- 数值结果 **176/176 byte 全部一致**。该段包含 254 条真实 DMA/Matrix 指令，功能
  CModel 统计为 **46,877 cycles**，其中 DMA active 46,492 cycles、Matrix MAC active
  308 cycles。当前串行命令链明显受小块 weight/MQR1 DMA 支配；该结果是首个真实模型
  AWQ segment 的执行门禁，尚不代表完整 token 已完成。

### Qwen2.5 AWQ-only 输入与旧模型清理

- Qwen2.5 的默认 tokenizer 改为 `.work/models/qwen25_tokenizer`。新增
  `qwen25_tokenizer.py` 的 tokenizer-only resolver，Hugging Face allow list 只包含 BPE、
  ChatML 和 generation metadata，ignore list 显式排除 `*.safetensors`、`*.bin`、`*.pt`、
  `*.pth`、`*.onnx` 与 `*.gguf`；因此下载或打包 tokenizer 不会恢复 dense 模型。
- AWQ CPU package 的架构配置只从 `QWEN25_AWQ_CHECKPOINT/config.json` 读取，tokenizer-only
  目录不再需要也不会被当作模型目录。直接执行的 Qwen2.5 CPU/GPU chat binary 由
  `QWEN25_REQUIRE_AWQ` 编译开关默认启用 AWQ 拒绝，`qwen25-native-ir` 同样传入
  `--require-awq`，dense config 无法生成没有 MQR1 的 Qwen2.5 IR。
- 删除未接入任何 Make target 的 dense FP32 Qwen2.5 首 token oracle。旧 dense snapshot 的
  `model.safetensors` blob（**988,097,824 B**）和旧 W4A4 `.npu`（**587,211,648 B**）已清理；
  仅保留 AWQ checkpoint、tokenizer-only 数据和 W4A8 composition。该策略不影响 Qwen3 的
  独立 dense/W4A4 实验路径。
- 新增 resolver、AWQ config opt-in 和 native-IR AWQ 拒绝测试；当前改动只收紧 Qwen2.5
  的模型来源与入口，完整 Transformer CModel/SoC 首 token 仍需在 AWQ 静态图完成后验收。

### Qwen2.5 AWQ 全部 Linear 的首 token CModel 集成门禁

- 新增持久化二进制协议 CModel runner 和 `qwen25-cmodel-first-token`。runner 一次装入
  `segments.cmd128.bin`、packed W4 与 MQR1/bias 镜像，按 composition index 执行全部
  24 层、168 个 decoder Linear 的 2352 个 segment，避免为每段反复创建进程。prompt
  prefix 仅用于建立参考 KV cache；最后一个 prompt 位置的全部 decoder Linear 均提交
  编译器 cmd128，其他尚未组合的 RMSNorm/RoPE/attention/SwiGLU/KV/lm_head 暂由 AWQ
  Python oracle 衔接，因此该门禁是完整 Linear 数据面的 staged token，不冒充完整 NPU 图。
- 修复跨 N segment 的输出读取偏移：segment 的 DMA 按全局 `column_start` 写到 output
  binding，runner 原先固定从 binding+0 读取，导致 q/o/MLP 除首段外全为零；现在严格按
  manifest 列偏移读回，并检查列范围。修复前输入“你好”得到错误 token `144049`，修复后
  各首层 Linear 余弦恢复至 `0.9752～0.9996`。
- 校准源改为官方 affine AWQ checkpoint，并对正式 Qwen system prompt + 用户“你好”的
  **最后一个 M=1 decode 位置**统计静态 INT8 scale。避免把另外 29 个 prefill 位置的极值
  用于压缩 decode 动态范围；运行期仍不需要 CPU 动态计算 scale。新的校准 reference 与
  CModel staged 路径首 token 均为 `108386`、UTF-8 “你好”，完成首轮 token ID 硬比较。
- 实测执行 `564528` 条命令，CModel 共 `105358368 cycles`，其中 DMA active
  `104484768`、Matrix MAC active `698880`，100 MHz 等效约 `0.949 token/s`。DMA 占
  总周期 99.17%，当前 composition 共搬运 178,913,280 B weight、34,762,752 B MQR1/bias，
  并发出 174,720 次 weight DMA、174,720 次 MQR1 DMA。下一步必须把同一 segment 的
  weight/MQR1/bias 合并驻留、减少事件和细粒度 DMA，并允许 DMA 与 Matrix 并行，才能
  验收 40,000,000 cycles/token 的 CModel 2.5 token/s 目标。

### DDR→L1 DMA 流水周期模型与 RTL 对齐

- `npu_dma_system_to_l1_stream` 的两条 FIFO entry 允许同一周期接受一个 AXI read beat
  并发出一个 L1 write，L1 response 也可流水返回；但功能 CModel 的任务周期估算原先把
  AXI read、L1 destination 和 element cursor 三个逐 beat 阶段串行相加。现在只对 RTL
  已有专用快通路的、对齐且无转换的 DDR→L1 `COPY_1D` 取三个阶段的最大值再加 setup；
  尚无写 burst 硬件的 L1→DDR 及非对齐/转换路径继续使用原串行模型。
- 1024-byte、64-beat burst、DDR 首响应 5-cycle 的单任务回归由 401 cycles 修正为
  143 cycles；16-beat 与跨 4 KiB 边界分别为 179、149 cycles。阶段 ledger 仍分别保留
  140-cycle AXI read、130-cycle L1 destination 和 128-cycle element 统计，便于定位瓶颈。
- `make -C cmodel test` **43/43** 通过。相同 Qwen2.5 AWQ composition、相同正确 token
  `108386` 的全部 Linear staged CModel 周期由 105,358,368 降至 **50,118,336**，100 MHz
  等效 **1.995 token/s**；DMA active 为 49,244,736，仍高于 40,000,000-cycle 目标，后续
  通过 MQR1 批量驻留和消除中间结果回写继续收敛。

### Qwen2.5 AWQ Linear 数据驻留与 2.5 token/s 阶段门禁

- 把每个 Linear 的全局输出 tile 固定映射到 L1 连续区域，segment 结束后直接从 L1
  读取，不再为 19,008 个输出 tile 生成 L1→DDR DMA。CModel 周期由
  50,118,336 降至 **44,149,824**。
- Matrix 参数窗口扩展为 4 KiB，使用 21 个互不重叠的三槽 MQR1 profile。每个输出 tile
  的 7 个 group 以一次 DMA 加载，38 个 group 以 21+17 两次 DMA 加载，替代每个
  group 单独搬运 192 byte MQR1；周期进一步降至 **40,891,584**。
- 相同 Linear 的 N 方向 segment 复用同一份 activation，只有首段从 DDR 搬到 L1，
  activation DMA 从 2,352 次降为 168 次；周期降至 **40,068,480**。测试 runner 在每段
  独立复位的条件下预置同一 L1 activation，只用于等价模拟 composition 声明的驻留合同，
  不计作运行期 CPU 搬运。
- 每段的全部 INT32 bias 按输出 tile 顺序连续排布，并用一条批量 DMA 填入连续 L1 C
  tile，替代逐 tile bias DMA。最终 composition 覆盖 24 层、168 个 Linear、2,352 个
  segment、174,720 条 `DIRECT_GEMM`，总命令由 564,528 降至 **372,312**；composition
  SHA-256 为 `e86ffb2cab9e1be144ca3123f7456703bd2deabc9a89de0acee91aec8f275fe7`。
- 输入“你好”的 staged 首 token 为 **108386（“你好”）**，与官方 AWQ oracle 完全一致。
  最终周期为 **39,621,216 cycles**，其中 DMA active 38,747,616、Matrix MAC active
  698,880；100 MHz 等效 **2.524 token/s**，通过 40,000,000-cycle 自动门禁。
  `qwen25_awq_cmodel_decode.py` 默认精简 JSON，并在 token 不一致或周期超限时返回非零，
  `--verbose-diagnostics` 可按需输出逐 Linear 量化误差。
- 该结果仅验收全部 decoder Linear 的静态 NPU 命令数据面。prefix KV、RMSNorm、RoPE、
  attention、SwiGLU、KV 更新和 `lm_head` 仍由 AWQ oracle 衔接，后续必须完成整图 CModel
  与 SoC 首 token，不能把本阶段的 2.524 token/s 作为完整模型结果。

### DDR→L1 128-beat burst 与 Qwen2.5 带宽余量

- 将 DMA 对齐 DDR→L1 快路径的最大 burst 从 64 个 64-bit beat 扩展为 **128 beat / 1 KiB**。
  `burst_beats_minus1` 的合法上限和 inline 缺省值同步改为 127；datapath、controller 与
  system-to-L1 stream 的 beat 计数器扩为 8 bit。MIF/AXI 仍保持单事务、单 ID 和 4 KiB
  边界拆分，写路径不变，因此没有引入乱序返回或额外 outstanding 状态。
- DMA RTL 定向回归对同一 8 KiB 数据逐 byte 校验：16-beat 基线为 64 笔事务、4,199
  cycles；128-beat 为 8 笔 `ARLEN=127`、3,247 cycles，减少 **952 cycles（22.67%）**。
  独立 stream 回归覆盖完整 128 beat，在第 17 拍注入 `SLVERR` 后仍 drain 全部返回，
  正确写入其余 127 beat。Verilator 编译无新增宽度报警。
- CModel 同步采用 128-beat 上限。1,024-byte 对齐 copy 从两个 64-beat transaction 变成
  一个 128-beat transaction；`ddr_read_latency=5` 时 stream ledger 为 134 cycles。
  `make -C cmodel test` **43/43** 通过。
- 相同正确 token 108386、相同 372,312 条 Qwen2.5 AWQ Linear 命令下，周期从
  39,621,216 降至 **34,247,952**，DMA active 33,374,352；stream transaction 从
  431,424 降至 **224,760**，100 MHz 等效由 2.524 提升为 **2.920 token/s**。
  这为尚未接入的 INT4 `lm_head`、Complex 算子和 SoC 控制开销释放约 537 万周期，完整
  模型仍须以 50,000,000 cycles/token 的 SoC 门禁验收。
## 2026-09-10：Qwen2.5 tied LM Head 离线 W4A8 与 CModel 首 token

- Qwen2.5 AWQ 检查点中的 168 个 Decoder Linear 已经是 affine INT4 AWQ，tied
  `lm_head.weight` 仍以 `[151936,896]` FP16 保存。compositor 新增纯编译期转换：按
  AWQ 的 128 个 K 元素分组、逐输出通道计算对称 scale，将权重转换为 signed
  `-7..7` 并用 UINT4 code/zero-point 8 表示，随后复用 Matrix W4A8、INT32
  partial 和 MQR1 重量化通路。运行时不执行 FP16 LM Head，也不动态计算量化参数。
- 静态制品现在包含 **169 个 Linear、3,216 个 segment、241,192 个 Direct Matrix
  command**；W4 权重 246,980,608 byte，MQR1/bias 参数 48,133,120 byte。输入
  “你好”的一轮真实 CModel final-position 验证输出 token **108386（“你好”）**，与
  官方 AWQ oracle 完全一致，证明新增 LM Head 没有改变首 token top-1。
- 加入完整词表投影后的测量为 **47,312,048 cycle，2.1136 token/s@100 MHz**：读取
  295,360,384 byte，stream read 45,008,388 cycle、311,090 transaction，Matrix
  MAC active 964,768 cycle。该结果没有达到 40,000,000-cycle CModel 门槛，因而
  `qwen25-cmodel-first-token` 继续返回失败；它是可复现的性能缺口而不是通过记录。
- 本阶段仍由官方 AWQ oracle 提供 prompt prefix KV、Embedding、RMSNorm、RoPE、
  Attention、Softmax、SwiGLU 和残差语义，故不能称为完整 NPU token。下一阶段先用
  双窗口/长 burst 流水隐藏每个权重 panel 的 DDR 首拍空洞，再将这些非 Linear
  节点逐项替换为静态 Complex/Matrix 指令。

## 2026-09-10：DDR→L1 256-beat AXI4 burst

- 将对齐 DDR→L1 快路径的最大 burst 从 128 扩展至 AXI4 允许的 **256 beat / 2 KiB**。
  描述符仍以 8-bit `ARLEN` 形式保存 255，内部剩余拍数和 CModel 配置字段扩展为 9/16
  bit，从而能够准确表达 256，且继续按 4 KiB 边界拆分事务。
- 8 KiB RTL 定向回归中，16-beat 基线为 4,199 cycles；256-beat 路径为 4 笔
  `ARLEN=255` 事务、**3,179 cycles**，相对基线减少 1,020 cycles。错误 drain 回归完整
  接收 256 拍并在注入错误后禁止错误拍写入 L1。
- `make -C rtl/engines dma` 通过，`make -C rtl control-test` 通过，CModel **43/43**
  通过；协议规范、inline 缺省值和周期模型已同步更新。模型级收益在后续权重面板合并
  后单独记录，避免把微基准结果冒充完整 token 性能。

## 2026-09-10：Qwen2.5 AWQ segment 连续权重面板

- 编译器将一个 segment 内所有输出 tile/K-group 的 INT4 权重按执行顺序预排成连续
  镜像，先用一条大 DMA 装入 L1，再由各 Matrix 指令按静态 L1 偏移读取。每个 group
  一次小权重 DMA 被消除；segment 在 255 个依赖事件限制下重新装箱，从 3,216 段减至
  **1,171 段**，命令从 515,617 条减至 **273,551 条**。
- 输入“你好”的 staged 首 token 仍为 **108386（“你好”）**，与官方 AWQ oracle
  完全一致；真实 layer0 q_proj segment 整数参考回归及 compositor 测试 **8/8** 通过。
- 完整 169 Linear（含 W4A8 lm_head）周期由 47,312,048 降至 **42,535,200**，100 MHz
  等效由 2.114 提升到 **2.351 token/s**。读取量仍为 295,360,384 byte，stream 事务
  从 311,090 降到 **164,606**，stream 周期为 41,199,804。
- 当前结果保持正确但尚未通过 40,000,000-cycle 门槛。64-bit 总线传输数据本体已需
  36,920,048 拍；剩余差距主要来自 256-beat 上限下每笔事务的首响应空洞，后续通过
  多事务在途读窗口隐藏该延迟。

## 2026-09-10：Qwen2.5 MQR1 双窗口流水与 CModel 2.5 token/s 门禁

- 对称 INT8 activation 的 zero point 固定为 0，此时 affine 校正公式中的
  `activation_zero_point * weight_sum` 恒为 0。lowering 不再计算和保存无效的
  `weight_sum`；没有 bias 的 Linear 也不再生成零 bias 镜像和 DMA，并让每个输出 tile
  的首个 K-group 以 `accumulate_c=0` 清零累加器，后续 group 继续累加。
- tied LM Head 在编译期按每个 segment 的 36 个输出 tile（576 个词表通道）共享一组
  对称 INT4 scale。每段的 7 个 K-group 因此只需 7 条 MQR1 记录，参数镜像由
  48,133,120 byte 降至 **34,022,400 byte**；共享范围与 segment 边界严格一致，导出时
  逐 byte 检查同段各 tile 的记录相等。首 token 仍与官方 AWQ oracle 一致；更长生成的
  质量仍需在完整图接通后另行回归。
- 普通 AWQ Linear 将 4 KiB profile 区划分为两组各 10 条 MQR1 记录。Matrix 消费当前
  profile bank 时，DMA 可向另一个 bank 预取下一批记录；同一 bank 再次覆盖前显式等待
  上一批 Matrix 完成。Matrix 命令仍保持有序，跨引擎依赖由两路 event 表达，没有修改
  CModel 周期计数或假设尚未实现的 AXI outstanding。
- 完整静态 Linear 包包含 **169 个 Linear、1,184 个 segment、241,192 条 Matrix 命令**，
  composition SHA-256 为
  `975861bebee48396968af307f1600f5c3958a8931fa6681295dad27ede9a98d7`。compositor 与真实
  segment CModel 回归 **9/9** 通过。
- 输入“你好”完成一轮 CModel final-position token：输出 token ID **108386**、文本
  **“你好”**，与官方量化模型 oracle 完全一致。总周期由 40,409,470 降至
  **39,748,894 cycles**，100 MHz 等效 **2.516 token/s**，通过 40,000,000-cycle
  门禁；DMA active 39,217,574 cycles、Matrix MAC active 964,768 cycles，二者的重叠
  已反映在总周期中。
- 当前门禁覆盖 168 个 Decoder Linear 和 W4A8 LM Head。Embedding、RMSNorm、RoPE、
  Attention/Softmax、SwiGLU、残差和 KV cache 仍由官方 AWQ oracle 提供衔接数值，因而
  该结果是完整 Linear 数据面的正确 token，不是完整 NPU 图或 SoC token。SoC 的
  50,000,000-cycle 门禁必须在这些节点全部静态指令化并由裸机执行后单独验收。

## 2026-09-10：Qwen2.5 grouped AWQ Matrix 与 RTL SoC 2 token/s 门禁

- Direct Matrix 的 payload bit4 在 `requant_profile != 0` 时表示 grouped AWQ requant。
  一条指令可连续处理 2～10 个 K=128 group，逐组读取对应 MQR1 profile，在阵列内部
  保留累加精度，只于最后一组完成重量化和 compact-C 写回。旧的 profile=0 Q4 partial
  合同保持不变。编译器据此把 Matrix 命令从 241,192 条降至 **32,536 条**，169 个
  Linear 从 1,184 个 segment 降至 **436 个**，总 NPU 指令为 **84,397 条**；composition
  SHA-256 为 `2d8f1cb4631e34833219dc0fabd5e94f4ceced865e26db5370b92e2bab090079`。
- 输入“你好”的 CModel 完整 Linear 数据面输出 token **108386（“你好”）**，与官方
  AWQ oracle 一致。实测 **39,635,221 cycle**，即 **2.5230085 token/s@100 MHz**，
  通过 40M 周期门禁。该结果覆盖 168 个 Decoder Linear 和 W4A8 LM Head；非 Linear
  节点仍使用 oracle 捕获的 INT8 输入，不能写成全模型算子已完成硬件化。
- Scheduler 新增独立 event-table clear，436 个 segment 之间不再 soft reset。Program
  Sequencer 修复 abort/完成同拍冲突，Scheduler 阻止同一任务重复 completion。完整
  control 回归、Direct Matrix grouped-requant RTL 定向测试和 CModel 43/43 回归通过。
- Complex `ARGMAX` 新增 `matrix_tiled_c` 输入布局标志，按每个 64-byte Matrix tile 中
  前 16 个有效 INT8 元素直接读取 151,936 个 LM Head logits。SoC package 删除 149 次
  DMA PACK，只生成 3 个程序、594 条 ARGMAX 指令；CPU 最终只读取一个 token ID。
- RV64 裸机程序在完整 Verilator SoC 上依次执行 436 个 Linear 程序和 3 个 ARGMAX
  程序，输出 `token_id=108386 expected=108386`。应用实测 **49,660,750 cycle**，即
  **2.0136627 token/s@100 MHz**，通过 50M 周期门禁；测试台结束于 49,672,790 cycle。
  最终计数为 DMA 51,861、Matrix 32,536、Complex 594，NPU session active
  48,823,879 cycle（98.29%），任一 NPU 引擎 active 47,691,466 cycle（96.01%），
  Matrix L1 stall 为 0。
- 新增 `qwen25-soc-staged-package` 和 `qwen25-soc-first-token` 作为可复现入口，默认分别
  执行 40M CModel 与 50M SoC 周期门禁。当前 SoC package 仍用 oracle 捕获 Embedding、
  RMSNorm、RoPE、Attention/Softmax、SwiGLU、残差和 KV cache 的 Linear 输入；动态
  causal mask、KV 状态和多 token 对话仍是下一阶段工作。

## 2026-09-10：Qwen2.5 全算子 CModel 周期计数修正

- `npu_tvm_runtime_invoke()` 每次调用前执行 soft reset，底层性能计数因此只保留当前
  调用。旧实现只在 1514 次非 Linear 调用全部完成后读取一次计数器，少算了前 1513 次
  调用。`FullCModelOperators` 现于每次调用返回后累加计数，并按 RMSNorm、RoPE、
  Attention Matrix、Softmax、残差、SwiGLU 和 Argmax 分组输出。
- 输入“你好”、使用官方 prefix KV 的最终位置仍输出 **108386（“你好”）**，功能结果
  未改变。DDR 首响应延迟设为 6 cycle 时，169 个 Linear 为 36,493,438 cycle，全部
  非 Linear 调用为 45,102,139 cycle，总计 **81,595,577 cycle，即 1.225557
  token/s@100 MHz**。因此旧的 2.5149 token/s 只统计了 Linear 和最后一次 Argmax，
  不能作为全算子性能结果。
- Attention QK/PV 的 672 次独立 Runtime 调用耗费 39,974,592 cycle，占全算子周期
  48.99%；全部 DMA active 合计 81,352,064 cycle，占总周期 99.70%。后续必须按层合并
  多 Head Attention，并让 Linear 与非 Linear 中间结果留在 L1 连续消费，单独调节 PE
  数量不能解决当前性能问题。
- 完整 30-token prompt 的 Linear 下限为 1,094,803,140 cycle，最终输出 102056“如果你”，
  未匹配官方 108386“你好”。该次 prompt 测试发生在计数修正前，完整非 Linear 周期需
  重测；正确性修复先定位逐位置、逐层和逐 Head 的 KV/Attention 首个超差点。
- 新增 `docs/logs/Qwen2.5-0.5B计算耗时与性能缺口分析.md`，记录 CModel、staged SoC 的实测
  周期、占比、2.7/2.1 token/s 差距，以及 8-PE、1536 KiB L1 和减少 30% DMA 的计算
  收益与实施条件。

## 2026-09-10：8 PE、1536 KiB L1 与 Qwen2.5 分组 GQA 复用

- 统一 Matrix/Vector 阵列由 16 个物理 PE 改为 **8 个物理 PE**，保留每 PE 的 16 个
  INT4 乘法叶。逻辑 16-lane step 分为低、高两个连续物理 phase，32 个 accumulator
  context 保存两组逻辑 lane；上半 enable mask 为空时跳过高 phase。100 MHz 理论峰值
  为 INT4/INT8/INT16 **25.6/6.4/1.6 GOPS**。
- 真实 L1 回归的 M=1、N=16、K=511 INT4 命令为 149 cycle，32 个逻辑 step 对应
  64 个连续物理 slot，physical steady occupancy 为 **100%**，L1 wait 为 0。Direct
  Matrix 的 INT4/INT8/INT16/W4A8/Q6、尾块、累加、重量化和 backpressure 回归通过。
- L1BUF 容量由 1024 KiB 扩为 **1536 KiB**，保留 16 个 1R1W bank。物理 L1、DMA、
  top-level client、Driver、CModel 和编译器目标容量同步到 21-bit 地址；DMA 定向测试在
  `0x100200` 和 `0x100300` 覆盖高 512 KiB。inline Matrix/Vector/Complex local
  reference 仍为 20-bit byte address，高窗口目前供 DMA 驻留及允许跨 1 MiB 边界的
  Direct panel 使用，后续用 local-address page 配置开放任意高窗口计算张量。
- Qwen2.5 的 14 个 Query Head 按两个 KV Head 分为两组。每组 7 行 QK 只装入一次 K，
  每组 7 行 PV 只装入一次 V，行间保持独立 activation scale。QK/PV Matrix 调用由
  672 次降为 **96 次**。
- 输入“你好”、使用官方 prefix KV 的全数值 CModel 输出仍为 **108386（“你好”）**。
  总周期由 81,595,577 降为 **48,023,109 cycle**，100 MHz 等效由 1.225557 提升为
  **2.082331 token/s**。DMA active 由 81,352,064 降为 **47,100,800 cycle**，减少
  **42.10%**，超过 30% 专项目标；但仍占总周期 98.08%，尚未通过 2.7 token/s 的
  37,037,037-cycle CModel 门限。

## 2026-09-10：Qwen2.5 Decoder INT16 中间输出与完整 prompt 正确性

- 168 个 Decoder Linear 继续使用 AWQ INT4 权重和 INT8 activation 乘法，但将投影结果
  改为 INT16 写回；后续 Matrix 输入前再按编译期 scale 重量化为 INT8。LM Head 仍保持
  INT8 tiled logits，因此 Argmax 布局和词表路径不变。新制品
  `qwen25_awq_w4a8_composition_v7` 包含 168 个 INT16 Linear 和 1 个 INT8 LM Head，
  SHA-256 为 `e84c70617cc59023ca0c81aba4b3c8909eaf80761a24d03d86f5aae784337b94`。
- CModel stream runner 支持按 segment 元数素数读回 INT8 或 INT16，并按 Matrix 64-byte tile
  布局提取有效 lane。compositor 与真实 segment CModel 回归 **9/9** 通过。
- 使用 30-token 官方 chat template 完整处理输入“你好”，CModel 自行生成每个位置的
  Q/K/V、KV cache、Attention、MLP 和残差状态，最终输出 token ID **108386**、文本
  **“你好”**，与官方 AWQ Python oracle 一致。旧 INT8 中间输出在同一测试中会误出
  102056“如果你”，说明该修改消除了 prompt 内的累计重量化偏差。
- 完整 prompt 的 Linear 周期为 1,113,865,260，非 Linear 周期为 308,943,594，
  TTFT 合计 **1,422,808,854 cycle / 14.228 s@100 MHz**。当前正确性路径对每个 causal
  位置逐次运行 M=1 图，权重重复读取 30 次；下一步使用 M>1 分块 prefill 复用权重。

## 2026-09-10：Qwen3.5-0.8B Gated DeltaNet 静态计划与性能下界

- 新增 `qwen35_native_npu_planner.py`，直接读取官方嵌套 `text_config`，校验
  24 层中 18 层 Gated DeltaNet 和 6 层 Full Attention，生成 context=1/4096 的静态
  NPU operator inventory 和 DDR 周期下界。规划器单测 **3/3** 通过。
- 精确计数为 752,393,024 个文本 Decoder 参数。每层 Gated DeltaNet 递推状态为
  `16×128×128=262144` 元素，18 层 FP32 常驻容量为 18,874,368 byte；每个
  token 必须读取和写回，不能因线性 Attention 而忽略该流量。
- 现有 MQR1 + FP32 state 的短上下文理论上限仅 **1.649 token/s**。新规划的
  32-byte `CQ32` 记录以共享指数、16 个 INT8 scale mantissa 和 16 个打包 INT4
  zero point 保留 affine 量化，再配合 INT8 per-row-scale GDN state，理论上限为
  **2.009 token/s**；4K 时计入 25,165,824 byte Full Attention KV 读取后为
  **1.889 token/s**。这些只是无仲裁和无空泡下界，状态压缩必须先通过真实权重
  逐 token 正确性验证。
- 新增 `docs/Qwen3.5-0.8B-INT4与GatedDeltaNet部署设计.md`，记录递推公式、
  精确流量、硬件宏操作、`CQ32` 格式和 2/1.8 token/s 验收顺序。

## 2026-09-10：Qwen2.5 staged SoC 稀疏轮询与会话配置复用

- 裸机程序只在首个 segment 配置完整 NPU 全局地址、L1 参数范围并启动 Core。后续
  segment 在前一程序完全排空后仅更新 INPUT、WEIGHT、WORK 三个可重定位根地址。
- Program 完成状态在 `PROGRAM_CLEAR` 前保持为电平，等待循环改为每 256 cycle 查询
  一次，避免 CPU 对状态寄存器的高频读取持续占用共享互连。
- 8 PE、INT16 Decoder staged SoC 的 token 仍为 **108386（“你好”）**。应用周期从
  50,994,610 降至 **50,549,677 cycle**，减少 444,933 cycle（0.8725%），100 MHz
  等效性能由 1.960991 提升至 **1.978252 token/s**。DMA/Matrix/Complex 完成数保持
  51,861/32,536/594；该优化尚未达到 2.1 token/s 的 47,619,048-cycle 门限。
- 本测试仍是 oracle activation staged 回放，只能度量控制与数据通路，不能代替从
  prompt、KV 状态连续执行完整数值图的 SoC 功能验收。

## 2026-09-10：Program Sequencer 八命令突发取指

- Program Sequencer 将连续 cmd128 合并为最多 8 条命令、16 个 64-bit beat 的 MIF
  burst；尾段按真实剩余命令数缩短，并在 4 KiB 边界前截断。命令仍按原顺序提交，
  `SET_WEIGHT_WINDOW`、`SET_KV_WINDOW` 和 `EVENT_REARM` 的任务排空屏障语义保持不变。
- abort 和 MIF error 会继续接收并丢弃当前 burst 的剩余 beat，随后才报告终止；响应 ID
  逐 beat 校验。定向测试覆盖 1032 条命令与 ID 回绕、跨页尾段、burst 中 abort 和
  burst 中存储错误；完整 control 回归通过。
- 8 PE、INT16 Decoder staged SoC 输出仍为 token **108386（“你好”）**。应用周期由原始
  50,994,610 降至 **49,733,617**，减少 1,260,993 cycle（2.4728%），100 MHz 等效
  **2.010697 token/s**；测试台结束于 49,745,675 cycle。AXI 读请求由 265,518 降至
  **191,503**（减少 27.88%），读 beat 保持 35,293,262，证明收益来自合并命令短请求，
  没有删减模型数据。
- 当前实现按批次完成取指后再提交，尚未让取指生产者与命令消费者并行。下一步使用双 bank
  或环形 FIFO，在消费当前批次时后台预取下一批；本结果仍是 staged activation 性能
  微基准，不能代替完整数值图和连续三轮会话验收。

## 2026-09-10：8 PE 利用率与 DMA-Matrix 重叠遥测

- Direct datapath 已有的 `compute_window_cycles`、`active_step_cycles`、`active_pe_slots` 和
  `available_pe_slots` 从 Direct engine 贯通到 Matrix engine、Matrix/Vector context 和
  NPU top。SoC 测试台在每条 Matrix 完成时累加单任务计数，避免下一任务 `accum_clear`
  清零后丢失历史值；同时逐周期累计 DMA 与 Matrix 同时 active 的交集。
- 2,000,000-cycle SoC 烟测在 1,000,000 cycle 采样到 707 条 Matrix：compute window
  22,624 cycle、logical active step 11,312 cycle、active/available PE slot 均为 180,992，
  因而 8 PE 物理 slot 占用率为 **100%**；DMA-Matrix 重叠为 662,693 cycle。logical
  step 比例为 50%，对应一个 16-lane 逻辑 step 在 8 PE 上使用两个连续 physical phase，
  不能解释成 50% 气泡率。
- SoC C++ telemetry 在分层、周期进度、PASS 和 TIMEOUT 行输出以上原始计数。有效非 padding
  MAC 利用率仍需结合编译器的 M/N/K 逻辑尺寸计算，不能用补零后的 PE issue 数虚高。
  Direct-array 全 dtype、W4A8/grouped requant 和 backpressure 回归通过；SoC lint/build
  通过，lint 剩余告警来自同步的 Alkaid CPU RTL 基线。

## 2026-09-10：Program Sequencer 后台生产/消费 FIFO

- Program Sequencer 的 MIF reader 与命令 dispatcher 拆为独立状态机。reader 向
  16-command 环形 FIFO 以最多 8 条 cmd128 的 burst 持续补充，dispatcher 同时向前端
  提交；调度器 backpressure 不再停止下一批命令取指。尾批、4 KiB 边界、控制屏障、
  command ID 回绕、abort 和 MIF error drain 均由定向回归覆盖，完整 control 回归通过。
- 8 PE、INT16 Decoder staged SoC 仍输出 **108386（“你好”）**。应用周期由仅批量取指的
  49,733,617 降至 **49,702,529 cycle**，100 MHz 等效 **2.011970 token/s**；收益为
  31,088 cycle（0.0625%）。AXI 请求/beat 为 191,503/35,293,262，说明主要短请求已由
  上一轮 burst 合并，本轮只隐藏剩余的取指等待。
- active/available PE slot 为 8,329,216/8,329,216，即物理 8 PE 发射利用率 **100%**；
  active-step/compute-window 为 520,576/1,041,152，对应 8 PE 执行 16-lane step 的两个
  phase。Matrix active 占应用周期 70.54%，DMA-Matrix 重叠占 Matrix active 82.59%。
  本轮没有降低 PE slot 利用率，但距 2.1 token/s 门限仍差 2,083,482 cycle。
- 本结果仍是 staged activation 微基准。下一项主优化是由编译器将逐 tile 权重 DMA 合并
  为约 128 KiB resident block，并用两个 L1 bank 交替预取；完整数值图三轮会话仍需单独
  验收。

## 2026-09-10：SoC NPU program completion 中断与 WFI 等待

- 裸机 SoC 平台新增 NPU program completion 中断接口。NPU 汇总中断继续使用 PLIC
  source 12；启动时清除旧状态并打开 done/exception/error，程序 launch 前取得 sequence
  ticket，CPU 进入 `WFI`。Machine external ISR 直接读取并 ACK `IRQ_STATUS`，随后由
  `PROGRAM_STATUS` 校验整段 command 的 submitted/completed/error 终态。中断只负责唤醒，
  不替代硬件 program 完成状态。
- 最小启动 trap 现保存全部 caller-saved RV64 寄存器，允许 ISR 返回后以 `mret` 恢复被
  中断代码。Qwen2.5 staged 应用默认采用该路径，同时保留编译期开关用于与 256-cycle
  稀疏轮询做同一 RTL、同一 package 的 A/B。
- 单 segment 实测 170 条命令完成后恰好产生 1 次 program IRQ，应用周期为 86,766；
  8 segment 连续 arm/ACK/WFI 实测 1,304 条命令、8 次 IRQ 全部完成，输出物理 PE slot
  为 **110,592/110,592（100%）**。DMA/Matrix 完成数为 872/432，说明中断切换没有丢失
  command 或破坏阵列利用率。
- direct-MMIO ISR 的 8-segment 应用周期为 **617,331**，比通用 driver callback 版本
  618,597 少 1,266 cycle；同条件稀疏轮询为 615,691 cycle，中断仍多 1,640 cycle，约
  205 cycle/segment。另一方面 600k-cycle 采样中 retired CPU instructions 从轮询的
  423,146 降至约 340.9k，减少约 **19.4%**，CPU 等待期可完全休眠。当前 439 个小程序
  会放大 ISR 固定成本；需结合 resident weight block 和 program/segment 合并后再做完整
  token 周期验收。

## 2026-09-10：Matrix grouped AWQ 中间结果连续重量化

- `DIRECT_GEMM` 的 grouped W4A8 路径原来按照 INT32 最终输出的分块规则处理每个
  中间 AWQ group：16 列结果被拆为 8 个 pair，每个 pair 发射后都等待六级 MQR1
  pipeline 排空，再经过一次 store 状态。中间 group 实际只更新内部
  `prior_result_q[0:15]`，不会写 L1，因此这七次重复排空没有数据依赖。
- 控制器现在把中间 group 的 8 个 pair 连续发射到现有 32-lane MQR1 pipeline，只在
  最后一拍后排空一次；最终 group 仍按输出 dtype 原有规则分块和写回，指令、descriptor
  和 MQR1 ABI 均未改变。pipeline 没有输出 backpressure 接口，响应保持固定延迟、同序、
  每周期一拍；控制器以 response count 关联 pair。
- 定向测试使用不同列数据逐列检查首个中间 group 的 16 个 `prior_result_q`，并对
  K=256/896/1024/1280 的最终 16 列作严格 golden 比较。全部 Matrix dtype、W4、W6、
  requant、C accumulate、随机 panel 请求/响应背压和真实 L1 回归通过。无背压时每个
  最终 K=128 group 的计数均为 compute window 32 cycle、active step 16 cycle、
  active/available PE slot **256/256（100%）**。
- 无背压定向周期为：K896 **838→544**、K1024 **963→620**、K1280
  **1213→772**，每个中间 group 精确减少 49 cycle。Qwen2.5 v7 composition 含
  208,656 个中间 group，按命令逐项求和可减少 **10,224,144 Matrix state cycle**；
  SoC 端实际 token 收益仍取决于这些周期与 DMA 的重叠，不能直接等同于应用周期收益。
- `xc7a200tfbg484-3`、10 ns 时钟、0.2 ns uncertainty 的 Direct controller OOC
  `synth_design + opt_design` 结果为 **WNS +0.370 ns、TNS 0**，满足 100 MHz；资源为
  6,883 LUT、4,194 FF、22 DSP。新增逻辑只位于量化发射/响应 pair 选择控制，不进入 PE
  乘累加路径。

## 2026-09-10：Qwen2.5 静态全图 package 与多轮 KV session 契约

- 审计确认 `qwen25_soc_staged_package.py` 的 `Q25STG1` 记录为每个 Linear 保存
  `activation_offset/activation_bytes`，裸机应用在每段启动前把 INPUT root 指向对应的
  oracle activation。因此该路径即使执行全部 Linear、LM Head 和 NPU Argmax，也仍是
  activation replay。`qwen25_awq_cmodel_decode.py --full-cmodel-operators` 虽然让数值算子
  进入 CModel，但 embedding、逐层调用顺序、KV 的 NumPy 拼接和量化边界仍由 Python
  编排，不能直接作为静态裸机整图 image。
- 新增独立的 `Q25FUL1` package ABI。生成器只接受 position-specialized 的完整 token
  artifact，并强制校验 embedding、RMSNorm、QKV、RoPE、KV update、QK/Softmax/PV、
  residual、SwiGLU、LM Head 和 Argmax 均属于 NPU 覆盖；`activation_replay`、oracle
  activation、CPU tensor/float math 或每 token 大张量传输任一存在时立即拒绝。命令、
  embedding、AWQ weights、constants、tokenizer 和初始 KV image 进入同一个 64-byte
  对齐的 DDR package，位置表逐条记录命令 SHA-256、cycle 门限和 KV write slot。
- Qwen2.5 静态 full runtime 维持一个 session，不在 turn 边界重置 NPU 或 KV。每个 token
  只交接一个 32-bit input、启动并等待一个完整命令 image、读取一个 32-bit Argmax；
  只有生成 token 才立即触发 UART callback。KV ring 使用
  `slot = absolute_position % capacity`，满环后仅推进逻辑 retained-first，实际 K/V 写入
  必须由命令 image 完成，CPU 不读写 KV tensor。package header 和 position record 使用
  显式 little-endian 字节解码，避免依赖裸机编译器结构体 padding。
- 每轮验收接口同时采集 Matrix PE `active_cycles/issued_slots/occupied_slots` 的前后差值，
  runtime 以整数 ppm 报告槽位利用率，不在 RV64 裸机 token 路径引入软浮点。host runner
  已覆盖三轮、五个连续位置、capacity=3 的 wrap/sliding、逐轮 cycle、逐轮 PE 计数和
  UART turn/token index；新增 package/contract/runtime 定向回归共 **7/7** 通过。runtime
  另以 `rv64im_zicsr/lp64`、freestanding、`-Werror` 交叉编译通过，目标文件没有未解析的
  `memset` 或软浮点符号。
- 提交了三轮 24-token 与四轮 47-token 的 greedy oracle contract。四轮 Python GPU 与
  C++ AWQ 日志逐 token 一致；但历史日志没有保存四个输入 prompt，故该 contract 明确
  标为 `runnable_prompt_tokens=false`，只能校验输出 trace，不能冒充可重放输入。三轮日志
  保存了 prompt 文本，已按已记录 SHA-256 的官方 tokenizer 固化每轮增量 token IDs；第二、
  三轮增量的首 token 分别是上一轮尚未被模型消费的最终输出 87026、102064，随后才是
  assistant 结束标记和新 user prompt，避免在持久 KV session 中丢失轮末 token。该
  contract 可直接展开为 **81** 次连续 token-image launch，其中 24 次结果进入 UART；
  三轮分别需要 37、23、21 个 position program。
- 当前尚无满足 `Q25FUL1` 门禁的 Qwen2.5 完整静态 cmd128 producer，也没有真实 full-token
  SoC 首 token 或多轮周期。因此已有约 2 token/s 的 staged SoC 数据与 48,023,109-cycle
  full-operator CModel 数据都不作为本路径的性能通过。下一里程碑依次是：生成 position 0
  的完整 image 并在 CModel/SoC 对齐 token 108386；覆盖完整 prompt 和同 session 后续
  position；固化可重放三轮 prompt delta；最后在 timed SoC 上逐轮报告 token、cycle、
  PE 槽位利用率，三轮平均达到 2 token/s 后再扩大到四轮。

## 2026-09-10：Qwen2.5 AWQ 权重与重量化参数块驻留

- `DIRECT_GEMM` 在保持 W6 bit5 语义不变的前提下，复用 M/N 字段原先恒零的高位，
  将重量化 profile 从 6 bit 扩展到 10 bit：`profile[9:8]=payload[37:36]`、
  `profile[7:6]=payload[31:30]`、`profile[5:0]=payload[11:6]`。旧命令高位为零，
  因而保持原有 64-profile 编码兼容。assembler、driver、inline RTL/CModel 与测试采用
  相同编码；W4A8 grouped K 上限提高到 4864，即单命令最多连续处理 38 个 AWQ group。
- L1 软件布局调整为 64 KiB parameter 区、A 基址 `0x10000`、双 weight block 基址
  `0x14000`、output 基址 `0x60000`。编译器把相邻 tile 的权重按不超过约 128 KiB
  合并，并把对应 MQR1 records 合并到 profile block；两套 block 交替预取，当前 block
  的 Matrix 已开始后才提交下一 block DMA，避免整层数据预装。
- Qwen2.5 v9 composition 从 84,397 条命令降至 **32,613**：weight DMA
  **28,504→2,160（-92.42%）**，MQR1 DMA **23,116→1,708（-92.61%）**，
  `DIRECT_GEMM` **32,536→28,504**。模型数据读字节不删减；变化来自连续块合并和
  down projection 的 K=4864 单命令调度。
- staged CModel 输出 token **108386（“你好”）**，38,582,667 cycle，等效
  **2.591837 token/s**。8 PE、INT16 Decoder staged SoC 也输出 token 108386，应用
  **46,484,238 cycle，即 2.151268 token/s@100 MHz**，首次低于 2.1 token/s 的
  47,619,047-cycle 门限。SoC telemetry 为 DMA/Matrix/Complex 完成
  4,109/28,504/594，AXI read request/beat 145,628/35,189,694，DMA active
  38,647,399 cycle，Matrix active 34,819,432 cycle，二者重叠 28,433,321 cycle。
- 本轮暴露出 grouped 命令性能计数在每个内部 128-K group 的 `accum_clear` 上清零，
  SoC 原始 `7,297,024/7,297,024` 只累计各命令最后一个 group，不能代表整 token 的
  绝对 PE slot。由 composition 精确推导共有 241,192 个内部 group，期望 active/
  available slot 为 **61,745,152/61,745,152**，有效 MAC 为 **493,961,216**，且本模型
  所有 Matrix M/N/K 均无需 padding。计数清零语义将由独立、经回归的 telemetry 修改
  修复，不能用当前绝对计数虚高或低估利用率。
- 上述仍是 oracle activation staged 性能验收，证明 resident DMA 调度与硬件数据通路
  正确且跨过单 token 周期门限；它不替代从 prompt/KV 状态连续执行完整数值图的三轮会话
  验收。

## 2026-09-10：Direct 命令内跨 group PE 遥测累加

- Direct datapath 原来用 `accum_clear` 同时清 PE accumulator 和四个性能计数器。grouped
  W4A8 每进入一个 K=128 group 都必须清 accumulator，因此任务完成时只保留最后一个
  group 的 `compute_window`、`active_step`、`active_pe_slots` 和 `available_pe_slots`。
- 新增 datapath 内部 `perf_clear`，仅由 Direct task 或 array uop 的真实 valid/ready 握手
  触发。`accum_clear` 继续逐 group 清 accumulator、operand 和 A-cache response/credit，
  计算控制、数据路径和公开指令 ABI 均未改变。特别保留 A-cache credit 的逐 group 清零，
  避免把观测逻辑修改传播到供数功能。
- 严格 grouped golden 与随机 panel backpressure 回归通过。无背压时 K256/896/1024/1280
  分别累计 512/1,792/2,048/2,560 个 active slot，均与 available slot 相等。与 38-group
  K4864 支持组合验证时，单命令得到 compute window 1,216、active step 608、
  active/available slot **9,728/9,728（100%）**；最终 16 列输出逐列一致。
- Qwen2.5 v9 包含 K896×27,160 和 K4864×1,344，共 241,192 个内部 group。修正后的整
  token 预期为 compute window 7,718,144、active step 3,859,072、active/available slot
  **61,745,152/61,745,152**。旧值 7,297,024 等于 28,504 条命令各保留 256 slot，不能
  用作全模型 PE 工作量；其 100% 比例方向正确，但统计覆盖范围不完整。
- 完整 Direct engine 在 `xc7a200tfbg484-3` 上以 10 ns 时钟、0.2 ns uncertainty 执行
  OOC `synth_design + opt_design`，结果为 **WNS +0.355 ns、TNS 0**，满足 100 MHz。
  `perf_clear` 只进入 64-bit 观测计数器的同步清零端，不进入 Matrix 计算或供数关键路径。

## 2026-09-10：Qwen2.5 首个无 activation replay 数值垂直切片

- `qwen25_static_vertical_slice.py` 固化 calibration profile，将 151,936×896 的 embedding
  在编译期量化为 INT8 常量表。每 token 运行时仅由 CPU 写入 4-byte token ID；NPU
  `GATHER_ND` 取得 896 元素 embedding，八个 sliced `NORM` phase 完成 layer-0 input
  RMSNorm，输出直接驻留在现有 AWQ layer-0 q_proj 的 L1 input 地址。原 q_proj
  `activation_dma` 已从图中删除，q_proj 第一条 bias DMA 显式等待 Norm 最终 phase；运行时
  没有 host 动态量化、896 元素 activation 搬运或 CPU 浮点计算。
- 真实“你好”ChatML prompt 的最后位置 **position=29、token=198** 已完成 CModel 数值门禁。
  整个图为 **179 条 cmd128、2,864 byte、95,203 cycle**，其中 core active 95,203、DMA
  active 92,872、Matrix MAC active 14,336。对官方 AWQ checkpoint 的 FP32 参考，Norm
  cosine 为 **0.9996908307**、RMSE **0.002683354**、最大绝对误差 **0.007175297**；q_proj
  cosine 为 **0.9999997616**、RMSE **0.005772065**、最大绝对误差 **0.032438278**。
  `qwen25_static_vertical_validate.py` 会验证所有生成 artifact 的 SHA-256、重建真实 AWQ
  数值参考并执行同一 CModel gate。
- 该 artifact 明确使用独立格式
  `transformer_npu.qwen25_static_vertical_slice.v1`，manifest 固定
  `whole_token_executable=false`、`activation_replay=false` 和
  `fail_closed_at=layer_0_k_proj`。因此它不能进入 `Q25FUL1` package，也不能宣称首 token
  108386、KV 连续会话或三轮性能已通过。下一缺口仍为同一 layer 的 K/V projection、RoPE、
  ring-aware KV update、attention、residual/MLP，以及后续 23 层和 LM Head/Argmax 的完整
  Event/L1 图；完成这些覆盖后才开始真实首 token 和三轮平均吞吐验收。

## 2026-09-10：layer-0 Q/K/V 投影保活

- 首个数值垂直切片继续接入 layer-0 K/V 两个完整 AWQ segment。三个 projection 只消费
  同一份位于 `0x1000` 的 NPU Norm 输出，不再重复执行或从 DDR 回放 activation。各 segment
  的 weight/work tensor 地址分别加入 composition 中的全局 artifact offset，因此 selector
  2/3 可直接绑定共享的 `weights.w4.bin` 与 `parameters.mqr1_bias_i32.bin` 根。
- compact-C 的 bias seed 与最终 INT16 输出必须整体保活。Q 使用
  `[0x50000,0x50e00)` 的 56×64-byte tile，K 使用 `[0x50e00,0x51000)` 的 8 个 tile，V
  使用 `[0x51000,0x51200)` 的 8 个 tile；K/V 文档中的 `bias_l1`、`output_i32_t*` 和
  `output_l1_t*` 分别统一平移 `0xe00`、`0x1000`。三段共享 weight L1 scratch，故当前依赖
  链明确按 Q→K→V 串行，避免下一段 DMA 提前覆盖前一段 weight buffer。
- position=29、token=198 的真实 CModel 图现为 **229 条 cmd128、3,664 byte、115,498
  cycle**，core active 115,498、DMA active 112,396、Matrix MAC active 18,432。官方 AWQ
  FP32 参考下，Q/K/V cosine 分别为 **0.9999997616 / 1.0000000000 /
  0.9998822808**，RMSE 分别为 **0.005772065 / 0.005668789 / 0.000578502**，最大绝对
  误差为 **0.032438278 / 0.020305634 / 0.001757015**。结构回归还校验三路输出地址互斥、
  activation DMA 删除和 projection 间依赖。
- artifact 格式升级为 `transformer_npu.qwen25_static_qkv_vertical_slice.v1`，仍固定
  `whole_token_executable=false`，并在 `layer_0_q_rope` fail-closed。当前数据只能证明
  embedding→Norm→Q/K/V 的真实数值链，不能证明 RoPE、KV cache、attention、完整 layer、
  首 token 或多轮吞吐。

## 2026-09-10：Qwen2.5 resident block 与 grouped 流水组合验收

- 在 v9 weight/profile resident block 上叠加 grouped AWQ 中间 8 pair 连续重量化后，
  INT16 Decoder staged SoC 继续输出 token **108386（“你好”）**。应用周期为
  **45,928,406**，测试台结束于 45,940,464 cycle；100 MHz 等效
  **2.177302 token/s**，比 2.1 token/s 门限保留 1,690,641 cycle 裕量。
- 相对只启用 resident block 的 46,484,238 cycle，本组合再减少 **555,832 cycle**，
  吞吐提高 **1.21%**。Matrix active 从 34,819,432 降至 **24,397,720 cycle**；
  其约 1,042 万 cycle 的内部收益大部分与 DMA 原有并行区重叠，所以应用周期收益小于
  Matrix 局部周期收益。DMA active 为 38,640,086 cycle，DMA-Matrix overlap 为
  18,649,608 cycle，占 Matrix active **76.44%**。
- 修正后的任务级 telemetry 精确得到 compute window **7,718,144**、active step
  **3,859,072**、active/available PE slot **61,745,152/61,745,152（100%）**，与
  28,504 条 Matrix 命令内 241,192 个 AWQ group 的静态解析完全一致。全 token 周期内
  物理 slot 占用率为 16.80%；493,961,216 个 MAC 均为非 padding 有效计算。
- DDR 仿真明确打印 `SOC_DDR_MODEL enabled=1 timing=1 banks=8 row_bytes=8192
  t_rcd=6 t_cl=6 t_rp=6 t_ccd=1`。最终 telemetry 为 accepted 33,207，DMA/Matrix/
  Complex 完成 4,109/28,504/594，AXI read request/beat 145,628/35,189,694，任一引擎
  active 45,206,046 cycle，NPU session active 45,551,132 cycle。精确日志为
  `.work/qwen25_profile_block_pipeline_telemetry_marker_v9_soc_exact.log`。
- 本结果验证的是同一官方 oracle activation 的 staged 性能包，只能证明静态命令调度、
  DDR/DMA、Matrix 与 argmax 数据通路达到门限。它没有从 prompt/KV 状态连续执行完整数值
  图，也没有完成保留 history/KV 的三轮对话，不能作为最终多轮 SoC 验收。

## 2026-09-10：layer-0 RoPE 与 ring-aware KV scatter

- compact-C projection 每 16 个 INT16 有效值占一个 64-byte tile，后 32 byte 是 padding。
  新图没有把该区域误当连续张量：先以 DMA `PACK` 将 Q/K/V 的 56/8/8 个 tile 按
  `segment_bytes=32, segment_stride=64` 去 padding，得到连续 896/128/128 元素 INT16。
  Q 与 K 随后分别按 14/2 个 head、每 head 64 元素执行 NPU `ROPE`；position=29 的
  split-half Q1.15 cos/sin 在编译期由 checkpoint `rope_theta=1e6` 固化，运行时没有 CPU
  三角函数或浮点计算。
- KV 使用 token-major、layer-major 的 256-byte record，单 token stride 为
  `24 layers × 2(K/V) × 256 = 12,288 byte`。position-specialized 常量保存
  `key_record=(position % capacity)×48` 和相邻 value record；一条 `SCATTER_ND` 以两个
  index 将连续 K-RoPE/V 写入相同物理 ring slot。本里程碑 capacity=1,024，总 KV
  **12,582,912 byte**，保持在一个 16 MiB GADDR window 内；更大 ring 需要 position
  program 显式切换 KV window，当前生成器会拒绝而不是静默越界。
- position=29、token=198 的真实图为 **250 条 cmd128、4,000 byte、126,474 CModel
  cycle**；core active 126,474、DMA active 122,972、Matrix MAC active 18,432。Q-RoPE
  对官方 AWQ FP32 参考的 cosine/RMSE/max error 为 **0.9999998212 / 0.005765360 /
  0.032608986**，K-RoPE 为 **1.0000000000 / 0.005775219 / 0.020980835**。CModel 回读
  ring slot 后，K record 与 NPU K-RoPE codes、V record 与 packed V codes 均逐 INT16
  完全一致。focused test 另覆盖 position 1025 在 1,024 ring 中回绕到 slot 1、record
  index 48/49，以及 position 0 的 identity coefficient。
- projection parameters、Norm/RoPE/index 常量已合并到 selector 3，KV ring 使用 selector
  4，与 `Q25FUL1` 的 embedding=1、weights=2、constants=3、KV=4 ABI 对齐。artifact 仍
  固定 `whole_token_executable=false` 并在 `layer_0_attention_qk` fail-closed；这些结果
  不代表 attention、完整 layer、首 token、SoC 或多轮性能通过。

## 2026-09-10：Qwen2.5 三轮长对话 CPU/Python 精度门禁

- 相同三轮中文 prompt、greedy、`max_new_tokens=341`、`max_context_tokens=1024` 下，C++
  AWQ affine CPU 与 Python GPU 官方 AWQ 路径的前两轮分别生成 61/83 token，逐 token
  完全一致。第三轮前四个 token 一致，从 index 4 开始出现 CPU `99461`、Python `20412`
  的首个分歧；Python 在 94 token 正常终止，CPU 达到 341-token 上限。
- 三轮实际 CPU/Python 生成总量为 485/238，均不超过 1,024-token 验证上限。后续 top-k
  复核确认首分歧为 FP16 并列附近的小差异，第三轮 index 4 允许 20412/99461 两个分支；
  tie 前仍以 Python trace 严格校验，分支后要求正常 stop 和语义/乱码检查。既有 CPU trace
  因达到 341-token 上限而未正常 stop，仍不能替代最终 SoC 会话证据。
- 详细 prompt、package/log SHA-256、分歧位置和逐层定位计划见
  `docs/logs/Qwen2.5三轮长对话量化精度核验.md`。当前 Q25FUL1 仍在 layer-0 attention QK 前
  fail-closed，因此该 CPU/Python 结果不构成 CModel 或 SoC 完整三轮已运行的声明。

## 2026-09-10：建立 LLM 量化推理统一记录

- 新建 `docs/logs/LLM量化推理优化.md`，统一记录 W4A8 发布基线、W4A4 使用条件、AWQ 仿射参数
  处理、三轮长对话门槛、首个分歧点检查项和跨模型实验计划。Qwen2.5、Qwen3 的专项记录继续
  保留原始数据，新文档作为 Qwen3.5 与后续模型共用的结论入口。
- 当前设计继续保留 4×4 叶乘法器。它同时服务 W4A4、W4A8、INT8 和 INT16；只有 4×8
  候选在相同吞吐、ABI、综合约束和多模型精度门槛下证明更优，才允许替换。

## 2026-09-10：Qwen2.5 跨后端 top-k 精度诊断

- CPU 与 Python GPU 对话后端增加环境变量 `QWEN_CHAT_LOGITS_TOPK=1..32`。启用后逐 token
  输出绝对 position、候选 token ID 和 logit；默认关闭，不改变正常生成或终端协议。
- 第三轮 index 4 的 Python GPU top-2 为 20412/99461，logits 均为 18.6875；CPU 对应值为
  18.6906796/18.6939945，只差 0.0033149。现有分叉属于 FP16 平局附近的参考后端精度差异，
  不能直接归因于静态 W4A8；严格逐 token 门槛仍保持未通过。
- “仅在最终 argmax 前把 CPU logits 转 FP16”的候选在第一轮 index 15 产生新分叉，已回退且
  未提交。后续需要对齐完整前向精度/算子次序，并继续以 Python 238-token trace 作为确定性
  CModel/SoC contract。

## 2026-09-10：Qwen2.5 三轮长会话可执行合同

- 将 Python GPU 原生 AWQ 的三轮中文 greedy trace 固化为可机读 oracle。三轮输出分别为
  **61 / 83 / 94** token，共 **238** token，均以 151645 结束；总生成上限为 **1,024**。
  三段 prompt delta 长度是 **46 / 33 / 29**，完整输入和 decode 需要 **343** 次连续
  token-image launch，覆盖 position 0..342。若输出用满 1,024-token 总上限，保留所有
  prompt/生成状态需要覆盖 position 0..1128，KV capacity 下限为 **1,129**。
- GPU oracle 日志 SHA-256 是
  `2f3e651838f4f64d54ed85aa82648c02c4840e5d5b4b7b430c1070d60146f0d3`。CPU AWQ trace
  的第一、二轮完全一致，第三轮共同前缀为 4，随后 CPU token 99461 与官方 GPU token
  20412 首次分歧；两者对应“已经”与“是”，Python FP16 logits 同为 18.6875，CPU 差
  0.0033149。CPU 日志 SHA-256 是
  `57bc9962a0f2c39d873b1d7c9c74e393a366a0b8ed5e3cb177bddf7b203e0d0c`。首 token 108386
  与 tie 前位置保持严格；第三轮 index 4 允许 {20412, 99461}。走 99461 分支后必须正常
  stop、保留完整 trace，并通过人工或规则语义检查与错误/乱码检查。
- `qwen25_full_session_validation.py` 要求完整 `Q25FUL1`、无 activation replay、同一
  persistent session、CPU 大张量字节为 0、连续 position 0..1128 和至少 1,129-token KV。
  每轮 trace 必须含 prefill/decode cycle、按 context length 的 token/s、KV 驻留/读/写字节、
  PE issued/occupied slots；首个分歧还必须保存 logits 和非空逐层 tensor checkpoints，
  未批准的高 margin 分歧仍 fail-closed。
  当前垂直切片会因 package 格式与 `whole_token_executable=false` 在运行前 fail-closed，仍停在
  `layer_0_attention_qk`，本项没有宣称完整 token、SoC 或性能通过。
- 验证器自行加入仓库根目录到 Python 模块搜索路径，可从仓库根目录直接运行，不再依赖调用者
  预先设置 `PYTHONPATH`；直接生成的计划确认 343 个连续 position 和 343-token KV 下限。

## 2026-09-10：Qwen2.5 对话参数防误用

- `qwen25-cpu-chat` 的参数变量是 `QWEN25_CHAT_ARGS`。目标现在检测命令行传入的
  `QWEN3_CHAT_ARGS` 并明确报错，防止用户设置 512-token/4096-context 后仍静默执行默认的
  1-token/64-context 配置。
- Qwen2.5 包不包含 Qwen3 thinking token，部署文档明确不再给该模型添加
  `--enable-thinking`；普通长对话继续使用 4096-token context。

## 2026-09-10：Qwen2.5 交互式解码复读修复

- 根因对照表明复读来自参考终端强制 greedy，而不是 CPU KV cache 更新错误：同一官方 AWQ
  checkpoint、同一 ChatML prompt 在 Python GPU greedy 下也重复“人工智能开始应用于计算机
  领域……”并耗尽 512-token 上限。checkpoint 的 `generation_config.json` 实际要求
  `temperature=0.7`、`top_p=0.8`、`top_k=20`、`repetition_penalty=1.1`。
- C++ CPU 和 Python GPU 参考终端现统一支持 `--do-sample`、`--greedy`、temperature、top-k、
  top-p、repetition penalty 和 seed。`qwen25-cpu-chat`、`qwen25-python-gpu` 默认采用上述
  官方参数；长度/上下文继续由独立变量控制，覆盖时不会丢失采样设置。
- 512-token 回归中，seed 42 的 CPU 与 Python 路径均生成结构完整的五段中文并在上限前正常
  结束，无短语循环。日志目录为 `.work/logs/qwen25_sampling_20260910_200458/`。CPU 实测回答
  约 29.4 秒完成；该时间只用于参考后端功能回归，不是 NPU token/s 数据。
- 确定性 CModel/SoC 数值验收继续显式使用 `QWEN25_SAMPLING_ARGS=--greedy`。采样当前只允许
  CPU reference；NPU 路径不把 151,936-wide logits 后处理转给 CPU，后续须由硬件 token
  selection 指令承接。

## 2026-09-10：Qwen2.5 完整三轮 SoC 验收入口

- 增加独立的 `sim-qwen25-full` 构建与运行目标。入口只接受 `Q25FUL1`，在 Verilator
  编译前校验包内摘要、完整数值图声明、连续 position 0..1128、至少 1,129-token KV、
  三轮官方 AWQ oracle 日志 SHA-256，以及 CPU 大张量处理为 0；`Q25STG1` 激活回放包会
  在启动前被拒绝。
- 裸机程序保持同一 NPU session 和 KV ring，按 46/33/29 个 prompt delta 和 61/83/94 个
 官方 token 运行三轮。第三轮 index 4 仅允许已批准的 20412/99461 平局分支；随后必须
  正常生成 stop token。每个 token 完成后立即输出 UART token ID，轮次和 prefill/decode
  边界也通过 UART 上报。
- SoC 测试台固定 `ENABLE_DDR_SIM=1`、`DDR_SIM_ENABLE_TIMING=1`，新增按阶段/轮次统计的
  DDR burst、KV 读写字节、命令完成数、PE active/available slot 和 CPU 指令数。该入口的
  软件交叉编译和 11 项 package/runtime/contract 测试已经通过。
- 验收顺序调整为先完成真实全图和可连续对话的功能基线，再测完整版本的 DDR/KV 性能并
  优化到目标值。现有 2.177302 token/s 仍只代表 staged 单 token，不能作为完整部署的
  2.1 token/s 结论。当前 `Q25FUL1` 生产器尚未完成全图，所以本项没有宣称三轮 RTL
  仿真已经启动或通过。

## 2026-09-10：Qwen2.5 layer-0 Attention 数值垂直切片

- 首个无 activation replay 的静态垂直切片已从 Q/K/V、RoPE 和 KV 写入继续推进到
  `QK -> Softmax -> PV`，覆盖 430 条真实 NPU 指令；未实现边界前移到
  `layer_0_attention_o_proj`，仍保持 `whole_token_executable=false`。
- 修正 Attention 参数块的 INT32 DMA 语义、KV index 的 L1 读取位置、Direct Matrix compact-C
  输出布局以及 score/probability/context 缓冲区重叠。QK 的 INT16 scale 从 1/256 调整为
  1/32，避免真实首位置 score 在进入 Softmax 前饱和。
- `tf_2_18` CModel 数值门禁通过：QK score 余弦 **1.0**、最大绝对误差 **0.015015**；
  position 0 的 Softmax 概率最大绝对误差 **0**；PV context 余弦 **0.999788**、RMSE
  **0.000740**。KV ring 保持 K-RoPE/V INT16 code 逐元素一致。
- 该切片实测 **146,004 cycles**，其中 core active 146,004、DMA active 138,008、Matrix MAC
  active 21,456。该数据仅用于定位完整图的搬运与流水问题，不能换算成完整 token/s。

## 2026-09-10：Qwen2.5 layer-0 Attention o_proj 与第一次 residual

- position 0 垂直切片接入 composition 的第 4 个真实 AWQ linear
  `model.layers.0.self_attn.o_proj`。PV 生成的 896-byte INT8 context 直接绑定为 activation；
  56 个 INT8×INT4 Matrix tile 使用原 weight、zero point、group scale 和 bias 参数，不从
  DDR 回放 activation，也没有 CPU tensor math。compact-C 输出先由 DMA `PACK` 去 padding，
  再由 4 条 Complex `REQUANTIZE` 转成校准的 INT8 o_proj 输出。
- 第一次 residual 使用 4 条 Complex `ADD_RESCALE`，把保留在 L1 的 embedding residual 与
  o_proj INT8 输出合并，参数由编译器根据 `model.layers.0.input`、
  `self_attn.o_proj.output` 和 `post_attention_layernorm.input` 三个标准对称 INT8 scale 固化。
  CModel 回读的 o_proj 重量化结果和 residual 结果均与 `integer_requant` 参考逐元素完全一致。
- “你好”校准 token 151644 的真实图为 **608 条 cmd128、9,728 byte、228,303 CModel
  cycle**；core active 228,303、DMA active 206,271、Matrix MAC active 34,896。o_proj 对
  真实 AWQ 浮点参考的 cosine/RMSE/max error 为 **0.9999996424 / 0.0000116333 /
  0.0000357199**。Residual 对硬件可见量化输入的 cosine/RMSE/max error 为
  **0.9924470782 / 0.0012210025 / 0.0021051485**，对原始浮点分支的 cosine 为
  **0.9854847789**；逐元素整数结果完全一致，剩余误差来自既有
  `post_attention_layernorm.input` INT8 输出尺度。
- Q/K/V 三个 composition 文档仍保留原 Event 依赖图。当前 assembler 不自动回收一个大
  document 内分配的 256 个 public Event ID，因此第 4 个 o_proj 在该功能切片中按原指令顺序
  设置 `ordered`；后续完整图需以显式 Event window/rearm 恢复 DMA/Matrix 重叠。artifact
  继续固定 `whole_token_executable=false`，fail-closed 边界前移到
  `layer_0_post_attention_layernorm`，不代表完整 token 或 SoC 性能通过。

## 2026-09-10：Qwen2.5 layer-0 MLP 与第二次 residual

- position 0 垂直切片继续执行 post-attention RMSNorm，以及 composition 中真实的 gate/up/down
  AWQ linear。Gate 与 up 各按 1,344/1,344/1,344/832 列组成四段，down 按
  416/416/64 输出列组成三段；down 的四个 K-group activation L1 区域保留原始偏移，避免
  不同 1,280 元素分组错误复用同一输入。所有 Matrix 输入均来自上一条 NPU 算子的 L1 结果，
  没有 activation replay 或 CPU tensor math。
- gate/up 的 compact-C 结果由 DMA `PACK` 去 padding，再由 Complex `REQUANTIZE` 转为
  INT8；Complex `ACT` 执行 SiLU，`MUL_RESCALE` 执行 SwiGLU。真实 down_proj 后再执行
  `REQUANTIZE` 与 `ADD_RESCALE`，形成 layer-0 最终 residual。对应比例、零点、SiLU LUT、
  RMSNorm gamma 和 epsilon 都在编译期固化为参数记录。
- token 151644、position 0 的真实图为 **3,041 条 cmd128、48,656 byte、1,559,495
  CModel cycle**；core active 1,559,495、DMA active 1,308,220、Matrix MAC active
  255,184。Gate/up/down 对真实 AWQ 浮点参考的 cosine 分别为
  **1.0000000000 / 0.9999999404 / 0.9999999404**，最大绝对误差分别为
  **0.000525445 / 0.000540257 / 0.000517756**。Gate/up 重量化、SwiGLU 定点乘法、down
  重量化及第二次 residual 均与整数参考逐元素完全一致；SiLU cosine 为
  **0.9998437166**，最终 layer-0 输出 cosine/RMSE/max error 为
  **0.9995857477 / 0.009472743 / 0.023440629**。
- artifact 仍固定 `whole_token_executable=false`，但 fail-closed 边界已从
  `layer_0_post_attention_layernorm` 前移到 `layer_1_input_rmsnorm`。本结果证明完整
  layer-0 数值链正确，不代表 24 层首 token、SoC 或多轮性能已经通过。

## 2026-09-10：Qwen2.5 24 层 Attention 编译期固定量化校准

- `qwen25_w4a8_calibration.py` 保持既有
  `transformer_npu.qwen25_w4a8_calibration.v2` 和 `tensors` 合同，在同一产物新增
  `transformer_npu.qwen25_attention_static_calibration.v1` 子表。子表按 24 层记录
  RoPE 后 Q/K、有效因果 QK score、Softmax probability 和 PV/context 的有限范围及
  固定 scale；执行合同明确 `runtime_dynamic_scale=false`，静态 full-token producer
  可通过 `attention_static_scales()` fail-closed 读取每层五个常量。
- 校准直接 hook 模型本次前向实际生成的 RoPE cos/sin，并调用 Transformers Qwen2 的
  `apply_rotary_pos_emb` 和 `repeat_kv` 重建 QK、Softmax 与 PV；o_proj 输入 hook 作为
  context 交叉检查。24 层最大 context 重建绝对误差为 **6.4373e-6**，避免不同
  Transformers 版本把 `rope_theta` 规范化到 `rope_scaling` 后由手写频率公式产生偏差。
- 在 conda `tf_2_18` 中使用本地 AWQ checkpoint、tokenizer 和“你好”30-token ChatML
  前缀连续运行两次，两个 JSON 逐字节一致。校准内容 SHA-256 为
  `75650b87bb03c8d99572e16e1c4bfe1f1aedc6668da5c38ba4616e8f6bbae64e`，文件 SHA-256 为
  `1938411d547fbcabff25b8697f4276e9c9fade28d312ff1d8fbd9ec1dd0f40c9`，参考首 token
  仍为 **108386（“你好”）**。24 层 Q/K/score/context scale 范围分别为
  **[2.81795e-4, 2.57623e-3] / [2.70343e-4, 6.94677e-3] /
  [3.34009e-4, 5.06054e-2] / [2.46908e-3, 7.65895e-2]**；Softmax 使用语义固定
  **1/32767**。其中有效 score 绝对最大值达到 **1579.2269**，说明完整 prefill 不能
  沿用所有层统一的 `1/32` scale。
- 当前数值覆盖该固定“你好”校准样本的全部 prompt 位置；它为第一版静态 producer 提供
  可复现常量，但不宣称已经覆盖 4K 长上下文分布。新增 focused tests 覆盖 RoPE/GQA/
  causal mask/PV 重建、五类 scale、禁止动态 scale 的 consumer 门禁和 hook 覆盖；校准与
  AWQ compositor 共 **17 项**回归通过。

## 2026-09-10：完整对话性能基准计时与日志门禁

- Q25FUL1 裸机程序为每个输出 token 新增 `TOKEN_PERF` 记录，包含 turn、token index、
  已保留 context 长度和本次完整 NPU position program 的周期。每轮结束同时记录首 token
  program、后续 decode 和二者合计周期，避免把整轮 prompt prefill 平均进 decode
  token/s，也避免用主机仿真耗时代表 100 MHz 芯片性能。
- 新增 `soc/tools/analyze_qwen25_full_benchmark.py`。分析器只接受同时出现裸机
  `SOC_QWEN25_FULL_PASS` 和 Verilator `VERILATOR_SOC_QWEN25_FULL_PASS` 的三轮日志，
  并检查三轮、每 token context、各级周期和 token 数一致。Q25STG1 或未完成日志会
  fail-closed，已有 staged 2.177302 token/s 不会进入正式完整部署结果。
- 正式报告将分开给出 generation token/s、首 token 后的稳态 decode token/s，以及包含
  prompt prefill 的端到端 token/s，并保留逐 token 的最慢速度和 context 范围。当前仅完成
  计时工具和裸机 O3 构建验证；在 24 层静态 producer 生成真实 Q25FUL1 之前不填写性能值。

## 2026-09-10：Qwen2.5 正式 full-token producer 结构里程碑

- 新建 `qwen25_static_full_token.py`，不再扩展或复制垂直切片文件。Producer 直接复用已完成
  数值验证的 layer 构建 helper，并按 composition Linear 名称严格匹配 24 层，每层依次包含
  Q/K/V/o_proj、gate/up/down 共 15 个 AWQ segment；最后连接 final RMSNorm、76 段真实
  AWQ lm_head 和 603 条流式 Complex `ARGMAX` 分片。151,936 个 logits 不整体驻留 L1，
  每个 lm_head segment 复用 compact-C 窗口并通过 `reduce0_partial/final` 保留全局最大值。
- 真实 v7 composition 的 **169 个 Linear、436 个 segment** 已全部装载并校验 JSONL
  SHA-256；生成图共 **92,641 条 cmd128、1,482,256 byte**，assembler 结构编译通过。
  图中的 Matrix composition、DMA、RMSNorm、RoPE、QK/Softmax/PV、SiLU/SwiGLU、residual、
  lm_head 和 Argmax 均为真实 NPU opcode，且明确禁止 activation replay、oracle activation、
  CPU tensor math、CPU float math 和运行时动态 scale。
- Producer CLI 必须显式传入 attention calibration。它逐层调用 `attention_static_scales()`，
  本次消费的 calibration 内容 SHA-256 为
  `75650b87bb03c8d99572e16e1c4bfe1f1aedc6668da5c38ba4616e8f6bbae64e`；缺少任一层或允许
  dynamic scale 都会在汇编前停止。
- 当前 artifact 固定 `structural_compile_only=true`、`whole_token_executable=false`，并在
  `layer_1_input_rmsnorm_static_parameters` fail-closed。尚未生成 layer 1..23 非线性参数、
  final Norm 参数、逐层 RoPE/KV index 常量和可执行 weight/parameter window 重排调度，
  因此本里程碑只证明完整拓扑和真实指令结构可编译，不宣称首 token、SoC 或性能通过。

## 2026-09-10：Qwen2.5 官方采样与 CPU/NPU 重叠合同

- 完整对话验收不再使用 greedy。Q25FUL1 包门禁固定模型发布参数：temperature 0.7、
  top-p 0.8、top-k 20、repetition penalty 1.1 和 seed 42；参数以 Q20 整数保存，裸机
  CPU 不需要软件浮点。仅含流式 ARGMAX 的 position program 仍可用于数值诊断，但不能
  打包成正式对话制品。
- 为避免 RV64 扫描 151,936 个 logit，正式接口要求 Complex 对完整词表流式生成 top-20
  候选，CPU 仅读取 20 组 `{logit, token_id}`，每 token 共 160 byte，再执行小规模定点
  top-p/seed 选择。CPU 不读取完整 logits，也不搬运模型张量。
- CPU 选择候选、tokenizer 解码和 UART 输出期间，NPU/DMA 预取下一 token 不依赖 token
  值的权重、常量和命令。Q25FUL1 manifest 新增该 overlap 合同；缺少 top-k、改动发布参数
  或未声明预取重叠都会 fail-closed。Complex top-k 数据面和裸机定点 sampler 尚待实现，
  因此当前结构 artifact 继续保持 `whole_token_executable=false`。

## 2026-09-10：Qwen2.5 full-token 权重与参数窗口重排

- 新增独立工具 `qwen25_weight_window_repacker.py`，输入真实 v7 composition 的 **169 个
  Linear、436 个 segment**，逐文件核对 composition、246,980,608-byte W4 权重和
  33,758,976-byte MQR1/bias 参数的尺寸及 SHA-256，并要求 segment 源区间无重叠、无空洞，
  恰好覆盖全部源字节。工具不修改 `qwen25_static_full_token.py`，也不把 activation 复制到
  shared image。
- 重排以 segment 为不可分割单元，将该段 weight 与 parameter 连续放入同一个 16 MiB
  逻辑窗口。确定性 first-fit 将 280,739,584-byte 有效载荷装入 **17 个窗口**：窗口 0..15
  使用 `weight` GADDR root 与 4-bit `SET_WEIGHT_WINDOW`，窗口 16 使用静态 `work` root。
  这样每段只有一个 root/window 组合，不会在段内为 weight 和 parameter 往返切窗；完整
  436-segment 顺序需要 **73 次**窗口切换（含最终恢复窗口 0）。
- 完整物化镜像为 **282,907,648 byte**，其中边界填充 **2,168,064 byte**，SHA-256 为
  `a015830ff12e93520bc2a51ffa79b7046e4f14ae4adabf3894f655f1eed0875b`。Manifest 为每个
  segment 同时记录源 file/offset/size/SHA 与目标 image offset、GADDR selector、window、
  24-bit byte offset；反向验证可由每条 GADDR 映射恢复绝对镜像地址，并按源 offset 顺序重建
  两个原始文件的 SHA-256。
- 新增 3 项 focused tests，覆盖三窗口小型实际物化、动态窗口恢复、静态 overflow root、
  packed-byte 篡改拒绝，以及真实 v7 的 17-window/436-segment/24-bit/零 activation-copy
  合同。完整真实镜像另执行一次 materialize + verify-only，结果与上述 SHA-256 一致。

## 2026-09-10：官方采样的 RV64 定点后端与 CPU/NPU 并行边界

- 新增裸机可用的 `qwen25_fixed_sampler.c`。输入固定为 NPU 对完整词表执行 repetition
  penalty 和流式 top-k 后生成的 20 条降序 `{score_q12, token_id}`，CPU 每 token 只读取
  **160 byte**，用 Q20/Q31 常量执行 temperature 0.7、top-p 0.8 和 seed 42 的确定性采样；
  全路径不调用浮点库，也不扫描 151,936 项 logits。
- CPU 可并行承担命令 FIFO 补充、候选采样、tokenizer 解码、UART 和遥测；与此同时 NPU/DMA
  预取下一 token 与 token ID 无关的命令、常量和权重。当前 token 的采样依赖当前 logits，
  因而只允许用下一 token 的静态预取隐藏这段延时，性能报告不得把这种依赖错误标成零延时。
- 官方参数 CPU 参考三轮长对话实际生成 **65 / 181 / 341 token**，三轮均保持中文语义和
  上下文关联；第三轮达到配置的 341-token 单轮上限后返回终端。该结果用于替换旧 greedy
  逐 token 验收语义，日志为
  `.work/logs/qwen25_cpu_three_turn_sampled_1023_20260910.log`。定点 sampler focused test 和
  RV64 `-O3 -Werror` 裸机构建均通过；Complex top-20 数据面接通前不宣称完整对话可执行。

## 2026-09-11：CPU 参考后端与 CModel 量化合同同步

- 明确四级验证边界：Python CPU/GPU 是原生 AWQ/浮点语义 oracle；C++ CPU 是与 NPU
  composition 同步的快速量化模拟；CModel 执行真实指令并统计功能/周期；RTL SoC 负责
  RV64、DDR、中断和 NPU RTL 的最终验收。CPU 后端不再作为另一套独立浮点参考。
- CPU package marker 升级为 2，并改名为
  `qwen25_npu_quantized_cpu_reference.npu`。导出器从正式 attention calibration 和 v7
  composition 生成固定形状 `npu.quantization.contract.v1`，逐层携带 embedding、residual、
  Norm、Q/K/V、score、probability、context、o_proj、MLP 和 lm_head 的静态 scale。旧 marker
  包在 `--require-awq --backend cpu` 下 fail-closed，避免 CPU 与 CModel 使用不同量化边界。
- Decoder 的七类 Linear 改为 INT8 activation、官方 affine INT4 code/zero point、逐 AWQ
  group INT32 dot、Matrix 同款定点 multiplier、nearest-even shift、INT32 累加饱和、bias
  融合和 INT16 输出饱和。Embedding、两次 residual、两次 Norm、Q/K RoPE、score、Softmax、
  context、SiLU/SwiGLU、最终 Norm 与 logits 均在 CModel 对应的静态边界重新量化。
- 修复完整静态图的宽 residual NORM 合同：QNORM 恢复输入、gamma、输出 dtype 必须一致；
  INT16 Norm 后显式执行 INT16→INT8 REQUANT，而不是让 NORM 向 INT8 缓冲区写 INT16。
  同时修复 attention、Q/K requant、o_proj 和 FFN 参数块把 32-bit word 数误当 byte 数的
  DMA 长度问题。QREQUIANT 只对不会溢出 INT32 乘法输入的 INT8/INT16 正 shift 放行。
- CPU 快速验证输入“你好”：greedy 首 token 为 **108386（“你好”）**，与 Python oracle
  一致；正式采样参数下输出“你好，请问什么可以帮助您？”，无乱码、无复读并正常终止。
  Python 原生路径输出“你好！很高兴为您服务……”，说明量化路径保持语义可用，但整段采样
  措辞不要求逐 token 等同浮点路径。
- 修复后的 position-0 完整 CModel 图完成 **94,714 条命令、54,247,429 cycle**，其中 DMA
  active 45,455,864、Matrix MAC active 8,403,456。该 isolated position-0 回归不包含
  “你好”的 30-token ChatML prefix，所以其 token 仅用于图执行诊断，不能冒充对话语义结果。
  CModel **43/43**、相关 Python **29 项**回归及 C++ `-O3 -Werror` 构建通过。
- 首次连续位置测试进一步发现宽 residual 参数布局使 history KV index 少跳过一条 64-byte
  Norm 输出 REQUANT 记录，GATHER 因而把 RoPE 数据解释成 KV record index。地址公式修正为
  gamma 后跳过三条 Norm/Requant 记录，加入 position=1 专项回归；修复后的两位置 persistent
  KV 图完整通过，共 **192,692 条命令、113,663,042 cycle**，没有在位置边界复位 KV。
- 修复后完成“你好”的完整 30-token ChatML prefix：4,261,260 条命令连续执行，position 29
  输出 **108386（“你好”）**，与 Python 原生路径及量化 CPU 路径一致。总 prefill 为
  **3,875,843,528 cycle**，最后位置为 204,143,167 cycle；DMA active 3,568,880,594，
  Matrix MAC active 293,028,480。结果证明完整 NPU 数值路径和 persistent KV 功能闭环，
  同时表明逐 prompt position 重放完整权重流仍远离性能目标，后续必须缓存 prefix 状态并减少
  重复 DMA，不能把本次功能周期登记成 2 token/s 达标结果。

## 2026-09-11：CPU 量化模拟改为复用 CModel 整数算子

- 固定后端职责：Python CPU/GPU 只运行 checkpoint 原生 AWQ 算子，作为未加入 NPU 定点
  边界的语义基准；CPU 量化后端用于快速判断编译器量化方案能否对话；CModel 负责真实指令
  功能和周期；RTL SoC 负责最终系统验收。CPU 量化后端不再保留一套独立的浮点 RMSNorm、
  Softmax、SwiGLU、残差或 RoPE 实现。
- CPU package 新增 **25 个与 CModel 共用的编译后整数模板**：hidden=896 的五类 Host 算子、
  FFN 4096/768 分片的 RMSNorm/ADD/MUL/SwiGLU/SUMSQ、16～4096 的九档 Softmax 以及
  head_dim=64 的 RoPE。marker=2 包若缺少任一必需模板、RoPE 定点表或静态 scale 会在装载时
  fail-closed，不能静默退回浮点函数。
- 两次 RMSNorm、两次 residual、INT8 SwiGLU、分段 Softmax 和 RoPE 直接提交同一份 CModel
  command/template。Attention 的 QK 与 PV 也改为硬件顺序：INT16×INT16、INT32 饱和累加、
  TFLite 定点 multiplier/shift、目标 dtype 饱和；QK 输出为 INT16，PV 输出为 INT8。七类
  AWQ Linear 继续使用逐 group affine INT4 zero point、INT8 activation、INT32 dot 和 Matrix
  同款定点重量化。因而 CPU 快速路径和 CModel 的差异只应来自执行介质及尚未纳入硬件的
  token 采样控制，不应来自模型内部另一套浮点算子。
- 直接把动态 scale Host 算子套入 CPU 路径的候选实现会把“你好”的 greedy 首 token 从
  `108386` 改成错误的 `102104`，已拒绝。采用编译期固定 scale 后，完整量化路径首 token
  恢复并保持 `108386`（“你好”）。共享整数核 **28 项**回归、C++ `-O3 -Werror` 构建通过。
- 修复逐 token 回调把同一中文字符的三个 byte token 分开打印为 `�` 的问题。终端现在只在
  UTF-8 code point 完整后回调；模型返回的 token 序列不变。本轮 3×48-token 中文测试无乱码、
  无短周期复读且三轮均保持中文，但第二轮对“NPU 设计”的回答过于泛化，第三轮虽列出三条
  建议却没有准确总结前文，故量化质量门禁记为“可对话、指令跟随未通过”，不能登记为完整
  三轮质量通过。对照 Python 原生 AWQ 路径同样在第二轮回避 NPU 细节，说明主要限制包含
  0.5B 模型能力；Python 第三轮总结仍明显优于量化路径，后续需用 per-layer checkpoint 定位
  累积量化误差。
- 证据日志：首 token 为
  `.work/logs/qwen25_quant_cpu_integer_attention_first_token_20260911.log`，CPU 三轮为
  `.work/logs/qwen25_quant_cpu_integer_attention_three_turn_144_20260911.log`，Python 对照为
  `.work/logs/qwen25_python_native_three_turn_144_20260911.log`。更早的 3×341-token CPU 测试
  出现后两轮语义漂移和复读，其“1023 token 已通过”结论由本节撤销。

## 2026-09-11：CModel 增加量化 CPU 文本语义门禁

- `qwen25_awq_cmodel_decode.py` 不再只比较数值 token。报告新增 `semantic_validation`，同时
  保存 CModel 的实际 token 文本、同步量化 CPU 的期望 token/text、Python 原生 oracle
  token/text、非法控制字符和 Unicode replacement character 检查结果。存在量化 CPU 期望值
  时，以同步量化路径作为功能金标准；Python 结果单独作为浮点质量参考，二者允许出现不改变
  语义的 token 差异。
- 三个 `qwen25-cmodel-*token` 目标的默认“你好”门禁固定要求 `108386` 和实际文本“你好”。
  token ID 正确但 tokenizer 解码为空、出现乱码或文字不符时，
  测试会失败，不能只凭周期或顶层任务完成标志登记通过。更换 prompt 时必须同步覆盖
  `QWEN25_CMODEL_QUANT_REFERENCE_ARGS`，由量化 CPU 路径先产生新的期望值。
- 本轮实测中，量化 CPU greedy 首 token 为 `108386（你好）`；CModel 最后一个 prompt
  position 的 169 个 Linear、RMSNorm、RoPE、QK/PV、Softmax、SwiGLU、残差和 Argmax 均执行，
  输出同为 `108386（你好）`，`semantic_validation.passed=true`。完整算子为
  **48,023,109 cycle，2.0823308 token/s@100 MHz**；Linear 指令流本身为
  **37,128,842 cycle，2.6933240 token/s**。因此语义门禁通过，2.7 token/s 完整 CModel
  性能门禁仍未通过。证据日志为
  `.work/logs/qwen25_cmodel_full_operator_semantic_nihao_20260911.log`。

## 2026-09-11：完整静态图增加逐层性能遥测

- `qwen25_static_full_token_cmodel_runner.c` 在每个 Decoder layer checkpoint 输出该层的
  cycle、DMA active 和 Matrix MAC active 增量；最终记录额外输出 DDR read bytes、事务数、
  估算周期、DMA/计算 overlap、L1 bank stall，以及 24 层之后 final Norm/LM Head/Argmax 的
  独立周期。这些计数不改变命令和张量结果。
- v7 position-0 实测 24 层累计 42,251,426 cycle，后段 11,996,003 cycle，总周期
  54,247,429；DDR 读取 281,016,832 byte、177,663 个事务，估算 39,746,342 cycle，
  `dma_compute_overlap=0`、`l1_bank_stall=0`。逐层日志确认当前瓶颈来自完整图合并时丢失
  composition 依赖、全量改为 ordered，而非 PE 或 L1 bank stall。

## 2026-09-11：CModel 语义门禁改为自动跟随量化 CPU

- 新增 `qwen25_quant_cpu_first_token.py`。它直接启动当前 C++ 量化 CPU 后端，以 greedy
  模式运行同一模型包和输入“你好”，从 token trace 取得首 token，再用当前 tokenizer
  解码并生成带模型包 SHA-256 的 JSON 参考产物。模型包更新后 Make 会自动重建该产物，
  不再在 Makefile 中长期写死 `108386/你好`。
- 三个 `qwen25-cmodel-*token` 目标默认读取上述参考产物。CModel 会校验参考格式、后端类型、
  greedy 模式、prompt、token 范围以及 token/text 的 tokenizer 一致性；随后检查 CModel 实际
  token ID、实际解码文字、Unicode replacement character 和非法控制字符。Python 原生 AWQ
  token 仍独立报告，作为浮点质量 oracle，不要求量化后逐 token 完全相同。
- composition 增量规则新增先暂存、成功后替换的 `--replace-existing` 路径；量化 CPU 包显式
  依赖 `composition.json`。因此编译器或分块方式更新后会依次重建 composition、CPU 包和
  首 token 参考，不会因目标目录已存在而失败，也不会让 CPU/CModel 使用不同代产物。
- 本轮自动参考与完整算子 CModel 均以“你好”为输入，二者输出均为
  **108386（“你好”）**，`semantic_validation.passed=true`；所用 CPU 量化包 SHA-256 为
  `92e273bfe4b4a68398017abc7f21b73bc03100d26224cc1e9df6f20ca16b587d`。按当前源码重建后的
  composition 为 169 个 Linear、388 个 segment；完整算子为
  **49,476,934 cycle、2.0211438 token/s@100 MHz**，本项只收紧功能/文字校验，不登记为
  2.7 token/s 性能达标。证据日志为
  `.work/logs/qwen25_cmodel_semantic_auto_reference_20260911.log`。

## 2026-09-11：CPU 参考后端固定为 CModel 同源量化数值图

- Qwen2.5 的 CPU reference 职责固定为快速验证编译后量化设计。量化包 marker 升级为 3，
  header 额外保存当前 composition SHA-256 的 160-bit 标识；运行时和参考生成器均拒绝未绑定
  composition 的旧 marker=2 包。它读取 marker=3 的
  W4A8 包，并按 CModel 相同的 activation scale、AWQ affine INT4 code/zero point、INT32
  累加、定点重量化、舍入和饱和顺序执行；RMSNorm、RoPE、QK/PV、Softmax、残差与 SwiGLU
  使用同一套编译期参数和共享整数 kernel。CPU reference 不再代表另一套浮点模型。
- 首 token 参考格式升级为 `qwen25_quant_cpu_first_token.v2`。报告除量化包 SHA-256 外新增
  composition 路径、`composition_sha256` 和 manifest SHA-256。CModel 加载参考时强制检查
  当前 composition 代际；量化包、分块、校准或指令图更新后，旧 CPU 结果不能继续用于验收。
- Python CPU/GPU 后端独立保留为浮点语义基线：它从当前 AWQ checkpoint 按 affine 参数
  反量化权重后执行原生浮点算子，不加入 NPU activation 定点边界。Python 与量化 CPU/CModel
  的 token 可以不同，量化 CPU 才是 CModel 功能和文字语义的直接参考。
- marker=3 包按当前 composition 重导出后，header 标识为
  `0e0abd5e6c40cef9a4b28bed3c626afb26e8d9a2`，与 composition SHA-256 前 160 bit 一致；
  完整包 SHA-256 为
  `b7cc437bef1c4b09b50d31f7dedf891f8a6f660948ca57b6e8ce95adf3e8265e`。实际输入“你好”
  仍得到 token `108386` 和文字“你好”，说明增加代际绑定没有改变量化数值结果。证据日志为
  `.work/logs/qwen25_quant_cpu_synced_contract_v2_20260911.log`。

## 2026-09-11：完整静态图恢复层内指令流水

- `qwen25_static_full_token.py` 不再在合并 Decoder layer 和 LM Head 时删除 composition
  的 `depends_on` 并强制所有任务 ordered。编译器现在保留原始生产者/消费者关系，以每层和
  每个 LM Head segment 为事件生命周期，分配不超过 255 的局部 event ID；生命周期末尾用
  ordered `EVENT_REARM` 排空任务并回收 ID。下一层继续使用同一组硬件事件号，避免全 token
  事件表容量随 55k 条命令增长。
- CModel 整图 runner 把 `EVENT_REARM` 与 `SET_WEIGHT_WINDOW` 一样作为单独提交的 sequencer
  边界。层间 residual、LM Head 分段覆盖和 weight-window 切换顺序保持不变，层内双 profile/
  weight bank 的 DMA 与 Matrix 重新允许并行。编译器同时取消 436 个 segment 的历史固定值，
  当前 388-segment composition 可以直接生成垂直切片、weight repack 和完整静态图。
- position-0 实测输出镜像 SHA-256 仍为
  `c6dcd9118a19a5c35544f1cfa2bdcd09809249ff886f3cc902e7db22a3fe6de6`，诊断 token 保持
  `319`。总周期从 52,977,375 降至 **51,317,372**，减少 1,660,003（3.13%）；DMA/计算
  overlap 从 0 增至 **1,684,227 cycle**，100 MHz 诊断吞吐从 1.887598 提升至
  **1.948658 token/s**。这仍是 position-0 结构数值测试，不是完整 ChatML 对话语义验收。
  证据日志为 `.work/logs/qwen25_static_full_current388_pipeline_position0_20260911.log`。

## 2026-09-11：CPU 量化参考补齐 INT8 Embedding 与 INT4 LM Head

- CPU reference 的职责固定为快速验证 NPU 量化设计，Python CPU/GPU 才是原生浮点语义
  基线。marker=3 包不再把 FP16 tied embedding 直接当作 CPU LM Head：导出器与
  `qwen25_awq_compositor.py` 共用同一个 dense symmetric W4 量化函数，采用 2016 列共享
  scale、K=128 group、INT4 packed 权重和 INT8 输出；Embedding 也直接保存编译期 INT8 表。
  运行时强制检查 INT8 embedding、每个 LM Head chunk 的 INT4 weight、INT8 zero point 和
  FP32 scale，旧的混合浮点包不能再作为 composition-bound CPU reference 加载。新包为
  409,014,208 byte，SHA-256 为
  `45cd371e77eb517fffa739d973af35bc8958d77d6f36ea0ff204320ecdb96db4`。
- CPU 的所有 INT16→INT8/INT16 边界改用与 CModel 相同的 Q31 multiplier/shift、舍入和饱和
  顺序，覆盖 input/post Norm、Q/K RoPE 输入、O/down residual 输入和 final Norm。修复前这些
  边界用 `nearbyint` 重新从 float 量化，可能在临界值偏离硬件。新增可选的逐层和算子边界
  dump，用于比较 CPU 与真实指令图，而不改变正常对话输出。
- CPU 终端的后端说明改为 `CPU synchronized NPU quant graph + shared CModel kernels`，避免把
  “量化合同和整数 kernel 同源”误写成所有中间张量都已逐 bit 相等。完整 prompt 的 token/text
  是强制门禁；调试 runner 新增命令边界和 layer-0 全 L1 快照。两 token 前缀审查确认 Embedding
  INT8→INT16 输入逐值一致，第一次 input RMSNorm 的 896 个 INT8 输出仅有 2 个元素相差 1 LSB；
  该差异会继续作为中间层定位项，不能据此绕过最终 token、文字语义和 Unicode 检查。
- 完整静态图同时修复三处 L1 布局错误：Norm 输出从会被 MQR profile 覆盖的 `0x1000`
  移至 `0x6000`；Gate/Up/Down 的分段 compact-C 输出按全局列偏移落到各自连续结果区；
  LM Head 的所有词表分段则统一流过 `0xB0000` 共享窗口，供随后的流式 Argmax 立即消费。
  第 30 个 LM Head 分段的 2016 个 INT8 logit 已与 CPU **逐值完全一致**。
- position-0 数值定位中，CPU 与 CModel 的 final Norm 896 byte 完全一致，完整词表 Argmax
  均为 token `49653`。完整 30-token ChatML 输入“你好”的 CPU 与 persistent-KV CModel
  最终输出均为 token `108386`，解码文字均为“你好”；CPU 使用正式采样参数生成 48 token
  时输出语义相关、UTF-8 正常、无异常复读。Python 后端没有改用这些量化张量，继续作为
  原生浮点对照。
- 完整 prompt CModel 共执行 3,071,400 条命令和 30 个 position，累计
  **3,787,941,818 cycle**；最后一个 position 为 201,213,110 cycle。该结果完成量化功能与
  首 token 文字门禁，但仍是逐 position 验证图，不能登记为 2.7 token/s CModel 性能通过。
  证据日志为
  `.work/logs/qwen25_static_full_prompt_lmstreamfix_cmodel_20260911.log`、
  `.work/logs/qwen25_static_full_prompt_lmstreamfix_semantic_20260911.log`、
  `.work/logs/qwen25_quant_cpu_compiled_embedding_first_token_20260911.log` 和
  `.work/logs/qwen25_quant_cpu_integer_lmhead_nihao_48_20260911.log`。

## 2026-09-11：Matrix 紧凑重量化参数 MQR2

- 为 Qwen2.5 的对称 W4A8 Matrix 路径增加 128-byte `MQR2` 参数记录。16 个输出 lane 仍各自
  保存 Q31 multiplier、shift、AWQ INT4 weight zero point 和 weight sum；输出 dtype 编入
  shift 高 2 bit，格式标记编入 zero-point 高半字节。输入/输出 zero point 固定为 0，clamp
  由输出 dtype 推导。需要一般 affine zero point 或自定义 clamp 的算子继续使用 192-byte
  `MQR1`，因此没有删减通用量化语义。
- 指令 bit 5 在 W4A8 且启用重量化时选择 MQR2；非 W4A8 下仍表示原有 Q6 路径。编译器、
  assembler、inline decode、CModel 和 Matrix RTL 使用同一上下文解码。Matrix RTL 可在一次
  128-byte panel 返回中取得全部 16 个 lane 参数，省去 MQR1 的第二次参数读取。
- Qwen2.5 的 169 个 Linear、388 个 segment 已全部切换到 MQR2。参数文件从 33,758,976 B
  降至 22,542,848 B，减少 **11,216,128 B（33.22%）**；完整 weight-window 镜像从
  282,907,648 B 降至 272,051,712 B，同时 window switch 从 83 次降至 69 次。
- 完整 position-0 CModel 输出与压缩前逐 byte 相同，均为 token `49653`，输出镜像 SHA-256
  为 `ad96433c7fc22b2b41436617a2185a32e7a7ae6c2474bebb371cb25cb8a139af`。总周期由
  51,317,372 降至 **49,759,702**，100 MHz 诊断吞吐由 1.948658 提升至
  **2.009658 token/s**；DDR 读取由 281,016,832 B 降至 269,800,704 B。该结果是
  position-0 数值与性能门禁，不能代替完整中文对话语义验收。
- CModel 对话验收从本次开始强制保存并检查实际解码文字。正式采样下至少检查 UTF-8、主题
  相关性、上下文承接、异常复读、终止 token 和三轮原文；量化路径允许与 Python 浮点参考
  选择不同 token，但不能仅凭指令成功或 token/s 判定通过。
- 回归覆盖 60 项 Python/assembler 测试与 13 个子测试、43 项 CModel 测试、真实 layer-0
  Q projection CModel、完整 position-0 图，以及 Matrix Direct RTL 正常/反压仿真。性能日志
  为 `.work/logs/qwen25_static_full_mqr2_position0_20260911.log`。

## 2026-09-11：完整 CModel 会话强制逐轮语义验收

- `qwen25_full_session_validation.py` 不再只在批准的 token 并列分支上检查语义。精确 token
  分支和允许的近似分支现在都必须保存每轮 `decoded_text`，并确认文字非空、可严格编码为
  UTF-8、无替换字符和非法控制字符。
- 每轮都必须由规则、人审或二者联合给出结构化结论，明确确认无乱码/错误、无异常复读、
  回答与本轮问题相关并能承接前文；同时必须由模型正常生成 stop token。达到长度上限被截断
  的输出会保留为诊断日志，但不能登记为完整对话通过。
- 验收结果直接返回三轮实际文字和已审核轮数，性能报告必须把这些文字随周期、token/s、KV
  与 PE 计数一并保存。这样即使量化分支不逐 token 复制 Python 浮点路径，也不能用数值测试
  或高吞吐掩盖语义退化。

## 2026-09-11：CModel 正式采样连续生成入口

- `make qwen25-cmodel-chat` 已由占位报错改为真实连续生成入口。它使用同一个 MQR2
  composition，把 prompt 和后续 decode 的全部 Linear、RMSNorm、RoPE、QK/PV、Softmax、
  SwiGLU、残差和 Argmax 送入 CModel，并在一个会话内持续维护 KV cache。
- 对话路径采用 checkpoint 参数：temperature 0.7、top-p 0.8、top-k 20、repetition penalty
  1.1、seed 42。日志逐 token 保存 ID 和解码片段，最终 JSON 保存完整文字、终止原因、prefill/
  decode 周期及 100 MHz token/s。当前 Python 仅承担调度、tokenizer 和开发期采样；最终 SoC
  仍需由 NPU 输出 bounded Top-K 候选，RV64 只处理 20 条候选，不能扫描完整词表。
- “你好”两 token 冒烟实测输出 `108386, 37945`，文字为“你好，请”，开头语义和 Unicode
  正常。首 token 后的一个 decode step 为 **48,102,302 cycle / 2.0789 token/s**，低于
  CModel 2.7 token/s 目标；该短输出因达到测试上限而不是 stop token，只能证明连续生成路径
  可运行，不能登记为完整语义通过。64-token 后台测试使用
  `.work/logs/qwen25_cmodel_official_chat_nihao_64_20260911.log` 保存逐 token 文字和最终报告，
  完成后再记录全文语义结论。

### 完整语义复核与采样器同步

- 上述任务实际在第 46 个生成 token 输出 `<|im_end|>`，稳态 decode 为 **1.9927
  token/s@100 MHz**。回答虽然编码合法且正常停止，但内容把“你好”误解成“Q 系列访谈数字
  拼图”请求并重复短语，人工语义判定为失败；该结果已转存到
  `docs/logs/LLM量化推理优化.md`，不登记为功能通过。
- 修复 CModel 与 CPU 的伪随机数实现差异：CModel 现在复现 libstdc++
  `std::mt19937_64`，并按 CPU sampler 的 float32 温度、惩罚和 double 权重次序计算。seed 42
  首个 64-bit 输出固定为 `13930160852258120406`，相应 `[0,1)` 样本为
  `0.75515553295453897`，由单元测试锁定。
- 正式采样报告不再把 Unicode 结构检查冒充语义通过。报告单列 `structural_passed`；未提交
  全文人工或规则审核前，`semantic_review_status=pending` 且 `passed=false`。
- RNG 修复后的四 token 同步门槛仍失败：量化 CPU 为“你好！请问您”，组合式 CModel 为
  “欢迎来到地球，”。新增首位置 Top-20 logits 记录后，确认 token 108386/100437 的 CPU
  原始间隔为 4.5499，组合式 CModel 只有 2.9531。代码审查发现组合式 CModel 仍使用浮点
  embedding 和动态非线性量化，而 CPU 使用静态全图 contract；因此前者降级为性能/算子
  诊断路径，不能再作为同步语义验收。静态全图的 CPU/CModel 共用边界将作为后续唯一门禁。
- 消除编译链的双校准默认值：composition 与量化 CPU 包现在统一读取带 Attention 表的
  `qwen25_w4a8_attention_calibration.json`。重建后 composition 的 source calibration SHA
  为 `75650b87bb03c8d99572e16e1c4bfe1f1aedc6668da5c38ba4616e8f6bbae64e`，避免后续
  Linear 与 Attention 使用不同代 scale。统一校准没有改变当前 64-token CPU 输出的语义退化，
  因此该退化不是两个校准文件现有数值差异造成的，后续仍需扩大校准覆盖并检查 PV/KV。
- CPU 包导出改为同目录临时文件完整写入、`fsync` 后原子替换。中断或会话回收不再留下
  header 无效但 mtime 最新的半包，防止 Make 将截断制品误判为可复用结果。

## 2026-09-11：固定 CPU 量化参考、Python 浮点基线和 CModel 验收边界

- CPU reference 继续只执行 composition 绑定的 marker=3 静态量化合同，用于快速检查完整
  量化文字；Python CPU/GPU 始终保留原生浮点算子，二者不再互相替代。
- 原 `qwen25-cmodel-chat` 只有 Linear 经过 CModel，embedding 和非线性仍由 Python 浮点与
  动态量化拼接，不能与 CPU 静态图同步。该入口改名为
  `qwen25-cmodel-composition-diagnostic`；正式名称在静态全图具备连续 KV 和发布采样前
  fail-closed，避免将诊断输出作为功能通过证据。
- 新增 `qwen25-cmodel-static-position0`，直接生成并执行真实 24 层静态量化指令图，作为
  当前 CModel 数值和性能入口。重跑 output token 为 `49653`，周期为 49,759,702，输出镜像
  SHA-256 `ad96433c7fc22b2b41436617a2185a32e7a7ae6c2474bebb371cb25cb8a139af`，
  与既有 MQR2 基线逐 byte 一致；日志为
  `.work/logs/qwen25_static_full_position0_recheck_20260911.log`。
- `qwen25_w4a8_calibration.py` 新增经过严格角色顺序检查的 `--messages-json`，允许单条
  多轮 ChatML 序列覆盖 assistant 生成文本和后续 user turn，所有参数仍在编译期确定。
  新增的中文 6-message/222-token 候选完成 composition 和 409,014,208-byte CPU 包导出。
- 候选 CPU 正式采样输出“你来自中国，有非常大的能力。请随意 Asking!”，13 token 以
  `<|im_end|>` 停止，但语义和语言一致性不合格，故不替换默认校准。候选 calibration
  内容哈希为 `3d638dbaa25a82a6fa38098f9e7e49c9474da86323f953745d6f3c485f86814c`，
  CPU 包 SHA-256 为
  `ce16a96c55b19e24c5c2acaa5eac9c471f5c477cb9b99679247e9b5e63108066`，日志为
  `.work/logs/qwen25_cpu_multiturn_calibration_nihao_64_20260911.log`。实验证明统一扩大
  所有位置的绝对最大量程会降低 decode 精度，下一步改为区分 prefill/decode profile。

## 2026-09-11：静态全图首次跨 token KV 回灌实测

- `qwen25_static_full_prompt.py` 现在可在编译期生成 prompt 之后的若干个 decode
  position。decode record 使用 `0xffffffff` 作为“读取前一个 Argmax 输出”标记；
  CModel runner 在同一个 `npu_model_t`、DDR 映像、L1BUF 和 KV ring 上连续执行，
  不会在 token 边界重置 KV。`make qwen25-cmodel-static-decode` 固化了生成和
  执行入口。
- 输入“你好”的 30-position ChatML prefill 最终生成 token `108386`，解码为
  “你好”，与 CPU 量化参考的首 token 一致。第 31 个 position 确实将
  `108386` 动态回灌，生成 token `37945`，连续文字为“你好，请”。CPU 量化
  参考第二 token 为 `3837`（“，”）；两者开头语义均正常，但尚未逐 token
  同步，因此本次只登记跨 token 执行与可读前缀，不登记为长对话语义通过。
- prefill 共执行 **3,741,207,714 cycle**，首个 decode position 为
  **204,823,780 cycle**，折合 **0.4882 token/s@100 MHz**。全程 DMA active
  **3,683,007,648 cycle（93.3%）**，Matrix MAC active 300,254,592 cycle。当前每增加
  一个 KV position，QK/PV 分片约增加 3,264 条命令和 517 万周期；这种指令
  展开方式不能扩展到 1024/4096 token。下一阶段需将 QK/PV 改为矩阵单元或
  Complex 流式分段归约，并消除每 position 重复的权重 DMA；未完成这两项前，
  不启动 SoC 三轮性能验收。证据日志为
  `.work/logs/qwen25_static_full_prompt_decode1_cmodel_20260911.log`。

## 2026-09-11：GQA K/V 单次读取与 L1 历史复用

- 定位出原调度对每层、每个历史 position 执行 14 次 QK `GATHER_ND`
  和 1 次 PV `GATHER_ND`。Qwen2.5 的 14 个 Query Head 只共享 2 个 KV Head，同一
  512-byte K/V pair 因此被重复从 DDR 读取 15 次。新调度在每层开始时将
  每个历史 K/V pair 只 gather 一次到 L1 `0xF0000` 起始的连续区域，后续 QK
  和 PV 共用该副本。1129 条记录最高占用 578,048 byte，末地址低于
  1536 KiB L1BUF 上限。
- 每层、每个历史 position 删除 14 条重复 `COPY_1D` 和 14 条重复
  `GATHER_ND`。position-0 完整 24 层图的命令数从 55,038 降至 **54,366**，
  减少 672 条。输出 token 保持 `49653`，输出镜像 SHA-256 保持
  `ad96433c7fc22b2b41436617a2185a32e7a7ae6c2474bebb371cb25cb8a139af`，与 MQR2
  基线逐 byte 相同。
- CModel 周期从 49,759,702 降至 **45,048,646**，减少 4,711,056 cycle
  （**9.47%**）；100 MHz 诊断吞吐从 2.0097 提升至 **2.2198 token/s**。
  DMA active 从 42,765,276 降至 38,054,220 cycle，Matrix MAC active 保持
  8,274,432 cycle。该结果证明用 L1 容量换取 GQA 历史数据复用能够直接
  降低调度周期；下一步继续合并 QK/PV 的 1×1×64 和 1×16×1 小 GEMM。
  证据日志为 `.work/logs/qwen25_static_full_gqa_kv_l1_position0_20260911.log`。

## 2026-09-11：CModel 32 项任务表连续补槽

- 静态全图 runner 不再每提交 32 条命令就等待全核空闲。新模式先填满
  32-entry task table，每当任务完成并回收槽位时立即提交后续命令，只在
  `EVENT_REARM`、全局地址窗口切换和逐层诊断检查点排空。该行为对应 SoC
  上 CPU 在 NPU 运行时持续预填指令 FIFO；环境变量
  `QWEN25_CMODEL_BATCH_DRAIN=1` 保留旧的逐 32 条排空对照模式。
- 在 GQA K/V L1 复用图上，连续补槽将 position-0 周期从 45,048,646 降至
  **44,499,903**，减少 548,743 cycle（**1.22%**），100 MHz 吞吐提升至
  **2.2472 token/s**。DMA/Matrix 重叠从 1,689,799 提升至 2,237,042 cycle。
  输出 token 仍为 `49653`，输出镜像 SHA-256 与旧提交模式逐 byte 一致。
  证据日志为
  `.work/logs/qwen25_static_full_gqa_kv_l1_stream_position0_20260911.log`。
- 连续补槽只额外挽回 1.22%，说明主要性能缺口仍在权重读取和细粒度
  Matrix 指令间的依赖。后续性能验收统一以开启 DDR timing 的 RTL SoC 为准：
  三轮 generation 平均不超过 47,619,047 cycle/token，即至少 2.1 token/s；
  CModel 只承担静态量化数值、指令功能与优化方向的预检，不再设置独立吞吐门槛。

## 2026-09-11：恢复静态全图 CModel 对话命令

- `make qwen25-cmodel-chat` 不再退出报错，现直接调用 24 层静态量化全图生成器和
  persistent-KV CModel runner。入口接受 `QWEN25_CMODEL_PROMPT` 以及
  `QWEN25_CMODEL_CHAT_ARGS='--max-new-tokens N --max-context-tokens M'`，逐 token
  使用本地 tokenizer 输出文字；默认“你好”、2 个输出 token、32-position 有界上下文。
- 该入口与 `qwen25-cmodel-composition-diagnostic` 分离：前者覆盖静态 embedding、全部
  Linear、RMSNorm、RoPE、QK/PV、Softmax、SwiGLU、残差、KV、LM Head 和 Argmax，后者
  仍只用于组合算子诊断。参数检查会在 prompt 与生成位置超过上下文上限时立即报错，避免
  静默截断 KV。
- 当前静态尾部仍是 Argmax，因此该命令用于数值和连续 KV 功能核验，不作为官方采样的
  三轮发布验收。正式 SoC 路径仍使用 NPU Top-K 候选与 temperature 0.7、top-p 0.8、
  top-k 20、repetition penalty 1.1、seed 42；性能唯一门槛为 DDR timing 开启时
  2.1 token/s。

### SoC 2.1 token/s 定向性能计数

- 完整 token CModel runner 新增 DMA stall、Matrix 任务重叠、Matrix/Complex 重叠、
  Matrix hazard/operand stall 和 Complex active 计数。对同一 GQA-L1/连续补槽图复跑后，
  输出 token `49653` 和总周期 **44,499,903** 均保持不变。
- 计数结果为 DMA active 38,054,220、DDR 读取 269,798,016 byte/135,113 次事务、
  DMA/compute overlap 2,237,042、Complex active 353,747；DMA stall、Matrix hazard stall、
  Matrix operand stall 和 L1 bank stall 均为 0。说明当前 CModel 内没有局部握手阻塞，
  性能主要受大量短 DDR 事务和图级顺序依赖限制。按 100 MHz 折合 2.2472 token/s，
  相对 SoC 2.1 门槛仅有 3,119,144 cycle（6.55%）余量，必须以 DDR timing RTL 实测确认。
  证据日志为
  `.work/logs/qwen25_static_full_gqa_kv_l1_stream_telemetry_position0_20260911.log`。

## 2026-09-11：DDR 时序 SoC 完整数值图基准入口

- 新增 `qwen25-soc-numeric-package`、`sim-qwen25-numeric-build` 和
  `sim-qwen25-numeric`。该路径把已由 CModel 验证的 position-0 完整 24 层静态图装入
  `Q25FUL1` 内存布局，并通过正式 RV64 裸机 runtime、NPU AXI 和开启时序的 DDR 模型
  执行。manifest 明确标记 `release_sampling_executable=false` 和
  `three_turn_acceptance=false`，所以单位置 Argmax 数值基准不能冒充正式三轮采样验收。
- 数值包逐项校验源 artifact 的长度和 SHA-256，拒绝 activation replay；固件从 header
  读取 CModel 预期 token，并在完整 NPU 图结束后逐 token 比较。当前 position-0 包输入
  token 为 `151644`，CModel 预期输出为 `49653`，命令数为 54,366。
- 修正 SoC 全局地址配置对 24-bit AREF 窗口的解释。`region_bytes` 现在描述单个 16 MiB
  编码窗口；完整 embedding、权重和 KV backing object 仍由 package-wide AXI 范围保护，
  `SET_WEIGHT_WINDOW`/`SET_KV_WINDOW` 负责翻页。修复前驱动在会话初始化返回
  `QWEN25_FULL_EDEVICE`；修复后已进入完整图执行并持续保持 8 项任务表满载。
- DDR timing 首次完整执行在 **87,957,848 cycle** 结束，折合 100 MHz 下约
  **1.137 token/s**，低于 47,619,047 cycle/token（2.1 token/s）门槛。RTL 输出 token
  为 `99430`，与同一静态图 CModel 的 `49653` 不一致，因此该轮只证明完整 SoC 图能够
  执行至输出，不能登记为数值验证通过。85,000,000 cycle 采样时 Matrix active PE slot
  利用率约 99.45%（57,480,192/57,800,064），主要缺口在 DDR 搬运、图级流水和 RTL/CModel
  数值一致性；下一步按层检查点定位首次分歧。证据日志为
  `.work/logs/qwen25_static_numeric_soc_ddr_position0_20260911.log`。

## 2026-09-11：Qwen2.5 静态 CModel 交互终端

- `make qwen25-cmodel-chat` 默认进入 `你>` 交互循环，支持 `/help`、`/clear`、`/exit`。
  每轮保留 user/assistant 历史并使用同一 ChatML 模板生成下一轮静态图；单轮 prefill 与
  decode 共用一个 CModel 和 KV ring，逐 token 输出可见文字。
- `<|im_end|>` 和 tokenizer EOS 之后的内部有界解码结果不再打印或加入对话文字。自动化
  单轮测试改用 `QWEN25_CMODEL_CHAT_PROMPT` 显式传入 prompt，避免交互入口被 Makefile
  默认值静默改成一次性测试。
- 当前每次新 user turn 会重新编译和执行完整历史，这保证多轮量化语义可验证，但启动延迟
  仍高。默认上下文上限设为硬件 KV 容量 1129，避免入口仍因旧的 32-token 测试默认值无法
  开始第二轮；后续正式 SoC runtime 使用预编译 position program 和持久 KV，不采用逐轮重编译。

## 2026-09-11：恢复各投影内部 DMA/Matrix 依赖图

- 完整图不再把 O-Proj、Gate-Proj、Up-Proj 和 Down-Proj 的全部操作强制改为
  `ordered`。编译器保留各 compact-panel GEMM 原始依赖，通过 ordered 边界把单层 921 个
  依赖生产者切成不超过 255 个 Event 的复用池；无需扩大硬件 Event 表。
- position-0 完整 24 层 CModel 的输出 token 保持 `49653`。周期从 44,499,903 降到
  **40,927,564**，减少 3,572,339 cycle（**8.03%**）；100 MHz 诊断吞吐从
  2.2472 提升到 **2.4433 token/s**。DMA active 保持 38,054,220，Matrix MAC active
  保持 8,274,432，DMA/计算重叠由 2,237,042 增至 **5,849,173 cycle**。

## 2026-09-11：分离 SoC 单 token 逐层诊断与连续性能执行

- `qwen25_static_numeric_soc_package.py` 新增 `--continuous`。逐层诊断包继续携带
  24 个层边界和 24×896 个 INT16 CModel golden；连续包仍校验同一个 CModel 输出
  token、命令 SHA、权重及参数镜像，但不嵌入检查点载荷。
- 裸机固件根据包中 `Q25DBG1` 头选择执行方式：有诊断头时逐层停机并逐元素比较；无诊断
  头时调用生产路径 `qwen25_full_run_token()`，完整命令流只提交一次。这样最终周期不再包含
  24 次人为的 Program clear、Event 重建、L1 读取和 UART 层日志开销。
- 新增 `make qwen25-soc-numeric-performance-package` 生成连续执行包。单元测试覆盖两种
  包布局，3 项 package 测试通过；RV64 `-O3 -Werror` 裸机程序重新构建通过。
- 事件复用使命令数由 54,366 增至 74,262；新增命令是显式 EVENT_REARM，换取投影内部
  流水并行。数值与周期证据为
  `.work/logs/qwen25_static_full_parallel_projection_v2_position0_20260911.log`。该结果尚未达到
  2.7 token/s，且最终性能仍以 DDR timing SoC 的 2.1 token/s 门槛判定。

## 2026-09-11：SoC/CModel 逐层数值校验与 Gather 索引修复

- position-0 数值包现在携带 24 个编译器层检查点，以及同一静态图 CModel 产生的
  `24 × 896` 个 INT16 层输出。RV64 裸机诊断程序按检查点分段启动原生 NPU 指令，
  每层逐 32 bit 比较 L1BUF 输出；包格式同时支持单个首层内部探针，用于在不运行完整
  token 的情况下二分定位首次分歧。所有期望值均来自 CModel 实际执行结果，包生成器会
  校验 output token、尺寸、命令边界和 SHA-256，避免手写 oracle 掩盖错误。
- 首次诊断表明第 0 条 embedding `GATHER_ND` 已经分歧：软件向 L1 `0x10000` 写入
  token `151644`，RTL 却从索引地址 0 读取 token 0。根因是 scheduler 的紧凑 DMA
  描述符 staging 将 `[255:128]` 全部置零，误删了 Gather 使用的
  `index_base[191:128]`。修复保留 `[191:128]`、仅清零未使用的 `[255:192]`，紧凑
  描述符仍为 1512 bit，没有增加寄存器位宽或调度周期。
- 新增非零 `index_base=0x10000` 的 inline scheduler 回归，验证描述符经过解码、同步
  命令 RAM、紧凑 staging 和 DMA 派发后仍保持正确。修复后的 DDR timing SoC 探针
  完整匹配 token 151644 对应的 896-byte embedding，随后第 0 层的 896 个 INT16
  输出也全部匹配 CModel；该修复同时纠正所有 `GATHER_ND`/`SCATTER_ND` 的非零索引
  地址传递。完整 24 层检查仍作为 SoC 首 token 数值验收继续执行。
- 逐层诊断在每个 segment 完成后需要 `PROGRAM_CLEAR`，该操作会主动清空 Event 表。
  因此下一 segment 开头由连续整图生成的 `EVENT_REARM` 不再合法。诊断 runtime 现在仅跳过
  segment 起始处连续的 rearm barrier，层内 rearm 原样执行，并在日志记录跳过数量；正式
  单次整图路径不执行该处理。修正后 layer 1 跳过 87 条段首 rearm，并以 3,154,026 cycle
  完成，其 896 个 INT16 输出继续逐字匹配 CModel。设备失败日志同时增加 program 地址、
  command 数、driver 返回码、硬件 error status 和 submitted/completed 计数，便于区分数值
  分歧、事件协议错误和总线错误。

## 2026-09-11：Complex 阶段内预取首个投影面板

- 完整 token 编译器把 Q/O/Gate/Down 投影开头的 bias、首块权重和重量化参数 DMA 链
  移入前置 Complex 阶段。移动后的 DMA 只保留链内依赖，第一条 Matrix 指令作为 ordered
  汇合点，同时等待 Complex 结果与预取数据；由此避免形成指向后续 Complex 指令的反向依赖。
- 真实 24 层 AWQ 图完成汇编，74,330 条命令的依赖顺序检查通过。position-0 完整 CModel
  输出 token 保持 `49653`，24 个层输出均执行完成；周期从 40,927,564 降至
  **40,921,622**，减少 5,942 cycle（0.0145%），100 MHz 下为 **2.4437 token/s**。
  该首块预取只验证跨引擎依赖改写可行，距离 2.7 token/s 的 37,037,037 cycle 门槛仍差
  3,884,585 cycle；下一步需将同类预取扩展成投影面板双缓冲流水。
- 单元测试覆盖预取链去除未来依赖、保留链内依赖和 Matrix ordered 汇合；5 项完整图结构
  测试通过。CModel 证据由候选目录
  `.work/tmp/qwen25_prefetch_candidate_20260911/` 保存。

## 2026-09-11：Qwen2.5 CPU 量化终端快速启动与流式可见性

- `make qwen25-cpu-chat` 不再隐式依赖模型 composition 和 `.npu` 包导出。交互入口只构建
  发生源码变化的本机可执行文件，并检查已显式导出的量化包存在；模型更新继续由
  `make qwen25-awq-cpu-package` 管理。这样编译器文件时间戳变化不会在每次聊天前触发
  0.5B 权重重排。
- CPU 同步量化路径可通过 `QWEN_NPU_PREFILL_PROGRESS=1` 输出
  `QWEN_PREFILL_PROGRESS`，起始、每四个 prompt token 和完成点均立即刷新；交互终端默认
  不显示诊断进度。生成阶段始终保持逐 token 解码与 `stdout` flush。
- 实测输入“你好”时 prefill 为 30 个 ChatML token，进度从 `0/30` 连续推进至 `30/30`，
  随后立即输出“你好”。再次执行的 `make -n qwen25-cpu-chat` 不包含 compositor 或模型包
  导出命令；7 项 C++ 对话前端回归通过。

## 2026-09-11：恢复 Qwen2.5 AWQ 浮点算子 CPU 对照后端

- 新增 `make qwen25-cpu-float-package` 和 `make qwen25-cpu-float-chat`。它们使用当前
  INT4 AWQ checkpoint，不读取旧 dense 模型；线性层反量化后参与浮点运算，FP16
  embedding/共享 lm_head 保持原模型语义。
- 新 package marker=1 与静态 W4A8 marker=3 分离。`--require-awq-float-reference` 会拒绝
  composition-bound 静态包和非 CPU 后端，避免参考结果来源混淆。
- 输入“你好，请简短介绍你自己。”可正确输出 Qwen/阿里云身份介绍，与同模型 Python GPU
  输出语义一致；greedy 32-token 输出前缀进一步做到逐字一致。该结果建立量化精度排查
  基线，不计入 CModel 或 SoC 性能验收。
- 三轮、每轮最多 256 token 的 CPU/GPU 对照均能完成自我介绍和人工智能发展概述，并同样
  无法正确执行第三轮复杂历史总结。该共同失败登记为 0.5B AWQ 模型能力边界，不能误判为
  C++ AWQ 解包误差；KV 精度门禁改用浮点基线可以完成的历史承接提示。

## 2026-09-11：INT16 SwiGLU 候选回退

- 候选删除 gate/up 的 INT16→INT8 早期重量化，复用现有 Complex INT16 QACT/QMUL，并在
  down-projection 前统一转为 INT8。完整图命令减少 456 条，position-0 周期减少 33,288。
- 相同 MQR3 composition、calibration、ChatML“你好”和 persistent KV 下，原 INT8 路径
  输出 `108386（你好）`；INT16 候选输出 `102104（回答）`。完整 prompt 总周期仅降低
  0.074%，但首 token 错误，故候选 RTL/编译器代码全部回退，不形成正向实现提交。
- CPU 真正浮点 SwiGLU 对照能恢复 `108386` 且 top-1/top-2 间隔为 4.586811。后续优先
  增加可流水的浮点 SiLU/SwiGLU 语义或经过训练/平滑的量化方案，并继续复用 Complex 共享
  FP32 乘加资源；任何方案先过完整 ChatML token 门禁再评价周期。

## 2026-09-11：MQR3 单槽对称重量化参数

- 为 Qwen2.5 对称 W4A8 的 Matrix grouped requant 增加 `MQR3`。每个 16-lane profile
  由 MQR2 的 128 byte 压到一个 64-byte L1 槽：每 lane 使用 32 bit，包含 22-bit
  multiplier、相对 23 的 4-bit shift、signed INT4 weight zero point 和 2-bit output
  dtype。它仅用于 input/output zero point 均为 0、全 dtype 范围 clamp、16 路
  per-output、`weight_sum=0` 的对称路径；一般 affine 量化继续使用 MQR1/MQR2。
- 128-bit Matrix 指令复用 `requant_profile[8]` 选择 MQR3，不增加指令宽度。汇编器同时
  校验显式格式字段与槽位 bit 8 一致，编译器在 lowering 阶段提前拒绝不匹配的槽位，避免
  将 64-byte profile 误按 128-byte 解释。CModel、inline decoder 和 Matrix controller
  均按相同布局解码。
- 同一 streaming feeder、首块预取及投影内部事件流水下，position-0 完整 24 层图从
  MQR2 的 39,422,765 cycle 降到 **37,894,841 cycle**，减少 1,527,924 cycle
  （3.876%）；100 MHz 诊断吞吐从 2.5366 提升到 **2.6389 token/s**。输出 token 均为
  `49653`，完整输出镜像 SHA-256 均为
  `ad96433c7fc22b2b41436617a2185a32e7a7ae6c2474bebb371cb25cb8a139af`。
- Python lowering/assembler、真实 AWQ segment CModel、CModel 43 项完整回归、Matrix RTL
  无背压/带 panel gap 测试均通过；RTL 逐通道 MQR3 输出与整数参考一致。inline decoder
  测试确认 profile 257 映射为 64-byte region 和 L1 地址 `0x04840`。该结果距离
  2.7 token/s 的 37,037,037-cycle 门槛仍差 857,804 cycle，不能登记为目标达成。

## 2026-09-11：Qwen2.5 重量化 Profile 观测与三轮 CPU 门禁

- 校准器在保持现有 per-tensor runtime profile 不变的前提下，为全部量化 Linear 输入和
  输出增加逐通道 min/max、absolute max 和对称 INT8 scale candidate。候选字段明确标记
  `runtime_selected=false`，用于后续 SmoothQuant/Outlier Suppression 等价变换和 block
  reconstruction 搜索，不能被导出器误当成已经批准的运行时逐通道 scale。
- 新增 AWQ 浮点与同步量化 CPU 共用的三轮事实保持门禁。固定采样参数、token trace、模型包
  SHA 和停止符检查，依次验证“记住 314159”“只回答 314159”“同时保留 Qwen 与 314159”。
  浮点包三轮全部通过，耗时 91.18 s；当前量化包也通过最低语义门槛，耗时 334.58 s，第三轮
  文本存在不自然的加号分词，因此仍需开放式长对话质量测试。
- 校准器 12 项单元测试通过，覆盖逐通道统计的维度、跨观测 elementwise 合并、binary32
  scale 和非 Linear 边界不扩张。profile 算法调研、公式、硬件约束和下一步搜索流程记录在
  `docs/logs/LLM量化推理优化.md`。
- 真实 Qwen2.5 AWQ 校准生成 336 个 Linear 边界的逐通道统计并通过 SHA 校验。layer 21、3、
  2 的 down-proj output 最大/中位 channel amax 分别达到 867.32、649.77、371.48；layer 21
  和 2 down-proj input 达到 344.82、277.64。该数据确认全张量 absolute-max profile 会让
  普通通道只占不到一个量化步长，下一轮优先对这些 MLP block 搜索平滑和混合精度方案。

## 2026-09-11：Qwen2.5 多轮 per-channel A8 平滑

- 新增 271-token、3 用户轮次的代表性校准 transcript，以及独立的 channel calibration 和
  SmoothQuant profile Make 目标。profile 绑定模型与校准 SHA、层号、算子角色和完整通道
  factor；默认 AWQ 包导出现在显式依赖该 profile，缺失时由 Make 先生成。
- Q/K/V 与 gate/up 分别共享 RMSNorm 后的 per-channel 等价变换。factor 折叠进 Norm gamma，
  consumer 权重按原生 group-128 affine UINT4 重新量化；运行时 GEMM 继续使用一个动态
  per-token A8 scale，因此没有逐通道运行时乘法或额外 NPU 指令。
- 默认量化包 SHA-256 为
  `e92664a24602d4672a4825721525d4e3f781035d58b939fa1e2662b4cb999f7c`。三轮事实门禁全部
  通过，依次输出“已记住”、`314159` 和 `Qwen+314159=Qwen214159`；“你好”可输出自然完整
  问候并正常停止。21 项量化/校准单元测试以及 `-O3 -fopenmp -march=native` CPU 构建通过。
- 平滑后静态 scale 收缩和 Norm INT16 保留两类候选均在三轮门禁退化，未进入默认路径。
  开放式知识回答仍存在明显事实幻觉，本里程碑只确认短对话和跨轮事实保持，不登记为长对话
  精度完成，也不开始 CModel/SoC 性能验收。

## 2026-09-11：Qwen2.5 W4A8 多样本校准语料

- 校准器支持版本化的独立对话语料，同时兼容旧单 transcript 输入。一次模型加载可依次处理
  不同长度的 prompt，合并 Linear 逐通道范围及逐样本 Attention QK/Softmax/PV 统计；产物
  同时保留首样本兼容字段和完整 `prompts`、`reference_first_tokens` 清单。
- 首轮语料覆盖 8 个样本、20 条消息、10 个用户轮次和 30～163 token 长度，真实模型校准
  完成 531 个张量与 24 层 Attention 的 8 样本观测，校准 SHA-256 为
  `4cba6e7c338446302c18a00ef0700aa6ad9dcfbcf4738c301f98698d5f567583`。
- 基于全样本 absolute maximum 的候选第三轮丢失 `314159`，故没有替换默认 profile。该负向
  数值结果记录在量化专题与专家审查报告中；本次合入范围仅为可复核的多样本校准能力、语料
  和测试，下一步转向百分位裁剪与 block 输出重构。

## 2026-09-11：W4A8 K-group 单次最终舍入候选

- 新增 `llm-group-single-round-v4` CPU 同步量化合同。它保持 v3 的 W4、逐 group A8、FP32
  SwiGLU 和 INT16 logits，只将各 group 的 Q31 乘积对齐到 128 bit 公共指数域，完成全部
  累加后执行一次 nearest-even 舍入；默认 profile 不变。
- 在同一 8 样本 calibration 下，v3 三轮事实门禁第三轮丢失 `314159`，v4 完整输出
  “Qwen’s favorite number is 314159.”，四项检查全部通过且三轮正常停止。候选包 SHA-256
  为 `9a85f833ed4f71c8a185e45805b89d6273cdc515a9bb4158c5c28b977888f41d`。
- `-O3 -Werror -Wpedantic` CPU 构建和 8 项量化合同测试通过。该候选仍需开放三轮语义和
  teacher-forced logits 验收；RTL 累加器位宽须由真实范围统计决定，不能直接采用 CPU 的
  128 bit 诊断宽度。

## 2026-09-11：W4A8 块级高精度边界与成对语义门禁

- 新增 `llm-group-single-round-fp32-attention-v5` 和
  `llm-w4a8-fp32-block-v6` 两级隔离 profile。v5 只恢复 Attention 中间运算；v6 保持所有
  Linear 为原生 AWQ W4×动态 group A8，同时让 Norm、Attention、SwiGLU、残差和层间状态
  保持 FP32 到下一 Linear 入口。profile 由包内 flag 固化，不依赖运行时环境变量。
- 修复三轮事实门禁第三问的歧义，并先用 Python AWQ 基线验证问题本身。v6 与 Python 均依次
  输出“已记住。”、`314159`、`Qwen 314159` 且正常停止；v6 远端 12 线程耗时 17.41 s，包
  SHA-256 为
  `4e7f6568e4c03cc10b11990b32e6b65677cd96cfd438ce2ba55b7974cb5691cb`。
- 相同采样设置的开放 3×128-token 对照中，Python 与 v6 都保持跨轮名称并在第二轮共同漏写
  DDR，第三轮均包含“星河”“山海”、DDR 和 KV Cache。v6 仍有额外复读和概念偏移，因此
  只登记为定位精度损失的正向里程碑，不登记为长对话精度完成。下一步对齐 CModel 已使用的
  `FP32_MAC` 分组累加语义，取消 CPU Linear 输出的统一 INT16 截断。

## 2026-09-11：CPU W4A8 与 NPU FP32 group 累加合同对齐

- 新增 `llm-w4a8-fp32-group-accum-v7`。CPU 参考不再把各 AWQ group 合并到统一 INT16
  Linear 输出，而是复用 NPU 已具备的 `FP32_MAC` 数学合同，在 W4×A8、INT32 组内累加后
  乘逐行/逐输出 scale 并累加 FP32 prior；LM head 同样保留 FP32 logits。
- 平滑 v7 三轮事实门禁与 Python AWQ 基线逐字一致。10 条独立提示的 top-8 对照中，Python
  top-1 命中保持 8/10，共同 token 的相对 logit-gap MAE 相对 v6 从 0.7964 降到 0.7268。
  候选包 SHA-256 为
  `01b39b989fcdb7da23a153764756f5d35cb501a3b824f86177a397ef589849e6`。
- 无 channel smooth 的严格 A/B 在事实门禁中把 `314159` 错成 `1234567891`，top-1 命中降到
  7/10，logit-gap MAE 升到 0.9005，故判负。平滑 v7 的单次开放三轮仍出现 QWQ/QQQ 概念
  退化，当前只作为软硬件合同和数值误差的正向里程碑，不登记为长对话精度完成。

## 2026-09-11：跨后端固定 token logits 诊断

- Python AWQ 与 CPU W4A8 对话后端支持通过 `QWEN_CHAT_TEACHER_FORCE_IDS` 接收相同的强制
  token 序列，并在每步强制写入 KV 前输出 top-k logits。输入校验拒绝空列表、非数字、越界
  token 和超过 4096 项的序列；自由采样行为保持不变。
- “你好”30-token 固定轨迹中，v7 与 Python 的 top-1 一致率为 26/30，强制 token 在 CPU
  top-32 中为 30/30，平均 top-32 重合为 24.2/32。该工具能够定位第一次量化排序翻转，后续
  量化候选不再用分叉后的自由采样 logits 判断误差积累。
- 远端执行 22 项量化/worker 测试通过，`-O3 -fopenmp -march=native` CPU 对话程序构建通过。
  固定 W4 码本的简单 scale-only 权重拟合在三轮事实门禁失败，负向数值结论记入量化专题，
  不作为功能里程碑合入。

## 2026-09-11：Per-token A8 宽定点 Matrix CPU Golden

- 新增 `llm-w4a8-token-dynamic-*` 四组实验 profile，把 A8 改为整行 per-token dynamic，W4
  保持原生 AWQ group-128。v9 FP32 group 对照通过三轮事实门禁，证明 per-token A8 粒度可用。
- v8 公共 shift 与 v10 独立 shift 宽累加在静态 INT16 output scale 下均于第三轮丢失
  `314159`；v11 增加 row absmax 驱动的动态 2 的幂 INT16 输出 scale 后，三轮依次正确输出
  “已记住。”、`314159`、`Qwen 314159` 并正常停止。v11 包 SHA-256 为
  `726a3b5b3c0f528ea112b8701cf40f3f8d5733792cb3ea6d8e8a28f677833518`。
- “你好”30-position 固定轨迹中，v11 与 Python AWQ 的 top-1 一致率为 25/30，与 v7
  FP32-group 基线为 29/30；说明动态输出范围使整数宽累加接近 FP32 group 数值路径。
- 本里程碑只合入编译器 profile、CPU golden 与合同测试。RTL 后续需实现 per-token scale
  旁路、约 72-bit 候选宽累加、末端一次 RNE 和动态输出归一化；在硬件验证前不登记为
  CModel/SoC 已支持。
- 后续 3×128-token 开放中文对话未通过：第二轮丢失跨轮词语，第三轮出现“哨河”“DRA”等
  偏移。因此该 profile 不替换默认部署 profile；负向语义结果详见量化专题文档。

## 2026-09-12：Qwen2.5 常驻 CModel token 会话闭环

- `qwen25_static_prompt_cmodel_runner` 新增 `--session` 行协议。在进程初始化后，
  `HOST_TOKEN <id>` 由宿主写入下一个绝对 position，`FEEDBACK_TOKEN` 则把上一个 NPU
  Argmax token 写入下一个 position；CModel、L1、DDR、KV ring 与累计周期均不重建。每一步
  立即输出并刷新 `QWEN25_CMODEL_SESSION_STEP`，可由终端逐 token 解码。
- 新增 `qwen25_static_cmodel_session_chat.py` 与 Make 目标
  `qwen25-cmodel-session-chat`、`qwen25-cmodel-session-three-turn`。前端只保留 ChatML
  token 历史和待反馈 token；它不会在轮次之间调用静态 prompt 导出器。三轮目标复用既有
  oracle 的三条中文 prompt，适合用 `nohup make qwen25-cmodel-session-three-turn ...` 后台执行。
- 当前位置专用 prompt artifact 的 position 数决定会话上限。现有“你好”31-position artifact
  可以验证真实首 token 和 feedback 闭环；1024-token 运行必须预先提供包含至少 1024 个连续
  position program 的 artifact。由于现有编译器将 RoPE/KV history 索引静态展开，该长上下文
  artifact 的常量规模仍是已知瓶颈；本次不把接口完成误报为 1024-token 性能或语义验收通过。
- 三轮后台入口为：
  `nohup make qwen25-cmodel-session-three-turn QWEN25_CMODEL_SESSION_ARTIFACT=/path/to/1024-position-artifact QWEN25_CMODEL_SESSION_THREE_TURN_ARGS='--max-new-tokens 341' > .work/logs/qwen25_cmodel_session_three_turn.log 2>&1 &`。
  该命令在启动时一次加载 artifact；每轮之间仅输入 token 行，不会重新导出或重启 CModel。

### 常驻会话逐 token 性能证据

- `--session` 每次执行前保存 `npu_perf_t`，执行后输出该 position 的
  `core_active`、`dma_active`、DDR 读写字节、流式读事务数、DMA/计算重叠、
  Matrix MAC/累加、Complex FP 以及 L1/Matrix 停顿。记录使用独立的
  `QWEN25_CMODEL_SESSION_PERF` 行，与逐 token 文字输出同步刷新，可直接用于
  31/1024-position 阶段耗时占比报告，不再用 position 0 的累计数推测长上下文。
- 远端已用 `-std=c11 -O3 -Wall -Wextra -Werror -Wpedantic` 对更新后的
  runner 完成编译；该修改只增加观测性，不改变任务提交、KV 保留或数值路径。

## 2026-09-12：MQR4 per-token W4A8 CModel Golden

- CModel 新增带 magic 和 version 的 `MQR4_WIDE_DYNAMIC` 直接功能路径，旧
  MQR1/MQR2/MQR3 解析与执行保持不变。该路径与 CPU v11 运行时合同一致：每 token
  以 `clip·absmax/127` 生成动态 A8 scale，下限为 `2^-24`；权重使用 W4 group-128
  scale/zero-point；各 group 乘积在公共指数域中跨 group 宽累加，加入偏置后以整行
  absmax 确定动态 INT16 输出 scale，最后只执行一次 nearest-even 舍入。
- 路径不分配隐式堆内存，激活码、公共 shift 和 128 bit 宽累加临时区均由描述符
  显式给出。1 MiB L1 下，`K=4864` 的 source+A8+scale 最小常驻量为
  `19,456+4,864+4=24,324 B`。LM head 的 151,936 列宽累加区为 2,430,976 B，
  INT16 输出为 303,872 B，因此宽累加区、输出和 shift 允许放在 DDR，不依赖
  历史 1536 KiB L1 假设。
- 共享 Python fixture 直接调用 v11 Matrix ABI 合同，在 `K=256, N=3`、两个 group
  下逐阶段比对 A8 码、每列公共 shift、128 bit 对齐累加值、整行 shift、INT16 码
  和输出 scale。本地优化构建、ASan/UBSan 构建均为 44/44 测试通过；远端
  `-Werror -Wpedantic` 优化构建与 44/44 测试通过。
- v19/v20 只应替换离线拟合得到的 float32 scale、clipping、bias 和包哈希，不改动
  上述 v11 运行时算术。当前 MQR4 为 CModel 数值 golden API，线上指令、编译器降低、
  驱动提交和 RTL 尚需按同一版本合同接入；本里程碑不登记为完整对话或 2.7 token/s
  性能验收通过。

## 2026-09-12：MQR4 原生 package 到完整首 token 闭环

- 新增 `llm-w4a8-token-dynamic-mqr4-v20`，在 v11 的 per-token A8、W4
  group-128、跨 group 宽累加、动态 INT16 输出基础上，显式启用每输出通道公共
  fixed-point shift。保留既有 v11 profile，不用新语义覆盖历史实验结果。导出器只在量化
  flags 与 v20 完全相等时写入 64 字节 `npu.mqr4.contract.v1`，其中固定记录 group-128、
  1 MiB L1、binary32 source、Direct signed W4、128 bit accumulator 和动态 INT16 output。
- native chat 的 `backend=cmodel` 读取并严格校验上述 artifact 合同，把 package 中的 Direct
  INT4 权重一次性重排为 MQR4 panel，并逐 Linear 调用
  `npu_matrix_mqr4_wide_dynamic_execute`。RoPE、RMSNorm、attention、residual 与 SwiGLU 按
  v20 的 FP32 block 合同执行；`qwen25-cmodel-chat` 已切换到该真实 tokenizer/KV/session
  入口，旧 position 静态图保留为 `qwen25-cmodel-static-chat`。
- 远端以 `-O3 -Wall -Wextra -Werror -Wpedantic` 完成 C/C++ 构建。使用 v20 离线
  reconstruction 数据、`QWEN_NPU_QUANT_PROMPT_PREFIX_TOKENS=1` 和输入“你好”执行完整
  24 层首 token：CPU 与 CModel 都输出 `ascus`；410 个同名阶段检查点共 748,800 个
  FP32 值逐元素一致，不一致数为 0，最大绝对误差为 0。
- 同一远端运行的进程墙钟为 CPU 1.44 s、CModel 19.44 s；该数字包含 package 加载、首次
  权重重排和终端启动开销，只用于证明最小闭环可执行，不登记为 2.7 token/s 性能达标。
  下一步应将 MQR4 权重布局下沉到离线 artifact，并按 Linear 周期统计优化 CModel 热点。
### MQR4 RTL 指令入口预留

- 外部 6-bit command field `48` 现在映射为 Matrix 内部 opcode `0x47`
  `NPU_MATRIX_MQR4_GEMM`。该 opcode 与现有 Direct 阵列共用 Matrix engine/PE，
  不建立独立的计算引擎；历史 command field `35` 及 MQR1/MQR2/MQR3 语义保持不变。
- MQR4 明确只接受 256-byte 外部 descriptor。inline `cmd128` 解码器对 field `48`
  显式拒绝，因为其 FP32 source、W4、profile、A8、128-bit wide scratch 和 output
  等绑定无法放入 80-bit payload。`tb_inline_scheduler_smoke` 增加该拒绝和 opcode
  map 检查；相关 RTL 以 Verilator lint 通过。
- 该入口尚不等于完整 MQR4 RTL：冻结 ABI 允许 profile、output、wide scratch 等放在
  DDR，而 Matrix 现有端口只有 L1/panel、没有 MIF 主口。尤其 LM head
  `N=151936` 的 wide scratch 为 2,430,976 B，超过 1 MiB L1；将其拆为 `N=16`
  Direct tile 会改变整行 scale 与一次 RNE 合同。后续 controller 必须增加受支持的
  MIF/跨 tile 宽累加机制，或在遇到不支持的 DDR region 时 fail-closed，不能把旧 MQR3
  当作 MQR4 通过。

### MQR4 tiled wide-domain reduce primitive

- 新增 `npu_matrix_mqr4_summary_reduce` 与 `npu_matrix_mqr4_final_rne`。前者逐项合并
  `{tile_max_abs_raw, tile_row_shift}`，在较大指数出现时重对齐历史最大值；后者把一个
  signed-128 raw accumulator 对齐到全局 row shift 后执行一次 nearest-even rounding 并饱和为
  INT16。两者的溢出信号使 controller 能 fail-closed，而不是静默截断。
- 该单元是 MQR4 全 N 三段调度的 REDUCE/FINAL 算术基础：ACCUMULATE 为每个 N tile 写出 raw
  wide、column common-shift 与 tile summary；DMA 将其流式保存在 DDR；REDUCE 在 NPU 内得到
  全局 row/output shift；FINAL 再加载 wide scratch 输出一次 RNE 的 INT16。CPU 只提交静态
  descriptor 与 DMA，不参与摘要归约或数值计算。
- 新增 `matrix-mqr4-wide` 定向测试，覆盖跨 tile 指数重对齐
  `100@2, 30@4, 300@3 -> 600@4` 及负数最终 RNE。Icarus 编译、运行通过，且写法不触发
  `always_*` constant-select 警告。该提交仅提供宽域 REDUCE/FINAL primitive；FP32-to-A8
  前端、W4 group partial、descriptor v2 state 和 Matrix controller 仍待按同一合同接入。
- REDUCE 同时从归约后的最大绝对值选择最小的 `output_shift`，并直接构造
  `2^(output_shift-row_shift)` 的 IEEE-754 binary32 scale bits；这一步没有调用 CPU 或
  FP32 multiply/divide。测试覆盖 `max=600,row_shift=4 -> output_shift=1,scale=0.125`。

## 2026-09-12：mixed_fma SoC 高扇出请求边界同步

- 复核 `/media/proj_tmp/Transformer_NPU_mixed_fma_20260911` 后确认，其全部已提交的
  mixed FMA、CModel、驱动和 SoC 修改均已进入主仓库；源分支 `a4cc45d` 的 Matrix
  response pipeline 与主仓库 `3c3df87` 的 RTL 内容相同，主仓库还包含相应测试和验证记录，
  因此不重复挑选该提交。
- 同步源工作区尚未提交的两个请求边界：Matrix Direct panel 的完整 1107-bit 请求先进入
  深度 2、`CUT_READY=1` 的同步 FIFO，再进入 L1 panel 网络；MIF 仲裁后的 129-bit 请求也先
  进入相同类型的两项 FIFO，再送 AXI MIF master。两处都保持顺序和每周期一请求的稳态吞吐，
  并切断 controller/arbiter 到分布式 L1/AXI ready 的组合路径。
- 主仓库的 `L1_BYTES=1 MiB` 默认值保持不变，没有恢复 1536 KiB 配置。补齐
  `tb_npu_single_core` 对四个 Matrix 利用率计数输出的观测线，使顶层回归重新可编译并避免
  新增测试台 unused 告警。
- 合并 DMA ordered-read lookahead 后，将 fast-path 页内地址计算收窄到 12 bit，显式扩展
  region/beat 比较和错误地址运算，删除未使用的 prefetch 地址端口，并补齐模块级测试的
  telemetry 连接。定向 lint 不再产生本轮引入的 `WIDTHEXPAND`、`ALWCOMBORDER`、
  `UNUSEDSIGNAL` 和端口缺失告警。
- 远端回归通过：DMA engine/stream、Matrix Direct Array（含 `+panel_gaps`）、engine/memory
  smoke、全核 `system-test` 和 SoC integration lint 均通过。DMA 8 KiB 快速突发从 16-beat
  的 4007 周期降到 256-beat 的 3167 周期，减少 840 周期；全核结果为 `TB_SYSTEM_PASS`。
- 源工作区随后出现的 Direct Array compute-command FIFO 候选没有同步入主分支。无 panel
  gap 的完整 Direct Array 回归通过，但 `+panel_gaps` 在首个 W4A8 requant 用例停在
  `COMPUTE_DRAIN`，表明命令与独立 operand 流尚未在反压下保持一致；该候选在修复并通过
  panel-gap 门禁前判为负向实验。
- 后续再次审查源分支 `2321fc8`：其中 129-bit MIF 请求 FIFO 与主仓库 `4092a63`
  的实现一致，只是源分支仍保留 1536 KiB L1 默认值。为避免重复提交并误恢复旧容量，
  不再挑选该提交；主仓库继续以 1 MiB L1 为唯一基线。源工作区尝试追加的 datapath
  step FIFO 随后已撤回，未形成新的可同步提交。至此源分支相对主仓库没有尚未合入且通过
  功能门禁的 mixed-FMA、Matrix 或 SoC RTL 修改。
- 远端 Vivado 能启动，但因缺少 xc7k325t Synthesis/device license 无法产生新报告。源仓库
  最近一版 125 MHz 报告为 WNS `-1.840 ns`，所以本项只登记为功能回归通过的时序候选；
  100/125 MHz WNS 与新增 FIFO 的 FF/LUT 代价仍需在有许可环境复测。

## 2026-09-12：MIXED_FMA 周期模型门禁修正

- opcode dispatch 已逐项核对：外部 cmd128 opcode 47、CModel/RTL 内部 opcode
  `0x8f`、function 21 一致；INT32 容器选择 FP32×2，INT16 容器选择 FP16×8；
  metadata bit 0/1 选择 fixed input/output，bit 2..6 与 7..11 分别为输入、输出
  fractional bits。CModel 和 RTL 都执行 `dst=src0*src1+dst`，固定输出使用 RNE
  与有符号饱和。
- 发现旧 `npu_complex_timing()` 仍按通用四 lane、单周期函数估算，256 元素只给出
  约 72 cycles；实际 `npu_complex_mixed_fma_stream` 只有一个 64-bit L1 端口，并包含
  四个 resident slots、三路输入、原位写回、16 级 mixed-FMA pipeline 和可选逐 lane
  固定输出转换。该差异会严重低估 Complex active，不能据此声明 2.7 token/s。
- 远端 Verilator 在无 L1 反压下实测：256 元素 raw FP32 为 1,047 cycles、raw FP16
  为 529 cycles；64 元素 fixed-input+fixed-output FP32 为 754 cycles、FP16 为
  263 cycles。CModel 按 FP32×2/FP16×8 分路径更新估算，并把这些四个点加入回归；
  详细 data-cycle 模型也把 MIXED_FMA 从旧通用 CME 流水分离，使用同一任务
  时长登记 FP active，由总线 replay 叠加真实 L1 反压。

## 2026-09-12：MQR4 静态指令最小闭环

- 新增外部 cmd128 opcode 48，并映射到 Matrix 内部 opcode `0x47`。该命令的
  80-bit payload 仅承载 40-bit、64-byte 对齐的 DDR Descriptor 地址；dtype 固定为
  INT32，payload 高 40 bit 必须为零。旧 `DIRECT_GEMM` 35 和 MQR1/MQR2/MQR3
  路径保持兼容。
- Descriptor v1 为 256 byte，显式承载 FP32 source、W4 group-128 weights、MQR4
  profile、动态 A8 scratch、跨 group I128 accumulator、per-column common shift、
  bias、INT16 output 和 row output scale。source 与 A8 scratch 强制位于 1 MiB L1，
  其他区域通过 space bit 区分 L1/DDR；保留 tile base、tile columns 和 phase 字段，
  v1 只接受完整行 `FULL`，避免把 N=16 局部动态 scale 冒充 v20 全行 scale。
- 编译器现在为 `MQR4_GEMM` 同时生成 `.cmd.bin` 与 `.desc.bin`，manifest 记录
  Descriptor 地址、大小和 SHA-256；驱动提供相同布局的编码器。CModel 从命令
  译码、Descriptor 校验、任务调度到 MQR4 golden 执行形成闭环，共享 fixture
  与 CPU v11 的 A8 code、common shift、I128 accumulator、一次 RNE 后 INT16 输出
  一致。
- 远端验证：driver 全部测试通过，assembler 47 项通过；CModel 的新增
  `matrix_mqr4` 和 `inline` 通过。全套 CModel 仍保留既有 DMA timing 断言失败
  （`test_ops.c:559`），与本次 MQR4 变更无关。日志位于
  `.work/logs/mqr4_opcode48_{driver,assembler,cmodel}_test_20260912.log`。
- 1 MiB L1 下 vocabulary-wide I128 scratch 无法驻留。下一阶段 Descriptor v2
  使用 PREP、ACCUM、REDUCE、FINAL 四阶段和 64-byte persistent state，由显式
  DMA 在 L1 tile 与 DDR staging 间搬运；32-byte summary 保留完整 128-bit tile
  maximum。RTL controller/MIF 完成前，v1 仅作为静态数值黄金路径，不能据此
  声明 LM-head SoC 已落地或 2.7 token/s 达标。
- 本轮只修正周期可信度，不把 native MQR4 C++ 直接 API 的墙钟解释为 RTL 周期。
  MQR4/v20 仍需新增静态 Matrix descriptor 路径；现有 DIRECT MQR1/MQR2/MQR3 per-group
  结果，不能替代跨 group 128-bit 宽累加和整行一次动态 INT16 scale。

## 2026-09-12：Python AWQ 参考终端补齐 CPU 与逐 token 流式输出

- Python 原生参考终端新增显式 `--device cpu|cuda`，并增加
  `make qwen25-python-cpu`。CPU 路径直接读取同一官方 AWQ checkpoint，以 FP32
  解量化计算作为语义参考；它不复用定点 CPU/CModel runtime，因此可用于区分模型
  本身能力与 W4A8 数值合同误差。
- worker 的 `TOKEN` 帧改为只发送本次新增的 UTF-8 文本片段，frontend 收到后立即
  输出并刷新；不再反复发送累计字符串。若 tokenizer 后续解码改变已经输出的前缀，
  worker 会立即报错，避免终端静默覆盖文字。
- 远端 13 项 worker/frontend 回归全部通过。官方 sampling 参数下输入“你好”、最多
  2 token，终端连续输出“你好！”；32-token 对照也生成连贯中文回答。两 token 日志为
  `.work/logs/qwen25_python_awq_cpu_nihao_two_token_stream_20260912.log`。
- 该结果只建立 Python/AWQ 参考基线，不代表 MQR4 CModel 已通过。CModel 必须在相同
  prompt、权重、采样合同下完成逐层数值对照和完整 token 生成后，才可进入 SoC 对话验证。

## 2026-09-12：DDR timing SoC 首 token 数值闭环

- 旧 MQR3 完整 24 层数值图已在 DDR timing SoC 仿真中完成。输入数值 token 为
  `151644`，RTL actual token 与同一 artifact 内的 CModel expected token 均为 `49653`；
  这修正了 2026-09-11 首轮 RTL token `99430` 的不一致，首 token 功能门禁现已通过。
- 程序本体为 87,821,021 cycle，100 MHz 下为 1.13868 token/s；含复位和启动的 wall
  周期为 89,884,253，对应 1.11254 token/s，仍未达到 2.1 token/s。
- 24 层主体为 75,923,763 cycle（86.45%），LM head/尾部为 11,897,258 cycle（13.55%）。
  DDR 读取 270,647,648 byte，有效吞吐 3.0818 byte/cycle，仅为 64-bit、100 MHz 理论带宽
  的 38.52%；DMA/Matrix 同时 active 仅占 6.78%。Matrix 计算窗口内 PE 利用率为 99.48%，
  后续优先提高连续 burst、数据复用和引擎重叠，而非继续缩减 PE。
- 该结果使用旧 MQR3 图，只作为功能和性能基线；不能替代 v20/MQR4、完整中文对话或三轮
  1024-token 验收。权威日志为
  `/media/proj_tmp/Transformer_NPU_soc_ddr_first_token/.work/logs/qwen25_soc_numeric_ddr_bc57eb9_local_20260912.log`。

## 2026-09-12：MQR4/v20 CModel“你好”首 token 门禁

- 固定使用包
  `.work/qwen2_5_0_5b_int4/qwen25_mqr4_v20_bias_runtime.npu`，SHA-256 为
  `2f46548b72eea36e6266fcc244abbd4357cc5d03e087e5ba4228e3ff8699b41e`。
  CPU 与 CModel 都使用官方 sampling 参数：temperature 0.7、top-p 0.8、top-k 20、
  repetition penalty 1.1、seed 42；输入“你好”，最多生成 1 token。
- CModel 和 CPU 均生成 token ID `108386`，解码文本均为“你好”，停止标志均为 0，
  context/KV 长度均为 30/30。该结果建立了同包、同 sampler 的首 token 精确一致性，
  并验证对话入口实际选择 v20/MQR4，而非旧 MQR3。
- CModel 首 token 墙钟为 269.939185421 s，CPU 为 35.318443302 s。CModel 共记录
  720 条 layer profile（30 个 position × 24 层），层内累计 264.383533 s，其中
  attention 为 32.863051 s，MLP 为 231.494457 s。
- 本轮所有 layer profile 的 `rtl_cycles` 都为 0。这是负向接口证据：当前 native
  `qwen25-cmodel-chat` 虽使用最新 MQR4 数值合同，仍由 C++ runtime 直接调用 golden
  API，尚未从 opcode 48/Descriptor 静态路径执行，因此属于非 RTL 同构功能参考。
  以当前墙钟外推 1,023 token 超过 76 小时，本轮不启动三轮长跑，也不声明 2.7
  token/s 或 SoC 性能通过。
- CModel 日志为
  `.work/logs/qwen25_mqr4_v20_nihao_1token_{stdout,metrics}_20260912.log`；CPU 日志为
  `.work/logs/qwen25_mqr4_v20_nihao_cpu_1token_{stdout,metrics}_20260912.log`。
## 2026-09-12：Complex 在线 Softmax–PV ABI 与 MQR4 兼容

新增候选 `ONLINE_SOFTMAX_PV` 静态 Complex ABI。其 INIT/UPDATE/FINAL 三种模式把
running max、sum 和 64-lane numerator 驻留 L1，CModel 使用既有 `npu_exp_approx` 与
reciprocal datapath 完成状态递推；两个 chunk 的逐 lane 结果与同近似路径的 materialized
reference 误差小于 `1e-5`。为保持主线 MQR4 和 Mixed-FMA 功能，命令字段定为 49、Complex
opcode 定为 `0x90`；MQR4 field48 与 32-B summary stride 不变。当前完成 compiler/driver/
inline/CModel 合同，RTL Complex 流水尚待接入，故不计作 SoC 功能完成。

### MQR4 v2 独立 Matrix phase 调度骨架

- `NPU_MATRIX_MQR4_GEMM (0x47)` 现在通过 `npu_matrix_engine` 的独立 `PATH_MQR4` 路由到
  `npu_matrix_mqr4_controller`。它不会进入 `NPU_MATRIX_DIRECT_GEMM (0x46)` 的 MQR3
  controller，也不会复用其逐 group requant 完成语义。
- controller 对 v2、L1-only descriptor 调用专用 decoder，锁存 `PREP/ACCUM/REDUCE/FINAL`
  phase 和 tile progress；四个合法 phase 都得到确定的控制路径。尚未接入数值 datapath 的
  phase 返回 `NPU_STATUS_DTYPE_UNSUPPORTED`，非法 descriptor 返回 `NPU_STATUS_BAD_DESC`，
  防止当前骨架伪报一次-RNE结果已经产生。
- `tb_npu_matrix_engine` 覆盖全部四个合法 phase、一个非法 phase，并检查 MQR4 路由计数增加、
  Direct task 计数不变和任务完成后回到 idle。`make -C rtl/engines matrix` 通过。
- 本项未实现 FP32 source 到 A8、profile scale/zero-point、8-PE ACCUM、state/summary/raw 的
  L1 读写、REDUCE/FINAL primitive 连接或 DMA 阶段编排；因此不是 MQR4 数值/SoC 功能通过。

## 2026-09-12：MQR4 首 token 静态描述符功能闭环与 CModel 批量加速

在相同 v20 包、相同 prompt 和官方采样参数下，native `qwen25-cmodel-chat` 的 Linear
入口已由 C++ 直接调用 golden API 改为 `cmd128 field 48 -> DDR 256-B descriptor ->
npu_model_submit_wire -> CModel task slot -> MATRIX_MQR4_GEMM`。task slot 通过专用 functional
入口立即执行数值函数，同时按 Direct 8-PE issue 公式累计估算周期。该入口要求单一、无事件依赖
的 MQR4 task，并在返回时 acknowledge；因此它验证了静态命令和 descriptor 合同，但仍不是逐周期
RTL 仿真。

CModel golden 保留带 bus trace 的逐字节通用路径。无 trace 且 descriptor 已严格校验时，新增连续
L1/DDR 批量路径：profile header/entry 连续校验，按 W4 panel 的 16 列 tile 顺序计算，组内 K=128
的每列加法顺序保持不变；静态 functional artifact 首次成功后缓存不可变 profile 的校验结果。
公共 strict execute 仍逐次校验，故错误 profile fixture 和 trace/replay 行为不被放宽。

门禁条件如下：

- 包：`qwen25_mqr4_v20_bias_runtime.npu`，SHA256
  `2f46548b72eea36e6266fcc244abbd4357cc5d03e087e5ba4228e3ff8699b41e`；
- prompt 为“你好”，temperature=0.7、top-p=0.8、top-k=20、repetition penalty=1.1、
  seed=42，最多生成 1 token；
- 输出 token 为 `108386`，文本为“你好”，`context_tokens=30`、`kv_tokens=30`，与 CPU/v20
  门禁精确一致；
- 批量路径无 profile 日志墙钟为 30.705141331 s；prepared-profile 复跑为
  30.758000956 s。相对持久实例基线 268.802937956 s，首 token 墙钟约改善 8.74 倍；
- 打开 layer profile 的 prepared-profile 复跑为 32.008700079 s，共 720 个 layer profile，
  Linear Matrix-only 估算周期合计=197,676,000，其中 attention Linear=25,142,400，
  MLP Linear=172,533,600。该估算包含每条 descriptor 的 35-cycle fetch 和 MQR4
  activation/profile/wide-output phase，不含 DMA。

当前 Norm、RoPE、Attention、Softmax、SwiGLU 和 residual 仍走 C++ FP32 block runtime；
Complex opcode、online-PV、DMA staging 和跨 engine 调度尚未组成静态 CModel task graph。
v1 FULL descriptor 也不能把 LM-head 全 N 工作集放入 1 MiB L1；硬件目标仍需 Complex
`DYNAMIC_A8` PREP 以及 MQR4 v2 ACCUM/REDUCE/FINAL 和显式 DMA 分块。因此
197,676,000 只能标记为 Matrix-only estimate，不能换算完整 token/s，也不能据此声明达到
2.7 token/s。

证据日志：

- `/media/proj_tmp/Transformer_NPU/.work/logs/qwen25_mqr4_v20_nihao_static_bulk_1token_{stdout,metrics}_20260912.log`；
- `/media/proj_tmp/Transformer_NPU/.work/logs/qwen25_mqr4_v20_nihao_static_cached_noprofile_1token_{stdout,metrics}_20260912.log`；
- `/media/proj_tmp/Transformer_NPU/.work/logs/qwen25_mqr4_v20_nihao_static_cached_1token_{stdout,metrics}_20260912.log`；
- `/media/proj_tmp/Transformer_NPU/.work/logs/mqr4_static_cached_cmodel_{build,test}_20260912.log`。

### MQR4 CModel W4 双 lane 解包

对无 bus trace 的连续 panel 快路径，将相邻两个输出列的 W4 低/高半字节从同一个字节一次解包，
去掉第二次字节读取、`lane/2` 计算和奇偶分支。每个输出仍严格按原来的 group、K 顺序累加，
因此不改变定点舍入或加法顺序；带 trace 和非连续内存路径保持原实现。

在远端同一 v20 包、`OMP_NUM_THREADS=12`、官方 sampling、输入“你好”、只生成一个 token 的复核中，
输出仍为 token `108386`/文本“你好”。墙钟从前一轮可比的 `30.705 s` 降到 `28.99 s`，改善约
`5.6%`。该结果是主机 CModel 执行加速，不改变也不代表 100 MHz 硬件周期；MQR4 v2 显式
DMA/Complex/Matrix phase 图仍需独立核算。

### MQR4 CModel 输出列并行

MQR4 无 trace 的连续内存快路径进一步按 16 列输出 panel 并行。不同 panel 写入互不重叠的
宽累加结果，每个输出内部仍按原 group、K 顺序累加，因此不会改变定点乘加、公共指数对齐和
最终舍入顺序；带 bus trace、非连续内存和普通 `cmodel/Makefile` 回归路径仍保持串行。
顶层 `qwen25-cmodel-chat` 的共享库启用 OpenMP 与本机架构优化，默认使用 12 个线程，也可用
`QWEN25_CMODEL_THREADS` 覆盖。

远端同一 v20 包、官方 sampling、输入“你好”、只生成一个 token 的复核均输出 token
`108386`/文本“你好”。4、8、12 线程墙钟分别为 `16.77 s`、`14.48 s`、`13.70 s`；12 线程
相对双 lane 串行基线 `28.99 s` 加速约 `2.12x`。12 线程用户 CPU 时间为 `105.16 s`，说明
并行已经生效，同时也表明带宽和反复进入并行区限制了线性扩展。CModel 44 项回归中的
`matrix_mqr4` 通过，仍保留既有 `test_ops.c:559` DMA burst-timing 失败。

该优化只缩短主机功能仿真墙钟，不修改 100 MHz 硬件周期或宣称达到 2.7 token/s。硬件性能
仍以显式 DMA/Complex/Matrix phase 图和重叠后的关键路径为准。

在同一配置下继续生成 16 个 token，首 token（含 30-token prefill）耗时 `13.6836 s`；随后
15 个增量 decode token 单 token 墙钟为 `0.2390--0.2840 s`，中位附近约 `0.240 s`，对应
稳态主机功能仿真约 `4.1 token/s`。输出为“你好！在任何情况下，请尊重他人。有什么我能为你
提供帮助吗？”，未出现首 token 或短语义回归。这个数值只说明 OpenMP 快路径已经把长对话的
主机仿真等待压到可用范围；当前 v1 FULL 路径的 Complex 仍由同步 C++ FP32 block 执行，且
没有显式 DDR staging，所以不能作为最终 CModel 100 MHz 性能验收结果。

### MQR4 REDUCE 零移位边界修复

`npu_matrix_mqr4_summary_reduce` 原先从 output shift=1 开始搜索，导致全行最大宽累加值已经落在
INT16 范围时仍额外右移一位。现在按 CModel 合同从 0 开始选择满足范围的最小 shift，并补齐
SystemVerilog 宽度转换，消除相关 Verilator width 警告。回归同时覆盖 max=600 与 max=100、
row shift=4 的零 output-shift 情形，输出 scale 均为 `2^(0-4)=0.0625`
（FP32 `0x3d800000`）。远端 Verilator 5.048 仿真通过；该修复避免了小幅值行无条件丢失一位
有效精度。

### Complex DYNAMIC_A8 两遍执行通路

Complex `DYNAMIC_A8`（外部 field 50、内部 opcode `0x91`）从预留路由升级为可执行 RTL。
该命令只接受外部 256-B descriptor，不接受 inline payload；专用 validator 独立支持
`K=1..4864`，没有复用普通 Complex 的 `length<=256` 限制。冻结合同为 `src0=FP32 raw bits`
（dtype 字段编码 INT32）、`src1=M4TS v2 state`、`dst=A8`，`numeric_cfg=0x00011046`、
`rows=1`、`function=24`，三者均位于 1 MiB L1。src/state/dst stride 分别为
`ceil(K/2)*8`、64 和 `ceil(K/8)*8`。

执行器先读取并校验 64-B M4TS 的 magic/version、初始 flags、total_tiles 和 clip ratio，清除
发布位后完成两遍处理：第一遍按每个 64-bit beat 两个 FP32 扫描 finite/absmax；随后经既有
`npu_complex_math_seq` 及 Complex 的两条共享 FMA lane 计算

$$
s_A=\max(\alpha\max_i|x_i|/127,2^{-24}),\qquad r_A=1/s_A;
$$

第二遍每次把两个 FP32 乘以 $r_A$，按 RNE 转成饱和 INT8，并按八个 A8 一拍打包写回。
实现没有增加独立 FP 乘法器、加法器或倒数单元；动态 A8 与其他 Complex 指令互斥复用原有
两条 mixed-FMA pipeline。M4TS 写入 FP32 diagnostic scale、规范化 Q31 的 `M_A/N_A`，清零
Matrix summary/count/final 区域。全部 A8 和其余 state 写响应完成后，最后以 state+8 的一个
64-bit beat 原子发布 `{total_tiles, A8_READY}`。NaN/Inf 返回 `NUMERIC_EXCEPTION`，不会置
`A8_READY` 或写 A8。

`make -C rtl/engines complex` 的精确门禁覆盖：17 元素、奇数尾部、正负 0.5/2.5/3.5 的
ties-to-even、INT8 饱和边界、scale=1 的 Q31 状态、ready 最后发布、NaN fail-closed，以及
专用 validator 的 `K=4864` 上界和全零行 `2^-24` scale floor。`verilator --lint-only` 对新增
模块无 warning；现有 FP16 stream 的未使用高 32 bit 与历史同步/异步 reset warning 保持不变。

当前 Complex 仍只有一个 L1 request channel，第二遍的 A8 写会和后续 FP32 读在该端口仲裁，
因此“每拍读两个 FP32”是读阶段的发射宽度，不代表读写能在同一拍并发。若后续要求整行无写入
气泡，需要把 L1 接口升级为独立读写端口或增加足以缓存整行 A8 的本地 RAM；本轮未复制存储或
FP 资源来掩盖该结构限制。
## 2026-09-12：MQR4 v2 tile-local 静态命令与整数一次舍入合同

MQR4 v2 的软件、driver 和 CModel ABI 已冻结为“Complex 先量化激活，Matrix 只执行整数
ACCUM/REDUCE/FINAL”。`cmd128` field 50（内部 opcode `0x91`）仅携带 DDR 中 256-byte
Complex descriptor 的地址，不提供 inline payload。其 descriptor 使用
`src0@0x08=FP32 row(L1)`、`src1@0x10=M4TS(L1)`、`dst@0x20=A8 codes(L1)`，
`numeric_cfg=0x00011046`、`rows=1`、`length=valid_length=K<=4864`、`function=24`；
四个 stride 依次为 `ceil(K/2)*8,64,0,ceil(K/8)*8`。DYNAMIC_A8 先检查全部 FP32
输入为 finite 并求 absmax，再执行 RNE/饱和量化；零行使用 `scale=2^-24`。A8 codes 和
M4TS 数值字段全部完成后，最后发布 flags 字。

M4TS 是严格 little-endian 64-byte 状态：`@0 magic='M4TS' u32`、`@4 version=2 u32`、
`@8 flags u32(A8_READY/REDUCED)`、`@12 total_tiles u32`、`@16 activation_scale FP32`
（只作诊断）、`@20 clipping_ratio FP32`、`@24 M_A i32`、`@28 N_A u8`、
`@29 row_shift u8`、`@30 output_shift u8`、`@32 max_abs u128`、`@48/@52/@56`
分别为 accum/reduce/final count，`@60 output_scale FP32`（只作诊断）。数值路径只使用
归一化 Q31 的 `M_A/N_A`，Matrix phase 0 PREP 明确拒绝。Matrix v2 profile entry 固定为
8 byte：`{M_W:i32,N_W:u8,zp:i8,reserved[2]}`；bias 被禁止，后续由 Complex add 完成。
ACCUM 只把各 group 的 `P_g*M_W*2^-N_W` 对齐到静态 weight-scale 域；FINAL 才把
`M_A/N_A` 对每个输出应用一次并执行唯一一次 RNE。CModel 对 `128-bit wide * M_A`
做显式溢出检查，避免 C signed overflow。

所有 Matrix v2 边界 operand 必须位于 1 MiB L1。descriptor 中 `N/tile_column_base/
total_tiles` 保留逻辑全局坐标，且 `tile_column_base` 必须 16 列对齐；buffer region 均采用
当前 tile 的局部坐标：weights 为 `groups*1024`，profile 为
`64+groups*tile_columns*8`，wide 为 `tile_columns*16`，common shift 为
`tile_columns`。output 的逻辑有效数据仍为 `tile_columns*2`，但 L1 region 固定预留
64 byte，供 ACCUM 复用 1x16 Direct 阵列时暂存 16 路 INT32 raw partial；FINAL 在同一
地址覆盖前 `tile_columns*2` byte 后再执行输出 DMA。离线权重从 `[group,tile]` 重排为
`[tile,group]` 连续 panel，profile 也按 tile 分别带 64-byte header 打包。ACCUM 每 tile
显式 DMA 载入 weight/profile，完成后把 wide/shift DMA spill 到 DDR；全部 tile 完成后
REDUCE 只读取 L1 中的完整 summary row；FINAL 每 tile 先从 DDR reload wide/shift，再输出
并 DMA 写回对应全局列。CPU 不参与 summary reduction，也没有 MQR3 回退。

容量门禁按峰值 tile-local 工作集计算：`K=4864,N=896` 为 70,356 byte；LM-head
`K=896,N=151936` 为 316,884 byte，其中完整 summary row 为 303,872 byte，二者均可装入
1 MiB L1。`K=256,N=17` 的静态图包含 16 条显式 DMA、1 条 DYNAMIC_A8、2 条 ACCUM、
1 条 REDUCE 和 2 条 FINAL；v2 tile-local 输出与原 MQR4 v1 monolithic golden 逐 bit 相同。
周期模型按 8-PE issue 合同分 phase 计数，ACCUM 为
`ceil(K/8)*ceil(tile_columns/8)+groups*ceil(tile_columns/8)+12`，REDUCE 为
`ceil(total_tiles/8)+10`，FINAL 为 `6*ceil(tile_columns/8)+9`；DMA byte/cycle 只由显式
DMA command 统计，不再使用错误的 `N*K` 标量计算周期。
## 2026-09-12：CModel 长周期事件跳转

- 新增 `npu_model_step_to_event()`。接口先执行一个精确调度周期，再把任务完成、超时或新任务可派发之前的纯计数区间一次推进；模拟周期、任务完成顺序以及 DMA/Matrix/Complex/Vector 重叠计数保持不变。
- Qwen2.5 静态 full-token 与 persistent-prompt runner 改用该接口。数千万周期的 DMA/Matrix 等待不再在主机上逐周期递减计数器，任务的功能计算仍只在原定完成周期执行，没有绕过 descriptor、event、FIFO 或数据相关性。
- Scheduler 回归加入 exact-step 与 event-step 对照，检查总周期、任务开始/结束周期、core active 和 Vector active 计数一致。CModel 44 项回归中本项通过，仍只有既有 `test_ops.c:559` DMA timing 断言失败。
- 该优化缩短的是 CModel 主机墙钟时间，不改变 100 MHz 预测周期，也不把静态图中未实现的 DMA/Matrix/Complex 并行自动视为已经获得；硬件利用率仍由编译器生成的事件依赖图决定。

## 2026-09-12：MQR4 SoC 与综合源清单闭环

- 将 `npu_matrix_mqr4_desc_decode`、`npu_matrix_mqr4_controller`、
  `npu_matrix_mqr4_summary_reduce` 和 `npu_matrix_mqr4_final_rne` 同时加入 SoC、VCS、
  FPGA/ASIC 综合 snapshot filelist，并补齐 `rtl/Makefile` 中会例化 Matrix engine 的模块级
  构建目标。此前 Dynamic A8 已进入这些清单，而 MQR4 Matrix 依赖仍缺失，增量构建可能被旧
  仿真对象掩盖，全量 elaboration 则无法形成一致的最新指令集。
- `make -C soc filelist-check lint-integration` 已使用 178 个模块完成 `npu_rv64_soc_top`
  全量 elaboration。当前输出只含 Alkaid CPU、AXI 位宽和既有同步/异步 reset 警告，没有
  MQR4 缺模块、端口或层级错误。
- 该里程碑只证明 SoC 编译输入与核心 RTL 同步；MQR4 controller 的 phase 算术执行仍须通过
  专用 bit-exact RTL 测试后，才能宣称 SoC 已具备 MQR4 首 token 功能。

## 2026-09-12：Qwen2.5 full-token 的 MQR4 v2 Linear 静态图接入

Qwen2.5 position-0 full-token、persistent prompt 与 prompt bundle producer 现在都会生成一份共同的 decoder Linear **诊断图**。该图覆盖 24 层、每层七个 Linear，共 168 个 Linear；每个 Linear 都由外部 256-byte Complex `DYNAMIC_A8` descriptor 开始，随后只包含 Matrix v2 `ACCUM/REDUCE/FINAL`、显式 NPU DMA 和必要的 `SET_WEIGHT_WINDOW`。诊断图中没有 `DIRECT_GEMM` 或 MQR3 回退，也没有 CPU tensor 搬运。它尚未绑定 composition 的真实 weight/profile image，也没有把 FP32 nonlinear 前后沿接到其 L1 source/output，因而不能作为 full-token 可执行程序。producer 继续以旧结构图作为 fail-closed 数值诊断，并只把本图列入 `diagnostic_*` artifact。

MQR4 v2 图使用一套可复用的 tile-local L1 scratch。最大 descriptor 地址末端为 `144132`，最大单 Linear 工作集为 `70356 B`，均位于 1 MiB L1 内；Matrix output operand 固定保留 64 B Direct scratch，输出 DMA 只传有效 `tile_columns*2` 字节。decoder 的静态 weight/profile/state 规划总量为 `220558912 B`，分布在 14 个 16 MiB weight window；wide/shift spill 和输出均由显式 DMA 完成。24 层真实生成统计如下：

| 项目 | 数量 |
| --- | ---: |
| 总命令 | 171758 |
| `COPY_1D` | 133392 |
| Matrix field 48 / `MQR4_GEMM` | 38184 |
| Complex field 50 / `DYNAMIC_A8` | 168 |
| `SET_WEIGHT_WINDOW` | 14 |
| 外部 descriptor | 38352（9818112 B） |

上述 `171758` 条命令只是优先保证 ABI 和功能正确的调度基线，**没有达到或证明 2.1 token/s**。
其中 `133392` 条 DMA 暴露出明显的调度开销；性能版本必须继续合并 descriptor/program 流，令
weight tile 每次只从 DDR 读取一次，在相邻 phase/Linear 间尽量保持 tile 数据驻留，并利用全双工
DMA 将下一块读取与 Matrix 执行、结果写回重叠。manifest 因此固定写出
`performance_baseline_only=true` 和 `performance_target_validated=false`，防止 SoC 测试把本图的
功能通过误报为吞吐目标通过。

full-token/prompt manifest 仅在 `diagnostic_mqr4_v2_linear_graph` 下记录 field `48/50`、Matrix descriptor version 2、1 MiB L1、64 B Direct scratch 和 `mqr3_fallback=false`，同时固定 `diagnostic_only=true`、`executable_with_full_token_graph=false`、`real_weight_profile_binding=false`、`nonlinear_l1_edges_bound=false` 和 `descriptor_pointer_relocation_bound=false`。诊断 cmd 中的 40-bit descriptor 地址仍是规划地址，尚未按 Q25FUL1 最终 section offset 重定位，因此它不得写入 `execution_capabilities`。Q25FUL1 package 也暂不设置 MQR4 v2/Dynamic-A8 能力位；若 token artifact 提前声称该能力，packager 会 fail-closed 拒绝。只有最终 position command artifact 本身通过 field48/50、每个 descriptor pointer 均落在 package 实际 descriptor section、且无旧 Matrix Linear 的检查后，才允许冻结并启用新的包头能力位。

回归覆盖 position0 单层 descriptor 的逐字段检查、完整 24 层诊断图生成与编译、诊断图无 MQR3、所有 Matrix v2 operand 的 L1 门禁、package 对未验证 capability 声明的拒绝，以及三轮裸机 session runtime。完整 24 层诊断图编译得到 2748128 B cmd128 与 9818112 B descriptor 镜像。下一阶段必须把 v20 W4 tile-major 权重、8-byte 固定 profile 和 M4TS 初始状态按上述 14-window layout 实际物化，并将 FP32 Complex nonlinear 主图接到同一 Linear source/output 边界；在此之前 producer 继续标记为非 whole-token executable。

## 2026-09-12：SoC 外部 256-byte descriptor 取指与完整派发

- `cmd128` 的 descriptor-only 合同固定为：软件 opcode field `48/49/50` 的
  `cmd[39:0]` 是 64-byte 对齐的 **40-bit 物理字节地址**，`cmd[79:40]` 必须为零。
  `npu_external_desc_loader` 在 TaskScheduler 接收命令前，通过现有 MIF/AXI master
  读取 32 个 64-bit beat；每次 burst 最多 16 beat，并在 4 KiB 边界拆分。地址格式
  非法或任一 MIF response 失败时，整份 descriptor 无效，任务以 `BAD_DESC` 结束，
  不会把部分读取内容派发到 Matrix/Complex。
- TaskScheduler 为每个 task slot 增加同步 descriptor RAM，保存完整 2048 bit；Matrix
  与 Complex 的 dispatch holding register 也保留完整 2048 bit，包括 ABI 尾部保留区，
  避免外部 descriptor 在排队或 backpressure 下被 inline compact 路径截断。inline-only
  DMA/Vector 仍使用原紧凑派发寄存器。abort 期间 loader 会继续 drain 已接受的 MIF burst，
  防止上层 arbiter 丢失 response owner。
- `npu_single_core_top` 把 loader 接在 CFE 与 scheduler 之间，并用第二级两客户 MIF
  arbiter接入 descriptor read；原 DMA 与 program fetch 的 owner 规则保持不变。
  SoC、VCS 和综合 filelist 均加入 loader 与 descriptor RAM。
- `ISA_FEATURE` 更新为 `0x3e7`，其中 bit 7/8/9 分别声明
  `EXTERNAL_DESC_256/MQR4_V2/DYNAMIC_A8`。driver 新增通用
  `npu_drv_external_desc_payload_encode()` 与 `npu_drv_require_isa_features()`；旧
  MQR4 payload helper 保留为兼容入口并复用同一 40-bit 地址检查。
- 外部 descriptor 集成 smoke 已验证 opcode 48/50、跨 4 KiB 的 `8+16+8` beat
  请求、完整 2048-bit Matrix/Complex 派发、非法版本和 MIF 地址错误 fail-closed。
  driver 全量测试通过；control 与 SoC 全量回归结果随本提交记录。

### CModel field 48/50 外部 Descriptor 前端一致性

- 修复 transaction-level `npu_model_submit_wire` 只为 Matrix field 48 读取外部 Descriptor、却把 Complex field 50 `DYNAMIC_A8` 误送入无 Descriptor 的 inline 解码路径的问题。前端现在对两类冻结的 descriptor-pointer 指令都按 engine 的 256-byte Descriptor 大小从 DDR 取数，再调用统一的 wire decode；越界或非法内容继续 fail-closed。
- `test_matrix_mqr4` 在原有 field 48 提交覆盖之外，新增 field 50 通过真实 `npu_model_submit_wire` 读取 DDR Descriptor、执行并查询结果的门禁，并确认篡改 numeric config 的 Dynamic-A8 Descriptor 返回 `BAD_DESC`。field 49 `ONLINE_SOFTMAX_PV` 仍是现行 ISA 的 inline 指令，不被错误归入外部 Descriptor 路径；其 inline 解码/执行覆盖继续由 `test_inline` 保持。
- `make -C cmodel test -j2` 中 `matrix_mqr4`、`frontend`、`wire`、`inline` 均通过；全套仍只有既有 `test_ops.c:559` DMA timing 断言失败，该失败不在本次前端修改范围内。

### Qwen2.5 MQR4-v2 单 Linear 最终 DDR 包绑定

- 新增独立的 `Q25M4S1` 单 Linear smoke 包，未复用 `Q25FUL1` 魔数，也没有打开 full-token execution capability。链接器直接读取 composition 中所选 Linear 的真实 W4 panel，并用 checkpoint 的 `AwqGemmWeights` 重建 tile-major panel 后逐字节比对；任何 W4 code/zero 布局不一致立即拒绝。当前 MQR4-v2 Descriptor 不含 bias，因此带 bias 的 Q/K/V Linear 也会 fail-closed，直到 FINAL 后的 Complex bias add 已进入同一命令流。
- 最终 DDR 镜像连续包含 256-byte 外部 Descriptor、FP32 source、真实 W4 weight、MQR4 定点 profile/M4TS/wide/shift 工作区、INT16 output、动态 FP32 output scale 和 128-bit commands。field 48/50 在最终链接后重定位为 `ddr_base + descriptor_offset` 的绝对 40-bit 物理地址；测试直接解析最终二进制命令和 Descriptor 内容，检查地址范围、真实 tensor offset、DMA AREF 根选择及 INT16+scale 写回，不依赖旁挂 manifest 判断可执行性。
- 真实 `model.layers.0.self_attn.o_proj`（K=896、N=896、56 tiles）包含 509 条命令和 114 个 Descriptor。以一个非零稀疏 FP32 输入执行完整 CModel wire 命令流，用时 416,922 cycle；输出 896 个 INT16 值及 `9.53674316e-07` scale 与独立读取最终包 W4/profile/source 的标量 CPU golden 完全一致。非零物理基址镜像用于 SoC relocation 门禁，CModel 使用相同 section offset 的 base-zero 镜像执行，因为当前 CModel DDR 数组地址从 0 编址。
- 该结果只是单 Linear 可执行边界里程碑。稠密 ramp 输入在 REDUCE（command 283）返回 `NUMERIC_EXCEPTION`：真实 profile 的缩放范围要求超过当前 RTL/CModel 冻结的 `output_shift <= 63`。在解决该动态范围问题、FINAL 后 bias/非线性/残差衔接以及 24 层工作区生命周期前，不扩展为完整 Qwen2.5 包，也不声明 `Q25FUL1` 已具备完整执行能力。

## 2026-09-12：Matrix MQR4 v2 RTL 整数执行闭环

Matrix `MQR4_GEMM` 已从只校验 descriptor 的 fail-closed 骨架升级为可执行的
`ACCUM/REDUCE/FINAL` 通路。ACCUM 按 128 个 K 元素拆分 group，并把每个 group 转换为既有
`DIRECT_GEMM` 子任务，因此继续复用当前 8 个物理 4×4 PE，不新增第二套乘法阵列；Matrix 的
`matrix_pe_issue_o` 也计入 MQR4 发出的 Direct uop，使利用率统计不会漏掉新路径。Direct 写出的
16 路 INT32 partial 先按

$$
P'_{g,j}=P_{g,j}-z^W_{g,j}\sum_{k=0}^{127}q^A_k
$$

修正非零 AWQ zero point，再由一套共享的 31-cycle shift/add 单元计算
$P'_{g,j}M^W_{g,j}$。不同 group 先对齐到公共静态指数并写入 128-bit wide/shift scratch；
REDUCE 合并所有 tile 的幅值 summary，确定整行公共指数和动态 power-of-two INT16 输出 scale；
FINAL reload 每个 tile，只在所有 group 合并后应用一次 $M_A$，完成一次 RNE、饱和与 INT16
写回。phase 0 PREP 继续被拒绝，动态 per-token A8 由 Complex `DYNAMIC_A8` 独立完成。

专用 Verilator 门禁使用 `K=256,N=17`、两组非零且含负值的 weight zero point、两个输出 tile，
逐列对照整数 golden，并检查两次 ACCUM、一次 REDUCE、两次 FINAL、4 个内部 Direct task 和
64 次公开 PE issue；结果为 `direct=4, pe_issue=64, shift=61`，全部输出逐 bit 相同。Matrix
全回归、顶层 `engine-test` 及 SoC 181-module filelist lint 均通过。实现中同时修复了 Direct
返回后 scratch beat 未清零，以及 FINAL 多 beat 写回重复前一组四列的两个控制错误。

现行 v2 ABI 明确禁止 Matrix bias；bias/residual add 必须由后续 Complex 指令完成。共享串行
scale multiplier 优先控制面积，本里程碑证明功能与现有 PE 复用，尚未声明 MQR4 phase 周期已经
达到最终吞吐预算。

### MQR4 v2 高动态范围输出移位

真实 Qwen2.5 `K=896/N=896` 稠密输入暴露出 REDUCE 的人为边界：128-bit 宽域结果需要
`output_shift>63` 时，CModel 与 RTL 会返回 `NUMERIC_EXCEPTION`，尽管 M4TS state 的字段为
8 bit，FINAL 的 RNE 实现也支持 128 bit 移位。现已把冻结合同统一为 `0..126`，REDUCE 搜索、
FINAL state 校验、CModel 与独立 summary helper 均采用相同范围。state 中保存的 FP32
`output_scale` 还必须是与

$$
2^{N_Y-(N_W+N_A)}
$$

完全一致的正 normal power-of-two；FINAL 会拒绝符号、尾数、指数或 shift 关系不一致的损坏
state。由于 `32767<<114` 的数学结果超过 128 bit，RTL/CModel 对 `shift>=114` 明确判定为任何
128-bit magnitude 均已可归一化，避免语言截断产生错误比较。

新增的高幅稠密 `K=256/N=17` 用例使用 A8 code `127`、W4 code `7`、zero point `-8`，得到
`output_shift=64` 和逐列 INT16 code `30480`。专用 RTL 测试同时保留原非零 zero-point
bit-exact 用例，二者均经过真实 8 物理 PE Direct 子任务。CModel 的 monolithic golden 与 tiled
`ACCUM/REDUCE/FINAL` 对同一高幅输入逐元素一致；全量 CModel 中 `matrix_mqr4` 通过，仍只有既有
`test_ops.c:559` DMA timing 断言失败。

## 2026-09-12：DMA 双 AR 同拍计数修复与精确周期门禁

- 主线已有的 DDR→L1 lookahead 保持一条后继 burst、同 AXI ID 有序返回和最多两笔 AR。
  本轮发现 MIF arbiter 在“接受第二 burst”与“消费第一 burst 的 R beat”同拍时会由后一个
  非阻塞赋值覆盖新增 response 数量，可能提前释放 owner；现按净增量一次更新计数。
- 新增 AXI MIF 定向回归，在第一拍 R 返回前接受 `4+3` beat 两笔 AR，逐拍核验七拍数据顺序、
  两个 `RLAST`、第三请求拒绝和读后写完成。arbiter 回归覆盖 lookahead request/R response
  同拍，并确认其他 client 在全部四拍返回前不能抢占。
- CModel DMA 周期门禁补上 `max_outstanding=1` 串行对照。1024-byte copy 的 64-beat、
  16-beat 与跨页用例分别验证 `143→137`、`179→155`、`149→143` cycle；完整 44 项
  CModel 回归由此前遗留的 DMA timing 断言失败恢复为全部通过。
- 本项不触碰 MQR4 Matrix controller、external descriptor loader、1 MiB L1 或模型编译器。
  当前单 MIF master 仍按事务串行读写，真正的结果写回/权重读取全双工仍是后续独立工作。

### Q25M4S1 单 Linear SoC DDR 时序仿真闭环

- `Q25M4S1` 包新增独立 CPU golden 区，保存所选 Linear 的预期 INT16 输出和动态 FP32
  输出 scale。golden 只用于 smoke 验证，不是模型运行时张量或完整 Qwen2.5 ABI 的一部分。
  包生成器按最终 W4 panel、定点 profile、FP32 source、per-token A8、宽累加与一次 RNE
  数值合同计算 golden；独立 C runner 只解析最终二进制 section，自行重算并逐元素核对，
  同时将合法 `output_shift` 范围与 RTL/CModel 统一为 `0..126`。
- 新增裸机 `qwen25_mqr4_smoke`。CPU 从包头读取 `command_count` 和各 section offset，配置
  source/weight/work/output 全局地址根，通过 program sequencer 提交整个命令流，以 PLIC 中断
  等待结束，再逐字节检查 INT16 输出和 scale。命令数没有硬编码，因此兼容 wide/shift 常驻
  L1 后从 509 条缩减到 285 条的图。Verilator loader 要求包基址与最终重定位的 40-bit
  descriptor 地址一致；缺包、错魔数、错版本、错长度或错基址均 fail-closed。
- 小型 `K=256,N=17` fixture 在完整 RV64+NPU RTL、1 MiB L1 和 DDR timing 模型下通过：
  15 条命令、6 个外部 descriptor；裸机测得 NPU program 为 8018 cycle，等待完整 UART
  PASS 行的仿真终点为 24271 cycle。DDR 发生 21 次读请求/7360 B 和
  10 次写请求/80 B。输出 17 个 INT16 和 scale 与 golden 完全一致。记录为
  `.work/logs/qwen25_mqr4_soc_k256_n17_20260912.log`。
- 真实 `model.layers.0.self_attn.o_proj` 稠密输入（`K=896,N=896`）也通过相同门禁。
  CModel 为 285 条命令、117770 cycle；SoC 裸机测得 NPU program 为 523462 cycle，等待完整
  UART PASS 行的仿真终点为 584086 cycle；共接受 285 条命令，
  完成 171 次 DMA、113 次 Matrix 和 1 次 Complex，DDR 读取 588 次/492560 B、写入
  228 次/1824 B。896 个 INT16 与 scale 均精确匹配独立 golden；日志分别为
  `.work/logs/qwen25_mqr4_v2_o_proj_cmodel_dense_run_20260912.log` 和
  `.work/logs/qwen25_mqr4_soc_o_proj_dense_k896_n896_20260912.log`。Matrix 有效 step 内
  `28928/28928` 个 PE slot 被使用，但当前命令流的 DMA/Matrix overlap 仍为 0，说明后续
  双缓冲和跨命令重叠仍是明确性能缺口。
- 上述结果仅证明一个无 bias Linear 的最终包、裸机提交、外部 descriptor、DDR 时序和数值
  输出闭环。它不代表首 token 或完整对话已执行，`Q25FUL1` 的 MQR4 完整模型 capability
  继续关闭；bias、非线性、残差、24 层 workspace 生命周期与完整模型包绑定完成前不得放开。

### SoC DDR 模型支持一笔有序读预取

- SoC DDR timing model 原先只有当前读 burst，一个 burst 返回完毕前会持续拉低
  `ARREADY`。这会屏蔽 NPU MIF 已实现的双 AR lookahead，使 SoC 仿真无法覆盖真实的
  预取握手和有序返回行为。
- DDR 模型新增一项 pending read command：当前 burst 返回期间可以再接收一笔 AR，第二笔
  仍在第一笔 `RLAST` 握手后按接收顺序启动，因而不改变 AXI ID、数据顺序或 DDR 首拍延迟
  语义。pending 已占用时拒绝第三笔请求。
- 新增独立定向 testbench，验证第二笔 AR 在第一拍读数据之前已被接受，随后按 `4+3` beats
  顺序返回两个 ID 和两个 `RLAST`，并检查单项 pending 容量不会误收第三笔请求。测试输出为
  `PASS: DDR read lookahead queue accepts two AR and returns 4+3 beats in order`。
- 小型 Q25M4S1 SoC smoke 在该模型下仍为 8018 个 NPU program cycle，最终 INT16 与 scale
  保持逐 bit 正确。本修改完善了 SoC 仿真保真度；它本身不宣称单 Linear 已获得性能提升，
  实际收益仍取决于编译器生成可重叠的连续读 burst 和后续跨命令流水。

### MQR4 FINAL 后 FP32 bias 硬件 epilogue

- MQR4 v2 的 Matrix descriptor 继续保持冻结且 bias 地址、长度均为零。编译器新增独立
  epilogue lowering，把每个 FINAL tile 的 INT16 code 先通过 DMA `SIGN_EXTEND` 扩展为
  INT32，再预载编译期 FP32 bias，最后复用 Complex `FP32_MAC` 的 `src0_i32`、动态
  row-scale 和 feature-broadcast 模式计算

  $$
  y_j=\operatorname{fma}
  \left(\operatorname{fma}(q_j,1.0,0),s^Y_t,b_j\right).
  $$

  其中 $s^Y_t$ 是 MQR4 REDUCE 已写入 L1 的动态 power-of-two 输出 scale；CPU 不参与
  tensor 数值处理。16 路 FP32 `1.0` 作为所有 tile 共享的静态常量，Q/K/V bias 则在
  模型编译期直接打包为 raw FP32。
- 编译器门禁覆盖 Qwen2.5 的 Q 投影 `K=896,N=896` 以及 K/V 投影
  `K=896,N=128`。逐 tile 检查 DMA command 的 INT16 源/INT32 目标、Complex meta
  `src0_i32|row_scale|feature_broadcast=0b111`、16-byte scale LREF 和 FP32 写回；同时
  解析所有 Matrix 外部 descriptor，确认原 bias address/size 字段仍为零。
- CModel 与 RTL 使用同一组 `{INT16_MIN,-3,0,7,30480}` code、`0.25` 动态 scale 和
  五个非零 bias，得到逐 bit 相同的 FP32 结果
  `{c5fff800,c0300000,3f000000,40980000,45ee1e00}`。CModel 完整 44 项回归为零失败；
  RTL `complex-fp32-mac-stream` 专项通过。该链路解决 Q/K/V bias 的指令可执行性，完整
  decoder 对 epilogue 的地址分配和静态 section 绑定仍由模型 package composer 完成。

### Direct compute FIFO 与 accumulator preload 配置边界修复

- Direct compute FIFO 最初同时缓存逐 step 的 context/group/capture 标签和任务级
  `logical_m/logical_n`。compact-C 的 accumulator preload 发生在第一条 compute 命令入队之前，
  此时 FIFO 为空，未定义的 FIFO head 在仿真初始化为零，使 datapath 的 preload mask 全部关闭；
  `M=1,N=16,K=1` 因而丢失原 C seed，首列只写回乘积 `9`，而不是 `101+9=110`。
- FIFO payload 现缩减为 12 bit，只保存每条 compute step 实际变化的
  `context/a_group/b_group/last_context/capture_result`。task controller 已锁存且在命令排空前
  保持稳定的 dtype、topology、compact-A 和逻辑尺寸直接驱动 datapath，使 accumulator clear/load、
  PE enable 生成和延迟结果捕获使用同一任务配置，同时保留两项 compute FIFO 的流水解耦。
- `make -C rtl direct-l1-test` 全部通过。普通真实 L1 `M=1,N=16,K=511` 仍为 32 个 panel、
  32 次 PE issue，连续 issue window 为 61 cycle，steady PE 利用率为 100%；compact-C
  `K=1` 得到逐列 bit-exact 结果，73 cycle 内完成 8 次 C 读取、1 个 operand panel 和 1 次 PE issue。

### Q25FUL1 最终链接阶段重定位 MQR4 外部 descriptor

- 完整 token 生成器的 MQR4/DYNAMIC_A8 命令保存的是 CModel 连续物理镜像中的 40-bit
  descriptor 地址；Q25FUL1 SoC 包把同一份静态参数放在 `package_base + tokenizer_offset`。
  最终打包器现按 descriptor 的静态参数相对偏移重定位 opcode 48/50 的低 64-bit payload，
  并以重定位后的命令镜像重新计算 position-record SHA-256。命令 header、依赖事件、command ID、
  dtype 和所有非外部 descriptor 命令保持逐 byte 不变。
- 链接器采用 fail-closed 检查：原地址必须落在清单声明的静态参数 descriptor 区间；目标完整
  256-byte descriptor 必须同时落在 tokenizer/static-parameter section 与 package 40-bit AXI
  guard 内；Linear 数量、descriptor 对齐/大小、区间重叠、缺失、重复引用以及 external-pointer
  header/dtype 均逐项校验。命令中出现 opcode 48/50 而 manifest 没有启用 relocation 元数据时
  直接拒绝，避免把 CModel 地址静默带入 SoC。
- 独立单测和 Q25FUL1 小型最终打包集成测试共 14 项通过。对真实 layer-0 MQR4 候选执行链接审计：
  1598 条 external-descriptor 命令全部完成重定位（1591 条 Matrix MQR4、7 条 DYNAMIC_A8），
  恰好 1598 个命令发生变化，且每条都只有低 64-bit pointer word 改变；源静态参数范围为
  `[0x1818e180,0x1830d8c0)`，按该候选的实际 Q25FUL1 section 排布得到目标范围
  `[0x10182c6340,0x1018445a80)`，完整 package AXI guard 为
  `[0x1000000000,0x1019180a80)`，均通过 40-bit/section 边界证明。源命令 SHA-256 为
  `e5fdcda96bfc2dd47e4dfdac8133d06060862f1088fa206f96447157ab386916`，链接后为
  `8081176a8ccbf0f0f91c452e729e62c51d1eaee0ea00aed0e061f99bb7ea1e34`。
- 本里程碑闭合了 MQR4 CModel 参数布局到 SoC DDR 包布局的地址链接，不代表尚未绑定的
  layer 1..23 或完整首 token 数值验证已经完成；对应 capability 继续保持关闭。

### Q25FUL1 主图 layer0 七个 Linear 的 MQR4 v2 绑定

- 完整 token 生成器已把 layer0 的 `q/k/v/o/gate/up/down` 七个真实 Linear 从原 MQR3
  composition 片段替换为主命令流中的 `DYNAMIC_A8 + MQR4_GEMM + FP32 bias epilogue +
  FP32_REQUANTIZE`。输入和输出直接绑定现有 Norm、Attention、SwiGLU 与 residual 的 L1
  边界；layer0 中旧 `full.layer0.composition.*` 操作数为 0，避免同一 Linear 被重复执行。
- W4 数据以 v7 composition 的 `weights.w4.bin` 为唯一来源，保持全部 code/zero-point；链接
  只进行 `[group,tile] -> [tile,group]` 的 1 KiB panel 顺序变换，不重新量化。七个原始块与
  最终块分别写入 SHA-256，生产包逐块反向审计均为 exact。MQR4 静态 weight scale/zero-point
  则从同一 composition 的 MQR3 record 恢复，七个 Linear 的 scale-ratio 往返最大绝对误差为
  `3.552713678800501e-15`，从而避免退回 checkpoint 的另一套 AWQ profile。
- 真实 layer0 生成结果为 79,879 条全图命令，其中该七个 MQR4 fragment 共 6,507 条操作：
  7 条 `DYNAMIC_A8`、1,591 条 `MQR4_GEMM`、3,239 条 DMA copy、835 条 FP32 MAC、792 条
  FP32 requantize 和 43 条 fill。外部 descriptor 恰好为 1,598 个、409,088 byte；每个 Linear
  的 descriptor 数均满足 `1 + (2*tile_count+1)`，实际参数镜像区间均在界且含非零内容。
- 生成器现在按每个声明了 `region_bytes` 的 L1 tensor 检查完整区间终点，并逐 Linear 检查
  MQR4 核心工作区不能侵入 conversion/bias scratch。1 MiB L1 下真实包最大声明终点为
  `0xF1900`（989,440 byte），低于 `0x100000`；六个共享 scratch 64-byte 对齐、互不重叠，
  且避开 `0xF0000..0xF0200` 的 attention KV staging。
- 真实产物位于 `.work/qwen25_full_mqr4_layer0_validation_current`，机器可读审计为
  `.work/logs/qwen25_full_mqr4_layer0_audit_20260912.json`。静态 full-token、MQR4 graph、bias
  epilogue、numeric SoC package、full package 与 MQR4 SoC package 共 26 项定向测试通过。
- capability 仍严格关闭：`whole_token_executable=false`、`whole_token_capability=false`，并在
  `layer_1_through_layer_23_mqr4_v2_binding` 失败关闭。剩余工作仍包括 layer 1..23 的真实
  MQR4 主图绑定、完整 24 层 CModel 数值验证；SoC descriptor relocation 已由最终链接阶段
  实现，但本 layer0 结构产物继续保留 relocation-required 标志，不能单独宣称首 token 可执行。

### Direct compute drain 接收末尾 panel 响应

- compute command FIFO 允许控制器在 datapath 接受命令前继续推进，但最后一条命令入队时，
  与它对应的 B panel 响应可能仍停在 L1 panel 接口。控制器原先立即进入
  `ST_COMPUTE_DRAIN` 并撤销 `panel_rsp_ready`，使该命令永远得不到操作数；小型 MQR4
  SoC fixture 因而在第三个 Direct 子任务后固定停于 MQR4 `DIRECT_WAIT`，仅完成 48 次
  PE issue。
- `ST_COMPUTE_DRAIN` 现继续接收所有已经发出的 panel 响应并送入 operand FIFO，同时在该
  状态检查 panel response status。匹配末尾命令的响应入队时，compute command FIFO 仍非空，
  所以 `compute_pipeline_pending` 不会在同一周期错误清零。Q4/Q6 partial-block 预取到下一块
  的 panel 则保留在 operand FIFO；output store 不清除它，`ST_BLOCK_CLEAR` 后由下一块首条
  compute step 按序消费。
- `direct-l1-test` 新增 `+tail_rsp_delay` 定向回归，故意把最后一个 B response 推迟到控制器
  已进入 drain 后才释放；普通、末尾延迟和 compact-C 三种路径均保持 bit-exact。启用 DDR
  时序的 fresh SoC 回归中，`K=256,N=17` 小 fixture 完成 15 条命令和 17 个输出，NPU program
  为 **7,241 cycles**、仿真端点为 **23,449 cycles**；真实 layer0 `o_proj K=896,N=896`
  完成 285 条命令和 896 个输出，NPU program 为 **416,321 cycles**、仿真端点为
  **475,138 cycles**。后者和修复前能够侥幸避开该握手时序的成功样例周期完全相同，因此修复
  消除了响应时序相关死锁，没有降低正常路径吞吐。

### Q25FUL1 全 24 层七投影 MQR4 主图结构绑定

- 完整 token 主图的 MQR4 替换逻辑已从 layer0 泛化为任意连续 decoder 层；24 层结构门禁逐层
  将 `q/k/v/o/gate/up/down` 七类 Linear 插入同层 Norm、Attention、SwiGLU 和 residual 的既有
  L1 边界，并删除对应旧 composition/pack/requant 操作。全层结构回归确认 168 个绑定的
  `linear_index` 为 `0..167`、每层投影顺序固定，所有层旧 `full.layer*.composition.*` 运算均为
  0，避免 MQR3 与 MQR4 重复执行。
- 全图清单按实际片段汇总为 168 条 `DYNAMIC_A8`、38,184 条 `MQR4_GEMM` 和 38,352 个外部
  descriptor（9,818,112 byte）；descriptor 数严格等于动态量化与矩阵命令之和。任一层缺少
  投影、绑定索引不连续、命令/descriptor 数不符都会拒绝生成。共享 MQR4 scratch 沿用 layer0
  已验证的 1 MiB L1 布局：最大声明终点 `0xF1900`，各层按执行顺序复用，不为 24 层复制空间。
- 对真实 v7 composition 的全部 168 个 decoder Linear 进行了独立源数据审计。原始 W4 共
  178,913,280 byte；每块仅作 `[group,tile] -> [tile,group]` 的 1 KiB panel 置换后再反向置换，
  168/168 均逐 byte 恢复原始 code，未重新量化。静态 scale/zero-point 仍从各自 MQR3 record
  恢复，`activation_scale * recovered_weight_scale / output_scale` 与原编码 ratio 的全局最大
  绝对误差为 `2.842170943040401e-14`。
- 按 Linear 执行顺序且禁止单块跨 16 MiB 窗口的 decoder-only 地址审计占 198,541,312 byte、
  12 个 weight window，处于 16-window 硬件上限内。它不等同于完整物理镜像：LM-head 仍需和
  decoder 权重联合装箱；两者原始 W4 合计 246,980,608 byte，再加 LM-head 原 MQR3 参数为
  247,014,656 byte，若沿用 decoder 顺序装箱产生的窗口空洞会越过 256 MiB，必须跨两类权重做
  联合装箱。MQR4 profile/descriptor 也需补齐 KV window 调度。因此 24 层结构候选
  仍保持 `whole_token_executable=false`、`whole_token_capability=false`；未绑定真实全层片段时
  在 `all_decoder_mqr4_real_weight_profile_binding` 失败关闭，即使真实片段齐全也会继续在
  `mixed_decoder_lm_head_weight_image_binding` 失败关闭，不能越过 SoC descriptor relocation 与
  24 层 CModel 数值验证。
- static-full-token 定向单元测试 11 项、连同 MQR4 graph/bias/SoC relocation/full-package 的
  相关回归 34 项全部通过，覆盖 layer0 兼容路径、24 层 168-Linear 替换、精确清单计数、
  非连续索引拒绝及原有结构编译。真实审计保存在
  `.work/logs/qwen25_all_decoder_mqr4_source_audit_20260912.json`。

### MQR4 定点 scale 乘法改为 radix-4 Booth

- MQR4 宽定点合并原先使用 31 轮 radix-2 shift/add 完成一次 128×31 bit scale 乘法。该单通路
  在真实 `o_proj K=896,N=896` 中占据 236,577 个状态周期，是 CModel 周期估计偏乐观、SoC
  MQR4 吞吐偏低的主要来源之一。
- scale 单元改为 16 轮 radix-4 modified Booth。每轮只选择 `0/±A/±2A` 并复用一个 160-bit
  加减通路，不引入并行 128×31 乘法器或 DSP 依赖；符号、128-bit 饱和边界与结果位级合同保持
  不变。新增 110 组边界及随机乘积回归，并把该目标加入 Matrix 引擎标准测试集合。
- CModel 的 MQR4 tiled descriptor 周期模型同步为每次 scale 操作 16 个 Booth digit 加启动、结果
  消费共 18 个控制周期，分别覆盖 ACCUM、REDUCE 和 FINAL 阶段，避免性能预算继续使用旧近似值。
- 启用 DDR 时序的真实 `o_proj` SoC 回归仍逐元素 bit-exact，NPU program 从 **523,462** 降至
  **416,321 cycles**，减少 **107,141 cycles（20.47%）**；仿真端点从 584,086 降至
  475,138 cycles。阶段统计为 ACCUM 289,296、REDUCE 1,673、FINAL 39,256，其中 scale-mul
  状态 129,042 cycles；Direct PE 活跃槽为 28,928/28,928，空间利用率 100%。这项优化确认了
  当前单 scale 通路仍是整 token 性能风险，后续需要在综合面积和 100 MHz 时序约束下评估多 lane
  或复用 PE 加法链，不能仅依据单 Linear 的 20.47% 改善宣称达到 2.1 token/s。

### Q25FUL1 全层 MQR4/LM-head 联合物理镜像与参数窗口链接

- static full-token producer 已完成 24 层 168 个 decoder Linear 的真实 MQR4 fragment、profile、
  state、bias、requant 与 external descriptor 物理链接。decoder 的 tile-major W4 与 LM-head 原
  MQR3 weight/parameter 按块做联合 first-fit-decreasing 装箱：有效 payload 恰为
  **247,014,656 byte**，含 640,192 byte 窗口填充后的镜像为 **247,654,848 byte**，占 15/16
  个 16 MiB weight window；每块均保持在单一 24-bit AREF 窗口内并逐块 SHA-256/源范围回读。
- decoder MQR4 参数镜像为 34,964,480 byte、跨 3 个 KV window。主图按 tensor 实际引用插入
  117 条 `SET_WEIGHT_WINDOW` 和 116 条 `SET_KV_WINDOW`，末尾均恢复 window 0；所有 DDR
  AREF 均检查 `offset+region_bytes<=16 MiB`。CModel 连续镜像中的 38,280 个 field 48/50
  descriptor pointer 又通过 final SoC relocation 的 identity preflight，38,280/38,280 与
  168 条 manifest range 一一对应，最终 packager 可按同一 parameter-relative offset 重定位。
- 复核激活动态量化后，Q/K/V 仅由 Q 发布一份 A8 codes/runtime scale，gate/up 仅由 gate
  发布一份；O、down 保持独立，因而 24 层 `DYNAMIC_A8` 从 168 条降为 **96 条**。共享前先
  严格检查 K、activation scale 与 clip 合同一致；consumer 重新加载自己的 `total_tiles` 初始
  state，只复制 snapshot 的 runtime 数值字段和 READY 位。consumer 的首个 ACCUM 通过事件
  等待 READY，O/down 的新量化又等待上一共享组末消费者，防止 A8 codes/state 提前覆盖。
  去重后 Matrix 仍为 38,184 条，descriptor 从 38,352 个降为 **38,280 个（9,799,680 byte）**。
- 正式主图不再继承诊断图 `_namespace_fragment` 的全 `ordered` 行为，而是保留原 dependency
  DAG；MQR4 fragment 已接入 weight/profile 双 bank。定向测试确认 tile 1 DMA 不带 ordered、
  可在 tile 0 Matrix 时预取，tile 2 复用同 bank 前等待 tile 0 ACCUM 消费完成。新增测试同时
  覆盖 mixed-image 全范围回读、篡改 relocation map 拒绝、DYNAMIC_A8 descriptor 压缩、
  source/scale 不一致拒绝、共享 state 事件以及 weight/KV window 恢复。
- 真实产物位于 `.work/qwen25_full_mqr4_mixed_validation_current`：339,910 条命令，最大 L1
  声明终点为 `0xF1C40`（990,272 byte），完整连续物理布局通过 40-bit 地址检查。当前里程碑
  已关闭全层真实绑定、联合权重镜像、参数窗口和 descriptor relocation 缺口，但尚未进行
  24 层 CModel 数值验收，因此 `whole_token_executable=false`、`whole_token_capability=false`，
  唯一失败关闭点保持 `full_24_layer_cmodel_numeric_validation`。

### Native chat 切换到 MQR4 v2 功能指令链

- Native chat 的 CModel Linear 已删除 v1 `FULL` descriptor 和 Host
  `std::fma(code, scale, bias)`。每个 decode row 先提交 field 50 `DYNAMIC_A8`，再按输出 tile
  提交 field 48 `ACCUM`、一次 `REDUCE` 和逐 tile `FINAL`；`REDUCE` 的完成进度按 summary
  tile 数核对。输出通过 DMA 从 INT16 sign-extend 到 INT32，随后提交与编译器
  `mqr4_bias_epilogue` 相同的 row-scaled Complex `FP32_MAC`，计算顺序为
  `((code × 1.0) × dynamic_scale) + FP32 bias`。q/k/v 的 FP16 checkpoint bias 在构建
  artifact 时转换为 FP32 常量并由 DMA 预载，Host 不再执行该 tensor 算术。
- v20 CPU oracle 同步采用 Matrix 先对无 bias 的宽累加结果做动态 INT16 归一化、再加 FP32 bias
  的顺序。真实 409,186,560-byte v20 package 上，layer0 的 q/k/v/o/gate/down 以及 LM-head
  首块和末块单行结果均与 CPU oracle 逐 bit 相同。功能周期分别为 q/o 133,323，k/v 20,469，
  gate 716,402，down 257,923，LM-head 首块 603,522、末块 58,087。
- source、wide/shift spill、bias/ones preload 和 epilogue widening 已走实际 CModel DMA command；
  weight/profile tile 仍由 Runtime 直接复制到 L1。上述周期因而只证明功能指令链可执行，尚未计入
  weight/profile DMA、完整首 token 调度或 DDR 带宽，不能外推 token/s。完整首 token 在 120 秒
  Host timeout 内未完成，当前里程碑明确保持 performance-incomplete。

### Native chat MQR4 weight/profile 切换到真实 DMA

- 每个 MQR4 artifact 新增第二套 weight/profile L1 bank，tile 按奇偶选择 bank；Matrix descriptor
  直接绑定对应地址。原先写入 L1 的两处 Host `memcpy` 已替换为 DDR→L1 `COPY_1D` 命令，
  source、weight/profile、wide/shift、bias/ones 和 epilogue 数据路径至此全部由 CModel DMA 执行。
- 真实 v20 package 的 q_proj、down_proj、LM-head 首块和末块继续与 CPU oracle 逐 bit 相同。
  包含全部搬运后的串行功能周期分别为 195,651、582,611、888,450 和 84,799；相对上一阶段
  分别增加 62,328、324,688、284,928 和 26,712 cycles，明确量出了原 Host 绕过所隐藏的开销。
- 当前提交仍逐条运行并查询 DMA/Matrix，两个 bank 尚未形成执行重叠。下一阶段需要用 Event
  保护 bank 复用，在 Matrix 消费 tile `t` 时预取 tile `t+1`，并由同一个 scheduler run 得到
  重叠后的架构周期；在此之前不依据串行周期或 Host wall time报告 token/s。

### Native chat MQR4 ACCUM 与下一 tile DMA 双缓冲重叠

- tile 0 先装入 bank 0；随后每轮把 tile `t` 的 ACCUM Matrix task 与 tile `t+1` 的
  weight/profile DMA tasks 一起提交给 CModel scheduler。下一轮只在该 task group 完成并查询
  后继续，因此奇偶 bank 不会在 Matrix 消费结束前被覆盖。ACCUM 改走普通 cycle scheduler，
  不再调用只能接受单一 live task 的 functional 快捷入口；总周期按 scheduler 实际推进量累计，
  不把并行 task 的 `end-start` 重复相加。
- 真实 v20 package 上 q/k/v/o/gate/up/down 与 LM-head 首尾块继续逐 bit 通过。q_proj 从
  195,651 降至 166,998 cycles（-14.64%），down_proj 从 582,611 降至 438,018（-24.82%），
  LM-head 首块从 888,450 降至 755,597（-14.95%），末块从 84,799 降至 72,818
  （-14.13%）。这些差值来自同一 CModel task scheduler 内的 DMA/Matrix 重叠，不使用 Host
  wall time，也没有省略 weight/profile 搬运。
- 单 Linear 正向结果尚不等于完整首 token 门禁。后续仍需输出 Dynamic-A8、DMA、ACCUM、
  REDUCE、FINAL、FP32_MAC 的 task-active 与 scheduler elapsed 分项，定位串行尾部，再完成
  全 token 输出和周期核对后才能判断 2.7 token/s 目标。

### MQR4 scale 并行度与 8 个物理 PE 对齐

- Matrix 默认配置新增 **8 条**独立 radix-4 scale lane，与 8 个物理 PE 的列并行度一致；
  ACCUM 的 W-scale 及 FINAL 的 activation-scale/RNE 均按最多 8 列同时启动，REDUCE 继续只启用
  lane 0。参数门禁允许 1/2/4/8 lane，定向 lint 四种配置均通过；scale 单元回归覆盖 active
  tail 1..7、完整 8-lane 批次及 100 组八路随机输入，共 946 个乘积。`K=256,N=17` 引擎回归
  同时覆盖 16 列整 tile 和 1 列尾 tile，保持逐元素 bit-exact。
- FINAL 不再为同一 64-bit packed shift word 的每一列重复发起读取。每批最多一次读取 8 个
  shift byte；任意非对齐地址跨 beat 时最多补一次读取，随后仍通过单端口 L1 串行读取每列
  128-bit wide accumulator 的两个 beat。真实 `o_proj` 因而每个 FINAL tile 从 16 次重复 shift
  读取降为 2 次；全 Linear 的 FIN_SHIFT 批次为 112，wide 读取仍为 1,792 beat。ACCUM profile
  受单端口和每项 64-bit ABI 限制，仍串行执行 6,272 次 PROF_ENTRY；仅这些 entry 自身占
  6,272 状态周期，连同最少一拍 request/response 的硬件下界为 18,816 cycle。该串行流量没有
  抵消 scale 并行收益，但仍是后续 L1 预取或 profile 布局优化的目标。
- 启用 DDR timing 的 fresh SoC 回归中，小型 `K=256,N=17` fixture 完成 15 条命令和 17 个
  输出，NPU program 从 **7,241** 降至 **6,387 cycles**，仿真端点从 23,449 降至 22,595；
  真实 layer0 `o_proj K=896,N=896` 完成 285 条命令、896 个输出并与 CPU golden 逐元素
  bit-exact。其 NPU program 从 **416,321** 降至 **297,993 cycles**，减少
  **118,328 cycles（28.42%）**；仿真端点从 475,138 降至 356,810。ACCUM 从 289,296
  降至 190,512，REDUCE 保持 1,673，FINAL 从 39,256 降至 19,656；scale-mul 状态从
  129,042 降至 16,146，Direct wait 保持 38,416。DDR 流量保持 588 次读/492,560 B 和
  228 次写/1,824 B，说明收益来自控制器计算和本地读取调度，而不是减少模型数据。
- CModel 同步按 8-lane batch 估算 tiled ACCUM/FINAL，1..16 tile-columns 的回归覆盖所有尾批；
  真实 dense `o_proj` package 运行结果为 **133,692 cycles** 且 CPU golden exact。另修正
  Dynamic-A8 的乐观估算：64-bit L1 每拍只读两个 FP32，K=256 的 pass1/pass2/output 至少需要
  128+128+32 次端口事务，因此外部 Descriptor 估算由 177 调整为 **337 cycles**。这是周期
  模型纠偏，不是 RTL 性能提升。CModel 全量 **44/44** 通过。
- 本轮完成 fresh Verilator elaboration、功能仿真与 DDR timing SoC 仿真，但尚未对新增八路
  scale bank 运行新的 Vivado 综合或布局布线；因此 **100 MHz 时序仍是未关闭的验收项**，
  当前周期收益不能作为频率收敛证据。八路复制没有加深单 lane 的 160-bit Booth 加法链，正式
  验收仍须用同一 10 ns 约束检查 setup/hold、面积与布线扇出，必要时在累加/对齐边界加流水寄存。

### MQR4 tile 权重与 profile 双缓冲预取

- MQR4 v2 Linear 图增加第二组 L1 weight/profile staging 区。偶数 tile 使用主缓冲，奇数
  tile 使用备用缓冲；同一缓冲只有在 Matrix 完成对 `tile-2` 的消费后才能被 DMA 覆盖。
- 依赖关系改为：首个 tile 的 Matrix 同时等待 DYNAMIC_A8 和本 tile profile；后续 Matrix
  同时等待前一 tile Matrix 与本 tile profile。这样 DMA 可在 Matrix 计算 tile `t` 时搬运
  tile `t+1`，同时保持 ACCUM 的 M4TS 状态顺序与 L1 生命周期正确。
- 最大 down-projection 的备用 weight/profile 区分别为 38 KiB 与 4,928 B；固定地址终点
  `0x42b40`，仍低于 1 MiB L1 上限。该修改不改变命令数量、W4 字节、profile 数值或 Matrix
  descriptor，仅改变 L1 地址和事件依赖。
- `test_awq_w4a8_lowering` 与 `test_qwen25_mqr4_v2_linear_graph` 共 15 项通过，覆盖双缓冲地址、
  tile-1 提前搬运依赖以及 24 层图编译。周期收益须在完整 MQR4 主图完成物理链接后用 DDR
  timing SoC 回归量化，当前不把结构并行能力写成已达到 token/s 目标。

### Dynamic A8 的已量化 INT8 并行输入路径

- field 50 `DYNAMIC_A8` 新增明确的源类型合同：numeric config
  `0x00011046` 继续表示原有 FP32 bit-pattern 输入，`0x00011045` 表示已有静态 scale 的
  INT8 输入。INT8 模式在 M4TS `state+16` 读取正有限的 `source_scale`，在 A8 payload、Q31
  参数和其余状态均写完后，才用本行动态 `output_scale` 覆盖同一字段并最后发布
  `A8_READY`。驱动新增 fixed-source state 初始化接口，避免调用者手写该覆盖语义。
- 对输入码 $q_i$、静态比例 $s_X$、clip $\alpha$ 和
  $m=\max_i|q_i|$，逐元素新码不需要还原 FP32：

  $$
  q_i^A=\operatorname{sat}_{[-128,127]}\!\left(
  \operatorname{RNE}\!\left(q_i\frac{127}{\alpha m}\right)\right),
  \qquad
  s_A=\max\!\left(s_X\frac{\alpha m}{127},2^{-24}\right).
  $$

  第一遍每个 64-bit L1 beat 并行求 8 个 INT8 的绝对值与最大值；每行只借用共享标量浮点
  通路计算 `alpha*max`、`/127`、倒数和 `source_scale*dynamic_scale`。第二遍将倒数转为一组
  Q31 multiplier/shift，对 8 个 lane 并行执行带符号 ties-to-even RNE 和饱和；逐元素路径不再
  经过 FP32 FMA。CModel、RTL、assembler、驱动的源 dtype、步长和状态语义已同步。
- Qwen2.5 static-full MQR4 图删除了每个 Linear 的 1,024-byte 重复 scale DMA，以及每 256
  元素一组的 INT8 DMA widen、FILL 和 `FP32_MAC` 还原链；96 个 Dynamic owner 直接读取其
  上游 INT8 L1 row，共享 owner/consumer 与 1 MiB L1 地址合同保持不变。只计算 Dynamic
  本体时，长度为 $K$ 的 FP32 路径至少产生 $K/2+K/2+K/8=9K/8$ 次 64-bit 数据事务；INT8
  路径为 $K/8+K/8+K/8=3K/8$ 次。周期模型的固定开销为 49 cycles，因此 K=256 从 337
  降到 145 cycles，K=896 从 1,057 降到 385 cycles，K=4,864 从 5,521 降到 1,873 cycles。
  这是单 L1 端口下的事务/估算周期改善，不代表完整 token 已达到性能目标。
- 定向验证覆盖 $\alpha=1/0.98/0.95$、$m=1/127/128$、正负数、饱和和 $\pm63.5$ 的
  ties-to-even；CModel 以独立数学 golden 比较全部输出，RTL 比较 8-lane packed bit-exact
  结果和最终 scale。为消除 Dynamic 内部 tag/output FIFO 的 ready 组合环，深 FIFO 启用
  `CUT_READY`；只在 FIFO 满且同拍 pop 时插入一个上游停顿，不改变已接收数据或顺序。
- 后续 activation-sum sidecar 采用固定派生地址方案：Dynamic 第二遍本来会看到全部 A8 code，
  可同时按 128 元素累加并把每组 INT32 sum 写在 `dst+align64(K)`。MQR4 每个输出 tile/group
  随后只读一个 sidecar，而不再重复 16 拍扫描同一 A8 group。该方案不占 descriptor 字段，
  但本轮仅记录 ABI；待 MQR group 流水改造完成后再独立实现和测量，避免并发修改控制器。

### Native MQR4 whole-Linear 物理 PE 分母

- 定向 runner 新增 scheduler `program_cycles`，并分别输出 DMA、Dynamic-A8、ACCUM、
  REDUCE、FINAL、FP32_MAC 的 task-active 周期。task-active 可以在同一 scheduler run
  内重叠，因此只用于定位，不相加冒充 program cycles。
- 物理阵列同时输出 ACCUM descriptor 派生的 `active_pe_slots`、边缘补齐后的
  `available_pe_slots`、`PE compute cycles=available_pe_slots/8`，并明确区分局部
  `active/available` 与 whole-Linear `active/(program_cycles*8)`。真实 v20 layer0
  `o_proj`（M=1,K=N=896）bit-exact：总计 802,816 MAC，166,998 program cycles，
  4.8073 MAC/cycle，即 64-MAC/cycle 峰值的 7.5115%；计算窗口内 100,352/100,352
  physical slots 活跃（100%），但 PE compute 仅覆盖 12,544/166,998 cycles
  （7.5115%）。这证明阵列进入点积窗口后没有 PE slot 气泡，同时证明 64 MAC 峰值没有在
  whole Linear 持续发挥；后续优化必须缩短 DMA、scale、归约和写回造成的窗口外周期。
- 同次运行的 task-active 分项为 DMA 159,412、Dynamic-A8 1,057、ACCUM 29,344、
  REDUCE 70、FINAL 5,152、FP32_MAC 672 cycles。DMA 与 ACCUM 已在同一 scheduler run
  通过奇偶 weight/profile bank 重叠；这里没有省略搬运，也不使用 Host wall time推导 token/s。

### Native MQR4 wide accumulator 与 common shift 驻留 L1

- v20 decode 的最大单 Linear 输出列数为 4,864；所有列的 128-bit wide accumulator
  共 77,824 B，common shift 共 4,864 B，可同时放入 1 MiB L1。ACCUM/FINAL descriptor
  现在直接寻址各 tile 对应的驻留列区间，删除了两阶段之间逐 tile 的 wide/shift DDR
  spill 与 reload。weight/profile 仍由真实 DDR→L1 DMA 搬运，并继续与下一 tile ACCUM
  在同一次 scheduler run 内做奇偶 bank 预取；本轮没有用 memcpy 代替模型参数搬运。
- 真实 v20 package 的 layer0 q/k/v/o/gate/up/down 与 LM-head 首尾块共 9 个代表性 Linear
  全部与 CPU oracle 逐 bit 一致。q/o 从 166,998 降至 73,702 cycles（-55.87%），gate/up
  从 896,893 降至 390,429（-56.47%），down 从 438,018 降至 344,722（-21.30%），
  LM-head 首块从 755,597 降至 329,101（-56.45%），末块从 72,818 降至 32,834
  （-54.91%）。
- `o_proj` 的 802,816 MAC / 73,702 program cycles = 10.8927 MAC/cycle，即 64-MAC
  峰值的 17.0199%；局部 physical-slot 利用率仍为 100%，whole-Linear PE compute
  coverage 提升到 12,544/73,702=17.0199%。gate/up 为 17.4413%，down 为 19.7539%。
  这些都是 CModel scheduler 架构周期；在完整首 token 正确结束并计入非 Linear阶段前，
  不据此宣称达到 2.7 token/s。

### RTL MQR4 profile entry 连续加载与整段 PE 利用率审计

- 当前 RTL 对一个 `K=128/Ntile=16` group 的关键路径可以按控制状态精确拆分。旧 profile
  路径的每个 64-bit entry 都经过 `MEM_REQ/MEM_WAIT/PROF_ENTRY`，无背压且响应延迟一拍时为
  `16×3=48` cycles；activation sum 同样为 `16×3=48`，scratch partial 为 `8×3=24`；
  Direct 为 `DIRECT_REQ` 1 cycle 加已有 SoC 实测 `DIRECT_WAIT` 98 cycles；8-lane scale 为两批
  `2×(ACC_MUL_REQ 1 + ACC_MUL_WAIT 17)=36` cycles。group 级明确下界因此为 255 cycles，
  其中只有 Direct 点积窗口产生 64 MAC/cycle。profile header、M4TS、tile wide/shift/summary
  收尾和实际 L1 仲裁延迟在 group 下界之外单独计入。
- 普通 L1 client 已有两项 request queue 和有序 response FIFO。本轮将 profile entry 改为独立
  ordered stream：request index 与 response index 分开推进，`ready` 连续时 16 个地址逐拍接受，
  同时把前拍响应写入原有 multiplier/shift/zero-point 寄存器。首请求到末响应为 17 cycles，
  相对旧 48-cycle 下界每组减少 31 cycles；任何 memory/profile 错误会立即停止新请求，并在
  发布失败完成前排空已经接受的 lookahead，避免残留响应进入下一任务。ABI、profile 布局和
  数值运算均未改变。
- 既有 fresh RTL SoC `o_proj M=1,K=N=896` 基线包含 56 tiles、每 tile 7 groups，即 392 个
  group 和 6,272 个 profile entries；ACCUM/REDUCE/FINAL 分别为 190,512/1,673/19,656
  cycles，NPU program 为 297,993 cycles。Direct wait 为 `392×98=38,416` cycles；scale
  为 ACCUM `392×2×18=14,112`、REDUCE 18、FINAL `56×2×18=2,016`，合计 16,146。
  旧 profile 的无背压下界为 `392×48=18,816`；新 stream 下界为 `392×17=6,664`，理论
  可去除 12,152 cycles。这个差值是协议下界，完整 SoC 的实际收益仍由 L1 仲裁回归测量。
- 整段利用率使用有效 MAC 除以墙钟周期和 64-MAC/cycle 峰值。上述 RTL SoC 基线的
  802,816 MAC 在 ACCUM 内为 **6.5844%**，计入全部 MQR4 Matrix phases 后为 **5.9214%**，
  计入完整 297,993-cycle program 后为 **4.2095%**。原 `28,928/28,928` 只说明 Direct
  datapath 已进入 compute window 时 physical slot 没有气泡，不能表示 whole Linear 达到
  100% PE 利用率。只扣除 profile 协议下界时，三项分别投影为 7.0330%、6.2818% 和
  4.3885%；这些投影不替代新的 DDR timing SoC 实测。上节 17.0199% 是 wide/shift 驻留后的
  CModel scheduler 结果，统计边界与该 RTL SoC 基线不同。
- 新增定向 RTL 测试用可每拍接收请求、前拍有序返回的合法 L1 模型，检查 16 个地址连续无
  气泡、全部 profile 字段逐 bit 写入正确，并注入第 3 项坏 entry，确认仅接受一项同拍
  lookahead 后停止且排空。原 `K=256,N=17` 端到端引擎回归继续覆盖非零 zero-point、16 列
  整 tile、1 列尾 tile、128-bit wide 累加和 FINAL RNE，输出逐 bit 通过。
- 下一步 group 流水的最低风险结构是两个 64-byte Direct scratch bank，加两套 group context
  保存 activation sum、16 项 profile 和 group id；Direct producer 写 bank `g+1` 时，scale
  consumer 只读 bank `g`，bank 覆盖由 consumer-done credit 保护。这样先保留现有每组 Direct
  描述符合同也能重叠 PE 与 scale。进一步消除每组 Direct task 启停，需要 Direct engine 暴露
  有序 group-partial completion，或新增 tile 内 group loop；该接口改动和 activation-sum
  sidecar 留在后续独立里程碑。

### Native MQR4 v20 完整首 token 与 phase breakdown

- 使用一个未缓存 prompt token、greedy、`max-new-tokens=1` 完成真实 v20 package 全部 24 层
  和 38 个 LM-head chunk。CPU 与 CModel 均选择 token ID 52643（`ascus`），CModel 正常
  返回到交互循环，没有 command error 或超时。这是首个完整 token 数值/控制流门禁。
- `QWEN_MQR4_TOKEN_PROFILE=1` 按请求前后计数器差值输出：43,356,387 Linear program
  cycles；DMA 39,835,214、Dynamic-A8 324,878、ACCUM 17,769,248、REDUCE 16,541、
  FINAL 2,622,368、FP32_MAC 342,048 task-active cycles。task-active 含重叠，不相加。
  active/available physical PE slots 为 61,745,152/61,745,152（局部 100%），whole-token
  Linear program 分母下为 17.8016%。
- 若只把已建模的 Linear scheduler cycles 除以 100 MHz，当前为 2.3065 token/s，低于
  2.7 token/s 对应的 37,037,037 cycles/token。并且 RMSNorm、RoPE、attention、residual、
  SwiGLU 等 FP32 block ops 当前仍由 Host 执行且没有架构周期，因此 2.3065 也不能当作完整
  硬件 token/s 宣称；下一步必须继续减少真实 DMA/尾部串行周期并把非 Linear 阶段纳入命令图。

### Native MQR4 首 token DMA 对象级字节账本

- 同一 bit-exact 首 token 的 DMA 方向计数为 DDR read 282,634,112 B、DDR write 0 B、
  L1→L1 2,280,320 B。DDR read 按对象分为 weight 246,980,608 B、profile
  32,696,832 B、activation 1,119,232 B、bias/FP32 seed 1,824,256 B、constants
  13,184 B；wide 与 shift 均为 0 B。output widening 为 1,824,256 B L1→L1。
- 首次请求创建的 unique weight/profile payload 分别为 246,980,608 B 与 32,696,832 B，
  与实际搬运量完全相等，倍率均为 1.0000。当前没有重复 weight/profile DMA 可删除；要把
  DDR beat 至少降低 8%，必须改变 profile 表示或跨 token 驻留，而不能省略真实搬运。
- DDR write 为 0 暴露了仍未计费的边界：最终 FP32 结果目前由 Host 从 L1 读取。该结果继续
  明确标记为 performance-incomplete；补齐 output DMA 会增加而不是减少周期，不能在补齐前
  用 43,356,387 cycles 宣称完整硬件吞吐。

### MQR4 v20 逐位可逆 4-byte profile 原型

- focused probe 扫描全模型 3,859,072 个 entry、28,504 个 tile、241,192 个
  group×16-column block。全部 Q31 multiplier 均满足 bit30=1、bit31=0、低 7 bit 为 0；
  隐含 bit30 后保存 bits29:7 的 23-bit residue，可逐位重建全部 multiplier。zero point
  全部位于 [-8,7]，可用 signed nibble 无损保存；这条路线不使用已证实有误差的 FP16 近似。
- shift 全局范围为 32..42；group×16 的最大 span 为 7，直方图为 span0 75,293、span1
  90,028、span2 64,904、span3 9,859、span4 939、span5 137、span6 28、span7 4。
  跨一个 tile 全部 group 的最大 span 为 8。因此 23-bit multiplier residue + 4-bit zero
  + 4-bit shift delta 共 31 bit；tile header 的 reserved byte 保存 shared base shift 后，
  4-byte entry 对当前 v20 是完全可逆的，另有 1 bit 可作版本/校验用途。
- 保持每 tile 64-byte header 时，profile 从 32,696,832 B 降至 17,260,544 B，减少
  15,436,288 B，对 64-bit DDR 理想下界为 1,929,536 cycles。即使全部转化为 program
  cycle 收益，43,356,387 也只降到 41,426,851，仍高于 2.7 token/s 的 37,037,037-cycle
  门槛；紧凑 ABI 还必须结合输出边界补齐、无 bias seed 的 DDR 消除及更深的阶段重叠。
- 本轮只提交 package 分布/可逆性 probe 与预算，不修改正在并行开发的 MQR4 RTL/CModel
  decoder。现有运行路径继续使用 8-byte profile，不能把原型预算当作已获得周期。

### 4 PE / 32 MAC/cycle 下的 exact-4B profile roofline

- 新目标按 4 个物理 PE、每 PE 每拍 8 MAC，即 32 MAC/cycle 计算，不再沿用前述 64-MAC
  峰值。DDR 权重/profile 字节与 PE 数无关；Direct dot compute 则从 8 PE 的
  7,718,144 cycles 翻倍到 15,436,288。保持现有 8 条 scale lane 时，ACCUM task-active
  由 17,769,248 估算为 25,487,392；加 REDUCE/FINAL 后 Matrix active 约
  28,126,301 cycles，仍低于 exact-4B profile 后约 37,905,678 DMA-active cycles。
- `o_proj` 的 8-PE Direct compute 为 12,544 cycles；4 PE 后为 25,088。ACCUM
  task-active 由 29,344 增至约 41,888，加 REDUCE 70 与 FINAL 5,152 后 Matrix 为
  47,110 cycles。该数值是单个 Linear 的周期，不是 LUT 面积，不能用于判断 Matrix 是否满足
  `<60,000 LUT`。其 profile 由 53,760 B 减到 28,672 B，理想节省
  3,136 DDR cycles；compact-profile DMA active 约 62,980，仍长于 Matrix，因此 tile
  主体可继续隐藏 Direct。最后一个 tile 没有下一块 DMA 遮蔽，计入 224-cycle Direct tail 后，
  whole Linear 乐观估算为 70,790 cycles：11.3408 MAC/cycle，即 32-MAC 峰值的 35.44%。
- 全 token 共有 206 个 Linear；4-PE 下最后一个 ACCUM tile 的额外未遮蔽 Direct tail 为
  24×(6×224+1,216)+38×224=69,952 cycles。把 exact-4B profile 的 1,929,536-cycle
  理想收益全部视为 critical-path 收益后，program 乐观下界为
  43,356,387-1,929,536+69,952=41,496,803 cycles，即 100 MHz 下 2.410 token/s；
  493,961,216 MAC 对应 11.9036 MAC/cycle、32-MAC 峰值的 37.20%。该值仍比
  37,037,037-cycle 门槛高 4,459,766 cycles，而且尚未计入 Host FP32 block ops 与输出边界。
- 以上是基于已测 task-active、逐 tile DMA 主导关系和 exact-4B 字节数的 roofline，不是新
  CModel/RTL 实测，也没有提供 4 PE Matrix 的综合面积结论。若采用四个 radix-4 32x24
  scale 核，单次乘法按 12 拍、16 列按四 lane 分四批共 48 拍，仍可隐藏在 4 PE Direct 的
  64 拍/group 内；最终结论必须由实现后的 CModel 周期和 Vivado LUT/WNS 共同确认。

### MQR4 M24 等价数学合同

- 对当前 fixed-point 生成规则，输入先规范为有限正 FP32。其归一化 significand 只有 24 个
  有效 bit，因此 Q31 multiplier 必满足 `M31 & 0x7f == 0`。定义
  `M24 = M31 >> 7`、`shift' = shift - 7`，则对任意整数 `x`：

  $$
  \frac{x\,M31}{2^{shift}}
  =\frac{x\,(M24\ll7)}{2^{shift'+7}}
  =\frac{x\,M24}{2^{shift'}}.
  $$

  两侧是同一个有理数，ties-to-even RNE、饱和和符号处理的输入完全相同，不是近似截断。
  v20 profile 的 `shift=32..42`，所以 `shift'=25..35` 始终合法；focused probe 已对
  3,859,072 个 entry 验证 `M31 == (M31>>7)<<7`。
- 4-byte entry 可保存 M24 的隐含最高位之外 23-bit residue、4-bit signed zero point，以及
  调整后 shift 的 shared-base delta/对齐字段。当前每 tile 全 group 的 shift span 最大为 8，
  4-bit delta 足够；header reserved byte 保存 base 后仍有 1 个 entry bit 可用于版本或校验。
  解码必须先恢复 `M24` 与 `shift'`，不能把 FP32 scale 舍入为 FP16。
- Dynamic-A8 写入 state 的 activation multiplier 若也改用 M24，必须先把 activation scale
  canonicalize 为 FP32，再调用相同的正数 fixed-point 规则，并硬检查 multiplier 低 7 bit 为
  0、shift 大于 7，随后保存 `M24` 和 `shift-7`。若在 double 中保留未规范化的中间结果，
  low7 合同不成立，不能复用该压缩/乘法数据通路。当前 CModel 先赋值到 FP32
  `activation_scale.value` 再生成 fixed pair，数学前提成立；正式 ABI 仍需增加显式门禁测试。

### MQR4 Direct producer / scale consumer 组流水控制

- ACCUM 在 64-byte compact-C scratch 的 8 个返回 beat 全部进入 `partial` 寄存器后，立即提交
  group `g+1` 的 Direct 子任务，同时让唯一一套 scale bank 消费 group `g`。下一组地址由独立
  在途 group id 保持，task-ready 与 done-valid 可任意反压；同期 context/scale 失败会取消未接受
  请求并排空已接受 Direct，再发布父任务 DONE，避免子事务遗留到下一条 Matrix 命令。
- 物理 L1 scratch 保持原 ABI 的单个 64-byte landing pad。新 Direct 只在旧值完整读入寄存器后
  才能覆盖；consumer context 与 Direct 内部 producer context 同时存活，不需要移动紧邻 wide 区。
  scale multiplier、FINAL RNE 和 wide accumulator 均未复制。新增面积只有少量在途状态，以及
  Matrix 普通 L1 端口的 32-entry×1-bit response-owner FIFO与指针。Direct compact-A/compact-C
  burst 优先，MQR4 profile/activation 请求使用 panel 计算期间的空闲槽，返回按接受顺序投递。
- focused RTL 在 task/L1 周期性反压下，以 4 scale lane 和 64-cycle 假 Direct 覆盖 4-PE 控制点；
  当前 M24 scale 核下四组 Direct 启动间隔为 92/93/160 cycles，观测到 3 次 scale batch 和 30 个 context L1 请求与
  Direct 在途重叠。第二个 Direct 注入地址错误时，父任务原样返回 status 与 fault address；
  context 读错误路径也会排空已接受 Direct 后再结束。`K=256,N=17` executable RTL 在 4-PE
  阵列与 actual-pop A-cache credit 修复后逐 bit 通过，记录 `direct=4, pe_issue=64, shift=61`；
  dense shift=64 的 state range 也通过。
- CModel tiled ACCUM 使用两级流水公式
  `producer+(groups-1)*max(producer,consumer)+consumer+fixed`，并同步 4-PE Direct 与当前
  scale 核的 12 次 radix-4 迭代、首尾握手、校正与 commit，即每个四 lane batch 16 cycles。
  K=256、3 列从旧 8-PE 串行模型的 115 cycles 更新为 95 cycles；1..4、5..8、9..12、13..16
  列分别为 95/143/191/239 cycles。完整 CModel 44 项回归通过。显式 DMA 周期仍单独计费。
- 下一阶段 4-PE 合同为 K=128、N=16 每组 2,048 MAC；32 MAC/cycle 峰值对应 64 cycles。
  Q31 参数应逐位转换为 `M24=M31>>7, shift'=shift-7`；ACCUM 使用 32×24 和 signed64 wide，
  FINAL 用 1–2 组共享 32×24 分片，禁止 128-bit multiplier。按实测 tile shift delta≤8，
  `38*243840*(2^24-1)*2^8 < 2^55.15`；即使 delta≤15 也低于 `2^62.15`。4 个 radix-4 core
  的 consumer 为 4 batches×16 cycles=64 cycles，可与 64-cycle Direct 匹配。本轮只提交控制，不把该理论值
  当作 datapath/SoC 实测。
- `o_proj` 为 56 tiles×7 groups。组内 4-PE Direct 合计 25,088 cycles；未来 48-cycle
  consumer 的流水每 tile 为 `64+6*64+64=512`，相对串行 `7*(64+64)=896` 理论节省
  384 cycles，56 tiles 共 21,504 cycles。DDR 仍搬运真实 weight/profile，末 tile drain、L1
  仲裁、REDUCE/FINAL 和输出边界也仍存在；需收窄 datapath 后重跑 fresh SoC 才能报告真实
  `o_proj` whole-Linear MAC/cycle。

### MQR4 Q31 有效位实验与宽通路反例

- 对规范化 FP32 scale，现有 Q31 编码可精确写成
  `Q31 = (2^23 + residue23) << 7`。最高有效位可用固定移位加法实现，最低 7 个零不进入
  可变乘法网络；保留 24 个有效尾数 bit 可与现有 Q31/RNE 合同逐 bit 等价。
- 首个候选保持 128-bit 输入和 160-bit Booth 加法器，只把 multiplier register 收缩到
  23-bit residue，并把循环从 16 拍改为 12 拍。948 个定向/随机 RTL case 与 group 流水通过，
  但同一 `xc7a200t-3`、100 MHz OOC 综合由旧核的 1,357 LUT/455 FF、WNS +0.649 ns退化为
  1,883 LUT/450 FF、WNS +0.305 ns。固定最高位的 128-bit 预置移位和宽 mux 抵消了字段收缩，
  因而该结构判负；`d286078` 已恢复旧核，`dd555b8` 只保留为实验历史。
- 32×24 窄 limb 原型通过 1,003 个 signed/unsigned 随机与极值乘法，OOC 为
  **566 LUT/175 FF、WNS +2.340 ns、0 DSP**。它相对旧宽核减少 791 LUT（58.29%），且时序
  裕量增加 1.691 ns，证明面积收益来自收窄被乘数和累加器，而不是继续截短 scale 尾数。
- 正式第二阶段采用 24-bit 有效 scale 精度：ACCUM 用 32×24，wide state 收紧到 signed64；
  FINAL 由两个共享 32×24 limb 组成 64×24。低于 24 bit 会成为新的近似量化，必须先通过
  persistent-logit 与三轮语义门禁；当前 scale 核不是面积主因时，不以降低模型精度换取少量
  multiplier register/迭代拍。

## 2026-09-12：Matrix 最小合同收敛为 W4A8，并缩减为 4 个物理 PE

- 删除同类型 W4A4 Matrix 数据路径及其四条 signed16 K 累加 lane；保留 packed INT4 存储 ABI、W4A8/W6A8 权重读取、INT4 输出重量化以及 Integer Vector 的 INT4 功能。Direct、inline decode、driver、CModel 和编译器现在都拒绝 A/B 同为 INT4，Matrix 的最小乘法合同为 A=INT8、B=packed INT4 的 W4A8。
- 每个物理 PE 继续复用 16 个 4×4 叶乘法器：W4A8/W6A8/同类型 INT8 使用两条 signed32 累加 lane，INT16 使用一条 signed64 lane。W4A8 在 K=4864 时最坏绝对累加值为 4,980,736，signed32 有充分裕量；没有为了节省面积引入会在 K=128 或 K=4864 溢出的 signed16 跨 K 累加。INT16 内部累加虽为 signed64，当前归一化和阵列输出仍为 signed48，该接口上限作为后续设计缺口保留。
- 物理阵列由 8 PE 改为 4 PE；一个 16-lane 逻辑 step 分四个连续物理 phase 执行，每个 PE 保存四组逻辑 context bank，外部 N=16、4×4/2×8/1×16 拓扑和结果格式不变。100 MHz 峰值调整为 W4A8 32、W8A8 16、W16A16 4 MAC/cycle；W6A8 为 16 MAC/cycle。CModel Direct/MQR4 周期模型和编译器制品中的 PE/leaf/峰值元数据同步更新。
- 分段累加器比较了显式四段 16-bit 串接与单条 64-bit carry-chain 加 lane-boundary mask 两种写法。`xc7a200t-3`、100 MHz、单 PE `ACCUM_CONTEXTS=1` OOC：显式 slice 为 758 LUT/227 FF、WNS +0.466 ns；mask 写法为 755 LUT/227 FF、WNS +2.491 ns，因此保留 mask 写法。该 probe 不包含阵列 64-context 的四读口 mux，不能据此宣称 Direct 或全 Matrix 面积线性减半。
- A/B FIFO 只在第四物理 phase 真正消费时发出 pop；A-cache reservation 也只按该实际 pop 释放。Direct 的结果捕获从旧两 phase 对应的 3 级延迟扩展为 5 级，保证 phase3 的 PE product 写回后才采样 16-lane 结果。该修复消除了 W4A8 Direct/MQR4 从逻辑列 8 开始的提前采样误差。
- 定向验证通过：分段加法器 100k 随机向量/模式、PE 400k 随机周期、4-PE 四相位阵列、Direct A-cache credit、完整 Direct array、MQR4 K=256/N=17 和 Matrix wrapper 均通过；CModel 44 项、driver 全量及 compiler Target/Direct 回归通过。MQR4 executable 记录 `direct=4`、`pe_issue=64`，并通过 dense shift=64 边界。

## 2026-09-13：MQR4 定点缩放控制器收窄与 100 MHz 时序闭环

- MQR4 profile 的 Q31 multiplier 保持逐 bit 等价，按 `M31=M24<<7` 只计算 24 个有效位。
  正式 scale 核以一个 32×24 radix-4 乘加通路复用两个 signed64 limb：INT32 partial 为
  12 个 radix-4 周期，signed64 wide 值为两轮 12 周期；任一物理乘法操作数均不超过 32 bit，
  不引入 64×32 或 128-bit multiplier。1,013 个随机、符号与极值用例逐 bit 通过。单 scale
  核 OOC 为 **684 LUT / 322 FF / 0 DSP / WNS +2.207 ns**，相对旧 128-bit 核的
  1,357 LUT / 455 FF / WNS +0.649 ns 减少 49.6% LUT。
- Controller 内部 group common-exponent accumulator 从 signed128 收紧为 signed64，外部
  MQR4 state ABI 仍保留两个 64-bit beat；高 beat 写成符号扩展，FINAL 读回时硬检查。所有
  对齐网络只允许已 profile 证明的最大 15-bit exponent delta，并以 80 bit 检查溢出；REDUCE
  scale 保存 95-bit 精确乘积。最终 RNE 改为三级顺序移位、guard/sticky 和 ties-to-even，避免
  单周期 95-bit 可变移位、舍入与饱和链。
- ACCUM 依次经过 `ACC_PREP → scale → ACC_COMMIT`。这既隔离 zero-point correction、scale
  和 common-exponent add，也修复了并行预取下一 group 时 `ACT_SUM` 曾绕过 `ACC_PREP`、误用
  上一组校正值的状态迁移问题。REDUCE 的异常分支也不再被同拍正常状态跳转覆盖。
- tile shift 在每个 4-column `ACC_COMMIT` 中同步归并；tile maximum 改为 4 列并行对齐、寄存、
  两级 max tree。原来 16 列逐列执行 `TILE_SHIFT` 再逐列执行 `TILE_MAX` 的 32-cycle 扫描缩为
  4 批×2 cycle，即 8 cycles。FINAL 对齐增加一个寄存边界，每 4 列增加 1 cycle；CModel 的
  ACCUM scale batch 更新为 16 cycles，FINAL batch 更新为 31 cycles。
- 同一 `xc7a200t-3`、10 ns 时钟、0.2 ns uncertainty 的 fresh OOC 迭代如下。末版相对初始
  完整控制器减少 **19,274 LUT（44.2%）**，并把 WNS 提升 **11.738 ns**：

| 结构 | LUT | FF | DSP | WNS |
| --- | ---: | ---: | ---: | ---: |
| 初始 128/256-bit Controller | 43,565 | 8,402 | 14 | -11.284 ns |
| signed64/80-bit 收窄 | 24,132 | 7,184 | 14 | -3.801 ns |
| descriptor 边界寄存、窄地址计算 | 24,351 | 7,190 | 10 | -2.799 ns |
| 三级 FINAL RNE | 23,035 | 8,013 | 10 | -2.360 ns |
| zero-point correction 寄存 | 22,851 | 8,139 | 10 | -1.290 ns |
| ACC result commit 寄存 | 22,869 | 8,429 | 10 | -0.731 ns |
| 4-column tile max 流水 | 24,514 | 8,690 | 10 | -0.175 ns |
| FINAL align 寄存 | **24,291** | **8,960** | **10** | **+0.454 ns** |

- RTL 端到端继续通过 `K=256,N=17`、非零 zero-point、16-column 主 tile、1-column 尾 tile、
  `shift=61` 及 dense `shift=64`；Direct 复用计数为 `direct=4, pe_issue=64`。profile 流在无
  背压时 16 cycles 接收 16 entries，坏 entry 会停止并排空在途响应。CModel 全量 **44/44**
  通过。以上是 MQR4 Controller OOC 结果；Matrix 顶层和完整 SoC 的 100 MHz WNS 仍须分别
  综合，DDR 90%、whole-operation PE 95% 与最终 token/s 也仍须用带 DDR timing 的系统计数器
  验收，不能从本次局部结果外推。

## 2026-09-13：MQR4 profile v3 无损 4-byte 编码

- 对 Qwen2.5 v20 实际 profile 验证 `M31[30]=1`、`M31[6:0]=0`、shift 位于
  `32..42`、zero point 位于 `-8..7`。v3 entry 因此只保存 23-bit 尾数、4-bit
  signed zero point 和相对 header base shift 的 4-bit delta；解码恢复
  `M31={1'b1,residue23,7'b0}`。每项由 8 B 缩为 **4 B**，一个 64-bit L1 beat
  同时提供两列参数，数学值、RNE 和饱和合同不变。
- compiler packer、静态图 producer、assembler、driver、CModel、RTL descriptor/controller
  和 CPU 对话 runtime 已同步支持 v3；legacy v2 仍可读。assembler 现在按文档中的
  `profile_entry_bytes` 计算每 tile 偏移，修复了初版仍按 8 B 跨 tile、导致第二个 ACCUM
  `BAD_DESC` 的 ABI 错配。
- compact profile 单元测试覆盖普通 shift 和 dense-shift fixture；CModel legacy/v3 输出
  逐 bit 一致，完整 CModel **44/44**、driver 全量及 24 项 compiler focused 回归通过。
  `linear.q25m4s1` 独立包执行 15 条命令、2,640 cycle，与标量 golden 逐 bit 一致；RTL
  profile stream 用 8 个 beat 解码 16 项并通过坏 entry 排空测试。
- 按 v20 首 token 的 32,696,832 B profile 流量计算，v3 减少 15,436,288 B，8 B/cycle
  理想下界减少 1,929,536 cycle。基于旧 43,356,387-cycle MQR4 实测的乐观 roofline 为
  41,496,803 cycle，即 **2.410 token/s**；它仍低于 2.7 token/s，且不是 compact-v3
  完整首 token 实测，后续必须继续消除激活、首 tile、reduce/final/bias epilogue 的串行区间。
- 交互 runtime 的全局 PE slot 分母同步从旧 8-PE 改为当前 **4-PE** 物理容量，避免把
  利用率错误减半。该修正只改变观测，不改变功能或周期。

## 2026-09-13：Matrix 顶层时序瓶颈迁移

- compact-v3 与首级 Direct validation register 合入后的 fresh Matrix OOC 为
  **76,889 LUT / 60,162 FF / 5 BRAM36 / 42 DSP，WNS -2.384 ns**。相对同设置基线
  76,517 LUT / 60,148 FF / 5 BRAM36 / 42 DSP、WNS -4.281 ns，WNS 改善 1.897 ns；
  但 60k LUT 和 100 MHz 两项门禁均未通过。
- 新最差路径是 `active_path_q` 到 Direct 的 `incoming_direct_valid_q`，其中 AWQ profile
  范围检查被综合成两级 DSP。范围校验继续拆到独立验证拍，并将 64/128/192 B stride
  改写成移位加法；Direct 全量及反压回归通过。fresh OOC 为
  **75,868 LUT / 60,189 FF / 5 BRAM36 / 40 DSP，WNS -2.162 ns**：相对上一个候选减少
  1,021 LUT、2 DSP，WNS 再改善 0.222 ns。最差路径已经迁移到 MQR4 Controller 的
  descriptor/profile 长度计算到状态跳转，包含两级 DSP 和 11 级 CARRY4；后续需将长度
  计算结果寄存后再校验，不能继续在状态跳转拍组合计算。Matrix 顶层仍未通过 60k LUT 与
  100 MHz 门禁。

## 2026-09-13：CModel MQR4 阵列广播建模与事件快进

- MQR4 staged ACCUM 的功能模型改为 `group → inner-K → output-lane` 遍历。在一个
  `<=16` 列 tile 内，每个激活码只取一次并广播到所有输出 lane，每个 packed W4 byte
  只读取一次；各输出列的 group 累加顺序、compact-v3 profile 解码、宽定点对齐和最终
  RNE 均保持不变。总线 trace 仍按物理源字节记录，避免旧标量列循环把同一个广播激活
  重复追踪最多 16 次。
- 通用 `npu_model_run` 和 driver backend 的等待循环使用既有的事件边界快进，跳过 DMA
  等任务的无状态倒计时周期。补齐了失败依赖也是立即调度事件的条件，防止快进越过生产者
  失败后 waiter 转入 `DEPENDENCY_FAILED` 的周期。CModel 完整 **44/44** 回归通过。
- 对同一个 v20 compact-v3 包、同一“你好”输入和同一 sampling 参数，首 token 仍为
  `108386`（“你好”），模型周期仍为 **961,215,843**，DDR/MQR4 字节与 PE slot 计数不变；
  本机 wall time 从 **239.10 s** 降为 **117.995 s**，加速 **2.03×**。日志为
  `.work/logs/qwen25_cmodel_mqr4_v3_fast_nihao_first_token_20260913.log`。这是仿真主机执行
  加速，不改变 100 MHz 硬件 token/s；当前单进程仍约占一个 CPU 核，下一步要减少命令
  解释次数并为 prefill 建立按层批处理/权重复用，不能靠主机线程数代替硬件并行。

## 2026-09-13：Matrix 顶层 MQR4 profile 地址时序闭环

- MQR4 profile 长度校验不再执行 64-bit `group_count*tile_cols*entry_bytes`；描述符通过
  `CHECK` 后只保留 11-bit entry count，并用左移生成 4/8-byte profile 长度。中间 OOC
  从 **75,868 LUT / 60,189 FF / 40 DSP、WNS -2.162 ns** 改善到
  **75,549 LUT / 60,260 FF / 38 DSP、WNS -0.283 ns**，原 descriptor 到状态寄存器的
  两级 DSP 长路径被消除。
- profile 流地址进一步改为寄存的 group base 加 request beat offset；每完成一个 group，
  base 按 `beats_per_group*8` 递增。这样 L1 请求端不再每拍计算
  `(group*beats_per_group+request)*8`，移除了 tile-cols 到 L1 地址的可变乘法和六级
  CARRY4 链。compact/legacy beat 数仍由 profile header 决定，存储 ABI 和数值合同不变。
- compact profile 流和完整 MQR4 `K=256,N=17` 回归通过，后者保持
  `direct=4, pe_issue=64, shift=61`，dense `shift=64` 边界也通过。同一
  `xc7a200t-3`、10 ns 时钟、0.2 ns uncertainty 的 fresh Matrix OOC 最终为
  **76,817 LUT / 60,299 FF / 5 BRAM36 / 38 DSP，WNS +0.355 ns**，setup 端点全部通过。
  当前变化完成了 Matrix 顶层 100 MHz 局部时序门禁，但 LUT 仍高于 60k；下一步须从
  MQR4 scale/final 和仍独立存在的 scalar path 回收面积，并用完整 SoC 实现复核 WNS。

## 2026-09-13：MQR4 精确缩放器字节流水

- MQR4 继续保持 `M31=M24<<7` 的逐 bit 精确合同，但每 lane 不再用 12 个 radix-4 周期
  消费 24-bit 有效乘数。新数据通路复用一个 `32x8` 乘法器，按三个 byte cycle 形成一个
  32-bit limb 的乘积；signed 64-bit 输入顺序处理低、高 limb，并在寄存的 combine/sign
  阶段合并。物理乘法器任一操作数不超过 32 bit，也没有恢复已删除的 128-bit 乘法路径。
- 1013 组随机与边界向量逐 bit 通过；narrow/wide 的 scale core 等待周期由 `13/25` 缩短为
  **`6/9`**。CModel MQR4 周期合同同步为 ACCUM scale 9 cycle、wide scale 10 cycle、FINAL
  scale 15 cycle，完整 CModel **44/44** 通过；RTL compact-profile 与完整
  `K=256,N=17` 回归继续通过，Direct 复用计数保持 `direct=4, pe_issue=64`。
- 独立 scale OOC 从 **684 LUT / 322 FF / 0 DSP、WNS +2.207 ns** 变为
  **643 LUT / 448 FF / 2 DSP、WNS +0.967 ns**。同一 `xc7a200t-3`、10 ns 时钟、
  0.2 ns uncertainty 的 fresh Matrix OOC 从上一里程碑的
  **76,817 LUT / 60,299 FF / 5 BRAM36 / 38 DSP** 改为
  **76,406 LUT / 60,795 FF / 5 BRAM36 / 46 DSP**，WNS 仍为 **+0.355 ns**；即整体减少
  411 LUT，增加 496 FF 和 8 DSP。当前最差 setup 路径位于既有 Direct requant 的
  `product_q` 到 `rounded_q` 37 级 carry 链，新 MQR4 scale 不再构成 100 MHz 瓶颈。
- 本改动缩短了 MQR4 的 scale/final 串行阶段，但未改变 DDR 字节量。端到端 token 周期必须
  与权重/profile 连续 DMA、Dynamic A8/首 tile 并行和 tile epilogue 流水一并实测，不能把
  scale core 的局部周期比直接当作 token/s 提升。

## 2026-09-13：MQR4 权重/profile 连续 tile payload

- 编译器侧的每个 MQR4 tile 改为在 DDR 中按“全部 W4 weight panel，紧邻 compact-v3
  profile”排布。两个 ping-pong L1 窗口也采用同一邻接布局，因此一次连续 `DMA_COPY_1D`
  即可搬入一个 tile 的计算数据，去掉每个 tile 单独的小 profile DMA 命令和重复的 AXI
  启动/首响应延迟。各 tile 起点继续按 64 B 对齐，保证下一个 weight panel 可直接形成对齐
  burst；W4 code、zero point、profile entry 和 Matrix descriptor 数值合同均未改变。
- 同一 v20 package、“你好”、30-token ChatML 上下文、固定 sampling 参数的完整首 token
  回归仍输出 token **108386**（“你好”）。对齐版本日志为
  `.work/logs/qwen25_cmodel_mqr4_scale_tile_payload_aligned_nihao_first_token_20260913.log`。
  与连续 DMA 和精确 scale 尚未加入时的共同基线相比，program cycles 从
  **961,215,843** 降为 **910,869,629**，减少 50,346,214（**5.24%**）；DMA active 从
  **828,508,614** 降为 **816,063,594**，减少 12,445,020。其余主要字节计数保持一致：
  DDR read 5,879,029,120 B、weight 5,435,465,728 B、profile 376,819,712 B，说明收益来自
  消除短事务开销而非少算或漏搬数据。
- 以总 DDR read bytes 除以 DMA active cycles，当前完整 prefill 的有效读吞吐为
  **7.204 B/cycle**，相当于 64-bit 数据通路的 **90.05%**。该指标已经达到本阶段 90%
  DDR 带宽利用率门槛；Matrix 的计算期 slot 利用率为 **100%**，但把 DMA 等待计入后的
  global slot utilization 仅 **37.30%**。下一步应重叠 Dynamic A8 与首 tile DMA，并流水
  FINAL、bias DMA、widen 和 Complex epilogue，以提高全操作利用率，而不是继续增加 PE。

## 2026-09-13：Dynamic A8/首 tile 与 FINAL/bias 跨引擎重叠

- source DMA 完成后，编译器现在同时向 Complex 提交 `DYNAMIC_A8`、向 DMA 提交首个连续
  weight/profile payload；二者只读写各自的 L1 区域。每个输出 tile 也同时向 Matrix 提交
  `FINAL`、向 DMA 提交 FP32 bias。任务通过不同 engine slot 并发，CPU 只在整个 batch 完成
  后查询结果，不再在每条指令之间轮询。ACCUM 与下一 tile DMA 的既有 ping-pong 重叠保持不变。
- 普通调度器执行的 MQR4 FINAL 与此前专用 functional 快捷路径逐 bit 一致。“你好”两 token
  回归输出 **108386/6313**（“你好！”），没有发生 descriptor、L1 或事件依赖错误。日志为
  `.work/logs/qwen25_cmodel_mqr4_overlap_nihao_two_token_20260913.log`；单 token 对照日志为
  `.work/logs/qwen25_cmodel_mqr4_overlap_nihao_first_token_20260913.log`。
- 30-token prefill 的 program cycles 从连续 DMA 版本的 **910,869,629** 降为
  **882,149,909**，减少 28,719,720（**3.15%**）。两 token 总周期为 922,597,124，因此由
  同一进程差分得到 position-30 的真实 decode 增量为 **40,447,215 cycle**，100 MHz 下为
  **2.472 token/s**。它仍未达到 2.7 token/s；该 decode 的 DDR read 为 267,184,640 B、DMA
  active 为 37,247,980 cycle，有效读吞吐 **7.173 B/cycle（89.66%）**。下一步需把无 bias
  Linear 的零向量留在 L1，并将 FINAL、widen、Complex epilogue 跨 tile 双缓冲流水，目标是
  把约 3.20M 非 DMA 尾部周期隐藏到 DDR 搬运后面。
- 修正了性能账本：非 DMA 的 Matrix/Complex pending task 不再被误计成 L1-to-L1 字节；连续
  weight/profile DMA 使用独立类别，同时保留总 DDR 字节及 weight/profile 子项。该修正不改变
  功能和模型周期，只避免利用率分析把计算进度误当成内存流量。

## 2026-09-13：MQR4 tile epilogue 双缓冲与零 bias 驻留

- MQR4 descriptor 的 INT16 FINAL 输出按 tile 奇偶写入两套 L1 buffer。编译器由此把相邻 tile
  排成 `widen(i) || FINAL(i+1)`、`FP32_MAC(i) || bias/zero(i+1)` 两个跨引擎 batch；Matrix、
  DMA、Complex 的任务结果在 batch 边界统一查询。当前流水不会让下一 tile 覆盖尚未 widen
  或尚未读出的前一 tile，尾 tile 仍按实际列数执行。
- 对没有 bias 的 `o_proj`、三个 MLP projection 和 LM-head，不再从 DDR 的零初始化区域逐 tile
  搬运。64 B FP32 zero vector 与 ones vector 一次装入 L1 常驻区，后续只做 L1-to-L1 初始化；
  Q/K/V 的真实 FP16 bias 仍在 package 构建时转换为 FP32 并按 tile 从 DDR 读取，数值顺序仍为
  Matrix 动态 INT16 输出乘 scale 后加 bias。
- “你好”两 token 回归继续输出 **108386/6313**（“你好！”）。单 token 和两 token 日志分别为
  `.work/logs/qwen25_cmodel_mqr4_epilogue_pipeline_nihao_first_token_20260913.log` 与
  `.work/logs/qwen25_cmodel_mqr4_epilogue_pipeline_nihao_two_token_20260913.log`。相减得到真实
  decode 为 **40,269,413 cycle，即 2.483 token/s**；比上一版 40,447,215 cycle 减少
  177,802。DDR read 从 267,184,640 降为 **265,470,976 B/token**，减少 1,713,664 B；DMA
  active 从 37,247,980 降为 **36,926,668 cycle**。
- 该里程碑释放了 DDR 余量，但 program cycles 仍比 DMA active 多 3,342,745。剩余缺口主要是
  每个 Linear 最后一个 ACCUM tile、REDUCE/FINAL 尾部与下一个 Linear 首 DMA 之间的串行空档；
  后续必须把 Q/K/V、gate/up 等共享输入的 Linear 组成一个带事件依赖的命令流，并把下一
  Linear 的首 payload 提前放入空闲 ping-pong bank，单纯继续缩短当前 tile epilogue 已无法达到
  2.7 token/s。

## 2026-09-13：DDR 四事务有序读窗口

- AXI MIF 的单个 lookahead 槽扩展为 **4 个有序读 burst**。四项地址和长度保存在小型环形
  寄存器中，所有 AR 继续使用 ID 0，因此 R 通道保持严格的发出顺序；当前 burst 返回期间可连续
  发出后续 AR，窗口释放后可滚动补入新读事务。MIF arbiter 同步允许 DMA 一次占用四个读 burst，
  并把 response credit 扩为 11 bit，覆盖最坏的 `4×256=1024` 个返回 beat。写事务和其他 MIF
  client 仍只在有序读流完全排空后切换所有权，避免响应归属歧义。
- CModel DDR timing 合同按 `min(descriptor_outstanding, mif_outstanding, 4)` 计算读请求窗口；
  1 KiB 微基准中，16-beat burst 从 **155 cycle** 降至 **143 cycle**，跨 4 KiB 边界形成的
  3 个 burst 从 **143 cycle** 降至 **137 cycle**。CModel 完整 **44/44**、MIF arbiter、
  四事务/滚动第五事务和 memory smoke 均通过；后者报告 `ar=5, ordered_r=12, write=1`。
- 同一 v20 package、“你好”和固定 sampling 参数继续输出 token **108386/6313**（“你好！”）。
  日志为 `.work/logs/qwen25_cmodel_mif_window4_nihao_first_token_20260913.log` 与
  `.work/logs/qwen25_cmodel_mif_window4_nihao_two_token_20260913.log`。首 token program cycles
  为 **859,507,253**；两 token总周期为 **898,897,996**，差分 decode 为
  **39,390,743 cycle，即 2.539 token/s**。相对前一版 40,269,413 cycle 减少 878,670
  （2.18%）。decode DDR read 保持 265,470,976 B，DMA active 从 36,926,668 降到
  **36,040,146 cycle**，有效 64-bit DDR 吞吐达到 **7.366 B/cycle（92.07%）**，超过 90%
  门槛。计算期 PE slot 利用率仍为 100%，含 DMA 的全 token 利用率为 39.19%。
- `xc7a200t-3`、10 ns、0.2 ns uncertainty 的 fresh OOC 中，MIF master 从
  **362 LUT / 427 FF / WNS +2.531 ns** 变为 **478 LUT / 573 FF / WNS +2.105 ns**；MIF
  arbiter 从 **218 LUT / 14 FF / WNS +5.730 ns** 变为 **204 LUT / 17 FF /
  WNS +5.751 ns**。两者合计增加 102 LUT、149 FF，100 MHz 均保持正时序。该结果仍不是
  完整 SoC 实现时序；同时当前写通道仍与读窗口互斥，真正的 AXI 读写全双工需要拆分响应归属和
  DMA 读写上下文，不能由本次读窗口结果替代。

## 2026-09-13：MQR4 Matrix/DMA/Complex epilogue 波前

- tile epilogue 从两个逐 tile 屏障改为三引擎滚动波前。完成首 tile 的 FINAL/bias 和
  widen/下一 FINAL 启动后，每批同时运行 `FP32_MAC(i)`、DMA `bias(i+1)`、DMA
  `widen(i+1)` 和 Matrix `FINAL(i+2)`；同引擎的两条 DMA 由 scheduler 队列串行，Matrix
  与 Complex 同时推进。INT16、widened INT32 和 FP32 output 都保留奇偶双缓冲，跨两 tile
  的 Matrix 写入不会覆盖当前 Complex 的输入或 CPU 即将读取的 FP32 结果。
- 同一 v20 package、“你好”和固定 sampling 参数仍输出 token **108386/6313**（“你好！”）。
  单 token与两 token日志分别为
  `.work/logs/qwen25_cmodel_epilogue_wave_nihao_first_token_20260913.log`、
  `.work/logs/qwen25_cmodel_epilogue_wave_nihao_two_token_20260913.log`。首 token program cycles
  从 859,507,253 降至 **844,127,933**；差分 decode 从 39,390,743 降至
  **38,641,343 cycle，即 2.588 token/s**，减少 749,400 cycle（1.90%）。DDR 字节和 DMA
  active 保持不变，证明收益来自消除跨引擎屏障，不是少搬数据或删减计算。
- decode 的 program-minus-DMA 从约 3.35M 收窄为 **2,601,197 cycle**，全 token PE slot
  利用率由 39.19% 提高到 **39.95%**，计算期仍为 100%。距离 2.7 token/s 的
  37,037,037-cycle 门槛仍差 1,604,306 cycle；后续要继续重叠相邻 Linear 的首 payload，
  并提高 MQR4 FINAL 的列吞吐，不能把本次 2.588 token/s 作为目标完成。

## 2026-09-13：DDR 八事务有序读窗口

- AXI MIF 的有序读请求环由 4 项扩为 **8 项**，仍统一使用 AXI ID 0 保持返回顺序；DMA
  owner 可在前一 burst 返回期间继续填充窗口。MIF arbiter 的在途 burst credit 与响应 beat
  计数同步参数化，覆盖最坏 `8×256=2048` 个返回 beat。写通道仍在整个读窗口排空后取得
  所有权，本次没有宣称已实现 AXI 读写全双工。
- 定向 RTL 回归验证了首个 R beat 到来前发满 8 个 AR、完成首 burst 后滚动补入第 9 个 AR，
  共 16 个 beat 严格有序返回；arbiter 保持 client owner 到全部响应完成。`memory-test` 通过，
  CModel 完整 **44/44** 回归通过。1 KiB、16-beat 微基准由 143 cycle 降为 **137 cycle**，
  与 64-beat burst 达到相同下界。
- 同一 v20 compact-v3 package、“你好”和固定 sampling 参数继续输出 token
  **108386/6313**（“你好！”）。对应日志为
  `.work/logs/qwen25_cmodel_mif_window8_projection_nihao_first_token_20260913.log` 与
  `.work/logs/qwen25_cmodel_mif_window8_projection_nihao_two_token_20260913.log`。差分 decode
  从 38,641,343 降为 **38,011,623 cycle**，即 100 MHz 下 **2.6308 token/s**；减少
  629,720 cycle（1.63%）。DDR read 仍为 265,470,976 B，DMA active 降为
  **35,405,070 cycle**，有效带宽达到 **7.498 B/cycle（93.73%）**。Matrix 计算期 PE slot
  利用率保持 100%，含 DMA 的 decode 全局 slot 利用率约 **40.61%**。
- `xc7a200t-3`、10 ns、0.2 ns uncertainty 的 fresh OOC 中，MIF master 从 4 项窗口的
  478 LUT / 573 FF 增为 **597 LUT / 774 FF**，WNS 保持 **+2.105 ns**；arbiter 从
  204 LUT / 17 FF 增为 **211 LUT / 19 FF**，WNS 保持 **+5.751 ns**。代价合计为
  126 LUT、203 FF，100 MHz setup 仍全部通过。当前距离 2.7 token/s 的 37,037,037-cycle
  门槛还差 **974,586 cycle**，下一阶段继续消除 Matrix FINAL/Complex epilogue 与相邻
  Linear 首 payload 之间的串行尾部，不能用增加 PE 替代访存和流水优化。

## 2026-09-13：MQR4 descriptor v3 紧凑宽状态与 2.7 token/s 阶段闭环

- MQR4 的 common-exponent 累加器在真实 Qwen2.5 profile 下已经严格收敛到 signed 64 bit，
  descriptor v2 却仍为每个输出列保存 low64 和冗余的符号扩展 high64。新增 descriptor v3
  将外置宽状态改成每列一个 64-bit beat；v2 的 16 B/列布局和高位符号扩展检查继续保留，
  driver、assembler、CModel 与 RTL 均可解码旧制品。v3 遇到超出 signed 64-bit 的结果会拒绝
  写入，不能静默截断。
- 编译器的正式 MQR4 图、SoC package 和 native chat runtime 统一发出 v3 descriptor，并将
  resident/spill wide 区域从 16 B/列缩为 8 B/列。该修改保持 W4 code/zero point、24-bit
  multiplier、公共指数宽累加和末端一次 RNE 的数值合同不变。
- RTL `K=256,N=17` 定向对照中，16 列 ACCUM 从 701 降至 **653 cycle**，FINAL 从 208
  降至 **160 cycle**，均为每列 3 cycle；REDUCE 保持不变。dense shift=64、Direct 复用和
  compact-wide 结果均与 golden 一致。driver、CModel **44/44** 和 19 项相关 compiler/SoC
  package 回归通过。
- 同一 v20 package、“你好”和固定采样参数仍输出 token **108386/6313**（“你好！”）。日志为
  `.work/logs/qwen25_cmodel_mqr4_desc_v3_compactwide_cycle_first_20260913.log` 与
  `.work/logs/qwen25_cmodel_mqr4_desc_v3_compactwide_cycle_two_20260913.log`。相邻 token 差分
  从 38,011,623 降至 **36,633,543 cycle**，减少 1,378,080 cycle（3.63%），100 MHz 下为
  **2.7297 token/s**，越过 2.7 token/s 的短稳态 decode 阶段门槛。
- decode DDR read 保持 **265,470,976 B**，DMA active 保持 **35,405,070 cycle**；按总程序
  周期折算为 7.247 B/cycle，即 64-bit DDR 峰值的 **90.58%**。计算窗口内 PE slot 利用率
  保持 **100%**，计入 DDR 等待后的全 token slot 利用率从约 40.61% 提高至 **42.14%**。
  这说明当前木桶仍是权重/profile DMA；不能把局部 100% 当作全程 95% 已完成。
- `xc7a200t-3`、10 ns、0.2 ns uncertainty 的 fresh Matrix 顶层 OOC 为 **75,828 LUT、
  60,797 FF、5 RAMB36、46 DSP，WNS +0.355 ns**。相对上一基线 76,406 LUT 减少 578 LUT，
  100 MHz 时序保持通过；Matrix 仍高于 60k LUT 面积目标。
- 本结果完成的是完整模型相邻 token 的 CModel 周期和文字正确性检查。1024-token 三轮中文
  对话、高精度量化的长期语义稳定性、Complex 计算窗口 95% 以及启用 DDR timing 的 SoC
  2.1 token/s 仍须分别验收，不能由两 token 差分外推为最终完成。

## 2026-09-13：MQR4 v3 编译器到 SoC 的数值闭环

- 带 DDR timing 的 SoC 测试首次实际执行 compact-wide MQR4 v3 描述符并与 CPU golden
  逐字节比较。联调修复了三处此前被模块级测试掩盖的 ABI 偏差：assembler 只为 v2 写入
  phase/state/summary 字段、scheduler 只接纳外置 v2 描述符，以及 SoC package 仍按 v2 的
  8 B profile entry 和 16 B/列宽状态分配工作区。v2/v3 继续并存，旧包不受影响。
- compact-v3 profile 明确采用“每个 group 独立组成 64-bit L1 数据流”的布局。每个 beat
  放两列 4 B entry；当 tile 列数为奇数时，在该 group 末尾补 4 B，再从下一 beat 开始下一
  group。该规则修复了 `N=17` 尾 tile 中 group 1 被误当作 group 0 高半拍读取的问题；填充不
  改变 W4 code、zero point、multiplier 或 shift。
- DDR 时序实测日志为
  `.work/logs/qwen25_soc_mqr4_v3_ddr_timing_20260913.log`。测试执行 15 条命令、5 条 Matrix、
  1 条 Complex 和 9 条 DMA，17 个 INT16 输出全部匹配，软件测得 6,075 cycle，整机从复位
  到结束为 22,261 cycle。DDR 模型参数为 8 bank、8 KiB row、`tRCD/tCL/tRP=6`、`tCCD=1`。
- 本小型 Linear 的计数器为 7,232 B DDR read、80 B DDR write、1,414 DMA active cycle、
  2,388 Matrix active cycle，`dma_matrix_overlap_cycles=0`。因此它证明数值和指令 ABI 已闭环，
  同时明确说明当前 SoC 程序尚未形成 DMA/Matrix 波前；不能据此宣称 90% DDR 或 95% PE/Complex
  的完整模型目标完成。后续完整 token 必须把 overlap 和各引擎 available-slot 作为正式门禁。
- 回归包括 compiler 19 项 focused 测试、driver 全部测试、CModel 44/44、RTL MQR4 descriptor/
  profile/execute，以及外置 descriptor scheduler 集成测试；均通过。

## 2026-09-13：紧凑外置描述符的事件代际与完整静态图贯通

- cmd128 的 opcode 48（MQR4）和 opcode 50（Dynamic A8）虽然把 80-bit payload 解释为外置
  descriptor 指针，事件字段仍属于紧凑指令 ABI，只携带 8-bit event ID。CModel 过去用
  `inline_format` 同时表示“紧凑事件”和“内联 payload”；解析外置指针时清除此标志，导致
  `EVENT_REARM` 后的指令继续等待 generation 0。现在 `compact_format` 独立记录 cmd128 来源，
  提交时按 event table 的当前 generation 解析 wait/signal；legacy 256 B descriptor 仍保留
  显式 generation，不受影响。
- Dynamic A8 assembler 同步把 opcode 50 的 cmd128 header dtype 固定为 INT32，真实 source
  dtype 只保存在 descriptor `numeric_cfg`。这与 opcode 48 共用同一外置指针门禁，避免把
  INT8 source dtype 错当成指针 ABI。完整静态运行目标也改为从 manifest 读取 weight artifact，
  不再硬编码旧目录名；从 MQR3 恢复的 scale 先收敛到实际 FP32 存储精度，再生成 compact-v3
  multiplier/shift。
- 修复前完整 24 层图在第 16 条 Dynamic A8 或 event rearm 后的第 528 条 MQR4 以
  `BAD_DESC` 退出。修复后 333,290 条命令全部退休，24 个 layer checkpoint 连续通过，CModel
  44/44 与 31 项 compiler focused 回归通过。诊断日志为
  `.work/logs/qwen25_static_full_mqr4v3_compact_event_fix_20260913.log`。
- 该结构图输入 token 151644 时输出 token **258**，与已知高精度参考 token **49653** 不符；
  总周期为 38,831,387（2.575 token/s），DDR 读估算占 88.35%，Matrix/Complex overlap 为 0。
  因此本结果只关闭 cmd128 ABI 和完整指令流阻塞，manifest 继续保持
  `whole_token_executable=false`、`structural_compile_only=true`。最新高精度量化图的数值接入、
  2.7 token/s 和完整对话仍未通过，不能以“完整执行”代替正确性验收。
## 2026-09-13：修复 MQR4 全硬件图丢失 embedding 重量化桥

24 层 MQR4 静态图在替换旧 MQR3 Linear 时，`_namespace_layer_document()` 将
`full.embedding.requant.*` 错误放入 `full.layer0.composition.*` 命名空间，随后被
“删除旧 composition Linear”过滤器一并删除。第 0 层 RMSNorm 因而读取未初始化的 INT16
缓冲，导致此前 position-0 输出 token 为 `258`、第 0 层即出现大面积饱和。现在 layer 0 的
四条 embedding INT8→INT16 重量化指令保留为独立前缀；layer 1～23 仍直接读取上一层 residual，
不重复插入该桥。单元测试同时锁定四条操作的存在和它们位于首个 RMSNorm 之前。

修复后 16 项 static-full/MQR4 link 测试通过。重新生成 333,294 条命令并运行完整 24 层 CModel：
输出 token 从 `258` 改善为 `51080`；layer-0 q_proj 与旧 MQR3 packed 输出的 cosine 恢复到
`0.979100`，k_proj 为 `0.999460`，且两者均无 INT16 饱和。完整运行仍为 fail-closed：参考
MQR3 token 是 `49653`，v_proj cosine 为 `-0.094932`，随后 attention context 和 SwiGLU 继续
放大误差。当前静态图仍将 MQR4 动态输出重新量化到旧静态 scale，并使用旧的定点 nonlinear
子图；下一步要把 v20 的动态 Linear 输出与 FP32 Complex block 数值合同接入静态图，而不是
把 `51080` 作为正确结果。诊断日志为
`.work/logs/qwen25_static_full_mqr4v3_embeddingfix_20260913.log`。

## 2026-09-13：静态 MQR4 FINAL/Complex 双缓冲波前

此前 native v20 runtime 已经使用奇偶 tile epilogue buffer，但 24 层静态指令图仍把每个
tile 排成 `FINAL -> widen DMA -> bias DMA -> FP32_MAC -> FP32_REQUANTIZE` 的单缓冲链，
导致 Matrix/Complex overlap 始终为 0。静态 MQR4 lowering 现在允许 FINAL 输出选择奇偶
L1 buffer，并为 widened INT32 与 FP32 输出各增加一套 64 B buffer。事件依赖分别锁定三个
最后读者：下一次同 bank FINAL 等待旧结果 widen，下一次 widen 等待旧 FP32_MAC，下一次
bias preload 等待旧 FP32_REQUANTIZE。除此之外相邻 FINAL、DMA 和 Complex 可以同时执行，
没有依赖 CPU 屏障。

34 项 MQR4/static-full 编译器测试通过；完整 24 层制品包含 **332,502** 条命令，命令 SHA-256
为 `1e5830fa07ea911e53e341601621fa17ca59cf6b9bc0d93fd157c31edacbedaa`。同一输入 token
`151644` 的输出仍为 `51080`，证明调度改写没有进一步改变数值。总周期从 **38,831,647**
降为 **37,222,519**，减少 **1,609,128（4.14%）**，100 MHz 结构性能从 2.575 提升为
**2.6865 token/s**。`matrix_complex_overlap` 从 0 增至 **486,696 cycle**，
`dma_compute_overlap` 从 15,580,804 增至 **16,701,652 cycle**。

DDR read 保持 260,993,216 B，DMA active 保持 35,254,414 cycle；DMA 活跃窗口内有效吞吐为
**7.403 B/cycle（92.54%）**，而按整 token 墙钟为 **7.012 B/cycle（87.65%）**。所以本结果
通过了 DMA 活跃窗口 90% 门槛，但尚未通过整程序 90% 门槛；2.7 token/s 仍差约 185,482
cycle。Complex 的 486,696 overlap 占其 841,667 active cycle 的 57.83%，也不能宣称
Complex 计算窗口利用率达到 95%。更关键的是，输出 `51080` 仍与高精度参考不符，manifest
继续保持 fail-closed。性能日志为
`.work/logs/qwen25_static_full_mqr4v3_wave2_run_20260913.log`，生成日志为
`.work/logs/qwen25_static_full_mqr4v3_wave2_regenerate_20260913.log`。

## 2026-09-13：无 bias MQR4 尾处理的按层零向量驻留

Qwen2.5 的 `o_proj/gate_proj/up_proj/down_proj` 没有 bias。旧静态图仍令每个 16 列 tile 的
FP32 epilogue 从 DDR 直接读取 64 B 零值，形成大量短事务。编译器现在为零向量保留独立的
64 B L1 区间；每层在 `o_proj` 首次装入一次，后续 `gate/up/down` 直接复用。Q/K/V 可以并发
发射，因此它们共同使用的 FP32 ones 仍按 Linear 装入并携带 ready 依赖，避免未初始化读取。

36 项 MQR4/static-full focused 测试通过。完整 24 层图由 332,502 条命令变为 **332,550** 条；
命令数略增来自显式零向量 ready，但用一次装入替代了每 tile 的 DDR 源操作。同一输入 token
`151644` 的输出保持 `51080`，总周期由 37,222,519 降为 **37,220,503**，100 MHz 性能由
2.686546 增至 **2.686691 token/s**。DDR read 由 260,993,216 B 降为 **259,888,832 B**，
事务由 172,562 降为 **155,851**，DMA active 由 35,254,414 降为 **35,047,966 cycle**。

DMA/计算 overlap 同时由 16,701,652 降为 16,495,540 cycle，几乎抵消搬运收益；这说明下一步
应给常量预取建立跨 projection 的共享 ready 事件并恢复与 Matrix 的重叠。把 ones/zero 仅凭
相同 L1 地址提升为整图驻留的候选虽然达到 37,215,166 cycle，却在第 0 层即改变全部 896 个
输出并把 token 变为 `129`，已判负；跨并发分支的常驻数据必须有显式依赖，不能依赖命令文本
顺序。正确候选日志为
`.work/logs/qwen25_static_full_mqr4v3_wave_layer_constants_run_20260913.log`。静态非线性边界尚未
同步 v20，输出 `51080` 仍不等于高精度参考，manifest 继续保持 fail-closed。

## 2026-09-13：无 bias Matrix 尾处理改为隐式零目的缩放

新增紧凑 opcode 51 `COMPLEX_FP32_MUL_SCALE`。该操作复用现有两 lane FP32 MAC stream，执行
`dst=fp32(src0)×feature_scale×row_scale`，在流水入口把目的加数固定为零，不读取旧目的。
编译器对无 bias 的 `o_proj/gate_proj/up_proj/down_proj` 直接选择该操作，并删除零向量的
L1 scratch、DDR artifact、预装命令和 ready 事件；有 bias 的 Q/K/V 仍使用普通 FP32 MAC。
RTL、CModel、assembler、driver 和 static-full lowering 使用同一 0x92 内部 opcode与严格
扩展标志合同。CModel 数值测试先向目的写入垃圾数据，再验证结果完全覆盖；Complex RTL、inline
scheduler、driver、CModel 44 项以及 22 项编译器 focused 回归均通过。

完整 24 层结构图命令由 **332,550** 降到 **281,550（-51,000）**。输入 token `151644` 的
输出仍为 `51080`，证明调度改写没有引入新的数值差异；总周期由 37,220,503 降到
**37,144,159（-76,344，-0.205%）**，100 MHz 结构性能由 2.68669 增至
**2.69221 token/s**。DDR read 为 259,887,296 B，DMA active 为 34,597,774 cycle；DMA
活跃窗口有效带宽为 **7.512 B/cycle（93.90%）**，按完整程序周期为
**6.997 B/cycle（87.46%）**。大量被删除的命令原本与 DMA 重叠，因此命令数下降没有按比例
转化为墙钟收益；达到 2.7 token/s 尚差 107,122 cycle，整程序 DDR 90% 尚差约 1.049M cycle。
日志为 `.work/logs/qwen25_static_full_fp32_mul_scale_run_20260913.log`。该静态图仍未接入 v20
完整非线性数值合同，继续保持 fail-closed，不能以本次结构性能代替对话正确性验收。

## 2026-09-13：稠密 Event 池批量换代越过 2.7 token/s 结构门槛

静态完整模型过去在每个可复用事件池尾部为每个 Event 生成一条 `EVENT_REARM`。上一版
281,550 条命令中有 127,816 条属于该类控制操作，形成 604 个连续池；这些指令不搬运模型
数据，却占用 Program Sequencer、CFE、TaskScheduler 和完成队列周期。新增紧凑 opcode 52
`EVENT_REARM_RANGE`：`signal_event` 保存闭区间末 ID，硬件从 Event 0 开始通过同步 Event
Table 读口连续检查终态和活动等待者，再经一级 7-bit 响应流水用公共写口逐项增加 generation，
稳定状态下一周期处理一个 Event。该窄流水同时切断了 Event Table 写前递可能形成的组合环。
Program Sequencer 把整条 range 指令作为屏障，后继生产者不能观察只换代一部分的事件池。

编译器的静态池分配本来就是从 0 开始稠密编号，现在每个池只生成一条 range 指令。完整 24 层
图的命令数由 **281,550** 降为 **154,338（-127,212，-45.18%）**。输入 token `151644`
仍输出 `51080`，DDR read、DMA active 和 Matrix MAC active 分别保持 259,887,296 B、
34,597,774 cycle 和 17,942,216 cycle；总周期由 37,144,159 降为
**37,017,551（-126,608，-0.341%）**，100 MHz 结构吞吐达到
**2.70142 token/s**，首次越过 2.7 的结构周期门槛。CModel 44 项、driver、66 项编译器
focused 回归、Program Sequencer 与 inline TaskScheduler RTL 定向测试通过；RTL 定向测试还
验证了四项稠密池全部只增加一次 generation。

该结果仍不是完整对话验收。v20 CModel 的 3 轮中文开放会话分别生成 138、163、341 token；
第三轮再次进入“人工智能加速器利用超大规模数据生成模型”的重复模板并达到上限。静态结构图
也仍输出 `51080`，不同于高精度参考 `49653`，所以 manifest 继续保持 fail-closed。长对话
原始日志为 `.work/logs/qwen25_cmodel_v20_three_turn_1023_20260913.log`，本次结构实测日志为
`.work/logs/qwen25_static_full_rearm_range_build_run_20260913.log`。

## 2026-09-13：每个 Linear 的 MQR4 profile 常驻预装

MQR4 v3 profile 对同一 Linear 是只读数据，但旧静态图仍按输出 tile 分别执行 profile DMA。
编译器现在验证所有 tile 的 profile DDR 区间连续，并把完整 profile 一次装入 L1
`0x53000..0x9ffff` 的保留区；随后把每个 tile 的 profile tensor 重定位到常驻区内的对应偏移。
该区间通过完整静态制品的 L1 声明并集检查确认空闲，最大 `gate/up` profile 为 155,648 B，
不会侵占 weight ping-pong、动态 A8 状态或尾处理缓冲。首个 Matrix tile显式等待整段预装，
后续 tile 只等待自己的 weight panel，因此仍可保持 DMA/Matrix 波前。

完整 24 层图的 profile DMA 由每 tile 一条收敛为每 Linear 一条，共 **168 条**；总命令由
154,338 降至 **135,450（-12.24%）**。同一输入 token `151644` 的输出保持 `51080`，DDR
read 仍为 259,887,296 B，说明优化只合并事务和地址生命周期，没有改变模型数据或数值合同。
DDR transaction 由 155,281 降至 **139,233（-10.33%）**，估算 DDR 周期由 33,718,988
降至 **33,246,620**；总周期由 37,017,551 降至 **36,451,415（-1.529%）**，100 MHz
结构吞吐由 2.70142 提高到 **2.74338 token/s**。

本结果越过 2.7 token/s 的静态单 token 结构门槛，但不等于完整对话已达标：输出 `51080`
仍不同于高精度参考 `49653`，v20 三轮开放对话也尚未通过语义门禁，因此 SoC 数值包继续
fail-closed。实测日志位于远端
`.work/logs/qwen25_static_full_profile_resident_run_20260913.log`。

## 2026-09-13：MQR4 混合权重镜像接入 SoC DDR 数值包

SoC 数值包生成器原先固定在 256 MiB 边界把共享镜像切分为 selector 2 权重区和 selector 3
常量区，因此会把新的 247,654,848 B MQR4 混合镜像误判为“权重/常量镜像截断”。新镜像已经
把 168 个 decoder Linear 以及 LM-head 的 76 个权重/参数分段全部重排到 selector 2，不能再
沿用旧边界。

打包器现在按 `transformer_npu.qwen25_mqr4_mixed_weight_image.v1` manifest 识别布局，逐项验证
共享镜像的路径、大小、SHA-256、15 个窗口、payload/padding 覆盖以及全部 descriptor 引用的
selector 和地址边界。验证通过后，完整 247,654,848 B 镜像归入 selector 2；selector 3 保留
64 B 空占位以满足既有 Q25FUL1 严格区段顺序，外部 MQR4 参数仍重定位到 selector 5。旧版大于
256 MiB 的权重/常量镜像继续使用原有切分规则。

远端 5 项打包器单元测试通过；最新 profile-resident 静态图已成功生成 422,286,080 B 的带 DDR
时序 SoC 数值包，SHA-256 为
`0c7996d393c07295e98f77f542c1ad361c4b70d18dac786bb54251f6594023f3`。该包只用于验证 RTL 与
当前静态 CModel 的 token `51080` 一致，仍未达到高精度参考 token `49653`，不作为完整对话
语义通过证据。

## 2026-09-13：SoC token 性能改按 UART 完整文字输出计时

三轮 SoC 验收程序过去只记录每个 NPU program 的周期，无法证明用户在串口看到完整 token
文字的实际间隔。验收头文件生成器现在从 Qwen2.5 BPE tokenizer 提取固定三轮 oracle 实际用到
的 97 个 token 字节片段；裸机在下一条 NPU program 启动后输出上一 token 的 UTF-8 字节，随后
通过同一 UART 发送不可见 OSC 777 遥测记录。Verilator UART 解码器以最后一个可见字节完成周期
作为 token 完成时刻；对 EOS 等零字节 token 则取遥测起始周期。这样 UART 传输与下一 token 的
NPU 运算保持重叠，同时性能口径包含用户真正等待的串口输出时间。

`analyze_qwen25_full_benchmark.py` 的主 `generation_token_per_s`、最慢 token 和稳态 decode 指标
现在只接受逐 token UART 完成事件；NPU program 周期作为独立的次级指标保留。缺失 UART 完成
记录、token 序号不连续或时间戳不递增的日志会直接拒绝。该嵌入词表只覆盖固定 oracle 验收，
未来可交互版本仍须在模型包中携带完整 tokenizer 数据，不能把固定验收实现视为通用聊天终端。

远端 9 项验收生成器和性能分析测试通过；裸机继续使用 `-O3`。远端 Verilator/VCS 构建并行度
默认提高为 32，Verilator 运行线程保持 2。一次可比构建观测由 28.338 s 降至 19.449 s，缩短
31.36%；该变化只降低构建时间，不计入 100 MHz 目标推理吞吐。

## 2026-09-13：MQR4 连续 FINAL 面板的 256 列批处理

旧图对每个 16 列 FINAL tile 单独执行 widen、bias/scale 和输出搬运，使短指令
数量与 Matrix tile 数成正比。MQR4 lowering 现在把同一 Linear 的 FINAL 结果写入
连续 L1 区间，以最多 256 列为一批执行 DMA 数值拓宽和 Complex SIMD 尾处理。
Matrix 的 16 列 descriptor ABI 保持不变，相邻 FINAL batch 与当前 Complex batch 仍可
通过事件依赖重叠。

完整 24 层图的命令数从 **135,450** 降为 **80,394（-40.65%）**。CModel 在
输入 token `151644` 时仍输出 `51080`；总周期为 36,438,767，与批处理前的
36,451,415 基本相同。原因是 CModel 对 Complex 标量 RTL 延时的建模较宽松，且
DDR 字节数保持在约 260 MB；因此该 CModel 结果只证明数值和结构正确，
不能预测 SoC RTL 加速比。日志为
`.work/logs/qwen25_static_batch256_v3_cmodel_20260913.log`。

## 2026-09-13：折叠输出 scale 并删除逐元素 FP32_REQUANTIZE

SoC opcode profile 显示，批处理图前 400 万周期的 Complex 活跃时间中，
`FP32_REQUANTIZE` 为 1,942,668 周期（65.1%），`NORM` 为 872,482 周期
（29.2%），两者合计 94.3%；Complex L1 停顿只有 22 周期。这证明 SoC 与
CModel 的主瓶颈建模已经分离，必须依据 RTL 周期优化。仿真顶层因而新增
Complex opcode 分类、AXI 读写、三引擎 L1 停顿和 Matrix panel 停顿计数。

新尾处理对每个 Linear 在编译期取 $s_Y^{-1}$，把 bias 预缩放为 $b/s_Y$，
并让已有 SIMD 通路计算

$$
z=\operatorname{FP32\_MAC}(q,1/s_Y,s_A,b/s_Y).
$$

随后用已有 SIMD `F2I(fraction_bits=0)` 转成 INT32，由 DMA 窄化和饱和到
INT8/INT16。该等价变换要求对称输出 zero point 为 0，不增加新 opcode 或
新硬件单元。CModel 仍输出 token `51080`，总周期为 36,475,343；增加的
DMA 窄化指令使 CModel 命令数为 81,474，但不改变 RTL 优化结论。日志为
`.work/logs/qwen25_static_f2i_v4_cmodel_20260913.log`。

DDR 时序 SoC 的对齐窗口中，旧图在约 400 万周期达到
`NORM=872482/DYNAMIC_A8=2118`，新图在约 **200 万周期**即达到相同位置，
并且 `FP32_REQUANTIZE=0`。该早期窗口约为 **2×** 加速；完整 token 仿真仍在远程
运行，未完成前不把窗口加速比写成最终 token/s。短测日志为
`.work/logs/qwen25_soc_f2i_v4_opcode_profile_8m_20260913.log`，完整运行日志为
`.work/logs/qwen25_soc_f2i_v4_full_ddr_20260913.log`。

`NORM` 已成为新的 Complex 主瓶颈。后续采用 FP16 逐元素、FP32/宽归约和
RMSNorm+A8 融合，设计和当前硬件匹配审查见
[`Complex算子融合与FP16流水优化设计.md`](../Complex算子融合与FP16流水优化设计.md)。

## 2026-09-13：Complex FP16 融合报告审查与供数边界

外部方案提出以多 lane FP16、宽归约和算子融合替代常规逐元素 FP32 Complex。
RTL 对照确认当前两条 mixed-FMA pipeline 已合计提供 8 个 FP16 lane，并共享
ADD/MUL/FMA 算术；本轮不新增重复浮点单元，优化重点转为
`RMSNorm+A8`、`SiLU×Mul+A8`、`RoPE+KV write` 和 online attention 的数据流融合。

对 INT16/shared-scale RMSNorm 进一步推导出 A8 code 可直接由
INT16×INT16→INT32、absmax 和整数 multiplier/shift 生成，公共 rsqrt 仅更新
Matrix FINAL 所需的 scale metadata。与此同时明确了 per-token absmax 的整行
依赖：RMS 中间 INT32 行为 3,584 B，SwiGLU FP16 行为 9,728 B；短 FIFO 不能替代
整行缓冲或第二遍计算。

当前 Complex 仅有一条 64-bit L1 请求通道，双输入 FP16 的直接供数上限为
2 元素/周期，即 8-lane 峰值的 25%。后续按 bank-aware 地址分配、成对读取、
内部 RAM 和 Matrix→Complex producer bypass 的顺序解除供数限制。v4 实测推导
当前 49 次 Norm 约占 21.4M cycles/token；首个融合目标小于 4,000 周期/次，
预计回收约 21.2M cycles/token。完整论证和 2.1 token/s 剩余缺口记录在
[`Complex算子融合与FP16流水优化设计.md`](../Complex算子融合与FP16流水优化设计.md)。

## 2026-09-13：RMSNorm+A8 统一描述符与 CModel 数值合同

首个融合里程碑复用 public command field 50，不再消耗新的 6-bit opcode：普通
`DYNAMIC_A8` 使用 descriptor function 24，融合 `RMS_A8` 使用 function 25。
两者共用外部 256-byte descriptor 加载、M4TS state 和 Matrix ACCUM/FINAL
交接通路。`RMS_A8` 的操作数合同为 `src0=INT16 residual`、`src1=INT16 gamma`、
`src2=64-byte M4TS state`、`aux0=64-byte QNorm parameters`、`dst=INT8 A8 code`。

CModel 已按对称 shared-scale 公式同时计算 $\sum q_i^2$ 和
$\max|q_i g_i|$，用整数 multiplier/shift 生成 A8 code，并且只在行级计算
`rsqrt` 和 Matrix 所需的 activation scale。所有 A8 字节、scale、Q31 参数写完后
才发布 `A8_READY`。汇编器和驱动提供相同描述符编码，避免软件 surrogate 与
运行时字段布局分叉。

远端验证结果：汇编器 51 项测试、CModel 44 项全量测试和 driver 全量测试均通过。
新增位精确用例覆盖正负 INT16 输入、gamma 乘积、RNE、activation scale 和
M4TS 发布顺序。该节早期记录的 1,085-cycle 数字实际对应 8 元素测试加外层
descriptor 开销，不是 896 元素结果；RTL 实测及修正后的周期合同见下一节。

## 2026-09-13：RMSNorm+A8 热循环改为请求标签与四 lane 流水

`COMPLEX_RMS_A8` 已接入 Complex RTL。第一版按每个 L1 请求、响应和量化 lane
切换状态，896 元素无停顿测试需要 4,946 cycles。热循环现改为连续发射
residual/gamma 请求，由 32 深度 tag FIFO 按序关联响应；第一遍四 lane 归约使用
独立有效位流水，第二遍把 INT16×INT16 乘积和定点 RNE/饱和拆成两级四 lane 流水，
输出 beat 进入 8 深度 FIFO，使写回可以与后续输入读取交错。逐请求和逐 lane 状态
已从循环中删除，控制状态仅保留配置、整行扫描、标量 metadata 和最终发布边界。

Q31 multiplier 的低 7 位按 ABI 固定为零，第二级只乘 `multiplier[31:7]`，并将
右移量减 7；因此四条缩放 lane 从 32×32 缩为 32×25，RNE 数值不变。远端
Verilator 回归中，8 元素任务由 1,061 降至 **1,050 cycles**，896 元素任务由
4,946 降至 **3,048 cycles（-38.37%）**，输出仍为
`16,-32,48,-64,79,-95,111,-127`，Complex 全量 RTL 用例通过。CModel 周期模型
同步改为 `9*ceil(K/4)+1032`；外层 descriptor 固定开销另计 35 cycles。

## 2026-09-13：Qwen 静态图接入融合 RMSNorm+A8

Qwen2.5 的每层 input norm 与 post-attention norm 已直接绑定到 Matrix 的 A8
owner：`q_proj` 从 INT16 residual、input-norm gamma 和 QNorm 参数产生 A8 code/M4TS
state，`k_proj/v_proj` 复用该结果；`gate_proj` 从 attention residual 和 post-norm
gamma 产生第二份 A8 code/state，`up_proj` 复用。编译器不再生成两次各 8 条 NORM
分片和 4 条 INT16→INT8 REQUANTIZE，也不保留规范化结果的中间 L1 张量。

24 层完整图删除 **384 条 NORM** 和 **192 条 REQUANTIZE**，原有 48 条
`DYNAMIC_A8` owner 替换为 48 条 `RMS_A8`，总命令从 81,474 降至
**80,898（-576）**。输入 token `151644` 的 CModel 完整数值图仍输出 `14580`，
耗时 **36,514,789 cycles**，100 MHz 结构吞吐为 **2.73862 token/s**；该数字只用于
单 token CModel 结构门禁，不代替完整 SoC/UART 对话性能。

DDR 时序 SoC 已通过 layer0 完整检查点；在 layer1 的 `RMS_A8` 命令后，对 A8 code、
M4TS state 及其间 L1 区域执行 49,024 B 位精确探针也全部通过。后续 layer1 最终输出
存在一个 1-LSB 分歧，命令边界探针已确认它在 `o_proj` 输出处就已经出现，因此不属于
本次 RMSNorm+A8 融合输出。完整连续 SoC 数值图仍在远端运行，最终 token 和 UART 周期
完成前不宣称 SoC 功能与 2.1 token/s 达标。

## 2026-09-13：Dynamic A8 参考模型按流水级复现 RTL 数值合同

对 layer1 `o_proj` 连续增加命令边界探针后，首个差异定位到 `DYNAMIC_A8` 的第 261 个
输出 code：输入 INT8 行、clipping 和 M4TS 发布状态全部位精确一致，旧 CModel 输出
`-64`，RTL 输出 `-63`。旧实现把 code scale 合并成宿主机 double 表达式
`127/(max*clip)`；RTL 实际依次执行 binary32 `max*clip`、乘 `1/127`、硬件近似倒数，
再把倒数编码为整数 multiplier/shift。两者在半舍入边界会产生 1 LSB 差异。

CModel 现按 RTL 的实际流水级顺序执行每一次 binary32 舍入及近似倒数，activation scale
也由同一个中间 `code_scale` 产生。回归新增 `max=20,value=-10,clip=1` 的边界向量，明确
要求输出 `-63`；远端 CModel 全量 **44/44** 测试通过。真实 896 元素 `o_proj` 探针中，
修复前后仅该字节发生变化，修复后与 RTL 完全一致。

新的 24 层 CModel 基准在输入 token `151644` 时输出 token `99771`，周期仍为
**36,514,789**，说明本修改修复数值基准而不伪造性能收益。对应输出 SHA-256 为
`09619e6833a13ac2b4ed0a624eb8d2105c418e904fe9551bf83dd7c60b6a2b98`。带 DDR 时序的
24 层 SoC 逐层位精确检查已在远端后台启动；完成前不把新的最终 token 当作 RTL 全图通过。

## 2026-09-13：Dynamic A8 控制由微步骤状态改为阶段索引

`npu_complex_dynamic_a8_stream` 的任务级控制从 32 个枚举状态压缩为 12 个粗粒度
阶段。M4TS 配置读取、四步标量 scale 数学链和七笔 metadata 写回分别改用
`state_index`、`math_step`、`meta_index` 推进，不再为每个 word 或数学操作复制
状态。行级 PASS1/PASS2 仍由连续 L1 请求、tag FIFO、双 FP32 lane、定点 INT8
缩放和输出 FIFO 驱动，未退回逐元素状态控制。

远端 Verilator 重建及 Complex 全量 RTL 回归通过；覆盖 Dynamic A8 的 INT8/FP32
输入、奇数尾部、K=4864 零行、数值异常和 M4TS 最后发布检查。896 元素
`RMS_A8` 仍为 **3,048 cycles**，说明控制压缩没有降低现有热流水吞吐。下一步将
把通用控制器中的 ACT/MUL 等大向量兼容路径迁移到专用 beat stream；不能仅继续
缩减状态编码而保留逐元素 `SRC_REQ/RSP -> COMPUTE -> WRITE_REQ/RSP` 执行方式。

## 2026-09-13：量化 SiLU 热循环改为 8-lane beat 流水

Qwen2.5 每层 FFN 的第一块量化 SiLU 继续通过兼容路径建立 QLT1 查找表，后续 18 块
由编译器编码为 `silu_stream`。compact ACT payload 复用 64-byte 对齐后恒为零的
`qparams_lref[0]` 位携带缓存提示；RTL、CModel、汇编器和驱动使用同一编码，缓存地址
不匹配时回退到兼容语义。

新增的 `npu_complex_int8_lut_stream` 只保留 `IDLE/RUN/DONE` 三个任务边界状态。
64-bit L1 返回在同一拍完成 8 路查表，tag FIFO 和输出 FIFO 分别解耦请求返回与写回，
读写在现有单 L1 端口上交错。数据推进完全由 valid/ready 和独立发射/退休计数器控制，
不再出现逐元素 `REQ/RSP/COMPUTE/WRITE` 状态。首错后停止新发射并排空在途 tag；计数器
支持 9-bit length 对应的 64 个 beat 边界。

远端 Verilator 全量 Complex 回归通过。256 元素旧路径为 245,299 cycles，QLT1 首次
建表为 245,555 cycles，缓存命中流水为 **134 cycles**，输出逐字节一致。按每层 19 个
FFN tile 估算，局部 SiLU 周期从 4,660,681 降到 247,967，下降 **94.68%**。CModel
执行周期合同同步校准为每 8 元素 4 周期加 L1/任务固定项；完整 SoC/UART token 结果
仍须以后续 DDR 时序仿真为准。

## 2026-09-13：量化 SiLU 流水补齐 SoC 与综合文件表

量化 SiLU 流水最初只进入 Complex 专项回归源表，完整 SoC、顶层 engines 回归、综合快照和
VCS 公共源表仍缺少 `npu_complex_int8_lut_stream.sv`。这会使单元测试通过的优化无法在 SoC
重新 elaboration，或者继续沿用已有构建目录而掩盖缺失。本轮将同一 RTL 源同时加入四条正式
构建路径，并以 fresh 远端 Verilator SoC build 验证。该修改不改变数值或周期合同，只保证
已验证的流水实现进入完整系统。

## 2026-09-13：外部描述符改为 32-beat 连续流

外部 MQR4/Dynamic-A8 描述符固定为 256 B。原加载器人为把一次描述符限制为两个
16-beat AXI 请求，使每条外部指令至少经历两次请求仲裁和两次突发启动；Qwen2.5
单 token 图含 80,898 条命令，这部分请求开销会直接降低 DDR 有效带宽。加载器现按
valid/ready 连续接收完整 32-beat 描述符，仅在 AXI 4 KiB 边界处拆分，不增加逐 beat
状态或额外数据缓冲。

远端 RTL 集成回归验证：地址 `0x0fc0` 的跨界描述符由原来的 `8+16+8` 三次请求缩为
`8+24` 两次请求；地址 `0x2000` 的对齐描述符由 `16+16` 两次请求缩为单个 32-beat
请求。描述符 2048 bit 内容、MQR4 v2/v3 解码、错误状态和非法地址原子拒绝检查均通过。
该改动不减少 DDR 数据字节，只减少突发数、仲裁空隙和首延迟；完整 SoC 周期收益必须由
重新构建后的 DDR 时序仿真量化。

## 2026-09-13：描述符等待期间保留一拍 DMA lookahead 窗口

MIF 仲裁器原先在 program/descriptor 客户端拉高 `valid` 后立即禁止活动 DMA owner
继续提交读请求。Qwen 静态指令流持续预取下一条外部描述符，因此 DMA stream 已实现的
后一突发 lookahead 在系统负载下经常无法发出，DDR 每个突发之间重新暴露首拍延迟。

仲裁策略现改为有界流水：descriptor 等待期间，当前 DMA 最多持有两笔有序读，即允许
当前突发加一笔 lookahead；达到两笔后关闭 DMA 窗口，完整响应流排空后再授予 descriptor。
没有 descriptor 等待时仍可使用原来的八笔窗口。该策略不改变 AXI ID 顺序、响应 owner
或写事务独占规则，也不会无限延迟指令流。

远端 MIF 回归新增“descriptor 已等待时第二笔 DMA 可进入、第三笔被阻止”的检查，八笔
无竞争窗口、同步请求/响应、地址错误释放、owner 路由及 telemetry 全部通过。完整系统
收益与前一项 32-beat descriptor 改动合并后，由新的并行 DDR 时序仿真单独统计。

## 2026-09-13：MQR4 common-shift 写回改为 packed beat 流水

MQR4 ACCUM 原先把每个输出列的 common shift 逐字节送入通用
`MEM_REQ -> MEM_WAIT -> SHIFT_WR` 控制环。16 列 tile 因而需要 16 次 L1
写事务，并把与列数成正比的状态跳转放在 Matrix 热循环中。现在 common shift
保持原有连续字节 ABI，但要求基址按 64 bit 对齐；控制器一次打包八个 shift，
通过一或两个带 byte strobe 的 64-bit beat 写回。任务启动、存储完成和错误处理
仍由边界状态负责，列数据不再由逐字节状态机调度。

远端 Verilator 回归新增了写事务计数和未对齐描述符拒绝检查。16 列 ACCUM
恰好使用两次 shift 写，1 列尾 tile 使用一次，MQR4 v3 的 ACCUM/REDUCE/FINAL
数值结果全部通过。`K=256,N=17` 的首个 16 列 ACCUM 从历史 **653 cycles**
降至 **611 cycles**，减少 **42 cycles（6.43%）**；1 列尾 tile 保持 376 cycles。
按当前完整 token 的 19,008 个 ACCUM tile 粗估，这一项可回收约 0.80M Matrix
周期。实际 SoC 收益仍须由包含本提交的新构建测量，不能用局部周期直接替代。

## 2026-09-13：MQR4 Direct scratch 读取改为多在途流水

MQR4 每个 weight group 完成 Direct 点积后要读取 8 个 64-bit scratch beat。
旧控制器对每个 beat 都往返一次 `MEM_REQ -> MEM_WAIT -> SCRATCH`，即使 L1 普通
客户端已有两级请求队列和三份响应 credit，也始终只有一笔请求在途。现在 SCRATCH
阶段使用相互独立的 request/response 计数器：L1 `ready` 允许时连续发射，返回 beat
按退休序号写入 16 个 partial register；遇到错误立即停止新发射，排空已接受响应后
才发布错误。逐 beat 热循环由 `valid/ready` 推进，状态仅保留流的开始、结束与异常边界。

远端 Verilator 的 MQR4 完整执行、Direct/scale 并行、Direct 错误转发和并行 context
错误排空回归全部通过。参考单 outstanding L1 模型下，16 列 ACCUM 从 **611 cycles**
降至 **595 cycles**，1 列尾 tile 从 **376 cycles** 降至 **360 cycles**，每个 ACCUM
tile 固定减少 16 cycles。四 group 流水回归的 Direct 发射间隔为 76/78/116 cycles，
并观测到 4 次 scale/Direct 重叠和 30 次 context/Direct L1 重叠。按当前 19,008 个
ACCUM tile 粗估可再回收约 0.30M Matrix 周期；实际 L1 支持连续请求时收益预计更大，
仍以完整 DDR SoC 测量为准。

## 2026-09-13：MQR4 activation-sum 扫描改为多在途流水

首次 N tile 需要为每个 128 元素 weight group 计算一次 A8 code sum，以完成
affine zero-point 修正。旧 ACT_SUM 为 16 个 beat 逐拍进入通用请求/等待状态，
并阻塞下一 group 的 Direct producer。现在 activation scan 与 profile/scratch 一样，
使用独立 request/response 计数器连续访问 L1；每个返回 beat 同拍完成八路符号扩展
求和。错误响应会停止新发射并排空在途请求，activation-sum cache 只在第 16 个正确
返回 beat 后写入，任务状态只负责启动、完成和错误边界。

远端 MQR4 执行与并行错误回归全部通过。`K=256` 的首个 16 列 ACCUM 从
**595 cycles** 降至 **563 cycles**，正好对应两个 group 各减少 16 cycles；缓存
命中的 1 列后续 tile 保持 360 cycles。四 group producer/consumer 回归的 Direct
发射间隔从 76/78/116 改善为 **76/78/86 cycles**，scale/Direct 同期活动计数从
4 增至 **7**，context/Direct L1 重叠为 31。按当前 24 层七个 Linear 的 group 数
估算，纯扫描控制约回收 0.03M cycles，但缩短的 producer 间隔还会额外减少 Matrix
气泡；完整收益由下一轮 DDR SoC 仿真测量。

## 2026-09-13：MQR4 宽累加写回改为连续 beat 流水

MQR4 ACCUM 的宽定点部分和原先按输出列重复执行
`MEM_REQ -> MEM_WAIT -> WIDE_LO/WIDE_HI`。即使 v3 compact ABI 每列只写一个
64-bit beat，仍然为每个 beat 付出两级状态往返；兼容 v2 ABI 还为低、高 64 bit
分别维护控制状态。现在宽累加写回由独立的 request/response 计数器驱动：v3 连续
发射 `tile_cols` 个 beat，v2 连续发射 `2*tile_cols` 个 beat，高半部直接由 beat
编号选择。错误时停止新请求并排空已经接受的响应，状态仅保留写回阶段及异常边界，
不再随列数展开。

远端 Verilator 验证覆盖 v3 compact 与 v2 legacy 两套 ABI、16 列满 tile 和 1 列
尾 tile。v2 完整 ACCUM/REDUCE/FINAL 数值回读通过；Direct/scale 流水及两类并行
错误排空回归也通过。v3 `K=256,N=17` 的 16 列 ACCUM 从 **563 cycles** 降至
**547 cycles**，尾 tile 从 **360 cycles** 降至 **359 cycles**；相对逐项优化前的
653 cycles，满 tile 已累计减少 **106 cycles（16.23%）**。这项局部收益尚不能替代
完整 SoC DDR 时序结果，下一轮系统构建将同时包含 packed shift、scratch、activation
sum 和宽累加四项流水修改。

## 2026-09-13：MQR4 profile header 改为有序校验流

每个 ACCUM tile 都要读取 profile 的 8 个 64-bit header beat。旧实现把 header 编号
直接编码进控制状态往返，形成八轮 `MEM_REQ -> MEM_WAIT -> PROF_HEAD`。现在
`PROF_HEAD` 只表示整个 header 阶段，请求与响应由两个独立计数器推进；版本、group、
N、entry size、profile 容量及保留字段校验在对应响应退休时完成。首个错误停止新请求，
已接受请求排空后再结束任务，未放松原有描述符或 profile ABI 门禁。

远端 MQR4 v2/v3 完整数值回归、compact profile 连续读取、坏 profile 排空以及
Direct/context 并行错误回归均通过。参考单 outstanding L1 模型下，v3 16 列和 1 列
ACCUM 分别从 **547→539 cycles**、**359→351 cycles**；即每个 ACCUM tile 固定减少
8 cycles。相对最初 653-cycle 满 tile 基线累计减少至 **114 cycles（17.46%）**。
该结构允许正式 L1 在具备 credit 时连续接受多个 header 请求，不再由状态切换人为限制
为单 outstanding。

## 2026-09-13：MQR4 state 配置读取移除逐 word 状态

每条 ACCUM、REDUCE 和 FINAL 指令都要读取 M4TS 的 magic/version、flags/总 tile 数、
控制参数、阶段计数和最终 scale 五个 beat。旧控制器为它们设置了五个独立返回状态，并
在每个 word 之间回到通用请求/等待状态。现在一个 `STATE0` 阶段通过独立 request/response
计数器读取五个非连续地址；地址序列由 beat 索引选择，字段校验和寄存器写入随有序响应
退休完成。错误会停止新发射并排空已接受响应，不会污染共享 L1 返回流。

远端 v2/v3 完整数值回归以及 profile、Direct、context 错误排空回归通过。所有三种
phase 均固定减少 5 cycles：v3 16 列 ACCUM **539→534**、REDUCE **137→132**、
FINAL **160→155**，1 列尾 tile ACCUM **351→346**、FINAL **49→44**。四 group
流水的第三个 Direct 发射间隔进一步从 86 降至 **85 cycles**。这项修改使状态数不再
随 M4TS 配置 word 数扩展，配置阶段也可利用 L1 的多请求 credit。

## 2026-09-13：MQR4 FINAL 宽累加读取改为分批响应流水

FINAL 每次处理四个输出列，但旧控制器仍逐列读取 wide accumulator：v3 每列经过一次
`MEM_REQ/MEM_WAIT/FIN_WIDE0`，v2 则为低、高 64 bit 分别设置 `FIN_WIDE0/FIN_WIDE1`
状态。现在每个四列 batch 建立独立的读取发射/退休计数器；v3 连续读取四个 beat，v2
连续读取八个 beat，响应编号直接选择列及高低半部。v2 高半部的符号扩展校验在返回侧
完成；首个 L1 或数值错误停发并排空在途响应。

远端 v3 compact 与 v2 legacy 的 16 列、1 列尾 tile 完整数值回归通过。v3 FINAL 满
tile 从 **155→139 cycles（-10.32%）**，尾 tile从 **44→43 cycles**；v2 满 tile从
**203→171 cycles（-15.76%）**，尾 tile 从 **47→45 cycles**。实现同时删除了
`FIN_WIDE1` 和逐列 `scale_lane` 控制，热路径吞吐由 L1 `valid/ready` 决定。

## 2026-09-13：MQR4 ACCUM 元数据写回合并为有序流水

每个 ACCUM tile 完成宽累加写回后，还要发布一至两个 common-shift beat、四个
summary beat 和一个 M4TS tile 计数。旧实现为这些写事务分别经过
`MEM_REQ -> MEM_WAIT`，并用 `SHIFT_WR/SUM0..SUM3/ACC_COUNT_WR` 逐项推进。
现在控制器以独立请求/响应计数器将全部 **6 或 7 个**写 beat 作为一个有序流发布，
地址、数据和 byte strobe 由 beat 编号直接选择；错误后停止新发射并排空已接受响应。
任务级状态只保留元数据发布与完成边界，不再为每个元数据 word 建立状态。

远端 Verilator 的 v3 compact、v2 legacy、16 列满 tile、1 列尾 tile、坏 profile、
Direct producer 错误和 context 错误排空回归全部通过。v3 满 tile ACCUM 从
**534→527 cycles**，尾 tile从 **346→340 cycles**；v2 满 tile从
**566→559 cycles**，尾 tile从 **348→342 cycles**。相对最初 653-cycle 的 v3
满 tile 基线累计减少 **126 cycles（19.30%）**，同时没有改变 REDUCE、FINAL 数值
或 Direct/scale 的 76/78/85-cycle 发射间隔。

## 2026-09-13：QLT1 编译期静态表消除每层在线建表

Qwen2.5 的 4,864 元素 FFN SiLU 被拆成 19 个 tile。原缓存流水仍需让每层首 tile
通过标量 binary32 路径枚举并建立 256 项 QLT1 表，首块耗时 245,555 cycles。现在
编译器以与 Complex mode 0 相同的 exp/reciprocal 近似、逐操作 binary32 舍入和最终
RNE 规则生成 256 B 查找表；六个 64 B FFN 参数记录和该表组成 640 B 参数区，QLT1
word 7 保存表在 L1 中的地址。垂直切片和完整静态图的 19 个 tile 全部编码为
`silu_stream`，`lut_addr=0` 的旧 package 继续走在线建表兼容路径。

RTL 仅增加一个 `ST_QACT_LUT_PRELOAD` 配置阶段。最初实现把响应计数同时作为请求地址，
请求 FIFO 会在返回前重复接受同一 word，导致首字节错误；修正后以 outstanding 标志
约束每个 word 严格执行一次请求和一次响应，仍不增加逐 word 请求/等待状态。装载后的
8-lane 数据热循环继续由 tag FIFO、输出 FIFO、issue/retire 计数和 `valid/ready`
握手推进。

远端 Complex 全量 Verilator 回归通过，静态表覆盖全部 256 个 INT8 输入码并与旧运算
结果逐字节一致。256 元素首次静态预装任务为 **2,926 cycles**，在线建表为
245,555 cycles，下降 **98.81%**；后续缓存命中保持 134 cycles。每层 19 个 tile
由 $245555+18\times134=247967$ 降为 $2926+18\times134=5338$ cycles，下降
**97.85%**；24 层推导可减少 5,823,096 个 Complex cycles。编译器相关 31 项测试
和 CModel 全量 44 项测试同时通过。该 5.823M 为局部 RTL 推导收益，必须在重新生成
 package 后以 DDR-timing SoC 的完整 UART token 周期复核，不能直接作为 2.1 token/s
达标证据。

## 2026-09-13：恢复 Direct W4A4，并保持 W4A8 两倍峰值吞吐

- 4 个物理 Matrix PE 中原有的 64 个 signed 4×4 叶乘法器保持不变。W4A4 让每个
  PE 的 16 个叶乘法器独立工作，达到 **16 MAC/PE/cycle、64 MAC/cycle**；W4A8
  每两个叶乘法器组合一个 8×4 乘积，保持 **8 MAC/PE/cycle、32 MAC/cycle**。
  100 MHz 下对应 W4A4/W4A8 峰值 **6.4/3.2 GMAC/s**，按一次乘法和一次加法计
  2 OPS 时为 **12.8/6.4 GOPS**。
- W4A4 复用同一 PE、结果选择、INT32 输出与 Matrix epilogue，不增加并行乘法器。
  热循环使用四条 signed16 累加 lane，结果边界通过平衡加法树归并并加入原有
  signed48 C seed。单命令限制 `K<=511` 保护 lane 不溢出；更大 K 由编译器按地址
  对齐的片段生成多条 `DIRECT_GEMM`，使用 `accumulate_c` 续算。
- Direct 面板、inline decode、assembler、模型编译器、driver 和 CModel 恢复同类型
  packed INT4 输入合同。A/B 的低、高半字节分别保存偶、奇元素，奇数尾元素仍在
  编译期补到完整字节，不引入半字节地址。
- M=1 最终重量化复用原有 32-lane MQR1 epilogue，但把 lane 映射改成一次处理同一行
  的 16 个输出列。INT4/INT8/INT16 输出分别只需 1/2/4 个 64-bit 写 beat；后续 beat
  直接移位已生成数据，不重复提交重量化。MQR2/MQR3 的紧凑 AWQ 编码继续保持 W4A8
  专用。该映射同时把 grouped W4A8 的每组输出缩放从 8 次 issue 降为 1 次。
- 能力寄存器的 Matrix dtype mask 与 RTL 对齐为 `4'b1011`，表示 Direct 支持 INT4、
  INT8、INT16 输入而不支持 INT32 作为乘法输入；普通 Scalar Matrix 仍只接收
  INT8/INT16。
- 远端验证通过：CModel **44/44**，driver 全量，assembler **51/51**，Direct 调度
  **4/4**，模型编译 **73/73**；PE 通过 400k 随机周期，Direct Array 报告
  `W4A4_REQUANT_PASS cycles=34` 并完成全数据类型、W4A8 grouped 回归，Matrix
  wrapper 完整通过。这里验证的是功能与局部吞吐合同；100 MHz 面积和 WNS 仍需下一轮
  fresh 综合报告，不能由仿真通过代替。

## 2026-09-13：修复 QLT1 静态表跨层缓存误命中

- 完整 DDR SoC 数值图在 layer0 通过、layer1 第一个输出字失败。命令和参数镜像审计确认，
  每层 19 个 SiLU tile 原先全部发出 `silu_stream`；Complex 快路径只以
  `qact_lut_cache_valid` 和 QLT1 参数的 L1 地址判定命中。编译器在 24 层间复用同一参数
  地址 `0xB9400`，但每层的 QLT1 内容不同，因而 layer1 首 tile 错误复用了 layer0 表。
- 每层第一个 SiLU tile 现在发出兼容 `silu`，强制控制器校验当前 QLT1 记录并重载静态表；
  其余 18 个 tile 继续使用 8-lane `silu_stream` 缓存命中。该边界按层生成，不依赖 L1
  地址变化或运行时猜测，也不恢复 256 项在线浮点建表。
- 远端 `dft_lora` 环境的垂直切片与 full-token **22 项**编译器测试通过。重新生成的 24 层
  制品只有每层首个 SiLU 的 24 个命令字节发生变化，embedding、权重、参数和静态 QLT1
  镜像哈希保持不变。
- 完整 CModel 数值图执行 **80,898** 条命令并输出预期 token `99771`，周期为
  **36,533,845**，100 MHz 下为 **2.73719 token/s**；DDR read 为 260,030,144 B，
  `dma_active=34,120,174`、`matrix_mac_active=17,942,216`、
  `dma_compute_overlap=16,078,238`。因此修复保持 2.7 token/s 阶段门禁。
- DDR 时序 SoC 诊断已连续通过 layer0～layer3；旧版本在 layer1 即失败。完整诊断与无
  检查点性能运行分别记录在
  `.work/logs/qwen25_soc_qlt1_reload_diag_v2_ddr_20260913.log` 和
  `.work/logs/qwen25_soc_qlt1_reload_perf_v2_ddr_20260913.log`。两项仍在后台执行，最终
  token、UART 完成周期和 SoC token/s 必须等待终态后登记，当前不据局部通过宣称
  2.1 token/s 已完成。

## 2026-09-13：MQR4 group context 与 Direct scratch 跨阶段重叠

- 旧 ACCUM 流水虽然能够在当前 group 的 scale 处理期间提前启动下一 group 的 Direct
  子任务，但下一 group 的 profile 和 activation-sum context 要等 Direct 完成、scratch
  读回后才开始装载。这样 Direct 计算与 context 读取依旧串行，profile 多请求流水没有
  转化成 group 间隔收益。
- 控制器现在在上一 group 的 scale 消费完共享 profile 寄存器后，立即装载下一 group 的
  context；此时下一 Direct 子任务仍在运行。只有 Direct 和 context 两个生产者都完成后才
  读取 scratch 并进入下一轮 scale，因此不需要第二份 profile 寄存器或 scratch RAM，也不
  改变 W4 code、MQR4 profile、公共指数或最终一次 RNE 的数值合同。错误路径会停止后续
  speculative Direct，并排空已接受的子任务。
- 远端 Verilator 的四 group producer/consumer、Direct 错误、context L1 错误、MQR4 v2/v3
  完整数值和 Matrix 顶层回归通过。连续 Direct 发射间隔为 **76/86/86 cycles**，其中
  Direct/context 同期活动 **48 cycles**；完整 v3 `K=256,N=16` ACCUM 从
  **527→463 cycles（-12.14%）**，1 列尾 tile 从 **340→337 cycles**。REDUCE 保持
  **132 cycles**，v3 FINAL 保持满 tile **139 cycles**、尾 tile **43 cycles**，输出逐 bit
  不变。该收益还需以重新构建的 DDR-timing SoC 完整 token 量化，不能直接折算成最终
  token/s。

## 2026-09-13：MQR4 ACCUM 双 scratch 解除 Direct 与部分和读回互斥

- 单个 64 B Direct 输出 scratch 会让下一 group 的 Direct 等到当前 group 的 16 路
  INT32 部分和全部读回后才能启动；即使 profile、activation sum 和 scale 已经流水化，
  该存储生命周期冲突仍会延长 group 间隔。编译器现在为 MQR4 ACCUM 统一保留 128 B，
  控制器按 group 奇偶选择两个 64 B bank，使 Direct 可以写入下一 bank，同时从当前 bank
  读取部分和。旧制品声明 64 B 时仍进入原单缓冲兼容路径。
- 两个 bank 只增加 **64 B 全局复用 L1 scratch**，不增加 DDR 权重、profile、wide
  accumulator 或输出流量；Direct descriptor、scratch 读回和故障地址使用同一个 bank
  选择，避免错误报告指向另一组数据。并发 context 错误仍会先排空已经接受的 Direct
  子任务，再发布父任务失败。
- 在相同 compact-v3、4 group、16 列、Direct 固定 64-cycle 延迟和 L1 backpressure 下，
  单 scratch 的 Direct 发射间隔为 **77/78/77 cycles**、任务总计 **432 cycles**；双
  scratch 为 **67/76/76 cycles**、任务总计 **427 cycles（-1.16%）**。稳态间隔仍由
  Direct、profile/context 和 scale 交叠后的 76 cycles 限制，说明下一阶段应继续压缩
  剩余的约 12-cycle group 控制尾部，而不是继续复制乘法器。
- 远端 Matrix MQR4 group-pipeline、v2/v3 exec 和 Matrix 顶层回归通过；编译器 16 项
  MQR4 lowering/graph 测试通过。以 128 B scratch 重新生成的完整 24 层制品执行
  **80,898** 条命令并输出预期 token `99771`，功能 checkpoint 全部通过；现有 CModel
  解析周期仍为 **36,533,845 cycles / 2.73719 token/s**，因为其 MQR4 模型原本已经按
  理想的 group producer/consumer overlap 计费。该解析值不伪造 5-cycle 局部 RTL 收益；
  最终收益以新的 DDR-timing SoC UART token 周期为准。

## 2026-09-13：Qwen2.5 SoC 模拟 UART 交互对话前端

- 新增 `make qwen25-soc-chat-build` 和 `make qwen25-soc-chat`。后者启动一个持久的
  Verilator RV64 SoC 进程，主机仅负责 ChatML tokenize/decode；输入 token ID
  通过模拟 UART RX 逐字节送入裸机程序，输出 token ID 经 UART TX 立即
  解码显示。NPU 命令、DDR 时序、中断和 KV session 仍全部位于 SoC 内。
- UART RX FIFO 只有 16 byte，所以不一次性填入整个 prompt。裸机程序在每个
  position 前输出 `INPUT_READY index=N`，主机收到后才发下一个十进制
  token ID，因而 NPU 长周期运行不会造成 UART 溢出。`/clear` 重置逻辑 KV
  session，`/exit` 通过同一 UART 线结束仿真。
- 前端和裸机双重校验剩余 position 容量。上一轮末 token 已显示但尚未
  写入 KV，因此必须成为下一轮 ChatML delta 的首 token；单元测试覆盖该
  append-only 合同、容量裁剪、包头校验和 telemetry 解析。
- 远程以 `-O3 -Werror` 成功构建 16,600-byte ITCM 交互固件；SoC RTL lint
  通过，Verilator 5.048 以 32 个构建线程生成仿真器。使用合法单
  position `Q25FUL1` 数值包的 `READY -> C/READY -> X` 模拟 UART 往返在
  **37,998 cycles** 内完成并输出 PASS。该测试只证明 UART 和持久仿真控制
  链路，不代表模型对话。当前工作区尚无多 position 完整数值验收的
  `Q25FUL1` 包；前端会明确拒绝单 position `qwen25_static_numeric_*.bin`，不将其
  伪装成可对话模型。

## 2026-09-14：256K 硬件上下文控制与 32K 软件默认值

- 将硬件有效上下文上限定义为 **262,144 token**，常规 SoC 对话前端默认值设为
  **32,768 token**。两者分离：运行时可以显式选择 4096 等任意较小值；Qwen2.5
  默认遵循其 32K 模型上下文，256K 仅表示 NPU 可服务扩展 RoPE 或后续模型的上限。
- 新增 idle-only `PROGRAM_CONTEXT(0x0330)`，每次 token 启动前由驱动写入 32-bit
  绝对 position 和 1～262144 的 valid-token 数。Program Sequencer 新增字段 53
  `CONTEXT_GUARD`，在 CFE 前按 position/valid-token 谓词跳过后续 1～65535 条
  cmd128；guard 自身不占 TaskScheduler 槽位。assembler、RTL、驱动、CModel 和
  Qwen SoC runtime 使用相同编码及 fail-closed 校验。
- `SET_KV_WINDOW` 从 4-bit 扩展为 **8-bit**，覆盖 `256×16 MiB=4 GiB`；
  `SET_WEIGHT_WINDOW` 仍为 4-bit。Qwen2.5 的 24 层、2 KV head、64-dim、INT16
  K/V 在 256K 上下文下为 **3 GiB**，可由该地址空间完整覆盖。1 MiB L1 不扩容，
  只保留 128-token、64 KiB 的单层 K/V tile；编译器测试验证 256K 最长位置被拆成
  2048 个 tile，末地址仍小于 4 GiB。
- SoC 交互前端允许 `--max-context-tokens 1..262144`，默认 32768；模拟 UART
  单轮 token 列表也放宽到 262144。运行时仍取用户限制、包声明容量和固件报告容量
  的最小值，不会让 256K 配置越过当前 package。
- 远端验证：assembler 52 项、CModel 44 项、driver 全量、Qwen runtime 单元测试、
  Program Sequencer 和全核 RTL system test 通过。RTL 全量 lint 的既有
  `ram-attribute-check` 因 Complex LUT 上已有 `ram_style=distributed` 而失败，与本次
  上下文控制修改无关。
- 当前 `Q25FUL1` 仍按 position 复制整套程序和静态参数，不能据上述控制面结果宣称
  32K/256K 完整模型已经可执行。正式长上下文包必须改为单个可复用 token program：
  由运行时 position 索引 RoPE/KV 写址表，按 `CONTEXT_GUARD` 选择 Attention tile，
  使用 `ONLINE_SOFTMAX_PV` 在每个 K/V tile 只读一次后立即合并。当前 CModel 已有该
  算子，RTL Complex 尚未接入，因此这是后续完整 32K SoC 对话的明确功能门禁。

## 2026-09-14：Qwen2.5 Matrix ABI 与 Python 流式输出修正

- 输出重构 surrogate 原先把 Q/K/V bias 放入宽累加器并参与动态 INT16 输出 scale 选择，
  与 v20 CPU/CModel 的“无 bias 归一化后再加 FP32 bias”次序不一致。现已按真实 runtime
  修正，并把 MLP gate/up/down 联合候选的最终验收改为逐级调用 bit-accurate Matrix 合同；
  STE 只用于搜索，不再有权凭浮点 block surrogate 单独批准 profile。
- 新增实际 C++ dump 的全 Linear ABI 门禁。24 层、每层七个投影共 **168 项**全部通过，
  最大绝对误差 `0.0001220703125`，最大动态 INT16 code 差为 **1**。证据为
  `.work/logs/qwen25_v20_matrix_abi_check_20260914.json`。
- Python/AWQ 参考终端会在 byte-level BPE 的单个 token 只含部分 UTF-8 字节时暂存 U+FFFD
  后缀，下一 token 补齐字符后立即发送，避免错误替换字符和“已输出前缀变化”异常。远端
  output-reconstruction、worker 和 frontend 合计 **28 项**回归通过。
- 本轮 3×341-token MQR4 v20 开放对话出现伪造术语和模板复写，语义判负；该负向结果记录在
  `docs/logs/LLM量化推理优化.md`，不作为功能里程碑，也不进入 SoC 长对话验收。

## 2026-09-14：Complex 串行后处理的 RTL 实测与 CModel 计时校准

- 完整 token 的 CModel 曾把所有旧整数 Complex 操作统一按 `cme_lanes` 分组计时，但 RTL 中
  `ADD_RESCALE`、`MUL_RESCALE`、`REQUANTIZE` 和 `ARGMAX` 仍由逐元素兼容控制器执行。这会把
  CModel 的 Complex 活跃时间压低到约 58 万周期，无法解释 DDR 时序 SoC 相对 CModel 的约
  1980 万周期差距，也会让 2.7 token/s 看起来已经达成。
- 在相同两周期 L1、256 元素、无 backpressure 条件下，远端 RTL 实测为：INT8
  `ADD_RESCALE=6766`、`MUL_RESCALE=4969`、INT32→INT8 `REQUANTIZE=4041`、INT8
  `ARGMAX=1834 cycles`。同一回归确认编译期静态 QLT1 的首次 256-entry preload 为
  `2926 cycles`，随后 8-lane SiLU tile 为 `134 cycles`；当前 Qwen 图每层首 tile 使用静态
  QLT1，因此不存在每层 24.5 万周期的在线建表。
- CModel 计时改为上述串行控制器的测量仿射模型，不再把这四类操作伪装成多 lane 流水；单元
  测试锁定四个 256-element 基准点。远端 Complex RTL 回归与 CModel **44 项**全量测试通过。
  这项修改会降低下一次 CModel 报告的 token/s，但得到的是可与 SoC 对比的真实基线。后续
  性能优化优先把四类操作改成吞吐匹配的流式实现，再同步更新计时模型，而不是放宽估算。

## 2026-09-14：LM-head tiled-C ARGMAX 八路归约流水

- Qwen2.5 LM-head 的 Matrix 输出按 16 个 INT8 有效列占一个 64 B C tile，原 Complex
  兼容控制器却逐元素读取，256 列 ARGMAX 实测需要 1,834 cycle。新增的专用流只接收编译器
  已固定的 tiled-C INT8 合同：每个 tile 连续读取两个 64-bit beat，并用平衡比较树每响应归约
  8 个候选。比较始终使用严格大于，因此同值时保持较小的全局索引。
- `REDUCE0_PARTIAL/FINAL` 的最大值、索引和逻辑元素数保留在该流水内部；跨分片索引按
  `length` 累加，不按包含 padding 的 64 B tile footprint 累加。只有 SINGLE/FINAL 写回一个
  INT32 结果。普通连续 INT8、raw FP32 和不满足对齐/保留字段约束的 ARGMAX 仍走兼容控制器。
- RTL 回归实测 tiled-C 40 列 SINGLE 为 **18 cycle**，256 列 PARTIAL 为 **69 cycle**；
  256+256 两分片结果为全局索引 300，并保持首个最大值语义。相同 256 列的旧连续标量路径仍为
  1,834 cycle。CModel 周期合同同步为 `2*ceil(length/8)+5`（PARTIAL）或 `+8`
  （SINGLE/FINAL），44 项全量测试通过。
- 当前完整 LM-head 含 603 条 ARGMAX、共 151,936 个元素和 18,992 个输入 beat。旧计时为
  1,088,878 cycle，新计时为 **41,002 cycle**，预计回收 **1,047,876 cycle（96.23%）**。
  若其全部落在既有 55,825,340-cycle SoC token 的关键路径上，独立上限约为
  54,777,464 cycle / **1.8256 token/s**；这只是局部投影，必须重新运行 DDR timing SoC
  才能确认，且单项收益尚不足以达到 2.1 token/s。

## 2026-09-14：整数重量化后处理的 packed Q31 流水

- `ADD_RESCALE`、`MUL_RESCALE` 和 `REQUANTIZE` 新增统一的 packed Q31
  数据通路。编译器常用的一行、连续、64-bit 对齐 tile 不再逐元素往返 L1；数据按
  64-bit beat 读取，Q31 乘法器每周期接收一个缩放请求，并把完整输出 beat 一次写回。
  QADD 的两路输入缩放、求和与最终缩放仍保持原 RNE/饱和顺序，QMUL 与 REQUANT
  也保持原量化参数 ABI。短向量、广播、INT4、跨行、非对齐、重叠读写和其他不规则
  descriptor 继续使用兼容控制器。
- 流水覆盖 QADD/QMUL 的 INT8 与 INT16 同类型输入输出，以及 REQUANT 的
  INT8/INT16/INT32 输入到 INT8/INT16 输出。参数预取、数据读取、Q31 缩放、打包和写回
  分阶段执行；遇到 L1 错误时停止接收新请求，并先排空已经接受的响应，保证完成状态和
  首个 fault address 不会被后续响应覆盖。
- 两周期 L1 下的 RTL 实测如下。数值检查覆盖正负数、RNE、饱和与主要 dtype 组合。

| 操作 | 长度/类型 | 兼容控制器 | packed 流水 |
| --- | --- | ---: | ---: |
| QADD | 256×INT8 | 6,766 | **1,430** |
| QMUL | 256×INT8 | 4,969 | **662** |
| REQUANT | 256×INT32→INT8 | 4,041 | **790** |
| QADD | 256×INT16 | — | **2,070** |
| QMUL | 256×INT16 | — | **1,046** |
| REQUANT | 256×INT16→INT16 | — | **918** |

- CModel 路由条件和周期公式已经与 RTL 同步；旧的标量用例继续锁定兼容路径。以可执行的
  MQR3 position-0 完整 token 制品复核，若保持标量控制器计时为 **45,723,275 cycles /
  2.18707 token/s**；启用 packed 流后为 **37,960,003 cycles / 2.63435 token/s**，回收
  **7,763,272 cycles（16.98%）**，吞吐提高约 **20.45%**。输出镜像 SHA-256 仍为
  `ad96433c7fc22b2b41436617a2185a32e7a7ae6c2474bebb371cb25cb8a139af`，与归档 golden
  完全一致。
- 该实测距离 2.7 token/s 的 37,037,037-cycle 门槛仍差 **922,966 cycles**。MQR4 结构
  制品按 op mix 估算还可回收 4,152,664 cycles，但该制品在 command 66,417 返回状态 2，
  不能以结构估算替代完整 token 验收。Complex RTL 回归和 CModel 44 项全量测试通过；
  全量 RTL lint 仍被既有 `npu_complex_controller.sv` distributed-RAM 属性检查阻断，直接
  Verilator lint 对本模块通过。

## 2026-09-14：packed Q31 双路缩放流水与完整 token opcode 账本

- 完整 token runner 增加只读的 `QWEN25_CMODEL_OPCODE_PROFILE=1` 诊断。每条命令被 CModel
  接受时记录实际解码后的 engine、opcode、任务数和 `estimated_cycles`，因此可以区分 DMA、
  Matrix 与各类 Complex 工作量；默认不打印，不改变调度和数值路径。该账本确认当前
  1 MiB、全层跨 Q 预取制品的 Complex 活跃时间为 **2,274,221 cycles**，其中
  `REQUANT=1,435,208`、`QADD=348,288`、`QMUL=301,872`，三项共占 Complex 工作量的
  **91.68%**。
- packed Q31 缩放通路由单路扩展为两个相邻元素每周期。两个 lane 共用 phase、参数、L1
  读取和 64-bit 输出打包控制，只复制 Q31 乘加流水；QADD 仍在两路输入缩放全部返回后才进入
  最终缩放，保持原有三次 RNE 顺序。每个输出 beat 的元素数均为 4 或 8，故不会产生奇数尾项；
  不规则 descriptor 继续走兼容控制器。
- 两周期 L1 RTL 回归得到：QADD INT8 256 为 **1,046 cycles**、QADD INT16 256 为
  **1,686**、QMUL INT8 256 为 **534**、QMUL INT16 256 为 **918**、INT32→INT8
  REQUANT 256 为 **662**。INT8/INT16/INT32 到 INT8/INT16 的其余组合也逐项通过数值检查。
  CModel 计时公式按这些实测点同步，远端 CModel 44 项全量测试和 Complex RTL 回归通过；
  本次新增的位宽扩展报警已经清除，输出只剩测试台既有的 `SYNCASYNCNET` reset 报警。
- 使用同一可执行 MQR3 数值图、全层跨 Q 预取、双 AR DDR 模型复核。单路 packed 基线为
  **37,694,399 cycles / 2.652914 token/s**，双路后为
  **37,432,191 cycles / 2.671497 token/s**，减少 **262,208 cycles（0.696%）**；Complex
  活跃周期降至 **1,979,949**，减少 **294,272（12.94%）**。DMA active 为
  33,599,206 cycles，占 token 墙钟的 **89.76%**；DDR payload 占用为 **86.35%**。
  输出 token 仍为 49,653，输出镜像 SHA-256 仍为
  `ad96433c7fc22b2b41436617a2185a32e7a7ae6c2474bebb371cb25cb8a139af`。
- 当前仍比 2.7 token/s 的 37,037,037-cycle 门槛多 **395,154 cycles（1.067%）**，因此本项
  是正向里程碑，不宣称 CModel 性能目标完成。账本同时确认 `matrix_complex_overlap=0`；下一
  优先级转为解除编译器依赖图中的跨引擎过度串行，而不是继续复制 Q31 multiplier。

## 2026-09-14：Q/K 原位重量化进入 packed 流并越过 CModel 2.7 token/s

- 完整任务时间线发现，每层 Q/K 的五条 `REQUANTIZE` 都是 INT16→INT16 原位操作，但 packed
  路由原先无条件拒绝目的区与源区重叠，导致它们回退到逐元素兼容控制器。24 层共有 72 条
  256-element 操作各耗时 4,041 cycle，另有 48 条 128-element 操作各耗时 2,121 cycle，形成
  **395,536 cycle** 的固定串行工作量。
- packed 流按一个输出 beat 执行“完整读取源块、计算、写回、再进入下一块”，所以仅对
  `REQUANTIZE` 开放源和目的**基址相同且总字节数相同**的原位形式。部分重叠、同址变位宽以及
  binary quant 操作仍保持拒绝，继续由兼容控制器处理。RTL 定向回归验证 256-element
  INT16→INT16 原位与非原位操作均为 **790 cycle**，结果逐元素一致。
- CModel 周期路由同步相同的严格条件，并增加每任务 `submit/start/end/duration` 可选时间线，
  默认关闭且不改变执行行为。远端 CModel **44/44** 与 Complex RTL 回归通过；RTL 输出只含
  测试台既有的 `SYNCASYNCNET` reset 报警。
- 在同一 1 MiB L1、80,797-command、完整 24 层 MQR4 图上，总周期从 **37,044,999** 降到
  **36,728,607（-316,392，-0.854%）**，恰好等于 72 条长 Q/K 和 48 条短 Q/K 的周期差之和；
  Complex active 同步从 1,586,061 降至 **1,269,669 cycle**。100 MHz 吞吐达到
  **2.722673 token/s**，越过 2.7 token/s 周期门槛 308,430 cycle。
- 输出 token 保持 `99771`，完整输出镜像 SHA-256 保持
  `09619e6833a13ac2b4ed0a624eb8d2105c418e904fe9551bf83dd7c60b6a2b98`。该 MQR4 v20 包已经
  被开放三轮语义门禁判负，因此本结果只证明硬件/CModel 的数值与性能路径，不构成长对话功能
  验收。

## 2026-09-14：SwiGLU Event 链允许 down 状态 DMA 并行

- 编译器把每层 19 组 `ACT`/`MUL_RESCALE` 的全局 `ordered` 屏障替换为显式 Event 链，并将
  down projection 的 64 B Dynamic-A8 状态 DMA 移到链首。down `DYNAMIC_A8` 同时等待状态
  DMA 与最后一个 SwiGLU tile，因而保持数据依赖且允许 DMA/Complex 并行。
- 转换只接受完整的 19 对连续序列，并检查 opcode、原始 ordered 标志、up terminal 依赖、
  state 位置和 down Dynamic-A8 依赖；不匹配时直接拒绝生成。远端完整编译器测试 15/15 通过。
- 完整 position-0 CModel 输出逐字节不变，周期从 36,728,607 降为 **36,728,583**。每层只
  节省 1 cycle，证明 64 B 状态预取不是当前主要瓶颈；该结构作为后续较大块预取或融合
  `SiLU×up→Dynamic-A8` 的依赖基础保留，不宣称达成新的吞吐门槛。

## 2026-09-14：Direct 到 MQR4 的部分和直通

- MQR4 的每个 128-element W4A8 group 原先由 Direct Array 把 16 个 INT32 部分和写入
  compact-C scratch，控制器随后再通过普通 L1 端口读取 8 个 64-bit beat。集成 Matrix
  路径新增 512-bit 注册结果边界，将 Direct 的 16 列部分和直接交给 MQR4；独立 Direct
  命令仍按原协议写回 compact-C。控制器参数 `DIRECT_RESULT_BYPASS` 默认关闭，只有完整
  Matrix 集成显式打开，因此保留旧 L1 scratch 接口兼容性。
- 直通结果取自阵列完整 `result_tile`，不是完成周期中的最后一个 compact-C 输出 pair。
  W4A8 group 的 128 项点积范围严格落在 INT32 内，故直接截取低 32 bit 与原 compact-C
  数值一致。为支持下一 group 与当前 scale/accumulate 重叠，流水完成边界仅增加一个
  16×32-bit 部分和寄存器，不复制乘法器或重量化通路。
- RTL 数值回归覆盖 v3 compact-wide K=256/N=17、dense shift、v2 legacy-wide、所有 Direct
  dtype/分组与 backpressure。K=256 的 16-column ACCUM 由 **463 cycle 降至 431 cycle**，
  1-column tail 由 **337 降至 305 cycle**，均减少 **32 cycle**；两组计算对应每 group
  消除 16 cycle 的 L1 scratch 回读。REDUCE/FINAL 分别保持 132 与 139/43 cycle。
- 综合 Matrix stream 测试仍在第 12 个既有 Scalar 任务达到 1,100,000-cycle testbench 上限；
  对未修改提交 `5550c48` 的隔离构建在完全相同的 cycle、状态、row/col/k 位置超时，确认它
  不是本次直通引入的回归。完整 SoC DDR timing 与数值异常复核尚未完成，不能从微基准外推
  2.1 token/s 或 90% DDR 利用率。

## 2026-09-14：INT8→INT16 packed REQUANT 的 L1 beat 对齐修复

- 完整数值 SoC 包在第 2 条任务即返回 `NPU_STATUS_BUS_SLVERR`：Complex
  `REQUANTIZE` 从 L1 `0x6004` 发起了非对齐 64-bit 读取。任务描述符本身合法，源为
  `0x6000`、目的为 `0x11000`、长度 256、类型为 INT8→INT16，参数表为 `0x12740`。
- packed quant 流以一个输出 beat 的元素数分块。INT16 输出每批包含 4 个元素，原逻辑也让
  INT8 源地址每批前进 4 B，导致奇数批请求 `base+4`。修复后源请求地址始终向下对齐到 8 B，
  奇数批从返回 beat 的高 4 B 提取四个 INT8；Q31、RNE、饱和和 4-lane INT16 输出流水均不变，
  没有增加 L1 事务。
- Complex RTL 全量回归通过，INT8→INT16 256-element REQUANT 保持 **790 cycle**；测试台新增
  packed quant 请求 8-byte 对齐断言，避免宽度转换再次被宽松内存模型掩盖。证据为
  `.work/logs/complex_quant_align_remote_20260914.log`。
- 开启 DDR timing 的 SoC 短回归执行到 1,000,000 cycle，接受 1,987 条任务、完成 1,082 条
  Matrix 和 174 条 Complex 任务，未再出现首任务错误；原 command 2 故障已被越过。日志为
  `.work/logs/qwen25_soc_numeric_quant_align_short_local_20260914.log`。该短回归只证明早期任务链
  与 L1 对齐修复有效，尚不等于完整 token 的数值和 2.1 token/s 验收。

## 2026-09-14：MQR4 相邻 tile 描述符续接

- cmd128 新增字段 54 `MQR4_CONTINUE`。ACCUM/FINAL 阶段除首 tile 外只在 80-bit payload
  携带 weight、profile、wide accumulator、output 四个 20-bit L1 byte address；前端复用
  已有的 256-byte descriptor 寄存器，递增 tile base/common-shift 地址并重新计算 tail 列数与
  region bytes。每个阶段首 tile 和 REDUCE 仍用字段 48 读取完整描述符，非法阶段、非连续 tile、
  越界 L1 地址或失效缓存均 fail closed。
- 完整 24 层图的 38,184 条 MQR4 命令中，37,680 条改为续接；完整 MQR4 descriptor 从
  38,184 条降为 504 条，加上 96 条 Dynamic-A8 descriptor 后总计 600 条、153,600 B。
  每 token 消除 **9,646,080 B** 的 MQR4 descriptor DDR 读取。RTL 直接复用 loader 原有
  2048-bit descriptor 寄存器，没有增加第二份 2,048-FF cache。
- 远端编译器 91 项相关回归、CModel 44/44、驱动与 external-descriptor RTL 集成测试通过。
  本机完整 position-0 CModel 输出 token 保持 `99771`，输出镜像 SHA-256 仍为
  `09619e6833a13ac2b4ed0a624eb8d2105c418e904fe9551bf83dd7c60b6a2b98`。总周期从
  **36,728,607** 降到 **36,441,725**，减少 **286,882（0.781%）**；100 MHz 等效吞吐从
  2.722673 提高到 **2.744107 token/s**。验证日志为
  `.work/qwen25_static_full_mqr4_continue_v1/position0.log`。
- 该结果只证明不改变数值的 CModel 性能里程碑。v20 开放三轮回答已因第二轮概念混淆和第三轮
  编造、复读被拒绝，不能把本次 2.744107 token/s 解释为“完整对话验收通过”。

## 2026-09-14：LM Head 逐输出通道 scale 修复长对话语义

- 根因审查确认旧 tied LM Head 将 2,016 个词表输出通道共用一个 W4 group scale，压坏了接近
  logits 的相对分辨率；默认 channel SmoothQuant 还会重新编码 Decoder 的原生 AWQ W4 码本。
  发布配置改为保留 Decoder 原生 W4 code/zero/scale，LM Head 每输出通道独立量化，A8 继续
  per-token dynamic，末端仍使用 MQR4 定点重量化，不引入 CPU-only 浮点执行路径。
- 固定 30-token teacher history 中，原生 W4 加逐通道 LM Head 为 25/30 top-1，目标 token
  30/30 位于 top-32；SmoothQuant 重编码加逐通道 LM Head 只有 22/30，因此 channel SmoothQuant
  从默认发布构建关闭，只保留显式实验开关。
- 新候选通过三轮 `314159` 事实记忆门禁；官方 sampling 的 3×341-token 中文开放会话三轮均
  自然停止，第三轮完整输出五条 NPU 建议，没有 v20 的伪造术语、模板复读或截断。第二轮与
  Python AWQ 基线一样仍有训练/推理概念混淆，归入 0.5B 源模型能力限制。
- 与新 composition 绑定的 v25 发布包 SHA-256 为
  `8bb7900988d21a1d2f06850a274ed86812c5a53fe6fa5aaaf67c630277ea4ae2`；除 header 的
  20-byte composition identity 外，其数值数据与已通过语义门禁的 v23 逐字节相同。
- 静态 SoC composition 真实生成通过，包含 169 个 Linear、378 个 segment、28,504 条 Matrix
  command，SHA-256 为 `1a88543c1439196f75c755060a26b635c6733619bf88ce66ebe4ff3b3a55ffaa`。
  逐通道 LM Head 增加约 4.22 MB/token 的 MQR profile 数据，约为 236 MiB 权重镜像的 1.8%；
  后续通过 profile/weight 联合预取处理该成本，不允许恢复跨词表列共享 scale。

## 2026-09-14：逐通道 LM Head 的 CModel L1/参数窗口修复

- LM Head 的 4,254,208 B 逐通道 MQR3 profile 从共享 weight 镜像拆到 parameter/KV 镜像；
  解码器静态参数和 MQR4 descriptor 保持在 window 0，LM Head profile 按 selector 5 的
  `SET_KV_WINDOW` 跨两个窗口读取，16 个 weight window 的硬件上限不变。
- 修复 final RMSNorm 激活与 LM Head profile 的 L1 冲突。激活从 `0x06000` 移到生命周期空闲的
  `0x10000` 后，首段 2,336 个 INT8 logits 从 1,544 个正负饱和值降为 0，Argmax 不再固定输出
  token 0。
- CModel 流式 feeder 将 `SET_KV_WINDOW` 加入提交屏障；否则窗口命令与下一 profile DMA 同批
  提交时，DMA 可能在窗口更新前取数并导致 `NPU_STATUS_BAD_DESC`。
- v26 position-0 完整图执行 81,405 条命令、36,833,039 周期，100 MHz 等效
  **2.714954 token/s**，通过 2.7 token/s 周期门槛。该孤立 special-token 用例只承担 ABI、
  数值和周期检查；自然语言长对话仍以已通过的 v23/v25 CPU 持久会话为当前语义依据。

## 2026-09-14：完整 ChatML CModel 首词语义修复

- 多 position 静态链接器更新为与已通过 CPU 语义门禁的 v25 合同一致：Decoder 保留原生 AWQ
  W4 码本，LM Head 使用逐输出通道 scale，复用同一个 mixed weight image、MQR4 descriptor、
  LM Head profile 与持久 KV ring；31 个 absolute-position 程序可用 32 个远端进程并行生成。
- CModel feeder 把 `SET_KV_WINDOW` 加入窗口屏障集合。完整 prompt 运行时参数窗口跨界不会与后一条
  DMA 同批提交；交互前端改为从 manifest 读取实际 artifact 文件名，不再硬编码已废弃的
  `weight-window-repack` 目录。
- 标准 ChatML 输入“你好”的 30-token prefill 输出 `108386`（“你好”），反馈后输出 `6313`
  （“！”），与 CPU v25 参考逐 token 一致。总计执行 2,597,187 条命令和
  `1,167,962,417` cycle；末个 decode position 为 `38,029,451` cycle。验证日志为
  `.work/logs/qwen25_static_prompt_v34_fresh_cmodel_20260914.log`。
- 本里程碑证明 v20 的异常术语和模板复读所对应的静态语义错误已经修复。它只覆盖完整 ChatML
  的首两个 greedy token；三轮官方 sampling 和 1024-token 长上下文仍保留为后续独立门禁。

## 2026-09-14：静态 CModel Decoder 数值通路修复

- 修复 Decoder W4 权重面板的重复重排。composition 已按
  `[output tile][K group]` 写出 MQR4 可直接读取的顺序，静态链接器原先再次执行
  group-major 到 tile-major 变换，导致首个输出 tile 之后的权重错位。混合镜像格式升级为
  v3，并将变换合同明确为 `identity_tile_major_no_requantization`；2 tile × 2 group 标记
  回归可直接捕获旧的错误顺序。
- 修复 Attention PV 的概率面板地址。Softmax `SPLIT` 写入 `0xA0000` 起始的逐 head 概率区，
  PV `DIRECT_GEMM` 原先却从 `0xB3800` 的 Q 临时区读取。修复后 14 个 head 的 56 条 PV
  Matrix 指令均读取对应概率面板；position-0 第 0 层 attention context 相对 CPU 量化参考的
  relative-L2 从接近 1 降至 **0.02749**，cosine 提高到 **0.999632**。
- 修复 MLP gate/up 的提前 INT8 截断。MQR4 epilogue 输出的是 composition scale 下的原始
  INT16 code，旧链接器直接标成 INT8 并删除校准 requant，导致 4,864 元素中 3,139 个饱和。
  现在 gate/up 保持 INT16，复用原有 INT16→INT8 requant 后再进入 SiLU/SwiGLU；饱和值降为
  0，第 0 层最终输出相对 CPU 量化参考达到 **0.08197 relative-L2 / 0.996635 cosine**。
- 使用从最新源码重新构建的 CModel 运行 82,317 条 position-0 指令，24 层 Decoder、跨
  16 MiB LM Head 参数窗口和完整 Argmax 全部完成，总周期 **37,335,719**。旧静态运行器链接
  了过期 `libnpu_cmodel.a`，会把 window 1 的 profile 错读成文件偏移 0；本轮验证已排除该
  假故障。当前孤立 token 输出为 `50937`，与动态 CPU/CModel 参考 `52643` 尚不相同，因此
  该结果只作为三个确定数值错误的正向修复，不宣称完整静态对话语义已经通过。
- 远端编译器相关回归 **31/31** 通过。CPU 长对话发布语义仍以逐通道 LM Head 的 v25 包为
  准，其 SHA-256 为
  `8bb7900988d21a1d2f06850a274ed86812c5a53fe6fa5aaaf67c630277ea4ae2`。

## 2026-09-14：Qwen2.5 开放三轮入口拒绝旧 v20 实验路径

- 异常日志 `qwen25_cpu_mqr4_v20_open_three_turn_1023_local_20260914_004932.log` 明确加载了已判负的
  v20 包，而不是当前 v25 发布包；旧包缺少 LM Head 逐输出通道 scale，第三轮出现“神经人算”、
  “NPU 桌面”和“NPU 案板面”等伪造术语与模板循环。
- 新增 `qwen25-cpu-open-three-turn` 以及受版本控制的三轮中文输入，目标绑定
  `QWEN25_PACKAGE`，并为远端 CPU 参考默认配置 32 个 OpenMP 线程，避免临时脚本继续硬编码旧包。
- 使用 v25 包 SHA-256
  `8bb7900988d21a1d2f06850a274ed86812c5a53fe6fa5aaaf67c630277ea4ae2`、temperature 0.7、
  top-p 0.8、top-k 20、repetition penalty 1.1、seed 42 复跑：三轮全部自然停止，第三轮完整
  给出五条 NPU 建议，旧伪造术语计数为 0。日志为
  `.work/logs/qwen25_cpu_v25_open_three_turn_remote_32t_20260914.log`。
- Python AWQ 浮点参考在同一提示下也存在训练/推理混淆并生成“VRP”，因此 v25 剩余回答泛化属于
  0.5B 源模型能力边界；当前量化路径没有额外的事实错乱、模板复读或停止失败。

## 2026-09-14：SwiGLU 窗口预取 down projection 权重面板

- 每层 `up_proj` 完成后到 `down_proj` 启动前存在约 34,860 cycle 的 DMA 空档。编译器现在利用
  Attention 临时区和 down resident profile 尾部已经结束的生命周期，为 down 权重建立 9 槽、
  每槽 38 KiB 的 L1 环；tile 2～8 与 SwiGLU/动态 A8 并行预取，tile 9 起只在同槽旧 tile
  退休后回填。该容量是编译器按算子生命周期分配的地址，不是 RTL 固定 cache 参数。
- `down` 动态状态快照改为 ordered 汇合点，同时等待先前的 DMA 与 Complex 队列。这样无需为
  7 个预取 tile 新增公开 event，完整 24 层图仍处于 255-event 上限内。权重、profile、命令数
  及数值合同均未改变。
- v35 position-0 CModel 总周期由 **37,335,719** 降至 **36,504,599**，减少
  **831,120 cycle（2.226%）**；100 MHz 等效吞吐达到 **2.739381 token/s**。DMA/计算重叠周期
  从 15,756,773 提高到 **16,587,701**，增加 830,928 cycle。DDR payload 为
  264,064,064 B，对 64-bit、100 MHz 端口的整 token 有效利用率为 **90.4215%**。
- 新旧完整输出镜像逐字节相同，SHA-256 均为
  `e6d57766d7868d2e856c07550b444d471afc2a61e237b7ba9be94b0f4d54d51c`。验证日志为
  `.work/logs/qwen25_static_v35_down_prefetch_position0_20260914.log`，流量审计为
  `.work/logs/qwen25_static_v35_ddr_traffic_20260914.json`；外部 DMA 区间重读仍为 0。

## 2026-09-14：LM Head Argmax 与下一分段首面板并行

- 每个 LM Head 分段末尾的 `EVENT_REARM_RANGE` 已经确认本段 Matrix 和输出写回完成，因此下一
  分段的首个 weight/profile DMA 可在该屏障后立即发起，并与当前分段的分片 Argmax 在 DMA、
  Complex 两个引擎上并行。
- 编译器为每个边界使用“下一分段本地事件最大值 + 1”作为 Argmax/Matrix 汇合事件；下一分段首个
  Matrix 同时等待 profile DMA 和上一分段最终 Argmax。该显式依赖保留第二块 weight DMA 与首个
  Matrix 的并行，不引入额外 ordered 全局屏障，也适配最后一个事件池较小的词表尾段。
- v37 position-0 CModel 总周期由 **36,504,599** 降至 **36,462,804**，减少
  **41,795 cycle（0.1145%）**；100 MHz 等效吞吐由 2.739381 提高至
  **2.742521 token/s**。DMA/计算重叠增加 41,860 cycle，DDR payload 不变，理论有效带宽利用率
  提高到 **90.5251%**。
- 首 token 保持 `50937`，新旧输出镜像逐字节相同，SHA-256 均为
  `e6d57766d7868d2e856c07550b444d471afc2a61e237b7ba9be94b0f4d54d51c`；编译器/汇编器
  71 项和静态 prompt 4 项远端回归全部通过。日志为
  `.work/logs/qwen25_static_v37_lmhead_event_join_position0_20260914.log`。

## 2026-09-14：SoC 数值包同步 mixed-image v3 参数窗口

- SoC 数值包生成器原先只接受 mixed-image v1，并假定 LM Head 权重和重量化参数都位于
  selector 2。当前逐输出通道 LM Head 使用 mixed-image v3：权重仍位于 selector 2，约
  4.27 MiB 的 multiplier/shift 参数位于 parameter/KV 镜像的 selector 5。旧检查会拒绝最新
  v25/v37 composition，或在放宽检查后把参数错误链接到权重镜像。
- 生成器现在同时保留 v1 兼容路径，并对 v3 的 `shared_parameter_image` 执行基址、长度、覆盖量
  和区间 SHA-256 检查；所有 LM Head parameter reference 必须落在 selector 5 的声明区间内。
  数值包的 layout 报告明确标记为
  `mixed_mqr4_selector2_weight_selector5_parameters`，防止 SoC 测试静默回退到旧共享 scale 布局。
- v37 SoC 数值包大小为 435,962,240 B，SHA-256 为
  `81770457d870d036f89615403af078495b1bb118fa39a7b38e3a500cc5d998a4`；包含 82,317 条命令和
  600 条外置 MQR descriptor 重定位。远端打包器回归 5/5 通过，随后使用 DDR 特性模型执行
  首 token 功能和周期验证。

## 2026-09-14：普通 MQR4 投影采用 8 槽权重环形预取

- Q/K/V/O/Gate/Up 的 K=896 W4 面板均为 7 KiB。原双缓冲只有一个可提前填充的面板，DDR
  refill 遇到 Matrix 完成依赖时会形成请求空档。编译器现在利用最大 resident profile 末端
  `0x79000` 到 Attention 概率面板 `0xA0000` 之间的空闲生命周期，加入 6 个面板槽；连同原
  两槽组成 8 槽环，不增加 RTL cache 参数或 L1 容量。
- 调度按 8-entry task FIFO 匹配：`ACCUM 1` 后预置 tile 2～7，随后每个 ACCUM 补充六个
  tile 之后的面板；槽位复用严格等待同槽旧 tile 的 Matrix consumer 完成。Down projection
  继续使用独立的 9×38 KiB 环形方案。
- 最新 CModel 与 v37 在 24 个层检查点和最终输出上逐字节一致，输出 token 仍为 `50937`，
  输出镜像 SHA-256 均为
  `e6d57766d7868d2e856c07550b444d471afc2a61e237b7ba9be94b0f4d54d51c`。总周期从
  **36,462,804** 降为 **36,224,189**，100 MHz 等效吞吐从 **2.742521** 提高到
  **2.760586 token/s**；DMA/计算重叠增加 **239,767 cycle**。远端完整编译器测试 19/19
  通过，验证日志为 `.work/logs/qwen25_cmodel_v39_weight_ring_position0_20260914.log`。
- 该结果完成 position-0 CModel 的 2.7 token/s 门禁。DDR 字节数仍为 264,064,064 B；真实
  SoC DDR timing 的 2.1 token/s 和整 token 90% 有效利用率必须由下一阶段仿真单独证明。

## 2026-09-14：Qwen2.5 SoC 32K KV 容量参数化

- 导出器 `qwen25_static_full_token.py` 和 `qwen25_static_full_prompt.py` 新增
  `--kv-capacity`，统一检查 `1..262144` token，并把容量传入 KV 地址计算、参数镜像长度和
  manifest。KV 环按 16 MiB 地址窗口计算，最多允许 256 个窗口；32K 的 Qwen2.5 KV 数据约
  384 MiB，仍在 4 GiB selector-5 地址范围内。Make 默认容量改为 32768，避免再以 1129
  覆盖导出结果。
- Q25FUL1 包 manifest 记录 `context_capacity_tokens`、`position_program_count` 和
  `execution_context_limit_tokens`。SoC UART 前端读取 header 中独立的 KV 容量，并显示请求值、
  KV 容量和实际可执行位置程序数，防止把较短的旧包误报为 32K 可运行。
- 裸机 runtime 增加 `qwen25_full_set_context_limit()` 和
  `qwen25_full_context_limit()`；每次运行前按位置程序表做边界检查，KV 环容量和程序数量
  分开处理，允许环在长会话中正常回绕。旧 Q25FUL1 的默认行为保持不变。
- 当前 Q25FUL1 仍是位置专用程序：只有导出的 `position_count` 个位置可以执行，旧的
  1024/1129-position 包不能通过命令行直接变成 32K。32K 完整执行还需要复用位置程序以及
  Attention 的分片 Softmax/PV 硬件；本轮只完成容量表达、地址范围检查和驱动边界，未宣称
  32K 数值或语义验收通过。

## 2026-09-14：SoC 32K 构建工具链兼容

远端系统提供 `/usr/bin/riscv64-unknown-elf-gcc` 13.2.0，但 Debian bare-metal GCC
默认不带 picolibc 的头文件搜索目录。Qwen2.5 SoC 应用 Makefile 新增可选
`RISCV_SYSROOT`，在设置后加入对应的 `include` 与 `lib` 路径；`soc/Makefile` 将
`TOOLCHAIN_ROOT`、`RISCV_SYSROOT` 继续传给应用子构建。默认工具链和默认参数保持不变。

远端执行
`make -j32 -C soc qwen25-interactive-software TOOLCHAIN_ROOT=/usr RISCV_SYSROOT=/usr/lib/picolibc/riscv64-unknown-elf`
完成，使用 `-O3` 生成交互裸机 ITCM/DTCM 镜像，ELF 段地址检查通过。此次变更只解决构建
工具链选择，不改变 32K 位置程序的硬件限制；当前 Q25FUL1 仍需可复用位置程序和分块
Attention 才能执行完整 32K 会话。

## 2026-09-14：32K 上下文合同与 SoC fail-closed 检查

- 新增 `compiler/tvm_backend/qwen25_32k_context.py`，统一计算 24 层、512 B/token 的
  KV 环、128-token/64 KiB 分块、1 MiB L1 中的 64 KiB 历史缓存和 320 B 在线状态；
  环回绕以及 16 MiB 地址窗口边界会自动拆分，容量检查覆盖 256K 硬件上限和 4 GiB
  总地址空间。
- `qwen25_static_vertical_slice.kv_history_dma_plan()` 改用这份合同，32K 位置可得到
  256 个分块，环回绕时不会产生跨物理环槽的 DMA。
- UART 前端增加 Q25FUL1 position-specialized 能力检查。请求超过包内 position
  program 数时立即报错，不再把 `kv_capacity_tokens=32768` 误认为已经具备 32K 执行
  能力；未来可复用包的 flag 保留但当前 Q25FUL1 不设置。
- 5 项上下文合同、13 项 vertical slice、10 项前端和既有 full package/prompt/runtime
  回归全部通过。详细设计、当前 SoC 缺口和后续 Q25FUL2/RTL 工作见
  `docs/Qwen2.5-SoC-32K完整对话设计与验收报告.md`。

## 2026-09-14：SoC 32K 验收前置门禁

- 新增 `soc/tools/qwen25_soc_32k_acceptance.py` 及单元测试。它在长时间仿真前同时检查
  Q25FUL2 可复用包、请求上下文容量和 Complex RTL 的 `ONLINE_SOFTMAX_PV` 解码、路由、
  数据通路；仅有 Q25FUL1 的大量位置程序时仍会拒绝。
- `soc/Makefile` 新增可选目标 `qwen25-32k-check`，默认写出
  `.work/logs/qwen25_soc_32k_preflight.json`，不改变原有 `check` 目标。当前工程的结果为
  “包缺失、RTL 在线 Softmax/PV 未实现”，状态码为 2，避免误启动不能完成的 32K SoC 仿真。
- 单元测试 4/4 通过；该门禁不宣称 32K 完成，最终仍需 Q25FUL2、RTL 实现和 DDR 模型下的
  长对话数值、记忆、事实一致性与速度测试。

## 2026-09-14：Q25FUL2 可复用上下文描述符与裸机运行时

- 新增 `compiler/tvm_backend/qwen25_reusable_context_abi.py`，定义固定 256 字节的
  `Q25CTX2` 描述符。描述符显式携带绝对位置、有效 token 数、KV 环槽、分块窗口、命令范围、
  L1 状态区和 `ONLINE_SOFTMAX_PV` 能力位，容量上限统一为 262144 token；编译器、裸机程序和
  主机检查器使用相同的字段偏移与环回公式。
- `qwen25_static_full_package.py` 增加 `build_reusable_context_package()`，生成
  `Q25FUL2` 包。包只保存一份可复用命令段，KV 容量与可执行上下文分开表达；旧的 Q25FUL1
  位置表格式继续保留。
- `qwen25_static_full_runtime.c` 能读取 Q25FUL2 描述符，并在每个 token 只更新
  `PROGRAM_CONTEXT` 的位置和有效长度，再启动同一命令段。CPU 不复制 KV，也不读取大张量；
  环槽、容量和命令范围均在启动前检查。交互程序的 READY 行显示实际 KV 容量。
- 新增 Python ABI 回归和裸机运行时内存测试：20 项包/前端/会话测试通过，C 运行时在
  `-std=c11 -Wall -Wextra -Werror -Wpedantic` 下通过，三 token 环回测试确认同一命令段被
  连续复用。
- 当前仍未宣称 SoC 32K 完成：Complex RTL 尚未真正解码、路由并执行 `ONLINE_SOFTMAX_PV`，
  因而完整 DDR 长对话仍由前置门禁阻止。下一步必须先接通该 RTL 数据通路，再用真实
  Q25FUL2 模型包进行数值、记忆和速度验收。
## 2026-09-15：ONLINE_SOFTMAX_PV RTL 数据通路接入

- `npu_complex_controller.sv` 现在识别 Complex function=23，前端
  `npu_inline_desc_decode.sv` 对 opcode 49 生成 INT32 score/V/state 描述，校验
  1..128 的 tile、256-byte V 行距、4-byte 输出行距和 INIT/UPDATE/FINAL 模式。
- 新增 `npu_complex_online_softmax_pv.sv`。它沿用 Complex 的 L1 单请求握手和现有
  FP32 math/FMA 流水，维护 320-byte 的 `max/sum/numerator[64]` 状态；每个 tile
  连续读取 score 与 64-lane V，状态更新后再写回，FINAL 只在归一化时输出一次。
  `npu_complex_engine.sv` 已完成任务、完成状态、故障、L1 请求和进度信号的统一路由，
  `soc/rtl/filelists/npu_rtl.f` 已纳入正式 SoC 文件表。
- 新增独立 Verilator 回归 `tb_npu_complex_online_softmax_pv.sv` 及
  `make -C rtl/engines complex-online-softmax-pv` 目标。INIT/FINAL 两次任务在响应延迟
  2 周期的 L1 模型下通过，结果为 `progress=64`、状态 `sum=0x40000000`；引擎 lint 和
  前端 decoder lint 均无错误。
- 这只证明在线 Softmax/PV 的 RTL 接口与数值状态机可以运行。真实 Q25FUL2 模型命令段、
  RoPE/KV 动态地址和 32K DDR SoC 长对话仍未验收；不能把独立单元通过等同于完整模型通过。

## 2026-09-15：Q25FUL2 分块相对地址定位

- `CONTEXT_PATCH` 新增有符号 22 位 `position_bias`。它占用原先保留的
  `low[47:40]` 与 `high[79:66]`，运行时按
  `effective_position = runtime_position + position_bias` 计算，再执行 KV 环回掩码。
  负的有效位置会产生地址错误；编译器可先用 `CONTEXT_GUARD` 跳过尚不存在的历史分块。
- cmd128 assembler、CModel、`npu_program_sequencer.sv`、Q25FUL2 包校验器和裸机运行时使用同一
  位布局。`qwen25_32k_context.KvChunk.position_bias()` 从分块计划直接导出相对偏移，避免把
  32K 的绝对 token 地址硬编码进命令图。
- CModel 的 signed bias、环回和地址越界回归通过；RTL sequencer 额外覆盖 `position=128,
  bias=-128` 的前一分块定位。相关回归共 71 项 Python 测试、CModel 44 项和 RTL
  `program-sequencer-test` 均通过。
- 这一步完成了 32K 分块地址的可表达性，但尚未生成包含全部 Qwen2.5 层、动态 RoPE、QK/PV
  和 LM head 的真实 Q25FUL2 命令图；因此 SoC 32K 数值、语义和性能验收仍保持未通过。
### 2026-09-15：SoC Chat 启动前校验复用命令图

`soc/tools/qwen25_soc_chat_frontend.py` 现在解析 Q25FUL2 的 `Q25CTX2` 描述符和命令段，
检查可复用 flags、范围、`CONTEXT_PATCH` 以及 `ONLINE_SOFTMAX_PV`。交互终端遇到只有包头、
缺少相对地址更新或缺少在线 Attention 命令的候选包时立即失败，不会把不完整图提交给 SoC
仿真。对应前端测试 12 项全部通过；该修改只加强软件侧保护，未宣称真实 Qwen2.5 32K 图
已经生成。

SoC Verilator 的 Qwen25 DDR 映射入口同步执行该检查。这样即使绕过 Python 交互前端直接
运行 `sim-qwen25-interactive`/`sim-qwen25-full`，不完整的 Q25FUL2 也会在启动阶段被拒绝。

### 2026-09-15：在线 Softmax/PV 的 INT16 固定点输入合同

为让 Q25FUL2 的 W4A8 注意力路径与当前量化策略一致，`ONLINE_SOFTMAX_PV` 现在同时接受
INT32 容器中的原始 FP32 数据和紧凑的 INT16 固定点数据。INT16 分支的 score 行按 8 个
元素打包，行跨度为 `ceil(length/8)*16` 字节；每个 value 行含 64 lane、跨度 128 字节。
指令元数据 bit0 选择 INT16，`[12:9]` 和 `[16:13]` 分别携带有符号 4-bit 的 2 的幂
scale 指数（-8..7），所有 group 仍在宽状态中累加，FINAL 只执行一次归一化。

该合同已经同步到 CModel inline decoder、Complex CModel validator、cmd128 assembler、
RTL inline decoder、Complex engine 和在线 Softmax/PV datapath；RTL 独立回归覆盖 raw FP32
和 INT16 INIT/FINAL，CModel 全部 44 项回归通过。它只证明算子级接口和数值转换一致，尚未
替代真实 Q25FUL2 全模型 32K 命令图验收。

### 2026-09-15：在线 Attention 尾分块有效长度贯通

32K 历史按 128-token 分块时，最后一块可能只有部分有效 token。此前
`ONLINE_SOFTMAX_PV` 只接受 `valid_length == length`，会把填充的 score/V 当作真实历史参与
归约。现将 INT16 元数据 `[8:1]` 定义为有效元素个数（零表示整块有效），并同步到 cmd128
assembler、CModel inline decoder/Complex 执行器、Complex engine 与在线 Softmax/PV RTL。
行跨度仍按 `length` 分配，循环和进度按 `valid_length` 执行，因此满块 ABI 不变，也不需要
额外的逐元素控制字段。

CModel 和 RTL 回归新增 `length=4, valid_length=3` 且尾元素为垃圾值的用例，确认尾数据不
影响状态。该修改完成 32K 分块边界的必要数值合同，但 Q25FUL2 真实全层命令图尚未生成，
不能据此宣称 SoC 32K 完整对话验收通过。

### 2026-09-15：CONTEXT_PATCH 支持在线 Attention 尾长度

为避免可复用命令图在每次 token 启动时由 CPU 重写在线 Attention 描述，`CONTEXT_PATCH`
新增 `target=online_valid_length`。该目标只作用于紧随其后的 INT16
`ONLINE_SOFTMAX_PV`，以 `runtime_valid_tokens + position_bias` 计算本块有效元素数；满块写入
零（沿用零表示完整静态长度的紧凑编码），尾块写入 1..length。AREF 的两个原有目标保持
不变，在线目标不消耗地址步进字段。

cmd128 assembler、Q25FUL2 Python/SoC/C 裸机门禁和
`npu_program_sequencer.sv` 已统一接受 target=2；sequencer 只在后继操作确为 opcode 49
时应用该 patch，非法目标、负有效长度或非在线后继会停止。RTL `program-sequencer-test`
覆盖 position=129、bias=-128 的两元素尾块，Python assembler 及 Q25FUL2 ABI 回归通过。
此改动让 128-token 分块尾部可由同一命令模板处理，但真实全层 Q25FUL2 图仍需由编译器
生成并完成 SoC 数值/语义验收。

### 2026-09-15：编译器生成 32K 可复用 Attention 分块模板

`qwen25_32k_context.reusable_ring_mask_log2()` 和
`qwen25_static_vertical_slice.reusable_tiled_attention_schedule()` 现在把 32K 环的
256 个 128-token 分块显式降为编译器计划。每个分块按
`CONTEXT_GUARD → CONTEXT_PATCH(src0_aref) → COPY_1D → MATRIX_QK →
CONTEXT_PATCH(online_valid_length) → ONLINE_SOFTMAX_PV` 排列，尾块长度由运行时
`valid_tokens` 修补；编译器不再需要为每个 position 复制整张 Attention 图。

该模板强制容量为 2 的幂，因为现有 sequencer 的环回是硬件 mask 而非通用 modulo；非 2
的幂容量仍可使用 position-specialized Q25FUL1。32K 模板单元测试检查 256 个 guard、
AREF/尾长度 patch、`-32767..-127` 的相对位置偏移和 15-bit 环 mask。它是生成真实
Q25FUL2 全层图的必要中间表示，尚未等价于 Q/K/V、24 层 block、LM head 已完成的 SoC
数值验收。

### 2026-09-15：CModel 补齐在线尾长度 patch 辅助接口

CModel 的 sequencer metadata helper 新增 `NPU_CONTEXT_PATCH_TARGET_ONLINE_VALID_LENGTH`
和 `npu_program_context_patch_apply_valid_length()`。该接口严格要求后继命令为 INT16
`ONLINE_SOFTMAX_PV`，按 `valid_tokens + position_bias` 写入 `[8:1]`，满块使用零哨兵，
非法 dtype/opcode 或非正有效长度直接报错。这样 assembler、RTL sequencer 与 CModel 的
尾块编码可以用同一组边界向量回归，而不是只有 SoC RTL 具备 target-2 语义。

CModel `make -C cmodel test` 现为 44 项、0 failures；该接口仍是命令级合同验证，不代表
真实 Q25FUL2 全层图已经生成。

### 2026-09-15：Q25FUL2 描述符记录完整环模板

新增 `for_reusable_capacity()`，让 Q25FUL2 描述符在初始运行状态仍保持
`absolute_position=0/valid_tokens=1`，同时用 `chunk_tokens=128` 和
`chunk_count=ceil(capacity/128)` 描述整段可复用 KV 环。原先复用包沿用首 token 的
`for_context()`，在 32K 容量下错误地记录为一个 chunk，容易让固件把完整命令图误判为
单块模板。Q25FUL2 builder 和裸机 runtime 现在都校验该字段；非 2 的幂容量仍由编译器
拒绝，因为硬件环回使用 mask。ABI 回归覆盖 32K 的 256 个分块。

### 2026-09-15：SoC/C++ 裸机门禁统一在线尾长度后继检查

Q25FUL2 的 `online_valid_length` patch 现在在 Verilator C++ testbench 和裸机 runtime
中都检查紧邻后继命令：必须是 INT16 `ONLINE_SOFTMAX_PV`（opcode 49，dtype code 3），并
且启用有效长度元数据。此前两处只允许 target 值或只检查 stride，可能让错误的后继命令
进入长仿真后才失败。该检查与 Python 前端、package validator 及 RTL sequencer 使用同一
cmd128 位定义；command graph 不满足合同时在启动阶段 fail-closed。

本轮 Python 90 项、CModel 44 项和 RTL program-sequencer 回归均通过。它修复了可复用尾块
控制的跨实现一致性，但不改变当前状态：真实 Qwen2.5 24 层 Q25FUL2 命令图仍需生成，
SoC 32K 数值和长对话验收尚未完成。

### 2026-09-15：编译器元数据与 Program Sequencer 保留字段对齐

`CONTEXT_GUARD`/`CONTEXT_PATCH` 是由 Program Sequencer 直接消费的 cmd128 元数据，不能沿用
普通引擎命令的 event、wait、ordered 和 command-id 头字段。assembler 现在在逻辑操作中仍保留
调度信息，但在线格式化时将这些字段清零，并保持 guard/patch marker 为 `0x01/0x02`。这消除了
Q25FUL2 命令流中 marker 被 ordered 标志覆盖、启动后才报告 `malformed metadata` 的问题。

RTL `npu_program_sequencer` 同时接受旧手写测试流使用的 `24'hff_ffff` 保留哨兵和编译器生成的
全零保留字段，因此不破坏已有控制流。assembler、Q25FUL2 ABI 和 RTL program-sequencer 回归
均通过。

### 2026-09-15：Q25FUL2 参数与运行时 KV 统一 AREF 窗口

此前 Q25FUL2 把 selector 5 的根设置在零填充 `initial_kv`，而 MQR4 RMS/A8 参数 DMA 仍通过
该 selector 访问 immutable parameter image，首个 `DYNAMIC_A8_I` 因读取错误的 M4TS 状态返回
`BAD_DESC`。现将 selector 5 统一根到 package 的 `constants`，其窗口空间按“constants →
tokenizer gap → runtime KV ring”布局；所有 ring chunk 由编译器写入对应 `kv_window`，SoC
配置 `SET_KV_WINDOW` 后即可访问。Q25FUL1 的旧 selector 语义保持不变。

KV ring 起点在 package 绝对地址上对齐 16 MiB，保证每个固定 128-token chunk 不跨 AREF 窗口。
编译器在最终包布局确定后重新绑定 ring AREF；package builder、SoC 配置和窗口审计共享同一
布局合同。该修复已通过 16 MiB 边界和 32K 结构预检，首 token 数值及长对话验收仍需真实 SoC
运行结果确认。

### 2026-09-15：32K reusable Attention 尾块寻址合同修正

修正 `qwen25_static_vertical_slice.reusable_tiled_attention_schedule()` 的 32K 模板。历史
KV 在绝对位置尚未超过 ring 容量时使用固定 layer-major DDR chunk 地址，不再错误地为每个
chunk 生成 `runtime_position + (chunk_first - (capacity - 1))` 的源 AREF patch；该表达式在
位置 0..capacity-1 无法同时得到所有历史 chunk，早期位置还会触发 RTL 的负位置拒绝。每个
chunk 仍由 `CONTEXT_GUARD(valid_tokens_le)` 跳过无效历史，尾块通过紧邻
`ONLINE_SOFTMAX_PV` 的 `CONTEXT_PATCH(target=online_valid_length, position_bias=-chunk_first)`
计算实际有效长度，当前 token 的 KV 写回继续单独使用 `dst_aref` relocation。guard 的 skip
长度同步改为覆盖 copy、QK、长度 patch 和 online 四条记录。相关 32K schedule、Q25FUL2 ABI
及 SoC 门禁回归共 24 项通过。
### 2026-09-15：Q25FUL2 启动校验改为描述符计数，避免 32K 图被 DDR 扫描拖慢

32K Q25FUL2 命令图包含 2,638,005 条 cmd128。旧的裸机初始化会从 DDR 逐条扫描整个图，首 token
尚未提交前就消耗大量周期；这不是模型计算，而是启动校验开销。编译器现在把已由 host preflight
验证的 `CONTEXT_PATCH` 和 `ONLINE_SOFTMAX_PV` 数量写入描述符原保留的两个 `u32` 字段，固件对新
包只做范围检查，旧的零计数描述符仍保留完整扫描回退。这样不改变命令 ABI、RTL 执行路径或数值
语义，只消除 Q25FUL2 的重复 DDR 读取。新增 descriptor round-trip/非法部分计数回归测试；重新
生成包并通过 SoC 结构预检后，才进入首 token 数值验证，不能把启动时间优化宣称为 SoC 32K 正确性
验收。

### 2026-09-15：在线 Softmax 参数预加载与紧凑指令路由修正

32K Q25FUL2 首 token 在命令 265 的 `REQUANTIZE_I` 处报告 `BAD_DESC`，故障地址为
`0xb3500`，对应 `full_attention_score_requant_l1`。原因是可复用 Attention 删除了位置
专用参数 DMA，却继续从该 L1 槽读取 score/softmax/context 三条参数记录。编译器现在在每层
可复用 Attention 的第一个 guard 前插入 192B `COPY_1D`，把
`full_attention_parameter_bytes_ddr` 搬到 `full_attention_parameter_bytes_l1`，并保留每层
槽位复用；新 32K 图首个 score requant 前的命令为
`full.layer0.reusable_attention.parameters`，从而保证 qrequant magic、shift 和输出 scale
均已初始化。

同时，外部描述符加载器和 scheduler 不再把紧凑 opcode 49 (`ONLINE_SOFTMAX_PV`) 当作外部
描述符；只有 opcode 48/50 以及 `MQR4_CONTINUE` 走外部 loader，opcode 49 由 inline decoder
直接处理。Complex 的在线 descriptor 保留区检查改为精确覆盖字节 `0xa0..0xab` 与
`0xaf..0xcb`，不再误把 live stats/元数据 `0xac..0xae` 判为非零。inline decoder 接受
INT16 在线尾块的零哨兵或不超过静态长度的有效长度。

验证结果：`make -C rtl program-sequencer-test`、`make -C rtl external-desc-integration-test`、
Python reusable-context/assembler 回归均通过；新包
`.work/qwen25_reusable_32k_fix_20260915/qwen25_static_full_q25ful2.bin` 结构检查通过，
Q25FUL2 KV 容量为 32768、上下文 patch 86064、online Softmax/PV 86352。6M 周期 SoC 预检
已越过原命令 265 且无 `BAD_DESC`，但尚未完成首 token，长跑日志为
`.work/logs/qwen25_soc_first_token_32k_fix_long_20260915.log`。

### 2026-09-15：SoC NPU 外部中断接入应用 trap hook

32K 首 token 在参数 DMA 修复后不再报错，但 RV64 CPU 停在 `WFI`，程序计数器保持在
`0x800014e8`，最后一个完成任务后没有继续提交下一段命令。检查发现平台已经使能 PLIC
source 12 和 machine-external IE，却仍使用 BSP 的弱符号
`machine_external_interrupt_handler()`；该默认处理函数只打印信息，没有调用
`npu_soc_npu_irq_dispatch()`，因此 `npu_irq_sequence` 永不递增，`launch_and_wait()` 永久等待。

现将 machine-external mcause 常量公开在 `npu_soc_platform.h`，并在
`qwen25_static_full_chat.c` 提供应用级 trap hook，统一由平台层读取 `IRQ_STATUS`、清除设备
中断并更新等待 ticket。这样 CPU 不再轮询大段 MMIO，NPU 程序完成中断可驱动后续命令提交；
该改动只影响 SoC 软件路径，不改变 Q25FUL2 命令 ABI。

### 2026-09-15：处理 LSC 完成脉冲与外部中断竞争

单 token SoC 预检进一步确认：NPU 程序完成时 `program_done_i` 是一个脉冲，而
`IRQ_STATUS.DONE` 为粘滞位。外部中断处理函数清除粘滞位后，CPU 读取
`PROGRAM_STATUS` 可能已经看不到 `DONE`，导致驱动误判为“仅任务完成”并再次进入
`WFI`，即使 `program_state=IDLE` 且 `program_submitted_count ==
program_completed_count` 也不会返回。

平台等待函数现将“DONE 中断 + submitted/completed 非零且相等”作为与
`PROGRAM_STATUS.DONE` 等价的完成条件；计数相等本身证明 sequencer 没有未完成命令，
不再依赖 SoC 桥上可能滞后的 busy 位。任务级 DONE 在计数未收敛时继续等待。该修正保持中断驱动和 UART/NPU 重叠路径，不增加每个命令的轮询 MMIO，
也不改变硬件寄存器 ABI。

### 2026-09-15：LSC 完成计数沿锁存与 PLIC 链路回归

部分 sequencer 实例在最后一条命令完成后不会产生可观察的 `program_busy` 下降沿，
因此仅用 busy 边沿仍可能漏掉 DONE。本轮在 LSC 中增加 `program_completed_count` 的
前一拍寄存器：当 completed 非零、且与 submitted 相等，同时本拍 completed 发生变化时，
直接置位粘滞 `IRQ_STATUS.DONE`。它与原有 `program_done_i` 上升沿和 busy 下降沿并存，
不会在空闲期间重复触发；软件仍通过写 `IRQ_STATUS` 清除粘滞位。

使用 DDR timing model 的 Q25FUL2 单 token SoC 诊断重新构建通过（Verilator `-O3`、C++
`-flto`、32 路构建）。运行日志
`.work/logs/qwen25_soc_irq_diag_lscfix_run2_20260915.log` 显示：

* `npu_irq_high_cycles=1518`，`plic_irq_high_cycles=1518`，表明 NPU 输出到 PLIC 输入未丢电平；
* CPU 采到 `mcause=0x800000000000000b`（machine-external interrupt），外部中断采样计数为
  `2466449`（该计数包含 CPU 在 trap/返回路径上保持的 mcause，不能作为中断次数）；
* 本次随后在 token 校验步骤 `13` 以 `rc=5` 结束，属于模型输出 token 越界，和中断链路无关。

因此 PLIC/CLINT/CPU 外部中断链路已在 SoC 仿真中确认可达；长对话语义和性能仍需单独验收。

独立的 Q25M4S1 SoC 回归也通过：使用已有线性 fixture（避免当前工作区中无关的 fixture
重新生成器计数变更）运行
`.work/soc_qwen25_mqr4_obj/Vtb_npu_rv64_soc_chat`，结果为
`SOC_QWEN25_MQR4_PASS commands=15 outputs=17 cycles=4583`，进程返回码为 0。该用例通过
同一 `npu_soc_npu_irq_enable`、trap hook 和 `npu_soc_npu_irq_wait_program`，说明中断完成后
可以正常返回软件，而不是只在 Qwen 失败路径上触发。

### 2026-09-15：修正 Q25FUL2 输出 token L1 地址

Q25FUL2 的命令图将流式 LM-head 的 Argmax 结果写入 `0xe0000`，而可复用包构建器仍沿用
Q25FUL1 的标量接口默认值 `0x17fc0`。裸机因此读取了旧槽位中的随机数据，表现为 token 越界
（此前观测值为 `3537711027`，词表上限为 `151936`）。现将 `build_reusable_context_package()`
的默认 `output_token_l1` 改为与 `ARGMAX_RESULT_L1` 一致的 `0xe0000`，Q25FUL1 的旧默认值
保持不变，并增加包构建回归测试锁定该 ABI。

用修正后的 Q25FUL2 包重新运行 DDR SoC interactive 单 token 测试，结果为
`VERILATOR_SOC_QWEN25_CHAT_PASS`，输出 token `0` 在词表范围内，程序周期 `152407`，仿真周期
`222337`。这修复了启动阶段的 token 越界和终止链路；token 语义仍需与 CPU/Python teacher
进行对照，不能把合法 token 视为模型精度验收通过。

### 2026-09-15：修正通用 RV64 trap entry 的 PLIC 外部中断分派

通用 `soc/sw/bsp/trap_entry.S` 仍按 RV32 保存寄存器，并以 `mcause[31]` 判断中断。RV64
下 machine-external cause 为 `0x800000000000000b`，因此 bit31 检查会把外部中断误判为异常；
同时直接用完整 `mcause` 左移索引向量表，会把中断标志位带入地址计算。NPU 专用
`npu_smoke_startup.S` 不经过该入口，但普通 SoC/RTOS 启动路径仍会受影响。

现将 trap frame 按 `__riscv_xlen` 选择 `sd/ld` 或 `sw/lw`，RV64 使用 256 字节、RV32 使用 128 字节的完整寄存器帧；中断位检查改为 bit63（RV32 保留 bit31），向量索引先掩码 `mcause[6:0]`。同时保留
32 位构建兼容的指针加载指令。交叉编译验证：

```text
riscv64-unknown-elf-gcc -march=rv64im_zicsr ... -c trap_entry.S  -> PASS
riscv64-unknown-elf-gcc -march=rv32im_zicsr ... -c trap_entry.S  -> PASS
```

该修正使 PLIC→CLINT→CPU trap entry 的位宽和向量分派与 RV64 SoC 配置一致，不改变 NPU
寄存器或中断 ABI。

通用 BSP 的弱符号 `machine_external_interrupt_handler()` 也改为调用 `plic_dispatch()`。
因此普通应用无需各自重复实现外部中断分派；需要读取设备粘滞状态并快速确认完成的应用仍可
提供同名强符号覆盖（Qwen SoC 路径即采用该方式）。RV64 交叉编译通过。

### 2026-09-15：完整保存 CPU 陷阱上下文并保护非法 cause

上一版通用 trap entry 虽已修正 RV64 的 `mcause[63]`，但仍只保存 `x1/x5-x7/x10-x17/x28-x31`。
PLIC 外部中断进入 C 处理函数后会使用其它 caller/callee-saved 寄存器，返回时可能破坏被打断的
CPU 上下文，长对话中表现为偶发跳转或状态损坏。现将陷阱帧改为按 XLEN 保存 `x1..x31` 和
`mepc`：RV64 使用 256 字节、RV32 使用 128 字节；`sp` 原值在释放帧后从 slot 2 恢复，避免把
陷阱帧指针误当作任务栈指针。向量分派在掩码 cause 后增加 0..26 边界检查，未知异常进入既有
`handle_exception_unknown`，不会越界跳入向量表。

RV64/RV32 交叉汇编均通过（`-march=rv64im_zicsr_zba_zbb_zbs_zbc` 与对应 RV32 配置），生成的
指令分别使用 `sd/ld`、`sw/lw`，且 RV64 仍以 `srli ...,0x3f` 识别 machine-external interrupt。
该修正只增加通用中断入口的保存开销，不改变 PLIC 寄存器和 NPU 中断 ABI；它保证普通 CPU 应用在
PLIC 中断返回后继续执行原上下文。

### 2026-09-15：修复 PLIC AXI 独立 AW/W 通道配置

PLIC 顶层原先在 `S_AXI_WVALID` 到达时直接使用当前或上一拍的 AW 地址；AXI 协议允许 W
先于 AW，因而这种时序会把使能/优先级写入旧地址，造成中断偶发无法使能。现为地址和数据
各增加一个单项保持寄存器，只有两者均握手后才产生一次 `plic_wen`，并在该完成点返回 B
响应。AW→W、W→AW 以及同拍到达均保持同一寄存器写语义。

新增的 RTL 回归以 iverilog 驱动两种顺序配置 PLIC：先写 source 12 优先级，再以 W 先于 AW
写 `INT_EN[12]`，拉高中断源后得到 `PLIC_SPLIT_PASS irq_valid=1`。Verilator lint 通过；剩余
未使用 AXI 属性信号属于 PLIC 单拍寄存器接口既有告警，不影响功能。该改动与前述 RV64 trap
完整上下文保存一起，闭合了 CPU→PLIC→CLINT→trap 的配置和返回路径。

### 2026-09-15：PLIC 数据宽度显式收窄

SoC AXI 数据总线为 64 bit，而 PLIC 寄存器实现为 32 bit；保持寄存器现在显式取低 32 bit
数据和低 4 bit 写字节使能，读回则显式零扩展到 SoC 总线宽度。这样既符合 PLIC 地址空间的
32-bit 寄存器定义，也消除了集成 lint 中新增的隐式截断/扩展告警。

### 2026-09-15：修复 RV64 窄存储的 AXI 车道对齐并归一化 PLIC 写入

RV64 CPU 的字节/半字/字存储会依据地址低位把 `WSTRB` 放到 64-bit AXI 的对应车道，
`exu_lsu` 同步将 `WDATA` 左移到同一车道。此前只修正了 CPU 侧 `WDATA`，PLIC 顶层仍截取
低 32 bit/低 4 bit，导致地址位于车道 4..7 的优先级字节写入被截成零。现将 PLIC 的 AW/W
保持寄存器扩展为完整 SoC 数据宽度，并在 AW、W 均到达后按地址低 3 位将数据和字节使能右移
归一化到内部 32-bit PLIC 端口；寄存器地址保持原字节地址，因此 `0x100c` 的高车道写仍更新
`priority[12]`。

新增 64-bit AXI 高车道和 W-before-AW 回归，验证优先级 `int_pri[12]` 以及 `INT_EN[12]` 均可
正确写入（`PLIC_LANE_PASS`）；SoC integration lint 通过。该修正闭合了 RV64 窄存储→AXI
车道→PLIC 寄存器的实际数据路径。

### 2026-09-15：SoC NPU 程序完成等待的电平兜底

SoC 平台的 NPU 完成中断是粘滞状态，而 `PROGRAM_STATUS.DONE` 在中断应答后可能已经回落。
`npu_soc_npu_irq_wait_program()` 现同时检查单调递增的 `submitted_count/completed_count`；
正常程序在提交计数变化且两者相等时立即结束。对于没有新增提交计数的空程序，则要求计数器
相等连续采样 256 次后结束，避免寄存器桥在启动瞬间返回旧的空闲值而提前返回。该条件保留
异常状态检查，不改变 NPU 中断寄存器 ABI。

远端使用修正版软件重新构建并通过 `sim-smoke`：`SOC_NPU_AOT_PASS`、`SOC_NPU_SMOKE_PASS`，
验证 CPU→PLIC→NPU 中断链路。带 DDR 时序模型的 32K 上下文交互回归已在后台启动，日志为
`.work/logs/qwen25_soc_32k_irqfix_one_token_20260915.log`；截至记录时已运行至
6,000,000 周期并持续提交/完成程序，首 token 尚未结束，完整性能结论待后台任务完成后更新。

### 2026-09-15：PROGRAM_STATUS 完成/错误标志改为软件 W1C 粘滞位

此前 `PROGRAM_STATUS[2:1]` 直接反映 sequencer 的 `program_done_i/program_error_i`，这些信号
可能只有一个时钟周期；CPU 或 PLIC 桥在应答中断后再次读取时，完成标志已经消失。现由 LSC
增加 `program_done_latched_q`、`program_error_latched_q` 和错误状态寄存器：检测到完成或错误事件
后保持状态，直到 CPU 向 `PROGRAM_STATUS (0x0318)` 的对应位写 1 清除。`busy` 仍反映当前执行
状态，`error_status[15:8]` 在错误清除时一并清零；计数器和 IRQ_STATUS 的既有 W1C 语义不变。

驱动新增 `npu_drv_program_status_ack()`，`npu_soc_npu_irq_enable()`、`npu_soc_npu_irq_arm()`
和 `npu_soc_npu_irq_disable()` 在软件侧显式清除旧的 DONE/ERROR，避免上一轮粘滞标志使下一轮
程序提前返回。LSC smoke 新增“完成脉冲撤下后仍能读到 DONE、写 1 后清零”的回归检查；该改动
保持中断由 CPU 读取原因并主动应答的设计。

### 2026-09-16：标量 Matrix A/B 对齐 beat 缓存，降低重复 L1 读取

矩阵 Scalar 兼容路径原来按单个元素推进地址，但 L1 接口每次返回完整 64-bit beat；连续的
INT8/INT16 元素会反复请求同一 beat。现为 A、B 各增加一个一项对齐 beat 缓存：外部响应成功后
记录 `{地址[63:3],3'b000}` 和数据，后续同 beat 请求直接在 `RSP` 状态消费，不再占用 L1 请求/响应
握手；每个 descriptor 开始时清空缓存，避免不同 tensor 之间复用旧数据。跨 beat 的元素仍沿用原有
地址校验，不改变 INT4/INT8/INT16 的数据解释和错误路径。

强制重编译验证结果：`make -C rtl engine-test` 通过；矩阵流 12 个混合任务在放宽诊断门限后
`accepted=12, dispatched=12, done=12` 且所有任务间调度间隙为 0。相同工作负载的输入 L1
统计从基线 `reads=132096` 降为 `reads=74752`（减少 57344 次，43.4%），`wait=0` 保持不变；
执行窗口从约 `1,135,796` 降到 `1,021,108` 周期（减少 10.1%）。原严格 `1,010,000` 周期门限
仍差 11,108 周期，因此没有用放宽门限宣称达标；瓶颈已经从重复访存转为 Scalar 共享 PE 的
逐 MAC 控制/响应开销，后续应评估批量 uop 或直接复用阵列的多 lane 归约。

### 2026-09-16：缓存命中旁路，消除 Scalar A/B 读状态气泡

在上一项 beat 缓存基础上，命中时不再从 `ST_A_REQ/ST_B_REQ` 先进入对应 `RSP` 状态再等待一拍，
而是在 `REQ` 周期直接把缓存数据送入 datapath 捕获寄存器，并分别转入 `ST_B_REQ`、`ST_MAC_MUL`。
只有未命中请求才使用原有 L1 响应握手；外部响应、错误状态、跨 beat 校验和 descriptor 边界失效逻辑
保持不变。该修改针对控制气泡，不增加新的乘法或存储端口。

严格原门限回归 `make -C rtl matrix-stream-test` 通过：`accepted=12, dispatched=12, done=12`，
所有任务间 gap 均为 0；执行窗口由缓存版的 `1,021,108` 降为 `963,764` 周期，低于
`1,010,000` 门限并留出约 4.6% 裕量。L1 统计保持 `reads=74752, writes=1024, wait=0`，
说明本轮收益来自消除本地控制气泡而不是改变数据一致性。`make -C rtl engine-test` 同样通过。

系统级 `make -C rtl system-test` 已同步更新 INT16 Scalar 的请求计数断言（28→20），并验证
`TB_STATIC_PROGRAM`、INT16 结果、PLIC/LSC 任务状态和 AXI 读写检查均通过。

### 2026-09-16：SoC ChatML 前端增加无 Jinja2 回退

本机运行 `qwen25_soc_chat_frontend.py` 时，Transformers 的
`apply_chat_template()` 因环境未安装 `jinja2` 在首个 prompt 前直接退出，导致 SoC
交互终端无法发送任何 UART token。前端现在在该特定 ImportError 下按 Qwen2.5
`tokenizer_config.json` 的无 tools 模板生成相同的 `<|im_start|>role`、`<|im_end|>` 和
`assistant` generation prompt，并通过 tokenizer 的 `encode(..., add_special_tokens=False)`
得到 token delta；有 Jinja2 时仍优先使用官方模板，其他 ImportError 继续抛出。新增单元测试
覆盖回退文本和持久上下文容量逻辑。

`python3 -m unittest soc.tools.test_qwen25_soc_chat_frontend` 通过（16 tests）。修复后 SoC
交互冒烟已能进入 `SOC_QWEN25_CHAT_INPUT_READY` 并启动 NPU 程序；使用现有 reusable 包时
随后暴露的是包与当前 RTL 的运行时契约问题（旧包返回 `PROGRAM_FAIL` 或无效 token），不再
是前端依赖错误。该结果说明 UART/ChatML 启动链路已闭合，但不能据此宣称完整 SoC 对话验收。

### 2026-09-16：MQR4 列索引比较显式扩展

MQR4 控制器在列索引（5 bit）与 descriptor 的 32-bit 列数比较时，原写法依赖隐式扩展，
Verilator 会为多个 `always_ff/always_comb` 分支报告 `WIDTHEXPAND`。现将比较表达式显式
扩展到 32 bit，保持寄存器写回和数组索引宽度不变；仅修正比较的表达式宽度，不改变调度、
握手或计算时序。`make -C rtl matrix-stream-test` 重新编译并通过，执行窗口仍为
`963764` 周期、`accepted=12, dispatched=12, done=12`、L1 `wait=0`。该修正消除了
MQR4 列比较相关告警；SoC 级构建中 Alkaid 互连和少数 MQR4 地址/计数赋值的既有宽度告警
仍需后续按信号语义逐项收敛。

随后将 MQR4 的输出进度、地址增量和 beat 计数表达式也统一为显式 20/32/64-bit 宽度，
避免为消除比较告警而引入隐式截断。矩阵流回归再次通过，功能和 `963764` 周期窗口保持不变；
SoC chat 重建仍成功，剩余告警仅来自未修改的 Alkaid CPU/互连及测试台连接。

### 2026-09-16：修正 SoC Chat 主机命令字段顺序

交互链路分为两层：主机仿真器接收 `T maximum_new_tokens input_count ids...`，再转换成
裸机程序读取的 `T input_count maximum_new_tokens ids...`。前端新增的命令序列化器明确保留
主机层顺序，避免把裸机顺序直接写回主机协议；单元测试覆盖 `T 7 3 10 11 12` 的编码。
这样可避免 30 个 prompt token 被误当成生成上限，或被仿真器判为 trailing data。17 项前端
单测通过。使用现有 32K 包的首轮测试已越过 ChatML/UART 协议并进入 NPU 程序，但该历史包
在当前 RTL 上仍于 Matrix/Complex 命令阶段返回 `PROGRAM_FAIL`，需要重新导出与当前 MQR4
descriptor 合同匹配的包后才能进行 SoC 语义验收。

### 2026-09-16：粘滞 DONE 等待提交/完成计数一致

SoC 交互首 token 使用新导出的 Q25FUL2 32K reusable 包时，旧的等待逻辑会在看到
`PROGRAM_STATUS.DONE` 后立即返回。该状态位按设计是粘滞的，而命令仍可能在 scheduler 中
排空；一次复现为 `commands=2637695 raw=3 submitted=274 completed=266`，固件因此把尚未
完成的程序误报为 `PROGRAM_FAIL`。`npu_soc_npu_irq_wait_program()` 现在只有在 DONE 与
submitted/completed 计数一致后才结束，异常状态仍立即返回，避免中断到达早于最后命令完成
造成假失败。新逻辑已重新编译进 `qwen25_static_full_interactive`，并在本机启动带 DDR
时序模型的首 token 后台烟测：
`.work/logs/qwen25_soc_chat_newpackage_irqwaitfix_20260916_long.log`。
该长测仍需等待真实 2.6M 命令图排空，当前只确认协议和程序启动阶段，不将其等同于完整
对话或 1.9 token/s 验收。

同一包绕过 ChatML 前缀、直接向仿真器发送单 token `T 1 1 151643` 做了快速回归，结果为
`SOC_QWEN25_CHAT_TOKEN ... program_cycles=152474`、`SOC_QWEN25_CHAT_TURN_END ...
wall_cycles=182604`，最终 `SOC_QWEN25_CHAT_PASS`，未再出现计数不一致的假失败。该用例
确认新的等待逻辑能正常处理完整提交/完成计数；输出 token 仍是占位图上的 `0`，不能作为
量化语义正确性或长上下文性能结果。完整 30-token ChatML 输入和后续生成仍在后台长测中。

后台完整 ChatML 首轮随后完成：30 个输入 token 加 1 个生成 token 在 DDR 时序模型下
得到 `npu_cycles=13644055`、`wall_cycles=13822762`，短上下文折算约 7.23 token/s，
且没有 DMA、Matrix、Complex 或程序计数错误。生成 token 为 `64006`，按 Qwen tokenizer
解码为 `outlaw`，与“你好”的浮点参考响应不一致；因此本次结果只证明 SoC 计算链路和
性能计数闭合，数值/量化包仍未通过首 token 语义门禁。原始日志为
`.work/logs/qwen25_soc_chat_newpackage_taskslots8_20260916.log`。

同时收紧无中断回退条件：只有已经观察到本次程序提交计数变化时，连续空闲采样才可作为
完成依据；计数仍停留在启动基线时继续等待，避免 NPU 尚未接收命令就被误判成功。

### 2026-09-16：IRQ_STATUS 粘滞标志覆盖独立错误电平

LSC 的 `IRQ_STATUS[2:0]` 和 `PROGRAM_STATUS.DONE/ERROR` 采用设备置位、软件写 1 清除
（W1C）的语义；完成或错误源撤销不会自动清除状态。检查中发现 sequencer 的 `error_o`
若在 `program_done_o` 脉冲之后才出现，原逻辑虽然保存了 `PROGRAM_STATUS.ERROR` 和错误码，
但可能没有置位 `IRQ_STATUS.ERROR`，导致 PLIC 看不到该终止原因。现对 `program_error_i`
上升沿同步置位错误 IRQ，仍用延迟副本避免软件 W1C 后因旧电平重复触发；同一周期的新事件
仍优先于 W1C 清除。

LSC/CRG/WDT smoke 新增两类检查：完成源撤下后 `irq_done` 继续保持，写 `IRQ_STATUS=1`
后才释放；独立错误电平同样保持，写 `IRQ_STATUS=4` 后才释放。定向可执行文件
`rtl/.work/rtl_verilator/control_lsc_crg_wdt/Vtb_lsc_crg_wdt_smoke` 通过，输出
`PASS: LSC registers/fault/reset, CRG and WDT signature=0`。本次仅涉及状态/中断语义，
不改变任务调度、数据通路或性能计数。

### 2026-09-16：Q25FUL2 参数窗口扩展到完整 1 MiB L1BUF

Q25FUL2 reusable 命令图把每层量化参数分散放在 L1BUF，首个可复用 `REQUANTIZE` 记录地址为 `0xB3500`。SoC Chat 固件原先把 `NPU_DRV_REG_PARAM_L1_LIMIT` 固定为 `0x10000`，会在硬件执行前拒绝合法的高地址参数访问。现将软件边界与 1 MiB 物理 L1BUF aperture 对齐为 `0x100000`；这只放宽地址检查，不改变指令格式、参数布局或 NPU 数据通路。

改动提交为 `fe49873`。使用 `/media/proj_tmp/Transformer_NPU/.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k/qwen25_static_full_q25ful2.bin` 重新构建 `qwen25-soc-chat-build`，RV64 GCC 和 Verilator 均通过；静态运行时、可复用上下文 ABI、token 导出测试共 29 项通过。旧的 876 MiB 候选包仍会在输出阶段产生无效 token，不能作为验收包；881 MiB 的 32K 包已越过首轮参数加载并进入连续 token 输入，完整首 token 结果仍在运行中。

### 2026-09-19：修正 MQR4_INLINE REDUCE 的终止标志

远端 DDR SoC 首 token 验证使用重新导出的 32K Q25FUL2 包时，首个压缩 REDUCE 命令返回
`engine=2, opcode=0x47, status=BAD_DESC`。诊断确认 descriptor 的版本、L1 地址、profile
大小和数值配置均有效，失败来自 MQR4 控制器的 `RED_CHECK`：全局 reduction 要求 descriptor
同时标记 `first` 和 `last`，而 `npu_external_desc_loader` 原先只在 tile 列数等于完整 N
时置 `last`，对多 tile Linear（例如 N=896）错误生成了 `first=1,last=0`。

现在 field 55 的 REDUCE 内联描述符固定生成 `phase_flags=2'b11`；FINAL 仍按照 tile 是否覆盖
完整 N 维度生成 `last`，保持后续 FINAL/CONTINUE 的分片语义。调度器外部描述符集成回归通过，
包括 field 55 REDUCE、FINAL 和 field 56 Dynamic-A8 的无额外 descriptor MIF 读取检查。远端
SoC 使用 `/usr/bin/riscv64-unknown-elf-gcc` + Picolibc、Verilator `-O3 -flto` 重新构建完成，
当前 32K DDR 语义测试已进入首轮输入 token 的长计算阶段；日志：
`.work/logs/qwen25_soc_32k_semantic_remote_20260919.log`（远端工程同路径）。

### 2026-09-19：SoC Chat 前端按 token 序号去重镜像 UART 记录

远端 32K DDR 仿真显示，SoC UART 会偶发镜像已经完成的控制/遥测行。`READY`、
`INPUT_READY` 等控制行已有重复保护，但 Chat 前端此前只按 token 数值追加记录；当模型连续
输出相同 token 时无法区分合法重复与镜像重复，导致一条真实 token 被追加两次，后续上下文和
中文解码立即偏移。前端现在同时校验固件输出的 `index` 字段：序号小于当前期望值的记录只
视为镜像并丢弃，跳号则立即报协议错误；相同 token 但序号递增仍正常保留。新增单测覆盖镜像
去重、合法相同 token 和跳号失败三种情况，20 项前端单测通过。该修复已同步到远端，新的
首 token 回归日志为 `.work/logs/qwen25_soc_32k_dedup_first_token_20260919.log`；需待长
仿真完成后再评价量化语义与性能，不把前端去重本身视为模型精度通过。

### 2026-09-19：允许有序 EVENT_REARM_RANGE 延迟到前驱完成

32K DDR SoC 首 token 在上下文位置 107 首次触发 `EVENT_REARM_RANGE` 时返回
`engine=0, opcode=8, status=BAD_DESC`。命令 238 的有序 rearm 用于复用前一轮事件槽位；
它被 scheduler 接纳时，生产者事件仍可能处于 `PENDING`，消费者也可能仍停在该事件上。旧的
接纳检查把“非 SUCCESS/ERROR”或“存在 live waiter”直接视为资源冲突，于是有序前驱屏障尚未
生效就把合法命令拒绝为 `BAD_DESC`。

现在接纳阶段只拒绝非法事件编号和 `FREE` 事件；`PENDING`/live waiter 由 ordered predecessor
mask 延迟到执行阶段处理，待前驱任务排空后再访问事件表并完成 rearm。该修改不改变普通
`SIGNAL` 的冲突检查，也不放宽运行阶段对事件终态的校验。远端使用 32 线程完成 SoC
Verilator 重编译，日志为
`.work/logs/soc_qwen25_interactive_build_rearm_fix_20260919.log`；外部 descriptor 回归
`TB_EXTERNAL_DESC_SCHEDULER_INTEGRATION_PASS`，日志为
`.work/logs/rtl_external_desc_rearm_fix_20260919.log`。

带 DDR 时序的 32K 首 token 回归已重新启动，日志为
`.work/logs/qwen25_soc_rearm_fix_first_20260919.log`。该回归仍在长时间运行，只有看到
`SOC_QWEN25_CHAT_TOKEN`、`SOC_QWEN25_CHAT_TURN_END` 且无 `SOC_NPU_FIRST_TASK_ERROR` 后，
才将 SoC Chat 判定为通过。
# 2026-09-19：静态 SoC LM Head scale correction 对齐（已判定不足）

32K DDR SoC 端到端首 token 复核使用 Q25FUL2 包
`.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k/qwen25_static_full_q25ful2.bin`。
完整 30-token ChatML 输入可以执行到结束，但输出 token `2480`（“ full”），没有匹配
CPU/Python AWQ 参考 token `108386`（“你好”）。因此该包不能作为 SoC 正确性或性能通过
记录；远端原始日志为
`.work/logs/qwen25_soc_q25ful2_reexport_first_20260919.log`。

对照 CPU v26 导出流程后定位到静态 compositor 的量化合同缺口：CPU 路径已经对 LM Head
逐输出通道 MQR scale 应用 `transformer_npu.qwen25_lm_head_scale_correction.v1` 的
per-vocabulary multiplier，而 `qwen25_static_full_token.py` 从 composition 生成 MQR
参数时没有接收该 profile。Decoder 和 LM Head 的 W4 code/zero point 本身不应重编码；缺少
scale correction 会改变接近 logits 的相对排序，表现为 SoC 首词错误。

本轮给 `qwen25_awq_compositor.py` 增加 `--lm-head-scale-correction`。它校验 NPZ 格式、
词表大小、有限正 multiplier，并只修改 LM Head 的 per-output-channel scale；composition
输出记录 correction 格式、SHA-256 及 code/zero 不变声明。新增单元测试确认 correction
不会改变 W4 codes/zero points，只按列乘 scale。实际复核中，校正 profile 已确实写入
composition（`source.lm_head_scale_correction.applied=true`，profile SHA-256 为
`79b29a3cc72d48934b9fdbe8f9e25fc4fab4ae63642e0a9f978b7beeb884ef2e`），重新导出的 Q25FUL2
包为 `qwen25_static_full_q25ful2_32k_v26/qwen25_static_full_q25ful2.bin`，SHA-256 为
`2322215d6915e1bfad675865ff0fdab482830fd8c81af29c88be463dd43cabdd`。带 DDR 时序模型的
SoC 首 token 日志 `.work/logs/qwen25_soc_q25ful2_v26_correction_first_20260919.log`
仍输出 `token=2480`（解码为 ` full`），而 Python/AWQ 与已验证的完整 prompt CModel 均应
输出 `token=108386`（`你好`）。因此仅补 LM Head per-vocabulary scale 不能修复 Q25FUL2；
该 Q25FUL2 包仍不得作为正确性或性能基线。

为隔离 MQR4 可复用图之外的 SoC/RTL 链路，正在使用已经通过 CModel 数值门禁的旧 MQR3
完整 prompt 命令流构造临时 Q25FUL1 诊断包。该包保持 selector 1/2/3/4/5 的物理基址和
W4 参数原样，只重做包头、位置表和文件布局；它不是发布包，也不宣称支持可变上下文。SoC
前端已接受该包并进入 30-token ChatML 前缀执行，完成后以首 token 是否为 `108386` 作为
RTL/SoC 链路的二分判据。若该诊断包通过，后续修复范围限定为 MQR4 reusable 编译器/运行时
合同；若仍失败，再检查 SoC 地址映射或硬件执行路径。

### 2026-09-20：本机 SoC Chat 完成条件修正与首 token 核验

本机 CModel 先使用同一份旧 MQR3 完整 prompt 诊断包完成了 30-token ChatML 前缀和 1 个
 decode position 的回归：日志 `.work/logs/qwen25_cmodel_static_prompt_local_correctness_20260920.log`
记录首个生成 token `108386`（`你好`），下一个 token `37945`（`！`），并以
`QWEN25_STATIC_PROMPT_CMODEL_PASS` 正常结束。

SoC Chat 原先在 `PROGRAM_STATUS.DONE` 粘滞且前缀批次恰好排空时提前返回。遥测曾记录
`program_submitted=3968, program_completed=3960, task_occupancy=8`，此时仍有 8 个任务在
流水线中，应用已经开始读取输出，导致错误 token `0`。直接在中断返回后忙轮询状态又会占住
CPU/APB，阻止剩余 NPU/DDR 请求推进。

现在新增 `npu_soc_npu_irq_wait_program_count()`，由中断等待函数在 `WFI` 期间持续检查，只有
本次 launch 的 submitted/completed 计数都达到 `command_count` 且相等时才返回；旧的无计数 API
保留给其他裸机程序。`qwen25_static_full_chat.c` 已切换到该接口，避免读取未排空的 argmax。
修改后的裸机镜像和 Verilator 12-thread 本机功能镜像均已编译通过。完整 54,366-command
首轮仍在本机后台运行，当前计数修复版日志为
`.work/logs/qwen25_soc_prompt_q25ful1_countfix_local_20260920.log`（旧进程日志
`.work/logs/qwen25_soc_prompt_q25ful1_wait_count_telemetry_local_20260920.log` 仅作历史记录）；在出现
`SOC_QWEN25_CHAT_TOKEN` 且 token 为 `108386` 之前，不将 SoC Chat 宣称为正确性通过。

同日另以本机交互前端直接启动 Q25 v26 CModel 包
`.work/qwen2_5_0_5b_int4/qwen25_mqr4_v26_nihao_scale_correction_reexport.npu`，输入“你好”
后日志 `.work/logs/qwen25_cmodel_chat_v26_nihao_local_20260920.log` 输出 `Qwen> 你好`。
这确认 CModel Chat 的当前包能够给出正确首轮文字；该短测试没有作为 SoC 性能或长上下文
验收依据。

### 2026-09-20：切换本机仿真并复核 CModel/SoC Chat

后续仿真固定在本机执行。CModel 交互回归使用
`.work/qwen2_5_0_5b_int4/qwen25_mqr4_v26_nihao_scale_correction_reexport.npu`，命令输入
“你好”后，日志 `.work/logs/qwen25_cmodel_chat_v26_nihao_local_20260920_long.log` 给出
`Qwen> 你好`；同一模型的静态 prompt + decode 回归
`.work/logs/qwen25_cmodel_static_prompt_local_correctness_20260920.log` 记录
`108386`（“你好”）和 `37945`（“！”），并以 `QWEN25_STATIC_PROMPT_CMODEL_PASS` 结束。
因此 CModel Chat 当前本机首轮文字已通过。

SoC Chat 使用本机 Verilator/DDR 时序模型和本地构建镜像，输入同为“你好”。短跑日志
`.work/logs/qwen25_soc_q25ful2_dma_debug3_local_20260920.log` 在 15M 周期到达超时，
没有输出 token；DMA stream 在 10M 周期仍处于合法的部分 burst 传输状态，随后程序计数继续
增加，不能把该超时误报为永久死锁。为确认完整 Q25FUL2 图的首 token，已启动 100M 周期本机
后台长跑，日志为
`.work/logs/qwen25_soc_q25ful2_full_first_token_local_20260920.log`，标准输出为
`.work/logs/qwen25_soc_q25ful2_full_first_token_local_20260920.stdout`。在该长跑产生
`SOC_QWEN25_CHAT_TOKEN` 且与 CModel/Python 参考一致前，SoC Chat 仍标记为**未通过**；已有
的 Q25FUL2 旧结果 `token=2480`（“ full”）仍是量化/静态图不一致证据，不能作为正确输出。
本轮只增加了临时 DMA/AXI 观测后即恢复测试平台源码，未把诊断信号带入功能 RTL。

随后复核多轮 SoC 等待逻辑时发现，`submitted_count`/`completed_count` 是跨 launch 累计计数，
而原计数等待只比较 `command_count` 本身。第一轮之后，旧总数可能已经大于下一轮的命令数，
使第二轮在首条指令进入 sequencer 前就满足完成条件。`npu_soc_npu_irq_arm()` 已保存本轮
基线，等待条件改为 `baseline + command_count`，并保留累计计数溢出保护。交互裸机镜像以
`-O3 -Werror` 重新编译通过；该修复需要用新镜像重新跑完整 SoC Chat，不能用旧进程的结果
代替多轮验收。

### 2026-09-20：本机 CModel/SoC Chat 核验状态

同一轮本机核验中，CModel 已完成静态 prompt 和 decode position：
`.work/logs/qwen25_cmodel_static_prompt_local_correctness_20260920.log` 记录首 token
`108386`（“你好”）、下一 token `37945`（“！”），并输出
`QWEN25_STATIC_PROMPT_CMODEL_PASS`；交互 CModel 日志
`.work/logs/qwen25_cmodel_chat_v26_nihao_local_20260920.log` 也输出 `Qwen> 你好`。
SoC 前端和 32K 包检查单元测试共 24 项通过。

SoC 使用本机 Verilator 12 线程、DDR 时序模型和计数修复后的镜像运行，日志为
`.work/logs/qwen25_soc_prompt_q25ful1_countfix_local_20260920.log`。截至记录时已推进到
`130000000` 周期，`program_error_status=0`，但尚未出现 `SOC_QWEN25_CHAT_TOKEN`，因此 SoC
尚未判定通过。该诊断包是 31-position Q25FUL1 图，manifest 的总命令数为 `2890626`；当前
约每 10M 周期耗时 280 秒，完整 ChatML 前缀预计超过 40 小时。该长跑仍保留在本机后台，
但其耗时说明后续必须改为可复用/流式 position 图或提供短图 RTL 冒烟入口，不能用它作为
当前性能达标证据。

### 2026-09-20：本机重新导出 32K Q25FUL2 并启动 SoC Chat 回归

为避免继续使用 9 月 16 日的旧包，本机在 `tf_2_18` 环境按当前
`qwen25_awq_w4a8_composition_v8_perchannel_head` 重新导出可复用 32K 包。新包为
`.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k_local_20260920/qwen25_static_full_q25ful2.bin`，
`kv_capacity_tokens=32768`、`position_program_count=1`、`command_count=2637671`，SHA-256 为
`2322215d6915e1bfad675865ff0fdab482830fd8c81af29c88be463dd43cabdd`。它与此前 v26
LM-head correction 包内容一致，因此不能预先假定量化结果已经修复。

本机已使用 Verilator 12 线程、DDR timing 模型和同一输入“你好”启动首 token 回归：
`.work/logs/qwen25_soc_q25ful2_reexport_local_20260920.log`，标准输出为
`.work/logs/qwen25_soc_q25ful2_reexport_local_20260920.stdout`。启动阶段已通过包头和 UART
协议检查；在日志出现 `SOC_QWEN25_CHAT_TOKEN token=108386`（“你好”）并完成
`SOC_QWEN25_CHAT_TURN_END` 前，SoC Chat 仍保持未通过状态。CModel 的通过记录不替代该 SoC
端到端检查。

### 2026-09-20：本机 CModel/SoC 复核结果更新

CModel 复核保持通过：`.work/logs/qwen25_cmodel_static_prompt_local_correctness_20260920.log`
给出 `108386`（“你好”）和 `37945`（“！”）；本轮交互日志
`.work/logs/qwen25_cmodel_chat_v26_nihao_local_20260920.log` 输出 `Qwen> 您好`。

为获得可在本机有限时间内完成的 SoC 数值证据，已启动历史完整单位置 v26 包
`.work/qwen2_5_0_5b_int4/qwen25_static_numeric_v26_l1fix.bin` 的本机 DDR 时序复核，期望
token 为 `21467`，日志为 `.work/logs/qwen25_soc_v26_numeric_local_recheck_20260920.log`。
进程启动和输入初始化正常，出现 `SOC_QWEN25_FULL_TOKEN token_id=21467 expected=21467`
及 `SOC_QWEN25_FULL_PASS` 前不判定通过。该单位置数值回归只验证 SoC 执行链路，不能替代
可交互、多位置 ChatML；当前 31-position Q25FUL1/Q25FUL2 图仍因命令量和 Complex 长指令
过大无法在短时间内完成首 token，不能把超时或旧的 `token=0/2480` 当作正确输出。

### 2026-09-20：MIF 读窗口扩展实验回归（判负并回退）

针对历史 v26 单 token 日志中 `mif_inter_request_idle=15779562`、而矩阵 PE 利用率已达
`988122 ppm` 的木桶短板，曾将控制/描述符 MIF arbiter 和 AXI MIF read ring 从 8 个
outstanding 扩展为 16 个，并把 DMA 公平窗口由 4 扩展为 8 个 burst；遥测端口也同步扩大了
计数器位宽。基础 `mif-arbiter-test`、`mif-read-lookahead-test`、memory 和 DMA stream
测试均通过，但 SoC 数值回归在 1,000 万周期后稳定停在
`program_outstanding=8`、`axi_read_beats_remaining=119`，没有继续产生进度，说明读响应计数
与现有 AXI/DDR 返回路径不兼容。该实验没有可接受的功能或性能结果，已回退到原来的 8-entry
读环和 4-burst 公平窗口；后续若继续扩大窗口，必须先在 AXI/DDR 级别补充多 outstanding
响应乱序/跨 burst 回归，再进入 SoC。

### 2026-09-20：本机 CModel-chat 与 SoC 首 token 回归

本机重新执行 CModel 交互路径，输入“你好”，限制 `--max-new-tokens 1 --max-context-tokens 64`。
MQR4 v26 包完整 24 层路径结束并输出“您好”，日志为
`.work/logs/qwen25_cmodel_chat_v26_nihao_local_20260920.log`；默认 v25 包也完成相同交互，
日志为 `.work/logs/qwen25_cmodel_chat_default_nihao_local_20260920.log`。这证明 CModel-chat
可以完成端到端解码，但首 token 与浮点参考不要求逐字相同，当前输出语义正确。

SoC 侧使用本机 Verilator 12 线程、DDR timing 模型和
`qwen25_static_numeric_v26_l1fix.bin` 执行首 token 数值回归。近期 sequencer/MIF 组合在
10M 周期后卡于 8 个未完成任务；恢复已验证的稳定 program sequencer、8-entry AXI MIF 读环、
原 DDR 仿真队列和仲裁窗口后，完整回归通过，日志为
`.work/logs/qwen25_soc_v26_numeric_pre914_local_20260920.log`：

* `SOC_QWEN25_FULL_TOKEN token_id=21467 expected=21467`；
* `SOC_QWEN25_FULL_PASS`，`sim_cycles=51138333`；
* DDR 读 `265521040` 字节，写 `12288` 字节；
* PE 利用率 `988122 ppm`，DMA/Matrix/Complex 完成计数为 `24790/49360/6883`。

为保持当前 SoC chat 测试平台的 Q25FUL2 包检查和遥测端口，稳定 sequencer 对新版测试平台
增加了四个零值兼容探针字段，不参与控制路径。本回退只证明 Q25FUL1 数值执行链路；当前
Q25FUL2 manifest 仍标记为 structural compile-only，不能把本次首 token PASS 误报为 32K
可交互 Chat PASS。后续应在 Q25FUL2 图通过完整 24 层数值门禁后，再恢复 descriptor/patch
扩展。

### 2026-09-20：SoC Chat 包预检收紧与本机主线回归

本机 CModel 交互复核再次通过：`.work/logs/qwen25_cmodel_chat_default_nihao_local_20260920_rerun.log`
在默认 v25 MQR4 包上输入“你好”后输出 `Qwen> 您好` 并正常退出；CModel 端到端解码已经有
可复现实例。SoC Chat 前端单元测试与 32K 接受性测试共 **25 项通过**。

此前 Q25FUL2 包的二进制 descriptor 检查可以通过，但其同目录 `manifest.json` 明确写有
`structural_compile_only=true`、`whole_token_capability=false`。这类包只完成结构编译，不能
作为完整模型运行；前端已在启动前读取 manifest 并 fail-closed，报出
`package is structural-compile-only ... fail_closed_at=full_24_layer_cmodel_numeric_validation`，
避免 SoC 终端启动后长时间无 token 被误判为性能问题。修改已提交为 `2506ec2`。

在清理临时采样后重新构建的主线 SoC 数值回归仍在本机后台运行：
`.work/logs/qwen25_soc_v26_numeric_full_local_20260920.log`，进程 PID `1112798`，采用
Verilator 12 线程、DDR timing 模型、`qwen25_static_numeric_v26_l1fix.bin`，目标为 60M 周期。
截至 5M 周期没有错误，主线 MIF/DDR 请求持续推进，但尚未到达 token 完成标记；因此当前证据
仍是 CModel-chat 正常、SoC 单位置数值回归在运行，**完整可交互 SoC Chat 尚未验收**。

### 2026-09-20：本机 SoC 主线数值回归完成

主线进程 `.work/logs/qwen25_soc_v26_numeric_full_local_20260920.log` 已完成，不再只是后台运行状态。使用 `qwen25_static_numeric_v26_l1fix.bin`、Verilator 12 线程和 DDR timing 模型，首 token 检查结果为：

* `SOC_QWEN25_FULL_TOKEN token_id=21467 expected=21467`；
* `SOC_QWEN25_FULL_PASS`，`sim_cycles=51138293`，文本 token 完成周期为 `51108807`；
* DDR 读取 `265521040` 字节、写回 `12288` 字节；
* Matrix PE 利用率 `988122 ppm`，`matrix_l1_stalls=0`，DMA/Matrix/Complex 完成计数为 `24790/49360/6883`；
* `program_error_status=0`，命令提交和完成数均为 `81405`。

这次结果确认本机 SoC 的稳定单位置数值链路和 DDR 仿真可正确输出目标 token。它仍不是 32K 可交互 Chat 验收：当前 Q25FUL2 manifest 仍为 `structural_compile_only`，前端会主动拒绝；交互包必须先通过完整 24 层数值门禁。CModel-chat 的“你好”交互通过记录继续以 `.work/logs/qwen25_cmodel_chat_default_nihao_local_20260920_rerun.log` 为准。

### 2026-09-20：本机 CModel/SoC Chat 功能复核

后续仿真统一转为本机执行。本轮修复了两个会阻断完整 CModel 图的兼容性问题：

* `ONLINE_SOFTMAX_PV` 使用 320 字节紧凑状态记录，CModel 的通用 Complex preflight 不再把该
  地址当作普通二维输出张量重复探测；专用校验仍负责 score、value 和 state 的边界检查。
* `CONTEXT_GUARD` 的编译器编码将保留字段清零，CModel 按规范接受清零编码，同时保留旧手写
  测试流使用的 `24'hffffff` 头部哨兵兼容性。

对应的 Q25FUL2 完整 runner 还会在本地把 guard/patch 元数据物化为当前 position 的 cmd128，
并将 MQR4 descriptor 从包地址空间重定位到 CModel parameter image；这样 CModel 不再依赖 SoC
启动时才有的 Program Sequencer 地址改写。`make -C cmodel test` 结果为 **44 tests, 0 failures**。

本机真实 CModel 终端验证日志为 `.work/logs/qwen25_cmodel_chat_local_20260920.log`：输入“你好”
输出“您好”，进程正常退出。

SoC Chat 已使用本机 Verilator/DDR timing 模型启动 Q25FUL1 诊断包
`.work/qwen2_5_0_5b_int4/qwen25_static_prompt_q25ful1_probe/qwen25_static_prompt_q25ful1.bin`，
日志为 `.work/logs/qwen25_soc_chat_local_nihao_q25ful1_ctx31_20260920.log`。该包仅有 31 个
位置、KV 容量 1129，当前用于确认 UART 输入、持久 KV 和首 token 文本链路，不代表 32K release。
Q25FUL2 仍因 manifest 的 `structural_compile_only=true`/`whole_token_capability=false` 被前端
拒绝；在完整 24 层数值门禁通过前，不绕过此保护启动 SoC Chat。

### 2026-09-20：本机仿真边界复核（CModel 通过，SoC 全图仍未通过）

本机直接执行默认 `qwen25-cmodel-chat`，输入“你好”、`--max-new-tokens 1`，CModel 输出
“您好”，进程正常退出，日志为
`.work/logs/qwen25_cmodel_chat_local_20260920.log`。此前的 44 项 CModel 回归仍为
`44 tests, 0 failures`。

为判断 SoC 失败是否只是仿真链路问题，抽取当前 Q25FUL2 结构包的命令、权重和参数，送入
同一个 `qwen25_static_full_token_cmodel_runner`。它完成 24 层计算但输出 token `114437`
（tokenizer 解码为“二楼”），而已通过的 CModel-chat 路径输出“您好”。该结果说明当前
Q25FUL2 结构图的数值合同尚未与 v25 CModel 包一致，不能将它标记为 whole-token capability。
诊断记录为 `.work/logs/qwen25_q25ful2_cmodel_local_20260920.log`。

默认 `make qwen25-soc-chat` 的包预检仍由 `soc/tools/qwen25_soc_chat_frontend.py` 在启动前拒绝
`structural_compile_only=true`/`whole_token_capability=false` 的包；直接预检日志为
`.work/logs/qwen25_soc_chat_local_default_preflight_20260920.stdout`。此前用 Make 目标尝试构建
默认包时因发现源文件更新而重新导出，已在导出阶段停止，记录为
`.work/logs/qwen25_soc_chat_local_default_rejected_20260920.log`，不能把它当作运行结果。使用历史 31-position
Q25FUL1 诊断包的本机 DDR 仿真在 20M 周期仍未产生 token，且同一包已有完整运行记录输出
`token=0`，因此也不构成 SoC 正确性通过。当前结论是：**本机 CModel-chat 已通过；本机
SoC-chat 尚未通过，阻塞点是完整静态图/量化参数导出一致性，而不是远端执行环境。**

曾尝试在临时 composition 副本中应用 v25 的 LM-head per-vocabulary scale correction，
但 263 万条 Q25FUL2 命令图导出在 11 分钟后内存达到约 8.3 GiB，未形成完整制品，已终止并
清理；该实验不改变主线文件。

### 2026-09-20：本机回归结论（最终核对）

本机重新执行的 CModel 回归日志为 `.work/logs/cmodel_test_local_final_20260920.log`，结果为
`44 tests, 0 failures`。交互终端日志 `.work/logs/qwen25_cmodel_chat_local_final_nihao_20260920.log`
中输入“你好”后输出“您好”，返回码为 0。

SoC Chat 前端的本机单元测试为 `.work/logs/qwen25_soc_frontend_unittest_local_20260920.log`，
共 21 项通过。当前默认 Q25FUL2 32K 包的预检日志
`.work/logs/qwen25_soc_chat_local_default_preflight_20260920.stdout` 明确报告
`structural-compile-only`，因此 SoC 终端不会启动一个未经完整数值验收的模型图。已验证的 SoC
证据仍限于 `qwen25_static_numeric_v26_l1fix.bin` 的单位置数值回归；在 Q25FUL2 通过完整
24 层 CModel 数值门禁并与 v25 CModel 首 token 对齐前，不宣称 SoC Chat 正确。

### 2026-09-20：可复用 KV patch 顺序修复与本机终端复核

检查 `qwen25_static_vertical_slice.py` 时发现，插入可复用 RoPE patch 后仍使用旧的
`scatter_index`，会把 `dst_aref` 的 `CONTEXT_PATCH` 插到 ROPE 指令之前，导致后续执行把
patch 作用到错误的命令。现改为在所有插入完成后按当前操作名重新定位
`full.layer0.kv_ring_scatter`，并增加测试断言 patch 紧邻 `SCATTER_ND`。提交为 `65fade2`，
`python3 -m unittest compiler.tests.test_qwen25_static_vertical_slice` 结果为 **16 tests,
0 failures**。

用修复后的派生命令流运行 Q25FUL2 CModel 全图，周期从约 `45,086,601` 降至
`38,432,901`，但首 token 仍为 `114437`（“二楼”），而 v25 CModel-chat 的同一“你好”首
token 为 `108386`（“您好”）。因此该修复确认了调度命令顺序问题并改善了周期，尚未解决
Q25FUL2 静态图与 CModel-chat 的量化/LM-head 数值合同差异。

本机 CModel 交互终端以 8-token 上限复核，日志为
`.work/logs/qwen25_cmodel_chat_local_nihao_8tok_20260920.log`，已流式输出“您好！在中文中，
‘你好’”，随后正常返回提示符。SoC 32K 包预检仍按设计拒绝
`structural_compile_only=true`，日志为
`.work/logs/qwen25_soc_chat_local_preflight_final_20260920.stdout`；在静态图首 token 与
CModel-chat 对齐前，不绕过该保护，也不宣称 SoC Chat 已正确。

### 2026-09-20：本机 CModel descriptor 修复与 Q25FUL2 数值门禁复核

本轮提交 `307d0a3` 修复了两个会使可复用图出现假通过或直接中止的问题：

* `qwen25_static_full_token_cmodel_runner.c` 不再写死旧的 Q25FUL2 constants 偏移。命令图长度
  改变后，embedding、weight 和 constants 的 64-byte 对齐位置会一起改变；runner 现在从当前
  命令/共享区尺寸重新计算外部 descriptor 的 source base，再映射到 CModel parameter image。
* CModel 的 MQR4 INLINE REDUCE `last_tile` 与 RTL inline decoder 对齐。REDUCE 阶段即使只有
  tile-zero 地址，也必须携带 phase-end 标志；ACCUM/FINAL 仍按最后一个 N tile 设置该标志。

`make -C cmodel test` 本机结果为 **44 tests, 0 failures**。重新导出的
`.work/qwen25_static_full_q25ful2_regen_20260920` Q25FUL2 图现可完整执行 24 层、79,103 条
物化命令，结束于 `QWEN25_STATIC_FULL_CMODEL_PASS`，周期为 `45,070,741`；无
`BAD_DESC`、DMA stall 或任务错误。这只证明控制流和 descriptor ABI 已打通。

随后用同一 AWQ Python 模型对 runner 的精确输入（空 KV、单 token `151644`）做独立 argmax：
Python 输出为 token `52643`（`ascus`），而当前 Q25FUL2 CModel 输出为 token `120042`。因此
该静态图的全模型数值合同仍未通过，不能把 manifest 中的 `structural_compile_only` 改成可执行，
也不能据此启动 SoC Chat。CModel 交互终端已有的“你好”→“您好”日志只覆盖正式 ChatML
路径，不替代 Q25FUL2 全图门禁。

SoC 侧继续使用本机 Verilator/DDR 仿真；前端对 structural-only 包保持 fail-closed。当前可
确认的是 CModel 单位置/交互已有通过记录、SoC 单位置 numeric 包已有通过记录；**可交互 Q25FUL2
SoC Chat 尚未通过**。下一步必须先定位静态全图与量化 CPU/Python 的首个 layer divergence，再
重新生成可复用包并以 SoC 的 `SOC_QWEN25_CHAT_TOKEN` 文本作为最终验收。
## 2026-09-20：本机 CModel 多 position 调度复核与 SoC 语义门禁

为响应本机仿真要求，`compiler/tests/qwen25_static_full_token_cmodel_runner.c` 增加了
`QWEN25_CMODEL_SEQUENCE_FILE` 诊断入口。它读取一串 token，在同一 DDR/L1 backing memory
上逐 position 执行 Q25FUL2 图并保留 KV 写回；每个 position 重新初始化 CModel 的任务、事件
和流水状态，避免 Q25FUL2 图在层间重复使用事件 ID 时携带上一个 position 的 generation。

复核中发现一个实际 ABI 问题：`CONTEXT_PATCH` 紧邻 `EVENT_REARM_RANGE` 时，按 position 将
patch delta 写入 rearm 的 low beat 会破坏控制指令的保留零字段，第二个 position 返回
`NPU_STATUS_BAD_DESC`。现在 materializer 对该 pair 保留原始 rearm payload，只对地址型后继
命令执行 patch。CModel 44 项测试和相关 Python 单元测试共 37 项通过；30-token ChatML
诊断序列完整跑通，日志为
`.work/logs/qwen25_q25ful2_sequence_fixed_patch_local_20260920.log`。

这次运行只证明命令/事件状态可以连续推进，不能证明静态 Q25FUL2 的模型数值正确。该序列的
首 position 输出 token 为 `120042`，同一输入 `151644` 的 Python AWQ 浮点参考 top-1 为
`52643`，对照日志为 `.work/logs/qwen25_python_sequence_top1_local_20260920.log`。因此
Q25FUL2 仍保持 structural-only，不进入 SoC Chat；本机 SoC 前端明确拒绝并记录
`.work/logs/qwen25_soc_chat_local_current_preflight_20260920.log`。可运行的 MQR4 CModel
交互终端单 token 回归仍输出“您好”，日志为
`.work/logs/qwen25_cmodel_chat_local_current_20260920.log`。

本轮结论是：CModel 交互短路径可运行，Q25FUL2 多 position 控制流已修复，但静态图与 Python
语义尚未对齐；在完成量化/权重图的数值门禁前，不开放 SoC chat 包。

### 2026-09-20：本机 CModel chat 长超时复核

随后使用当前工作区的 `qwen25_chat`、MQR4 v26 包和本机 CModel 后端，以输入“你好”、
`--max-new-tokens 1` 重跑，并将等待时间延长到 120 秒。程序能打印启动信息和 `Qwen> `，
但在 120 秒内没有产生 token，日志为
`.work/logs/qwen25_cmodel_chat_local_timeout120_20260920.log`，退出码为 124。
因此此前 `.work/logs/qwen25_cmodel_chat_local_current_20260920.log` 中的“您好”只能作为
历史一次运行记录，不能作为当前版本的可复现验收结果。当前可复现的 CModel 证据仍是
Q25FUL2 静态 runner 的单位置数值输出和 30-position 控制流完成；交互 chat 的宿主机耗时
或执行路径还需单独定位。SoC 端仍在包前置校验阶段拒绝 structural-only Q25FUL2，尚未进入
可用 ChatML 推理。

重新编译后的 runner 单位置复核仍可在本机 120 秒内完成，日志为
`.work/logs/qwen25_q25ful2_single_final_local_20260920.log`：输入 token `151644` 得到
`output=120042`，总模拟周期 `38430466`。这验证的是指令/周期模型执行完成，不代表与
Python AWQ 的 token 语义一致；同一输入的 Python top-1 仍为 `52643`。

### 2026-09-20：32K 可复用模型编译包入口

为停止把单 position 图当成长上下文方案，导出器增加了显式的可复用上下文接口。`--context-tokens`
是 `--kv-capacity` 的等价参数；当使用 `--reusable-context` 而未显式给出容量时，默认容量为
32768 token，位置相关的 KV/RoPE 信息由运行时 patch。导出 manifest 新增 `context_export`，记录
导出模式、容量和位置无关属性，避免前端把短 position-specialized 图误认为 32K 图。

Makefile 增加 `qwen25-static-32k-package`，生成
`.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k/` 下的 Q25FUL2 可复用包；包布局保留
共享 embedding、W4 权重、常量、tokenizer 和 32768-token KV ring，命令图只生成一次，不按每个
position 复制。该入口只改变导出容量和 ABI 标记，不绕过完整 24 层 CModel 数值门禁；在首个
position 与 Python/AWQ 对齐前，manifest 仍保持 `structural_compile_only=true`，SoC chat 前端应
继续拒绝它。实际导出包为 841.09 MiB，SHA-256 为
`a093e708cf45ba51831e08e45cfe88ece047d39fafd4c3d138c34426fe2e641a`；结构/RTL 预检报告为
`.work/logs/qwen25_q25ful2_32k_export_acceptance_20260920.json`，其中 `ready=true`，包含
`86064` 个上下文 patch 和 `86352` 个在线 Softmax/PV 标志。后续验收必须使用多 position、KV
保留和 32K 边界测试。

### 2026-09-20：Q25FUL2 32K 固定循环体跨分片复核

32K 导出允许按容量选择独立的 KV ring、地址窗口和循环参数；它不要求和其它容量的导出使用同一条指令，
但同一导出包内不能为每个 position 复制完整 decoder 程序。本轮将 Q25FUL2 attention 压缩为每层
一个 128-token 物理循环体，`CONTEXT_LOOP_BEGIN/END` 在 Sequencer 中按 `ceil(valid_tokens/128)`
回跳。v31 包的 command image 为 `1,272,560` bytes，相比旧的 32K position 展开 image
`42,202,736` bytes 缩小约 `33.2` 倍；模型权重没有随上下文扩大，包容量增加来自 32K KV ring。

本机 CModel 用 136-token 完整 ChatML 中文前缀并保留 KV 运行到生成阶段。position 128 后每 token
物化命令数由 `79,103` 增至 `88,799`，周期由约 `38.36M` 增至 `40.49M`，证明第二个 attention
chunk 已执行，未发生 KV 清零或 sequencer 中止。静态结构验收
`python3 soc/tools/qwen25_soc_32k_acceptance.py ... --requested-context-tokens 32768` 与 RTL/CModel
循环单元测试均通过。

但该长前缀的前八个生成 token 解码为 `"请参考语不等定、`，没有完成“简短确认背景”的请求；同一
prompt 的 v26 CPU 量化参考已输出“请记住以下设计目标：1. 优化 DDR 带宽、KV 缓…”。因此这次结果
只确认固定循环、KV 跨分片和 32K ABI 正常，**不确认静态 Q25FUL2 的长上下文数值语义**。v31 继续
保持 `structural_compile_only=true`，不得启动 SoC Chat；下一步是按 layer 比对 loop attention 的
K/V 地址、online-softmax state 和 static MQR4 输出，先使 static graph 与 CPU 量化参考一致。

### 2026-09-20：跨 128-token 块的数值分叉定位

为避免把 loop 控制异常和数值误差混为一谈，CModel runner 增加了可选
`QWEN25_CMODEL_LAYER_DUMP` / `QWEN25_CMODEL_LAYER_DUMP_POSITION`：仅在指定绝对
position 导出 `[position][layer][hidden]` 的 INT16 layer output。实现提交为
`64cdfb3`；直接以 `-O3 -Wall -Wextra -Werror -Wpedantic` 编译通过。

在相同的 136-token ChatML 中文前缀、position 135 上，v31 Q25FUL2 重新完整执行完两个
attention chunk，最终生成 **token `1`**（结束标记），没有文字回答。日志为
`.work/logs/qwen25_q25ful2_v31_context136_layerdump_v2_local_20260920.log`，层输出为
`.work/qwen2_5_0_5b_int4/qwen25_cmodel_context136_pos135_layers_v2.i16`。这否定了此前
“跨块后只存在采样差异”的乐观解释：静态硬件图当前长上下文功能不正确。

同一 prompt 的 v26 CPU 同量化 reference 完整跑完并导出 position 135 的 24 个 FP32
`layer_output`，最终仍产生可见 token `请`；其检查点目录为
`.work/qwen2_5_0_5b_int4/qwen25_cpu_v26_context136_diag_complete/`。以静态图实际使用的
attention calibration（`75650b...`）将 INT16 checkpoint 反量化后，逐层与 CPU reference
比较：layer 0 cosine 为 `0.8467`、relative-L2 为 `0.6038`；layer 3 已为
`0.6193 / 0.8386`；layer 12 为 `0.4180 / 1.0471`；layer 23 为
`0.4984 / 2.0633`。所以分叉在第一层已存在，经 block 持续放大，并非 128-token loop、KV
地址或 online-softmax 第二块独有的问题。

根因审查同时发现 CPU v26 的 `FP32BlockOps` 合同会将 RMSNorm、attention、residual、
SwiGLU 保留为 CPU FP32，而 Q25FUL2 静态导出器当前以 INT8/INT16 的
`QNorm/QRequant/QAdd/QSiLU` 连续执行这些边界。二者尚非同一计算合同，CPU 结果不能直接作为
Q25FUL2 的硬件通过证据。下一步必须把静态图改为 Complex 已支持的高精度流水合同，或建立与
当前 INT16 复杂算子严格一致的 CPU golden；在此之前维持 `structural_compile_only=true`，不运行
SoC Chat 性能验收。

### 2026-09-20：raw-FP32 Online Softmax 尾块 ABI 补齐

32K 可复用 KV 环的高精度 Attention 不能因最后一个不足 128 项的历史块回退到
INT16 路径。此前 `ONLINE_SOFTMAX_PV` 的 raw-FP32 格式把低 17 位 metadata 全部保留为
零，汇编器和 RTL 因而拒绝 raw FP32 的 `valid_length < length`，虽然 CModel 内核本身已按
`valid_length` 遍历。

现统一约定如下，且保持已有完整块二进制兼容：

- INT16：metadata `[6:0] = valid_length - 1`，`[10:7]` 为 score exponent，`[16:11]` 为
  V exponent；
- raw FP32：metadata `[16:7]` 必须为零，`[6:0] = 0` 表示整块有效，非零值直接表示
  尾块的有效元素数 `1..127`；
- `CONTEXT_PATCH(online_valid_length)` 根据命令 dtype 写入相应编码。故同一 128-entry
  loop body 可服务 raw-FP32 的短末块，仍无需主机改写指令流或额外 descriptor 访存。

修改同步覆盖汇编器、inline decoder、CModel context patcher、RTL inline decoder 与
Complex launch validator。验证：`python3 -m unittest compiler.tests.test_npu_assembler`（56 项）、
`make -C cmodel test`（44 项）通过；`make -C rtl/engines complex-online-softmax-pv` 通过。
该项是高精度静态 Attention 的 ABI 前提，不代表当前 Q25FUL2 的 INT16 Norm/RoPE/残差/SwiGLU
图已经满足长对话语义门禁。

### 2026-09-20：静态高精度图的 Raw-FP32 RMSNorm 边界合同

32K Q25FUL2 的首层分叉证明，静态图采用的 INT8/INT16 `QNorm` 与 CPU reference 的
`FP32BlockOps` 不是同一数值合同。为使后续静态高精度图可以逐算子复用 Complex 的 floating
pipeline，`NORM` 增加明确的 `raw_fp32` ABI，而不依赖 dtype 猜测：`src0`、`src1`（LayerNorm
还包括 `src2`）与 `dst` 都为 `INT32` container，其每个元素保存 IEEE binary32 bit pattern；
`src0/src1/dst` scale 必须为 `1.0`、zero point 必须为零，且不得携带量化参数。RMSNorm 仍不使用
`src2`。非量化 NORM inline metadata bit 1 为 raw 标志；inline decoder 将它写入独立的描述符标志字节，避免与 bit 0 的 quant-params/slice ABI 冲突。传统 INT32 fixed-point Norm 没有该标志，因而保持旧 ABI。

汇编器、wire decode、CModel 与 Complex controller 均使用同一标志。CModel 新增直接数值回归，
以 `[1,-2,3,-4]` 和全 1 gamma 验证 binary32 RMSNorm 输出，并验证非 1.0 scale 被拒绝；汇编器回归
验证 metadata 标志和非法容器/scale 拒绝。`make -C cmodel test`（44 项，包含 direct descriptor
和 inline command 的 raw RMSNorm 数值回归）、`python3 -m unittest compiler.tests.test_npu_assembler`
（57 项）以及 `tb_npu_complex_engine` RTL directed regression 均通过。完整 `control-test` 在既有
KV-window scheduler 断言（`tb_inline_scheduler_smoke.sv:537`）处停止，未执行到新增 raw case；以相同
Verilator 配置单独实例化 `npu_inline_desc_decode` 的 `RAW_FP32_NORM_INLINE_DECODE_PASS` 已验证本次
128-bit decode 路径。后续将该路径接入静态 Qwen lowering。

这项变更是对齐 CPU/CModel/RTL 的功能前提，不表示 Q25FUL2 已完成语义或吞吐验收。RMSNorm 本身有
归约依赖，当前实现仍是已有的多阶段 Complex 流程；后续要以流式双缓冲降低其对 Matrix/DMA 的阻塞，
而不是在 NPU 指令流增加通用 branch。

### 2026-09-20：Raw-FP32 RMSNorm 的分片 ABI 与缩放别名修复

Qwen2.5 hidden size 为 896，而 Complex 的单条 `NORM` 长度上限为 256；Raw-FP32 RMSNorm 若只能
处理单段，就无法成为静态高精度图的真实边界。非量化 raw inline ABI 的 bit 1 已表示 binary32
container，但此前 payload `[6:4]` 仍沿用为 `dst_scale` 的 power-of-two 指数。若直接复用这三位
表示 `slice_role`，`reduce0_partial` 等角色会被 CModel 当成非 1 的输出缩放，导致 inline
CModel 与 RTL 数值合同分叉。

现固定 raw RMSNorm inline layout：`payload[1]=1` 为 raw 标志、`payload[0]=0`，
`payload[18]=1` 为 RMSNorm，`payload[6:4]` 为 slice role，仅接受 single、reduce0 partial/final、
output partial/final；`payload[15:7]` 保留为零。因为 `[6:4]` 不再是 scale，CModel 与 RTL decoder
都无条件把 descriptor `dst_scale` 覆写为 `1.0`。LayerNorm 和 RMSNorm 的 reduce1 角色均不接受
raw ABI，避免把均值/方差两阶段语义误映射到 RMSNorm。

新增两段 raw binary32 RMSNorm 定向回归：两次 reduce 后连续两次 output，所有输入为 `1.0`、
gamma 为 `2.0`，8 个输出均保持 binary32 的 `2.0` 邻域。该回归覆盖汇编 payload、CModel direct
execution、inline decode/execution、RTL inline decoder 和 RTL Complex controller。验证结果：

- `make -C cmodel test`：44 项全部通过；
- `python3 -m unittest compiler.tests.test_npu_assembler`：57 项通过；
- `make -C rtl/engines complex` 生成的 `tb_npu_complex_engine`：通过，包含新四阶段 raw slice；
- 独立 Verilator decode test：`RAW_FP32_NORM_INLINE_DECODE_PASS`，同时覆盖 role=1 与非法
  reduce1 role 拒绝。

这使 896 维及更长的 Raw-FP32 RMSNorm 可以使用连续的静态 inline 命令完成，不需要 CPU 改写
指令或引入 descriptor 二次访存；尚未把 Q25FUL2 的 MQR4 输出、残差和 attention/MLP block
全面 lower 到该高精度合同，因此当前 SoC 长对话语义门禁仍未通过。

### 2026-09-20：32K 上下文 DDR roofline 回归检查

32K Qwen2.5 SoC 的性能目标不能只从 Matrix PE 利用率或 DMA 窗口利用率推断。基于 Q25FUL2
静态图已测得的每 token 固定读流量，新增
`soc/tools/qwen25_memory_roofline.py`，并以单元测试固定外存 payload 合同。工具把必须完整读取的
W4 权重/静态 profile `246,980,608 B`、位置零 trace 中的固定非 KV 读流量 `18,542,736 B` 与逐
层历史 KV 流量分开计算，默认接口为 100 MHz、64-bit、90% 有效带宽。

当前 INT16 KV 的两个 KV head、每 head 64 维 K 和 V 共为 `512 B/layer/token`。在 24 层、
32,768 token 时，历史读取为 `384 MiB`，单 token 总 payload 为 `637.223 MiB`；90% 有效带宽的
理论上限只有 **1.0776 token/s**。所以当前 32K 目标不可能通过增加 PE、改 branch 或单纯提高
DMA 命令密度达到 1.9 token/s。

候选格式也已量化为同一口径：带每个 K/V-head 一个 FP16 scale 的 INT8 KV 为
`264 B/layer/token`，总 payload `451.223 MiB`、理论上限 **1.5217 token/s**，仍低于目标；同样
带 scale 的 KV4 为 `136 B/layer/token`，总 payload `355.223 MiB`、理论上限 **1.9330 token/s**，
达到 1.9 token/s 时需要约 **88.46%** 的全 token DDR 有效利用率。KV4 因而是既有 64-bit
接口下唯一可进入 1.9 token/s 验收的压缩候选，但几乎没有调度余量；实际实现还需复用现有
Direct W4A8 数据面，并定义每 token/head scale 的精确定点合并合同。若 KV4 的精度门禁不能
通过，则应扩大外部总线宽度或提高 DDR 时钟，而不是把不可实现的 INT8-KV 目标归咎于控制逻辑。

该工具不改变运行时 RTL；它仅把长期上下文的物理带宽上界纳入编译器与硬件评审，并防止后续
性能优化在错误的 KV 精度假设下推进。

### 2026-09-20：32K KV4 的字节 ABI 与 W4A8 计算合同

为把 32K DDR roofline 的 KV4 候选转成可复核的数据面，新增
`compiler/tvm_backend/qwen25_kv4_abi.py`。Qwen2.5 每层有 2 个 KV head、每 head 64 个元素；
每个 token/layer 的记录固定为：K 的两个 head 各 32 B packed signed-INT4 code，V 的两个 head
各 32 B code，随后以相同 head 顺序保存 K0、K1、V0、V1 四个 binary16 scale。总长度为
`128 + 4×2 = 136 B`，恰为 8-byte 整数倍，DMA 可使用固定 `136 B` stride 的 PACK/GATHER，
无需填充至 144 B，也无需运行时 branch。INT4 半字节采用项目统一的低 nibble 为低下标元素的
two's-complement 格式。

量化时先按每 token/head 的 absmax/7 求 scale，再将该 scale 圆整并存为 FP16，最后按**存储后**
的 FP16 scale 生成 code。故 CModel/RTL 的共同恢复合同为 $\hat{x}_i=q_i s_{h,t}^{\mathrm{FP16}}$，
避免以未存储的 FP32 scale 编码而解码使用 FP16 scale 所产生的无来源差异。独立 ABI 回归覆盖
136 B layout、offset、符号半字节、全零 head、FP16 scale 和最大误差界。

这不是把当前 INT16 KV 的 dtype 标志直接改为 INT4。QK 中每个历史 K 向量的 scale 随 token/head
变化：Direct W4A8 先产生整数 score，再由 Complex 将相应的 K scale 与 Q 的 Dynamic-A8 scale
应用到该 score。PV 中 V scale 位于归约维度，不能在点积以后统一处理；必须先执行
$\tilde p_t=p_t s^V_t$，再对 $\tilde p$ 做 Dynamic-A8 并与 V code 执行 Direct W4A8。这一变换保持
$\sum_t p_t(s^V_t q^V_t)$ 的数学意义，且将逐项 FP16 scale 运算放在 Complex 流水，Matrix 仍持续
消费 8-bit A / 4-bit B。后续 RTL/CModel lowering 必须按此合同提供 scale gather 与流式预缩放；
在此之前 KV4 ABI 仅为已验证的编译器存储格式，不宣称当前 SoC 已完成 KV4 推理。

KV4 ABI 模块同时提供 QK/PV 数值参考：QK reference 先执行 INT8×INT4 整数 dot，再乘
$q_s^Q s^K_t$；PV reference 先构造 $p_t s^V_t$，之后按 Dynamic-A8 规则产生 A8 code 和该行
scale。测试显式构造不同历史 V scale，证明“先把 probability 量化，PV 完成后再乘某个 V scale”
与正确求和不等价。`python3 -m unittest compiler.tests.test_qwen25_kv4_abi` 共 7 项通过。该
reference 是后续 Direct W4A8 + Complex scale-gather 的 CModel/RTL bit-accurate 交叉验证基线。

### 2026-09-20：修正 Direct W4A8 阶段 telemetry 的状态索引

`tb_npu_matrix_direct_array_engine` 的 grouped-W4A8 profile 原先以裸数组下标解释
`npu_matrix_direct_array_controller.state_t`，从 `ST_PARAM_WAIT1` 起整体错位两项。结果中标为
`outprep` 的 `qwen_down_proj_k4864=2090` 周期实际是 `ST_COMPUTE`，不能据此误判输出整理成为
矩阵瓶颈。

回归改为显式镜像控制器的状态编码，并单独报告 `accum_load/outprep/outstore/outwait/block_clear`。
修正后的 Qwen down projection K=4864 定向数据为：参数读取 192 cycle、A-cache 684、panel wait
38、**compute 2090**、compute drain 456、真实 outprep 38、quant drain 228；PE active slots
仍为 `9728/9728`，说明计算窗口内不存在 PE 气泡。完整 `matrix-direct-array` 定向回归通过，日志为
`.work/logs/matrix_direct_profile_state_labels_20260920.log`。这项变更只修正测量语义，不改变
RTL 数据通路；结论是 Direct W4A8 的主要可优化项仍为面板/A-cache 供给和跨组流水，而不是输出
写回阶段。

### 2026-09-20：MQR4 参数面板与 A-cache 并行预取

MQR4 的 group 参数经 1024-bit panel 端口读取，而 M=1 的 compact-A decode root 经独立的标量
L1 端口读取。旧控制流先完整执行 `PARAM_REQ0/WAIT0/REQ1/WAIT1/CHECK`，随后进入
`A_CACHE_REQ` 逐项读取最多 16 个 decode root；两条端口互不竞争，却被状态机人为串行化。

控制器现在仅对 `use_a_cache && awq_grouped_requant` 启用 profile-phase A-cache prefetch：参数
header 等待期间即发起当前 128 元 group 的 root read，仍由原始 group 请求/响应计数器严格限制；
`A_CACHE_REQ` 只排空尚未返回的请求。每次 group 量化写回后计数清零，下一 group 不复用前一窗口
的响应。非 grouped Direct 命令保持原有串行 cache fill 路径。该改变不增加指令、descriptor 或
额外 L1 端口。

同一 Direct Array 定向 profile（数值 group check、所有 PE active slot check 均通过）显示：

| K | 原总周期 | 预取后周期 | 降幅 |
| ---: | ---: | ---: | ---: |
| 256 | 212 | 202 | 4.72% |
| 896 | 722 | 687 | 4.85% |
| 1,024 | 824 | 784 | 4.85% |
| 1,280 | 1,028 | 978 | 4.86% |
| 4,864 | 3,884 | 3,694 | 4.89% |

K=4,864 的 A-cache 供给状态由 684 降到 494 cycle，compute 为 2,090 cycle 且 PE active slot
继续为 `9,728/9,728`。完整 Direct Array 回归和 Matrix 引擎集成回归均通过：
`.work/logs/matrix_direct_acache_profile_prefetch_20260920.log` 及 `tb_npu_matrix_engine PASS`。
这是 Direct MQR4 微架构的正向周期优化；尚未在语义尚未通过的完整 Q25FUL2 SoC 图上测量，故不将
约 4.9% 等同于整 token 或 DDR 吞吐收益。

### 2026-09-21：MQR4 group 尾部 profile/A-cache 双预取

上一轮只把下一 group 的 profile 放进当前 group 的 requant drain，会跳过原 `PARAM_*`
阶段中已经存在的 A-cache root 预取，K=4,864 从 3,694 退化到 3,731 cycle，故该中间版本没有
保留。修正后，当前 group 的最后一拍进入 32-lane requant pipeline 后，同时从独立端口请求：
下一 group 的一至两拍 MQR profile，和下一 128-element A window 的 cache root。当前 profile 的
multiplier、shift、zero point、sum 和 activation sum 均已在最后一次 input handshake 锁入流水，
所以预取不会改写在途的数值。

控制器在 `QUANT_DRAIN` 同时等待最后 quant result、profile response 与 A-cache response 完整到达；
这避免慢响应跨入普通 `PARAM_WAIT` 而被误解释。下一 group 直接经 `PARAM_CHECK` 验证已收到的
profile，并保留预取 root/sum 进入 `PANEL_PRIME`。不满足完整响应的情况继续停留 drain，不会投机
跨 group 或命令边界。MQR1 两拍、MQR2/MQR3 一拍 profile 均覆盖；错误响应优先结束任务。

Direct Array 全回归的 K=4,864 从上一正向版本的 **3,694** 降至 **3,546 cycle**（再降 4.01%，
相对最初的 3,884 降 8.70%）。其中 A-cache 供给状态由 494 降至 13 cycle；profile/A-cache 的
隐藏代价转入可与 quant epilogue 并行的 drain，PE compute 仍为 2,090 cycle，active slot 仍为
`9,728/9,728`。K=256/896/1024/1280 与所有通用 Direct 回归均通过；Matrix 引擎集成回归
`tb_npu_matrix_engine PASS`。日志为
`.work/logs/matrix_tail_prefetch_regression_20260921.log`。这仍是 Direct 微基准结果，尚未把
当前尚未通过数值语义的 Q25FUL2 图宣称为完整 SoC token 收益。

### 2026-09-21：32K SoC 长对话启动门禁改为数值可执行门禁

原 `qwen25_soc_32k_acceptance` 仅检查 Q25FUL2 header、context loop、KV ring 与
ONLINE_SOFTMAX_PV 的 RTL 路由，因而可能将“结构可编译”的 32K 包误判为可以进行长对话。
该检查现在必须读取包同目录 `manifest.json`，并要求
`structural_compile_only=false`、`whole_token_executable=true`、
`release_sampling_executable=true` 且没有 `fail_closed_at`。缺少或损坏 manifest 同样拒绝启动。

当前 v31 32K 包的 header/reusable graph/KV capacity 均有效，但 manifest 为
`structural_compile_only=true`、`whole_token_executable=false`，并在
`full_24_layer_cmodel_numeric_validation` fail-closed。因此它尚不能启动三轮 SoC-chat 长对话；
先修复完整 24 层 CModel 数值合同，才允许后台消耗仿真时间。门禁回归新增结构包拒绝案例，
`python3 -m unittest soc.tools.test_qwen25_soc_32k_acceptance` 共 5 项通过；实际报告为
`.work/logs/qwen25_soc_q25ful2_v31_32k_execution_gate_20260921.json`。

`make qwen25-soc-chat` 也已在构建 Verilator interactive simulator 之前调用同一门禁，并以
`QWEN25_SOC_CHAT_LOG.preflight.json` 写出报告；`QWEN25_SOC_CHAT_CONTEXT_TOKENS` 是与
chat 参数一致的上下文容量变量。对 v31 的入口回归在约 2 秒内拒绝，未触发 simulator build，
日志为 `.work/logs/qwen25_soc_chat_v31_gate_make_20260921.log`。

### 2026-09-21：ISA 能力寄存器与 CModel/RTL 测试同步

紧凑 `DYNAMIC_A8_INLINE`（bit 12）已经进入 RTL 的 `ISA_FEATURE=0x1fe7`，但此前 CModel
能力宏、LSC smoke 期望值和指令规格仍停留在 `0x0fe7`。本轮统一增加 bit 7～12 的
descriptor/MQR4/context 能力声明，并把 bit 13 作为保留位负例；`make -C cmodel test`
现为 **44 tests, 0 failures**。LSC/CRG/WDT smoke 也通过；完整 `control-test` 随后在
随后修正了 smoke 中 8-bit KV window `0x82` 仍按旧 4-bit 偏移 `0x02` 断言的问题；窗口
语义按 16 MiB 根地址计算后，`make -C rtl control-test` 全量通过。

### 2026-09-21：SoC NPU 中断初始化窗口修复

32K Q25FUL2 SoC 仿真中，NPU 的 79,535 条程序指令已经全部提交并完成，
`program_error_status=0`，但 CPU 没有回到聊天主循环，UART 只输出启动提示，
没有产生 `SOC_QWEN25_CHAT_INPUT_READY` 或 token。遥测显示取指 PC 长时间停在
`npu_soc_npu_irq_enable` 的返回路径，说明外部中断在 IRQ/PLIC 初始化函数尚未返回时
抢占了 CPU。

修复 `soc/sw/platform/npu_soc_platform.c`：`npu_soc_npu_irq_enable()` 现在只清除并配置
NPU/PLIC，不再在初始化函数内部打开全局 `MIE/MEIE`；程序提交后由
`npu_soc_npu_irq_wait_program_count()` 在等待入口打开全局外部中断。这样既保留了中断驱动的
完成等待，又消除了初始化写寄存器、PLIC 电平传播和函数返回之间的异步抢占窗口。原有
`npu_soc_npu_irq_arm()` 的状态清除和累计计数等待语义保持不变。

该修复需要重新编译 SoC 裸机 ELF 和 Verilator 镜像后复跑 32K chat；在新镜像验证前，远端
旧进程的“程序完成但无 token”结果不能作为功能通过依据。

后续首 token 运行进一步确认：程序计数已经达到 `submitted=completed=79535`，但等待函数仍
停在 `WFI`，原因是 PLIC 的电平唤醒与 APB `IRQ_STATUS` 读取存在一个桥接时序窗口，ISR 可能
读到 0 并丢弃本次唤醒，导致 ticket 不变而进入很长的 fallback 轮询。现在 ISR 对每个合法的
machine-external 唤醒都推进 `npu_irq_sequence`；只有读到非零状态时才执行 W1C 并记录具体原因。
等待逻辑仍以本次提交的累计 `submitted/completed` 计数为终止条件，因此伪唤醒不会提前结束图，
同时不会因状态读窗口错位而丢失完成事件。

在新的单 token SoC 运行中，程序计数已经完成但最终 PLIC 电平没有再次唤醒 CPU；原来
`2^24` 个 `WFI` 周期的兜底检查在 DDR 仿真速度下不可接受。兜底状态检查间隔收紧为
`2^16` 个模拟周期，正常路径仍由中断驱动，只有丢失中断时增加一次低频 APB 状态读取，
从而把“图已完成、软件无限等待”的最坏延迟限制在可观测范围内。

### 2026-09-21：外部中断事件保持，移除软件轮询兜底

上述 `2^16` 周期状态轮询只是诊断用的临时补丁，不能作为 SoC 中断设计。根因是 PLIC
原先把 `irq_sources_r` 的单周期电平直接送入多级优先级仲裁，CLINT 又要求同时满足
`!exu_stall_i && inst_valid_i` 才采样外部中断；NPU 完成时如果 CPU 正在 WFI、取指空洞或
流水回压，事件可能在两个采样窗口之间消失。

RTL 保持明确的电平协议：PLIC 只接受外设保持到软件 W1C 后才回落的电平，不把脉冲转换成
伪 pending；NPU 的 `irq_status_q` 是真正的源保持位。CLINT 增加
`external_irq_pending_q`，外部请求不再依赖某一拍的有效指令，而是在 `atom_opt_busy_i`
允许时进入异常状态机。全局中断关闭期间到达的请求也会保留到重新打开后处理；trap 接受时
清除 CLINT 已消费的事件，源电平若仍未被软件 W1C 则会再次触发，符合电平触发语义。

软件等待路径已恢复为纯 `WFI` + 中断唤醒，不再通过降低轮询周期掩盖丢中断。PLIC/CLINT
SoC lint 已通过；下一步用包含 WFI、stall、短脉冲和同周期 W1C 的 RTL 回归验证事件保持，
再重建远端 32K chat 镜像确认首 token 回到中断驱动路径。

### 2026-09-22：外部 descriptor 跨 token 常驻缓存

Q25FUL2 的单个可复用 token 程序包含 264 个 256-byte 外部 descriptor。此前 loader 只缓存
最近一条 RMS-A8 记录；程序在下一个 token 重放时，MQR4 和普通 Dynamic-A8/RMS-A8 descriptor
仍会重新占用 DDR/MIF 描述符读通路。由于 descriptor 内容和指针在静态 package 中不变，这些
读取不提供新的计算信息。

`rtl/control/frontend/npu_external_desc_loader.sv` 现在增加默认 512 项的直接映射 descriptor
cache，每项保存完整 40-bit 指针、opcode 和 2048-bit descriptor。命中时直接进入原有
`LOAD_OUTPUT`，不改变 scheduler、engine 或 128-bit 指令 ABI；未命中仍使用原来的 256-byte
MIF burst 和 4-KiB 边界拆分。为防止非静态调试记录被误缓存，只有 256-byte 对齐的静态记录
进入 cache，完整指针和 opcode tag 仍参与命中判断；abort 清空 valid 位。descriptor cache
使用的是控制路径本地存储，不占 L1BUF 操作数容量。

外部 descriptor 集成回归通过，覆盖 MQR4 v2/v3、MQR4 continue/inline、Dynamic-A8、RMS-A8
重放、非法地址和 MIF 错误路径。Q25FUL2 的 264 条 descriptor 指针在首个 token 装入后可
保持在 cache 中，理论上后续 token 的 descriptor MIF 读取从约 264 条降为 0 条；实际 DDR
计算吞吐仍需 SoC DDR 仿真测量，不能把该理论上限直接当作 1.2 token/s 结果。

验证：`make -C rtl external-desc-integration-test` 通过；`make -C soc sim-qwen25-interactive-build`
使用新的 loader 编译通过。对应实现提交为 `70bd220 perf: cache reusable external descriptors`。

### 2026-09-22：descriptor cache 复位路径收敛

descriptor cache 的命中由 `descriptor_cache_valid_q`、完整指针 tag 和 opcode tag 共同保护，
因此无效 entry 中的 payload 不需要复位。loader 现只复位 valid 位，不再在 reset 分支逐项清零
512 项 tag、opcode 和 2048-bit payload。这样移除了约 1 Mbit 存储的复位扇出，减少 FPGA 综合时
被实现为普通寄存器的风险，同时不改变命中、abort 清空和错误路径语义。该修改不增加任何运行时
周期；命中仍为原来的 `LOAD_OUTPUT` 路径。

验证：`make -C rtl external-desc-integration-test` 通过（`TB_EXTERNAL_DESC_SCHEDULER_INTEGRATION_PASS`）。

同一轮又将 cache 查找组合逻辑门控到 `LOAD_IDLE && cmd_valid_i`。在 loader 正在接收
descriptor、等待 MIF 或没有输入命令时，不再读取 2048-bit cache payload、比较 tag；命中
语义和 miss/错误路径不变。这同时减少了 Verilator 每周期的宽数组访问和 FPGA 数据路径的
无效组合活动，避免性能优化 cache 反过来成为仿真或时序负担。

验证：`make -C rtl external-desc-integration-test` 继续通过。

### 2026-09-22：放宽 descriptor cache 的对齐条件

Q25FUL2 的 descriptor 指针 ABI 只要求 64-byte 对齐。此前 cache eligibility 额外要求
`cmd[7:6] == 0`，等价于把可缓存记录错误地限制为 256-byte 对齐；例如 Q25 的静态指针
`0x1019256780` 低字节为 `0x80`，因此每次 token 重放都会绕过 cache，再次从 DDR 读取同一
descriptor。现改为只检查完整指针的 64-byte 对齐（`cmd[5:0] == 0`），cache 仍保存完整
40-bit 指针和 opcode tag，不会因 index 冲突产生别名命中。

回归测试新增了低 8 位为 `0x80` 的 64-byte 对齐 descriptor，验证首次请求仍按原有 MIF
burst 读取、第二次相同指针零 descriptor 读，并保留跨 4-KiB 边界拆分和错误闭合检查。为避免
测试违反静态 descriptor ABI，内容变化的 compact-wide 记录使用独立指针。

验证：`make -C rtl external-desc-integration-test` 通过（`TB_EXTERNAL_DESC_SCHEDULER_INTEGRATION_PASS`）。
该修复只减少重复 descriptor fetch，不改变指令编码和计算结果；SoC DDR 长对话吞吐需在远端
2-thread 仿真中重新测量。

### 2026-09-24：固定 ChatML 前缀 KV 的临时 SoC 启动测试

为评估启动时预置 KV 是否能缩短已知提示词的首 token 延迟，新增独立的 Q25FUL2 测试副本，
只缓存完整 ChatML 前缀“你好”的 30 个 token。CModel 从现有包的命令图、权重和参数重放该前缀，
导出 24 层共 368,640 字节的 K/V；首个生成 token 为 `108386`（解码文本“你好”）。副本包保存
KV 前缀、token 数、FNV-1a 64-bit token 序列校验值和预计算的首 token。交互固件仅在新会话首轮、
输入 token 数及校验值完全匹配时命中；其他输入继续执行原有逐 token prefill。

远端 SoC DDR 仿真通过：UART 输出 token `108386` / “你好”，并打印
`SOC_QWEN25_CHAT_PREFILL_CACHE_HIT tokens=30 next_token=108386`。此命中路径用时 151,746 SoC
周期（100 MHz 下约 1.52 ms），NPU 执行周期为 0；该结果只说明相同固定前缀可以跳过 prefill，
不能作为普通输入的 token/s 性能，也不验证 cache miss 以外的长对话语义。测试包位于远端
`.work/qwen2_5_0_5b_int4/qwen25_nihao_prefill_cache_test_20260924/`，UART 记录为 `soc_uart.log`，
终端文本为 `soc.stdout`。该副本沿用 v31 包的 `release_sampling_executable=false` 能力标志，
因此 32K release-sampling preflight 仍未通过；本轮只验收精确前缀的一 token 快速路径。通用
Q25FUL2 导出产物与默认导出逻辑均未改变。

### 2026-09-26：拒绝固定前缀缓存作为真实推理验收

固定 KV 命中只验证缓存返回值，不能证明 SoC 能在运行时完成 prefill，因此不计为“你好”真实推理通过。
此前未缓存的远端 SoC 运行使用 32K v31 包和完整 30-token ChatML 输入；截至
`sim_cycles=5.28e9`，固件已打印到 `SOC_QWEN25_CHAT_INPUT_READY index=26`，尚在处理输入前缀，
没有 `SOC_QWEN25_CHAT_TOKEN`，`program_error_status=0`。它表现为真实 prefill 极慢，而不是已经观察到
的硬件错误。该旧进程已被停止，避免继续占用远端 CPU。

现以未写入 prefill KV 的原始 v31 包重新启动完整 SoC 仿真，输入仍为相同的 ChatML“你好”前缀，
上下文上限 32768，生成上限 1；启动命令不启用 cache 命中包。远端任务与 UART 重建日志为：
`.work/logs/qwen25_soc_nihao_uncached_20260926.sim.log`、
`.work/logs/qwen25_soc_nihao_uncached_20260926.stdout`。待其输出 token 后，必须与同包 CModel
完整前缀结果 `108386`（文本“你好”）逐项核对；在出现该 token 前，SoC 真实推理仍未验收。
### 2026-09-29：Online Softmax/PV 复用 score 权重

`npu_complex_online_softmax_pv` 原先按输出 lane 重复读取每个 score，并对同一个 score 重复执行
`exp(score - merged_max)`。现改成 score-major：每个 score 的权重只算一次，再顺序用于 64 个 value
lane；每个 lane 的 FP32 multiply/add 顺序保持不变。同步重排 CModel，避免参考后端继续重复算指数。

RTL testbench 同时补上非均匀 FP32 score 检查，并修正 FP32 score 奇数索引地址漏加 4-byte lane
offset 的问题。该问题此前会把 score `[0, 1]` 读成 `[0, 0]`，旧测试未覆盖数值结果。

相同 Verilator/L1 模型下，INIT/UPDATE 的 128-score 用例由 3,392,222 cycles 降到 402,122 cycles
（8.44×），L1 read 请求由 16,707 降至 8,515；2-score 与 3-score 尾块分别为 8.21×、8.28×。
`make -C rtl/engines complex-online-softmax-pv` 与 `make -C cmodel test`（44 项）通过。该结果是
Complex 算子级数据，不代表整模性能比例。远端已用同一 32K Q25FUL2/v31、完整 ChatML“你好”输入、
DDR timing 和 2-thread O3 SoC 仿真启动整机 A/B，日志：
`.work/logs/qwen25_soc_onlinepv_opt_nihao_ddr_20260929.sim.log`；待取得共同 SoC 周期窗口后再报告
整机 prefill 加速。跨 position 的 layer-major 权重复用仍未实现；该处记录的 1.5 token/s 是旧阶段目标，已由 2026-09-29 的 2 token/s 总体目标取代。

### 2026-09-29：SoC 性能验收目标调整

当前整机目标为开启 DDR 时序仿真的 SoC 在 100 MHz 等效频率下达到 **2 个完整输出 token/s**，并保持 `xc7a200tfbg484-3` 上 120 MHz FPGA 综合/实现 setup WNS 为正。周期口径为平均不超过 50M SoC cycles/完整输出 token；prefill position/s 单独作为阶段诊断，不等同端到端 token/s。

score-major Online Softmax/PV 的 8.21–8.44× 算子局部提速及 CModel/RTL 回归已完成；完整 ChatML DDR SoC 运行与 120 MHz Vivado flow 尚在执行，暂不宣称满足整机吞吐和时序目标。

### 2026-09-29：Online Softmax/PV 四 lane 乘加流水

在 score-major 和 64-bit L1 word cache 基础上，将每个 score 的 value 加权累加改成 4-lane
并行流水：先连续取齐 4 个 value，再用 4 个混合 FMA lane 执行乘法；乘法结果写入小寄存器组后，
第二级并行执行 `lane_num + product`。分开两级是为了保留现有 FP32 `MUL` 舍入后再 `ADD`
舍入语义，避免改成单次 fused-rounding 而改变模型数值。剩余 60 个 lane 以 4-lane 组推进，
不再在每个 lane 间等待标量 FPU 往返。

`make -C rtl/engines complex-online-softmax-pv OBJ_ROOT=/tmp/npu_complex_vec4_20260929`
通过：FP32 两位置、INT16 两位置、INT16 三位置有效尾块及 128-score 用例均通过，检查了
归一化数值、部分和、有效长度和 L1 请求上限。128-score FP32 INIT 用例从上一版 cache 命中后的
397,898 cycles 降为 139,850 cycles（2.85×）；四 lane 版本计算/流水等待状态合计 118,528
cycles，L1 请求仍为 4,291，故本次总周期收益不是来自减少访存。两位置 FP32 用例从 6,415 降到
2,383 cycles。`make -C cmodel test` 仍为 44 项通过。

该优化增加四套 FP32 混合 FMA 流水，资源与 120 MHz 时序尚未由 FPGA 综合确认；四 lane 也只
覆盖 Online Softmax/PV，不可外推为全 Complex 引擎或 SoC 达到目标。DDR SoC 完整 ChatML 和
120 MHz `xc7a200tfbg484-3` 综合/实现仍是后续验收门槛，100 MHz SoC 目标维持 2 个完整输出
token/s。

远端使用系统 `/usr/bin/riscv64-unknown-elf-gcc` 覆盖默认工具链路径后，新的交互式 SoC Verilator
构建通过（32 个编译 job，O3，2 个 runtime threads）。以未预载 KV 的 32K v31 包、真实 46-token
ChatML 首轮输入及 DDR timing 启动三轮长对话；仿真仍在 prefill，首 token 和耗时尚未产生。常规
`make qwen25-soc-chat` 被包的 `release_sampling_executable=false` 结构门禁拒绝，因此当前仅通过
交互 Python 前端直接启动同一仿真器做诊断，结果不会记为部署包验收通过。远端 120 MHz 全 SoC
Vivado 新 RTL flow 已进入综合，最终资源和 WNS 尚未出具。

### 2026-09-30：区分 Q25FUL2 可复用图与单位置数值包

SoC 32K Q25FUL2 的头部 `position_count=1` 表示一条可复用程序，不表示只能运行一个位置。
固件原先仅凭该字段进入单位置数值基准分支，导致 Q25FUL2 长会话验收实际只启动一个数字基准
token，不能测真实 ChatML prefill、KV 增长或对话性能。分支现在同时要求
`session.reusable_context == 0`，单位置基准因此只适用于 position-specialized Q25FUL1。

随后发现第二处 Q25FUL2 兼容错误：三轮验收入口要求 `position_count >= 1129`，把可复用包的
单条静态描述符数误当成位置数，因此在 `session_init` 后以 `EPACKAGE` 退出。现在该长度门禁仅对
Q25FUL1 检查 `position_count`，Q25FUL2 改按 KV 容量检查。包头与描述符检查确认 v31 包具有
32K KV 容量、可复用图、在线 Softmax/PV 标志及有效命令区间。修正后的远端 DDR 仿真已进入真实
首轮：`prompt_tokens=46`、`expected_tokens=61`，日志为
`.work/logs/qwen25_soc_ddr_2tps_reusable_fix_20260930.stdout`（UART 文本）和
`.work/logs/qwen25_soc_ddr_2tps_reusable_fix_20260930.sim.log`（仿真诊断）。首 token 尚未产生，
因此长对话语义与吞吐结果仍待运行完成。远端 full-app 构建需显式传入
`RISCV_SYSROOT=/usr/lib/picolibc/riscv64-unknown-elf`；未指定时系统 `riscv64-unknown-elf-gcc`
找不到 `string.h`。

同一轮全 SoC Vivado `AreaOptimized_high` 120 MHz 综合已成功推断
`npu_program_sequencer` 的命令环形缓冲 RAM；新日志未出现此前
`command_buffer_q`/`command_index_q` 被异步复位强制拆成寄存器的告警。Verilator
`program-sequencer-test` 通过 1,032 条命令与 ID wrap 用例。整机 LUT、WNS 和布局布线仍待
最终报告，故这仅证明该缓冲存储推断路径恢复，不代表全 SoC 资源/时序验收通过。

### 2026-09-30：Dynamic-A8 INT8 absmax 分段流水候选

全 SoC 120 MHz 旧综合报告的最差路径曾落在 L1 响应到 Dynamic-A8 INT8 `absmax` 更新。为把输入
beat 的 8-lane 局部归约与跨 beat 全局最大值更新分开，本轮将局部 beat 最大值寄存，再由下一拍
更新全局最大值；最后一个 beat 进入一个 drain 状态，保证其最大值进入 scale 计算前不会被漏掉。
L1 响应仍可每周期接收一个 beat，没有为扫描流插入 backpressure。

远端 `make -C rtl/engines complex OBJ_ROOT=/tmp/npu_complex_pipe_20260930` 全量 Complex
引擎测试通过，覆盖 INT8 Dynamic-A8、奇数尾部、空行、数值异常及其他 Complex 运算。该流水候选
尚未进入 SoC 仿真二进制，也未由 Vivado 对当前版本出具面积和 WNS；因此暂不宣称降低整机周期或
满足 120 MHz。下一步以子模块/全 SoC 时序报告确认关键路径是否离开该归约链，再运行同一
Q25FUL2 DDR token 对照。

### 2026-10-01：补充 Matrix/Complex 并发在途调度验证

调度器已有 DMA/Matrix 并发覆盖，但 `tb_scheduler_join_fence` 原先没有同时覆盖 Matrix 与
Complex。测试现新增一组 GEMM 与 FP32_ADD 命令，分别确认两类引擎收到正确 command ID，且两路
done-ready 同时有效，证明调度器允许 Matrix 和 Complex 工作重叠在途。`make -C rtl control-test`
通过，包括新增用例及原有 join、fence、依赖扫描和 inline scheduler 回归。同步修正
`ram-attribute-check`：保留明确的 block-RAM 推断声明，只允许约 2 Kibit 的 QACT SiLU 查表作为
distributed RAM，其余 distributed RAM 声明会使检查失败。该策略不会把存储转成 LUTRAM 来省 BRAM，
也避免旧检查将所有合法 BRAM 属性误报为违规；当前 RAM 检查通过。

该结果只验证 scheduler 发派及活动槽并发，不代表两个数据通路已在 SoC 互不争用 L1/AXI，也不
证明 DDR 带宽利用率、PE 利用率或 token/s 指标已达标；这些仍需集成仿真计数器和 DDR 模型测量。

### 2026-10-01：MQR1 仿射校正收窄与 Matrix 回归复核

为验证 `npu_matrix_requant_pipeline` 的 INT8 zero-point 窄化候选，重新运行
`make -C rtl/engines matrix-direct-array`。完整 Direct Array 回归通过，覆盖 W4A4、W4A8、累加和
MQR2/MQR3 紧凑格式路径；Qwen 下投影 K=4864 用例显示 `pe_active=9728`、`pe_available=9728`，
其余 K=256/896/1024/1280 grouped profile 也相等，即**PE 计算窗口内**槽位利用率为 100%。这不等于
含 DMA 等待的整 token 利用率，也不能证明 Matrix/Complex 在 SoC 上已达到 95%。

同时运行 `make -C rtl/engines matrix-mqr4-wide`，wide summary、reduce 和 final-RNE 回归通过。
本轮由本机 Icarus 执行，因为当前远端同步仍失败；回归证明功能语义，没有测 LUT、WNS、DDR 流量或
完整 SoC 周期。MQR1 位宽收窄仍是待远端 Vivado OOC A/B 的面积候选，不将部分积位数代理记为 LUT 收益。

### 2026-10-01：Complex Online Softmax/PV 合并相邻 numerator 读取

`ONLINE_SOFTMAX_PV` 的 persistent numerator 是连续 64 个 FP32 值，L1 每次返回 64-bit beat。此前
`UPDATE` 与 `FINAL` 逐个发起 32-bit lane 读取，同一个 beat 的另一个 lane 随后又从 L1 重读。本轮在
Complex 模块中增加单项 64-bit numerator beat 暂存，以物理 beat 地址（`read_addr[19:3]`）为 tag；命中时
从缓存 beat 选取对应的低/高 32-bit 值。缓存只是一项寄存器，不是 LUTRAM；任务启动时失效，未改数学
公式和外部状态格式。非 64-bit 对齐的状态地址也按实际 beat 地址匹配，不假定相邻 lane 总在同一拍。

`make -C rtl/engines complex-online-softmax-pv` 的 Verilator 回归通过，包含新增的 128-score UPDATE、
FINAL 和 4-byte 对齐但非 8-byte 对齐状态用例。固定两分数测试中，UPDATE 的 L1 请求从 **199 降至
167**（-16.1%），仿真周期从 **4246 降至 4214**；FINAL 请求从 **130 降至 98**（-24.6%），周期从
**1898 降至 1866**。在未 8-byte 对齐的状态记录上，INIT/FINAL 数值逐 lane 一致，FINAL 使用 99 次
请求并通过检查。额外的 128-score UPDATE 用例在候选上为 **4,326 次 L1 请求、141,681 周期**，并
校验 sum/numerator 从 128 正确累计为 256；它用于覆盖真实长度路径，本轮没有在无缓存 RTL 上重跑这一
长用例，因此不报告其对照增益。所有测试仍输出期望 PV 值。

这减少重复 L1 beat 请求，但小型单模块用例的周期收益有限，不能据此推算完整 token 的 DDR 带宽或
SoC token/s；该寄存器新增的面积也尚未由 Vivado 量化。远端 SoC 仿真应进一步测量实际 Qwen attention
层的 Complex cycles、DDR beats 与 Matrix/Complex 重叠率，远端链路恢复后再确认全局吞吐和 120 MHz。

### 2026-10-01：恢复 DMA L1 COPY 完成握手连接

DMA 引擎回归在 `COPY_1D` 对齐 L1→L1 快路径中超时：控制器停在 `ST_L1_COPY_RUN`，流水已完成读入，
但写请求输出未驱动，因而无法退休写响应。检查工作区差异发现 `l1_copy_write_req_*`、
`l1_copy_write_rsp_ready_o` 和 `l1_copy_progress_o` 的连续赋值曾随 descriptor 结构赋值整理一起被删除。
已恢复这六条模块边界连接，保留 descriptor 的字段级组合赋值。`make -C rtl/engines dma-engine`
回归通过：64-byte L1 COPY 为 61 cycles、8 次 L1 读请求；byte-pack 和 8-KiB burst 用例也通过。
这次修复恢复已有功能，不是双 DMA 并行或性能提升证据；local COPY 与外部 DDR DMA 的任务槽隔离仍未实现。

### 2026-10-02：MQR4 v4 多行批处理的 RTL 与编译器合同回归

为核对编译器 `batch_rows=2` 导出的 MQR4 v4 描述符与 RTL 行步进语义，在 `tb_npu_matrix_mqr4_engine`
加入两行端到端 ACCUM→REDUCE→FINAL 用例。两行使用不同 activation 向量、独立 M4TS state、summary、wide
scratch、shift 与输出区域；测试逐行逐列对照整数参考结果。回归发现并修正了测试夹具中的地址重叠：第二行
activation 原先覆盖 weight panel，第二行 state 原先覆盖 summary；把它们迁至独立 L1/测试存储区后，数值
对照通过。MQR4 v4 的三阶段周期分别为 858、235、274 cycles；既有 v2、v3 compact-wide、dense shift=64
用例也在同一 `make -C rtl/engines matrix-mqr4-exec` 远端 Verilator 回归中通过。日志：
`.work/logs/goal_mqr4_batch_verified_remote_20261002.log`。

远端运行 `AwqW4A8LoweringTests.test_mqr4_batch_graph_shares_panel_and_keeps_rows_private` 通过，确认两条
`DYNAMIC_A8` 行指令配一组 `rows=2, descriptor_version=4` 的 Matrix 阶段描述符，state/summary 按行私有，
输出 DMA 合并。对 `K=256,N=32` 的 compiler fragment 计数，两个单行 fragment 合计 10 条 Matrix 命令、
而两行批处理 fragment 为 5 条，Matrix 命令数减半；两种形式各需两条 DYNAMIC_A8。这个静态图计数说明
批处理减少了按行重复发射的 Matrix 阶段命令，不等价于 DDR 带宽、整 token 周期或 PE 利用率已经改善；还须
在 Qwen SoC DDR 仿真中测量 command issue gaps、DMA beats、Matrix/Complex overlap 和 PE active cycles。

### Matrix Scalar PE 结果捕获流水（2026-10-02）

为切断 PE context BRAM 读出到 Scalar 64-bit 累加器的同周期跨层路径，Scalar datapath 先将 PE 的 32-bit
响应写入本地结果寄存器，再由下一拍的 commit 更新累加值；控制器只在最终输出/局部部分和写回路径插入
commit 状态，非最终 MAC 迭代继续发起下一组取数。这样保留 PE 个数和阵列逐拍吞吐，增加的是 Scalar 累加提交
边界的一拍延迟。`make -C rtl matrix-stream-test OPT_FAST=-O0 OPT_GLOBAL=-O0` 通过：12 个任务（8 GEMM、4
GEMM_ACCUM）全部完成，task gaps=0、L1 request wait=0。该合成 testbench 的窗口统计为 963,764 cycles、
shared-MAC 请求 65,536 cycles；测试没有 DDR timing，不能据此代表 Qwen SoC 吞吐或 95% PE 利用率。

### Qwen2.5 reusable-context 的 GATHER token-index 地址修复（2026-10-02）

32K SoC reusable-context 在第二个输入位置触发 `GATHER_ND` 外存越界。检查确认动态 token index 与复用激活区可能发生生命周期/地址别名；编译器将 4-byte `full_token_index` 放到 1 MiB L1 的末尾保留槽 `0xFFFF0`，并增加构图测试确保它不与声明的 L1 tensor 重叠。远端 v32 SoC DDR timing 双输入回归到达 `INPUT_READY index=0/1`，生成两步并以 `VERILATOR_SOC_QWEN25_CHAT_PASS` 结束，未复现 MIF fault；聚焦构图单测通过。

该回归输出 token ID `14, 16`，没有同 Python/AWQ oracle 比对，故只确认连续位置的 GATHER 与程序完成，不证明回答语义正确。每步约 62.6M SoC cycles（约 1.60 token/s@100MHz），也未达到完整模型目标；计数和性能边界见《SoC吞吐木桶效应分析》2026-10-02 条目。
### 2026-10-03：ONLINE_SOFTMAX_PV 向量流水与访存复用验证

针对 SoC 32K 三轮仿真中 `ONLINE_SOFTMAX_PV` 占 Complex active cycles 约 52.8% 的遥测，
当前工作树中的候选按 score-major 顺序处理：每个 score 的指数复用到 64 个 value lane，
L1 返回的 64-bit beat 以小缓存复用；numerator 更新每次并行处理 4 lanes，并复用同一组
流水 FMA。PE/矩阵吞吐合同不变。

`make -C rtl/engines complex-online-softmax-pv OBJ_ROOT=.work/goal_complex_softmax/current`
通过完整 Verilator 回归，覆盖 FP32、INT16、尾块、128 项 chunk、64 lane gather/store 和非
64-bit 对齐 numerator。128 项 FP32 INIT 为 139,850 cycles / 4,291 L1 requests，UPDATE 为
141,681 cycles / 4,326 requests，FINAL 为 1,866 cycles / 98 requests；数值检查通过。当前
两项主要局限是 INIT/UPDATE 每项仍有约 4.3K 个 L1 请求，且四 lane 向量计算仍逐组串行等待乘/加
流水，故此模块回归不能证明 Complex 已达 95% 全局利用率，也未证明 SoC token/s 有提升。

从 HEAD 取出的旧标量 RTL 在两项长度为 2 的初始化上分别为 53,222 cycles / 327 requests，
但其完整结果门禁输出 1.5，而该测试向量的正确 softmax 加权结果约为 1.731；基线功能失败，
故该数字只能说明结构/访存模式不同，不能作为等价功能的加速比。后续需要先建立数值等价的
标量参考，再做同源、同输入的 cycle/read A/B；若要继续降耗，重点是把连续 4-lane 运算改为
跨 score 的流水调度，并降低初始化时 state/score/value 访问中的 L1 往返次数。

### 2026-10-03：ONLINE_SOFTMAX_PV 四 lane 连续发射与 RAM 暂存

后续候选为 64-lane PV value/product 设置 4 个 16×32-bit 同步 RAM bank。模块先按 score 读取
value row，再以 4 条 shared-FMA pipeline 连续发射 16 组乘法，随后读取暂存 product 并连续
发射 16 组 numerator 加法；FMA 返回的 6-bit tag 将结果写回正确 lane。每周期仍只发一个 L1
请求，RAM 使 4-lane gather/store 不再由 64×32-bit 多端口寄存器阵列实现。

Fresh Verilator `complex-online-softmax-pv` 回归通过 FP32/INT16、尾块、128 项 chunk、FINAL
归一化及非 64-bit 对齐 numerator。固定 128 项 FP32 输入时，INIT 为 **78,666 cycles / 4,291
L1 requests**，UPDATE 为 **80,497 cycles / 4,326 requests**，FINAL 为 1,866 cycles / 98
requests。相同工作树前序标量四 lane 等待实现对应 INIT/UPDATE 为 139,850/141,681 cycles，
L1 请求数相同，周期下降约 43.7%/43.2%。短 2 项用例仍约 1.4K/3.3K cycles，收益集中在长块；
该模块级改善不能直接外推为整机 token/s。

完整 `make -C rtl/engines complex OBJ_ROOT=.work/complex_engine_integrated_fresh` 回归通过。
回归同时修正了 ONLINE_SOFTMAX_PV 路由用例的输入初始化：原用 `put32` 写 descriptor 向量，
并未写入 L1 memory；改为 `l1_put32` 后，[0,1] scores 与 [1,2] value rows 的完整 INIT→FINAL
路径通过约 1.731 的数值范围检查。当前结果证明 RTL 路由和功能回归通过，不代表 SoC 性能已达
目标；同步 RAM 的 FPGA 映射、面积/时序，以及 DDR SoC 的完整对话 cycle/token/s 仍待独立验证。

### 2026-10-04：Matrix 禁用 W4A4、统一 4×8 乘法叶；Complex 浮点复用结构核查

Direct/Scalar Matrix 的 W4A4 执行组合已关闭：Direct decoder 仅接受 INT8/INT16 activation dtype，packed INT4 仅作为 W4A8 的权重格式；PE 的物理乘法叶改为 8 个有符号 4×8 单元。W4A8 每 PE/cycle 形成 8 个 MAC，INT8/W6A8 形成 4 个，INT16 形成 1 个，四个 PE 合计分别为 32/16/4 MAC/cycle。Matrix 输出 INT4 requant 仍保留，它是输出格式，不代表恢复 W4A4 乘法。

`make -C rtl/engines matrix-direct-array outer-pe-packed` 覆盖 W4A8、W6A8、INT8、INT16 与 M=1/长 K；随机 PE 测试运行 400,000 cycles。Scheduler smoke 检查 INT4 Direct descriptor 被拒绝；编译器单测确认 INT4×INT4 MatMul 编译失败并给出 W4A8 提示。测试通过。量化/Direct 指令 ABI 未增加字段。

Complex 结构检查确认当前 RTL 已将任务 FSM 放在 `npu_complex_controller`、微操作数据通路放在 `npu_complex_datapath`/`npu_complex_math_seq`，并有两条 `npu_mixed_fma_pipeline` 共享通道覆盖 FP16/FP32 FMA、FP32 ALU 与部分量化流。FP32 add/sum stream 仍各自保留满足流式吞吐的加法 lane；本轮没有把它们强行并入共享 FMA，因为这会改变并发吞吐合同。完整 `make -C rtl/engines complex complex-online-softmax-pv` 功能回归通过，包含 FP32/INT16 在线 Softmax-PV 数值检查；本轮 Complex RTL 未改动。

### 2026-10-04：TRANSPOSE_2D 连续二维 stride lowering 修复

Attention lowering 会为连续二维张量给出 `[row_bytes, 0]` 的 stride 数组，而 assembler 的 `TRANSPOSE_2D` 编码只接受硬件字段表示的源行 stride；此前直接把数组交给整数解析，导致 Attention 编译和两阶段装配测试失败。Assembler 现在检查二维 stride 的末轴为零、验证目标转置输出为连续行布局，并将源行宽等于紧凑行宽的情况编码为硬件已有的连续布局值 0；非连续源行仍受 16-byte stride 单位限制。远端 `test_direct_outer_schedule` 与 `test_model_compilation` 共 77 项全部通过。

### 2026-10-06：DMA PACK/SPLIT 同空间读改写状态捕获修复

为缩短 `npu_dma_datapath` 中按描述符比较 `src_space == dst_space` 的读响应控制路径，该比较结果被寄存为 `same_space_q`。回归发现 PACK/SPLIT 会跳过普通 shape 初始化分支，旧代码只在 `shape_start_i` 时锁存，导致字节模式同空间传输没有捕获 RMW 原数据。现将属性锁存移至所有 descriptor 的 `ST_CHECK` 周期。远端 Verilator 5.048 `make -C rtl/engines dma-engine` 通过，覆盖 aligned/unaligned PACK、SPLIT 和 8 KiB 快速 burst；其中 256-beat burst 相比 16-beat 少 744 cycles。超时诊断也改为读取 FIFO 的 ready/valid 接口，避免依赖 FIFO 内部 generate 分支名。


### 2026-10-07：通用计算/访存预算与分块缓冲生命周期分析器

新增 `compiler/traditional/compute_memory_balance.py`，按矩阵形状、实际 DMA 字节、PE 数和目标有效率计算 MAC/访存周期下界，并区分 decode 与多行权重复用的 prefill。分块模型分别将输入槽最后读者绑定到 Matrix、输出槽最后读者绑定到最终 STORE；全行归约未完成或 output scale 未确定时，拒绝套用逐 tile elementwise 消费模型。读写 DMA 默认共用资源，避免未验证全双工时高估吞吐。

远端 `python3 -m unittest compiler.tests.test_compute_memory_balance -v` 的 5 项测试通过，覆盖 decode/prefill 不同瓶颈、额外流量、双槽依赖和全局归约屏障。该工具输出是规划下界，尚未接入正式指令生成器，也未证明完整模型性能改善；设计与限制记录在《NPU计算与访存平衡及分块重叠设计》。CPU/SoC 参数和物理 PE 数未在本次工具变更中调整。

### 2026-10-07：通用 Direct compact 输出按任务窗口分块消费

静态 Requantize/ACT 的 compact-C 消费块由固定 256 改为按 task_entries 和输入/输出位宽选择、保持双端 64-byte 对齐；默认 INT8 输出 64 元素、packed INT4 输出至少 128。保持完整 K、span/event 依赖与全行动态量化屏障，不修改 CPU/SoC 配置。80 项远端编译器测试通过；M=1/K=32/W4A8→Requantize→SiLU 的同源 CModel A/B 输出一致，N=256 总周期 6,876→6,653、N=512 为 13,474→13,029，Matrix/Complex 重叠增加，DMA 活跃周期不变。设计、全部指标及验收边界见《NPU计算与访存平衡及分块重叠设计》第 7 节；这不是完整模型性能验收。


### 2026-10-07：Direct 权重按列面板预取与精确 A/B 读取依赖

普通驻留 Direct 的 packed B load 按完整消费窗口拆分；Matrix 声明实际 A/B 及续算 C read spans，仅等待覆盖该范围的 load。权重仍一次加载、同一 L1 分配、跨 M tile 共享；小于 4 KiB 的窗口保留整包搬运以避免指令启动开销。多 K 分片的 admission group 加入 K 起点，保持原权重块与全部 M tile 的执行顺序。没有修改 CPU/SoC 参数、量化数值合同或物理 PE 数。

远端九组 CModel A/B 输出一致，K=896/N=256、512 总周期分别 27,374→24,597（−10.14%）、54,260→49,665（−8.47%），DMA/计算重叠从零增加到 2,973/4,833。K=32 小传输两组周期不变，M=16/K=128/N=256 仅改善 0.41%。完整指标、首次回归暴露的 K 调度顺序问题及修复见《NPU计算与访存平衡及分块重叠设计》第 8 节；本轮不是完整 MQR4 LLM 或 SoC 性能验收。DMA 审查确认目前仅一个独立任务上下文，读写全双工尚未实现，不作已完成声明。


### 2026-10-07：MQR4 单 lane 摘要流水与实际缩放瓶颈

删除单 scale lane 不再需要的两级 TILE_MAX 归约、三项 64-bit 中间寄存器及越界第二路引用，保留移位/溢出注册边界、全行尺度和一次最终 RNE。远端完整 Matrix 输出回归和 profile 错误排空通过，16-column ACCUM 665→633 cycles，双行 1326→1262；通用 Matrix/Vector OOC 61,159→61,015 LUT，100 MHz setup +0.988 ns 不变，120 MHz 复核仍 −0.714 ns。256-cycle child 的并行/在途错误排空检查通过，64-cycle 理想 child 的 context overlap 两版都失败，保留为吞吐短板证据。实际两组 scale 占 256 cycles、FINAL 算术占 160 cycles，说明下一步要流水化 scale issue/retire 与 context 供给。完整计时、DDR 匹配和 CModel 四列估算与 RTL 单 lane 的差异见《NPU计算与访存平衡及分块重叠设计》第 9 节；面积证据见面积日志 7.159。未修改 CPU/SoC 或宣称完整对话性能达标。


### 2026-10-07：MQR4 共享列流水、profile 提前释放与实际阵列吞吐回归

将 MQR4 ACCUM 逐列串行乘加改为两拍 issue 的 column-tag 流水，复用原两个 32×24 limb、一个 80-bit shifter 和深度 2 标准 metadata FIFO。旧 multiplier 默认握手保留；PIPELINED 选项的符号/错误和数据按固定四拍传递。最后一列输入捕获后，下一组 profile 重用原参数表，已接受乘积同时退休；不复制第二参数 bank。RED2 移位输入使用既有 TILE_MAX 注册边界，避免共享移位器导致的跨状态组合长路径。主 controller 1,918 行，新增 helper 173 行。

远端生产源码回归：连续乘法 3,133 例、独立列参考 4,097 例（II=2）、默认旧乘法 1,013 例；profile/完整 Matrix v2/v3/v4、tail/dense、Direct/context fault、batch row 隔离均通过。新增“末列数值错误时下一组 L1/Direct 已在途”用例，确认排空已接受子任务和 memory stream 才 DONE。严格 64-cycle Direct 的间隔为 67/76/74，scale_overlap=32、context_overlap=35，原不超过 76-cycle 门槛通过。

同源实际 Matrix、驻留 L1、compact v3、16 列的 ACCUM：K=256 **601→459**，K=896 **1,486→1,074**，K=4,864 **6,973→4,887 cycles**。最后一组完整 ACCUM+REDUCE+FINAL **7,367→5,281（−28.32%）**，全部整数宽域与一次 RNE 输出一致。物理 compute window=2,432、steps=608、active/available slots=9,728/9,728；窗口虽满，ACCUM 窗口占比仅 49.76%，完整三阶段实际 14.74 MAC/cycle，仍有供给/控制/收尾短板。不得写成 DDR/完整模型 token/s 或已实现全程 PE 95%。

通用 Matrix/Vector OOC 是以 **+0.72% LUT** 换吞吐，100 MHz setup 余量接近基线；不是面积优化成功，120 MHz 和全核面积目标仍未通过。具体资源、时序及拒绝候选只记于《NPU面积优化日志》7.160；设计、带宽匹配、分块归约限制与复现命令见《NPU计算与访存平衡及分块重叠设计》第 10 节。源码实验与远端最终生产回归日志：`.work/mqr4_scale_context_pipeline_20261007/production_final.log`。CModel 粗粒度时序模型、完整 DDR/SoC 对话仍需后续校准/验收，不为获取性能数字而人为减少模型周期。


### 同步 BRAM context 的阵列回归修正（2026-10-07）

独立阵列 TB 仍以已经移除的 W4A4 执行模式作为正向乘加参考，且在改变 context 地址后不等待同步 BRAM 的采样边沿。未改动的生产 PE 也在原 TB 上失败：首个 INT4 case 得到 0 而期望 408；修正 unsupported 参考后，full-tile context 8 得到前一地址的 7756，而期望 1186。两个失败是测试合同陈旧，不能归因于本轮旁路候选。

保留 unsupported INT4 测试，改为验证它不能累加乘积；支持的 INT8/INT16、全部 topology/context 仍用独立整数参考。context 读值检查移到地址被同步采样之后，不增加 DUT 延迟、不放宽数值门槛。新增 `make -C rtl/engines matrix-array-context`，纳入标准 engine test。远端生产源码实跑为 `TB_NPU_RECONFIGURABLE_MATRIX_VECTOR_ARRAY_PASS`，日志 `.work/pe_context_mapping_20261007/production_array.log`。

本轮三个 PE context 写法候选均通过 12,000-cycle 随机基线对照，覆盖写入/读出碰撞、seed 与旧 product 对不同 bank 同拍写入、clear/reset、INT8/INT16/W4A8/W6A8。实际 Direct 默认与 `+panel_gaps`、Matrix MQR4 v2/v3/v4/tail/dense 均通过。但 LUT 全部增加，所以没有修改生产 PE；资源结果仅记《NPU面积优化日志》7.161。不能用基线等价测试替代独立算术测试，亦不将局部回归称为 SoC 长对话验收。


### Direct 的物理 PE 利用率口径修正（2026-10-07）

四物理 PE 执行一个逻辑 step 要经过四个 phase。旧 Direct TB 以逻辑 step 数除以窗口周期，得到满阵列的 `pe_steady_x1000=250`，这不是物理 PE 利用率。本轮保持既有独立输出、logical step、active slot 和窗口计数断言，改为输出 raw `logical_steps/physical_window/active_slots/available_slots`；窗口利用率为 `active_slots/available_slots`，完整任务利用率为 `active_slots/(4×task_cycles)`，两者都包含空间空槽；padding 比例另列。没有改变 DUT、性能计数器或执行周期。

新增 `make -C rtl/engines matrix-direct-array-verilator`，便于远端没有 Icarus 的环境复现，主机 C++ 编译使用 `-O3`，仿真 worker 仍为默认单线程。远端生产源码默认和 `+panel_gaps` 均通过全部数值/握手检查。M=16/N=16/K=1024 的 INT8：task=16401、window=16384、active/available=65536/65536，窗口 100%，完整任务 99.896%；注入握手空窗后 task=16418，窗口仍 16384。M=1/N=13/K=65 的 native W4A8：task=98、window=38、active/available=117/152，窗口 76.97%、完整任务 29.85%；空窗版本为 102/41/117/164。尾列填充和供给气泡不能合并当成相同原因，更不能要求小尾块仍有 95% 物理槽利用率。

日志位于 `.work/direct_result_decode_20261007/production_telemetry.log` 和 `.gaps.log`。这是独立 Direct/L1 fixture，尚未覆盖完整 MQR4 收尾、DDR/Complex/模型/UART；满尺寸矩阵的 100% 窗口不代表 token 内 100% 或全 SoC 性能完成。


### 2026-10-07：Direct 缓存编码保持原始部分和与饱和输出

将私有结果缓存改为固定槽写入，通用缓存保存 raw INT32 加正/负溢出标志，PE 48/64-bit 累加和 vector 原值响应保持不变。普通输出仍 SAT32，MQR4 partial 始终取 raw low word，不改变量化合同或 ISA。新增 INT8/INT16 正负 seeded overflow、INT16 大乘积饱和检查，并对普通 Direct row 的 raw word 作独立 64-bit 参考校验。

远端同源 A/B：旧 15 项 Direct 默认/空窗记录和 18 项 MQR4 phase 周期均相同；新增 19 项 Direct 默认、panel_gaps、saturate_int16 的输出、原始低字与周期全部一致。实际生产路径的上述三项 Direct 加完整 Matrix v2/v3/v4/tail/dense 回归全部通过。日志与周期 JSON 为 `.work/direct_result_decode_20261007/production_selected*.log`、`narrow_cycles_comparison.json`。未改变 PE 数、吞吐、数值精度或 CPU/SoC；面积与未解决的 120 MHz/hold 问题仅记面积日志 7.162。


### 2026-10-08：MQR4 FINAL 预取与输出消费槽生命周期

- 复用现有宽值/shift 缓存，整块预取后归一化，不增加 lane、改精度或缩减 PE；v2/v3/v4、dense、尾列独立整数参考通过。K4864 FINAL 275→233 cycles，完整三阶段 5281→5239；不能将阶段 −15.27% 当作完整模型收益。
- 实际生产 Matrix 回归使用六周期、多在途 L1，默认/确定性周期停顿、wide response 0/3/15 错误全部通过；核对 fault 地址、请求/响应配对以及 DONE 前排空。profile/group mock 和 K256/896/4864 回归通过。
- 编译器 FINAL/DMA 仅等待真实输出槽最后读者；相同/部分重叠槽和单 Complex scratch 保留必要依赖。31 项远端测试及 HEAD 隔离 4 项回归通过；完整 DDR SoC 对话吞吐尚未据此验收。
- 设计与测量口径见《NPU计算与访存平衡及分块重叠设计》第 13 节；面积另记面积日志 7.163，不调整 CPU/SoC 配置。


### 2026-10-08：Direct 子任务空窗计数与面积报告来源复核

长 K 回归增加 Direct acceptance→completion、PE window 和 panel 握手计数，不修改 DUT。远端实际生产 K256/896/4864 数值检查通过：每 group child 121 cycles、PE window 64、panel read 16；K4864 合计 task=4598/window=2432，2166 cycles 在有效计算窗口之外。阶段量化 II=2 已不是主要空窗；下一步先拆分 Direct 供给、命令启动和输出/drain，不能直接归为 DDR 等待。详见《NPU计算与访存平衡及分块重叠设计》13.1。

复核远端发现旧 Direct requant controller，已经同步当前 Matrix 源码。Matrix/Vector OOC 脚本将时钟 XDC 放在 synth_design 前，并保存实际 source SHA-256 与配置，防止不一致报告参与面积对比；不改变 CPU/SoC 配置。更正后生产 OOC 正在执行，冻结同源实验与该报告分别保留。


### 2026-10-08：校正源码后的生产 OOC 完成

远端真实生产 Matrix/Vector OOC 完成，同源冻结候选的 53,971 LUT/39,713 FF/47 DSP 及 setup/hold 结果均复现。31 个输入 RTL 的本机/远端 SHA-256 相同；生产 Direct panel_gaps、Matrix K256/896/4864 数值回归通过。报告与 post-run 哈希在 `.work/mqr4_final_prefetch_20261007/production_ooc/`；120 MHz 和 hold 尚未通过，完整 DDR 对话性能未据此验收。


## 2026-10-08：通用 PE seed context 压缩与 L1 供给拆分

生产 generic 64-context pipelined PE 将完整 signed 48-bit seed 合入已有 64-bit accumulation state；不改变任何 ISA、量化 profile、公开结果、PE 数或节拍。远端旧/新逐拍对照 12,000 拍及独立 384 项全位宽 seed/overflow、W4A8/W8A8/W6A8/W16A16/SHIFT oracle 通过。Direct 默认、panel_gaps、INT16 饱和、阵列和完整 MQR4 回归通过；K256/896/4864 的原始阶段与物理 window 周期不变。面积数据仅记录于面积日志 7.164。

长 group TB 增加各 Direct child 状态占用与 scalar L1/panel ready 停顿。新增 `make -C rtl/engines matrix-mqr4-supply-profile` 保持原 single-beat 默认，再用两拍、16 在途的 pipelined L1 比较同一算术；两种 oracle 都通过。K4864 child 121→101、A fill 32→18、store/wait 16→10、PE window 64 不变；完整三阶段 5239→4429。该收益来自 TB 供给合同，**不是生产 RTL/DDR/token 收益**，没有通过减少 CModel 估算周期宣称达标。细节见《NPU计算与访存平衡及分块重叠设计》第 14 节和 `.work/pe_seed_fold_20261008/production.supply.log`。

新增 `matrix-pe-seed-accum` 使完整初值数值门禁可从生产目录复现；默认测试仍维持既有输入/响应时序。完整对话、DDR 利用率、Matrix/Complex overlap 和 120 MHz/hold 仍待验收。


## 2026-10-08：Complex OOC 约束与基线可追溯

Complex OOC 脚本改为综合前加载 120 MHz clock/uncertainty，记录实际源 SHA-256 和 profile，保持 generic 默认。远端综合成功；资源/时序和工作区源文件边界只记录于面积日志 7.165。CPU/SoC RTL 与通用算子能力不变。后续 lane 削减仍须验证 issue/tag/退休、数值合同和完整 DDR 性能，不能由 isolated 接口宽度推定不损失性能。


### 2026-10-08：MQR4 私有结果直通及共享缩放控制重构

Direct child 在任务接收时锁存内部 result-only 属性；Matrix 仅在 MQR4 路径置位，独立 Direct 为零。父模块接收已注册的 raw partial 后，子任务不再向无人读取的 compact-C scratch 写回；仍等待 output preparation 和在途乘积/捕获排空，保留独立 Direct 的存储、饱和、requant 与错误行为。无需新 ISA、描述符、模型重导出或驱动参数。共享乘法/移位控制权独立注册，FINAL/summary 使用自身 column，与 ACCUM 的地址选择分离；未增加 PE 或乘法器。

K4864/N16 的真实四 PE、单请求 L1、38 group 独立整数对照：child 121→105，ACCUM4887→4279，REDUCE119/FINAL233不变，完整5239→4631（−11.61%），PE window2432/slots9728不变，取消2432B L1 scratch写回；这不是DDR字节或完整token/s收益。Direct默认/gaps/INT16饱和、MQR4v2/v3/v4/尾列/dense shift、长K256/896/4864、FINAL首/中/尾故障及ready停顿、profile/group流水通过，断言验证bypass无scratch写和DONE前无在途乘积。远端另复核编译器/驱动/CModel两项独立输出回归：DMA/Matrix重叠542cycles、Direct Matrix/Complex重叠98cycles；并行功能存在，但尚非完整DDR会话验收。

最终通用OOC为53112LUT，较已合入seed-fold回增1025，但较本轮初始仍减少859；100MHzsetup+1.318ns，120MHzsetup−0.384ns、hold未通过，不能宣称FPGA120MHz完成。详细取舍及源哈希见面积日志7.166和《NPU计算与访存平衡及分块重叠设计》第15节。CPU/SoC未改动，未削减通用算子或物理PE。

真实L1BUF回归修正旧W4A4测试为当前W4A8（K511尾K填零、完整INT8激活范围、独立点积oracle），同时按acceptance→DONE计时，去掉输出验证BFM的32cycles。默认/四拍尾部响应延迟均343cycles，窗口256、有效PEslot1024：窗口100%、整任务74.6%；四拍延迟确实注入且被缓冲掩蔽。普通compact-C INT8/K1/seed延续为57cycles并通过。日志`production.direct_l1_w4a8.log`；旧指令BAD_DESC失败保留`production.direct_l1.log`。

通用模式补充验收：MQR4 engine/long-group 测试默认改为 `W4A8_ONLY=0`、启用 MQR1，保留参数可单独复核精简 profile。生产通用路径的 FINAL 停顿/故障、v2/v3/v4/尾列与 K256/896/4864 均通过；冻结的 seed-fold 通用基线和候选对照分别为 4,887/119/233 与 4,279/119/233 周期，完整 5,239→4,631，独立整数 oracle 一致。这排除了只在 W4A8 精简参数下取得周期收益的误判；日志 `baseline_generic_long.log` 与 `production.generic.log`。


### 2026-10-08：Complex Online PV 算术复用候选准备（未验收）

建立独立四逻辑端口→两物理 FMA 的分时复用候选：保留原 tag/lane，phase0 暂存与 phase1 原子退休，普通 FP32 双 lane / FP16 八 lane 不变；移除两个专用 online FMA 后预计可避免重复算术，新增仲裁与缓存的净面积必须以 OOC 确认。冻结 22 个源文件与完整基线；准备随机背压/响应延迟、在途 clear 协议测试及完整 Complex A/B，另计 Online INIT/FINAL 周期。向量 online 峰值四→二的削减不能隐瞒，未测完整吞吐前不宣称无性能损失。

远端 SSH 代理与直接连接均超时，rsync 返回 255，未传出源文件；候选尚未编译、仿真或综合，不合入生产 RTL。轻量连接重试进程等待恢复后在远端启动，使用原子 launch lock 防止重复任务；日志 `.work/complex_pair_share_20261008/retry_remote.log`。实验设计、验收门槛与完整路径见《Complex通用算术复用与面积收敛实验》。当前 Matrix+Complex 资源预算和仍为 114,087 LUT，70,000 LUT 目标未达成。


### 2026-10-08：修复 Online PV 单元素尾片与多 lane UPDATE

为复核 Complex 算术共享而新增全 64-lane 非均匀 INT16 数值门禁，发现原生产实现亦失败：单元素尾片在最后 score 的注册最大值比较提交前读取 chunk max；UPDATE 第一个 numerator 后错误地用上一 lane 的 math_result 代替稳定的 old_scale。修复为等待 score_max_valid 排空再转换最大值，并让所有旧 numerator 使用同一个 old_scale。ISA、输入布局及 scale 合同不变，切片边界增加一拍 drain，不影响连续 score 读取。

远端冻结的生产算术结构运行完整 Complex engine 回归通过；新增 INIT/UPDATE/FINAL 使用 score=0、V0[lane]=lane−32、V1[lane]=lane+32，独立 oracle 为最终输出 lane，验证所有 64 lane（含负数和零）；旧 FP32 PV 全 64 lane 也通过。原始失败与诊断保留在 `.work/complex_pair_share_20261008/baseline.extended.run.log` / `baseline.diag.run.log`，修复成功为 `baseline.fixed.run.log`。共享 FMA 候选需另经握手与综合验收，不将其结果混作本修复的验证。


### 2026-10-08：Online PV FMA 共享与停顿时的 bank 读保持

已通过同源数值/协议/OOC后，将四逻辑FP32端口按pair共享已有FMA0/1，去除额外FMA2/3。原子quad的两pair通过phase-tag合并退休；下游阻塞时保持首pair结果和次pair响应，clear与物理流水/FIFO一起清空。PV/num同步RAM只在实际接受一组时预取下一组，避免两拍映射的issue停顿引起跳列。普通FP32/FP16吞吐与ISA保持，Online峰值明确减半。

远端随机协议、飞行clear、稳态192pair/194cycles，以及完整Complex engine的全64-lane非均匀INT16/FP32、INIT/UPDATE/FINAL通过。面积独立记录于面积日志7.167；后续UPDATE/FINAL向量化另行验收，不能把新流水的周期收益算给本共享提交。CPU/SoC RTL和配置没有修改；只补充NPU源码依赖清单。


### 2026-10-08：有限任务窗口内优先准入直接消费者和最早使用的预取

通用编译器的dependency-ready admission保留原子Complex分片组优先，随后优先准入刚完成producer的跨引擎计算consumer，再填充合法未来DMA预取。多个独立ready load竞争时按`prefetch_first_compute_use`从早到晚，而不是仅按原始列举顺序，避免有限Task Table被遥远weight block占用。仍以原RAW/WAR/WAW span和事件约束执行，不删除整行统计/scale屏障，也不假定独立DMA读写task全双工。

远端运行完整模型编译测试及6项CModel流水回归；单独抽取实际提交源码（不包含其余工作区修改）也通过全部6项数值流水回归。日志 `.work/complex_pair_share_20261008/compiler.admission.full.log` / `compiler.admission.staged.log`。现有DMA/Matrix重叠542、Matrix/Complex162、Direct/Complex98、requant/activation528cycles；这些指标与旧回归相同，证明准入调整不破坏数值和依赖，不能宣称完整模型DDR利用率或token/s已提升。


### 2026-10-08：Online PV UPDATE/FINAL 改成共享向量流水

复用已有四bank PV buffer、lane-num RAM与vector MUL/输出流，UPDATE和FINAL不再逐lane往返scalar ALU。old-scale/reciprocal只在阶段边界确定，所有numerator在issue/tag/retire流水中处理；既有SUM、max、状态格式和64个输出保持，不增加PE。清除不再使用的scalar context与寄存器。

远端同源完整engine回归、全64-lane非均匀正负/零及变化max解析oracle通过；普通其他指令周期未变。两物理FMA时INT16 UPDATE2,743→1,484（−45.9%）、FINAL1,946→655（−66.3%）。综合/源身份详见面积日志7.168。CModel仍是粗粒度周期估计，没有根据本微基准伪造完整对话速率；32K/DDR/多轮对话需另验收。


### 2026-10-08：限制连续投机预取，保留有限窗口内的独立计算任务

预取不能占满整个Task Table：当未来load之间有链式事件，而当前另有已就绪的独立Matrix时，持续优先DMA会把计算留在窗口外。准入排序在一次投机DMA后优先暴露已就绪计算；真正的立即consumer和原子Complex组仍优先，只有没有计算可入窗时才继续load链。全部真依赖保留，不增加运行时CPU计算。

新增有限窗口回归用8个事件串联的远期load与一个独立Matrix，要求前两个准入任务同时含DMA/Matrix，且完整图仍拓扑有序；这验证资源窗口不会退化成串行load队列。远端全模型编译74项+流水6项+窗口1项共81通过，独立提交源码的流水6+窗口1也通过。日志 `compiler.admission.bounded.full.log` / `compiler.admission.bounded.staged.log`。完整LLM图仍需同包DDR对照，不把窗口合法性和旧微基准重叠值当作新增token/s收益。


### Online PV 物理 beat 缓存修复及长切片回归（2026-10-08）

numerator读缓存改用物理64-bit beat地址及地址bit2选择FP32半字，修复state基址4字节对齐时错误命中相邻lane的既有叶模块故障。生产顶层仍要求64字节对齐，没有放宽ISA或增加特殊模型布局。原scalar、共享vector两种实现均通过既有128-score/尾片/非对齐叶模块回归；共享版完整engine、所有64 lane、变化max的UPDATE解析oracle通过。

额外同输入全engine128-score测试：scalar四FMA与共享两FMA的INIT为79,376/83,728，UPDATE为81,292/84,351，FINAL为1,946/655cycles。三阶段合计162,614/168,734（共享版慢3.76%），输出全64 lane均为`lane−28.5`。双FMA稳态192pair/194cycles已达结构下界，但长任务仍有大量scalar EXP/读控制间隙，不能以双FMA少量活跃指令证明任务流水饱和。保留共享的面积折中；后续优先流水score/EXP/PV读取而非进一步削减Matrix PE或宣称无性能损失。原始日志`.work/complex_pair_share_20261008/{scalar,candidate}.long128.run.log`；通用OOC及源hash见面积日志7.169。


### 小表单写bank与Online PV寄存地址步进（2026-10-08）

Complex通用INT8 lookup table改为四byte bank；byte写和word预加载维持原任务流程，八向量读及一个标量读、signed-code索引和全部256码结果不变。提取标准小存储子模块，载荷不复位，cache-valid仍由原控制器管理；不改变ISA或CModel数值/周期合同。同时保留engine已使用的默认开启raw-FP32/LayerNorm配置接口，generic测试与综合没有裁剪这些算子。

Online numerator地址从每请求重算state+16+4×lane，改为task开始登记state+16、每个成功读退休递增4的20-bit指针；命中key仍是物理beat，4字节对齐情况下半字选择正确。请求反压不推进指针，没有额外状态或周期。周期性L1 ready停顿/可变响应延迟回归确认1,745个受阻周期中请求保持；128-score、尾片、非对齐及全64-lane独立oracle通过。

远端单元表74,304次读写比较、1/9端口严格lint、完整engine回归及生产Makefile lookup/lint通过。与原双FMA生产基线对照，37条任务计时和结果行完全一致；INIT83,728、UPDATE84,351、FINAL655等128-score周期不变。保留原共享结构相对四FMA的长切片代价，不用这轮局部保持周期声称全模型吞吐提升。日志及23源身份`.work/complex_lut_banks_20261008/`，面积/时序只记面积日志7.170。


### 2026-10-08：Online PV整拍入bank及转换边界流水

Online PV原供给把一拍64-bit中的四个INT16/two FP32值逐lane送入PV bank，两次缓存握手仍有串行空窗。新实现一拍抽取最多四个INT16或两个FP32码字，再经寄存抽取边界转换/写入既有四bank；删去已无必要的value cache，score/num缓存保留，未增加FMA数量、不改EXP/求和/MUL→ADD的数值与舍入次序。公开对齐要求和ISA不变。实现与OOC23源hash一致。

远端完整engine33条周期计数仅Online7条改变，其他指令26条不变；128-score INT16 INIT83,728→73,488、UPDATE84,351→74,111、FINAL655不变，三任务168,734→148,254（−12.14%）。全64lane非均匀值、changing-max解析oracle及既有全部指令通过；新增17个leaf-only输入word位置/符号极值/指数端点的独立FP32 bit oracle，普通/反压都通过，反压版本4,461blocked cycles仍保持请求稳定。叶额外地址位置不等于公开ISA放宽。

此前保留value cache的实验在半拍leaf输入出现错读，未采用；无寄存并行版功能通过但增加463LUT，寄存抽取版仅增加104LUT且120MHz setup仍+0.455ns，因此选择后者。Complex50,193→50,297 LUT、34,785→34,793FF、84DSP/12BRAM不变；这是以很小面积换供给周期，不能宣称其单独压面积。hold仍−0.052ns/205端点，完整SoC/DDR利用率及token/s未验收。CModel数值合同没有变化，但Online时序仍需按真实逐score流水校准，不能用旧粗粒度lane模型宣布2.7token/s。

证据：`.work/complex_value_beat_20261008/pipeline_reports/`、`pipeline_cycle_comparison.json`、`production_match.json`、`compact.leaf{,.stall}.run.log`、`pipeline.engine.run.log`。失败、修复和寄存版分别有冻结snapshot及报告，未覆盖旧证据。


### 2026-10-08：Online EXP/value供给并行与故障drain

Online PV在读取当前score后，启动独立且仅一个在途请求的value intake；SUB、EXP及sum ADD运行期间，value的L1读取、raw抽取和转换/写入既有四bank可并行推进。标量math和value两者退休后才发vector MUL/ADD，不改变任何FP32算术次序、EXP次数、RNE、chunk max或UPDATE/FINAL语义，不增加算术lane或大型缓存。主模块925行，供给活动通过三bit有界控制状态与主recipe解耦。

33项全engine计时中仅7项Online改变；128-score INT16 INIT73,488→65,424、UPDATE74,111→66,047、FINAL655不变，三项148,254→132,126（−10.88%）。对更早逐lane供给基线168,734减少21.70%。全64lane非均匀值、max变化、17个符号/指数/半拍边界及反压通过；本轮反压4,885受阻周期检查请求保持。scalar/quad发射次数仍相同，没有通过删算术获得计时收益。

并行后可能在scalar math尚未返回时收到L1错误；新增math-inflight/drain边界，错误优先覆盖同拍的正常state更新。只有已接受recipe返回后才发done，下一任务初始化自己的fault地址。故障注入回归检查accepted/retired math请求相等、正确DECERR及fault=0x2000，再无reset启动合法INIT/FINAL，全64输出仍为1.0。清除的是新任务private fault记录，没有修改NPU中断/软件主动清除的sticky状态寄存器。

完整engine和既有短Mixed/转换用例通过；尚在实验的Mixed请求保持修复不包含在本提交，不把未通过时序的统一地址译码候选合入。

证据`.work/complex_pv_overlap_20261008/recovery.engine.run.log`、`recovery.leaf{,.stall}.run.log`、`pv_production_match.json`；同源23文件OOC见`recovery_reports/`和面积日志7.173。


### 2026-10-08：Mixed-FMA反压请求捕获与故障退休

Mixed-FMA使用标准98bit request FIFO捕获一次仲裁结果，地址/数据/byte mask及slot owner一起保持到L1接受。写slot可在完整payload入队后释放，但done必须等待request FIFO、response tags和resident slots全部退休。ADDR_FAULT停止新准入，已入队请求照常drain；不复位即可运行后续任务。新`make -C rtl/engines complex-mixed-fma-stream`覆盖4row×256/255、FP32/FP16/fixed输出全部元素与padding、反压载荷稳定、错误drain和无reset恢复；远端普通和+stall均PASS，测试确实覆盖3,199个受阻周期。两物理FMA和四slot保持，通用指令数值合同未改变。面积和hold取舍记面积日志7.174；该L1测试不代表DDR对话达标。


### 2026-10-08：共享mixed FMA、独立短ADD和流水回归

Complex保留两logical算术流、四resident slots和全部通用指令，底层通过两个标准两项FIFO公平共享一个物理FMA。owner/tag/数据成套捕获，后端被阻塞时owner锁定；已有每owner result FIFO防止成对响应形成死锁。scalar ADD/SUB改用五级adder，可与不冲突的向量请求并行；MUL继续共享，单在途owner保证响应路由正确。原FMA的(+0)+(−0)返回+0，旧独立adder返回−0，本轮对双零输入做符号校正后20,000组特殊/随机值bit-exact通过。

新增`complex-throughput`目标：在完整engine原测试中可选16项/1cycle L1 BFM及128score Online、4row×256 Mixed长流；默认single-beat测试入口保留。长用例提取到69行SVH，源依赖复用`COMPLEX_SRCS`。`complex-shared-fma-stream`使用同一叶TB切换共享/独立后端，检查全部结果、255尾padding、L1/backend blocked payload、ADDR_FAULT drain及无reset恢复。普通和+stall所有入口远端PASS，生产25/25源hash与OOC一致。

Online INIT/UPDATE/FINAL为59,792/60,351/648，反压为60,014/60,626/813；普通Mixed长流3,860/1,190/3,464，反压4,130/1,398/3,667。算术结果保持，但单FMA物理峰值降到1FP32/4FP16，普通长流较双FMA捕获请求版有2.8%～7.9%代价，必须明确记录面积折中。generic OOC46,610LUT、120MHz setup+0.455ns、hold仍负，详面积日志7.175；不是完整模型DDR吞吐验收。


### 2026-10-08：按完整输出行配对 Matrix/Complex 分块

普通 Matrix→Complex 路径不再统一等待32行。编译器按256个输出元素预算、A/C两端64-byte transport quantum选择行块，并把同一行边界传递给对应的Complex消费者。K仍完整累加；Norm/Softmax的feature轴、静态/动态scale归约语义没有拆开；RAW/WAR/WAW和最后消费者仍通过原事件依赖保证。Direct已有16列/256元素panel分块保持，未特化任何模型。该改动不自动迁移Q25FUL2独立静态链接器。

远端5项partition、74项模型编译、6项CModel完整指令流水测试通过。48-token Attention的Softmax从3×32行改为6×16行，各行48个特征仍完整，既有量化输出格式不变。64×16 GEMM→SiLU同数据逐元素一致，Matrix/Complex overlap从162增为294cycles，完整调度20,688→20,636cycles（−0.251%），DMA为19,969cycles不变；Matrix active290→292，说明更多任务有少量启动代价。128行用例输出2048元素，两策略都135,923cycles、DMA134,724、overlap0，没有改善，不将小例的81.48%重叠提升称为模型吞吐提升。

证据`.work/core_balance_20261008/{compiler_partition.log,compiler_model.log,compiler_cmodel_e2e.log,pipeline_comparison.json}`。结果定位为通用行流水的正向里程碑；DDR90%、完整SoC对话速度和32K语义尚未由此验收。


### 2026-10-08：Matrix输入捕获、分片requant及寄存行地址

四PE一拍完整operand/context/enable使用pkg packed packet通过标准540bit深度1 FIFO，消费者II=1。seed load须等该FIFO与PE arithmetic全部退休；pipeline_pending覆盖新级，16上下文测试确认最后一phase不会读到下一个panel。结果tag改用packed结构，捕获由五级改为六级，实际issue/active-slot计数改为寄存后的物理发射。每个独立group增加一个真实启动周期，测试窗口不再漏计：K128×16为65cycle、256/260 active/available slots，长group为98.46%，并非整个任务/整个token利用率。

MQR1四lane对16逻辑列连续发四slice，profile在输入接受时捕获，prefetch不能覆盖在途乘数；输出按固定column/slice位置退休。MQR4 column capture→prepare→issue为II=3，16列48cycle不超过该group的64cycle W4A8物理计算。共享shifter返回优先，准备输入保持到可使用，group乘积仍先宽域累加、末端一次RNE。4097个累加器边界/反压案例通过，未修改数值ABI、W4码/zero或输出scale。

batch stride在CHECK锁存，只有成功完成ACCUM/REDUCE/FINAL当前行后更新寄存地址；ACCUM共享scratch-C，FINAL才递增最终输出地址。两行原回归及四行非均匀A、独立wide/shift/M4TS/summary/output全部通过。四行测试覆盖row=3，普通与L1反压逐列检查RNE，另在FINAL第0/3/15读取位置注入故障，正确fault与accepted request drain通过。初次四行测试的source FP32 region仍沿用两行2048B，descriptor正确拒绝；修正为4096B后通过，未放宽validator以迁就测试。

旁路cache把fill、external/vector invalidation、lookup consume和new accepted write的优先级改为每entry/byte并行逻辑，不改端口/占用/查找时序。生产directed测试和新旧实现100,000随机cycle的hit/data/valid-byte/occupancy对照bit-exact通过。Direct普通、panel gaps、INT16 saturation、MQR4 v2/v3、K256/896/4864及array上下文回归通过。K4864三个阶段4333/119/233=4685cycle，group间隔107～108，9728/9880 active/available slots；相对无新级基线增加54cycle。MQR1 K4864为3699cycle，相对3585增加114cycle，保留真实代价。

已有完整Vector TB中的INT4×INT4 MUL在原基线也2000cycle超时：Vector控制仍接受此dtype，shared PE已拒绝，能力检查不一致。私有INT8/INT16 Matrix/Vector集成测试不包含该废弃case，不能替代完整生产Vector回归，也不能宣称INT4挂起已修好。此项须独立统一compiler/CModel/RTL capability并做错误退休测试。

远端证据`.work/core_balance_20261008/{row_pointers_tests.exit,row_pointers_long_k4864.log,row_pointers_four.run.log,row_pointers_four.stall.log,row_pointers_four.fault0.log,row_pointers_four.fault3.log,row_pointers_four.fault15.log,cache_equivalence.run.log,scale_capture_accum.run.log,pipelined_context.run.log}`；面积及时序采用结果记录于面积日志7.176。未以叶模块结果代替DDR完整对话验收。

### 2026-10-08：完整 Matrix 行块在 L1 驻留并立即交给 Complex

新增通用 `resident_matrix_consumers.py`，在 finite-L1 重定位之前，将完整 K 的连续 Matrix 输出块直接提供给对应的 unary ACT 消费者。要求中间张量无外部观察、alias、额外 fanout 或显式排序，全部消费区间连续覆盖原输出；strided column block、Norm/Softmax、partial/hold 结果保留原路径。W4 code、激活 scale、舍入与饱和、DMA/Matrix/Complex ISA 均不变，不针对 Qwen 特化。

Matrix 最后写入之后立即插入相应 Complex 行块，移除中间 DDR store/reload。L1 分配器把完成块及该消费者的 scratch 生命周期延长到下一条 Matrix，避免相邻输出块落入同一物理地址而重新产生 WAR 串行屏障；随后仍由 RAW/WAR/WAW 事件保护重用。空间不足时先取消 bank coloring，再取消重叠寿命，保持原容量和正确性；不增加硬件 cache 或 RAM 参数。

远端 89 项测试通过，包含完整 CModel 指令运行、2048/4096 元素逐位对照、归约/fanout/显式排序/partial/strided/alias 拒绝和紧容量回退。128×16 GEMM→SiLU 的完整周期 135,923→96,320（−29.14%），DDR有效载荷8,464→4,368 byte（−48.39%），Matrix/Complex overlap 0→131 cycles；256行271,233→191,996（−29.21%），16,672→8,480 byte（−49.14%），overlap0→393。两例各增加1088 byte峰值L1驻留；64行原驻留用例保持20,636cycles、294overlap不变。

该修改进入通用模型编译器；Q25FUL2独立LLM静态链接器尚未自动迁移。CModel active计数不是AXI有效beat率，本轮不能据此宣称DDR90%、完整SoC三轮速度或32K语义达标。证据：`.work/core_overlap_20261008/{regression.log,forward_comparison.json,inspect_handoff.log}`。

### 2026-10-08：保持 W4A8 算力，压缩供给逻辑并消除小参数重载

Complex 四 slot 的请求地址改为寄存指针，在请求 FIFO 准入时推进地址，L1 仲裁不再重复各 slot 的格式/stream 解码加法。完整 generic OOC LUT 46,610→46,107（−503），120MHz setup WNS +0.455 ns 不变，hold −0.052 ns 未闭合。正常/反压的完整 engine 和 mixed 长流 90 项配对周期均不变，25 源 SHA-256 与生产一致；合入 `6209b54`。面积数据归档在面积日志 7.177，不把本次面积收益当作性能提升。

编译器按有限 L1 预算，为重复读取且没有任何 writer/alias 的小型 `aux1` 常量表保留跨任务寿命，并在首次消费者前用 DMA 加载一次。单表不超过 4KiB，总候选对齐空间不超过可用 L1 的 1/64；紧容量自动回退到原 scratch/reload 路径。普通权重及需要成对排布的 Norm gamma/beta 不采用此策略，动态 A8/state 不按常量缓存。没有新增硬件缓存、固定模型地址或 CPU 数值处理。

128/256 行 GEMM→SiLU，当前行块转发基线与本轮参数驻留的 CModel 配对结果：Matrix/Complex overlap 131→162、393→486；参数 reload 1→0、3→0；DDR 有效读载荷 2320→2312、4384→4360 B；总周期保持 96,320/191,996，全部输出逐位一致。通用小 Transformer 编译结果 reload 11→2、指令数 147→138，resident 参数实际只有 8B。远端 97 项测试通过；严格 row-span writer 证明更新后追加 13 项测试通过（见实际测试日志）。

尝试把 streaming 64 行 staging 再切成 16 行、提前发布单行片，虽然输出完全一致且总周期略降，Matrix/Complex overlap 却降到 67/201（参数驻留后为 0/193）；128/256 行任务数增到 35/69。因此此 row-hint 候选不设为默认。保留按实际 write span 寻找最终 Matrix writer 的证明，防止把最后一个其它行片的 writer 错当作整个 staging 屏障，且任何 overlapping partial/non-Matrix/strided writer 均回退。

证据 `.work/core_overlap_20261008/{resident_parameters_comparison.json,final_parameter.tests.log,span_final.tests.log}`。独立 finite-Transformer 完整运行探针在未启用参数驻留的基线即返回 driver/CModel status −4，不能用该探针声称 Transformer 完整运行验收通过。此轮数值/重叠证据限定为上述可执行 GEMM→SiLU，Q25FUL2 的独立 LLM linker 尚未自动继承全部通用排程，完整 SoC 长对话速度与语义仍待验收。


### 2026-10-08：按完成的完整行发布归约块，修复部分覆盖依赖

通用 finite-L1 编译器允许 RMSNorm/LayerNorm/无 mask Softmax 直接读取已完成全部 K 的 Matrix 连续行块，保留 gamma/beta 常量及所有数据类型、scale、归约和输出舍入语义。只转发行长度≤256的完整 feature 行；分片统计、causal mask、外部 mask 指针、mutable/alias 参数与不完整 Matrix 输出保持物化屏障。后续 Matrix 行块可与已发布块的 Complex 消费并行，地址必须在消费者退休后才回收。

验证中发现并修复有限L1的两处错误：NORM/SOFTMAX块输出spill搬运范围由整张量改为实际连续行块；逻辑与物理依赖跟踪由删除整个重叠owner改为字节区间相减，保留小写入未覆盖部分的RAW/WAR/WAW及partial in-place reader。真实LayerNorm回归曾因beta加载过早被Matrix覆盖而出现481/2048元素差异，修复后与独立resident参考逐位一致。

在远端运行108项回归，全部通过。三个归约各128/256行的完整指令执行，优化/物化/32行resident参考拼接全部逐位一致，独立FP64公式误差≤1 LSB；完整周期约下降28.85%～28.97%，DDR有效载荷减少47.72%～49.21%，Matrix/Complex overlap由0变为411～1257cycle。具体六组结果及基线定义记录在《DMA访存专项优化记录》同日条目，机器可读记录为`.work/core_row_reductions_20261008/comparison.json`，测试日志`final_regression.log`。

此轮是编译器功能及调度修复，不修改CPU/SoC、RTL算术或面积。CModel时间模型和DDR有效载荷不能冒充DDR timing实际利用率；Q25FUL2独立链接器、宽行分片归约、完整SoC中文多轮对话尚未由本条验收。


### 2026-10-08：两路 MQR1、miss 响应合同与 Vector 非法乘法退役

MQR1 compact-row改为两路物理重量化，逻辑列数、逐列参数、RNE/饱和及布局保持；每group发射八拍代替四拍。独立MQR4 partial/宽累加/REDUCE/FINAL不受该参数影响。K4864的MQR1任务3699→3851cycle（+4.11%），K256为207→215；单次MQR1为44→48，accumulate为53→57。MQR4 K4864/N16仍4685cycle，计算窗口2470cycle、9728/9880活跃/可用physical slots＝98.46%。这是明确的面积/尾部吞吐折中，没有削减四PE峰值，也没有证明SoC整个token无性能代价。

Scalar fallback只在REQ消费cache hit；只有miss准入才进入RSP，期间地址和cache tag保持，成功响应填充与退出RSP发生在同一边沿。因此RSP无需再次选择cache或以cache命中门控ready。RTL删除不可达分支，加入两条仿真断言。Matrix回归覆盖INT8/INT16、共享PE回退、局部部分和、溢出、错误失效及无reset后续任务；与基线的合法回退周期相同。

完整MV回归另外揭示已有接口不一致：Vector仍准入INT4×INT4乘法，但最小4×8共享PE不接受该elementwise dtype，任务会等不到PE准入。修复Vector MUL/FMA的dtype检查（包括scalar-source绕过pair检查的情形），在任何源访存前返回DTYPE_UNSUPPORTED/progress=0。测试将旧W4A4成功预期改为显式拒绝，检查无paired read、无PE issue、输出未改，随后INT8/INT16任务仍正常完成；另覆盖MUL/FMA的普通及合法标量广播四种组合。INT4非乘法ALU、Matrix W4A8权重路径保持。

CModel `npu_vector_validate`和assembler `encode_vector_payload`同步该乘法宽度合同；汇编器拒绝INT4/INT32 MUL/FMA，保留INT4 RELU。新增独立dtype合同测试3项，既有assembler59项、model-compilation74项均在远端通过；CModel完整Vector acceptance及新增四组合拒绝/输出哨兵检查通过。测试显式从工程traditional路径加载assembler，避免远端根目录旧同名文件遮蔽新源码。

全部编译、Verilator5.048（--assert、-O3、CFLAGS -O3、-j8）和Vivado在远端进行。最终Direct普通/间断panel/饱和、MQR4及长K、Matrix、MV、附加拒绝模式等11次RTL运行通过；`final_tests.exit`、`final_context_tests.exit`、`final_reject_modes_tests.exit`和`cmodel_vector/tests.exit`均为0。证据`.work/core_result_read_mux_20261008/`。CModel Vector数值/错误合同已同步，整体引擎计时器仍是粗粒度模型，不能用其估算冒充两路MQR1或Online的真实RTL周期。面积结果单独记录在面积日志7.178。

### Matrix 完成写入旁路一级填充与覆盖保护（2026-10-08）

Matrix→Vector bypass 的成功写响应经一级寄存后插入；同一拍及下一拍的 Matrix/Vector/外部覆盖写、clear、错误响应均不能发布旧数据。pending fill 为同 beat Vector read 增加 hazard，完成 metadata 在 response 反压时保持稳定。深度2/8独立测试及完整MV generic测试通过，K256/896/4864 MQR4集成记忆通路正常及停顿测试数值、周期保持一致。可复核命令：`make -C rtl mv-memory-path-test`；编译/运行在远端。扩大请求FIFO的吞吐候选仅保留实验，因为面积增加，未进入生产RTL。面积数字见面积日志7.179。

### 2026-10-09：NPU sequencer 修补流水与 32K 分块循环指令回归

指令 patch 依次计算运行时 position/valid-length、整数 stride 乘积、AREF 验证与合并，再提交原有两拍指令；未 patch 的命令不增加这三拍。同步 BRAM 指令环保持入队/出队合同，guard、barrier 与 loop 不通过放宽验证规则绕过错误。远端 Verilator O3/assert 验证了原 1032 条命令、ID wrap、负 bias、尾片 patch 与 guard/loop，同时增加 32,768 和 32,767 token 的 256-chunk 循环，逐条核对地址、长度和 ONLINE 更新标志，均完成 513 条命令并正确停止。此测试验证指令控制器，不代表完整模型或长对话语义通过。面积及时序结果见面积日志 7.182，证据 `.work/sequencer_patch_pipeline_20261009/`。

### 2026-10-09：DMA 预取元数据分阶段计算

当前 burst min、后继容量、预取 min 和尾片/重复标志各经寄存阶段；DDR→L1 每个流组增加三拍准备，实际 burst 数据流吞吐、请求长度和 region/page 限制保持。L1-copy 准入结果提前在既有准备状态锁存，短包与 L1-copy 没有新增周期。远端完整 DMA RTL 回归与 6,000 组预取边界 A/B 均通过；8 KiB/256-beat 单元搬运从 3167 到 3173 周期，全部字节和四次 AR 请求正确。没有指令 ABI 变更；周期估算器若以旧准备常数建模，应在后续整合时计入每个 DDR stream group 的三拍差额。面积/100 MHz OOC 结果详见面积日志 7.183；全 SoC 和长对话性能尚未验收。

### MQR4 缓存描述符生成的四阶段算术流水（2026-10-09）

MQR4_INLINE/CONTINUE先锁存命令，再分别计算base、尾列数、group/profile乘积，最后验证范围并组装已有描述符。保持外部ABI、静态模板及DDR请求数量；CFE在最后Scheduler admission前保持命令，abort可从新增阶段直接取消且不产生未拥有的MIF响应。缓存命令增加4个准备周期，外部描述符与动态A8内联保持原行为。远端2048/1728 context集成回归通过，包含MQR4三阶段、4KiB拆分、cache别名与reserved尾部拒绝。面积和100MHz OOC证据见面积日志7.187；尚未宣称全SoC布线通过。

### 取指批长度先登记再参与MIF仲裁（2026-10-09）

Sequencer新增FETCH_PLAN，锁存batch长度与buffer预约后进入FETCH_REQUEST，使MIF请求valid和burst length保持稳定，不再依赖32-bit剩余命令数减法的组合路径。start、guard快速跳过及context loop refetch统一经过准备阶段；已有burst响应仍优先drain/consume，不能重复发出请求。远端完整指令环、id-wrap、32K/32767尾片循环回归PASS。每burst多一拍，目标是全核100MHz时序；未改CPU或SoC RTL。详见面积日志7.188。


### Descriptor缓存的原生字RAM与失败miss恢复（2026-10-09）

外部descriptor loader将静态payload缓存改为64-bit同步RAM，DDR miss填充与cache replay使用同一字插入通路；Cache miss覆盖payload前无效化旧tag，错误/abort不发布新valid。通用默认512entry保持，A200综合使用64entry以减少物理RAM需求。Scheduler上下文仍完整2048bit，缓存hit组装增加33cycle（1728bit为28cycle），INLINE/CONTINUE无DDR访问合同不变。远端集成回归包含部分成功后SLVERR的同set替换与旧tag恢复，两种context宽度均PASS；不构成长对话或token/s验收。面积、BRAM和时序证据见面积日志7.190。

### 2026-10-10：Direct Array 位宽告警清理与吞吐复核

Direct Array 的 requant 常量、响应分组比较及不同拓扑的 PE 分组索引改为显式窄位宽，修正 requant 的 7-bit 归约标志初始化；测试台的 PE 计数期望也显式限制在 32-bit 运算后再扩展。远端 `make -C rtl/engines matrix-direct-array-verilator` 通过，RTL 的 `WIDTH`/`WIDTHEXPAND`/`WIDTHTRUNC` 告警已清除。剩余 lint 提示为测试台复位信号同步/异步混用及未使用诊断信号，不涉及综合行为。grouped W4A8 K=4864 窗口 2470 cycles，物理 PE 槽为 9728/9880（98.46%）；故当前证据不支持削减矩阵 PE。完整任务 3851 cycles 明显长于计算窗口，DMA供数和 requant/累加排空仍需单独优化，不能把窗口利用率当成整任务吞吐率。
### 2026-10-10：Complex 描述符捕获宽度与 OOC 回归

Complex 顶层描述符接口为2048 bit，但内部路由寄存器此前只有1632 bit，Vivado OOC 在字段选择处无法解析 part-select。现将路由寄存器改为2048 bit完整捕获；旧标量控制器仍只接收低1632 bit，并在端口连接处显式切片。远端 XC7A200T 100MHz OOC 综合通过；完整 `complex-throughput` 普通与 `+stall` 回归通过，FP32/FP16/fixed 长流分别为3860/1212/3720及4130/1402/3899周期。修正不改变矩阵或 Complex 算术吞吐，额外高位未引入可见功能变化。报告与回归位于 `.work/complex_result_fifo_storage_20261010/`。
### 2026-10-10：Complex 共享 FMA 活跃窗口与输出间隔复核

远端 `complex-shared-fma-stream` 普通与强回压均通过。无回压时 FP32、两相 FP16、fixed 三种路径的核心计数分别为 `core_issues/core_eligible/core_results=1024/1024/1024`、`512/512/512`、`2048/2048/2048`，即进入算术工作窗口后核心 II=1、没有内部气泡。对应完整流任务为3728、1219、3684周期，外层结果最大间隔分别20、18、27周期；强回压时分别19、21、24周期。该结果说明算术流水本身持续工作时达到100%，但端到端任务并非每拍都有外部结果，间隔位于流控/存储接口范围，不能简单归咎于 PE 数量或宣称 DDR 已饱和。完整计数日志：`.work/complex_result_fifo_storage_20261010/shared_stream.log`。

### 2026-10-10：Complex Mixed-FMA 分离 L1 读写请求

Mixed-FMA 流原先通过一个 L1 请求客户端交替发读、写请求，读响应与写响应标签也共用一条队列。现在将该流拆为只读客户端和独立写客户端，各自保留小型请求队列及响应 tag；Complex 以两个 L1 client 接入现有多 bank L1BUF。FP32、FP16 和定点数据通路/FMA 数量不变，FMA 对的成对准入和结果顺序保持原合同。

远端 Verilator 5.048 `-O3 --assert` 的共享 FMA 流普通及背压回归通过。FP32、FP16、定点三种模式的算术流水分别达到 `1024/1024`、`512/512`、`2048/2048` 次 issue/eligible/result；测试中读写同拍握手分别出现1202和1128周期。完整 Complex engine 普通/背压回归通过，长流周期为 `3728/3774`、`1145/1179`、`3716/3747`。L1 bank 并行回归也通过：同 bank 读为259周期，bank coloring 后131周期；不同 row 的读写并发131周期，alias 读写安全串行为259周期。

顶层 SoC Verilator lint-elaboration 通过。完整 SoC DDR 对话 token/s、DDR 实际带宽率和此改动的 LUT/时序代价尚未测量；因此本条只确认请求重叠和功能，不据此宣称达到整机利用率目标。`make -C rtl lint` 的 RAM 属性预检查仍会因既有 `npu_byte_lookup_table.sv` distributed RAM 条目失败；绕过该独立预检查后，`npu_single_core_top` lint/elaboration 通过，且报告大量既有宽度/未使用信号告警。回归目录位于远端 `.work/engine_verilator/complex-shared-fma-stream/` 与 `complex-throughput/`。

### 2026-10-10：Complex FP16 共享 FMA 保持 64-bit packed beat

共享 FMA 原先在 64-bit FP16 输入外包一层 word adapter，把四个 16-bit lane 拆成两个 32-bit 请求；内部 `npu_mixed_fma_pipeline` 本身已经具有四 lane FP16 datapath 和 64-bit packed result。现移除这层拆分/重组状态，直接传递完整 64-bit beat，并保留 owner tag、双请求队列及两路结果归属。FP32 仍是一拍一个 32-bit 结果，FP16 变为一拍四个 16-bit 结果。

远端 Verilator 5.048 回归中，FP16 stream 长度 256 的任务从此前 1110 周期降为 **1046**，完整 Complex engine 长流从 **1145 降为 1081 周期**（约 5.6%）；强回压下分别为 1054 和 1106 周期，数值、尾块、fault drain、请求稳定性均通过。FP16 shared-FMA 核的 eligible/issue/result 均为 **256/256/256**，即算术工作窗口 II=1；L1 读写同时握手 1260 拍（强回压 1118 拍）。完整任务的外部结果最大间隔仍为 12–14 拍，说明消除 adapter 提高了单拍有效吞吐，但读取/写出供数和窗口调度仍会产生任务级空拍。

Matrix 的 `K=4864` MQR4 长组回归为 38 组、每组 106 周期，其中 Direct PE 窗口 65 周期、每组 16 次 panel read；窗口内 active/available PE slots 为 **9728/9880（98.46%）**。完整子任务 PE 窗口占比约 61.3%（2470/4028 周期），单拍响应的测试模型报告每组15拍 L1 response wait。切换同一测试的 queued/pipelined L1 service（queue depth 16、response latency 2）后，每组降到92周期、完整 38 组从4028降到3496周期（约 **13.2%**），A-cache load state 从32拍降到18拍，L1 wait降到0；PE 窗口仍为2470周期，98.46%槽利用不变。该 A/B 将窗口外一部分空拍定位到 L1 response service，并表明当前计算窗口仍不应削减 PE。它只是模块级合成 memory contract，不代表 SoC DDR 已达90%带宽或全 SoC PE 利用率95%。

Complex generic XC7A200T OOC（Vivado 2024.2、Default、100MHz/10ns/.200ns、2线程）已完成：**42,734 LUT / 29,646 FF / 16 RAMB36 + 9 RAMB18 / 446 LUT-as-Memory / 79 DSP**，setup WNS **+2.157ns、TNS 0**；未布局 hold WHS **−0.041ns、54 个失败端点**。这只证明综合 setup 满足 100MHz；未通过 hold，也不是布局布线或整 SoC 结果。报告在远端 `.work/complex_fp16_packed_ooc_20261010/`。

同一其余 RTL、同配置的窄 A/B 已完成，仅将 `npu_complex_shared_fma_pipeline.sv` 恢复为双拍 FP16 word adapter：adapter 版 **40,959 LUT / 28,046 FF / 78 DSP / 20.5 BRAM36等价**，直接 packed 版 **42,734 LUT / 29,646 FF / 79 DSP / 20.5 BRAM36等价**。直接 packed 每拍提供4个FP16结果，相比adapter串行两组lane，完整FP16任务从1145降至1081周期（−5.6%），但代价为 **+1,775 LUT（+4.33%）、+1,600 FF、+1 DSP**。两版 setup WNS 均为 **+2.157ns**、TNS均为0；未布局 hold均为−0.041ns/54端点。OOC 日志分别在远端 `.work/complex_fp16_packed_baseline_20261010/ooc/` 与 `.work/complex_fp16_packed_ooc_20261010/`。因此packed路径解决了FP16四lane结果宽度和稳态吞吐问题，但不是面积优化；保留它是以约5.6%任务周期换4.33% Complex OOC LUT，后续应优先压缩FP16算术/舍入通路，再用相同吞吐回归复测面积。

### 2026-10-10：Complex 混合 FMA 输出流水与 tag 缓冲复核

共享算术管线在输入有效时保持 II=1：本轮 FP32、FP16 与 fixed stream 的核心计数均满足 `core_issues=core_results=core_eligible`（分别512、128、512项），没有算术内部气泡；FP16 一个 64-bit beat 输出四个 16-bit lane。独立读写 L1 客户端在无回压测试中同时握手1320拍，强回压时901拍。完整任务分别为 FP32 3085、FP16 918、fixed 2908 cycles，输出最大间隔15、10、20拍，说明供数和结果窗口仍带来端到端间隔，不能把核心II=1解释为整任务每拍有输出。

两条 25-bit 响应 tag FIFO 从16项收缩为8项。L1 每客户端最多接受两个排队请求，另有三个 RAM/响应 credit，未退休 tag 的最大数为5；深度8保留余量。普通、强回压独立 stream 和完整 Complex engine 回归均通过，周期与深度16版本相同。OOC 的面积数据记在《NPU面积优化日志》同日条目。

Matrix Direct Array 的 W4A8 M=1/N=16/K=1024 回归 PE steady utilization 为99.9%，长K4864窗口已测98.46%；没有证据支持因当前访存问题削减物理PE。短小或不规则 tile 的利用率会受形状、尾块和启动排空影响，需按具体模型调度测量，不能用峰值计算量替代。


### 2026-10-11 RTL 模块重构与功能验收

Complex controller/engine、MQR4 controller 和 task scheduler 已按职责拆分，相关接口通过 package
记录成组传递，保留原握手、流水级、错误排空与同拍更新优先级。147 个模块均不超过 1,000 个非注释行。
Complex 普通/回压、MQR4 逐寄存器和 Scheduler 派发的 shadow 对照通过；控制层、长 group MQR4、
流式 Complex、多引擎及完整 NPU 系统回归均通过，系统 20 条命令全部完成且软复位保留任务检查通过。

完整修改、源文件列表修复、复现命令和日志见 [RTL模块化重构与清理记录](RTL模块化重构与清理记录.md)。
MQR4 历史严格 group 间隔目标仍未达到，本次不将功能回归通过计作性能、LUT 或 FPGA 时序验收。


### 2026-10-11 Scheduler 扫描候选寄存器的复位描述修正

将 `npu_task_scheduler_lifecycle` 的 engine/slot/opcode/command-id 候选载荷从异步复位控制过程移入
纯时钟存储过程，统一有效写入条件，并保留 reset/abort 禁止写入及原派发周期。控制有效位继续独立复位。
同时将 descriptor RAM 返回总线声明提前，避免工具在别名连接时推断隐式网络。

远端 control-test 与全 RTL lint 已通过，日志与终止状态见
`.work/area_acceptance_20261011_aad3585/scheduler_payload/`；冻结 OOC 对照确认四个 decode_pending
set/reset 同优先级告警已消除。此项为综合描述和结构整理，面积/时序收益必须另看完成后的报告。


### 2026-10-11 分组缩放重量化阶段接口精简

`npu_matrix_group_requant_controller` 的 setup/accum/reduce/final 子模块在非所属状态下均返回
`control_base` 的原字段。父模块对 68 个仅由一个阶段更新的字段直接连接对应返回记录，删除第二次
状态选择；28 个多阶段共享字段继续由原阶段 case 仲裁。并行 Direct/profile 捕获仍先生成
`control_base`，保持优先级；无新增寄存器拍，也不修改数值格式。

远端 Verilator 5.048 对所有 128 种状态编码、每状态 8 组随机载荷做新旧合并逻辑对照，包含
无效状态回到 IDLE 的行为；实际 setup/accum/reduce/final 子模块参与计算，结果全部一致。
完整矩阵功能回归通过：v2/v3/v4、compact profile、组流水重叠、K=256/896/4864、L1 回压及
FINAL 响应故障位置 0/3/15。日志位于 `.work/group_control_mux_ab_20261011/`，
`equivalence.exit_status=0`、`regression.exit_status=0`。该检查不是形式化穷举输入证明。

通用 Matrix/Vector OOC 基线/候选已冻结源文件并启动独立对照；面积和时序收益须等待对应报告，
不能把控制描述精简或上述功能通过等同于 LUT 收敛、严格吞吐目标或 FPGA 部署验收。

### 2026-10-11 Matrix 多位宽共享端口合同整理

PE 单侧输入 64 bit、4×8 叶产品 12 bit、共享加法器载荷 64 bit、对外累加值 signed 48 bit，
以及十六逻辑 lane 的 768-bit load/read 向量，统一由 `npu_engine_pkg` 的定宽类型表达。
类型沿用原 flat-vector 位宽和 signed 属性，模式只改变切片、符号、广播和部分积位权；
不添加流水级或改变并行度。修正 Matrix engine 将十六逻辑 lane 误称为十六物理 PE 的注释，
以及 Direct 重量化将通用叶默认 32 lane 与实际实例两条 lane 混用的注释。

模块拆分后 Matrix TB 的失败诊断仍引用旧 `state_q` 路径，改为 `control_q.state_q`。
同时将收紧后的 scalar 产品高/低 limb 显式拼为 96 bit，消除该处新增的隐式 128→96
截断报警；公开 product 仍符号扩展为 128 bit，完整负 shift 行为不变。

远端 outer-pe-packed 400,000 拍、W4A8 compact seed/context、array context、Matrix、
Group Requant exec 和 Matrix/Vector 集成回归退出 0；显式 limb 拼接后另一次 Matrix 回归
退出 0，actual datapath 8,192 组新旧逐级数值对照也退出 0，覆盖所有 signed shift 编码、
四种 round mode 与 INT64/UINT32 边界。证据 `.work/matrix_port_contract_20261011/`。
面积证明单独记录于面积日志；统一接口定义不等于 PE 或 DDR 利用率目标已经通过。
详细设计、公式和接口表见 [Matrix多位宽共享端口与数值边界审查](../Matrix多位宽共享端口与数值边界审查.md)。

### 2026-10-11：Matrix 叶端口与合并载荷统一、拼接合同验收

在 `npu_engine_pkg` 补充固定 4/8-bit 叶输入、12-bit 叶输出及 signed 17-bit pair partial 类型，
应用于乘法叶与 PE。compact/generic 两段完全相同的累加器读出代码合并，删除等值索引分支。
模式、握手、流水级、数值位权及公开端口宽度均不变；本项不宣称新增 LUT 收益。

新增 `matrix-width-contract`：检查真实端口位宽，穷举 16,384 组叶符号组合，并以完整乘法
参考核验 40,016 组多精度 PE 拼接结果。共享加法器测试删除已取消的 INT4 模式期望，
恢复为两条 INT32 lane/一条 INT64 lane 的当前合同，并加入 `matrix-segmented-adder` make 入口。
最终远端五项回归均退出 0，包含上述 56,400 个数值检查、200,000 组随机加法器输入、
400,000 拍 PE 流水、compact seed 与 array context。日志和源码 SHA：
`.work/matrix_width_contract_20261011/`。设计细节与复现命令见
[Matrix多位宽共享端口与数值边界审查](../Matrix多位宽共享端口与数值边界审查.md#6-端口与拼接的可执行检查)。


### 2026-10-11：Matrix 固定载荷贯通与遗留精度出口清理

正式 PE 阵列未使用 `int8_accum_o`（24 bit）和 `int16_accum_o`（48 bit），二者只是
`accum_o` 的切片/别名。删除两个冗余出口、所有实例连接及重复切片检查，各模式统一使用
signed 48-bit 累加结果。四个结果出口对应不同上下文；没有为各精度建立独立输出通路。

逻辑输入面板与 A/B FIFO 统一为 package 的 16×64-bit 类型，FIFO 宽度由 `$bits` 派生；
结果暂存沿用 16×48-bit 公共类型。归约中两项始终为零的叶项及对应零值寄存器描述删除，
八个真实 4×8 叶与四组 17-bit 流水部分和保持不变。共享加法器仍为 64 bit。
芯片级接口、指令和流水拍数不变；清理源代码不等于已经取得 LUT 收益。

远端七项回归退出 0，覆盖 56,400 次叶/多精度拼接对照、200,000 组随机分段加法、
400,000 拍 PE 流水、compact seed、384 组 full48 seed/overflow/shift、array context
及完整 Matrix。源码 SHA、日志和退出状态位于 `.work/matrix_shared_bus_cleanup_20261011/`。
详细位宽与拼接规则见 [Matrix多位宽共享端口与数值边界审查](../Matrix多位宽共享端口与数值边界审查.md#7-共享物理载荷与冗余出口清理)。


### 2026-10-11：Matrix 共享 PE 输入载荷收紧为 96 bit

逐模式检查叶消费者后，将 PE 的 B 入口从 64 bit 收紧到 32 bit：W4A8 为八个 nibble，
W8A8/W6A8 为四个 byte，W16A16 为低 16 bit，原高 32 bit 在全部支持模式下均未使用。
A 仍为 64 bit，A/B 合计 96 bit，与八个 4×8 叶的输入总宽一致。新增 package 的定宽权重
类型并应用到物理步 FIFO，单 PE 载荷从 135 bit 变为 103 bit（操作数 96＋控制 7）；
四 PE 从 540 bit 变为 412 bit。上游面板槽、指令/编译器 ABI、流水延迟和吞吐不变。

远端七项回归退出 0：56,400 个叶/完整乘积检查，160,064 个逐组部分积检查，200,000 组
分段加法，400,000 拍 PE 流水，compact seed，384 组完整 48-bit seed/shift/overflow，
array context 和 Matrix 引擎。部分积 golden 直接使用完整乘法，避免最终归约中错误抵消。
日志与源码 SHA：`.work/matrix_weight_bus_20261011/`。详细固定端口与数值边界合同见
`docs/Matrix多位宽共享端口与数值边界审查.md` 第 8 节。通用 125 MHz OOC A/B 尚在运行；
本条是功能/接口清理记录，不将声明位数减少当作已证实的 LUT 或时序收益。


### 2026-10-11：Matrix 拼接端口与实际集成累加位宽核验

核对正式四 PE 阵列，固定输入为每 PE A 64 bit、B 32 bit，共 96 bit；八个 4×8 叶的
原始部分积固定为 96 bit，pair 流水固定为四组 signed 17 bit。正式通用配置使用折叠后的
48-bit 累加、load 和读出通路；64-bit 分段加法器是 standalone/其他参数配置的合同。
新增断言检查真实集成实例，避免用独立 PE 默认参数代替正式阵列。各精度共用物理端口，
低切片零扩展、高符号切片符号扩展，部分积按位权相加；不为凑位数截掉累加进位。

阵列回归新增四种拓扑下的 W4A8/W6A8 和逐元素 W8A8/W16A16；golden 直接做完整有符号
乘法，面板高半槽填有非零数据。远端扩展回归及 Matrix、Direct Array、端口合同回归均退出
0，Direct 的 19 个用例两种存储表达的周期和遥测完全一致。测试入口保持
`make -C rtl/engines matrix-array-context`；证据为 `.work/matrix_packed_weight_buffer_20261011/`。

B 缓冲 16×64→16×32 的固定打包实验虽功能等价且减少 LUT，却使 125 MHz setup 失败，
故生产不采用；面积/时序反例记入《NPU面积优化日志》，详细位宽合同见
《Matrix多位宽共享端口与数值边界审查》第 9 节。此提交增加核验覆盖并澄清集成合同，
不改变 ISA、面板 ABI、数值结果、计算并行度或流水延迟。


### 2026-10-11：Matrix 共享端口容量与高精度填充位独立性

核对每 PE 的固定 A 64＋B 32＝96-bit 输入、八个 4×8 叶的 96-bit 输入/原始输出、
四组 signed 17-bit partial，以及正式通用配置的共享 48-bit 累加和读出。各精度复用相同
物理边界，较宽乘法通过切片广播与按位权合并实现；接口容量和有效独立输入量分别统计。
没有新增按精度分离的数据端口、乘法器或结果通路。

端口合同测试使用与 DUT 一致的 32-bit B 类型，新增 30,000 组未使用输入位扰动检查，
验证 W8A8/W6A8/W16A16 的叶输入、符号解释、partial 与最终 contribution 不受填充位
影响。远端回归退出 0，同时完成 56,400 个完整乘法、160,064 个 pair partial 检查。
证据为 `.work/matrix_precision_payload_invariance_20261011/`，设计说明见
《Matrix多位宽共享端口与数值边界审查》第 10 节。本条为验证覆盖，无新面积/时序收益。


### 2026-10-11：修正 W4A8 私有 lane 与共享输出端口的位宽失配

沿 Matrix 拼接链路检查发现，W4A8-only 非 compact 配置保存两条 signed 24-bit lane，
原读出却按两条 32-bit lane 切分。冻结旧 RTL 的远端测试中，八项 `1×1`、seed=0
实际输出 67,108,868，而正确 dot 应为 8。现依据 `ACCUM_LANE_BITS` 选择各 lane
边界，分别符号扩展后相加，继续经公共 signed 48-bit 结果端口输出。正式通用 Direct
的 48-bit folded 路径不受该旧缺陷影响。清零使用 `'0` 匹配实际状态宽度；注释同时
说明四个 BRAM 读出口分别对应四个 bank，避免误认为四份重复输出。

输入仍固定 A64+B32=96 bit，八叶原始产品 96 bit、pair partial 68 bit、每上下文
输出 48 bit；各边界跨精度共享，不将不同数值阶段强行凑为同宽。指令、面板 ABI、
乘法并行度和流水拍数不变。

新增 `matrix-w4a8-lane-width` 默认回归覆盖 1/4/64 contexts 与组合/流水产品六配置，
4,692 次读出检查通过，包含正负极值、随机数、INT32 seed 边界、shift、clear 及四个
读端口。远端另外通过位宽合同、compact seed、full48 seed、400,000 拍多精度 PE、
阵列上下文及完整 Matrix 引擎回归，共七项退出 0。日志与源码摘要位于
`.work/matrix_w4a8_lane_width_20261011/`。设计说明见
[Matrix 多位宽共享端口与数值边界审查](../Matrix多位宽共享端口与数值边界审查.md#11-私有累加-lane-与公共端口的实际匹配缺陷)。
本项记录功能修复，不宣称新增综合面积收益。


### 2026-10-11：跨精度私有累加格式验收扩展

`matrix-w4a8-lane-width` 从六种仅 W4A8 配置扩展到十二种配置：通用/仅 W4A8、
1/4/64 个上下文、组合/流水乘积。通用配置轮换 W4A8、W8A8、W6A8、W16A16，
用完整有符号乘法直接计算 dot，独立按 modulo 2^48 验证结果；增加 full48 seed、
跨正负边界 wrap 和 full48 shift。公共 A/B/seed/结果容量检查保持原值。
冻结生产 RTL 和读出宽度精简候选均通过 9,384 次读出检查；不复制 nibble 部分积算法。
证据目录：`.work/matrix_private_width_normalize_20261011/` 的
`expanded_baseline.log/.exit` 与 `expanded.log/.exit`，两者退出 0。
候选四个私有读出按实际存储字宽连接，在公共 48-bit 边界才处理符号扩展与截取；
候选仍须等待 125 MHz OOC 结果，不因功能 PASS 宣称面积或 FPGA 时序已经达标。


### 2026-10-11：Matrix 私有读出按存储字宽连接

删除 PE 内先扩成 64 bit、再裁回 48 bit 的函数转换。四个私有读出按
`ACCUM_STATE_BITS` 同宽连接 RAM/寄存器；公共结果固定为 signed 48 bit。
仅非 compact W4A8 配置独立合并两条 24-bit lane；折叠/通用状态直接在公共出口
扩展或截取，移除重复 dtype case 和无消费者的 lane 拆分描述。
输入 96 bit、八叶产品 96 bit、pair 流水 68 bit、结果 48 bit、流水与握手均不变。
远端十二配置 9,384 次检查、八项 Verilator 回归退出 0；19 个 Direct Array 用例
周期/遥测不变。125 MHz OOC 基线/候选均为 43,603 LUT、37,222 FF、setup WNS
+0.039 ns；hold 仍为 −0.011 ns/16 个失败端点。此项是结构清理，没有新增面积收益。
细节与推导：`docs/Matrix多位宽共享端口与数值边界审查.md` 第 12 节。
证据：`.work/matrix_private_width_normalize_20261011/`，包括基线与候选失败的
Icarus 内部断言日志，以及替代的相同 bench Verilator 成功日志。


### 2026-10-11：Complex 不可达通路与控制编码候选的功能门禁

生产 router 的 `fp32_selected_q` 在 reset、validate、done 三处均只赋 0；FP32 ADD 已通过
mixed FMA 或既有 legacy 路径执行，独立 `npu_complex_fp32_add_stream` 永远不会接收任务。
隔离清理候选删除该实例、内部 ADD 死字段和 L1 客户编号槽，保留所有可调度的指令。
远端冻结基线/候选的 `complex`、`complex-throughput`（普通及 +stall）、
`complex-shared-fma-stream` 全部退出 0；83 条结果与任务计时记录完全一致。
九客户 mux 与原十客户 mux 另外完成 100,000 拍逐拍 miter，覆盖所有选择位组合、请求与
响应回压、在途 FIFO clear/reset、请求载荷及各客户 ready/valid 重编号，比较全部通过。
证据：`.work/complex_dead_add_path_20261011/`，含 `cycle_comparison.json`。

内部控制编码另做两类隔离试验：GROUP_REQUANT 的 52 个状态、Complex legacy 的 49 个
状态显式 one-hot 编码；随后分别改为按独立状态位执行 case/条件选择。两类均不改变公开
指令、描述符格式、操作数位权、任务步骤或增加执行等待拍。远端 Matrix 六目标
（group exec/group pipeline/long group/accum pipeline/Matrix/Direct Array）和 Complex
三目标（含普通及反压）在编码版、逐位译码版均退出 0。综合结果必须另行判断，功能通过
不能替代面积与时序验收；上述代码仍为隔离候选，生产未采用。

候选及真实源文件：`.work/matrix_group_onehot_20261011/`、
`.work/matrix_group_onehot_bitdecode_20261011/`、`.work/complex_control_onehot_20261011/`、
`.work/complex_control_onehot_bitdecode_20261011/`。当前生产 147 个 RTL 模块的非空非注释
代码行数均不超过 1,000；本轮未修改 CPU、SoC、编译器或量化行为。


### 2026-10-11：结果上下文复用前的尾尺寸 C seed 缺陷定位

远端冻结生产 Direct RTL 新增五个带非零 C seed 的尾尺寸检查。原代码以固定四个 N 组
计算 4×4 的 seed context，而计算调度以 `ceil(N/4)` 紧排。`M=7,N=11,K=9,C=37`
在第 4 行第 0 列得到 49，golden 为 86；原 RTL bench 明确报错，make 退出 2。
这是一份 seed 落入错误上下文，不是量化舍入或端口总宽不足。

隔离修正候选的 4×4 seed context 改为 `row_group*ceil(N/4)+column_group`，
2×8 同步改为 `row_group*ceil(N/8)+column_group`；使用常量切片/加法表达，避免通用乘法。
五例覆盖 INT8/INT16、正负 seed、N 的一/二/三组和 2×8 尾列，均通过，make 退出 0。
证据为 `.work/matrix_context_seed_stride_20261011/{baseline_test,candidate_test}.log/.exit`。
完整 Matrix/Direct/array-context 回归和 125 MHz OOC 仍在执行；当前生产 RTL 尚未采用。

下一结果缓存候选按上下文返回的物理拓扑成组捕获：4×4 一拍四行、2×8 一拍两行，
不再逐行重复读取同一个 PE context。仍保留首行快照和当前列对，公开 96-bit PE 输入、
48-bit 累加读出、饱和语义和通用精度不变。单阶段独占字段候选则把 Complex 的 46 项
字段直接接入唯一写入阶段；离线逐项检查了非所属状态的保持默认值。两者均需等待
完整回归与 OOC 门禁，不能把候选设计描述当作功能或资源已经通过的证据。


### 2026-10-11：Matrix 共享贡献载荷直接匹配累加状态

正式通用阵列原来将每拍贡献扩成 64 bit，再截回实际 48-bit 累加边界。现按实例的
累加组织定义私有 contribution 宽度，正式阵列直接采用 48 bit；独立通用寄存器 PE 的
64-bit 配置保留，W4A8-only 的两条 signed 24-bit lane 仍紧排为 48 bit。
模式切换不改变公共 A 64/B 32-bit 数据端口、八叶 96-bit 产品、68-bit pair 流水或
四个公共 48-bit bank 结果。两项组合 pair 信号统一使用 package 的 signed 17-bit 类型。
没有改变指令、内存布局、流水级、MAC 数和握手时序。

远端九目标回归及独立 -O3 十二配置端口断言全部退出 0；含 9,384 次读出、56,400 次
乘法、160,064 次 pair 对照、30,000 次填充位检查、384 次 full48 seed/overflow 和
400,000 拍多精度 PE 流水。实际 array 实例新增 contribution=48-bit 断言。
同条件 125 MHz OOC 资源与 setup/hold 指标均复现生产基线，因此采用代码结构整理，
不声明面积收益；hold 尚未通过。设计推导见《Matrix多位宽共享端口与数值边界审查》
第 13 节，源码与日志见 `.work/matrix_contribution_width_20261011/`。


### 2026-10-11：Matrix 共享端口宽度来源统一到乘法叶

PE 公共 A/B 数据入口和单叶产品定宽现在从 package 的 4-bit、8-bit 叶类型及八叶数量
推导；PE 选择器和基础乘法器的私有扩展/产品声明同步使用这些类型。展开仍为 A64/B32、
八叶输入 96 bit、八叶完整产品 96 bit；各 dtype 共用同一物理端口。位权归约边界保持
4×17 bit，正式通用累加 contribution/结果保持 48 bit，不以外观同宽为由截断进位。
指令、存储布局、握手和流水级均不变。

远端冻结源码的四目标 -O3 回归退出 0：端口/叶/部分和/填充位数值合同、十二配置
9,384 次 PE 读出、200,000 组分段加法和实际阵列上下文。三文件展开新声明后的表达式
等价检查通过。证据在 `.work/matrix_shared_width_derivation_20261011/`；详细设计见
《Matrix多位宽共享端口与数值边界审查》第 14 节。这是功能/结构整理，无新增面积收益声明。


### 2026-10-11：移除 Complex 不可达的独立 FP32 ADD stream

重新检查生产 `npu_complex_task_router`，`fp32_selected_q` 的三处写入均为零，独立 ADD
stream 永远不能接收任务；FP32 ADD 指令仍由共享 mixed FMA 或兼容控制器处理。因此移除
该实例、`npu_complex_fp32_add_stream.sv` 及只测试这个过时实现的专用 bench。RTL/SoC
源清单、Complex OOC 脚本和 engines Makefile 同步清理，生产树已无该模块/bench 引用。
保留既有内部路由载荷布局，将未使用客户端口固定为空闲值，避免同时改变仲裁和指令接口。

远端最终清理快照以 -O3 执行 `complex`、`complex-throughput`（含 L1 回压）、
`complex-shared-fma-stream`（含回压），make 退出 0；真实 engine bench 仍校验 FP32 ADD
数值及其他 Complex 指令。证据为 `.work/complex_unused_add_retire_20261011/`。
清理后生产 RTL 的有效模块计数为 146，全部不超过 1000 个非注释有效行。

这项清理不计入面积优化收益。此前相同“只删除不可达实例、保留客户端布局”的 125 MHz
OOC 为 46,977 LUT，较冻结基线 46,974 多 3 LUT，setup WNS 仍为 -0.170 ns；因此没有
把源码行数下降或不可达实例数量当作 LUT 降幅，也没有宣称整体时序通过。


### 2026-10-11：Direct 重量化生产端/控制器/消费端总位宽统一

将实际只产生 `ROW_REQUANT_LANES×32` bit 的 Direct 重量化响应，从历史固定 1024-bit
公共载荷改为实际 lane 总宽，三处连接声明同步。正式两 lane 为 64 bit，各输出 dtype
使用同一端口容量；打包端按固定行切片连接有效 lane，其他行明确为零。面板布局、L1
地址/strobe、指令 ABI、PE 数、流水级和握手时机均保持原合同。避免将紧排 lane 总线
当作一个 signed 大整数扩展，否则负值可能被错误复制到未产生结果的行。

远端 -O3 检查通过：2/4/8/16/32-lane 打包 helper 的 87,040 次独立逐位对照；完整
Matrix、Direct；同一重量化算术 bench 的 Verilator generic/symmetric 检查。
19 个 Direct 用例周期和 PE 遥测逐项等于冻结基线，Icarus 算术 bench 的工具内部
断言日志保留，未记成通过。复现 `make -C rtl/engines matrix-quant-output-width`。

125 MHz Default OOC 采用写法为 43,686 LUT /37,195 FF /71 DSP /0 LUTRAM /
29.5 BRAM tiles，setup +0.047 ns、TNS 0；hold 仍为 −0.011 ns、16 端点。
相对已验收基线增加 83 LUT、减少 27 FF，属于接口一致性整理，不能宣称面积优化收益。
保留原表达式的补零视图候选为 43,734 LUT，未采用。设计和数值解释见
《Matrix多位宽共享端口与数值边界审查》第 15 节，源快照与证据位于
`.work/matrix_requant_result_width_20261011/` 及其 `_flat_` 对照目录。


### 2026-10-11：Complex 通用任务模式快照与 125 MHz setup 修复

新增 `complex_task_modes_t` 和 25 行的模式寄存器子模块。九个模式位仅在任务准入拍
从当前输入 opcode/numeric_cfg 捕获，执行期保持；不能从前一任务的 opcode_storage
采样。复位清零，原 ST_IDLE→CHECK 次序、INPUT_STABLE_FOR_TASK 两种接口合同、
全部通用量化/归约能力不变。控制与数据状态仍使用原 package，未修改 CPU/SoC 配置、
指令 ABI、数据格式或内存布局。

远端完整 Complex、带回压吞吐、共享 FMA stream 回归完成，32 条周期及遥测按用例
与冻结基线相同。新增 `make -C rtl/engines complex-task-modes`，覆盖全部 opcode、
量化标志、generic 开关、执行期输入变化、保持和异步复位，共 1,025 次；构建目标
自行创建输出目录。59 份生产源码与实际回归/OOC 的 SHA 一致。当前 SoC NPU 源码
清单中 143 个模块均不超过 1000 个非空非注释行，新增子模块与关键信号含中文说明。

125 MHz Default generic OOC setup 为 +0.013 ns、TNS 0；hold 仍为 −0.041 ns/6 端点。
采用该时序修复的 LUT 从 46,977 增至 47,338，面积成本另记面积日志；不能称为
完整时序或全 SoC 部署通过。冻结源码、配置、报告与用例对照在
`.work/complex_task_mode_capture_20261011/`。


### 2026-10-12：Complex 逻辑字分片复用和实际流水利用率验证

新增 66 行 `npu_mixed_fma_word_pipeline`，64-bit 逻辑 FP16 字按两路物理元素分两拍
提交，首/末片 tag 有序合并返回原字；FP32 仍单拍提交。固定的逻辑字接口保持 owner
路由和尾部屏蔽不变，算术特殊值、RNE 与定点转换复用原 mixed FMA。clear 同时清除
待发上半字和算术有效位。144 个 manifest 内生产模块均不超过 1000 个有效代码行。

新增 `make -C rtl/engines mixed-fma-word-pipeline`；在远端完成 18,432 次独立
旧流水 golden 对照，覆盖模式交错、特殊值、定点转换、受阻输入保持、受阻输出保持和
clear 后不得返回旧 tag。生产集成 `complex-shared-fma-stream` 正常/回压均通过，
完整 engine 与吞吐回归也通过；所有物理发射数等于实际返回数。

利用率计数改为真实内部算术的 `s_valid && s_ready`，不再把适配层停顿时重复呈现的
逻辑请求算作物理发射。连续供数的 FP32/FP16/交错模式均为物理 II=1、首末发射区间
100%。真实四行 256 元素 FMA stream 分别测得 FP32 1024 次/3440 拍（29%），
FP16 512 次/1045 拍（48%），定点转换 2048 次/3508 拍（58%）；95% 算子利用率
未达成，数据供给和串联转换仍需优化，不能用 core_eligible 作分母掩盖气泡。

逻辑 FP16 字现在需要两次物理发射，FP16/定点用例周期约增加 6.31%/7.83%，FP32
不变。125 MHz setup 正且资源减少的证据另记面积日志。后续小响应队列和单路 FP16
候选在远端独立测试/OOC，未验证前不替换正式 RTL。证据目录：
`.work/complex_mode_fp16_fold_20261011/`。


### 2026-10-12：Complex FP16 位宽裁剪、分片供数及流水利用率门禁

共享算术只保留端口实际供给的一路 FP16 对齐、规格化、转换和舍入链；单 FP16 lane 配置中，FP32 的 24-bit 尾数乘法与 FP16 的 11-bit 尾数乘法
使用同一个完整乘积，消除四个 12×12 乘积的交叉项拼接加法；多 lane 配置保留
原分块乘法合同。FP32 的规格化、舍入及特殊值语义保持不变。内部原始操作数寄存器按实际容量设为 32 bit，
公共请求/响应字仍为 64 bit。FP16 字分四个 16-bit 操作进入同一物理流水，返回时按
phase/tag 拼回；FP32 仍为一次 32-bit 操作。ADD/MUL/FMA 与输入转换继续复用该算术。
连续供数无回压时物理 II=1；这不表示 64-bit 逻辑字每拍返回，FP16 逻辑字 II=4。

mixed stream 的驻留块由四块改为六块，操作数继续存于规范同步 BRAM；slot、请求
和响应 metadata 按实际索引宽度连接，删除写应答不消费的 slot 字段。读应答 tag FIFO
使用 CUT_READY，隔离写回/转换反压到读请求的组合传播。保留独立读写客户端及故障
排空。FP32 的 length=511 需要 256 块，原 8-bit 分块计数/窄加法会溢出；现使用
10-bit ceil 加法、9-bit 块数和显式扩展后的末块比较，尾部屏蔽语义不变。

兼容控制器对七词 QACT cache key 先逐词寄存比较，在原参数装载/ROW_INIT 间隔后
消费。准入后功能编码寄存为 5 bit，compute package 只传递这个执行快照，避免 32-bit
function 比较进入累加、比较和饱和链。外部 descriptor 的 32-bit 功能字段和完整校验
保持不变，当前合法功能均不大于 26；高位不能直接截断后准入。没有新增指令执行拍。
测试专用 bind monitor 只在实际消费状态检查 cache 比较及功能快照等价；生产回归
cache 检查 3,873 次、功能检查 6,675 次通过，78 条引擎周期记录与 cache-only 候选
一致。浅层 QACT 输出 FIFO 的寄存器存储不改变这些周期。非法别名
测试覆盖 RMS/sum/sumsq/argmax 的每个高位 5–31，并在各组拒绝后执行合法任务
验证恢复，共 108 个拒绝和 4 个恢复。

`make -C rtl/engines complex-shared-fma-stream` 新增 ADD 正常/回压运行，覆盖三种
数据模式、长度 1/7/8/9/15/16/31/63/255/256/511、连续任务、读写并行、回压稳定和
故障后再次执行，共 148 条正常任务与 12 条故障排空。计数来自真实算术
`valid && ready`，所有发射等于返回。FP16 的 4×255–511 元素测试还以有效元素除以
完整任务周期校验 ≥95%，尾部 padding 不计为有效运算；最低为 96.408%。发射区间
无气泡的长 FP16 算例为 100%。独立旧四-lane 流水 golden 在一/两路物理 FP16 配置
各验证 18,432 次，共 36,864 次；这次对照使用本候选的实际 core 源码，覆盖模式交错、回压、clear、转换及特殊值。

| 四行 256 元素 FMA 模式 | 已提交两路 FP16 基线周期 | 新六块单路候选周期 | 说明 |
| --- | ---: | ---: | --- |
| FP32 | 3,469 | 2,329 | 增加驻留提高延迟覆盖，但单读口仍限制吞吐 |
| 原始 FP16 | 1,078 | 1,057 | 1,024 次有效 FMA，完整任务利用率 96.878% |
| 定点输入/输出 | 3,552 | 4,170 | 每元素含三次转换与一次 FMA，实际有效结果吞吐降低 14.82% |

不能把定点模式约 98% 的微操作发射率当作有效 FMA 利用率；其有效结果率约为
0.246 element/cycle。FP32 FMA 每元素需读取 A/B/C 三个 32-bit 操作数，当前单
64-bit 读口的理论上限为 2/3 element/cycle，本轮实测约 0.440；短任务也受填充/排空
影响。因此本轮只证明上述长 FP16 ADD/FMA 流的 95% 门禁，不宣称所有 Complex
归约、FP32 或系统算子都已达到 95%，也没有用这些 RTL 数字替代 CModel/SoC 对话验收。

生产源码清单共 144 个模块，均不超过 1,000 个有效代码行。综合冻结的 60 个源文件
与生产 RTL 的逻辑内容一致；两个文件仅补正中英文注释，逐文件 SHA 和去注释逻辑
校验保存在 `production_identity.json`。未修改 CPU、SoC 配置或指令 ABI。

远端 `-O3` 生产回归全部通过：`complex`、`complex-throughput`（正常/回压）、
`complex-shared-fma-stream`（FMA/ADD 正常/回压）、独立
`complex-mixed-fma-stream`（正常/回压）和 `mixed-fma-word-pipeline`。
共享测试共 148 条正常任务、12 条故障恢复，独立双客户端测试共 74 条正常任务、
6 条故障恢复。所有发射等于返回，并实际观察到读写请求同时被接受。

125 MHz 通用 OOC 为 46,197 LUT、28,268 FF、398 LUTRAM、20.5 BRAM tiles、
76 DSP；setup +0.120 ns/TNS 0、hold +0.010 ns/THS 0。相对上一提交增加
301 LUT/339 FF，减少 48 LUTRAM/2 DSP；这是一项流水与时序正向改动，不能
标为净 LUT 压缩。尚未完成全 SoC 布局布线验收，也没有证明所有 Complex 算子
均达到 95%。证据在 `.work/complex_fp16_native_fifo_20261012/`：
`production_test.log`、`production_metrics.json`、`production_identity.json`
及 `candidate/` 的配置、资源与时序报告；独立数值对照在同日
`complex_fp16_native_product_20261012/reference_{1,2}_test.log`。


### 2026-10-12：重复功能寄存器删除的时序反例

在 `74abea0` 的六驻留块、单 FP16 lane、完整尾数共享及浅 FIFO 寄存器存储合同下，
尝试删除 5-bit 执行功能寄存器，改用已有 descriptor 快照的低 5 位。外部 32-bit
校验和计算数值未变。远端完整引擎正常/回压、非法高位别名及共享流回归通过，
78 条引擎周期记录与生产版本逐条相同，cache/功能检查分别为 3,873/6,675 次。

但 125 MHz 通用 OOC 从 46,197 增至 46,317 LUT，FF 仅减少 6 个，setup WNS
从 +0.120 降为 −0.555 ns、TNS −4.113 ns、18 个失败端点；hold 仍为 +0.010 ns。
最坏路径是 `qhigh_q[22]→qoutput_q[31]`，21 级逻辑、9 个 CARRY4，数据路径
8.314 ns，其中逻辑 3.480 ns、布线估算 4.834 ns。不能把它误报为 descriptor
输入直接成为最坏路径；这里只证明删除寄存器改变了综合映射，并使量化输出链退化。
因此候选判负，正式设计保留轻量功能快照，不更改已验收流水。证据位于
`.work/complex_fp16_descriptor_view_20261012/`；面积记录见面积日志同日补记。


### 2026-10-12：Complex 控制寄存器明确写使能，消除未消费反馈

新增 `complex_control_write_phase_t`，五个位分别表示准入、装载、计算、数学返回、
写回阶段。写使能直接由已注册状态译码，不新增状态、流水级或时钟域。99 个字段
按原控制器实际赋值分支更新；未被该阶段写入的字段保持，D 端为显式 don't-care，
去掉无效阶段反复选择旧值的反馈逻辑。状态、status、fault、descriptor 和 opcode
继续按原合同无条件提交；尤其 status/fault 默认清零、DONE 回压保持及
INPUT_STABLE_FOR_TASK 的 descriptor 行为不能改为普通字段的 CE 保持。

五个阶段及逐字段写掩码在 `write_phase_contract.json` 可复核，package 内打包
控制信号，源码新增中文注释。远端 -O3 完整引擎、正常/回压、148 条共享
ADD/FMA 流水任务、12 条故障排空、独立流水及 word golden 回归通过；
78 条引擎周期记录与上一版相同，长 FP16 最低有效利用率仍为 96.408%。
60 份生产源码与 OOC 冻结源逐字节一致，全部 NPU 生产模块仍不超过 1000 个
有效代码行。没有修改 CPU/SoC、指令 ABI、数据精度或支持的算子。
证据：`.work/complex_register_ce_20261012/`。资源结果另记面积日志。


### 2026-10-12：Complex 未消费输出网清理

删除顶层及兼容路径中 25 个只有声明、未消费输出连接或常量驱动的内部网；
子模块的 write_intent、地址和 empty_after 未消费端口改为显式空连接。
保留其他实例实际使用的公共输出及外层调度上下文使用的命令 ID 接口，
不删除有效数据通路。Complex 43 个模块均有生产源码中的实例依赖。

完整 Complex 正常/回压、非法编码及共享流水回归通过，78 条周期记录与
阶段 CE 生产版本相同。60 个生产源码与冻结源逐字节一致。125 MHz 通用
OOC 仍为 45,376 LUT/28,278 FF、setup +0.098/hold +0.010 ns，与 CE 版本
逐项相同；属于源码清理，不虚构面积收益。所有生产模块仍符合 1000 行限制。
删除清单与报告：`.work/complex_unused_outputs_20261012/`。

### 2026-10-12：RMSNorm/A8 缓存流水连续供数及互斥阶段复用

RMSNorm→Dynamic A8 首遍只从 L1 读取 source/gamma，第二遍只使用标准 BRAM 行缓存，
删除旧的第二遍 L1 读计算分支及无消费计数器。四条 INT16 乘法 lane 共用平方、首遍
乘积和缓存乘积；新增可反压操作数流水与 package 内打包的阶段/group/lane 标签，
切断缓存 RAM→乘法→abs 的长路径。缓存可同拍消费旧响应并发起下一读，不再隔拍请求。
归约、缩放乘法、RNE 和输出打包保持独立流水边界，四个 A8 code/拍，两个组拼成一拍
64-bit L1 写载荷。通用算子、量化数值合同、有效长度与发布顺序均保持兼容。

新增通用 `npu_unsigned_round_shift`：固定级距移位时共用 guard/sticky 归约网络，
不再每条 lane 独立生成逐 bit 动态比较链。输入为无符号 magnitude，符号在调用方保留；
超范围 shift 全部辅助输出置零，明确不同于一般无限 sticky 的 shift-jam 合同。

常规 Complex 回归加入 `npu_complex_rms_pipeline_monitor`，检查访问阶段互斥、第二遍
不存在首遍读响应、缓存稳定段利用率及长行完整量化段利用率；单独记录外部反压。
896 元素完整量化段 230 拍，有效 lane 利用率 97.391%，正常任务总周期 1,577；
7 元素完整量化段只有 21.875%，不将长行指标外推到短行。总任务还包含首遍归约、
标量数学和状态发布，不宣称所有 Complex 指令已达到 95%。参数 ABI 无变化。

远端 `complex`、`complex-throughput`（含 stall）、共享 FMA 正常/ADD/stall 回归通过；
舍入组件全输入 SAT 等价证明与 229,696 组 RTL 数值检查通过。61 个冻结生产模块与
主工程逐字节一致；所有生产模块仍符合 1000 行代码限制。测试命令：
`make -C rtl/engines complex complex-throughput`、`make -C rtl/common round-shift`。
证据：`.work/complex_rms_operand_pipeline_20261012/`，资源结果另记面积日志。

### 2026-10-12：共享乘积寄存替代独立操作数寄存组

继 `ea9355b` 的可流水复用后，四 lane 乘法输出直接共用原 Pass 2 乘积
寄存组，以有效位和打包的阶段/group/lane 标签管理消费。首遍 source 平方、
gamma 乘积和缓存乘积均经过此级；abs/max 与缩放乘法使用后级流水，不再
让 RAM→乘法→绝对值进位链出现在同一拍。缓存响应、乘积输出、缩放、
舍入与打包各级可独立保持反压载荷，持续接收一组四元素/拍。

896 元素量化段包含同步缓存读、流水填充及排空共 229 拍，实际有效元素
利用率为 97.817%；稳定段 224 组/224 拍。正常任务总周期 1,576，反压
场景 1,643；7 元素正常任务维持 910 周期，无先前额外一拍的小任务开销。
该测量仅说明长行量化段，首遍归约、标量数学、状态发布及其他算子的
95% 目标不能由此推定。指令和量化 ABI 均未变化，保持数学与故障合同。

通用 Complex 正常/反压、尾部、状态发布、非法配置及共享 FMA 回归通过；
生产源与 61 文件冻结源逐字节一致。`npu_complex_rms_pipeline_monitor`
继续作为常规回归的一部分，包含内部空泡与完整量化段利用率检查。源码
不含重复乘积寄存或 DSP 专用 wrapper；生产模块代码仍不超过 1000 行。
证据：`.work/complex_rms_product_pipeline_20261012/`，资源见面积日志。

### 2026-10-12：Complex 控制状态按真实写事件提交

五个组合阶段新增同一 package 定义的写掩码，99 个字段的实际赋值产生写事件；
三个数组按 word/lane 独立更新。父控制器按既有状态选择阶段的载荷和掩码，
寄存器仅在对应写事件有效时提交，未写字段保持，不再要求各阶段复制宽反馈。
state、status、fault、descriptor、opcode 保持原提交方式。没有新增状态或
请求延迟；字段掩码是组合控制，不是模型参数或额外指令格式。

整数平方和采用一个明确例外：保留原 admission/compute 阶段反馈选择，以
修复快速 carry 路径的 hold 问题。其它字段使用精细写事件，不缩小统计位宽、
删除通用算子或减少 PE。复位控制和未复位载荷继续分离。

新增 `make -C rtl/engines complex-field-write-contract`。五个冻结旧阶段只作
测试参考，逐字段比较实际写值与保持行为，同时比较剩余控制输出。覆盖
64 个状态编码及随机完整请求，81,920 请求、3,866,624 次检查通过。主工程
正常/反压、非法配置、尾部、状态发布回归通过；72 条周期指标全部保持，
RMSNorm/A8 长行量化段仍为 97.817%。新 package 和所有实例都接入 FPGA、
SoC、DC 和 VCS 的现有源列表；生产模块仍不超过 1000 行代码。

62 个生产模块与冻结源一致。证据：`.work/complex_field_write_holdfix_20261012/`。
资源、两个候选与定向 hold 修正结果见面积日志；全 SoC 部署目标仍未验收。


### 2026-10-12：量化流水独立阶段连续发射与载荷复用

QMUL 在既有合法 INT8/INT16 路由内使用 17 位中心值乘法，保留低 32 位乘积；
其乘积寄存与 QADD/REQUANT 互斥中间输入合并。QADD 两个输入的缩放不再互相等待，
六级流水的有效位及数值顺序保持。普通 256 元素 INT8/INT16 QADD 分别从
1,199/1,999 降到 1,007/1,615 拍，反压回归分别为 1,040/1,638 拍。

新增 `npu_complex_quant_pipeline_monitor` 并接入常规完整引擎和吞吐回归。
检查每级无丢拍、独立缩放无空泡、最终求和只消费已提交数据、合法中心值可表示。
统计按真实计算段计时，包括依赖等待和排空；8 元素 QADD 为 12 次发射/24 拍，
尚未达到 95%。不把长 FP16 流和 RMSNorm/A8 的局部达标结果推广至所有算子。

远端 `-O3` 冻结源及实际生产源正常/反压、故障、尾部、共享 FMA 回归通过；
62 个生产源与 OOC 冻结源逐字节一致，SAT 中心值位宽证明通过。
通用 125 MHz setup/hold 通过，资源差值见面积日志。
证据：`.work/complex_quant_match_20261012/`。


### 2026-10-12：QADD 按元素依赖推进末端流水

最终输出缩放逐对判断依赖，不等待整块输入缩放完成。已有有序流水的响应计数
同时标记当前两份输入已提交；回归监视器检查真实提交标志，保证未读取旧值。
完整 Complex 生产正常/反压、尾部及异常回归通过；冻结源共享 FMA 回归通过。
256 元素 INT8/INT16 正常任务为 911/1,551 拍，反压为 913/1,553 拍。
计算段真实统计仍为 57.143%（8 元素），不把连续输入阶段的 100% 当作完整计算段指标。

还应区分带宽上限：混合 FMA 已有独立写通路；三输入 FP32 的单 64-bit 读口
每两个元素需要三拍读取，因此读端上限为 2/3 FMA/拍，实际约 44% 仍有调度空间。
该限制不能用额外缓冲完全消除，也不能通过更改计数分母宣称整个引擎达到 95%。
证据：`.work/complex_quant_ready_20261012/`；资源见面积日志。


### 2026-10-12：动态A8保持精度的有效位运算与量化载荷共享

把由FP32尾数构造的特定Q31乘数表示为24位尾数×固定2^7，乘积末端补零，保留原
40位舍入合同。该优化仅用于本模块构造的乘数，不应用于支持任意Q31数值的通用配置。
八条lane继续每拍并行计算；QMUL中心值和QADD/REQUANT输入在互斥指令内共享寄存器。
取17位切片后显式恢复signed，防止无符号扩展改变负数结果。

引擎bench改为使用实际移位组件与独立商/余数数值参考，不再调用已删除的内部function。
远端实际生产源完整正常/反压、非法参数、尾部和动态量化发布回归通过；冻结源共享FMA
回归通过，相关位宽/移位/乘积形式证明通过。全部任务耗时保持逐对QADD版，已有RMS与
FP16长流95%门禁保持；通用量化整段95%仍未达成。资源下降见面积日志。
证据：`.work/complex_quant_input_share_20261012/`。


### 2026-10-12：Matrix 存储与结果包握手流水采用

结果tile改为16bank伪双端BRAM，首两行小旁路保留compact/raw合同；结果按同步RAM
节拍准备完整包。valid在包被接受后清除，与列对推进同沿，反压时数据保持，减少跨模块
组合ready链。carry-save压缩器复用兼容累加器，保持原加数优先级和64位模加。
低字返回登记上字校验符号，FINAL把指数配置与宽移位分拍，复用已有数据寄存器。

普通整tile约多49拍准备，FINAL每列多一拍；M1/native部分和不新增准备，W6 K2048
仍4741拍，长K1024稳态PE占用仍99.9%。不将该指标外推为短任务或全部算子的95%。
指令、数据类型、异常及软件ABI不变；新增接口只在引擎内部。

生产完整Matrix/Direct、独立33/34位包scoreboard、Group反压/故障及Vector/MV并行
回归通过；冻结源profile/group-pipeline通过，carry-save全输入等价证明通过。
生产源码与冻结源代码相同（一个注释纠正），158个生产模块最多999代码行；
通用125MHz setup/hold通过，资源另记面积日志。
证据：`.work/matrix_packet_ready_20261012/`。


### 2026-10-12：Complex 两lane缩放结果采用打包BRAM及同步预取

两路scaled数据分别打包为64bit相邻元素对，使用标准1R1W BRAM；读地址预取下一对，
ready寄存检查数据已经提交，保证同步读和旧数据碰撞语义。两条Q31流水不增加运算阶段，
保留原两次输入舍入及一次输出缩放的数值合同。源、结果尾部和非法配置行为保持。

主工程完整Complex正常/反压、故障、尾部、量化发布回归通过，冻结源共享FMA通过。
流水监视器及RMS/FP16长流95%门禁保持。INT8/INT16 QADD 256元素为943/1615拍，
反压为955/1638拍，分别比前一版增加32/64拍；换取的资源下降见面积日志。

通用量化仍按小beat调度，完整计算段尚未达到95%；下一轮将扩展行窗口并连续推进
独立输入及final phase，消除小块反复填充/排空。不宣称本次已完成全部Complex流水化。
证据：`.work/complex_scaled_ram_prefetch_20261012/`；62个生产源与冻结源相同。


## 2026-10-13：设计文档与实验日志分离

27篇历史日志、实验记录和阶段审查迁入 docs/logs；8篇混合文档的历史全文独立归档，另拆分设计内的实验或验证章节。docs主目录保留架构、数值、接口与运行说明，迁移索引见 docs/logs/README.md。历史原文、失败实验和工作区已有追加内容保留，Markdown引用与图像路径同步更新。

《LLM量化推理精度优化方法》按方法报告重写，补齐W4 affine零点校正、token A8、公共指数与动态INT16、位宽和误差上界、ridge解、block与logits目标推导；以原始论文对照AWQ、SmoothQuant、QQQ、QServe、OmniQuant及I-LLM。三张图由随文CSV和Matplotlib脚本生成，10份现有原始文本/JSON证据保留SHA-256。明确bias在归一化后、组合尺度与静态因子分解不自动逐位等价、32K配置不等于占满32K，以及单位置周期不能代替完整对话吞吐。本次未运行新的量化或SoC实验。


## 2026-10-20：Matrix 数值诊断保持寄存器与 CModel 契约补齐

- 将合法输出饱和、内部范围错误、非法量化参数分为三类，接入 Matrix→LSC 旁带；分别保存
  32-bit 饱和计数和首次命令身份，由 CPU W1C 清除，同拍新事件优先。新增 CSR 为
  `0x0380–0x03b0`，驱动定义、功能 CModel 和周期桥同步。
- CModel 补齐规范化 Q31 乘数的低七位及最高位检查，FINAL 对齐遵循 RTL 的 signed64 和
  最大 15-bit 左移边界，避免宿主 128-bit 类型接受硬件无法表示的值。
- 远端通过 2,823 组 RNE 向量、三类真实 Matrix 事件、L1 回压、LSC 软件清除与复位保持、
  全核 RTL lint；155 个 RTL 模块非注释代码均不超过 1,000 行。
- 全量 CModel 42/44；改动前工作区和隔离暂存区均同样失败于 Vector 1407 行、inline 367 行，
  本轮相关 Matrix/LSC/周期桥测试均通过，未把既有失败记为已修复。
- 本轮不构成全部精度优化完成；Complex 宽归约、PV FMA、RoPE/KV、LM Head 静态包核验继续推进。
  设计与 CSR 说明见 [NPU数值精度与异常监测设计](../NPU数值精度与异常监测设计.md)，
  命令、证据及覆盖边界见 [数值监测实施记录](NPU数值精度与异常监测实施记录.md)。

## 2026-10-20：在线 PV 共享融合乘加与跨片数值回归

- 在线 PV 取消内部乘积写回及第二轮 ADD 遍历，以共享 FP32 FMA 更新 64 路分子；沿用
  原同步 RAM bank 和共享 FMA，没有增加运算实例。CModel 和 CPU 浮点 attention
  的乘加显式同步 fused 语义，完整 attention 分片与归约合同仍需继续核对。
- 同平台 128 项 INIT 从 55,501 降至 51,405 周期（-7.38%），L1 请求数不变；FINAL 周期不变。
  该数据仅是同资源单模块对照，不是完整模型的 token/s。
- 独立抵消向量验证从原分步运算的 0 恢复到正确 FMA `b2e2820c`。正常及反压下的 leaf 与
  正式 Complex 整引擎路由均通过；CModel 新增最大值重缩放、固定最大值跨片逐位回归。
- CModel 43/45，保持既有 Vector/inline 两项失败；全核 lint 与 155 模块行数检查通过。
  设计见 [Complex融合数值边界](../Complex算子融合与FP16流水优化设计.md)，详细证据见
  [在线PV融合乘加验证记录](Complex在线PV融合乘加验证记录.md)。

## 2026-10-20：FP16 输入精确宽归约

- 新增 FP16→signed53 精确累计→FP32 一次 RNE 的 SUM 模式，跨片保留完整和。旧同宽
  FP16 SUM 的行为独立保留；新模式不占用共享 FMA，输入每拍四元素。
- cmd128 payload bit13 选择宽模式；inline/external descriptor、驱动、汇编器、模型
  编译器和 CModel 同步。显式 FP16 输入的 `FP32Sum` 自动分片并生成 binary32 输出。
- 独立数据通路覆盖全部 FP16 编码、随机长行、极值、特殊值及 tie；正式路由和 L1
  回压、故障排空、跨片格式保护通过。修复一条规格化长路径后，在目标切换前的
  `xc7a200tfbg484-3`、125 MHz OOC route 中，
  使用 1159 LUT、613 FF、0 DSP/RAM，setup WNS +1.951 ns、hold WHS +0.046 ns。
- 以上只是通用归约功能和独立模块时序，当前 SoC 参数及 Qwen 图未启用它。详细定义见
  [FP16宽归约设计](../FP16宽归约数值与指令设计.md)，证据见
  [实施与验证记录](FP16宽归约实施与验证记录.md)。


## 2026-10-20：RoPE 饱和监测与双来源保持型计数

- RoPE 在原 Q15 RNE 后生成每分量 INT16 饱和标志，随弹性流水保持；legacy/stream 均按
  有效结果退休上报，不改变运算、成功状态或完成中断。Complex 事件命令在任务接收时锁存。
- LSC 同时累计 Matrix/Complex 事件，按类别保留首次命令；同类同拍身份以 Matrix 为先，
  两路计数均保留。软件 W1C、同拍事件优先及 UINT32_MAX 饱和计数保持原合同。
- 远端独立 RoPE 2,575 向量、正常/背压完整引擎、双来源数值监测及 LSC CSR 测试通过。
  CModel 新增 2,567 向量与实际 RoPE→周期桥→CSR 检查；全量仍为 45/47，保留既有两项失败。
- 本轮增加可观测性，尚未证明所有 SoC 导出包的 Q/K 余量及 KV/attention 尺度一致，
  不宣称完整模型精度或性能已改善。见 [RoPE饱和监测与范围验证记录](RoPE饱和监测与范围验证记录.md)。


## 2026-10-20：RoPE 前置重量化的范围保护

- 通用参数工具根据 Q15 系数 L1 界生成输入余量，并检查实际编码 Q31 参数的端点；
  静态 SoC 导出复用已有 Q/K 前置重量化，同时更新 QK 的物理 scale，不增加指令。
- 远端全部 INT16 输入、32K 位置系数表、24 层两位置参数图测试通过；完整引擎及 CModel
  验证 in-place REQUANTIZE→RoPE 的真实组合，满量程角点不再旋转饱和。
- 完整模型与长 KV 会话尚未重新验证，不宣称端到端精度或 token/s 提升。见
  [RoPE前置重量化与KV尺度联动验证记录](RoPE前置重量化与KV尺度联动验证记录.md)。


## 2026-10-24：FP32 重量化整行流与共享数学入口隔离

通用FP32_REQUANTIZE复用原两条FMA和一次任务倒数，两项源FIFO连续送入转换，结果
驻留四个标准RAM bank再按beat写回；普通INT8/INT16、compact-A填充及QFR1合同保持。
数学入口小FIFO保留标量单在途和同类EXP流准入，避免Online控制直接穿透共享ADD入口。
完整Complex正常/反压、1101项数学分发及36组旧新数值/故障对照在远端通过，独立不等
lane延迟/反压另6组通过。256项INT16正常12372→434拍；这不是整模型token/s结果。
原始参数/指令ABI不变，CPU/CModel不引入新数值算法，粗周期模型不能认证新RTL吞吐。
设计见 [吞吐匹配分析](../Matrix与Complex吞吐匹配分析.md)，全部实验/物理核验身份见
[吞吐剖析记录](Matrix与Complex吞吐剖析记录.md)。完整200MHz物理与32K/DDR对话仍待验收。


## 2026-10-24：连续行读的控制路径缩短

读取器直接寄存退休字节位置与首拍偏移，单独保存小位宽在途信用，消除其到PV覆盖
判断/状态的宽组合链。没有改变数据延迟、返回顺序或错误排空合同；独立读取器、
完整Complex正常/反压及四路Online测试通过，276条数值提交与原基线一致。
针对的是布局审查中的24级路径；全核200MHz物理结果尚不能由叶级综合代替。

## 2026-10-24：CPU 实际 UART 文字输出与完整字符计时

新增完整 ByteLevel 词表到原始字节索引的编译、通用 C 查表/UART 发送及仿真串行引脚
捕获。固件在下一次 NPU 程序启动后输出上一 token 的字节，不再仅发送 token ID 并让
宿主生成文字。前端只显示实际 UART 字节，用 tokenizer 独立校验，按完整 UTF-8 字符
到达计时；空 EOS 不增加文字吞吐量。设计与 ABI 见
[SoC串口流式文字输出与计时](../SoC串口流式文字输出与计时.md)。

远端最终编译器/C/前端及 RV64 O3 固件检查通过，实际 SoC 的专用传输测试和真实波形
回放通过。该传输测试明确 `no_model_inference=1`，不代表完整模型或10 token/s达标。
初次混合日志因 RTL TX FIFO 调试回显造成 UTF-8 解码失败；现将原始 stderr 单独保存，
不修改 UART 硬件、不用调试回显替代波形，也不把该失败隐藏为通过。

## 2026-10-24：128物理PE共享阵列与真实L1宽读入口

- 将扩展阵列实际接入 Direct→Matrix→Matrix/Vector→single-core→banked L1。
  八平面×十六列共享 128 个物理 PE，W4A8 峰值 1024 MAC/cycle；旧命令复用 plane 0，
  没有保留重复的十六 PE fallback。增加带回压的精确 48-bit 平面归并流水。
- 连续 24 拍全物理发射、48组原始平面和/768列归并结果通过独立整数 golden；
  原公开阵列测试在 16/128 PE 下均通过，包括多位宽、拓扑、16 context、seed 和 clear。
  回归中修复 STREAM_GROUP_INIT 的旧代际可见性，以及非法 INT4 误标 context 有效的问题。
- 真实 2MiB/16-bank L1 测试通过11项：N=1/7/15/16、地址偏移0/8/24、请求/响应反压，
  首/中/末读错误的排空及无复位恢复。完整N=16单group为59拍，36个256-bit读beat、
  两个连续1024-MAC物理步；反压案例81–89拍。
- 完整 Group Requant 指令回归在128 PE配置下通过普通/反压运行，包含K=256/896/4864、
  legacy v2与新宽域v3/v4、尾列、FINAL一次RNE、饱和及错误类别检查。N=17的四个Direct
  子任务实际接受144个宽beat，只有8个PE逻辑步。普通模式前/后ACCUM为303/181拍，
  反压366/223拍。窄口A读计数相应剔除已经迁移到独立宽口的Direct读取，数值golden不变。
- 远端证据根目录 `.work/logs/vu13p_timing_20261023/`：
  `matrix_shared_parallel_bank_1024_v2.log`、`matrix_parallel_array_compatibility_v4.log`、
  `matrix_parallel_group_real_l1.log`、`matrix_1024_full_group_v3.log`；普通指令结果另见
  `/tmp/npu_scaleup_20261024/full_group_v2.build.log`。新大阵列的OOC、完整SoC token和
  10 token/s尚未验收，不能由局部测试推断通过。
- 设计说明：[VU13P共享PE阵列与Complex并行扩容](../VU13P共享PE阵列与Complex并行扩容.md)。

## 2026-10-24：Complex八lane PV与128-bit V读口

- `ONLINE_LANES=4/8` 从 Complex、single-core 到 SoC 和 chat 仿真顶层贯通。
  八lane模式复用原两条共享FMA，补足六条FP32流水；保留4-lane下的2/4物理流水面积配置。
  package携带最大八lane载荷，小配置显式清零未用字段。未修改FP32运算、EXP近似或逐score累加顺序。
- V/分子缓存改为4/8个单读单写BRAM bank，slot、旁路、覆盖信用、尾组和tag随lane数一致变化。
  八lane增加独立128-bit L1读口，由两个普通64-bit bank客户端组成；旧score/状态和其他算子的
  64-bit口保留。通用row reader支持8/16-byte beat，错误后保持反压请求并排空在途响应。
  标量访存诊断配置仍按真实64-bit载荷限制写入数，避免把宽口补零误写为后四个有效值。
- 远端4/8-lane PV普通/反压回归均通过，每版276条提交摘要中成功任务逐字一致；四条差异
  仅为故障末beat注入地址由120调整到128-bit口的112，状态/无写出/排空合同一致。
  非对齐INT16/FP32、signed extrema、跨chunk rising-max、fused cancellation、
  首/中/末错误与无复位恢复保持原golden。额外八lane/关闭value-stream诊断回归也通过。
- 完整Complex引擎4/8-lane两版普通及反压回归通过，各含112项功能位宽检查；
  128-PE+8-PV、AXI256完整SoC lint无Error/MULTIDRIVEN/UNOPTFLAT。
  RTL模块审计为191个模块，本次修改的Complex Engine/PV分别为980/964行，均不超1000行。
  全库仍有一项既有超限：未在本次修改的Program Sequencer为1018行，不能宣称全库审计通过。
- 服务时间并不随lane数等比下降：128-score INT16 INIT从2970降到2820拍（约5.05%），
  UPDATE从3340降到3181拍；FP32 INIT从24909降到23757拍。
  RAW反馈、标量分母递推及准备/提交仍限制吞吐，未达到全算子95%利用率或完整模型10 token/s。
  Matrix同一指令BFM的16-PE/128-PE ACCUM为298/303拍、后续tile171/181拍；该BFM原panel口
  与新宽口的时延不同，不据此推断真实banked-L1加速比，也不把8倍物理峰值作为8倍模型加速。
- CModel配置支持128PE及独立`online_pv_lanes=4/8`，修复旧`16/physical_pes`在128下为零的
  phase计算；传统列相位仍至少一拍。49项CModel回归通过，增加4/8/16/128的dtype/舍入/溢出
  覆盖及128PE的CPU v11量化golden、N17尾列对照。周期模型仍是近似，未伪造8倍周期缩减；
  大阵列端到端周期校准须等完整RTL结果。
- 证据根目录 `.work/logs/vu13p_timing_20261023/`：`complex_pv4_scaleup_regression.log`、
  `complex_pv8_scaleup_regression.log`、`complex_pv8_nostream_regression.log`、
  `complex_engine4_scaleup_regression.log`、`complex_engine8_scaleup_regression.log`、
  `soc_matrix_1024_complex_8_lint.log`、`scaleup_module_line_audit.log`、`cmodel_scaleup_regression.log`。
  PV普通及反压明细在`/tmp/npu_scaleup_20261024/complex_pv_{4,8}.build.log`。

### 本轮扩容的补充验收与远端后台任务

- 进一步覆盖128-bit口完整INT16 byte offset 0/2/4/6/8/10/12/14和FP32 offset4/8/12，
  普通及反压回归通过。4-lane基线258条成功提交记录均能在8-lane扩展测试的346条成功
  记录中逐字找到，没有输出缺失或新增数值偏差。摘要与对照分别归档为
  `complex_pv4_baseline_profiles.log`、`complex_pv8_full_alignment_profiles.log`和
  `complex_pv8_numerical_equivalence.json`，位于上述远端证据根目录。
- 为排除主工作区其他未提交修改的影响，从干净提交单独导出源码并在远端验证：
  CModel **48 tests / 0 failures**、128PE完整Group Requant普通/反压全部通过。
  此前49项是主工作区含额外实验测试的成绩，两者不混写。独立提交证据为
  `clean_commit_scaleup_regression.log`，CModel明细为
  `/tmp/npu_scaleup_20261024/clean_commit/cmodel.log`。
- 扩容SoC于远端2026-10-24 11:00启动：128物理PE/1024 W4A8 MAC峰值、8个PV FP32 lane、
  系统/NPU AXI256、200MHz、DDR时序、零初始KV与32768容量。源文件在构建期间hash稳定；
  同一二进制并发执行完整ChatML“你好”（最多64输出token）和三轮记忆/阐述fixture
  （每轮最多341，合计上限1023）。仿真线程2、远端构建32线程、O3，未终止旧任务。
- 三轮实际UART UI：`soc_scaleup_1024mac_8pv_20261024.stdout`；“你好”UI：
  `soc_scaleup_1024mac_8pv_nihao_20261024.stdout`。同名前缀`.sim.log`为ASCII硬件遥测，
  `.manifest.json`记录源和包SHA、构建配置、采样合同与数值验收状态。
  该图仍为既有argmax诊断，不冒充官方sampling验收，`release_acceptance=false`。
  两个任务均已输出READY、`uart_text=1`并进入真实prefill；尚无完整回答或实测token/s。
- 新矩阵与Complex的物理核验并行运行，日志为`matrix_1024_production_physical.log`及
  `complex_8pv_production_physical.log`。使用冻结提交源码、独立父寄存驱动新宽口，
  VU13P-2/5ns/0.2ns不确定度与原物理IO预算；新配置尚未得到post-route结论。


## 2026-10-24：扩容Matrix复用A取数响应进行仿射校正归约

- 128PE宽前端新增II=1的INT8归约树，复用原有四个A响应，取消成功宽路径的独立ACT_SUM扫描；
  原始W4A8部分和、zero-point、scale、宽域合并与最终RNE不变。下一组Direct提前完成时，其A和
  与原始矩阵结果一起保存，缓存按实际Direct group寻址。旧配置与非宽路径保持原控制合同。
- 远端完整Group Requant普通/反压回归通过，覆盖v2/v3/v4、K256/896/4864及数值/错误路径。
  同一BFM首个N17/K256 ACCUM由303降至271拍；后续tile181至180拍。反压首任务366至330拍，
  后续223至227拍，后者因握手相位变化略增；不能宣称所有场景等比例加速或完整模型已达标。
  宽读36beat/group、PE发射数量不变，额外A校正读从32降至0。
- 真实banked L1前端14例通过，含全-128、全127、交替极值的独立A和golden、非对齐、尾列、
  首/中/末响应故障和无复位恢复；正常任务仍59拍，没有为归约增加取数/计算间隔。
  旧16PE完整普通/反压、独立profile/组流水回归均通过；完整SoC lint无Error/MULTIDRIVEN/UNOPTFLAT。
- 控制器的profile退休拆为61行子模块，主控制器967行，新增归约树33行（均不计注释）；
  全库既有Program Sequencer超1000行的情况未在本次解决。
- 远端证据根目录`.work/logs/vu13p_timing_20261023/`：
  `matrix_fused_activation_sum_full.log`、`matrix_fused_activation_sum_real_l1.log`、
  `matrix_fused_activation_sum_legacy16.log`、`matrix_fused_sum_controller_regression.log`、
  `soc_fused_activation_sum_lint.log`、`fused_sum_module_line_audit.log`。
  此项不改变ISA数值定义；CModel周期模型尚不能替代扩容后RTL的端到端周期测量。


### 128PE编译目标与实际激活PE数

编译器新增128PE目标校验，保留旧默认16。资源报告记录128×8个基础乘法单元；普通
DIRECT_GEMM按plane0实际最多16PE/128 W4A8 MAC每拍报告，避免把资源峰值当成每条命令
的吞吐。远端`test_vu13p_target`与`test_direct_outer_schedule`合计8项通过，覆盖4/8/16/128
目标、有效地址和非法配置。证据为`compiler_128pe_target.log`，位于本节同一远端日志根目录。


## 2026-10-24：Complex扩容后的请求准入与短路径时序处理

- 审查已完成的4-lane row-cursor物理核验：整体setup WNS为-1.237ns，最差在核验壳到OBUF；
  单独核内最差-0.766ns，路径由PV src1 base经V行完成、SUM clear绕到math准入FIFO CE。
  hold最差-0.071ns为FP32 requant tag的SRL16E到FF。原报告没有通过200MHz，不能用父IO路径
  为核内违例开脱。审查脚本为`.work/vu13p_fused_activation_sum_20261024/audit_complex_row_cursor_route.tcl`。
- 为PV证明clear与有效REQUEST互斥后，删去冗余组合取消项，通用helper默认取消语义仍保留；
  加入互斥断言和禁止清除已接受请求的断言。FP32 requant七级tag保留49FF，位宽、延迟和写地址
  不变；核验壳用独立IO签名寄存器保持原1ns外部预算，未修改生产接口或放宽时钟约束。
- 远端PV4/8普通/反压通过；8lane的346条成功输出摘要与原版完全一致。完整Complex4/8普通及
  反压均通过，各有1291次cache和2225次function控制快照检查。FP32 requant新旧实现等价、
  非对称双lane返回、尾数据/错误/普通/反压测试均通过。
- 证据在`.work/logs/vu13p_timing_20261023/complex_timing_cut_verification.json`，
  `complex_engine{4,8}_timing_cut_{normal,stall}.log`、
  `complex_tag_ff_requant_normal_and_stall.log`；初次requant补充任务因测试源缺失失败，补齐原有
  源文件后重新通过，旧失败记录保留，不能与成功证据混用。
- 新的8lane全通用Complex物理核验已冻结干净7852c73及上述四文件覆盖，使用VU13P-2、5ns、
  0.2ns不确定度、原IO预算和SLR0；日志`complex_8pv_timing_cut_physical.log`，结果尚待路由，
  不能宣称时序已修复。扩容Matrix独立综合优化后为160048 LUT、141776 FF、85 BRAM tile、
  1551 DSP，占器件LUT约9.26%；这是带父寄存核验壳的OOC数据，不是全SoC部署结果。
- 远端系统盘短时耗尽，补充脚本上传失败后重传；保留全部活跃任务、模型、结果。已解压的本轮
  源归档转至/tmp并保留原路径链接，Oct7—11已完成Verilator构建移至/home并保留路径链接。
  新构建和大日志继续放/tmp，避免系统盘影响仿真输出。


### 融合版扩容SoC后台复核与Make入口

- 远端2026-10-24 11:53:32开始运行融合版：128PE/1024 W4A8 MAC每拍、8路FP32 PV、
  DDR256/200MHz、32768 KV容量、零预载KV、完整ChatML。构建57.364s，构建期间源码hash
  稳定；源同步不带.git，manifest改为明确记录本地209323e基线与实际源码hash，保留最初
  因读取远端.git失败的构建日志。
- 同一二进制并发运行“你好”至EOS/64token和三轮记忆/阐述、每轮341token的fixture。
  三轮进程3950883，“你好”3950885；这些PID仅供此次记录，应以进程命令和manifest复核。
  三轮UI为`soc_scaleup_fused_1024mac_8pv_20261024.stdout`，“你好”为
  `soc_scaleup_fused_1024mac_8pv_nihao_20261024.stdout`；同名前缀`.sim.log`是ASCII遥测。
- 两个任务均已输出READY及`uart_text=1`并进入真实prefill。首百万拍accepted=2546、
  独立ACT_SUM阶段计数为0，说明融合校正路径确已在SoC使用；该采样点尚未输出token，
  不宣称完整中文正确性或10 token/s已通过。图仍是既有argmax诊断，release_acceptance=false。
- chat遥测增加1万/10万/50万拍启动点；只写遥测，不污染UART文本。
  根Make入口默认接入128PE/8PV、AXI256，参数可覆盖；对象路径编码总线/PE/PV配置，修复根
  Make启动路径与子make构建目录不一致的问题。远端展开核验128/8/256、16/4/128、8/4/64
  三组参数和对象目录一致，证据`chat_scaleup_make_validation.json`；这是构建展开检查，
  不冒充三组配置各自完成整机仿真。当前真实新SoC配置另有上述已启动的RTL二进制佐证。

- 随后复核发现旧扩容Matrix物理进程已退出，仅留下综合优化报告，未生成design.dcp、place或
  route结果，退出原因尚未确认，不能把它当作物理时序通过。11:59已用新冻结源码（含A和融合）
  另启`matrix_fused_1024_production_physical.log`，监督进程3953061；原报告全部保留。
  新任务将退出码单独写入`/tmp/npu_scaleup_20261024/matrix_fused_physical/exit_code.txt`，
  与8lane Complex修复版独立并行，完整保留原5ns/0.2ns/1ns IO约束。


## 2026-10-24：通用共享1024-MAC阵列与批量prefill Linear试验

- 修复扩容入口仅覆盖M=1/K=128私有group的问题。普通Direct在同一128PE bank中按M/K分配
  八个plane，新增同步BRAM操作数缓存、三层精确行内合并、BRAM部分和和有界取数控制；没有
  为prefill添加第二套MAC。W4A8/W8A8/W16A16均测试，C种子、INT32饱和、K尾部、非方阵、
  M>8的B复用及旧16PE配置均保持正确。特殊quant/部分和格式继续经原控制端复用同一bank。
- 远端128PE正常测试中，M=1/2/4/8/16、N=16、K=128的W4A8计算拍分别为2/4/8/16/32，
  最大活跃PE均128。整个任务（含装载/写回）分别130/125/131/159/239拍；这些数不是完整模型
  token周期。B请求均32个256-bit beat，即1024byte，与M无关。M=3/N=7/K=129等尾块正常。
- 128PE普通/反压、16PE普通/反压、完整group引擎普通/反压通过。128PE新增A首拍、B中段、
  C写回及C种子读四类错误注入，均返回status=4、排空读响应并能接受下一正常任务。完整SoC
  128PE/8PV/AXI256 lint通过；已有未连接的板级外设端口及第三方case警告仍存在，不能称零警告。
- 新增通用批量量化Linear规划器：按L1空间选择1..4row、双缓冲面板组，提供不重叠scratch和
  GADDR基址，宽projection用有界事件epoch复用有限ID。修复多行A8与双缓冲组合中的旧单行
  dependency名称。编译器TargetConfig现在对已覆盖的普通Direct报告128PE/1024 W4A8 MAC。
- 远端25项编译器测试通过，覆盖M尾块、实际assembler命令、256/896/4864几何、L1容量退让、
  静态DDR流量及事件ID上限。CModel原两行独立golden扩展为四行；49项完整回归通过，四行
  分组量化输出逐元素等于四次独立单行输出。完整RTL group回归也保留四行独立state/final验证。
- 四行片段的权重/profile DDR读取相对四次单行调用减少75%；运行时仍按row调用私有分组入口，
  尚未完成全模型layer-major prefill、causal/KV/position整合，不宣称端到端prefill加速或10 token/s。
  现有长对话仿真和旧OOC保持运行，新RTL的200MHz物理时序需独立冻结核验。
- 远端证据：`/tmp/npu_scaleup_20261024/generic_direct_{128,16}.{log,build.log}`、
  `generic_shared_group_128.{log,build.log}`、`generic_tile_final_lint.log`、
  `generic_prefill_checks.log`（首轮编译失败和CModel成功记录并存）、
  `generic_prefill_compiler.log`（修复后25项通过）、`generic_prefill_traffic.json`。
  小片段命令图为`prefill_linear_4x256x128.json`。设计合同见
  [VU13P共享PE阵列与Complex并行扩容](../VU13P共享PE阵列与Complex并行扩容.md)。

- 批量片段进一步暴露并修复两处既有ABI问题：多tile的region指针已偏移，最小长度应为最后一行
  起点加本tile有效列；原RTL/CModel却要求完整N列，导致后续tile被拒绝。四行output-scale
  长度检查还截掉了row-count高位。现在RTL、CModel和assembler统一长度合同，额外检查N=19、
  最后3列、四行独立stride、region少1byte拒绝及输出padding保持；相关补充测试已通过。
  本次合入同时收拢经审查的既有batch v4/profile预取依赖，不包含工作区的静态RMS或INT16
  argmax等其他实验修改。

- 为隔离其他工作区实验，冻结待提交源码树`0eef9a28b83a285ace1d07b1b6c22815d88521c8`在远端
  `/tmp/npu_generic_frozen_20261024/src`独立验证。补齐两个原有汇编器JSON fixture后，84项
  编译器/汇编器测试和48项干净CModel测试均通过；第一次仅因冻结归档漏带fixture而失败的
  `compiler.missing_fixture.log`保留。工作区额外第49项argmax实验没有混入这次提交。
- 四行编译片段例：K=896/N=896，权重/profile从1,720,320降到430,080byte，128条命令；
  K=4864/N=896从9,275,392降到2,318,848byte，使用两组各10tile的预取bank，L1末址1,038,016。
  这些是指令流逐项累计的流量，未包含全模型其他算子，不能据此得出完整prefill wall time。

- 冻结树最终RTL Direct普通/反压、group普通/反压、描述符末tile/越界测试均通过，监督输出
  `FROZEN_SHARED_ARRAY_PREFILL_PASS`。远端独立证据目录为`/tmp/npu_generic_frozen_20261024`。
- 通用Matrix物理核验已在远端启动：128PE、全精度模式、VU13P-2、5ns/0.2ns、父寄存上下文、
  原1ns IO预算，PID4057330，日志`.work/logs/matrix_generic_tiles_20261024/matrix_generic_1024_physical.log`。
  初次综合提示新tile控制器的未复位数据寄存器混在异步复位控制always_ff中（Synth 8-7137）；
  功能回归通过，但需进一步分离data/control寄存更新消除该警告，尚不宣称物理时序通过。


### 原生cmd128兼容补充与数据/控制寄存分离

- 新增`matrix-parallel-native-decode`回归，直接连接原生cmd128 frontend和宽tile准入。
  首轮暴露两个手写descriptor没有覆盖的差异：numeric_cfg饱和位，以及compact-A的0x60
  写入完整A tile跨度而非单K组跨度。现在仅接纳这两种合法旧表示，真实组步长仍由几何推导；
  全部1260组M/N/K、W4A8/W8A8/W16A16、compact/padded、C累加配置通过。K含1/65/128/129/4864，
  行含1/2/4/8/16及3/9，列含1/7/16。第一轮失败保存在`native_cmd128.first_contract_failure.log`。
- 实际Direct执行额外使用`+native_contract`，将饱和位及A完整跨度送入真实共享PE和RAM，正常
  和反压均通过；原手写入口正常/反压也通过，覆盖故障排空及恢复。测试扩展中一次误插入helper
  作用域导致编译失败，修正后重跑，失败日志`generic_direct_128.native_test_scope_error.log`保留。
- 将C种子/输出payload等未复位数据寄存器移至独立posedge块，保留原CE和数据延迟；状态和信用
  仍异步复位。分离后Direct普通/反压、完整group普通/反压输出检查均通过。此修改针对首轮
  Synth 8-7137；是否消除全部相关综合提示及200MHz setup/hold仍以新的物理核验报告为准。

- `eaa5f1e`的原生入口/数据寄存分离版已另启远端物理核验，冻结源码树
  `e5cfb91b7cf302b7ea3c12348cd0b333f73c19bd`，监督PID4064180。日志为
  `.work/logs/matrix_generic_tiles_20261024/matrix_generic_native_1024_physical.log`，
  仍用VU13P-2、200MHz、0.2ns不确定度、原1ns输出预算及父寄存上下文；首轮旧版OOC保留。
  汇总与持久化单元测试证据在同目录`validation.json`及`frozen_*.log`，不包含完整SoC批量prefill
  或10 token/s验收结论。

### 2026-10-24：共享 128 PE 接入完整 SoC 和有界多行 Linear

- SoC 顶层、仿真顶层、SoC Makefile 的默认配置统一为 128 PE / 8 路 PV，两个 AXI 默认
  256 bit。MQR4 小型 SoC 构建补传阵列/PV 参数，对象目录编码配置；固件路径改为参数，
  修复原测试平台仍引用已更名固件目录的问题。增加 `make -C soc sim-prefill-linear`。
- 新的连续 DDR 回归镜像由正式四行 planner 和汇编器生成，使用固定 W4 code/zp、per-token
  dynamic A8、逐行宽整数合并及一次最终舍入。CPU 不搬运张量、不计算浮点，只通过 PLIC/WFI
  等待程序完成并检查小型输出。额外原生 M4/N16/K128 Direct 检查与量化任务共用同一组 PE。
- 第一轮完整 SoC 实测暴露 scheduler 只准入 v2/v3，导致第一条 v4 ACCUM（id=8）报
  BAD_DESC。修复只允许 field48 的完整外部 v4；旧 inline/continue 仍只接受 v2/v3。
  新的 fetch/cache/admission/dispatch 回归在 2048-bit 和 1728-bit context 下均通过，
  包含 v4 首次取回与缓存命中、拒绝 v4 continue 和未知 v5，未放宽未知字段或区域检查。
- 另修复旧单行 smoke producer 的描述符计数：lowerer 已改用两个外部描述符和缓存模板，
  producer 却仍按 `2+2*tiles` 计数，造成导出时报错。修正后原 K256/N17 包重新导出，
  三项旧包测试及完整 SoC 回归通过；旧二进制包的格式和驱动窗口保持兼容。
- 远端冻结源码构建使用 RV64 GCC/picolibc、clang -O3、32 构建线程、2 仿真线程。
  CPU 模型、真实 DDR 时序、NPU burst fetch、DMA、Complex Dynamic-A8、Matrix 和 PLIC
  均参与执行。新编译器测试 10 项加旧包测试 3 项通过，四种行数的 CModel 输出及 scale
  均与独立 CPU golden 字节一致。SoC 的 1/2/3/4 行包均通过，另以不同方向和范围的行向量
  重新验证四行，避免比例相同行掩盖 A8 code/部分和缓存复用错误。

| 回归 | 结果 | 周期或流量 |
| --- | --- | --- |
| CModel 行数 1/2/3/4，含原生 M4 探针 | 输出、scale、整数 GEMM 精确一致 | 8,131 / 10,930 / 13,610 / 16,262 模型周期 |
| SoC 四行非共线输入，含原生 M4 探针 | 27 条指令全部完成 | 程序 9,710 拍；含启动/UART校验 47,176 拍 |
| SoC K256/N32 非共线输入单行与四行，去除探针 | 输出正确 | 3,735 与 9,060 拍；四行相对四次单行约 1.65 倍 |
| 四行权重及 profile | 每块 DDR 只读一次 | 4,480 byte，对比独立四行 17,920 byte，减少 75% |
| SoC N272 非共线四行、4-tile 双预取 bank | 输出与 scale 精确一致 | 65 条指令，38,580 拍，DMA/Matrix 重叠 833 拍 |

- 四行含探针的实际 AXI DDR 读取 13,120 byte 可以完整对账：输入和状态 4,352、权重和
  profile 4,480、探针 A/B 1,536、有效描述符 2,304、指令 burst 含尾填充 448；写出为
  544 byte（256-byte Linear、256-byte 原生 GEMM、16-byte scale 的 32-byte总线拍）。
  不把包的预留洞计为 DMA，也不把 CPU 读取 golden 的事务计入 NPU AXI 字节数。
- 独立构建目录 `/tmp/npu_soc_shared_prefill_20261024`；持久化证据目录
  `.work/logs/soc_shared_prefill_20261024/`，包括 `validation.json`、`noncollinear.log`、
  `frontend.log` 和首轮 `sim_v4_admission_failure.log`。早期缺少 picolibc sysroot 的编译
  失败也保留；修正 Makefile 的可选 sysroot 后重新构建。原有长对话任务保留运行。
- 本次接入验证的是完整 SoC 链路中的有界 Linear；尚未把 Q25FUL2 的整个 decoder 改成
  layer-major 多行 prefill，不能将 75% 的片段权重流量下降直接称为全模型加速。Matrix
  现有 PE 计数器会随 Direct 子任务清零，不能用末值宣称全会话 PE 利用率达到 95%。
  200MHz 新 Matrix OOC 仍在布局布线；综合后面积为 224,089 LUT / 1,557 DSP / 169 BRAM
  tile，综合后估算 WNS -4.144ns，尚未取得 post-route 时序通过结论。

### 2026-10-24 21:43：远端新 SoC chat 真实快速 prefill 运行

- 基于 `87b5e98` 及当前工作区已有 SoC/INT16 argmax 集成重新构建，源文件 404 份的
  内容 SHA、包 SHA 和二进制 SHA 保存在 manifest，已确认构建前后源文件内容一致。
  没有复用旧仿真二进制；原有后台仿真保持运行。32线程构建、2线程仿真，128PE/8PV、
  两侧 AXI256、200MHz 仿真时钟、DDR 时序模型，独立构建目录位于
  `/tmp/npu_soc_shared_chat_fast_20261024_2140`。
- 包为现有 Q25FUL2 UART 文本版本，启动检查确认 initial KV 全零、无固定前缀 KV 标记、
  位置从0开始、32K容量。完整 token 程序76,481条，非末尾 prefill 入口65,086条，跳过
  final-Norm/LM-head，并保留融合 RMSNorm/A8；仍是逐 token 的真实 prefill，不是尚未接入的
  整模型 layer-major 四行批处理。输入“你好”的完整 ChatML 共30 token，最大生成128 token。
- 21:42:56开始仿真，监督PID4098602、仿真PID4100001。启动确认时已推进500,000拍，
  accepted942、matrix_done501、complex_done206，没有任务失败/超时标志。尚未输出回答 token，
  不宣称语义通过或推理速度达标。当前包末端仍为 argmax 诊断路径，不作为官方 sampling 验收。
- UART 对话日志 `.work/logs/soc_shared_fast_prefill_20261024_2140.stdout`；性能/周期日志
  同名前缀 `.sim.log`；源与包合同为 `.manifest.json`；构建为 `.build.log`，进程生命周期为
  `.launch.log`，退出时自动写 `.exit`。上述文件均位于远端主项目，未传输模型或构建产物。

### 2026-10-25：分组定点缩放四路流水与 PE 逐拍遥测

- 真实 ChatML prefill 的约 4.5 亿拍累计观测：Matrix busy 约69.7%、Complex busy约12.3%、
  DMA busy约45.7%，Matrix/Complex重叠约3.9%。这些 busy 含控制/等待且彼此重叠，不是
  PE利用率。256-bit实际AXI/DDR有效读拍约23.8%，约1.52GB/s（200MHz单方向原始6.4GB/s）。
  旧MIF计数观察不到native DMA，不能据其idle接近100%判断DDR未工作。L1显式仲裁等待很少，
  暂无证据支持先增加bank或容量。原全会话PE计数仅在外层任务完成时采样会漏记/重复内部Direct，
  改为逐拍物理执行事件，并标记`matrix_perf_contract=2`；旧日志不据此宣称95%利用率。
- 新增`npu_matrix_group_requant_parallel_accum`：四路列交错，共用已有单路II=1核心；lane0
  继续复用REDUCE/FINAL乘法器，仅增三个ACCUM乘法器，不复制最终舍入通路。所有路完成输入
  发射后才允许profile复用；全部返回排空后结束。四路按固定列归属写回，tile shift取同拍最大值。
  W4码、zero point、Q31/24有效位、宽累加、最终一次RNE及错误合同不变，未增加FP32缩放。
- 远端独立公式/旧单路对照通过126组，覆盖1..16列、38个group、符号/仿射校正、背压、四路
  各自的非法shift/乘数与错误后恢复。满16列无背压25→13拍，带背压29→14拍；整套1597拍
  对比单路2960拍。真实Matrix正常/背压回归、K256/896/4864长group精确输出均通过。
- 同一DDR时序SoC包、同一128PE/8PV/AXI256配置：单行K256/N32 3735→3710拍，四行
  9060→8965拍；含native M4探针的非共线四行9710→9615拍；N272/四行/四tilebank
  38580→37790拍（约2.05%），输出及每行scale逐字节相同。局部缩放近减半并未带来整图近减半，
  后续要继续压低profile/控制尾部并推进数据预取/算子重叠。不能将片段成绩作为全模型token/s。
- 所有构建/仿真位于远端`/tmp/npu_parallel_supply_20261025`，32线程编译、2线程仿真。
  已有完整对话仿真保持运行；本轮未重启旧会话。分析工具
  `soc/tools/analyze_npu_pipeline_utilization.py`区分引擎busy、重叠、DDR有效拍与PE合同，
  四项远端单测通过。证据索引为`.work/logs/parallel_supply_20261025/`；post-route面积/时序
  尚未对本改动验收，未宣称200MHz物理时序通过。

### 2026-10-25：tile最大值流水与有限任务窗口中的Matrix/Complex穿插

- 新增`npu_matrix_group_requant_tile_max_pipeline`，将逐列abs/公共指数对齐/max更新改为
  II=1；FSM仅启动、等待、处理完成。16列48→19拍，37项独立128-bit公式对照覆盖尾列、
  零、INT64_MIN、各列非法shift、溢出和错误后恢复，全部通过；真实Matrix正常/背压以及
  K256/896/4864的精确group/RNE回归均通过。控制器保持1000行非注释代码以内。
- 同一DDR时序SoC片段的累计优化效果：单行3735→3655拍；四行9060→8740拍；含native
  M4探针的非共线四行9710→9390拍；N272/四行/四tilebank38580→35885拍，下降6.99%。
  输出及每行scale仍逐字节相同。旧单路、四路及四路+扫描流水的完整对照保存于
  `docs/logs/data/npu_parallel_supply_20261025.json`。L1没有扩容，PE数没有变化。
- 进一步查明有限任务窗口的调度风险：将19个gate requant及19个SiLU全部放在首个UP Matrix
  之前，会使8项任务窗口长时间看不到Matrix。编译器改为每两个UP ACCUM tile穿插一对独立
  gate/SiLU；保持原UP DMA/Matrix顺序、gate生产者依赖与SwiGLU双输入join。新任务窗口回归
  与完整24层图/事件/内存隔离回归共36项远端通过；另将实际暂存提交的编译器源码独立导出，
  27项远端回归通过，确认没有依赖未提交的其他编译器改动。未改变量化数值或增加CPU计算。
  尚未据此重新导出并验收完整模型，不把该项宣称为已测得全会话加速。
- 新的真实prefill硬件对照在远端后台启动，监督PID72523，目录
  `/tmp/npu_parallel_chat_20261025`；200MHz、DDR时序、128PE/8PV、AXI256、2线程仿真、
  32线程编译。启动检查确认全零KV、32K容量、无固定前缀缓存，构建前后源SHA一致；
  100000拍时accepted113、Matrix完成61、Complex完成5，`matrix_perf_contract=2`，
  没有任务错误。仍使用原基线包以隔离RTL影响，包末端是argmax诊断，不是sampling质量验收。
  原会话保留运行；新UART为`.work/logs/soc_parallel_supply_20261025.stdout`，周期数据为
  同名前缀`.sim.log`，合同及SHA为`.manifest.json`。完整答案、token/s尚未产生。
- 两个新增小数据通路的VU13P/5ns/0.2ns不确定度/1ns输入输出预算OOC在远端执行，报告
  `/tmp/npu_parallel_supply_20261025/ooc/`。不以局部功能通过代替全Matrix或SoC的post-route时序。

### 2026-10-25：提交闭包回归与四路缩放局部物理检查

- 将实际Git提交的RTL独立导出到远端`staged_src`，运行128PE真实Matrix、四路126组对照、
  tile扫描37项对照均通过；增加L1背压及最后一列响应故障测试也通过。编译器提交闭包27项
  回归通过。当前工作区其他未提交内容没有被整份混入本次提交。
- 四路ACCUM模块独立post-route：XCVU13P、5ns、0.2ns不确定度及1ns输入输出预算下，
  setup WNS **+1.177ns**、hold WHS **+0.009ns**、TNS/THS为0；4,118 LUT、3,591 FF、
  20 DSP、192 LUT作小型8项标签FIFO，未引入大型LUTRAM。面积是模块总量，不是相对原单路
  的增量；lane0外接共享乘法器，不能将该局部结果视作完整group控制器或全Matrix验收。
  tile扫描模块的第二个独立OOC仍在执行，完整SoC时序也未据此宣称通过。
- 补齐原Matrix OOC显式源文件列表，新增可复用入口
  `soc/vivado/run_group_requant_pipeline_ooc.tcl`，记录工具、器件、约束与源码SHA；没有降低
  目标频率或设置功能false path。真实报告在远端`/tmp/npu_parallel_supply_20261025/ooc/`，
  小报告同步到本地`.work/logs/parallel_supply_20261025/ooc/`。

### 2026-10-25：Matrix 操作数信用同拍回收与真实 PE 窗口统计

- 修复通用 tile buffer 和 private W4 group buffer 的两项信用晚回收问题：消费已注册
  FIFO 输出的同一拍可接受下一项同步 RAM 读。容量、PE、RAM bank/端口均不变；保留 clear、
  context loaded 和装载冲突检查。16 个连续包的输出跨度 **23→16 拍**、内部空泡 **7→0**；
  两种 buffer 均逐项验证 A 字节、W4 半字节、tag、first/last 和掩码，背压、clear 后重用通过。
- PE 计数升级为 contract 3：从 parallel 首包可见到末包执行之间的 FIFO 空泡也计入窗口，
  首包尚未被接受时的背压同样计入。
  新增仿真专用的模式分类，分清 private group、tile、legacy 及精度；分析工具同时输出空间、
  窗口和全时间占用。contract 2 的窗口分母不完整，不能拿旧百分比与新合同直接比较。
- 以下前后对照**均使用 contract 3、128 个物理 PE、相同数据和输出核对**，仅切换信用逻辑：

  | 用例 | 总周期（前→后） | 窗口 PE 利用率（前→后） |
  | --- | ---: | ---: |
  | W4A8 M8/N16/K128 | 159→152 | 66.67%→94.12% |
  | W4A8 M16/N16/K128 | 239→225 | 66.67%→94.12% |
  | W8A8 长 K1024 | 3209→2985 | 66.67%→94.12% |
  | INT16 单 tile | 120→118 | 60.00%→75.00% |

  27 个 Direct 用例均核对输出成功，其中 15 项总周期降低；长 K 总周期下降 **6.98%**。
  不能将这个局部结果外推为完整 Qwen 对话加速约 7%。private W4 的 K128 group 仅发两包，
  当前组间加载、profile 和缩放开销仍在；这类短流不因长流 II 改善而自动缩短总周期。
- 真实完整 ChatML“你好”、全零初始 KV、DDR 时序、32K 容量的固定窗口诊断在远端执行。
  前 2,000,000 拍中：窗口 67,015 拍，物理执行 40,068 拍，活跃槽 3,530,240；窗口利用率
  **41.15%**，全时间槽利用率 **1.379%**。private W4 的 25,788 个执行拍空间占用为100%；
  legacy INT16 的 14,272 个执行拍仅16/128 PE活动。该诊断在3M拍按预设上限终止，未完成
  30-token prefill，不是完整答案或语义验收。原长会话保持运行，没有替换或终止。
- 另外定位到原生 command ID 在宽阵列严格 descriptor 比较中未被接受。试验性放宽后，
  同一 M1/N16/K64 INT16 QK 任务由64个16-PE执行拍变成8个128-PE执行拍，但总周期
  **83→309**；带既有部分和的同形状任务 **100→349**。通用 fast L1 加载/分块/输出组织
  抵消了阵列加速，故该入口放宽实验判负、代码已撤回；不为提高空间利用率牺牲真实速度。
  记录保留兼容性问题，后续先优化宽入口供数再统一，不把按command ID分流视作合理设计。
- 实际暂存的提交源码独立导出后，在远端重跑两种 buffer、128PE Direct、L1 背压及真实
  GROUP_REQUANT ACCUM/REDUCE/FINAL、饱和计数、range/profile错误和故障恢复，全部通过；
  SoC 遥测宏在完整提交源码上 lint 通过。利用率分析工具六项远端单测通过。
  所有编译、仿真和 Vivado 均在远端进行，仿真2线程、构建32任务。
- 证据为`docs/logs/data/npu_pe_supply_20261025.json`；原始报告在远端
  `/tmp/npu_pe_credit_20261025/`，计数诊断在`/tmp/npu_pe_supply_20261025/`。
  设计说明独立放入`docs/Matrix_PE利用率与操作数供给设计.md`。新增可复用的双buffer OOC入口，
  200MHz、0.2ns不确定度、1ns输入输出预算；局部物理结果另行记录，不冒充全Matrix/SoC通过。

### 2026-10-25：PE seed 寄存边界、可达上下文与 Complex 返回路径

- 通用流式 PE 将公开结果不可见的 64-bit dot + 独立 48-bit seed，等价折叠为
  `seed+dot mod 2^48` 的 48-bit 状态；不新增舍入、饱和或模型精度回退。plane 0 保留
  16 个 legacy context，其余 7 个 plane 仅使用可达的 4 个 parallel context，仍保留
  128 个物理 PE / 1024 W4A8 MAC/拍。seed 控制和载荷增加寄存边界，连续 seed 不互阻，
  同 context/列立即读回走在途旁路；clear 取消在途 seed，运算与模式切换仍须排空。
- PE 活动计数改为平衡树；结果捕获 FIFO 显式映射同步 BRAM，容量/协议保持不变。
  Complex FMA pair 的两项响应 FIFO 改成固定寄存头，去除循环头选择位至 PV RAM 的长路径；
  深度、ready 截断及 II=1 返回合同保持不变。
- 远端冻结源码回归通过：bank 连续 masked seed、立即读回、clear、16-context、48 组
  split-K/反压/掩码；Direct 27 项；GROUP_REQUANT ACCUM/REDUCE/FINAL、数值错误及故障恢复；
  Direct `+panel_gaps`、group `+l1_stalls`；Complex 全指令及 `+l1_stalls` 均通过。
  证据根为 `/tmp/npu_timing_final_20261025/`，`test_supervisor.log` 与
  `complex_test_supervisor.log` 分别含最终 PASS。CPU/CModel 的公开数值合同未改变，
  本次不宣称其周期模型等于 RTL。
- 4-context PE 同约束布局布线 OOC：VU13P-2、5 ns、0.2 ns uncertainty、1 ns 输入输出，
  setup **+0.282 ns**、hold **+0.059 ns**，TNS/THS 均 0；面积结果另见面积日志。
  16-context 对照和完整 Matrix/Complex 物理核验继续运行，不能以叶级 PASS 代替全核通过。
  Matrix 入口新增可复用的父寄存核验壳及可选 `impl`；保持原有六参数综合用法，
  不修改生产 SoC、不放宽周期、不添加功能路径 false path。
- 上一轮操作数 buffer 的物理报告已完成：tile setup/hold **+0.428/+0.012 ns**，
  group **+1.167/+0.032 ns**，TNS/THS 为 0；均使用同一 200 MHz 约束。
- 新版 SoC 两路已在远端后台独立启动：真实完整 ChatML、全零 KV、32K 容量、DDR 时序、
  AXI256、128PE/8PV、200 MHz，仿真 2 线程，构建 32 任务。包保持旧的已验证调度，
  隔离上述 RTL 改动；未接入全模型 layer-major prefill，仍为导出 argmax 诊断，
  不冒充官方 sampling 的长会话语义验收。只同步源码，小日志按需回传。
  日志根为远端 `/media/proj_tmp/Transformer_NPU/.work/logs/timing_chat_20261025/`：
  `soc_timing_nihao_20261025.stdout` 与 `soc_timing_three_turn_20261025.stdout` 只展示 UART 对话；
  `.sim.log` 为计数，`.manifest.json` 保存参数及源码/包/二进制哈希。两路已接受任务并推进计数。
  五个旧仿真仍推进，未终止或替换。

### 2026-10-25：L1 读信用前瞻与通用 tile/group 供给

- 将通用 tile loader 与 private W4 group feeder 的八项 L1 读信用改为响应接受当拍回收。
  pending 仍按 `issue-receive` 更新；请求反压、地址保持、错误响应时排空已经接受的请求
  均保留。不增加 bank、读端口、FIFO 深度或物理 PE，不更改任何指令/量化数值合同。
- 新增 `make -C rtl/engines matrix-parallel-group-feeder` 复核入口，用真实16-bank、2MiB
  L1及128PE阵列核对每列独立公式、A求和、尾列、两拍满阵列连续计算、DONE保持及故障恢复。
  反压相位改为任务相对周期，确保前一个任务变快不会改变下一任务的外部刺激。
  远端同源码 A/B、14项联测均通过：无停顿任务 **59→55拍，下降6.78%**，传输均为
  36个256-bit响应；队列满时同拍回收28次，最大在途仍为8。
- 相同请求/响应反压序列下，正常任务均为 **83→83拍**，不宣称外部停顿受限时也获得6.78%
  加速。响应0/9/35注入错误后均排空，正确报告地址，并能执行下一任务。
  遇到错误当拍可能多接受一个合法的在途请求，其响应纳入排空，不提前发布完成。
- 完整Direct的27项形状/精度/连续任务、`+panel_gaps`、GROUP_REQUANT各版本/饱和/数值
  错误/恢复及 `+l1_stalls` 均通过。Direct独立测试的低延迟memory模型未填满8项信用，
  此处27项总周期保持不变；不把真实L1联测的局部改善外推为整个模型下降6.78%。
  对照在远端 `/tmp/npu_throughput_20261025/`；最终脚本含
  `GROUP_FEEDER_CREDIT_COMPARE_PASS` 与 `L1_CREDIT_DIRECT_GROUP_COMPARE_PASS`。
  机器证据见 `data/npu_l1_read_credit_20261025.json`。
- 两组PE的200MHz物理对照现均完成：4-context setup/hold **+0.282/+0.059ns**，
  16-context **+0.125/+0.086ns**，TNS/THS均0；详细资源只放面积日志。完整 Matrix/Complex
  仍运行，新增信用源码另起完整Matrix OOC，保持原200MHz/.2ns/1ns约束，不以旧源码报告
  替代新源码时序通过。
- 最新信用版 SoC 在远端单独构建，源码冻结、构建O3/32任务、运行2线程；完成后自动启动
  同一真实ChatML“你好”对照。原先两路`SOC_TIMING`及五个历史仿真保持运行。
  其独立日志根仍为 `/media/proj_tmp/Transformer_NPU/.work/logs/timing_chat_20261025/`，
  新日志名 `soc_supply_credit_nihao_20261025.stdout`；该文件仅在构建完成、前端启动后创建。
  构建及启动状态见`soc_supply_credit_build_supervisor.log`、`supply_credit_supervisor.log`。

### 2026-10-25：面向10 token/s的实测约束

旧的1024-MAC/8PV fused“你好”已完整输出14个可见token及EOS。200MHz下，UART可见文本
端到端为1,172,924,379周期，即5.864622s、2.387196 token/s（含真实prefill）；持续解码为
6.486359 token/s。平均约30.83M周期/token，10 token/s要求20M周期/token，需再削减约35.1%。
这不是最新信用版的已测吞吐，新版本仍在真实prefill阶段。

对同一次旧运行的精确采样区间1,000M→1,030M周期：DMA/Matrix/Complex驻留为45.87%/
72.50%/10.81%；Matrix-Complex重叠3.22%，Complex独占7.59%；DDR读beat占用27.16%，
256bit总线分配带宽约1.738GB/s，上限6.4GB/s。这是30M周期采样，不等于单token边界。
即便理想隐藏该区间全部Complex独占，也只能缩短约7.6%，不足以弥补35.1%的缺口。
主要迭代对象是Matrix的输入供给、profile、分组缩放/宽累加和最终输出服务，而非继续盲目增加PE。
Group ACCUM/REDUCE/FINAL为44.64%/2.55%/8.76%，profile与ACCUM epilogue为8.61%/20.08%；
这些是嵌套统计，不能相加成为总时间。证据为远端同日志目录`old_decode_balance.json`。

当前新SoC仍顺序执行各prefill token，未接入完整layer-major批处理。多行Linear片段已有接口
不等于整个模型能批量prefill；后者必须同时保留逐行A8/输出scale、因果注意力、RoPE位置和KV
提交顺序。优先复用B并按有界调度窗口暴露独立Complex链，再以真实UART文本端点核验10token/s。

### 2026-10-26：通用 L1 转置读写流水

16×64 INT16 转置在真实 16-bank L1 上从 4230 降至 441 周期，读写均 256 beat，217 拍同时
读写；64×128 从 33350 降至 2905。尾块/未对齐回退、完整边界、读写错误与恢复、固定背压、
DMA/分段/转换回归通过。复用现有 DMA 写口、公开指令不变，不增加大 LUT RAM。
细节与完整实验边界见 [DMA L1 转置流水验证](DMA_L1转置流水验证_20261026.md)，设计见
[DMA L1 转置流水设计](../DMA_L1转置流水设计.md)。新 SoC 短程采样已在远端另行启动，
旧 OOC/完整对话仿真保持运行；局部提速不替代完整对话和 10 token/s 验收。

### 2026-10-26：RMS_A8 输入选择与乘法分级

上一版 Complex 核内布线 setup 改善至 −0.183 ns，瓶颈转到高扇出 L1 响应到 RMS_A8 DSP。
新增 source/gamma 操作数弹性级并同步 tag、行缓存握手和排空条件，II=1、数值合同不变；
完整 Complex 回归通过，普通行仅增加约两拍固定延迟。200 MHz 的 Matrix/Complex OOC
已迁至远端无 `/tmp` 用户配额限制的 `/home/yusen/opt/npu_ooc_20261026/` 重跑，尚不宣称
新版时序通过。详细路径、周期及配额问题见 [流水边界日志](Matrix与Complex流水边界验证_20261026.md)。

### 2026-10-26：扩展分组缩放 lane 的实测筛选

列交错 ACCUM 子模块改为可配置 1/2/4/8/16 lane，正式 package 仍保持四路。4/8/16 路均通过
126 组逐列公式及 scalar 对照；真实128-PE任务四→八路仅 229→227、904→896 周期，REDUCE/
FINAL 不变，暂不足以支持正式配置翻倍。实验八路只存在独立远端工作目录，不混入当前成本表。
修正了测试框架提前改写尚未排空的 scalar reference 输入的问题。详见
[分组缩放并行度实验](分组缩放并行度实验_20261026.md)。
