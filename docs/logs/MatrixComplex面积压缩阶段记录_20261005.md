# Matrix/Complex 面积压缩阶段记录（2026-10-05）

## 目标与当前结论

本轮以 XC7A200T `xc7a200tfbg484-3` 的 Vivado 2024.2 OOC 综合为依据，目标是 Matrix+Complex 不超过 80,000 LUT，同时保持当前 Qwen 指令路径可用。结果显示，当前 Matrix/Vector 与 Complex 合计仍明显高于目标；本轮落实的是一项面向 LLM SoC 配置的低风险裁剪，不能据此宣称 80k 目标已经达到，也不能宣称 FPGA 时序已经通过。

## 同源综合结果

远端综合脚本与源文件 SHA-256 已逐项核对，Matrix/Vector、Complex 的 OOC 结果均来自当前工作区 RTL。时钟约束为 8.333 ns（120 MHz），另设 0.235 ns uncertainty。

| 配置 | Slice LUT | FF | BRAM Tile | DSP | WNS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matrix/Vector，通用 Scalar GEMM fallback 开启 | 73,917 | 52,753 | 61.5 | 129 | −0.515 ns |
| Matrix/Vector，Scalar GEMM fallback 关闭 | 69,455 | 48,836 | 57.5 | 121 | −0.515 ns |
| Complex | 65,066 | 41,677 | 12 | 100 | −0.813 ns |

关闭 Scalar fallback 减少 4,462 LUT（相对开启配置约 6.0%），并未改变 OOC 最差路径；这项收益足以支持把该路径从面向 Qwen 的 SoC 默认构建中裁掉，但不能修复当前负 WNS。

## 面积分布与可优化空间

Matrix/Vector 的主要面积块为：Direct Array Engine 48,751 LUT，其中 controller 19,884、requant pipeline 12,190、datapath 28,860；阵列 22,658 LUT，四个 PE 各约 4.6–4.8k LUT。MQR4 controller 为 14,521 LUT，独立 Vector controller 为 2,054 LUT。父级层级已经包含子级面积，表中这些数字不能直接相加。

Complex 为 65,066 LUT。最大层级包括 Complex controller 17,157、Online Softmax/PV 7,736、Dynamic A8 4,449、RMS/A8 3,910 LUT。Complex controller 的 RTL 状态和配置逻辑仍是主要压缩方向；单纯收窄 PE 或删除计算 opcode 会损伤当前算子覆盖，必须先有指令流和端到端语义证据。

因此 Matrix+Complex 当前基线合计为 138,983 LUT；关闭 Scalar fallback 后为 134,521 LUT，距 80,000 LUT 仍差 54,521 LUT。此差距不能通过本轮 4,462 LUT 的裁剪解决，后续需要更大幅度的 datapath/控制复用，且需要以性能 A/B 证明代价可接受。

## 已实施裁剪及指令覆盖依据

SoC 集成顶层 `NPU_MATRIX_SCALAR_ENABLE` 默认值从 1 改为 0。底层参数仍可显式设为 1，恢复通用 Scalar GEMM fallback；其它集成若需要常规 GEMM/BMM 回退，也可以覆盖该参数。关闭时遇到既非 MQR4、也不满足 Direct Array 入口条件的 Matrix 指令会被拒绝，因此该构建应与面向 Direct Array/MQR4 的 LLM 编译输出配套使用。

用于核对的现存 Qwen2.5 结构包中，cmd128 Matrix 编码包含 Direct GEMM 和 MQR4/MQR4_CONTINUE/MQR4_INLINE；没有基础 GEMM/BMM/GEMM_ACCUM/GEMM_ZERO 的 opcode 字段。该包 manifest 标为 `structural_compile_only`，所以 opcode 统计只能证明结构包没有依赖 Scalar opcode，不能替代当前权重包的 SoC 端到端推理验收。若将此默认用于新导出的包，必须先检查包内 Matrix opcode 覆盖；通用模型回归需要显式打开参数。

## 调度窗口与性能约束

历史同周期 SoC profile 中，Matrix 发射窗口内 PE slot 利用率约 100%，Matrix/Complex 重叠多在总周期的 1.3–1.7%；三 PE 的粗估需要约 4.5–4.8% 的有效重叠才能掩蔽峰值吞吐下降。近期的预取窗口与 epilogue 重排实验没有建立可复现的完整 token 周期收益，故本轮没有再削减物理 PE，也不把 task admission 顺序变化当作性能改善。

继续寻求跨引擎窗口时，应优先检查 gate/up 等独立投影与可提前执行的 Complex SiLU/量化片段是否真正进入同一硬件 Task Table 窗口，再用同一模型包比较 Matrix/Complex 同周期计数、L1/DDR 等待、PE slots、完整 token 周期及输出语义。若实测 overlap 未覆盖削减 PE 引入的额外计算时间，则保留 PE 数量。

## 验证与限制

- 当前 Direct Array 回归通过，覆盖 W4A8、紧凑量化、多个 K 尺寸及阵列 PE 发射计数。
- MQR4 execution 回归通过，覆盖 v3/v4、dense shift 与 legacy readback。
- Complex engine 回归通过。
- 远端 SoC Verilator `lint-integration` 通过；日志仍报告既有 CPU/互连宽度类 warning，以及 PE 的 `product_q/product_signed_q` 未驱动 warning（对应非活动的产品流水分支），本轮参数修改没有增加新 warning。
- 远端编译器调度单测 `test_ready_prefetch_precedes_blocked_output_store` 和 `test_ready_future_prefetch_precedes_unrelated_compute` 通过；这验证 admission 顺序，不是完整模型的 overlap/周期 A/B。
- Scalar fallback 开/关的 Matrix/Vector OOC 均完成；BRAM 映射正常，没有看到 LUTRAM。
- 当前 W4A8 专用 PE 参数的 OOC A/B 显示 Matrix/Vector 由 64,952 降至 63,045 LUT，PE 数和吞吐保持；120 MHz WNS 由 −0.515 改善至 −0.176 ns，但仍未通过 120 MHz。相同 checkpoint 在 100 MHz 重定时均为正 WNS（+1.152 / +1.491 ns）。独立重跑当前 Complex 为 62,533 LUT；Matrix/Vector+Complex 合计 125,578 LUT，距离 80,000 上限仍差 45,578 LUT。Complex 120 MHz setup/hold 均未通过（WNS −1.012 ns、WHS −0.076 ns）；100 MHz setup 为 +0.655 ns，但仍有 328 个 hold 失败端点（WHS −0.076 ns）。
- WNS 分别为 −0.515 ns 与 −0.813 ns，120 MHz 尚未满足时序；不能称为可部署综合通过。
- SoC 顶层默认参数裁剪后，仍需重跑 SoC elaboration 与当前真实 Qwen 包对话测试；本轮没有做完整 SoC token 性能验收。

## 2026-10-05 后续：面积基线和窗口重叠门禁

Complex RoPE stream 的 4×168-bit 输出 FIFO 改用显式寄存器项后，Complex OOC 净减少 50 LUT、LUTRAM 减少 112，增加 646 FF；120 MHz WHS 从 −0.076 改善到 −0.064 ns、失败端点减少 34，但 setup WNS 仍为 −1.012 ns，不能算作 FPGA 时序通过。组合最新 W4A8 专用 Matrix/Vector OOC 后，Matrix+Complex 为 125,528 LUT，离 80,000 上限仍差 45,528 LUT；本项是很小的稳妥改善，不能掩盖主要面积缺口。

窗口调度先受同源完整前缀 A/B 结果约束：epilogue 双 bank 将 Matrix/Complex overlap 增加 15,072 cycles，却令每个 position 周期上升 0.321%、DMA/compute overlap 下降 0.855%，因此不保留；当前可测 Matrix/Complex overlap 约占总周期 1.2%，Matrix 活跃计算窗口 PE issue 利用率为 100%。这些数据不支持直接砍 Matrix PE 来换面积，也不支持仅为提高重叠百分比接受更慢的 token。下一轮面积应集中到 MQR1 requant、MQR4 控制/地址通路与 Complex controller/Softmax 控制；要做 PE 或 Complex SIMD 缩减，先用真实 token 的周期增量判定能否被 DMA 空窗覆盖，再决定面积交换。

### 面积压缩量级审查

按当前远端 OOC hierarchy，达到 80,000 LUT 的工程拆分至少要求 Matrix/Vector 进入约 44,000 LUT、Complex 进入约 36,000 LUT；这是从总额度倒推的阶段目标，尚未包含 SoC CPU、AXI 和外设的 LUT 预算：

| 分区 | 当前 LUT | 阶段目标 | 需压缩 |
| --- | ---: | ---: | ---: |
| Matrix/Vector W4A8 profile | 63,045 | 44,000 | 19,045 |
| Complex | 62,483 | 36,000 | 26,483 |
| 合计 | 125,528 | 80,000 | 45,528 |

Matrix 当前大块为 Direct Array 48,674 LUT（内含 MQR1 12,190、Direct controller 本体 8,068 与 datapath 28,404）和 MQR4 controller 14,323 LUT。Complex 当前大块为 controller 17,251 LUT、四条 FMA pipeline 合计约 12,516 LUT、dynamic A8 4,608、RMS A8 3,982、quant 3,492 LUT。因而单独删除小型 FIFO/辅助 opcode 只能带来几百 LUT，无法达到分区目标；下一轮应以 MQR1/MQR4 控制通路和 Complex 控制/算子共享为主要结构候选，同时做真实 token 延迟 A/B。若功能与吞吐门禁不允许相应裁剪，则需要重新审视 80k cap 与完整功能集之间的可实现性，不能把局部 OOC 减少当作达标。

OOC 报告和 DCP 位于远端：
`.work/matrix_complex_current_20261005/{mv_scalar1,mv_scalar0,complex}/`。

## SoC 专用 Vector 引擎裁剪候选

层级报告显示独立 `npu_vector_engine` 占 3,005 LUT；Qwen2.5 结构命令包没有 Vector engine opcode 字段（cmd128 字段 16–25），其矩阵运算使用 Direct GEMM/MQR4，RMSNorm、Softmax、RoPE 等映射在 Complex。为避免把这 3k LUT 的通用 Vector 控制器和 ALU 固定带入 LLM SoC，新增 `VECTOR_ENABLE` 参数：通用 `npu_single_core_top` 与 `npu_matrix_vector_engine` 默认仍为 1，SoC LLM profile 默认设为 0；禁用时不发起 Vector L1/PE 请求，并把误发的 Vector task 以 `NPU_STATUS_ILLEGAL_OPCODE` 完成，不会无响应挂起。需要通用 Vector 指令的 SoC 可覆盖 `NPU_VECTOR_ENABLE=1`。

同一 Matrix/Vector OOC 中同时关闭 Scalar 和 Vector 得到 **64,952 LUT**，相对两者均启用的 73,917 LUT 减少 **8,965 LUT（12.1%）**，相对仅关闭 Scalar 的 69,455 LUT 再减少 **4,503 LUT**。BRAM Tile 为 57.5，DSP 为 121；层级报告未见 LUTRAM。WNS 仍为 **−0.515 ns**，故 120 MHz 时序没有变好，也没有通过。加上当前 Complex OOC 65,066 LUT，合计为 **130,018 LUT**，仍比 80,000 目标高 **50,018 LUT**。

远端 SoC `lint-integration` 通过，通用 Vector engine Verilator 回归 `tb_npu_vector_engine PASS pe_requests=47`，Scalar/Vector 双关闭 Matrix/Vector OOC 综合完成。结构包的 opcode census 是工作负载覆盖证据而非数值对话验收；本轮没有跑 SoC Qwen 完整聊天，也没有测到 Vector-disabled error response 的运行时握手波形。下一步应继续压缩高占比 Matrix Direct controller/MQR1 requant 与 Complex controller/Softmax 通路，再以真实 Qwen 包检查功能与时序。

## Online Softmax FMA 共享候选

`npu_complex_engine` 已经有四条 FMA 流水及结果 FIFO；Online Softmax/PV 子模块原先又实例化四条本地 FMA。现将四个向量 lane 统一接入引擎内流水，保留四 lane 并行度和逐组同步返回。只外接 lane 2/3 的首个候选因 lane 0/1 本地返回、lane 2/3 经全局 FIFO 返回而不同拍，集成检查发现 PV 结果为零；该配置已弃用。全 lane 外接版本通过远端 `tb_npu_complex_engine`，覆盖 Online Softmax INIT/FINAL 数值与完成状态。

XC7A200T Complex OOC 对照：Slice LUT 从 **65,066** 降到 **62,533**（−2,533，−3.9%），FF 从 41,677 降到 39,202（−2,475）；四路计算通道保持，未削减 lane 数。当前 Matrix/Vector Scalar 与 standalone Vector 关闭配置为 64,952 LUT，因此合计 **127,485 LUT**，仍比 80,000 上限高 47,485。候选 Complex 的 OOC WNS 为 **−1.012 ns**，基线为 −0.813 ns；setup 仍未通过，且 WNS 恶化 0.199 ns。两版最差路径都经过 Online Softmax 的响应数据/状态更新，数据路径约 8.7–8.9 ns，且大部分延迟来自未布局估算的 routing。该候选记录为正向面积、时序待修复，不代表可部署验收；需在修复关键路径并完成 SoC 综合后才能作为 FPGA 发布版本。

窗口重叠仍按实测门禁筛选。当前 Q25FUL2 profile 中 Matrix/Complex overlap 约占总周期 1.2%，PE issue 窗口利用率为 100%。此前 epilogue 双 bank 方案虽然让 Matrix/Complex overlap 增长约 10%（绝对增加 15,072 周期），却令每个 position 周期增加 0.321%，DMA/计算 overlap 减少 0.855%，故不保留该性能候选。此次 FMA 共享保持 Softmax 四 lane 吞吐结构，但没有单独取得完整 token 周期 A/B 数据；不会据此宣称 token/s 上升。
