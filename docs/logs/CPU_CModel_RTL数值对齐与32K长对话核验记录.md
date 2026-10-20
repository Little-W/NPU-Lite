# CPU/CModel/RTL 数值对齐与 32K 上限长对话核验

## 2026-10-21：范围、模型与反例

本轮在 `ssh ua437-tcp-relay` 编译和执行，未在本机运行模型仿真。源码采用压缩同步；复用远端已有权重，没有重新传输模型。CPU 与 CModel 使用相同模型包、完整 ChatML、真实 prefill、持久 KV、官方 sampling 参数及 seed=42。测试容量是 32768；没有预置 KV，也没有强制生成 token。

起始默认包为 v25，SHA-256 为 `8bb7900988d21a1d2f06850a274ed86812c5a53fe6fa5aaaf67c630277ea4ae2`。远端当时缺失 v26 成品，但保留了原校正参数。恢复 LM Head scale 校正后，得到与历史 v26 **完全相同**的 SHA-256：

```text
qwen25_mqr4_v26_nihao_scale_correction_reexport.npu
2b9b249fb155ac072581f8a3a482517448d2c50013484d4ca1448ac3dc29cc84
```

附加编译期 FP32 RoPE 表后，正式验证包为：

```text
/media/proj_tmp/Transformer_NPU/.work/qwen2_5_0_5b_int4/qwen25_v26_hardware_float_32k.npu
785777b41cb537b397d2c331e2bee86d4f83aa1208a305be6f7fb421e694f760
```

它保持原有全部权重、W4 code、zero point 和 scale 的数据字节不变，新增 32768×64 FP32 RoPE 常量。CPU 与 CModel 仍有独立的 Matrix 实现；浮点块执行同一套实际 Complex descriptor 功能程序。该功能运行不是完整 SoC 周期仿真，不能据宿主墙钟宣称 NPU 达成 token/s 指标。

修复前发现四种不同问题：

1. CPU 把动态激活 scale 与 W scale 合并后重编码；CModel/RTL 使用静态 W profile，最后应用 token scale。
2. CModel FP32 DYNAMIC_A8 使用 double 除以 127，RTL 实际使用两个 FP32 MUL、近似 RECIP 和逐元素 MUL/RNE。
3. CModel 的 compact64 tile absmax 在扫描过程中改变公共指数，未重对齐先前最大值，可能选错输出 scale。
4. raw FP32 RMSNorm 已允许分片 descriptor，但 CModel 的执行派发仅对量化 NORM 进入分片状态机；raw 路径按每片独立归一化。

第 4 项的反例特别重要：初版硬件浮点候选的 CPU/CModel 检查点完全相同，生成文字却是 `>»»,»», Racёт`。同一个错误实现互相一致不构成正确性证明。独立 896 维非均匀 RMSNorm 检查首先得到 `-0.829263`，正确全行结果为 `-0.840579`；修复派发后逐 bit 通过。该乱码候选的日志保留在 `hardware_parity/`，**不作为正向验收**。

## 正向修改

- CPU Matrix、校准数值工具与 CModel 采用同一静态 W／动态 A 分离合同，最终 INT16 一次 RNE。A8 的中间 FP32 舍入、近似倒数和整数编码同步 RTL。
- compact64 的 tile 最大值先确定最终公共指数再比较。ACCUM 按 group 顺序对齐并检查 signed64，取消掩盖硬件溢出的宿主宽整数回退。
- raw FP32 RMSNorm 的归约片和输出片正确派发到全行分片状态机；不改变数学定义。
- raw SiLU 扩展 ACT 的原保留 bit 1，外部 descriptor 采用 `0xaf=1`；驱动、汇编器、CModel wire/inline 和 RTL inline/control 同步。数据通路继续复用原共享数学 recipe。
- 量化聊天的 Norm、残差、SwiGLU、QK 和 Softmax/PV 使用硬件算子数值程序；RoPE 使用编译期 FP32 常量与 FP32 MAC。原 AWQ 浮点对照不改成硬件近似路径。
- 默认 CPU/CModel 入口指向同一硬件数值包，共用 512-token 生成上限和 32768-context 默认参数。CModel 交互入口不再隐式重导出整个模型。旧量化包默认拒绝进入正式验证。
- SoC 只调整 NPU 功能配置：保留 FP32_SUM、通用数学控制与 raw RMSNorm/SiLU 所需路径。未修改 CPU cache 或 CPU 微架构；本轮未声称完成新的全 SoC 综合、时序或性能验收。

精确算法与指令 ABI 见[硬件数值合同](../CPU与CModel硬件数值合同.md)。

## 数值与 RTL 验证

| 项目 | 结果 | 证据 |
| --- | --- | --- |
| 完整 ChatML“你好”及 32 步生成 | 24,981 个检查点、32 组 top-k logits、32 个 token 全部一致 | `rtl_numeric_parity/parity.json` |
| 最终 signed64 顺序/范围检查版本 | 15,141 个检查点和 8 步 logits/token 全部一致 | `final_parity/parity.json` |
| 非均匀 896 维全行 RMSNorm | CModel 与 RTL 896 个输出逐 bit 一致 | `rtl_reference_a8.log` |
| raw FP32 SiLU | 7 组输入，包括 ±80、零和小数，CModel/RTL 逐 bit 一致 | 同上 |
| DYNAMIC_A8 | 896 个编码及 scale/M/E 状态与 RTL 逐 bit 一致，clip=0.98 | 同上 |
| raw SiLU 指令 ABI | 驱动、CModel inline、汇编器、RTL inline 一致；非法 dtype/function/保留位拒绝 | `float_ops_final.log`、`silu_inline_verilator.log` |
| Matrix 长 group | K=256/896/4864；宽累加和一次 RNE 输出精确匹配 | `rtl_aligned.log` |
| FP32_SUM / MAC / ONLINE_PV | 独立流式 RTL 测试通过，含 FMA cancellation、故障排空和背压 | `rtl_fp32_components.log` |
| 静态范围审查 | 全部 206 个 Linear 的任意合法 A8 保守界均适配 signed64；最大 60 个有符号位 | `static_accumulator_bounds.json` |

范围审查使用 $|P_g|\le245760$，逐列计算

$$
B_j=245760\sum_g M^W_{g,j}2^{C_{row}-N^W_{g,j}}.
$$

本包的最大有符号需求为 60 bit；再乘合法的正 Q31 token multiplier，仍适配当前 RTL 的乘积通路。因此对该包，不依靠宿主 128-bit 容量扩大可计算范围。其他包必须重新做范围审查，不能直接套用本结果。

CModel 全套回归为 49 项，Matrix 相关项通过，仍有原有 `vector:1407`、`inline:367` 两项失败；不称为全套绿色。驱动回归通过。Python 数值/量化合同测试中 32 项通过，现有的 joint-MLP 训练测试因远端缺少 PyTorch 未执行，没有下载大型依赖掩盖环境限制。新增包扩展、RoPE 32767 位置和 raw SiLU 汇编检查另有 3 项通过。

提交前另将暂存区源码独立导出到远端临时目录重新构建，排除对工作区其他未提交修改的依赖。独立源码的 48 项 CModel 回归仅有同样两项已知失败；工作区的第 49 项属于另一个尚未提交的测试。独立构建的硬件浮点 C++ 检查、完整 Complex RTL 测试及 RMS896/SiLU7/A8_896 对照均通过，8 步聊天的 15,141 个检查点、logits 和 token 全部一致，记录为 `staged_parity/parity.json`。该结果不消除两项已有回归失败，也不扩大下文的语义验收范围。

RTL/C++ 构建和详细日志目录为：

```text
/tmp/npu_precision_validation/quant_alignment_20261021/
```

Icarus 无法解析现有 package 的 `inside` 表达式，因此 inline 测试最终使用 Verilator；没有把未生成的 Icarus 可执行文件计为通过。

## 真实三轮会话结果

远端永久日志目录：

```text
/media/proj_tmp/Transformer_NPU/.work/logs/qwen25_quant_alignment_32k_20261021/
```

采样统一为 `temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.1, seed=42`。
开放用例每轮最多 341 token，总测试上限 1023；三个问题来自
`compiler/tests/data/qwen25_open_three_turn_zh.txt`。测试请求约 300 字自我介绍、推理加速解释，最后总结并给出五条 NPU 建议。

| 用例 | 含 EOS 的每轮 token | 实际最大 KV | CPU 墙钟 | CModel 墙钟 | 两端一致性 |
| --- | --- | --- | --- | --- | --- |
| 三轮数字记忆 | 4 / 8 / 11 | 119 | 81.57 s | 148.68 s | 23 个 ID、正文、EOS 全相同 |
| 三轮开放中文 | 165 / 132 / 101 | 503 | 986.02 s | 1272.72 s | 398 个 ID、正文、EOS 全相同 |

数字记忆的三个回答为“已记住。”、“314159。”、“Qwen 314159。”，事实与名称保留通过。

开放测试的非 EOS 生成量为 164 / 131 / 100，共 395 个；全部自然停止，两端没有出现长会话输出分叉。第一轮是相关的中文自我介绍；第二轮解释泛化且不够准确；第三轮说“您似乎没有直接问过任何具体的问题”，拒绝明确的总结与五条建议请求。因此**硬件数值一致性通过，但开放三轮语义验收未通过**。不能因 CPU/CModel 全 token 一致就把该回答当成正确，也不能在未做相同历史的浮点比较前把全部偏差归因于量化或原模型能力。

该墙钟含启动、真实 prefill、生成、串流输出，以及并行测试和编译的竞争，不是正式宿主吞吐基准；Complex 功能 descriptor 没有全部周期模型，Matrix 的 program_cycles 不能解释为整个模型周期。后续日志明确标注 `profile_scope=matrix_dma_only complex_cycles_modeled=0`。

容量配置为 32K，实际最大 KV 为 503；`full_32k_occupancy_verified=false`。本轮没有进行填满 32768 输入的 prefill，不能宣称完成满 32K 检索语义或端到端性能验收。完整机器可读对照为 `acceptance_summary.json`，正文分别在：

```text
cpu_memory_rtl_aligned.stdout
cmodel_memory_rtl_aligned.stdout
cpu_open_rtl_aligned.stdout
cmodel_open_rtl_aligned.stdout
```

本机 `.work/logs/qwen25_quant_alignment_32k_20261021/` 保存小型日志和 JSON 镜像；模型仍只保留在远端。
