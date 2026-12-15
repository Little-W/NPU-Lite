# 项目文档

## 设计与运行文档

主目录保存架构、接口、数值规则、设计方案、部署说明及按主题组织的技术报告。设计文档描述当前结构与执行规则，不保留按日期追加的进度、命令、提交、运行输出和失败过程；这些内容统一写入 [logs](logs/README.md)。技术报告可以总结固定条件下的实验结果，但必须注明版本、统计条件、实际覆盖范围和对应证据，不能写成逐次试验流水。

| 内容 | 主要文档 |
| --- | --- |
| 项目交接 | [NPU 设计与验证交接](NPU设计与验证交接.md) |
| 硬件架构与指令 | [NPU设计Spec](<NPU 指令与硬件架构设计 Spec.md>)、[设计目标](面向Transformer和LSTM加速的NPU设计目标.md) |
| 编译与驱动 | [模型编译器与软件驱动设计](模型编译器与软件驱动设计.md)、[模型编译与部署](模型编译与部署.md) |
| 量化算法、推导与实验对照 | [LLM量化推理精度优化方法](LLM量化推理精度优化方法.md) |
| 算子与流水 | [算子融合与编译器算子级优化](算子融合与编译器算子级优化.md)、[Complex流水设计](Complex算子融合与FP16流水优化设计.md)、[混合精度FMA](Complex混合精度FMA实现.md) |
| 多位宽与访存 | [Matrix端口与数值范围](Matrix多位宽共享端口与数值边界审查.md)、[计算与访存重叠](NPU计算与访存平衡及分块重叠设计.md)、[INT4存储ABI](INT4存储ABI.md) |
| 面积预算与结构 | [资源面积分析与压缩](资源面积分析与压缩.md)、[RTL目录与命名](RTL目录组织与命名规范.md) |
| Qwen2.5运行 | [NPU部署与验证](Qwen2.5-0.5B-INT4原生NPU部署与验证.md)、[32K对话设计与验收方案](Qwen2.5-SoC-32K完整对话设计与验收报告.md) |
| LFM2.5运行 | [部署与运行指南](LFM2.5-350M部署与运行指南.md)、[W4A8设计](LFM2.5-350M部署与W4A8设计.md) |
| LFM2.5推理末端 | [最终 Token 尾部硬件化设计](LFM2最终Token尾部硬件化设计.md) |
| Qwen3.5设计 | [INT4与Gated DeltaNet部署](Qwen3.5-0.8B-INT4与GatedDeltaNet部署设计.md)；[当前实现状态](logs/Qwen3.5-0.8B部署状态_20261019.md) |

## 实验和修改记录

[日志目录索引](logs/README.md)列出整篇迁移和设计章节拆分的位置；保留完整历史，不以较新的概述覆盖失败数据。主要记录为 [面积日志](logs/NPU面积优化日志.md)、[功能日志](logs/NPU功能优化日志.md)、[量化实验](logs/LLM量化推理优化.md) 和 [DMA专项记录](logs/DMA访存专项优化记录.md)。

量化方法报告的图表数据与脚本保存在 [_assets/llm_quantization_method](_assets/llm_quantization_method/README.md)，原始测量文本和校验值保存在 [量化报告证据索引](logs/LLM量化报告证据索引.md)。历史SoC/OOC/CPU数据只适用于所列配置，不能代替最新源码的完整验收。

- [CPU、CModel 与 RTL 的硬件数值合同](CPU与CModel硬件数值合同.md)：动态 A8、静态 W 因子、全行 RMSNorm、FP32 SiLU 与 32K RoPE 表的精确执行规则。

- [VU13P 200 MHz NPU 扩容设计](VU13P_200MHz_NPU扩容设计.md)：2 MiB L1、可配置 PE、指令地址能力与 1.5 TOPS / 10 tokens/s 的后续结构要求。
