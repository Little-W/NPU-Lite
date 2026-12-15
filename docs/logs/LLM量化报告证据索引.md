# LLM量化方法报告证据索引

## 1. 原始文件

这些文件从现有 `.work/logs` 复制并保留原始内容，不是本次重新运行推理的结果。SHA-256 用于复核复制内容；模型包 SHA 与原始文件 SHA 是不同对象。

| 文件 | 原始位置 | 字节数 | SHA-256 |
| --- | --- | ---: | --- |
| [qwen25_v7_nihao_teacher30_comparison_20260911.json](evidence/llm_quantization/qwen25_v7_nihao_teacher30_comparison_20260911.json) | `.work/logs/qwen25_v7_nihao_teacher30_comparison_20260911.json` | 9524 | `d5cf84005441735f164313f38558ddb9f4d7de6981946738b2bfb81482feb9e2` |
| qwen25_v20_matrix_abi_check_20260914.json | `.work/logs/qwen25_v20_matrix_abi_check_20260914.json` | 缺失 | 仅能按历史文档引用 |
| [qwen25_cpu_mqr4_v23_native_perchannel_head_fact_gate_20260914.json](evidence/llm_quantization/qwen25_cpu_mqr4_v23_native_perchannel_head_fact_gate_20260914.json) | `.work/logs/qwen25_cpu_mqr4_v23_native_perchannel_head_fact_gate_20260914.json` | 1542 | `fd24514c22053da06b31bc58e9fe92a73908293831e4f65784db16af1baeb561` |
| [qwen25_cpu_mqr4_v23_native_perchannel_head_open_three_turn_1023_remote_20260914.log](evidence/llm_quantization/qwen25_cpu_mqr4_v23_native_perchannel_head_open_three_turn_1023_remote_20260914.log) | `.work/logs/qwen25_cpu_mqr4_v23_native_perchannel_head_open_three_turn_1023_remote_20260914.log` | 3571 | `3e89ae5ea063b3be59d1522856890d50cf11ee0948639da089ae92280a74c81f` |
| [qwen25_cpu_v25_open_three_turn_remote_32t_20260914.log](evidence/llm_quantization/qwen25_cpu_v25_open_three_turn_remote_32t_20260914.log) | `.work/logs/qwen25_cpu_v25_open_three_turn_remote_32t_20260914.log` | 3346 | `4477902912a4160a311d85763c93f41705b604a2fd43943f341305a444774ec0` |
| [qwen25_cpu_v26_nihao_confirm_20260914.log](evidence/llm_quantization/qwen25_cpu_v26_nihao_confirm_20260914.log) | `.work/logs/qwen25_cpu_v26_nihao_confirm_20260914.log` | 2711 | `745a5a786e79fbf2f3d52663afcf72fbcda4d1e7260f7968ceba8802e312f906` |
| [qwen25_cpu_v25_32k_semantic_gate_remote_20260918.log](evidence/llm_quantization/qwen25_cpu_v25_32k_semantic_gate_remote_20260918.log) | `.work/logs/qwen25_cpu_v25_32k_semantic_gate_remote_20260918.log` | 1139 | `2e05d53c10fe19fda4126101d6c5e91181aa6375de13f47dce023841fac9d2c4` |
| [qwen25_cpu_float_32k_semantic_gate_remote_20260918.log](evidence/llm_quantization/qwen25_cpu_float_32k_semantic_gate_remote_20260918.log) | `.work/logs/qwen25_cpu_float_32k_semantic_gate_remote_20260918.log` | 1274 | `a25922db53a6c5a14ef4b0f4d4a4ca3344be125e3536a3eea1d134a02b07aca2` |
| [qwen25_static_prompt_v34_fresh_cmodel_20260914.log](evidence/llm_quantization/qwen25_static_prompt_v34_fresh_cmodel_20260914.log) | `.work/logs/qwen25_static_prompt_v34_fresh_cmodel_20260914.log` | 7932 | `6e4fe66c1e6ffc3af145b5d4ad2edadc9aa23408633a42a19f0cf1eaf4354840` |
| [qwen25_soc_v26_l1fix_numeric_background_20260914_1819.log](evidence/llm_quantization/qwen25_soc_v26_l1fix_numeric_background_20260914_1819.log) | `.work/logs/qwen25_soc_v26_l1fix_numeric_background_20260914_1819.log` | 12056 | `cccb3058723d142ccd5d4182b7da671a504776d379fcefc1abc2e20fa6c42fbe` |
| [qwen25_python_awq_cpu_exact_open_three_turn_1023_remote_20260914_fixed.log](evidence/llm_quantization/qwen25_python_awq_cpu_exact_open_three_turn_1023_remote_20260914_fixed.log) | `.work/logs/qwen25_python_awq_cpu_exact_open_three_turn_1023_remote_20260914_fixed.log` | 4383 | `7ca8effb17bfa63a509e29442a9ae4355a59428fb5123c604b5f4ecf57cda969` |

## 2. 历史指标出处

| 报告内容 | 出处 | 证据限制 |
| --- | --- | --- |
| v11 / v13 / v15 的30位置统计 | [量化日志](LLM量化推理优化.md) 10.13 / 10.15 / 10.17 | 本次按归档记录引用，未重新运行 |
| v20 / v21 的gap与joint block | 同一日志10.23 | ABI原始JSON缺失，不宣称逐bit一致 |
| v22 / v23 / v24 LM Head消融 | 同一日志10.24 | 30位置排名与开放测试分别评价 |
| 36,833,039周期CModel单位置 | 同一日志10.25 | 历史汇总，非本次当前RTL性能 |
| 完整ChatML“你好！” | prompt v34原始日志 | 30 prompt位置加一个反馈，非三轮 |
| SoC程序51,333,024周期 | SoC v26原始日志TOKEN_PERF字段 | 孤立输入，启用DDR timing；不同于历史手工摘要 |
| CPU事实记忆与32K配置 | v23 JSON和v25 32K文本 | 32K是配置上限，历史未占满 |
| 开放中文相对Python的问题 | v23/v25与Python原始文本 | 人工内容检查，未建立标准化质量得分 |
| 168个投影及整模固定码本校准比较 | [独立精度对照报告](../reports/量化推理精度仿真对比与改进算法报告_20261013.md) 第6–7节 | 使用独立权重包与语料划分；不与本表会话包及CModel/SoC周期合并 |
| 五种近期整数定点算法与KV存储比较 | [五篇文献 bit 精确仿真报告](../reports/NPU整数定点量化五篇近期文献Bit精确仿真报告_优化版_20261014.md) | 使用独立Qwen2.5/Qwen3测试；不是当前部署包验收 |

## 3. 数值实现出处

严格CPU数值顺序见 [Matrix ABI参照](../../compiler/tvm_backend/qwen25_matrix_abi_contract.py) 和 [CPU运行时](../../compiler/examples/qwen3_int8/qwen3_chat_runtime.cpp)。拟合与joint MLP见 [重构工具](../../compiler/tvm_backend/qwen25_w4a8_output_reconstruction.py)。源文件用于理解实现；本次没有运行CPU、CModel或SoC回归，不能把当前工作区源码与历史二进制默认为完全同一版本。

## 4. 报告重写核对

报告保留失败实验、明确bias在归一化后、区分组合系数与静态因子提取，修正I-LLM作者，按原始SoC字段重新计算吞吐。10月13日固定码本补充实验以独立报告保存；主方法报告只汇总同一条件下的局部和整模指标，并明确标出未通过整模接受检查。旧报告全文见 [历史方法报告](LLM量化推理精度优化方法历史报告_20260912.md)，逐次研究记录见 [量化日志](LLM量化推理优化.md)。

SoC 数值图使用原始 `TOKEN_PERF program_cycles=51333024`；同一 turn 的计数区间为 51365366，旧人工摘要中的 51337681 与原始字段不一致，因此方法报告分别列出程序周期与 turn 周期，不沿用旧摘要数值。
