# 精确整数重量化 RTL 与 CModel 验证

## 1. 本次修改

在 `b8356cd` 之后实现 QFR2 精确整数重量化，使用现有 `FP32_REQUANTIZE` 操作码和 64 byte
参数结构，仅以新 magic 区分。QFR1 的 RECIP/FMA 算法不变。新增通用整数流水，每项只解析
binary32 位串，随后通过整数规格化、17 级商位运算、一次 RNE 和范围裁剪产生 INT8/INT16。
实现和公式见[RTL 适配设计第 10 节](../高精度量化策略RTL适配设计.md#10-精确静态输出量化qfr2-整数流水)。

CPU/CModel 的硬件参考模式改为实际执行 QFR2→DMA 数值扩展→Complex FP32_MAC 恢复，
不再在该步骤直接用宿主 double 除法。保留旧浮点对照；未更换默认模型包，未改 CPU/SoC cache。
编译器明确选择 `exact=True`，并拒绝序列化为 FP32 后变成零或非有限值的输出 scale。
数值异常保持整行不提交，读故障排空在途请求。RTL 对高 32-bit 元素异常报告其元素地址。

## 2. 测试环境与结果

构建、CModel、RTL 仿真与 Vivado 均在 `ua437-tcp-relay` 的当前项目目录执行。编译使用 O3，
远端构建最多 32 线程；完整 Complex 仿真使用 2 线程和 `--assert`。本机仅编辑、查看和保存结果。
本次测试包含工作区中原有但尚未提交的其他修改；提交时仅选择本次修改，不将它们一并纳入。

| 检查 | 结果 | 范围说明 |
| --- | --- | --- |
| 独立 Fraction 有理数参考对 CModel 整数原语 | 25,032 项通过 | 包括 6 项非法输入/scale；不复用 CModel 的除法算法 |
| RTL 整数流水，连续供数 | 25,032 项通过 | 每拍一项；另一次随机气泡与中途 reset 检查取消 14 项、其余 25,018 项正确 |
| 实际 L1 流 | 27 行通过 | INT8、INT16、compact-A、背压、NaN、读故障、完成保持；FMA/RECIP ready 置零 |
| QFR2→DMA→FP32_MAC | 96 组通过 | 长度 1/15/16/255/256/257/896/4864，两种 dtype、六种 scale，包括 subnormal |
| 参数及既有整数重量化 Python 单元测试 | 26 项通过 | QFR1 兼容、新 magic、类型限制及 FP32 scale 检查 |
| CModel 既有回归 | 49 项通过 | 仅为既有功能回归，不表示整机周期估算已经校准 |
| 完整 Complex，带断言 | 通过 | 新 QFR2 tie/邻值经完整路由，同时检查旧算子 |
| 完整 Complex，`+stall` | 通过 | 使用同一二进制增加访存背压 |
| 三轮 CPU/CModel 数值对照 | 通过 | 49,104 份内部检查点、24 份 logits、24 个 token 一致，真实 prefill 与采样 |

事实测试设置容量 32,768 token，实际历史最末为 120 token，不表示已经填满 32K。三轮分别
输出“已记住。”、`314159`、`Qwen 已记住。314159`。模型包为
`high_precision_clean_export.npu`，SHA-256：
`cc1e58a280ba4b3b1b99699e5543097fc51b404ba427aef04631a06cc989ade0`。
运行二进制 SHA-256 为 `bcf8b32e6d11bc1d7d2b51f405475d15713b24b6dbd69497680bdb86c14891ee`，
CModel 库为 `1bc0f9d23f00e05dd8aefb6cde83e3bb4539775176ab0477d9e28b89f1a4c16a`。

两端 Matrix 参考独立，但 Complex 共用指令功能参考；因此两端一致不能排除共享代码中的错误。
独立 Fraction 及 RTL 流水/完整引擎测试补充检查 QFR2 的实现，三轮对照本身没有执行 RTL chat。
自动报告的内容质量状态为 `not_evaluated`；本次人工检查只确认上述短回答保留了指定事实。

整数零经 FP32_MAC 恢复为规范的正零；旧宿主参考偶尔保留负零，两者位串不同但数值相等。
不得把这一改变误记为整个模型计算逐位保持不变；本次三轮检查确认的是新 CPU 与新 CModel 一致。

## 3. 原始结果与重复运行

远端结果目录：`/home/yusen/opt/npu_precision_20261108/exact_checks/`。

- `integer_oracle.json`：独立有理数参考结果。
- `rtl_continuous.log`：连续供数、reset、L1 与错误测试。
- `make_static_test.log`：实际指令数值转换的 96 组测试。
- `python_parameters.log`、`exact_final.log`：参数回归与新增 scale 检查。
- `cmodel_suite.log`：既有 49 项 CModel 回归。
- `rtl_full_assert.log`、`rtl_full_stall.log` 及对应 `.result.json`：完整 Complex 结果。
- `fact_parity/parity.json`、`fact_parity/cpu.stdout`、`fact_parity/cmodel.stdout`：三轮完整输出和逐步对照。
- `ooc.log`、`ooc/utilization.rpt`、`ooc/timing.rpt`：新增单条整数流水的独立 FPGA 实现记录。

可重复运行入口如下，按既定要求在远端执行：

```bash
make -C rtl/engines complex-exact-requant OBJ_ROOT=/tmp/npu_exact_requant
make qwen25-exact-static-quant-test QWEN25_CHAT_DIR=/tmp/npu_exact_static_quant
python3 -m unittest compiler.tests.test_exact_requant_parameters compiler.tests.test_integer_requant
```

第一个入口对同一 Fraction 向量分别运行 CModel 整数原语与 RTL，第二个入口执行真实 Complex
描述配置、DMA 转换和 FP32_MAC。编译器、依赖库及路径按目标主机实际环境配置。

## 4. 长对话与尚未完成项

上一版 `precision_v8_cmodel_memory.stdout` 三轮进程正常结束，但第三轮只输出“对不起，我无法
继续这个对话。”，故长对话内容不通过。前两轮也存在错误的技术解释。Python AWQ 参考的相同
长测试同样出现虚构名称，仍须逐段对照，不能把所有差异都归于量化，也不能因此免除量化测试。

QFR2 版本已重新启动 CPU 与 CModel 的三轮记忆/阐述测试：每轮最多 341 个新 token，总上限
1023，容量 32K；temperature=0.7、top-p=0.8、top-k=20、repetition-penalty=1.1、seed=42。
真实 prefill、初始 KV 长度为零，不强制生成 token，不预置前缀 KV。输出分别保存在
`memory_cpu.stdout`、`memory_cmodel.stdout`，token 进度在同名 `.stderr`，完整结果尚待检查。

本次不声称整个 SoC 已采用此高精度候选。原生 Head、双 A8 的权重驻留、正式采样及性能统计
仍待完善；当前采样还含宿主浮点操作。QFR2 的功能一致性不等于整模型已通过长对话或速度验收。

## 5. VU13P 单路流水的 FPGA 实现

Vivado 2024.2 对 `npu_complex_exact_requant_pipeline` 完成 OOC 综合、优化、布局、物理优化和
布线，目标器件为 `xcvu13p-fhgb2104-2-i`。时钟周期 5.000 ns、uncertainty 0.100 ns，输入和
输出延迟均设为 0.500 ns；仅 reset 输入设置 false path。数据、scale、zero point 和 tag
均作为可逐拍变化的输入保留，没有将模型参数绑成常量来缩小测试电路。

| 项目 | 布线后结果 |
| --- | ---: |
| CLB LUT | 1,641 |
| FF | 2,277 |
| LUT as Memory / Latch | 0 / 0 |
| DSP / BRAM | 0 / 0 |
| CARRY8 | 144 |
| WNS / TNS | +2.052 ns / 0 |
| WHS / THS | +0.013 ns / 0 |

工具报告所有指定时序约束满足。结果仅针对单路算术流水，不是双路完整数据流、完整 Complex 或
SoC 的时序/面积结果；外围缓存、控制及共享端口也不包含在这份面积中。两路实例可以每拍
接收两项，但整个指令仍包含读参数、整行校验、算术排空和写回，不能从本结果推算整机 token/s。
原 Tcl 保存在远端 `/home/yusen/opt/npu_precision_20261108/exact_requant_ooc.tcl`；小型报告
副本保存在本机 `.work/logs/precision_qfr2_20261108/ooc/`，未复制大型实现数据库或模型文件。
