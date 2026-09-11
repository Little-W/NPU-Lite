# Complex 混合精度 FMA 设计修改与验证报告

## 文档信息

| 项目 | 内容 |
|---|---|
| 设计对象 | Complex Engine 浮点算术单元及相关指令、控制和软件组件 |
| 工作分支 | `agent/complex-mixed-fma-20260911` |
| 独立工作树 | `/media/proj_tmp/Transformer_NPU_mixed_fma_20260911` |
| 验证日期 | 2026-09-11 |
| 目标器件 | Artix-7 `xc7a200tfbg484-3` |
| 目标频率 | 130 MHz |

## 摘要

本次修改把 Complex Engine 原有的浮点乘法和浮点加法统一为两个 mixed FMA
单元。每个单元可在 FP32 模式执行一路融合乘加，也可在 FP16 模式执行四路融合
乘加，因此整个 Complex 计算域可执行 FP32 SIMD×2 或 FP16 SIMD×8。FMA、I2F
和 F2I 均采用寄存流水；原始浮点输出保持块级流水处理，定点输出由共享的四级
逐 lane 流水处理。

指令、前端解码、Complex 控制、Assembler、Driver 和 CModel 已同步更新。定向
RTL、CModel、Assembler、Driver 与 inline 调度测试均在远端机器执行并通过。

## 设计目标与范围

设计目标如下：

1. 两个相同 FMA 单元共同提供 FP32 SIMD×2 或 FP16 SIMD×8；
2. 逐 lane 执行 `D=A×B+C`，在乘加末端只舍入一次；
3. 复用乘法 tile、对齐移位、规格化移位和公共控制；
4. FMA、I2F、F2I 全部采用可暂停流水，并正确处理反压；
5. ADD、SUM、普通 MAC、I2F、F2I 和 MIXED_FMA 支持由容器格式选择精度；
6. 复合数学指令内部需要的浮点加乘统一使用两个 mixed FMA 后端；
7. 不使用 `max_fanout`、`use_dsp`、`keep`、`dont_touch` 等综合属性；
8. 远端完成全部回归、综合和实现，避免占用本机计算资源。

RoPE 保持原有 Q1.15 整数旋转计算方式，但把舍入和饱和拆成四级弹性流水。
ACT、Softmax 和 Norm 的软件可见输入输出仍为既有整数格式，其内部 FP32 加乘
请求改由公共 mixed FMA 后端执行。

## 指令及控制字段修改

| 公开字段 | 内部操作码 | Complex function | 功能 |
|---:|---:|---:|---|
| 31 | `0x85` | 22 | `I2F/F2I` 同宽双向转换 |
| 38 | `0x89` | 16 | `FP32_ADD` 兼容名称，支持 FP32×2/FP16×8 |
| 39 | `0x8a` | 17 | `FP32_SUM` 兼容名称，支持 FP32/FP16 行归约 |
| 40 | `0x8b` | 18 | `FP32_MAC` 兼容名称，普通形式支持两种精度 |
| 41 | `0x8c` | 19 | `FP32_REQUANTIZE`，FP32 到整数容器转换 |
| 47 | `0x8f` | 21 | `MIXED_FMA`，执行融合乘加及可选定点转换 |

`MIXED_FMA` 使用 19-bit 辅助字段的低 12 bit：bit 0 使能定点输入，bit 1
使能定点输出，bits `[6:2]` 指定输入小数位数，bits `[11:7]` 指定输出小数
位数，其余位必须为零。定点输入开启时，A、B 和 C 按同一 signed Q 格式解释；
定点输出开启时，结果按最近偶数舍入并饱和到原容器位宽。

`I2F/F2I` 的 bits `[4:0]` 指定小数位数，bit 5 指定方向，bits `[18:6]`
必须为零。INT32 容器选择 binary32，INT16 容器选择 binary16。能力寄存器由
`0x63` 更新为 `0x67`，其中 `I2F_I` 能力位置位。

Assembler 对容器一致性、行列范围、地址对齐、别名限制和保留位进行检查；Driver
提供对应命令构造接口；CModel、inline 描述符解码和任务分发使用相同字段定义。

## mixed FMA 数据通路

### 分段乘法网络

每个 mixed FMA 单元包含四个 12×12 无符号乘法 tile：

- FP16 模式把四个 tile 分给四个 11×11 有效数乘法；
- FP32 模式把两个 24-bit 有效数拆成高低 12-bit，形成 `P00`、`P01`、
  `P10` 和 `P11`，再以固定移位重构 48-bit 乘积。

两个精度模式互斥，因此同一组乘法 tile 不会同时服务两类请求。FP16 四个 lane
仍保留独立的加减、前导零检测和舍入状态，防止 lane 间进位互相影响。

### 对齐、规格化与舍入

指数比较后仅移动幅值较小的操作数。右移器按 32/16/8/4/2/1 位分级构造，并在
各级累计 sticky 位。FP32 使用 54-bit 内部有效数和 10-bit 指数状态，FP16 使用
28-bit 内部有效数。由于两种模式互斥，FP16 lane 0 在对齐和最终规格化阶段复用
54-bit 移位网络，其余三个 FP16 lane 使用独立 28-bit 网络。

规格化阶段使用前导零检测、定长分级移位及统一的 round-to-nearest-even 处理。
实现覆盖 quiet NaN、无穷、正负零、非规格化数、溢出及渐进下溢。正常融合乘加
在扩展精度下完成乘积与加数相加，最终只执行一次舍入。

### 流水与反压

FMA 核按输入捕获、分类与可选 I2F、乘法 tile、部分积重构、指数对齐、加减、
前导零检测、规格化、舍入及输出登记拆分。流水使用全局 elastic enable；输出
不能接收时，所有有效位、地址标签和计算数据保持不变。结果端使用两项寄存 FIFO
隔离使用者状态控制，流水标签宽度压缩为 23 bit。

专用 F2I 与隐式定点输出共享一套四级、每拍一 lane 的流水。左移数据宽度限制为
33 bit，并在移位前识别必然饱和的指数；右移由 quotient、guard 和 sticky 完成
最近偶数舍入；INT16/INT32 饱和通过高位归约和符号选择完成。专用 I2F 和隐式
定点输入复用 FMA 前端的 `x×1+0` 路径。原始浮点输出不经过逐 lane 转换流水。

## Complex 顶层及其他浮点指令

两个 mixed FMA 单元由顶层统一仲裁：

- `MIXED_FMA` 和普通 MAC 直接提交融合乘加；
- ADD 提交 `A×1+B`；
- FP16 SUM 先并行归约八个 lane，再累计块标量；
- FP32 SUM 沿用两 lane 扫描并使用公共浮点后端；
- ACT、Softmax、Norm、统计和扩展 MAC 的内部浮点加乘提交到公共后端；
- I2F/F2I 使用同一浮点前端或输出转换流水。

任务入口保留已有 route/validate 两级。公共描述符保留区只做一次宽全零归约，
各指令仅补充自己的控制字段检查；地址范围乘加和范围比较分别寄存。慢速控制器
直接读取任务期间保持稳定的描述符，不保存重复副本。该修改没有增加
`opcode_route_q` 到任务发射之间的流水周期。

流式前端使用多个在途 slot，使 L1 读取、两单元计算与结果写回重叠。任务完成由
输入分配结束、slot 全空及标签 FIFO 排空共同确定，删除了重复的总元素和待写元素
计数器及对应乘法器。

## 面积相关 RTL 优化

本次保留的主要优化包括：

1. FP32/FP16 共用四个 12×12 乘法 tile；
2. 每路 FMA 只保留一套“小数对齐”sticky 移位器；
3. FP16 lane 0 复用 FP32 的宽对齐和规格化移位网络；
4. F2I 和定点回写共用四级逐 lane 流水；
5. F2I 左移宽度由通用宽度缩至 33 bit，并提前处理饱和；
6. INT16/INT32 饱和共用高位归约结构；
7. 描述符公共保留区检查、地址检查及稳定描述符寄存复用；
8. 删除重复任务计数和不必要的宽乘法；
9. 流水标签从 54 bit 缩至 23 bit；
10. 仅使用明确位宽、定长运算和寄存拆分，不添加综合属性。

## 修改文件范围

| 层次 | 主要内容 |
|---|---|
| RTL 浮点核 | 新增 `npu_mixed_fma_pipeline.sv` |
| RTL 流处理 | 新增 mixed FMA 流和 FP16 SUM 流，调整 MAC、RoPE 与 Complex 顶层 |
| RTL 控制 | 更新公开字段展开、inline 描述符解码、能力寄存器及相关测试 |
| CModel | 增加两种精度的融合乘加、双向转换、异常值及控制字段处理 |
| Compiler | 增加指令名、字段生成、格式检查和测试 |
| Driver | 增加操作码、控制字段构造函数和单元测试 |
| 文档与文件表 | 更新 ISA 说明、模块说明、综合文件表和仿真文件表 |

## 验证环境

全部回归均在远端 `servera437` 执行。本机只运行文本检查、源码检查和小型报告
提取，不运行 Vivado、Verilator 或软件测试。工程由 `lsyncd + rsync` 以压缩增量
方式同步，仅包含 RTL、测试、CModel、Compiler、Driver 和必要文件表。

后续统一使用以下入口执行远端回归：

```text
/home/yusen/opt/codex-mixed-fma-sync/run-remote-regression.sh targeted
/home/yusen/opt/codex-mixed-fma-sync/run-remote-regression.sh full
```

日志默认保存在远端工程的 `.work/remote_regression_<时间>`，不会回传构建目录或
模型文件。

## 验证结果

### 定向测试

| 测试组 | 结果 | 覆盖内容 |
|---|---|---|
| mixed FMA RTL | PASS | FP32/FP16 正常数、抵消、非规格化数、NaN、无穷、溢出、反压 |
| Complex Engine RTL | PASS | MIXED_FMA、I2F/F2I、ADD、SUM、MAC、尾 lane、行步长、定点输入输出 |
| FP32 MAC 流 | PASS，413 cycles | 共享 FMA、地址标签、读取/写回顺序 |
| RoPE 流水 | PASS | 四级流水、最近偶数舍入、饱和和反压 |
| CModel | PASS，43 tests，0 failures | 指令行为、融合计算、转换及异常输入 |
| Assembler | PASS，46 tests | 编码、控制字段、格式与非法描述符检查 |
| Driver | PASS | 128-bit 命令、runtime、direct panel、packed INT4 |
| inline 调度 | PASS | 128-bit 指令展开及各执行模块分发 |

最终 RTL 修改后再次执行 Complex 定向集合，四项 RTL 测试全部通过。源码差异检查
`git diff --check` 通过，新增 RTL 未发现 `(* ... *)` 综合属性。
统一远端入口随后执行最终定向回归，`assembler`、`cmodel`、`complex` 和 `driver`
四组状态均为 PASS；结果目录为
`.work/remote_regression_20260911_224644`。

### 全套测试中的既有问题

为避免把无关问题记为本次功能通过，完整测试状态单独列出：

- Compiler 完整发现运行共 513 项：1 项失败、9 项错误、94 项跳过；其中 8 项错误
  来自远端未安装 `torch`、`onnx`、`transformers`、`safetensors`，未下载这些较大
  依赖以控制网络流量；另外有既有 `memory_schedule` 键缺失和一项既有周期数断言
  差异；
- Control 完整目标在既有 `tb_scheduler_join_fence.sv:1346` 停止，报错内容为
  `dual release plus admission corrupted rank/count`；与本次修改直接相关的 inline
  调度测试已单独执行并通过。

上述项目不涉及 mixed FMA 计算结果、I2F/F2I 转换或新增指令解码。定向测试均通过，
但不能把 Compiler 和 Control 的完整目标表述为全通过。

## 结论

两个 mixed FMA 单元、FP32 SIMD×2、FP16 SIMD×8、融合舍入、流水 I2F/F2I、
隐式定点输入输出及相关指令和软件支持已经完成。所有直接相关的定向测试均在远端
通过，源码未引入用户禁止的综合属性。综合与实现结果见
《Complex 混合精度 FMA 综合实现结果报告》。
