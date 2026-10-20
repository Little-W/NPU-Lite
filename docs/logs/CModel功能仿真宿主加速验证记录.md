# CModel 功能仿真宿主加速验证记录

## 2026-10-20：长对话验证中的宿主开销定位

32K 上限的真实三轮记忆推理在原 CModel 聊天后端耗时 1213.25 秒。对正在运行的独立
长回答任务做 8 秒 perf 采样，794 个样本、无丢失；主要热点为 `npu_dma_execute` 37.29%、
Matrix tiled ACCUM 20.52%、`npu_cast_integer` 9.97%、字节写 7.70%、dtype 字节数查询
6.67%、字节读 3.92%。这些是宿主 C 程序开销，不是 NPU 阶段的模拟周期占比。

本轮只改功能模拟的实现，不修改 RTL、指令、量化参数、模拟延时、调度或权重；更快的
宿主复制不等于加速器 DDR 带宽提高，也不计为 RV64 CPU 代替 NPU DMA 做搬运。

## 连续同类型 DMA 的功能复制

原路径对每个 INT8/16/32 元素重复求地址、读数、同类型饱和转换及写数。新增路径在原
完整 descriptor 验证之后，仅对 rank=1、相同 dtype、`CONVERT_NONE` 的连续请求执行
宿主 `memcpy`。原地址范围、region、overlap、dtype、burst/outstanding 检查保留；逻辑
DDR 字节计数仍由原公共出口更新。

存在总线追踪、非连续布局、类型转换或宿主缓冲区物理别名时，继续执行原逐元素路径。
尤其不能用 memcpy 绕过 bus-trace 的读写覆盖层。新增测试验证追踪模式不改写 backing
memory，同时生成正确 read/write beat；另用共用宿主数组的不同逻辑空间，验证别名情况下
原有前向复制语义仍然保留。既有 DMA 验收继续覆盖合法拷贝、转换、尾部、零长度、越界、
重叠和非法 descriptor。

远端相同宿主上的直接 DMA 功能基准，每个 dtype 搬运 128×256 KiB，即 32 MiB：

| dtype | 原逐元素路径 | 连续复制路径 | 输出校验和 |
| --- | ---: | ---: | ---: |
| INT8 | 1.402356 s | 0.001700 s | 3064380689 |
| INT16 | 0.877712 s | 0.000983 s | 3064380689 |
| INT32 | 0.486841 s | 0.000960 s | 3064380689 |

数据与边界哨兵逐字节一致，progress 和 DMA read/write 字节计数一致。该基准直接调用
功能函数，不推进调度，因此记录的 `simulated_cycle=0` 不是周期准确性证据；周期一致性
通过下面的完整三轮指令执行记录验证。工具为 `cmodel/tools/benchmark_dma_copy.c`。

## Packed W4×A8 的宿主 SIMD

新增私有宿主辅助函数 `npu_host_packed_w4_mac`，仅替换 group-128、最多 16 输出列的
整数部分和计算。支持 AVX2 的编译目标对完整 16 列使用 SIMD，尾列或非 AVX2 平台走标量
实现；`NPU_DISABLE_HOST_SIMD` 可显式构建标量对照。启用总线追踪时原 Matrix 逐字节读写
路径仍然保留，不绕过端口回放。它不改变 NPU 的物理 PE 数量。

对每个 INT4 weight code 先作符号扩展，再减同列 zero point，保持原 affine 数值。设
$a\in[-128,127]$、$w,z\in[-8,7]$，则

$$
|a(w-z)|\le128\times15=1920,
\qquad\left|\sum_{i=0}^{7}a_i(w_i-z)\right|\le15360<32768.
$$

因此可以用 INT16 精确累加八项，再符号扩展到 INT32 合并 16 个八项块；完整 group 的
绝对值最多 245760，仍在 INT32 范围内。这里没有截断、饱和或新增 RNE，改变的是整数
加法的分组，后续 multiplier、宽累加、输出归一化和最终 RNE 均保持原实现。

独立按列参考点积检查 4096 组输入，覆盖所有 0–16 列、W4 16 个码值、A8 符号端点、
zero point 端点、随机数据、输出尾部哨兵。AVX2、强制标量和 ASan/UBSan 三种构建均通过。
DMA 验收也单独通过 ASan/UBSan。该点积用例接入常规测试入口；独立提交源码快照的完整
CModel 为 48 项、46 通过，仍只有已有的
`vector:1407` 与 `inline:367` 两项失败，不能写成全套无失败。

聊天构建规则同步增加 CModel、驱动及私有头文件依赖，避免仅修改 SIMD 头文件后链接旧库。
远端 Make 依赖图检查确认 `libqwen25_cmodel.so` 显式依赖新增宿主点积头文件。

## 真实三轮推理的等价性与宿主时间

同一个 v25 发布包、同样的官方 sampling、32768 上下文上限和真实 prefill，分别运行：

| CModel 实现 | 三轮总宿主时间 | 实际 KV 最大值 | 输出 |
| --- | ---: | ---: | --- |
| 原逐元素 DMA、原点积 | 1213.25 s | 117 | 三轮记忆通过 |
| 连续 DMA | 300.60 s | 117 | 与原 21 个 token ID 完全相同 |
| 连续 DMA + 宿主 SIMD | 78.07 s | 117 | 与原 21 个 token ID 完全相同 |

三者依次输出 `已记住。`、`314159`、`Qwen 314159`，每轮自然结束。三条
`QWEN_MQR4_TOKEN_PROFILE` 记录逐字符相同，包括 program cycles、各阶段周期、所有
DMA 字节数和 PE slot 计数；因此没有通过减计模拟周期来制造性能改进。本次观测的功能
模拟墙钟时间约缩短 15.5 倍；并发宿主负载会影响绝对时间，不推断为硬件吞吐提升。

证据目录：

```text
远端 /tmp/npu_precision_validation/chat32k_20261020/
  cmodel_fast_tests.log, cmodel_simd_tests.log, dma_sanitize.log
  host_mac_simd.log, host_mac_scalar.log, host_mac_sanitize.log
  dma_baseline.jsonl, dma_fast.jsonl

远端 /media/proj_tmp/Transformer_NPU/.work/logs/qwen25_cpu_cmodel_32k_20261020/
  cmodel_memory.*, cmodel_memory_fast.*, cmodel_memory_simd.*
```

2026-10-21，完整三轮中文开放对话 `cmodel_open_simd.*` 已结束，墙钟 632.53 s，共生成
671 个非 EOS token，实际 KV 最大 779，三轮全部自然结束。人工阅读仍发现加速器概念和
轮次回顾混淆，因此开放语义没有通过；不能因宿主加速或短事实记忆通过而宣称语言精度达标。
完整判定见 [32K 上限实推记录](Qwen2.5_CPU与CModel_32K上下文实推验证记录.md)。
