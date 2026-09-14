# Qwen2.5 SoC 推理性能与长对话测试阶段报告

## 1 范围与验收条件

本阶段针对 Qwen2.5-0.5B INT4 SoC 路径，使用 DDR timing 模型，检查完整一位置计算、
交互式 UART、多个 position 和 KV 保留。SoC 第一阶段速度目标为 1.95 token/s，最终目标
仍为 2.1 token/s。100 MHz 下，一个 token 的周期上限分别为

$$
C_{1.95} = \frac{100\,000\,000}{1.95}=51\,282\,051\ \text{cycles},
\qquad
C_{2.1} = \frac{100\,000\,000}{2.1}=47\,619\,048\ \text{cycles}.
$$

速度统一按模拟器从复位到完整 token 输出控制记录的周期计算：

$$
R = \frac{100\,000\,000}{C}.
$$

## 2 测试对象与软件配置

远端主机为 `ua437-tcp-relay`，RTL 采用当前单级 DMA lookahead 基线；第二级预取和
更大 DMA 窗口只做局部筛选，不写入主线。交互仿真器使用 Verilator `-O3`、构建并行度
`-j 32`、模拟线程数 `2`，C++ 使用 `-O3 -march=native -mtune=native` 和 LTO。

多 position 测试镜像由 `soc/tools/make_qwen25_test_multiposition.py` 生成：

| 项目 | 数值 |
| --- | --- |
| 文件 | `.work/qwen2_5_0_5b_int4/qwen25_static_numeric_test_multiposition_1024.bin` |
| position 数 | 1,024 |
| 文件大小 | 435,885,632 bytes |
| SHA-256 | `8439f05e0313d718c4770600241f937d8e67cbd0bf6dcaa598152166432c8d11` |
| 用途 | DDR、KV 位置递增、DMA、Matrix、Complex、UART 检查 |

镜像复制 position-0 的 command image，只能用于硬件执行流程检查，不能用于中文回答
质量检查。

## 3 完整一 token SoC 结果

权威日志为 `.work/logs/qwen25_soc_v26_l1fix_numeric_background_20260914_1819.log`。
输入 token 为 `151644`，输出 token 为 `21467`，与 CModel golden 相同，SoC 状态正常
结束。

| 指标 | 实测值 |
| --- | ---: |
| 完整周期 | 51,396,817 |
| 等效速度 | 1.945646 token/s |
| 与 1.95 上限的差距 | 114,766 cycles（0.2233%） |
| 接受的 NPU 指令 | 81,405 |
| DMA active | 44,331,649 cycles（86.254%） |
| Matrix active | 38,858,207 cycles（75.604%） |
| MIF active | 35,454,309 cycles（68.982%） |
| MIF request 间空闲 | 15,779,562 cycles（30.701%） |
| DMA/Matrix 重叠 | 35,010,552 cycles（68.118%） |
| PE 槽位 | 26,834,944 / 27,157,504（98.8122%） |
| DDR 读流量 | 265,521,040 bytes，160,574 requests |

因此，按完整周期严格计算，1.95 token/s 尚未超过；按两位小数显示为 1.95。主要
缺口来自 MIF request 间空闲，PE 发射能力已经满足 95% 要求。

## 4 阶段周期分布

下表是硬件计数器在同一完整 token 上的占比。DMA、Matrix、MIF 和重叠周期不能直接
相加；MQR4 子阶段也存在重叠，表中只用于定位时间来源。

| 阶段 | 周期 | 占完整周期 |
| --- | ---: | ---: |
| MQR4 accumulate | 26,208,888 | 50.993% |
| MQR4 accumulate epilogue | 7,487,424 | 14.568% |
| MQR4 scale multiply | 5,654,160 | 11.001% |
| MQR4 profile | 4,876,427 | 9.488% |
| MQR4 final | 3,669,515 | 7.140% |
| MQR4 direct wait | 2,490,048 | 4.845% |
| Complex 操作计数合计 | 2,517,008 | 4.897% |

```mermaid
xychart-beta
    title "Qwen2.5 100 MHz 速度对比"
    x-axis [CModel单token, SoC当前, SoC第一目标, SoC最终目标]
    y-axis "token/s" 0 --> 3
    bar [2.722673, 1.945646, 1.95, 2.1]
```

CModel 的 2.722673 token/s 来自 MQR4 一 token完整测试；远端 `test_npu_cmodel` 当前
为 44 项通过、0 项失败。CModel 开放三轮中文会话仍需独立检查，不能用单 token 数值
替代长文本质量验收。

## 5 多 position 与 KV 保留测试

已按恢复后的 RTL 重建交互仿真器：
`.work/soc_qwen25_interactive_obj_baseline_sync_20260914/Vtb_npu_rv64_soc_chat`。

4-position 测试命令如下：

```sh
cd /media/proj_tmp/Transformer_NPU
printf 'T 1 4 151644 151644 151644 151644\nX\n' | \
  NPU_SOC_QWEN25_INTERACTIVE_PACKAGE=.work/qwen2_5_0_5b_int4/qwen25_static_numeric_test_multiposition_1024.bin \
  NPU_SOC_MAX_CYCLES=400000000 NPU_SOC_PROGRESS_CYCLES=10000000 \
  .work/soc_qwen25_interactive_obj_baseline_sync_20260914/Vtb_npu_rv64_soc_chat \
  > .work/logs/qwen25_soc_multiposition_4token_baseline_sync_20260914.log 2>&1
```

三轮 KV 保留测试命令如下：

```sh
cd /media/proj_tmp/Transformer_NPU
printf 'T 1 1 151644\nT 1 1 151644\nT 1 1 151644\nX\n' | \
  NPU_SOC_QWEN25_INTERACTIVE_PACKAGE=.work/qwen2_5_0_5b_int4/qwen25_static_numeric_test_multiposition_1024.bin \
  NPU_SOC_MAX_CYCLES=500000000 NPU_SOC_PROGRESS_CYCLES=10000000 \
  .work/soc_qwen25_interactive_obj_baseline_sync_20260914/Vtb_npu_rv64_soc_chat \
  > .work/logs/qwen25_soc_three_turn_kv_baseline_sync_20260914.log 2>&1
```

两个作业均已通过 READY、TURN_BEGIN 和 INPUT_READY。4-position 作业已经达到
10,000,000 周期，计数为 DMA 3,315、Matrix 8,778、Complex 1,621，PE 槽位利用率
约 96.39%，说明仿真能够持续前进。作业仍在后台执行，完整结果以日志末尾为准。

由于测试镜像复用了 position-0 command image，当前结果只能证明多个位置的程序读取、
KV 位置保存、DDR 访问和 UART 控制正常，不能证明真实 ChatML 长对话的记忆和中文回答
正确性。要完成最终验收，仍需导出每个 position 均对应实际输入和 KV 位置的正式
Q25FUL1 包，再执行三轮、总计 1,024 token 的对照。

## 6 后续优化重点

当前应优先减少编译器生成的 DMA 小请求和相邻请求之间的空档，并让 DDR 读与写在
Matrix 计算期间保持重叠。窗口 3、窗口 4 以及第二级预取实验均降低了 MIF 有效周期，
所以后续优化必须以完整 token 的 MIF active、DDR payload 和 PE 槽位同时不下降为保留
条件。达到 1.95 后，再以相同统计方法向 2.1 token/s 推进。

## 7 当前 32K 上下文的实际边界

终端参数 `--max-context-tokens 32768` 当前可以被解析，但它不会扩大已加载包的
容量。运行时实际采用

```text
active_context = min(requested_context, package.position_count,
                     SoC_READY.position_count)
```

现有 Q25FUL1 仍按绝对位置保存一条程序记录。当前用于 SoC 机械测试的包有 1,024 条
记录、KV 容量为 1,129；因此即使请求 32K，实际最多分别运行 1,024 个位置。正式包若
只有 1,129 条记录，实际边界也只是 1,129，达到边界后会停止接收新的对话 token。单
位置包则会被终端直接拒绝。

硬件寄存器允许的 262,144 只表示 `PROGRAM_CONTEXT` 的数值检查范围，不代表当前
模型已经能执行这么长的历史。当前编译器还在生成位置专用的 RoPE 常量、KV 写入索引、
历史长度和 Attention 程序；`build_document` 对单个历史缓冲区也仍有 32-token 限制，
KV 参数图要求落在一个 16 MiB 地址窗口内。Qwen2.5 每个历史 token 的 K/V 数据为
12,288 bytes，32K 需要 402,653,184 bytes（约 384 MiB），不能放进当前单窗口方案。

因此当前方案对 32K 的结论是：**参数可以填写，但功能上不能按 32K 工作**。真正支持
32K 需要新增可复用的 token 程序格式，使 position、valid length、RoPE 系数、KV
环形槽位和 Attention 分块由运行时上下文驱动；编译器还需按 16 MiB 窗口插入 KV
窗口切换，并使用 128-token 在线 Softmax/PV 分块。完成这些改动并通过长对话检查后，
`--max-context-tokens` 才会成为有效的可调参数。
