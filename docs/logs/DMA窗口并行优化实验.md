# DMA 窗口并行优化实验

日期：2026-09-16

## 背景

Qwen2.5 32K 结构化 SoC 仿真的 Matrix PE 利用率已经达到 98.8122%，但 MIF 在整个 token 窗口只有 68.48% active。`npu_mif_arbiter` 的数据侧 client0（DMA）在程序取指 client1 有请求时固定最多保持 2 个读突发，导致 DMA 读环不能充分填充 AXI master 的 8 项 outstanding ring。

## 修改

- `rtl/memory/npu_mif_arbiter.sv` 新增参数 `DMA_WINDOW_WHILE_CLIENT1_WAITS`，默认值仍为 2，保持其他实例 ABI 和时序行为不变。
- `rtl/top/npu_single_core_top.sv` 仅将数据 DMA/程序 arbiter 实例配置为 4；描述符 arbiter 继续使用默认值。该配置不改变响应顺序，也不增加外部接口。
- 该窗口只增加读突发在途数量，不改变 DDR 模型、AXI 地址、L1 地址或计算语义。

## 实验结果

### RTL 回归

`make -C rtl matrix-stream-test`：`MATRIX_STREAM_TEST PASSED`。12 个任务全部 accepted/dispatched/done，L1 wait 为 0，任务间 gap 为 0。

`make -C rtl system-test`：构建与执行通过（系统 smoke、INT16 Matrix-L1、软复位检查均通过）。Verilator 仍报告工程中已有的位宽/空连接提示，没有由该改动新增的功能错误。

### SoC 单 token、DDR timing=1

使用同一 Q25FUL2 32K 包和同一命令 `T 1 1 151643; X`，仅比较窗口参数修改前后的现有日志：

| 指标 | window=2（基线） | window=4 | 变化 |
| --- | ---: | ---: | ---: |
| NPU program cycles | 152,474 | 141,906 | -6.93% |
| SoC wall cycles | 182,604 | 172,335 | -5.62% |
| DDR read bytes | 695,240 | 695,240 | 0 |
| Matrix active cycles | 94,860（同一工作量） | 94,860 | 0 |
| Matrix PE slots | 37,632 / 37,632 | 37,632 / 37,632 | 100% |
| DMA/Matrix overlap | 76,293（基线日志） | 76,293 | 工作量不变 |

window=4 在不改变读流量和计算结果的情况下减少了调度/AXI 等待；该单 token 仍是结构路径测试，输出 token=0，不代表 Qwen 语义验收。完整长对话与 32K 带宽目标仍需独立验证。

随后将同一参数临时扩大到 8（等于 AXI master 的 `READ_OUTSTANDING`）做上限实验。单 token
结果与 window=4 完全相同：`program_cycles=141906`、`wall_cycles=172335`、
`mif_active=95696`、`mif_inter_request_idle=64306`、读请求 572、读字节 695240。说明
当前瓶颈已经不在 arbiter 的 DMA 在途窗口；继续扩大只会增加状态和综合压力，未合入。

## 结论与限制

窗口扩大是正向吞吐改动，但它不能突破 32K KV 的 DDR 字节下界，也不能修复当前 Q25FUL2 结构包的语义问题。32K 下若 KV 仍为 INT16，带宽上限依旧约为 1.08 token/s（按 90% 有效带宽估算）；要在真实 DDR timing 下达到 1.9 token/s，需要 INT8 KV、KV 压缩/分页复用或更高有效 DDR 带宽。下一步应以长 token telemetry 复测 window=4，并确认 CPU 程序取指没有出现 starvation。
