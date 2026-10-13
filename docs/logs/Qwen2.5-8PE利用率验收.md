# Qwen2.5 8-PE 利用率验收

## 1. 统计口径

Qwen2.5 staged SoC 的 Matrix telemetry 同时保留以下三个层次，避免把 8 PE 的两相
执行误判为空泡：

- `matrix_active_pe_slots / matrix_available_pe_slots`：计算窗口内的物理 PE slot
  利用率。每个物理 PE 每个计算周期提供一个 slot，这是 8 PE 是否在计算时停顿的
  主要门禁。
- `matrix_active_step_cycles / matrix_compute_window_cycles`：16-lane 逻辑 step 与
  物理计算周期之比。当前 8 PE 对一个完整逻辑 step 固定执行低、高两个 phase，满载时
  该比例为 50%，它不是气泡率。
- `matrix_compute_window_cycles / matrix_active`：Matrix task active 时间中真正执行 PE
  计算的占比。`matrix_active - matrix_compute_window_cycles` 是 Matrix 已占用任务但 PE
  尚处于装载、等待、结果整理或写回阶段的空闲窗口。
- `matrix_active_pe_slots / (token_cycles × 8)`：端到端 global PE slot 利用率。该指标
  会同时反映访存、调度和非 Matrix 阶段带来的 PE 空闲，优化后不得低于已验证基线。

另外报告 `matrix_active / sim_cycles` 和
`dma_matrix_overlap_cycles / matrix_active`，分别描述 Matrix 在端到端周期中的覆盖率，
以及 Matrix active 时间中与 DMA 重叠的比例。计算窗口内因边缘形状产生的空闲 slot
单独报告为 `matrix_available_pe_slots - matrix_active_pe_slots`。

## 2. 验收命令

```sh
python3 soc/tools/analyze_qwen_profile.py /path/to/qwen25-staged.log \
  --expected-physical-pes 8 \
  --min-physical-slot-utilization 100 \
  --min-global-pe-slot-utilization 2.0948 \
  --composition /path/to/composition.json \
  --min-effective-mac-utilization 100
```

分析器支持 `VERILATOR_SOC_QWEN25_STAGED_PROGRESS` 和完成后的
`VERILATOR_SOC_QWEN25_STAGED_PASS`。门禁会检查计数关系、物理 PE 数量和最低物理 slot
利用率；global 门禁按输出的四位小数比较，因此当前 2.0947666% 基线显示并验收为
2.0948%。老日志没有新增 telemetry 时仍可输出原有统计，但启用上述门禁会明确失败。

composition 门禁从清单的每个 Linear 和 segment 读取 `K`、`N`、AWQ `group_size`、
`group_count`、`tile_count` 和 `columns`。它检查 segment 连续覆盖 N、K 能被 AWQ group
整除、group 能被 W4A8 的 8-element 阵列步长整除，并按 `ceil(K/8)×8` 与
`ceil(N/16)×16` 计算硬件调度 MAC 数。当前 decode 是 M=1，采用 1×16 逻辑条带并在
8 个物理 PE 上执行两 phase。

## 3. 2026-09-10 实测证据

1,000,000-cycle staged 烟测完成 707 条 Matrix task，得到：

| 指标 | 实测值 | 比例 |
| --- | ---: | ---: |
| Matrix active / 总周期 | 719,491 / 1,000,000 | 71.95% |
| DMA∩Matrix / Matrix active | 662,693 / 719,491 | 92.11% |
| logical active step / compute window | 11,312 / 22,624 | 50.00% |
| active / available PE slot | 180,992 / 180,992 | 100.00% |
| Matrix active 内 PE 空闲窗口 | 696,867 cycle | 96.86% |
| 计算窗口内空闲 PE slot | 0 | 0.00% |

同一运行使用的 v7 composition 清单包含 169 个 Linear、436 个连续 column segment 和
32,536 条 Matrix 命令。实际读取到的 K 为 896、4864，N 为 128、896、4864、151936；
169/169 个 Linear 的 K/AWQ group/阵列步长与 N/16 均对齐，436/436 个 segment 的列边界
均为 16 对齐。有效 MAC 和调度 MAC 均为 493,961,216，因此该模型没有末 tile padding，
计算窗口内 100% 物理 slot 利用率也等于 **100% 非 padding 有效 MAC slot 利用率**。

完成一次 staged token 的 49,714,587-cycle 运行得到：

| 指标 | 实测值 | 比例 |
| --- | ---: | ---: |
| Matrix active / 总周期 | 35,061,352 / 49,714,587 | 70.53% |
| DMA∩Matrix / Matrix active | 28,957,137 / 35,061,352 | 82.59% |
| logical active step / compute window | 520,576 / 1,041,152 | 50.00% |
| active / available PE slot | 8,329,216 / 8,329,216 | 100.00% |
| global active PE slot / token 总容量 | 8,329,216 / (49,702,529 × 8) | 2.0948% |
| Matrix active 内 PE 空闲窗口 | 34,020,200 cycle | 97.03% |
| 计算窗口内空闲 PE slot | 0 | 0.00% |

结论是 8 个 PE 在进入计算窗口后没有 slot 气泡，两相调度也符合设计语义。端到端利用率
的主要损失发生在计算窗口之外，因此后续权重块驻留、参数块驻留、DMA/Matrix 流水和
跨命令复用必须以缩短 34,020,200-cycle 的 Matrix 内 PE 空闲窗口为主要指标，同时保持
物理 slot 利用率为 100%，并保持 global PE slot 利用率不低于 2.0948%。DMA∩Matrix
比例只用于定位访存流水，不单独否决总周期更短且两项 PE 门禁均通过的实现。

以上运行是 oracle activation staged 回放，用来验证控制与数据通路利用率；它不能代替
完整数值图、KV/history 连续保留和三轮 token 正确性验收。
