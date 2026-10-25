# Matrix 与 Complex 流水边界验证（2026-10-26）

## Matrix：半组装载与同步 RAM 预读重叠

真实 16-bank L1 的 K128/N16 W4A8 组从 55 降至 **54 周期**，36 个读 beat 不变，仍连续两拍
激活全部 128 个物理 PE。尾列和固定相位反压均逐结果比较，末拍 B 故障仍排空，后续合法
任务可恢复。14 组真实 L1 用例全部通过；独立操作数 stream 在两种缓存上各五轮检查精确
载荷、tag、反压保持、clear 和复用，无反压均 16 包/16 拍、零气泡。完整 128-PE Matrix
group-requant 功能回归通过。

比较过程中曾尝试在前半 B 就绪时立即发射；它在两半 PE 包之间引入气泡，被现有连续计算
断言拒绝。最终只在最后一拍 B 正在成功返回时预读前半，下一拍预读后半，保留连续计算。
该失败方案没有进入提交。

## Complex：不让 value 完成组合链驱动分子 RAM 地址

旧的物理父模块 OOC 在 200 MHz 布线后：全局 WNS −1.006 ns（输出签名 FF→OBUF）；
同域核内 FF→FF/RAM 最差 setup **−0.513 ns**、hold +0.010 ns。核内路径为 PV
`valid_length_q → value_frontend → reader ready/完成 → row_handoff → numerator RAM address`，
14 层逻辑、4.858 ns 数据路径。不能把这份结果说成时序已通过。

改为只使用已有 `value_stage_q==VALUE_DONE` 进行首组启动和换行，切断 reader 组合完成信号
到分子 RAM 地址的路径。没有增加算术单元或改变数值顺序。8-lane 全 Complex 吞吐/数值
回归通过，包含 INT16/FP32 PV 所有 64 个输出、SUM、RMS、SiLU、转换及错误检查。

| PV 形状/运行刺激 | 原周期 | 新周期 |
| --- | ---: | ---: |
| 128 rows INIT，第一个样本 | 2823 | 2824 |
| 128 rows INIT，第二个样本 | 2845 | 2845 |
| 128 rows UPDATE，第一个样本 | 3175 | 3176 |
| 128 rows UPDATE，第二个样本 | 3204 | 3206 |

最长上述代价为 2/3204，约 0.0624%；这是小规模单元测量，不是整 token 的实测变化。
本轮物理父模块新 OOC 已与 Matrix 新版并行启动，结果尚待完成；没有放宽 5 ns 时钟、
0.2 ns uncertainty、1 ns I/O 预算，没有添加功能路径例外。

## 远端证据

`/tmp/npu_quick_estimate_20261026/`：`group_half_test.log`、`group_half_credit.log`、
`group_half_requant.log`、`complex_rowdone_test.log`、`query_complex_core.log`。

旧 Complex 布线 DCP、逐路径报告在 `/tmp/npu_complex_physical_20261026/ooc/`。
新 Matrix/Complex 并行物理核验在 `/tmp/npu_pipeline_ooc_20261026/` 下
`matrix.log`、`complex.log` 和各自结果目录。旧 OOC 与完整 SoC 仿真未被终止。
