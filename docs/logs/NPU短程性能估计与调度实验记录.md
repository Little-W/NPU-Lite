# NPU 短程性能估计与调度实验记录

## 2026-10-26：从真实指令 IR 筛选，不重跑整段对话

新增 `make npu-token-estimate`，在远端执行 Python 分析，不构建固件/RTL，不展开权重镜像。
固定输入为真实 169-Linear 导出结构；容量 32768，实际历史分别取 30、256、1024。默认八槽
窗口、4 拍发射、200 MHz、128 物理 PE、1024 W4A8 MAC/cycle、8-PV lane、256-bit AXI。
实现原理及公式见 [设计说明](../NPU短程性能估计与窗口调度设计.md)。

### 样本与数值合同

1. 仿真监视器启用 `NPU_TASK_COST_TELEMETRY`，按真实 task accept→done 采样。
   3M-cycle 真实 ChatML/零 KV/DDR 时序 SoC 探针有意在 cycle limit 结束，不是完整首 token
   或语义验收。所有已完成采样任务 status 成功，没有用超时当成完成。
2. 原始 Direct key v1 不区分原生 header，因此拒绝用于校准 Direct；v2 原始 trace 保留该位。
   规范化成本键 v4 区分 PACK/SPLIT 段几何、对齐和转置步长，防止等字节数误配。
3. 独立 PV 数值回归只补充 SoC 尚未覆盖的 dtype/INIT/UPDATE/FINAL 形状，不覆盖 SoC 样本。
4. exporter 增加静态 QLT1 LUT 读取范围声明；声明与字段 SHA-256 绑定。两种块大小各 456
   个 SiLU 操作加声明前后的命令和 descriptor 字节完全一致，没有改变量化运算。
5. 17 项远端单元测试通过，覆盖有限窗口、所有内存冲突顺序、patch 原子对、循环尾块、PV
   元数据、guard、真实事件审计、缓存图一致性、成本键和静态表范围。完整 exporter 回归
   33 项通过；不是模型长对话验收。

### 修改 DMA 前的筛选结果

下表是中位服务成本估计，单位 token/s，**不是新增 SoC 实测**。不含首轮 prefill；包含显式
假设的 CPU/UART 尾部。32K 容量不等于实际扫描了 32K 历史。

| Attention chunk | 实际历史 30 | 实际历史 256 | 实际历史 1024 |
| --- | ---: | ---: | ---: |
| 32 | 8.1402 | 5.8986 | 3.1260 |
| 128 | 7.1689 | 5.8588 | 3.0752 |

历史 256 是未搜索重排的基线，其余两点搜索四种优先序；所有候选仍有保守内存边未被现有
事件覆盖，`deployable_event_contract=false`。因此没有将重排结果写成部署包；不能因为
拓扑顺序正确就省略实际硬件等待。

32-token 分块、历史 30 的估计范围为 7.6990–8.4284 token/s。把分组供给从 55 改为尚未
实现的 38/36 周期，分别只得到 9.2511/9.4021 token/s，中位值仍低于 10。
这些情景明确标为 `hardware_projection=true`，不能作为 RTL 完成证据。

加入图缓存后，72,111 操作、四种调度候选及三种成本边界的一次筛选约 24 秒。完整结构
组装的字节等价测试比筛选慢得多，所以只在导出合同改变后单独执行，不放进每次速度评估。

### 瓶颈判断

历史 1024、chunk 128 的旧成本中，PACK 服务约 15.0M、TRANSPOSE 13.0M、PV 8.8M 周期；
Matrix ACCUM 约 12.5M。它们是各引擎服务量，不能相加当作端到端，也不能把 engine busy
直接当成 PE 利用率。盲目加 Matrix PE 无法消除这些等待。

M=1、每权重只使用一次时，256-bit 外存每拍只供给 64 个 W4 权重，远低于阵列峰值
1024 MAC/cycle。峰值满载要靠 M 方向复用；decode 应先改善装载、profile、scale 和输出
间隙，并用真实无依赖缓冲的事件图覆盖 Complex，而不是承诺全 token 的 95% PE 活跃。

### 证据路径

远端 `/tmp/npu_quick_estimate_20261026/`：`final_unit_tests.log`、`compiler_regression.log`、
`current_chunk{32,128}_annotation_validation.json`、`final_chunk{32,128}_ctx*.json`、
`projected_chunk32_group{36,38}.json`、`cached_screen.log`。
原始 SoC trace/manifest 位于远端主工程 `.work/logs/quick_estimate_20261026/`。
归一化基线表提交在 `docs/logs/data/npu_task_service_vu13p_20261026.json`。

后续 DMA 流水收益单独记录，不能把旧成本表和新硬件混用。
