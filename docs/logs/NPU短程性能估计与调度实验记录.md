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

## 2026-10-26：最新流水组合与明确的10 token/s缺口

`pipeline_service_profile` 重新采自全部最新已提交改动的 3M-cycle SoC 探针：分段 DMA、自然
位宽译码、Matrix 末拍预读、Complex 寄存行边界均启用。源文件稳定 manifest 通过，容量
32768、真实输入/零 KV、DDR 时序、200 MHz 不变。成本表保存为
`data/npu_task_service_vu13p_pipeline_20261026.json`，已成为 Make 前端默认。旧表保留用于比较。

工具现在同时报告相同有效历史下的 `current_program_bounds` 与候选 `bounds`。测得的
54-cycle 组基准保存在表中；若再试 38-cycle 情景，只扣除 54−38，不能把已实测的一周期
收益重复扣除。完整模型语义和完整 UART 吞吐仍未由本探针验收。

| 分块 / 实际历史 | 当前程序 decode 估计 | 重排候选估计 | 仅重排节省 | 分析墙钟 |
| --- | ---: | ---: | ---: | ---: |
| 32 / 30 | 8.1327 token/s | 8.2729 token/s | 416832 cycle | 38.08 s |
| 128 / 1024 | 3.9143 token/s | 3.9465 token/s | 416832 cycle | 55.28 s |

范围低速端分别为 7.6989/7.8364、3.8155/3.8490 token/s（当前/候选）。这些是工程筛选
边界，不是置信区间，也未覆盖全部 CPU/frontend 行为。候选事件审计仍为 false，没有输出
部署 IR。保守足迹和未证明的引擎顺序可能使审计过严；不能仅据此断言既有程序存在竞态。

实际历史 1024 的候选服务量为 DMA **25,272,430**、Matrix **21,561,536**、Complex
**12,067,526** 周期。前两者分别单独超过 20M 总预算，故即使完全自由重排也不能达成
10 token/s；此外还有真实依赖，服务量下界不能代替关键路径。仅让 Complex 与 Matrix
重叠也无法消除这个容量缺口。

该历史的有效 DDR 读取为 278,208,448 B，写回 12288 B，32 B/cycle、80% 假设效率下下界
约 **10,867,998 cycle**，低于 20M。10 token/s 对应有效数据约 2.78 GB/s、原始 6.4 GB/s
的 43.5%；不能把“必须90%原始DDR忙碌”当成这个流量合同下的必要条件。当前更大的缺口
在内部搬运、量化/输出服务和依赖间隙。该流量下界仍不计指令、descriptor 与 CPU 流量。

下一步有明确的必要门槛：DMA 服务至少缩短 5.27M、Matrix 至少缩短 1.56M 周期，才使
它们各自低于 20M；这仍不是充分条件。重点依次为通用分块转置的连续读写、私有分组任务的
下一组操作数预取及 profile/输出重叠、独立 head 的 Complex 交错和已编码事件的窗口调度。
每一步都必须重跑同一小型探针，而不是改小估计器常数宣称达标。

机器可读汇总为 `data/npu_throughput_iteration_20261026.json`；远端完整报告为
`/tmp/npu_quick_estimate_20261026/latest_chunk32_ctx30.json` 与
`latest_chunk128_ctx1024.json`。**本轮尚未估计或实测达到10 token/s。**

## 2026-10-26：16-lane PV反例与等待分类

在独立冻结工作树中将 PV 扩成 16 lane、256-bit value 读取，运行相同全 Complex 数值测试。
测试通过，但 128-row INIT 为 2845→2836、UPDATE 为 3206→3192 cycle，改善不足0.5%。
该实验没有进入生产 RTL，也没有修改 SoC 或 CPU/CModel 的数值合同。

加入仿真专用等待计数，在另一个相同128-row样本上得到：

| PV lane数 | INIT周期 | 向量发射拍 | 分子RAW等待 | FMA接口反压 | SUM在途拍 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 2824 | 1024 | 762 | 0 | 1016 |
| 16 | 2816 | 512 | 1266 | 0 | 1016 |

发射拍减少512，RAW等待增加504；二者合计1786→1778，解释了为什么更宽计算几乎不提速。
这些类别可以重叠，不能相加充当总周期，也不能把 SUM 在途全部称为停机。反压刺激的另一个
样本中，8-lane value wait为286拍，16-lane为0，但RAW等待由485增至1128，仍未得到显著收益。

后续优先交错独立 head/上下文来隐藏反馈延迟，保持每个 head 内的 score 累加顺序；若改成
单 head 多份部分和再合并，则已改变FP32舍入次序，须同步CPU/CModel并通过精度门禁，不能
悄悄替换。对应证据为远端 `pv8_wait_profile.log`、`pv16_test.log`、`pv16_supervisor.log`，
原型脚本保存在同目录 `incoming/run_pv16_prototype.sh`，不列入生产 RTL 源表。

## 2026-10-26 续测：真实 bank 转置流水与重新采样

实现提交 `5428910` 将 L1 INT16 转置改成两项 tile FIFO 的读写重叠流水；完整数值与错误
验证见 [DMA L1 转置流水验证](DMA_L1转置流水验证_20261026.md)。本轮没有增加物理 Matrix
PE 或改变指令及量化数值合同。

新的 SoC 短程探针使用 128 物理 PE、8PV lane、256-bit AXI、2 MiB L1、200MHz、DDR 时序、
零预置 KV 与真实 ChatML“你好”，运行两线程，主动在 3M 周期限制退出。所有已采样任务状态
为成功；本探针不输出完整回答，不作为首 token/语义验收。构建前后源文件 SHA 一致，
manifest 与二进制 hash 保存在远端 `quick_estimate_20261026/soc_transpose_build.manifest.json`。

规范化成本键升级为 v5：转置增加目标行步长、源/目标内维步长，避免同逻辑尺寸但不同 bank
冲突的任务错误复用成本。省略的内维步长与显式 dtype 步长规范化为同一合同。未覆盖形状
仅由完成逐字节检查的真实 bank 测试补充；故意限速样本不进入普通服务表。远端18项估计器
测试通过。默认 Make 前端改用 `data/npu_task_service_vu13p_transpose_20261026.json`。

| 实际历史 / 固定程序分块 | 前轮当前程序估计 | 本轮当前程序估计 | 本轮重排候选估计 |
| --- | ---: | ---: | ---: |
| 30 / chunk32 | 8.132669 token/s | **8.254872 token/s**（24,228,116周期） | 8.399379 token/s |
| 1024 / chunk128 | 3.914312 token/s | **5.069140 token/s**（39,454,428周期） | 5.123266 token/s |

这是给定有效历史的一次 decode 图估计，**不是完整对话实测**；32K 仍是容量。两种重排候选
的跨引擎 event 合同审计仍失败，均未导出部署，不把候选数字冒充当前已运行程序。
当前程序的工程低速端分别为 7.808246、4.904670 token/s，不构成统计置信区间。
每次分析耗时约44～45s，避免为每个调度候选跑完整长对话。

1024 历史的估计服务总量：DMA 13,632,670、Matrix 21,561,104、Complex 12,067,526周期。
DMA 前轮为25,272,430，下降主要来自3072条转置的4230→441；DDR数据字节数并未同等下降。
200MHz、10token/s 的单 token 总预算只有20M周期，**Matrix 单引擎服务本身已经超过预算**，
所以再增加窗口重排也不可能单独达标；另一方面，图上耗时39.45M也远高于三引擎服务下限，
说明依赖与调度的串行部分仍需改善。

四→八路分组缩放的真实任务仅229→227、904→896，暂不正式翻倍；详见
[分组缩放并行度实验](分组缩放并行度实验_20261026.md)。后续优先解决Matrix组间装载/profile
与计算的重叠，以及独立attention头的PV交错供给，而不是用更高峰值MAC替代服务周期分析。
本轮成本表尚不包含提交 `d0a744d` 新增的RMS_A8操作数寄存级（行级约多两拍），不能宣称
该表完整标定了此后所有RTL改动。

机器数据为 `data/npu_transpose_iteration_20261026.json`；远端完整报告在
`/tmp/npu_dma_transpose_20261026/latest_chunk32_ctx30.json`、`latest_chunk128_ctx1024.json`。
SoC采样日志：`/media/proj_tmp/Transformer_NPU/.work/logs/quick_estimate_20261026/` 下
`soc_transpose_nihao_20261026.sim.log`，保留 `.stdout/.stderr/.exit` 与冻结构建 manifest。
