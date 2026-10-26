# NPU 短程性能估计与窗口调度设计

## 1. 用途和验收边界

本流程用于筛选指令调度、分块大小与计算供给方案。输入是编译器实际导出的
`.npuasm.json` 和少量 RTL 服务周期样本，不需要重新运行完整对话才能比较候选。
只有候选通过筛选后，才进行完整模型的数值、UART 文本、DDR 时序和 FPGA 时序验收。

估计对象是**给定实际历史长度时的一次 decode**。32K 是 KV 容量配置，不能将其直接当成
每次 decode 要处理的有效历史长度。首轮真实 prefill、自由采样的语义以及长对话记忆不在
该估计器的验收范围内。估计达到目标也不会把 `hardware_target_verified` 或
`semantic_acceptance` 改成真。

当前成本表对应 VU13P、200 MHz、128 个物理 PE、W4A8 峰值 1024 MAC/cycle、8-lane
online PV、256-bit NPU/系统 AXI、2 MiB L1。使用成本表时校验硬件配置与时钟，不能把较宽
总线或较多 lane 的样本直接套用到小配置。CPU/UART 尾部仍是显式假设，需要用完整输出
端点进一步校准。

## 2. 采样接口与形状分类

SoC testbench 可选启用 `NPU_TASK_COST_TELEMETRY`。监视器记录一次引擎任务的接受握手
到完成握手，包含该引擎内部的 L1 等待，不包含接受之前的 descriptor fetch 和调度等待。
监视器只参与仿真，不加入综合源表；每个原始形状最多输出八个成功样本。错误仍由原有
testbench 处理，不能把错误完成当作性能样本。

服务成本不能只用 `M×N×K / 峰值 MAC` 推导，至少区分：

| 路径 | 成本键中的关键字段 |
| --- | --- |
| Matrix group requant | rows、N、K、tile columns、total tiles、ACCUM/REDUCE/FINAL、first/last |
| Direct GEMM | M/N/K、A/B dtype、compact A/C、accumulate、原生 header 路径位 |
| Complex ACT | dtype、长度、slice role、冷 SiLU 与缓存流式 SiLU |
| Online Softmax/PV | dtype、有效行数、INIT/UPDATE/FINAL，FINAL 只访问固定 64-lane 状态 |
| DMA | opcode、源/目标空间与 dtype、字节数、段数/段长/步长、转置形状/行步长 |

`SOC_TASK_COST key_version=2` 额外保留 Direct header 的零/非零 user tag 区别。
旧 v1 样本缺少这个判别，解析器拒绝用其校准 Direct，防止混淆原生窄入口与宽 tile 入口。
规范化成本键版本为 `feature_key_version=5`，另区分 DMA 源/目标的八字节对齐偏移。
PACK 的 64×128 字节与 128×64 字节即使
总字节数相同也不是同形状；TRANSPOSE 也必须区分源/目标行步长及内维步长，省略的内维步长
按 dtype 规范化，不能把不同 bank 行为套用同一个成本。旧成本表需要从原始 trace 重建，
不能直接按新解释读取旧元组。
Online PV 的 `0xac` 是压缩在线元数据，其中 INT16 的有效行数为低七位加一；这里不能
按普通 Complex 的 slice role 解析。循环后续迭代也必须按 UPDATE 成本计费。

规范化成本表保存原始成功周期列表、二进制 SHA-256、源文件稳定性 manifest 的 SHA-256
和硬件配置。优先使用 SoC 样本。独立 RTL 测试仅补充未覆盖的 PV、已完成全数据检查的真实
bank PACK/SPLIT/TRANSPOSE 形状，并保留其来源；故意施加外部停顿的单元测试只用于功能压力，
不填入普通服务表。
不能用无竞争的单元测试覆盖 SoC 已经测得的等待周期。

## 3. 周期和流量模型

对于成本键 \(h_i\)，样本充分时分别使用观测最小值、中位数和最大值。缺失形状使用明确的
解析成本，并给出 0.85/1/1.25 的工程筛选范围；这不是统计置信区间。PV 在两端有效行数都有
样本时可以线性插值，但仍归入推算形状，不冒充完整同形状实测。

有效 DDR 数据下界为

\[
T_{DDR}=\left\lceil\frac{B_{read}+B_{write}}{W\eta}\right\rceil,
\]

其中 \(W\) 为每拍字节数，\(\eta\) 为显式设定的带宽效率。同一物理 DDR 数据通道需要转换
读写方向，不能因为 AXI 的读写通道独立就把两个方向各算一遍满带宽。当前下界不计额外指令、
descriptor 和 CPU 总线流量，不能代替完整 DDR 模型。

有界任务图给出 \(T_{graph}\) 后，单 token 完整文本的保守延迟估计为

\[
\hat T=\max(T_{graph},T_{DDR})+T_{CPU,tail}
+\left\lceil\frac{10b f}{baud}\right\rceil,
\qquad \hat r=\frac{f}{\hat T}.
\]

这里 \(b\) 是每 token 的假设输出字节数，UART 按 8N1 计十个传输位。默认 CPU 尾部 50,000
周期、8 byte/token、115200 baud，均在 JSON 中标成未校准假设。持续发送可与下一次推理
重叠，因此逐 token 加上全部 UART 尾部是保守处理；完整多 token 测试应只按实际最后一个
字符的完成时间结算，不能将此近似当成 UART 的实测耗时。

200 MHz 下 10 token/s 的总预算为 **20,000,000 cycle/token**。报告同时输出各引擎服务
周期、Matrix/Complex 重叠周期、DDR 流量和算术理想周期，避免只报一个 token/s。

## 4. 有界调度与控制流

模型默认只有八个准入槽，输入每四拍一条、分派一拍。完成任务按程序顺序回收槽位，作为
保守的窗口占用近似。不同引擎各有一个串行服务资源；DMA 内部已经发生的读写重叠包含在
实测服务周期里，不虚构第二个 DMA 引擎。

依赖图保留显式 `depends_on`、同引擎顺序、RAW/WAR/WAW 和实际 ordered 边界。内存区域
按地址区间跟踪最后访问者；同一串行引擎的最新重叠访问可以传递约束更早访问，避免构造
全量二次方冲突图。未知的存储范围、未解析的 DDR 写基址以及跨 slice 状态归约保守地作为
筛选边界。Dynamic A8/RMS A8 的 M4TS 是读写状态，不能误判为只读参数。
Group requant 按 ACCUM/REDUCE/FINAL 分别建模：REDUCE 才发布外部 output scale；FINAL
只读取 packed shift，不再次改写外部 scale。集成硬件的私有部分和返回路径由
`target.matrix_result_transport=private_return` 声明，未声明时保留兼容 C scratch 冲突。
静态 QLT1 查表参数由参数镜像构建器声明 LUT 的真实读取范围，绑定指令字段的 SHA-256；
字段修改后旧声明失效并报错。该元数据只用于编译期内存依赖证明，不增加指令字或 RTL 访存。

`CONTEXT_PATCH` 与它的下一条命令保持相邻；`CONTEXT_GUARD` 的整个跳过范围也保持固定。
估计时按有效历史展开循环并执行 guard 的真实谓词，但不修改部署包为多 position 副本。
第一块 PV 为 INIT，后续块为 UPDATE，尾块按实际 valid length 计费。控制元数据的周期仍是
近似，分块越细时越需要补充 sequencer 微测试。
重排原子与完成屏障必须区分：PATCH/GUARD 自身不排空引擎，运行时只保留其到物理后继的
元数据顺序；LOOP END 的重放排空仍保留。ARGMAX 的内部切片状态只有在显式事件祖先已覆盖
前一切片、或真实 ordered 边界已完成时，才允许与无依赖的 Matrix/DMA 重叠。缺少证明则继续
保守截断，不能把 PARTIAL/FINAL 转成独立逐元素操作。

重排搜索比较关键路径、Matrix、Complex、DMA 四种优先顺序，再用相同的八槽模型评分。
`current_program_bounds` 保留相同实际历史下的原程序估计，`bounds` 是搜索候选估计；
`scheduling_cycle_saving` 才是只由重排产生的收益，不能把分块/硬件成本变化混算进去。
没有改善则保留原序。**估计器推导的内存边不等于硬件已有事件等待**：导出候选 IR 前还要
审计这些边是否已由显式事件/ordered 合同覆盖。覆盖不足时只保存分析报告，拒绝输出可部署
候选。它不能靠拓扑排序悄悄补上硬件根本没有实现的等待，也不自动移除 ordered 标志。
GQA 的局部 QK 图另外逐对证明包括同引擎在内的全部内存冲突，才允许解除该小区域中保守的
同引擎 FIFO 边。批量 M 行、整行 score 缓冲及最多两个事件等待见
[GQA 分块与跨引擎流水调度](NPU_GQA分块与跨引擎流水调度.md)。

## 5. 分块与并行的优化顺序

先区分“没有依赖”和“依赖已经完成”，再让窗口同时看见 Matrix 与 Complex。典型机会包括
gate requant/SiLU 与独立 up projection、上一结果的收尾与下一权重 DMA、不同 KV head 的 QK
与 online PV。若两条链共用 C scratch、参数槽、归约状态或 pending event，则需要先安排
独立缓冲及明确事件；仅把两个命令排在相邻位置不能证明可并行。

Attention 分块应比较 32/64/128 三种候选，至少覆盖 30、256、1024 三个有效历史点。小块减少
短前缀的填充搬运、转置和 QK，但会增加长历史下的循环控制、PV 状态读写及 INIT/UPDATE
开销。必须比较持久历史上的总成本，不能只根据短问候选一个全局块大小。

M=1 decode 的数据复用还受到物理供给限制。若每个新 W4 权重只服务一个激活，256-bit
DDR 每拍最多供给 64 个四位权重，对应 64 MAC/cycle；1024 MAC/cycle 阵列要在该外存带宽下
持续满载，需要约十六倍的权重复用。批量 prefill 可以利用 M 方向复用，单序列 decode 则
应优先降低 profile、装载、量化与输出间隙，不把低平均利用率直接解释为 PE 不够多。
报告中的 useful-MAC 占比是算法点积量相对理想峰值的归一化估计，不等同于 RTL 活跃 PE
计数器，也不证明工作期利用率达到 95%。

## 6. 使用方法

在主工程执行，计算会转到远端，不触发重新编译或完整仿真：

```bash
make npu-token-estimate \
  NPU_ESTIMATE_DOCUMENT=/远端路径/full-token.structure.npuasm.json \
  NPU_ESTIMATE_CONTEXT=1024
```

加入 `NPU_ESTIMATE_ARGS='--optimize'` 可搜索安全重排。默认报告在远端工程
`.work/npu_token_estimate.json`，可以用 `NPU_ESTIMATE_OUTPUT` 修改。原始 CLI 支持
`--cost-log`、`--fallback-cost-log`、`--calibration-manifest` 和 `--write-cost-profile`
创建新成本表；`--cost-profile` 用于复用现有表。
报告包含 `analysis_wall_seconds`，便于直接比较筛选耗时；流程不重新组装全部描述符，也不
物化模型权重。完整 IR 的组装及字节等价性只需在修改模型导出合同后单独验证。

成本表记录 `group_service_reference_cycles`。旧信用版本为 55，末拍预读版本为 54；默认
使用表中基准，已有实测收益不再重复从 ACCUM 周期扣除。
`--group-service-cycles` 不等于该表基准时，仅表示尚未实现的硬件供给情景。
报告会标记 `hardware_projection=true`；不能通过降低这个参数宣称 RTL 已经达到目标。
筛选保留的方案还必须通过真实数据微测试、编译事件合同、完整模型文本输出以及同约束
setup/hold 和布线检查。实验结果与证据路径集中记录在 `docs/logs/`，本设计说明不作为
逐次试验日志。

## 7. 从目标反推服务预算

`soc/tools/plan_npu_stage_budget.py` 读取已通过事件审计的固定程序和同一服务表，在八槽窗口、
相同依赖、相同 DDR 字节与 CPU/UART 尾部下，反推 Matrix 与 online PV 的完整任务周期预算：

```bash
python3 soc/tools/plan_npu_stage_budget.py \
  --document /远端路径/scheduled.json \
  --cost-profile /远端路径/task_service_profile.json \
  --context-tokens 1024 --target 10 --output /远端路径/stage_budget.json
```

运行位置仍为远端。`required_whole_task_fractions` 表示包括访存、反馈、准备和完成阶段的
完整任务期限。例如 Matrix=0.5 要求全任务周期减半，不能解释成增加一倍 PE 就自动实现。
该工具只作预算敏感度分析，不生成部署指令；`budget_only` 和 `hardware_projection` 固定为真，
`estimated_target_is_realized`、硬件及语义验收始终为假。DDR 下界和输出尾部不跟随计算阶段
缩小。新 RTL 达到相应形状的真实服务期限后，才允许重新采样并替换普通估计器的成本。
