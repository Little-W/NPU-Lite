# Complex Online PV：共享算术、状态向量流水与面积性能实验

2026-10-08。当前基线是同源、综合前 120 MHz 约束的通用 Complex：60,975 LUT；Matrix 当前 53,112 LUT，两者资源预算和仍为 114,087 LUT，超过当前 80,000 上限（旧预算为 70,000），尚未满足目标。

候选保留通用 opcode、FP32/FP16、量化和归约格式；仅把 Online Softmax/PV 的四个逻辑 FP32 FMA 端口分两拍映射到现有 mixed FMA0/1，移除独立 online FMA2/3。普通 FP32 双 lane / FP16 八 lane 吞吐不改。被删除两个算术实例的层级面积之和约 2,405 LUT，不包含新仲裁/存储/布线代价，不能当成最终节省量。

## 数值与握手合同

一次只接受四路齐全的 logical quad；一个寄存 quad 分发两对。物理 tag 低六位为原 tag，第六位记录 pair phase。两个物理响应均有效才消费，phase0 保存在两个 64-bit 结果寄存器，phase1 与它合并后四路原子退休。下游停止时，phase1 物理响应和 phase0 缓存同时保持，不能提前丢掉一半结果。此模块不执行数值运算，不改舍入次序。它只适用于四端口原子发射客户端，不能作为任意四路独立 valid 的仲裁器。

共享 scalar math 仍有优先级，vector outstanding 排空后才切换；计数从四位扩大到六位，覆盖双 pair 发射时的在途记录。task idle 清空私有状态。清空时物理流水/响应 FIFO 必须一起清空，不能只清空 join 缓存。

## 测量门槛

1. 随机独立物理 ready、独立响应延迟、下游四路停顿：96 quads/192 pairs 的 operand/tag/order scoreboard。
2. 冻结的 baseline 和 candidate 运行同一完整 Complex engine TB；Online INIT/FINAL 单独计时，其他任务周期/输出不得因共享改变。
3. 进一步覆盖 Online UPDATE、INT16、实际多 outstanding L1、故障和排空；叶模块使用四物理 FMA 的旧测试不能证明顶层新映射。
4. 通用 OOC 22 个源文件记录 hash，120 MHz clock/uncertainty 在 synthesis 前注入；比较 LUT/FF/DSP/BRAM 与 setup/hold。不得用 profile 裁剪替代一般性面积结果。
5. 在线向量峰值从四 FP32/cycle 降至二；必须报告这个削减，完整模型周期收益没有测量前不能称无性能损失。先对比 vector active 窗口、scalar EXP/RECIP、L1 active 和 task 全周期，再决定是否合入。

远端连接恢复后，冻结候选已完成协议、完整 engine A/B 和首次通用 OOC。原数值修复 `e5b285c`、共享算术 `5ebb7d4`、状态向量流水 `29831d9` 与物理beat缓存修复 `535c116` 已分别合入生产。`candidate_manifest.json` 固定首次源身份，`run_experiment.sh` 提供远端命令。后续修复采用独立 snapshot 与日志，避免覆盖首次综合证据。

实验目录 `.work/complex_pair_share_20261008/`。远端预定主日志 `experiment.log`，独立协议回归 `pair.run.log`，完整 A/B `baseline.run.log` / `candidate.run.log`，综合 `candidate_ooc/utilization.rpt` / `timing.rpt`。本地连接重试日志 `retry_remote.log`。这些路径的存在或计划不是回归通过的证明，需读取真实退出状态和日志。


## 第一轮结果及失败隔离

首次候选为 **58,704 LUT、36,855 FF**，比 60,975 LUT 少 2,271（3.72%）；120 MHz setup WNS **+0.063 ns**、hold WHS **−0.052 ns/205 endpoints**。setup 为正不等于时序完整通过；这份报告来自握手修复前的冻结源，不能当作最终生产面积。

原有 engine 回归与随机协议检查通过，但全 64-lane、非均匀、单元素 INT16 UPDATE 暴露了三项失败：

- 原生产及候选均会在单元素尾片读取尚未提交的 chunk max；UPDATE 后续 lane 错用上一 math_result 缩放。已以 `old_scale` 和最后 score drain 修复，独立生产算术结构回归通过并提交 `e5b285c`。
- 候选的两物理 FMA 引入 issue 停顿，原 PV bank 读地址仍提前前进，导致跳过列。改成仅在 `vec_fma_all_ready` 的接受周期读取下一组，寄存 RAM 输出在停顿期间保持。
- 初次均匀 value TB 只看首 lane，不能识别跳列。新门禁独立检查所有 64 lane，并保留失败日志；不能用该旧测试证明候选可部署。

`baseline.handshake.run.log` 与 `candidate.handshake.run.log` 两者通过全部 engine 回归及解析 oracle：score=0，V0=lane−32，V1=lane+32，FINAL=lane。FP32 两 score 的全 64-lane 结果同样通过。修复后基线/共享候选周期：FP32 INIT 1,477/1,545，INT16 INIT 827/861，INT16 UPDATE 2,743/2,777，FINAL 1,946/1,946。共享本身减少面积但略增加局部延迟，不能称吞吐无损。修复后的独立 `validated_snapshot` 重新综合为 **58,702 LUT、36,858 FF、84 DSP、12 BRAM tile、466 LUTRAM**；120 MHz setup +0.063 ns、hold −0.052 ns/205 endpoints。22 源 hash 与生产一致，该共享/握手里程碑已提交 `5ebb7d4`。

随后新增流水候选：将 UPDATE/FINAL 旧 numerator 装入已有四 bank PV buffer，复用同一 vector MUL 作 max correction 或 reciprocal multiply，再写回 lane-num bank，取消每次64个scalar request/response。FINAL复用原同步RAM输出准备/WR_NUM流，保持64个输出及状态记录合同。不新增算术lane、模型专用opcode或大LUTRAM；移除不再可达的scalar缩放状态与寄存器。

`candidate.pipeline_final.run.log` 已通过完整engine、全64-lane均匀score/非均匀value、INIT/UPDATE/FINAL，以及score最大值由0增为ln(2)的独立解析oracle。后者将旧状态权重缩为约1/2，oracle `(0.5*old+new)/1.5`，全64 lane绝对误差≤0.001；不能仅用旧scale=1验证乘法。两物理流水版本INT16 UPDATE为1,484、FINAL655，相对修复后四FMA基线2,743/1,946分别−45.90%/−66.34%。普通已有指令周期相同。它是单L1 BFM微基准，完整DDR token未测；`pipeline_snapshot` 通用OOC为58,547 LUT，最终缓存修复版报告如下。

CModel Online PV仍为粗粒度`cme_lanes`/pipeline估计，不是上述RTL微状态/读握手逐拍模型。没有据此降低CModel token周期或宣布2.7token/s；完整模型性能须经同一包DDR-timed SoC验证。


## 最终缓存修复版与128-score性能边界

叶模块4字节对齐state的numerator缓存改按物理64-bit beat命中，半字选择跟随地址bit2；原scalar和新vector结构的既有叶模块128-score、尾片、非对齐用例均通过。最终生产与综合22源hash全相同：`cache_production_match.json`。generic最终 **58,583 LUT、36,824 FF、84 DSP、12 BRAM tile、466 LUTRAM**，相对60,975减2,392（3.92%）。120MHz setup **+0.062ns/TNS0**，hold **−0.052ns/205 endpoints/THS−3.879ns**；仍未完整时序闭合。Matrix+Complex OOC预算和111,695，高于80,000，本轮不是面积目标完成。

| 同源L1 BFM任务 | 原四FMA、数值/缓存已修复 | 共享两FMA、状态向量流水 | 周期变化 |
| --- | ---: | ---: | ---: |
| 单score INT16 INIT | 827 | 861 | +4.11% |
| 单score INT16 UPDATE | 2,743 | 1,484 | −45.90% |
| FINAL | 1,946 | 655 | −66.34% |
| 128-score INIT | 79,376 | 83,728 | +5.48% |
| 128-score UPDATE | 81,292 | 84,351 | +3.76% |
| 128-score INIT→UPDATE→FINAL | 162,614 | 168,734 | **+3.76%** |

128-score测试使用score=0、V[s,lane]=lane−32+(s mod 8)，两次分片后FINAL全64 lane精确为lane−28.5。两结构均通过，测试没有只检查首lane。INIT的4,096 logical quad、2,560 scalar issues不变；UPDATE原结构4,096quad/2,644scalar，新结构4,112quad/2,580scalar（新增16quad替换64lane状态缩放）；FINAL原76scalar、新16quad/12scalar。这里统计issue次数，没有把scalar请求数当作其执行等待周期。

新INIT的8,192个物理pair发射相对于83,728总周期，比例约9.78%；这只是pair发射周期/完整任务的结构指标，不等同于累积在途FMA活跃率，也不能表示DDR饱和。随机/稳态接口192pairs/194cycles表明共享器本身可连续发射，但score读取、EXP标量计算与PV读取的串行组织没有让它持续满载。因此**共享算术本身是有约3.8%长切片延迟代价的面积取舍**；后续要流水这些供给阶段、与无关Matrix tile重叠，不应把单score UPDATE加速推广为完整token加速。

完整实验全部在远端执行。结果：`cache_final.exit=0`、`long128.launch.log`两variant TEST_PASS；原始日志`{scalar,candidate}.long128.run.log`、`candidate.cache_final.run.log`、`leaf_cache_{validated_snapshot,pipeline_snapshot}.run.log`，综合`cache_ooc/`与本地小报告副本`cache_reports/`。未做同包DDR完整token新旧A/B；2token/s、DDR90%、全任务PE95%仍待验证。


## 四bank小查找表与请求地址流水补充

2026-10-08的新通用实验把controller内256-byte表提取为四单写bank，保持九异步读、byte构建和word预加载。拆掉原多写FF表后，slow controller从17,089 LUT降至最终8,838。表自身767 LUT（其中432为浅LUTRAM）、0 FF，逻辑容量256 B；其它大容量缓存仍使用BRAM。没有减少lane或裁剪Norm/Softmax/FP16通用能力。

第一候选50,279 LUT，但120MHz setup−0.366ns，最差是Online PV组合地址/cache-hit/request-FIFO反馈，故未直接合入。改为numerator物理地址寄存步进后，最终 **50,193 LUT、34,785 FF、84 DSP、12 BRAM tile、898 LUTRAM**；120MHz setup **+0.455ns/TNS0**，hold−0.052ns/205 endpoints仍失败。对生产58,583减8,390（14.32%），同一engine TB37条周期/结果记录相同，128-score三任务仍83,728/84,351/655。新增四bankunit74,304比较、1/9端口lint及请求反压1,745周期保持检查通过。

最终23源hash与生产一致，完整证据在`.work/complex_lut_banks_20261008/`：`reports/`为负setup第一版、`pointer_reports/`为最终版，`pointer_cycle_comparison.json`、`production_match.json`、`pointer.stall.backpressure.run.log`。Matrix+Complex OOC预算和103,305，续跑70,000目标仍未达成；不是SoC同次综合，不宣称2token/s或整个token的利用率已通过。


## 拍内并行与寄存抽取的最终取舍

后续供给实验保持上述两物理FMA，只消除value每lane的缓存握手：一拍最多四INT16/two FP32码字写入四独立bank。首次保留旧value cache的分支在叶模块半拍起点错读且setup−1.279ns，判负；删除cache后功能通过、50,656LUT/setup+0.256ns。再将字节抽取寄存后转换，得到 **50,297LUT/34,793FF/84DSP/12BRAM、setup+0.455ns、hold−0.052ns/205端点**。它相对50,193基线多104LUT，但比无寄存并行版少359，选择寄存版。不是新的单独面积节省。

| 128-score INT16任务 | 供给基线 | 寄存整拍供给 | 变化 |
| --- | ---: | ---: | ---: |
| INIT | 83,728 | 73,488 | −12.23% |
| UPDATE | 84,351 | 74,111 | −12.14% |
| FINAL | 655 | 655 | 不变 |
| 合计 | 168,734 | 148,254 | −12.14% |

engine所有检查通过，33周期计数仅7条Online改变；四bank/部分拍/INT16极值及六位指数端点独立literal oracle普通、反压均通过，反压4,461周期。公开ISA对齐未放宽。23源hash与综合一致，`.work/complex_value_beat_20261008/pipeline_reports/`及`production_match.json`保留最终证明。对当前矩阵预算和为103,409LUT，未满足70k。该微基准不代表SoC真实DDR利用率/2token/s；CModel Online的粗粒度时序还未准确对应此逐score流水。
