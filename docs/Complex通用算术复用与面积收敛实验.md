# Complex Online PV：四逻辑端口复用两物理 FMA 的待验证候选

2026-10-08。当前基线是同源、综合前 120 MHz 约束的通用 Complex：60,975 LUT；Matrix 当前 53,112 LUT，两者资源预算和仍为 114,087 LUT，超过 70,000，尚未满足目标。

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

当前远端同步/连接超时，候选没有上传、编译、仿真或综合，生产 RTL 未改。已启动本地轻量连接重试进程，恢复连接后仅向远端上传冻结源文件并启动实验；不会在本地编译。远端以原子 launch lock 防止连接观察超时造成重复启动。`candidate_manifest.json` 固定本地源身份，`run_experiment.sh` 提供完整远端命令；任何 positive 结论须以后产生的实际 log 支持。

实验目录 `.work/complex_pair_share_20261008/`。远端预定主日志 `experiment.log`，独立协议回归 `pair.run.log`，完整 A/B `baseline.run.log` / `candidate.run.log`，综合 `candidate_ooc/utilization.rpt` / `timing.rpt`。本地连接重试日志 `retry_remote.log`。这些路径的存在或计划不是回归通过的证明，需读取真实退出状态和日志。
