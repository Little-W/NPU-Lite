# Matrix 与 Complex 吞吐剖析记录

## 2026-10-23：区分算术峰值、服务周期与全局重叠

设计推导与优化优先级见[吞吐匹配分析](../Matrix与Complex吞吐匹配分析.md)。
本轮先做测量，不通过更换数值近似、归约顺序或减少数据检查来获取加速结论。

### SoC 前缀观察

远端`ua437-tcp-relay`的工程路径为`/media/proj_tmp/Transformer_NPU`，日志目录为
`.work/logs/vu13p_timing_20261023/`。分析对象及冻结观察结果：

- `soc_norm_dependency_full_nihao.sim.log`：350,000,000周期；对应`.balance.json`。
- `soc_mv_fifo_nihao.sim.log`：380,000,000周期；对应`.balance.json`。
- `soc_l1_ingress_chat_20261023_2026.sim.log`：9,000,000周期；对应`.balance.json`。

工具在远端运行，例如：

```bash
python3 soc/tools/analyze_npu_engine_balance.py \
  .work/logs/vu13p_timing_20261023/soc_l1_ingress_chat_20261023_2026.sim.log \
  --axi-width 256 --clock-mhz 200 \
  --output .work/logs/vu13p_timing_20261023/soc_l1_ingress_chat_20261023_2026.balance.json
```

JSON将活动、交集、互斥分区和嵌套阶段分别列出；按实际AXI位宽换算，不再使用固定
64-bit带宽。尚未出现TURN_END时不输出完成token/s，不把INPUT_READY当回答token。
重复UART token/回合记录去重；遇到进度计数回绕/重启、非法交集时拒绝计算；读取
运行中文件时忽略未写完整的末行。六项远端单元测试全部通过。

### 完整 Complex 微基准

公开`complex-throughput`目标漏列`npu_numeric_monitor`源文件，首次重建在elaboration
时失败。本轮补齐源清单。远端Clang配合系统GCC15头文件还需要显式`-std=c++20`，
第二次构建因未设置该参数失败；补齐后完整Complex无停顿和`+stall`两轮均通过。
没有跳过numeric monitor或移除数值断言。

新增仿真专用`npu_complex_online_pipeline_monitor.sv`，bind到Online模块：按18种互斥
状态计数，并独立统计数学context、向量发射元素、L1读写和并行V预取。监控不进入
生产RTL文件表、不增加FPGA资源。首个夹具误用了不存在的`length_q`，改为真实输入
`length_i`后重新构建；最终只接受修复后的完整结果。

最终日志：`complex_throughput_profile_v3.log`；精简记录及完整原日志SHA-256位于
`complex_throughput_service_demand.json`。其两次`tb_npu_complex_engine PASS`分别
对应正常和带停顿运行。无停顿的128-score INIT_UPDATE记录：

```text
total=56205 math_rsp=48512 vector_prime=128 vector_issue=3968 vector_wait=2304
vector_elements=8192 scalar_math_requests=384 l1_reads=2112 l1_writes=67
concurrent_prefetch_cycles=49024
exp_wait=43648 sub_wait=2432 sum_add_wait=2432
```

外层计时56208周期，内部状态统计相差3周期，未把二者混为同一分母。EXP等待约77.66%，
不是“FMA PE太少”的直接证据。UPDATE为56810周期，FINAL为642周期；带停顿分别
为56235/56846/665周期。长任务FP32/FP16 FMA为1566/799周期，且逐项检查输出。

新SoC chat继续真实prefill，不因本轮组件测试重启、改包或装载固定KV。当前尚无
完整回答回合和10 tokens/s实测通过结论。1024-MAC组件也尚未替换当前SoC的128-MAC
阵列；分析报告已分别说明这两种配置。

### 独立源码与单文件对照

暂存树`6d296e67d077650a2c0d88d75fe22a4d14ff680c`仅打包RTL到独立目录，tar
SHA-256=`8b4d8a6e968b1c04c8fa8cd6c6b862cf6520506bc3ca53b7c47f0d82ee453ee9`。
`complex_throughput_indexed.log`从该目录重建，完整Complex正常/带停顿均通过。
它不包含未提交的integer argmax或算术fabric变更，因此其Online周期与当前工作树不同：
无停顿INIT/UPDATE/FINAL为42128/42631/598。

进一步执行严格单文件A/B：其他全部使用当前工作树，只把fabric源替换为HEAD版本，
结果同样为42128/42631/598，完整数据与停顿检查通过，日志`complex_scalar_add_ab.log`。
该版本有独立共享标量ADD，工作树版本把ADD/SUB并入较深的FMA；对应每score EXP等待
253→341，SUB与ADD各8→19周期。尚未把这个候选复制回生产，也未混入其他人的未提交
修改；后续需要用实际综合成本评价恢复共享标量ADD的收益。
