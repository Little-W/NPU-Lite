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

## 2026-10-23：接入逐步RNE的EXP有效流

新增EXP范围约简、Horner单阶和整体有效流三个小模块。将已验证的八级FP32乘法器
从测试reference目录移动到公共arithmetic目录，算术没有重写，仅更新说明与源表；
测试和生产EXP共用同一子模块，不保留重复模块定义。新Horner保持乘法/加法两次RNE，
不是改变近似函数的fused Horner。数学sequencer在原调用栈中接入EXP，旧微程序可显式
关闭新路径作对照；默认开启。指令、描述符、量化profile、CPU驱动与数值函数不变。

远端`exp_pipeline_test.log`与公开`complex-exp-pipeline`目标，使用独立编译的CModel
`npu_exp_approx`生成65569个黄金输入/输出，再与RTL package参考及新流水作三方检查。
无停顿65569次发射跨度65569拍、总65689拍、首项延迟120拍；长反压总107389拍，
结果/tag保持。NaN、正负无穷、正负零、次正规数、±16的相邻ULP及范围约简边界均覆盖。
启动先写入不同tag域的64项请求，再clear并重新运行，禁止旧响应泄漏。

`complex_exp_integration.log`从更新后的公开源表重建：公开EXP测试、完整Complex
正常与`+stall`、输入缓存均通过，源文件前后SHA一致。Online无停顿128-score
INIT/UPDATE/FINAL从56208/56810/642变为28432/28817/642；带停顿为28455/28850/665。
INIT内部EXP等待43648→15872，其余SUB/ADD各2432仍未加速，未恢复私有标量ADD候选。
`math_exp_dispatch.log`覆盖复合函数调用，87项数学参考通过。

`complex_exp_ooc.log`为实际VU13P、5ns/.2ns/1ns IO、两线程独立OOC。综合10811 LUT、
12039 FF、20 DSP，无LUT RAM/BRAM，setup=+1.795ns、hold=-0.123ns。实现仍在运行，
未以综合setup代替完整setup/hold和布线验收。

独立暂存树`4488186d678b442a8c189531a4911e1301bf117c`同时归档RTL与CModel黄金函数，
tar SHA-256=`9564d407310784e78652e1440f4041e9d2c2d3873c90f76eae1184927816fd4c`。
`exp_indexed.log`从独立目录通过公开EXP、完整Complex正常/停顿及输入缓存，最后输出
`EXP_INDEXED_ALL_PASS`。它保留提交版独立标量ADD，Online无停顿为25616/25990/598，
对应原同配置42128/42631/598；不与工作树“ADD复用FMA”的28432结果混称同一配置。
新模块分别50/33/92行；sequencer去除注释和空行后988行，未超过1000行限制。

独立EXP布局后setup=-0.294ns、hold=-2.870ns，不能当物理通过。最差setup来自
`u_reduce/u_log2e/v2_q_reg`到抽象`s_ready_o`输出，数据延迟0.498ns、时钟偏斜-3.561ns；
最差hold来自抽象`clear_i`到Horner有效位，数据延迟0.070ns、时钟偏斜+3.670ns。
实现仍在按既有IO预算修复，未增加时序例外，也未把端口上下文问题当成自动通过。

### 86M周期快照与完整SoC接入任务

固定原L1入口版本到86M周期，快照保存在下文相同日志目录的
`soc_l1_ingress_86m.snapshot.log`，SHA-256为
`4f2e435f555af9b7a296eb1e1694b47e3d5a51c4323d48696e679d3acbaad83c`。
同目录`soc_l1_ingress_86m.balance.json`记录互斥Matrix/Complex分区以及DMA重叠：
仅Matrix57.71%、仅Complex13.00%、共同活动0.88%、两者均不活动28.41%；DMA活动
60.83%，DDR读beat占用19.98%。其中L1→L1普通复制24,321,705周期，占全区间28.28%，
不能解释为外存忙。分析工具补充本地复制分母，远端7项测试通过；未用CPU退休指令
估算CPU独占周期，也未把未结束prefill当作生成token。

EXP实现提交`1bcc1bb`后，在远端直接同步工程源文件，重新构建独立SoC对话任务：
`soc_exp_pipeline_chat_20261023_2150`。32路构建、2路仿真、200MHz、NPU/系统AXI256、
DDR时序开启；32K容量、初始KV全零，三轮输入使用
`compiler/tests/data/qwen25_open_three_turn_zh.txt`，每轮最多341 token。
沿用现有远端840,965,568-byte包，SHA-256为
`ba5dc1c8c9b718d33bc5ae4fe1ec4295ddd7002f56fc1885f7a8d9f29e7e3a0b`，
没有重新上传模型或装载固定前缀KV。底层图仍为NPU argmax诊断，不能当作官方sampling
语义验收。当前SoC阵列也仍为128 W4A8 MAC/拍，1024 tile尚未整合。

日志前缀位于远端`/media/proj_tmp/Transformer_NPU/.work/logs/vu13p_timing_20261023/`：
`soc_exp_pipeline_chat_20261023_2150.stdout`只显示对话界面；`.sim.log`保存UART控制
记录及性能计数；`.build.log`为构建和进程退出；`.manifest.json`保存完整源SHA与配置，
并已验证构建前后源文件一致。旧仿真保留，不用重启丢弃其诊断进度。
21:50实测新进程PID3604458，已出现32K `CHAT_READY`与`INPUT_READY index=0`；
进度从1M增到2M周期，后者host wall127.726秒，`program_error_status=0`，尚无生成
回答token。确认启动不等于对话语义或10 tokens/s验收完成。

## 2026-10-23：Online 权重连续生成并共享 EXP

新增68行的`npu_complex_math_dispatch`，标量recipe与连续SUB→EXP共用一条EXP。
数学sequencer可选择外置EXP，默认独立实例仍保留内置流水；生产datapath切换为共享
调度器。内部选择值13不是ISA opcode，未改变部署包、CPU驱动或量化数学合同。
Online最大值扫描同步写入128×32 score RAM；扫描后连续生成有效权重，写入独立
128×32 weight RAM；两者均使用`npu_sync_sdp_ram`并强制BRAM，不复位数据阵列。
sum、旧分子重缩放、各score的FMA更新和FINAL顺序均不改变。

远端`complex_weight_stream.log`覆盖原EXP黄金数据、完整Complex正常/停顿、输入缓存
以及Online叶级测试，最终`COMPLEX_WEIGHT_STREAM_ALL_PASS`。工作树（标量ADD复用
FMA）完整Complex的128-score INT16 INIT/UPDATE/FINAL无停顿为15726/16111/642拍，
带停顿15787/16182/663；前一版同工作树为28432/28817/642。128项权重的批流253拍，
INIT内部15723拍中，V完成等待5760、向量prime/issue/wait6400、sum ADD等待2432。
V预取活跃8320拍与数学部分重叠，不能再加到总周期。

`complex_math_stream_dispatch.log`对1029次连续与标量操作交替、长反压、在途复位
全部通过；无停顿第一个512项请求跨度512拍，整套1908拍，停顿2668拍。
`math_weight_dispatch.log`保留全部87项数学参考，通过Sigmoid/SiLU等复合函数检查。

`complex_weight_equivalence.log`只切换`ENABLE_WEIGHT_STREAM`，其他源码与共享双物理
FMA设置相同。正常和停顿两组均逐字比较3546次L1提交写，以及55项包含status/fault/
progress的完成记录，全部相同。数据含非均匀FP32 score/V、37/127/128长度、最大值增长、
INT16符号/指数、半拍对齐和FMA消去。叶级FP32 V读量更大，其长128任务从28109/28491
降至23819/24201，改善约15%，不冒称所有数据格式都改善44.69%。完整对照在远端
`/tmp/npu_goal_20261023/weight_equivalence/{0,1}.{normal,stall}.log`。

暂存RTL树`87737d8d997eeaa36dcfd1ce374e11cbcb5971a9`的独立归档SHA-256为
`d3f8c54cedca41808291a75d85e827750f9cd55389a08063bcaa4c501799f2e3`。
`complex_weight_indexed.log`从该归档重建公开math-dispatch、完整Complex与输入缓存，
最终`WEIGHT_INDEXED_ALL_PASS`。它不包含未提交的integer argmax或ADD fabric改变：
无停顿15726/16100/598，停顿15787/16169/622。两配置INIT相同，说明新路径下分母ADD
延迟已被V预取覆盖，不能继续按旧EXP recipe的25%差异估算恢复独立ADD的收益。
随后只给测试数据生成的整数转换补充显式位宽，生产算术与控制不变；最终公开调度测试
另存`complex_math_stream_dispatch_final.log`。

EXP旧独立OOC进程3590438仍在布线hold修复，不因观察无新行而重启。
`complex_exp_internal_place.log`读取其布局DCP，内部reg→reg setup最差+1.067ns，
hold最差-0.345ns；顶层端口的setup/hold仍失败，不能视为200MHz物理通过。
完整Complex generic综合首次因源表缺失`npu_rtl_pkg`而失败，已补入真实数值诊断包；
同一200MHz/.2ns、VU13P、2线程重跑为`complex_weight_generic_ooc_v2.log`，保留全部
通用功能，不使用模型专属裁剪。综合与后续物理时序尚待最终报告。

### 共享权重流版本的SoC任务

功能优化提交`cdbbdc8`后，远端新增`run_soc_weight_stream_chat.sh`独立任务：监督进程
3616121、实际仿真3617054，22:18:12开始运行；32路构建、2线程仿真、200MHz、256-bit
NPU/系统AXI、DDR时序、32K容量、全零初始KV及相同三轮中文输入。源SHA已验证构建
前后稳定，底层包保持上述SHA，不重发模型，不启用固定前缀缓存。

远端日志目录仍为`/media/proj_tmp/Transformer_NPU/.work/logs/vu13p_timing_20261023/`，
前缀`soc_weight_stream_chat_20261023_2220`：`.stdout`为对话UI、`.sim.log`为UART及
性能计数、`.build.log`为构建/退出、`.manifest.json`为完整配置与源身份。已看到
32K `CHAT_READY`和真实`INPUT_READY index=0`，3M→4M周期推进；4M时host wall278.234s、
`program_error_status=0`。尚未生成回答token，图仍为argmax诊断，不能宣称长对话或
10 tokens/s已经通过。旧仿真均保留。

为排查独立EXP的端口hold扇出，新增仅在`.work`的clear入口寄存候选：保持5ns/.2ns/
1ns IO及相同tag宽度，不放宽约束；flush期间停止接受/发布载荷，内部clear由寄存器
驱动。65,569个CModel/RTL逐位样例及反压/在途clear通过，日志
`exp_registered_clear_test.log`。物理候选任务为`exp_registered_clear_ooc.log`，尚未
得到物理正向结论，因此未替换生产源，也未把私有候选写入上述SoC任务。

软件排查另确认：现有`emit_uart=0`只抑制输出，仍执行完整含LM-head的图。后续应
由编译器导出经过依赖/FENCE校验的prefill入口，消除中间prompt token的无用投影；
不能以隐藏输出或预加载固定KV替代真实prefill优化。

### 短块门禁与完整Complex综合

短任务对照指出原全格式批流的回退：无停顿FP32有效长度2，640→698拍；长度1，
423→515拍。INT16长度2则640→570拍。首版按FP32长度4启用批流的候选在反压网格
仍回退，已判负；最终按准入快照仅启用INT16且valid_length≥2，其余保留原EXP/V
重叠。没有删除任何格式或指令，也没有改W4/A8量化方式。

新增双格式长度1–8的INIT/UPDATE/FINAL数值检查。`complex_weight_short_full.log`
保留默认连续反压，完整Complex正常/停顿及输入缓存通过。叶级A/B额外提供
`ISOLATE_TASK_STALL_PHASE`：每项任务内存队列为空时重置测试反压计数，内存数据保留，
FMA注入相位同步复位；生产RTL没有该参数。只重置内存相位的中间试验仍使FINAL出现
2拍差异，追查为FMA测试相位未对齐，并未通过放宽性能阈值处理。

最终`complex_weight_short_phase_matched_equivalence.log`正常/停顿各103任务，6714条
提交写及103项完成记录一致，全部逐任务周期不增加，源SHA前后不变。最初比较脚本
有括号语法错误，只修复检查器后读取已有原始记录，没有重启或修改仿真结果；随后的
匹配相位试验从头重建。该服务模型门禁不是任意L1争用下的无回退证明。

`complex_weight_generic_ooc_v2.log`已完成全通用配置综合，5ns/.2ns、VU13P、2线程，
64108 LUT、46762 FF、76 DSP、23.5 BRAM36等效、348 LUT RAM。综合setup +0.797ns，
hold -0.187ns，最差setup为Online状态反馈。层级只有一套EXP，10729 LUT/20 DSP；
score/weight均为RAMB18各一块。源身份和报告在远端
`/tmp/npu_goal_20261023/complex_weight_generic_ooc_v2/`。该冻结源对应`cdbbdc8`批流，
不包含后续短块准入选择；仍需最新配置的物理验收，未把综合当作全SoC时序通过。

短块准入修复提交`a8a03d0`。SoC后台任务仍是冻结的`cdbbdc8`完整批流，未替换运行中
二进制；22M周期时host wall1541.648秒、程序错误0，尚在真实prefill且无回答token。
因此组件周期收益不替代完整对话10 tokens/s证据。

clear寄存私有候选已完成独立布线：10766 LUT、12043 FF、20 DSP、0 LUT RAM，
setup +0.124ns；hold仍为49个失败端点、最差-1.351ns、TNS -32.19ns。路由错误0，
但**时序检查仍为FAIL**，未因为setup转正而合入或宣布200MHz完成。其配置保持
5ns/.2ns/1ns IO，无SLR或port context；不把原版综合与候选布线资源作面积A/B。

追加`exp_registered_clear_partpin.log`从相同候选综合DCP继续，监督PID3627601，
明确SLR0与分区端口物理范围，继承原时钟/IO预算且记录DCP SHA；只改变物理上下文，
没有加时序例外。最终报告待查，不能与无物理范围结果混称同一配置。

## 2026-10-23：1024 MAC 配套吞吐预算与分区间剖析

### 冻结样本与计数结果

继续分析同一远端 `soc_weight_stream_chat_20261023_2220`，未重启仿真、未修改运行中
的二进制。按已完成的49M周期进度行冻结日志：
`/media/proj_tmp/Transformer_NPU/.work/logs/vu13p_timing_20261023/weight_balance_49m.snapshot.log`，
SHA-256为`c56017f3e450354cf49f3228eacd31573246cca24321c2ed147330bbea6481d2`。
对应JSON为同目录`weight_balance_49m.snapshot.json`；其中还保存1M–41M差分。
该样本为200 MHz、256-bit AXI、DDR时序开启、32K容量的真实prefill，初始KV全零。
仍使用已记录SHA的通用循环程序与argmax诊断尾部；没有生成回答token，不报decode
实测token/s，也不将首个prompt token的程序完成当成正确回答。

49M周期等价245 ms硬件时间，互斥计算状态分区如下。

| 状态 | 周期 | 占49M观察区间 | 等价硬件时间 |
| --- | ---: | ---: | ---: |
| 仅Matrix活动 | 28,089,679 | 57.33% | 140.45 ms |
| 仅Complex活动 | 6,362,122 | 12.98% | 31.81 ms |
| Matrix与Complex同时活动 | 436,731 | 0.89% | 2.18 ms |
| 两个计算引擎均不活动 | 14,111,468 | 28.80% | 70.56 ms |

前四行精确相加为49M。Matrix总活动58.22%、Complex总活动13.88%，仅6.42%的
Complex活动被Matrix覆盖。DMA活动61.16%、DMA/Matrix交集32.19%，它们可与上表
重叠，不能加入上表总和。DDR读beat占用19.62%，分配读带宽约1.256 GB/s；写beat
占用0.00379%。L1→L1复制占28.83%的观察区间、47.14%的DMA活动，不是DDR流量。

Matrix已退休任务的PE计算窗口仅占全区间4.75%、Matrix活动8.16%；窗口内物理PE
槽有效率86.37%。ACCUM/REDUCE/FINAL分别占全区间32.26%/1.94%/12.94%；其中
profile等待7.14%、ACCUM epilogue15.34%、FINAL datapath9.28%属于嵌套细分，不能
再与阶段相加。按该窗口做局部预算，即使128→1024 MAC能将纯计算窗口缩至1/8，
在其他服务完全不变时也只减少约4.16%的观察周期；这还没有还原计算与DMA重叠，
且窗口按退休归属，不能作为严格的整图加速上界。

Complex内部互斥大类中，整数REQUANT占自身22.95%，FP32_REQUANT19.88%，
FP32缩放20.62%，动态A8占2.84%，其余33.71%。前三类合计63.45%；当前首先要
缩短转换与缩放的服务过程。Online PV占全区间1.69%只是当前极短历史的结果，不
代表历史1024时仍只有这一比例；`complex_norm=0`也不能解释成未执行RMSNorm，
融合RMS/A8由其执行路由对应的其他计数记录。

### 分区间工具与复核

`analyze_npu_engine_balance.py`新增`--start-cycle/--end-cycle`，必须对应完整进度行。
只差分已知累计周期/计数，不差分PC或当前状态；端点缺项、计数回落和反向区间均
拒绝。原累计报告及完整回合记录保留，差分数据另存`interval`，不会把局部区间当成
完成token。远端10项单元测试全部通过，包括原7项及3项区间检查。

| 同一仿真区间 | Matrix活动 | Complex活动 | M/C交集 | DDR读beat | L1本地复制 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1M–41M，40M周期 | 58.92% | 13.61% | 0.88% | 20.09% | 28.56% |
| 42M–49M，7M周期 | 56.21% | 15.10% | 1.02% | 17.12% | 33.66% |

第二行执行在下一个prompt token的部分程序中，不能据此宣称KV增长使Complex耗时
增加1.49个百分点。两个区间长度和层位置不同；后续逐层或完整输入token计数才可
用于增长率比较。原始差分报告为同目录`weight_balance_1m_41m.json`与
`weight_balance_42m_49m.json`。

复算命令（远端工程根目录）：

```bash
python3 -m unittest discover -s soc/tools -p test_analyze_npu_engine_balance.py -v
python3 soc/tools/analyze_npu_engine_balance.py \
  .work/logs/vu13p_timing_20261023/weight_balance_49m.snapshot.log \
  --axi-width 256 --clock-mhz 200 \
  --start-cycle 1000000 --end-cycle 41000000 \
  --output .work/logs/vu13p_timing_20261023/weight_balance_1m_41m_recheck.json
```

### 1024 MAC 与 Complex 的容量决定

源码核实SoC仍为16个物理PE、128 W4A8 MAC/拍，1024 MAC仅是8×16独立tile。
group-128需要平均8列缩放/拍，当前`SCALE_LANES=1`先于Complex成为吞吐限制。
profile须在8个M行间广播，不能重复读取8份；8列缩放需吸收16列/拍的结果突发。

实际历史1024时，仅PV为22,020,096次FP32 FMA；2/4/8条流水的纯算术下限分别为
55.05/27.53/13.76 ms。当前INT16组件夹具的INIT/UPDATE/FINAL为15726/16111/642拍，
按24层、14头、8个128-score chunk外推为43,392,720拍，即216.96 ms。这不是完整
SoC测量，但已说明当前PV服务无法装进完整token的100 ms预算。

128-score INIT内部15723拍中，向量prime/issue/wait占6400拍（40.70%），V完成等待
5760拍（36.63%），分母ADD等待2432拍（15.47%），权重流253拍（1.61%），其他878拍
（5.58%）；V预取活跃8320拍与这些状态重叠。连续EXP已解决旧的主要等待，下一步
须处理V供数、逐score排空和相依sum，不能继续按EXP原77.66%占比安排工作。

建议下一配置评估8条物理FP32流水，但必须配套128-bit/拍INT16 V供数、分子本地
各256-bit/拍读写，以及不超过8拍的sum反馈或独立head交错。只保留64-bit读口时，
4条FP32更符合供数能力；单在途请求还会使实际能力低于该上限。该决定记录在设计
分析第7节；本轮没有修改RTL算术、量化参数或声称已实现8 lane/10 tokens/s。

另以K=896、一对一Linear→REQUANT组合核算：阵列要求1.143输出/拍，现有256元素
INT16 REQUANT夹具为0.281元素/拍，仅约24.6%的需求，差约4.07倍；不是全模型
减速倍数。FP32三输入FMA在该速率下还需要13.71 byte/拍读取，超过普通64-bit口。
因此缩放、转换有效流及系数驻留应与PV扩容同步，不能把全部Complex指令的性能
问题简化为物理FMA不足。

## 2026-10-23：V 多在途行读取接入

新增通用`npu_complex_l1_row_reader`，最多256 byte/行、8个在途信用，要求底层按接受
顺序返回。请求地址、发出/退休计数分别登记，不缓存或复制整行载荷；首拍偏移和
行内字节序号随顺序响应生成。Online将响应解包、原有INT16→FP32转换及四bank写入
分级，保留原有FMA、EXP、sum和分子计算次序。没有修改指令、模型参数或量化策略，
也没有为该改动增加乘法器或大块LUT RAM。旧单请求路径仅用参数作A/B对照。

出错后本行继续读取并排空，最多33个物理beat；先记录首个错误对应的响应地址，
再等本行和数学流水排空后返回错误。TB将故障随接受的请求排队，修正原“最近一次
请求覆盖响应归属”的单请求假设。测试包含错误后不复位直接发下一条任务，确认
读队列和数学在途均为零，后续结果正确。

远端验证均用当前工程源，日志目录为
`/media/proj_tmp/Transformer_NPU/.work/logs/vu13p_timing_20261023/`：

- `complex_l1_row_reader.log`：64组行读取，覆盖0–7 byte首偏移、1/128/256 byte、
  空行、超长、地址空间末尾、越界、首/中/末beat故障，以及请求和响应反压；连续
  256-byte行在6拍响应延迟下仍逐拍发出全部读取，检查在途数至少6且不超过8。
- `complex_value_stream_long_equivalence.log`：只切换`ENABLE_VALUE_STREAM`；正常/
  停顿各106项任务、6912条提交写逐字相同，106项完成记录也相同。新增非均匀
  INT16长128行、跨chunk最大值增长检查。相同任务反压相位下，105项成功任务均
  无周期回退；故障任务从29增至154拍，因新路径排空本行及已启动数学操作，不把
  错误处理延迟增加解释为正常吞吐回退。
- `complex_value_stream_full.log`：完整Complex正常/连续停顿及输入缓存通过，包含
  shared FMA的消去、全部64通道和跨chunk重缩放检查。
- `complex_value_stream_indexed.log`：从暂存RTL独立归档重建行读取、完整Complex
  正常/停顿和Online正常/停顿，排除未提交integer argmax与ADD fabric的依赖。
  暂存树`e59a90cd1768a0febfcfa0781d12f19fc9a919ac`的RTL归档SHA-256为
  `16b08fd5242ae1e31b1ba1c9e17f4fb80b6efe9f6f0a5c9978953afde4b5b082`。

完整工作树Complex的INT16、128-score、同一夹具结果如下，单位为拍。

| 任务 | 原单请求V，无停顿 | 连续V，无停顿 | 连续V，外部停顿 |
| --- | ---: | ---: | ---: |
| INIT_UPDATE | 15726 | 10094 | 10393 |
| UPDATE | 16111 | 10479 | 10788 |
| FINAL | 642 | 642 | 666 |

正常INIT减少35.81%，UPDATE减少34.96%。连续停顿运行保持全局相位，不与原先
不同相位的FINAL直接作性能回退判断；叶级匹配相位已逐任务核验。INIT内部V完成
等待5760→128拍，预取活跃8320→2688拍。向量prime/issue/wait仍6400拍，sum ADD
等待仍2432拍，合计占10091拍内部任务的87.52%；剩余短板转到逐score排空和依赖，
不能把这一改动当成Complex整体已经达到95%利用率。

相同1024历史夹具外推PV服务为28,253,904拍、141.27 ms；仍超过10 tokens/s的整
token预算。下一步是V双缓冲、跨score/独立归约上下文交错及FMA容量配套。设计
分析另补充FMA反馈约束：增加lane后，同一通道的下一score不能早于旧分子可读
时间，II=1不等于相依累加II=1。

`run_complex_ooc_xc7a200t.tcl`增加可选`impl`：综合前5 ns、0.2 ns uncertainty和
1 ns输入/输出预算；依次综合、布局、hold优化、布线，检查setup、hold及路由错误/
显式断点。原clock-only综合模式保留，报告配置明确区分二者，未增加时序例外。
远端全通用Complex物理任务为`complex_value_stream_generic_impl.log`，实际Vivado
PID3646205；23:41仍在综合，不能称200 MHz通过。源表同步加入行读取器。

另复核旧的EXP分区端口试验：setup +0.553 ns，但hold -1.191 ns/24端点；其路由
报告还列出101条routing errors和1条explicit gap，主要为抽象输入端口的islands。
该试验明确失败，不能只因setup转正而使用，也不能沿用“路由错误0”的判断。完整
Complex分区上下文物理结果仍需检查，不能把端口上下文假设当成验收结论。

### 整token速度估算与后续整机任务

行读取功能提交`0976353`。当前实际接入SoC仍为128 W4A8 MAC/拍；200 MHz、256-bit
AXI、DDR时序开启的后台真实prefill，每个完整输入token程序约41–42M拍，即205–210 ms。
它仍包含无用LM-head，不能称已经测得4.76–4.88个回答token/s；按相同短历史图推算，
短历史decode约4–5 token/s，新的V读取对这一短历史的整机收益尚未实测。

历史1024时，以短历史约41–42M拍为基础，扣除其中短PV并替换为新的28.25M拍PV，
再计入增长的QK、KV搬运与调度，保持目前低Matrix/Complex重叠率，估算约2–3 token/s。
这是工程估算，不是完成对话的测量，也没有假定所有新增PV时间都可被Matrix覆盖。
仅PV夹具约141.27 ms，已经不满足整token 100 ms；完整模型不能用其倒数7.08作为
最终token/s。32K容量不等于每个token都计算32K历史，速度估算须注明实际历史。

另启动远端`run_soc_value_stream_chat.sh`，监督PID3652011，前缀
`soc_value_stream_chat_20261023_2355`。仍为32K容量、全零初始KV、真实三轮中文输入、
每轮最多341生成token、200 MHz/256-bit/DDR时序、32路构建与2线程仿真；复用原模型
SHA，不上传大模型。`.build.log`为构建、`.stdout`为对话UI、`.sim.log`为UART与计数、
`.manifest.json`为源SHA与配置。该包仍为argmax诊断，不能当成官方sampling验收。

本次固件使用当前工作树中尚未提交的prefill入口/严格程序完成判断；包尚无prefill
入口扩展，因此仍退回完整程序执行，没有预加载固定KV。远端三项runtime测试与
`npu_soc_program_completion_runner`通过；测试分别证明前缀KV更新/旧包兼容以及
BUSY屏障不可误当完成，不代替SoC中断及完整回答检查。新任务仍需确认实际启动与
后续输出，不能用后台启动命令成功代替推理通过。

## 2026-10-24：下一 score 准备与前一行向量退休重叠

本轮修改 Online PV，最后一组四通道输入被接受即可开始下一 score 的 weight、SUM
及 V 行准备；向量返回脱离 FSM 独立写回，在途计数归零后才开始下一行计算。沿用
原 V 缓冲，保持逐通道 FMA 和 sum ADD 顺序。默认保留共享标量 ADD，避免 SUM 与
PV 竞争 FMA lane 0；增加可关闭 ADD 的面积对照参数，不改变指令或模型参数。

远端 `/media/proj_tmp/Transformer_NPU/.work/logs/vu13p_timing_20261023/` 证据：

- `complex_value_overlap_equivalence.log`：仅切换 `OVERLAP_VALUE_PREPARE`，共享
  双 FMA、匹配任务反压相位；正常/反压各 **109 项任务、7043 个写回字**，写数据及
  完成摘要逐项相同。唯一周期回退为第二行故障、物理 FMA 输出额外反压 80 拍的
  测试：正常 238→296、反压 264→314 拍，均正确排空，故障地址 0x2080、进度 0。
  随后不复位执行正常 INIT/FINAL，64 通道均正确，未发生跨任务残留。
- `complex_value_overlap_full.log`：当前工作树完整 Complex 正常/反压与输入缓存通过。
- `complex_overlap_clean_source.log`：从提交 `7022a65` 的 RTL 归档，仅覆盖本次四个
  RTL/TB 文件，排除其他未提交实验。完整 Complex 正常/反压、Online 正常/反压、
  **20,000 组 ADD/FMA 数值一致性**通过；另将 `ENABLE_SCALAR_ADD=0` 的独立临时
  源码编译运行完整 Complex 正常/反压，全部通过。日志结束标志为
  `COMPLEX_OVERLAP_CLEAN_SOURCE_ALL_PASS`。

干净 RTL 归档 SHA-256 为
`8acfc70c793efc9db11e17289bf3778ab910f7e636b6cb2186fe4bbc46f44080`，
源码摘要为 `.work/vu13p_goal_20261024/overlap_clean_rtl.json`。

| INT16、128 score 任务 | 准备串行，正常 | 准备重叠，正常 | 准备串行，反压 | 准备重叠，反压 |
| --- | ---: | ---: | ---: | ---: |
| INIT_UPDATE | 9963 | 7804 | 12585 | 10150 |
| UPDATE | 10345 | 8186 | 12884 | 10596 |
| FINAL | 626 | 626 | 796 | 796 |

以上是同一个叶级夹具，正常 INIT/UPDATE 分别减少 **21.67%/20.87%**。不得与更早
不同 ADD fabric、内存反压相位的绝对周期混作严格 A/B。FP32 长行与短路径保持相同
数值和调度；全部成功任务均无周期回退，新增故障恢复任务也纳入本次 109 项比较。

干净完整 Complex、默认独立 ADD 的内部状态统计为 INIT/UPDATE/FINAL
**7805/8179/595 拍**；反压为 **8095/8482/619 拍**。正常 INIT 的 SUM 等待 1024 拍，
向量 prime/issue/wait 为 128/3968/18 拍；UPDATE 多一个旧分子重缩放 pass。
同一干净源关闭独立 ADD 后正常为 **9710/10095/639 拍**，说明全部标量共用 FMA
确实重新引入等待，不能把“可复用”直接等同于“吞吐不受影响”。

按叶级正常夹具，1024 历史 PV 服务外推为
`(7804 + 7×8186 + 626)×24×14 = 22,085,952` 拍，200 MHz 下 **110.43 ms**。
它只包含 PV 指令，不是完整 token 延迟，也不是完整对话验收；仍超过整 token
100 ms 的 10 token/s 预算。当前硬件仍需减少行准备间隙、提高 FMA/本地 bank 服务
能力并交错独立上下文，同时解决 Matrix group 缩放瓶颈。

此前 SoC value-stream 任务 PID 3653008 与 weight-stream PID 3617054 均仍存活，
分别观察到 18M/104M 周期、程序错误为 0；它们冻结于本次准备重叠之前，不用于
声称本次整机加速。通用 Complex 物理任务 PID 3646205 已完成布局、正在 hold
优化；未取得最终布线 setup/hold 与路由检查结果，不能标为 200 MHz 通过。

### 物理布局复核与寄存器边界核验任务

远端独立打开上述 `post_place.dcp`，保留原运行，报告写入
`/tmp/npu_goal_20261024/complex_placed_{hold_paths,setup_paths,timing}.rpt`，
检查日志为 `complex_placed_timing_inspection.log`。布局后 setup 为 **-0.082 ns/1端点**，
最差来自结果 FIFO 到 `l1_rsp_ready_o`；hold 为 **-1.535 ns/47456端点**，其中前20条
最差路径均为 desc 输入端口直达 task router FF，数据 net 延迟0、捕获时钟插入约
2.273 ns、输入预算1 ns。不能因此把全部47456条都归因于边界；内部短路径仍需
hold优化和最终报告。原 Vivado PID3646205 仍执行 hold 优化，不终止或重启。

另增加仅 OOC 使用的 `soc/vivado/npu_complex_timing_context.sv`，所有核输入由同域
独立 FF 驱动、全部输出由摘要寄存器消费，保留通用核且不进入生产RTL文件表。
它不是合法 ready/valid 激励仿真；用途仅为建立物理父模块上下文，不能据此宣称
功能或整体 SoC 时序通过。新增输入 FF 与摘要开销须在层级面积报告中单列。

远端 lint 通过，日志 `complex_registered_context_generic_impl.log` 已进入综合，
实际 Vivado PID **3674599**，输出目录
`/tmp/npu_goal_20261024/complex_registered_context_generic_impl`。配置为通用全算子、
VU13P-2、5ns/0.2ns、SLR0、2线程；禁用抽象PARTPIN范围，外部输出仍为1ns预算。
核数据输入变成同域FF边界，故其 IO 上下文与裸核不同；这不是放宽核频率或新增
false path。当前仅确认启动，最终 setup/hold、路由与实现面积尚无结论。

新版 SoC overlap+prefill 任务也已确认实际 simulator PID **3672520**，持续使用
约两核；1M周期/72.620宿主秒，程序错误0，UART已接收第一轮46个ChatML输入token，
正在处理第0个真实prefill位置，KV初值为0。完整回答尚未产生，不能从这一采样计算
输出token/s。其纯UART对话UI为 `soc_overlap_prefill_chat_20261024_0035.stdout`，
不是混入全部遥测的 `.sim.log`。

## 2026-10-24：V槽覆盖信用与向量期间的下一行预取

将 V 解包/转换和四个单读单写 RAM bank 提取为标准 `npu_complex_pv_value_store`，
主 Online 模块非空非注释约918行。无增量行 RAM。下一行 reader 从当前向量 PRIME
开始，返回 beat 由已接受 quad 的5-bit消费计数授权；跨槽 head/tail 必须同时安全，
否则保持 L1 响应反压。显式锁定 value 行 index，不让主 index 推进改变在途 burst
地址。weight/SUM 阶段复用预取结果，不重复读取。默认仅对已有 INT16 长行路径开启。

先单独验证重构，`value_store_refactor.log` 中正常/反压各109任务、7043写回字及
全部109条周期 profile 与旧实现完全一致。随后启用提前读取，以参数只切换
`PREFETCH_VALUE_DURING_VECTOR`：`early_value_equivalence.log` 正常/反压仍为相同
109项完成和7043写回字，所有数据和完成摘要一致，全部任务均无周期回退，L1请求
数不增加。故障反压及后续不复位恢复也保持通过。

独立数学/存储门禁 `pv_value_store_numeric_guard.log` 使用宿主 C++ `ldexp(float,int)`
而非RTL或CModel转换函数：穷尽65536个INT16码与64个六位指数，**4,194,304个结果
逐位一致**。另覆盖raw FP32负零/NaN位型、全部64个起始lane、合法首偏移、尾部、
跨quad覆盖阻塞、scalar写口及clear丢弃未提交写。总检查 **4,196,280** 次通过。
标准入口为 `make -C rtl/engines complex-pv-value-store`。

`complex_early_value_full.log` 的完整Complex正常/反压与输入缓存通过。干净源码
由 `a9d569e` 的RTL加本轮独立delta构成，排除未提交argmax/控制实验；其独立解压
再次运行数学/覆盖门禁、完整Complex正常/反压、Online正常/反压全部通过，终止
标志为 `EARLY_VALUE_CLEAN_SOURCE_ALL_PASS`。日志为 `early_value_clean_source.log`；
归档SHA-256为 `bcee3b0d664ff79750dc9879193db743b366160b013f58cea16fdfa1030e8bb4`。
以上日志均位于远端 `.work/logs/vu13p_timing_20261023/`。

| INT16 128-score任务 | 提前读取关闭，叶级正常 | 开启，叶级正常 | 关闭，叶级反压 | 开启，叶级反压 |
| --- | ---: | ---: | ---: | ---: |
| INIT_UPDATE | 7804 | 7677 | 10150 | 9129 |
| UPDATE | 8186 | 8059 | 10596 | 9580 |
| FINAL | 626 | 626 | 796 | 796 |

完整Complex同源实现与此前完整夹具对照：正常 INIT **7805→7297**，UPDATE
**8179→7671**，FINAL 595不变；分别减少 **6.51%/6.21%**。反压为
**7316/7701/619**。不能把叶级与完整fabric的绝对周期互作同输入A/B。
正常 INIT 的 value_wait 从1536降至1028，向量 prime/issue/wait仍为128/3968/18，
有序sum ADD等待仍1024拍。value预取上下文占有时间6371拍包含回压/等待，不能
据此宣称6371个有效读beat或95%PE利用率；8192个元素除以2条物理FP32流水和7297
总拍约56.13%，启动/退休及行依赖仍明显。

完整夹具1024历史PV外推为 `(7297+7×7671+595)×24×14=20,693,904` 拍，200 MHz
下 **103.47ms**；尚不包含其他Attention/Matrix/DMA/UART，仍未达到整token 100ms
目标。下一步需把下一weight/SUM与当前向量发射重叠，并按分子bank槽的RAW信用
推进下一行，不能简单移除全行排空判断后读取尚未退休的分子。

寄存器父上下文OOC PID3674599已完成综合和优化、进入布局，包含核验开销共
66893 LUT/49509 FF/76 DSP/23.5 BRAM36等效；不与裸核面积直接比较，也不算
200 MHz实现通过。原物理任务与SoC PID3672520仍保留运行，完整回答和最终路由
时序待取得，不能用上述局部周期或后台存活代替实测token/s。

补充：同一干净归档另以 `VALUE_STREAM=0` 编译运行旧单请求 reader，正常/反压
两轮均通过，日志 `early_value_legacy_reader.log`，未用删除对照路径来掩盖重构回退。

OOC源表另修复干净仓库对工作区argmax替代文件的依赖：按实际引擎实例选择已使用
的旧INT8或通用integer模块；在干净归档和当前工作树分别核对所选文件存在。
此为构建源依赖修正，不改变算术或量化设计，也不把未提交替代模块合入本次提交。

新的整机任务为 `soc_early_value_prefill_chat_20261024_0110`，监督 PID3686313，
01:13:06实际进入运行阶段；源码摘要通过构建前后稳定检查。仍复用同一安全prefill
32K包，200MHz/256-bit/DDR timing、零初始KV、三轮中文、每轮341生成token、
32路构建/2线程仿真。`.stdout`为对话UI，`.sim.log`含UART和遥测，均在原远端日志
目录；旧overlap任务22M周期时错误仍为0，保留运行，不因新版启动而重置对照。
新旧均尚无完整回答与长对话测量，亦不满足官方sampling语义验收。

## 2026-10-24：后台SUM与逐quad分子依赖流水

新增不含算术器的 `npu_complex_pv_sum_prepare`，同步读下一weight并锁定sum，
在当前PV期间使用现有共享ADD；当前FMA的weight快照保持不变。以16-bit依赖表
保护分子RAM，结果写回后才可读取该槽，不再等待整行全部退休。操作数有效位
覆盖同步读与FMA反压，旧行tag60返回也不再重置下一行的计数/状态。
统一精确INT16编码函数到pkg，score四位指数先符号扩展；数学运算及舍入顺序不变。

远端最终同源A/B日志为 `score_rows_equivalence_final.log`：正常/反压各 **112项任务、
7174写回字**逐字相同，完成状态/故障地址/进度全部一致。109项成功任务无周期
回退；唯一故障回退为强制后台SUM响应反压140拍的第105项，正常282→311、反压
300→319拍，均先排空再完成。新增“后台SUM尚未接受时V错误，退出后解除阻塞”
门禁，IDLE/DONE不得发出孤儿math请求；随后的INIT/FINAL不复位恢复也通过。
该门禁促使补上IDLE请求禁止，而不是只在DRAIN/DONE停发。

| INT16 128-score任务 | 关闭跨行，叶级正常 | 开启，叶级正常 | 关闭，叶级反压 | 开启，叶级反压 |
| --- | ---: | ---: | ---: | ---: |
| INIT_UPDATE | 7677 | 5264 | 9129 | 6590 |
| UPDATE | 8059 | 5646 | 9580 | 7044 |
| FINAL | 626 | 626 | 796 | 796 |

完整Complex `complex_score_rows_full_final.log` 正常为 **5265/5639/595拍**，反压
**5284/5669/619拍**。相对上一版完整INIT/UPDATE 7297/7671，分别减少27.85%和
26.49%。INIT中前台sum等待1024→8拍并非只做了一次ADD：新增监测明确记录后台
**127次ADD、1016拍等待**，仍加总128次，后127次与PV重叠。
V接受2048个beat，正常覆盖保护反压1651拍；该计数是本地响应保护，不是DDR停顿。
有效PV元素8192、工作窗口4494拍，两条物理FP32流水的利用率为 **91.14%**，
尚未达到95%。剩余约3拍/score的换行等待和PRIME仍需消除，不能只统计ISSUE状态。

1024历史PV夹具外推 `(5265+7×5639+595)×24×14=15,231,888` 拍，即200MHz下
**76.16ms**，只是PV指令，不能以其倒数宣称完整模型已达13 token/s或10 token/s。
Matrix group控制、L1复制、其他算子、DDR及UART仍须实测并协同优化。

从 `7ad2089` 加本轮独立delta的干净归档，在远端再次通过：4,194,304组独立编码
参考、覆盖保护/clear、完整Complex正常/反压、共享两条物理FMA的Online、四条局部
FMA的Online、旧 `VALUE_STREAM=0` 的Online，后三者均正常/反压运行。
日志为 `score_rows_clean_source_fixed.log`，结束标志 `SCORE_ROWS_CLEAN_SOURCE_ALL_PASS`；
归档SHA-256 `bcc09dc9fe365fb2577ab65904855151012dbdd35b970199aa20d213a3e64908`。
初次源表生成误匹配TB文件名、重复插入无续行参数，使Make尝试执行SV文件而失败；
删除重复行后才得到上述完整通过，未用chmod回避错误。

寄存器上下文物理任务PID3674599已终止：hold优化前后估计setup +0.520ns、hold
-0.250ns/THS -3355.650ns，最终因此前 `Timing 38-242 reset_n` 缺HD.CLK_SRC信息
报错而退出；另发现XDC不支持写入的Tcl if，均不算实现通过。修正为生成Tcl处理
条件、壳内同步采样根reset并用同域FF驱动核复位，保持5ns/.2ns及原reset例外，
不把reset设为BUFG，也不增加核内例外。新任务
`complex_registered_context_reset_sync_impl.log` 实际PID **3699992**，已通过lint、
进入最新跨行流水源码的综合；最终setup/hold/路由仍待核验。

SoC对照 `soc_overlap_prefill_chat_20261024_0035` 已完成第0个真实prefill位置并
请求index=1，程序错误0；这证明安全前缀与严格完成等待已实际推进，不证明tensor
数值或回答正确。早预取任务PID3687808仍在运行。无完整生成回答，10 token/s及
三轮语义门禁未完成。另尝试对运行中的模拟器做只读perf采样，被服务器权限拒绝，
没有修改全局权限；采样未取得数据，未据此对宿主热点作结论。

## 2026-10-24：同步读信用与无PRIME连续换行

在已提交 `f95c91c` 的后台SUM/分子RAW流水上，新增默认开启的
`CONTINUOUS_SCORE_ROWS`。V覆盖信用从“已被FMA接受”提前到“已同步读取到RAM输出
寄存器”，反压期间读使能保持关闭，操作数不能变化。当前行最后quad接受时，如果
下一sum/V成功就绪且分子slot0已提交，同拍读取下一行slot0并直接保留ISSUE，取消
每行的VALUE_WAIT/PRIME气泡。下一prepare延后一拍，先消费旧reader的DONE再启动
下一行，信用也重置为1，避免把旧行的16槽授权沿用到新行。准备不足仍走等待路径。
数学顺序、FP32 FMA舍入、指令及量化合同不变，未增加算术lane或整行缓存。

同源开关对照 `pv_continuous_equivalence_tail.log` 在正常/反压模式各 **120项任务**
完成；所有提交字及状态/故障地址/进度逐字相同，全部任务无周期回退。新增四个
起始半字偏移下的四行连续计算，以独立的二进制有理数FP32字面量校验64列，覆盖
物理beat跨quad及尾部；另保留长反压、已接受/未接受SUM故障、无复位恢复。
RTL增加请求反压期间A/B/C/tag稳定断言。主Online模块943条非空非注释行。

| INT16 128-score任务 | 关闭连续行，叶级正常 | 开启，叶级正常 | 关闭，叶级反压 | 开启，叶级反压 |
| --- | ---: | ---: | ---: | ---: |
| INIT_UPDATE | 5264 | 4883 | 6590 | 6422 |
| UPDATE | 5646 | 5265 | 7044 | 6870 |
| FINAL | 626 | 626 | 796 | 796 |

干净源码完整Complex正常INIT/UPDATE/FINAL为 **4884/5258/595拍**，反压为
**4903/5290/619拍**。相对上一版5265/5639，正常INIT/UPDATE分别缩短7.24%/6.76%。
有效PV元素8192，首发射到末退休窗口 **4113拍**，两条物理FP32流水的窗口利用率为
**99.59%**；正常和本测试的反压模型都得到这一窗口。它不代表整个任务/模型也有
99.59%利用率：INIT总4884拍仍含score扫描、EXP权重流、sum启动及写回，按总时间
计PV有效算术比例仅约83.87%。后台仍有127次ADD及1016拍等待，没有省略分母计算。

1024历史PV夹具外推 `(4884+7×5258+595)×24×14=14,207,760` 拍，200MHz下
**71.04ms**。仅较上一版76.16ms再降约5.12ms，不能以窗口99.59%宣称整token已达
10 token/s。当前SoC仍128 W4A8 MAC/拍，Matrix缩放/本地DMA及低引擎重叠仍需优化。

`pv_continuous_clean_full.log` 完成独立4,194,304组INT16/指数编码、覆盖保护/clear、
完整Complex正常/反压、Online共享两条物理FMA/本地四FMA/旧VALUE_STREAM=0三种
配置正常与反压，终止标志 **CONTINUOUS_ROWS_CLEAN_SOURCE_ALL_PASS**。归档以
`e86dae2` 为基线，仅叠加本轮两个RTL/TB文件，排除其他未提交实验；SHA-256为
`b7befa7f44d69ad8fca2c24b7f3233722a879f749399597cecf85538cf15f59f`。
日志均位于远端 `.work/logs/vu13p_timing_20261023/`。上一OOC和真实prefill任务确认
仍存活，未因无回答或观察超时重启。本轮独立寄存上下文200MHz物理任务另行启动，
日志 `complex_continuous_registered_impl.log`；功能门禁通过不代表物理时序已通过。

### 连续换行的故障位置扩展与整机接入

扩展故障位置到预取第1/2行的首、中、末beat，尤其覆盖已直接衔接到下一行后再
发生错误；每次均检查L1/数学/FMA全部排空及原始故障地址，并在不复位的情况下
执行INIT/FINAL验证恢复。`pv_continuous_fault_positions.log` 正常/反压分别
**138项完成、8484个写回字**全部同源逐字一致，周期回退列表均为空。归档基线
`11758b6`、仅增加TB门禁，SHA-256为
`a80fdbff27abb016fa407d6b88790b884f33d98466d378835018509bb8cf5689`；DUT摘要仍为
`b9a1b2066ef670d77eab9a139678fa6e19ee786b3fb5323d1fc12f21fa5899d8`。

最新整机前缀为 `soc_continuous_pv_prefill_chat_20261024_0209`，监督PID3707900、
实际模拟器PID **3708898**。02:13:52实际进入运行；32路远端构建耗时约70.52s，
源码659项的构建前后摘要检查通过。200MHz/双侧256-bit/DDR时序/32K容量、2线程、
零初始KV、真实ChatML prefill、三轮中文、每轮341生成token不变，复用原安全
prefill包SHA `9644e5160c2f2de5eb29f3a9c758e34804ecc56eade1bf72d203dfb5eab60ba1`。
300万周期时错误0、处理5343条指令，但仍在首个prefill位置，没有回答token。
该图仍为argmax诊断，官方sampling及完整长对话语义/速度验收尚未完成。

远端日志目录 `/media/proj_tmp/Transformer_NPU/.work/logs/vu13p_timing_20261023/`：

- `soc_continuous_pv_prefill_chat_20261024_0209.stdout`：对话UI及解码后的UART文字；
- `soc_continuous_pv_prefill_chat_20261024_0209.sim.log`：原始UART与周期/引擎遥测；
- 同前缀 `.build.log` / `.manifest.json`：构建记录、源码/模型摘要与仿真配置。

首次源码传输SSH终止，导致第一次尝试缺少临时运行脚本而未启动；确认该失败后
以压缩rsync重传、检查文件和源表依赖存在，才启动上述新进程。旧SoC任务没有被
终止或重置。当前连续行OOC实际PID **3706273**，独立冻结干净源码、200MHz、
5ns/.2ns、1ns输出预算、2线程、通用算子，已完成lint并进入综合时序优化；上一
寄存上下文PID3699992已进入布局。两者均尚无最终路由setup/hold通过结论。

下一瓶颈的静态IR审计区分了搬运与类型转换：安全prefill前缀内有1248条
INT16→INT32和1248条INT32→INT16的COPY_1D，各处理304128元素；另有240条
同类型INT8复制、7584元素，无源/目标同基址的明显空复制。它们全部位于Transformer
主体而非LM-head。现有L1流水COPY准入要求同dtype，因此这些拓宽/收窄只能走普通
逐元素控制；不能把L1复制驻留全部解释为重复DDR读取。静态条数不是精确周期或
动态循环次数，仍需按指令归属测量；后续优先评估类型转换流水或消除相邻算子间
不必要的中间格式，保持截断/饱和和量化数学合同，不盲目增加PE。

## 2026-10-24：L1 INT16/INT32 转换数据流

新增通用 `npu_dma_l1_convert_admission` 与 `npu_dma_l1_convert_pipeline`，分别独立
管理快速路径准入和读FIFO/符号扩展/有符号饱和/打包/写回。不改变COPY指令编码，
不使用浮点或新scale，不改模型权重；旧合法尾部、未对齐和不满足完整跨度的任务
继续走原路径。主DMA控制器866条非空非注释行，转换流水155行；4×64-bit载荷FIFO
明确使用寄存器及CUT_READY，没有新增大LUT RAM或DSP。

源/目标各自最多4项在途且不超过descriptor上限。错误后停止准备新事务，但已经
呈现的读写valid保持到接受，所有已接受响应都要排空；记录首个失败地址，成功写
应答累计为字节进度。新路径只在初始游标从base开始时准入，禁止任务中途切换。
完整源/目标跨度分别检查，新增22-bit末地址保护，end==2MiB合法，跨过地址空间则
拒绝快速路径，避免21-bit地址截断回绕。

`dma_convert_equivalence_final.log` 正常/反压各 **286个转换任务**和原逐元素路径
逐元素/完成进度一致，全部任务无周期回退；两端均穷尽65536个INT16码。覆盖窄化
的INT32极值与饱和边界、长度1/3/255及偏移4的fallback、读错误、写错误和无复位
恢复，请求反压稳定性及信用计数均有RTL断言。

| 256元素、4项信用 | 原路径，普通模型正常 | 转换流水，普通模型正常 | 原路径，反压 | 转换流水，反压 |
| --- | ---: | ---: | ---: | ---: |
| INT16→INT32 | 2342 | 303 | 2850 | 543 |
| INT32→INT16 | 2342 | 303 | 2850 | 553 |

测试不是只比较自身helper：主数据参考使用独立有符号整数算法，目的区尾部sentinel
也检查；独立CModel `test_dma_acceptance` 以 `2bca6d1` 的冻结功能源码重新-O3构建
并通过，日志 `dma_convert_cmodel_reference.log`。DMA功能源码SHA为
`e32d3da8a888ecb67dc0e940420ca07c9cd9f0588b9f76febfbce1cc9cb33ed9`。
此门禁仅证明DMA数值合同，不宣称CPU/CModel完整长对话已完成或其周期模型逐拍准确。

`dma_convert_banked_final.log` 用真实 **16-bank、2MiB L1BUF**（200MHz功能时钟）
完成18项同源对照，同bank相位/相差8-byte两种布局均逐位正确，全部无周期回退。

| 256元素，真实L1 | 原路径 | 流水，1项信用 | 流水，4项信用 | 4项信用读/写接受拍数 | 读写同拍接受 |
| --- | ---: | ---: | ---: | ---: | ---: |
| INT16→INT32 | 4901 | 947 | 278 | 64 / 128 | 33拍 |
| INT32→INT16 | 4901 | 1074 | 309 | 128 / 64 | 62拍 |

真实L1的完整指令启动/完成和BRAM返回延迟都计入上述周期。普通单拍模型与真实
banked L1数值不能混作同输入A/B。快速准入另有 **3856项**独立整数跨度检查，
覆盖2MiB边界、end恰好等于上限、短region、非初始游标及非L1拒绝。
干净归档基线 `2bca6d1`，最终归档SHA-256
`1e1328f49e9c4814223a297282cffba4f7033811c6bac627fa303bf7ef46d05e`。

同一实际Q25FUL2 IR的转换尺寸只有128/256：每方向1128条256元素、120条128元素，
全部源/目标8-byte对齐，可自动采用新路径，无需重新量化或重新导出模型。仍须注意
inline COPY当前默认max_outstanding=1：不能拿4项信用的成绩当作现有SoC结果；后续
应同时改进本地信用的生成和时延覆盖，并保留外存事务及CModel的契约。

最初TB把INT16/INT32的编码顺序写反、又把RAM模型status=2预期为BUS_DECERR，
原路径与候选都按现有ABI拒绝。修正测试使用公共枚举和DMA既有ADDR_FAULT映射，
没有修改RTL接受规则来迎合测试。预备200MHz OOC的Tcl正则不被Vivado接受，换成
逐段字符串解析后才实际综合；边界保护前的源版综合为7553→8379 LUT、4618→5187
FF，LUT RAM都40、DSP都0，5ns/.2ns/1ns IO下setup WNS +0.973/+0.848ns。
最终边界保护源码已重跑综合，日志 `dma_convert_ooc_final2.log`；最终源码的综合
及物理时序仍要另核验，不能用预备版的setup当作完成证据。

## 2026-10-24：最终 DMA 综合、Complex hold 分类及真实时钟父上下文

`4bf1788` 对应最终边界保护源码的 `dma_convert_ooc_final2.log` 已于03:13:33
正常结束。两种配置均为VU13P、5ns/.2ns uncertainty/1ns IO、完整DMA引擎：

| 配置 | LUT | FF | LUT RAM | DSP | 综合setup WNS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原逐元素转换 | 7553 | 4618 | 40 | 0 | +0.973ns |
| 启用L1转换流水，含最终边界保护 | 8260 | 5187 | 40 | 0 | +0.848ns |

最终面积增加707 LUT/569 FF，不是预备源码的826 LUT；无新增DSP或BRAM。这是
综合结果，不是DMA布局布线后的hold通过结论。

Complex连续行版本的 `complex_continuous_registered_impl.log` 于03:15:43结束：
setup WNS +0.100ns/TNS 0，hold WHS -0.124ns/THS -112.5ns、1173端点，
routing errors=0但explicit gaps=1，明确判FAIL。上一SUM/RAW版本setup +0.021ns，
其余失败项相同。对上一post-route DCP逐端点审计，1173项中 **545项LUTRAM读口
短路径、628项DSP内部寄存路径**；不能把全部违例归因于FIFO。最差RAMD32与读FF
同slice，数据延迟约0.113ns；DSP存在A/B寄存级到M级、P级内部路径。
唯一显式布线缺口属于OOC虚拟clk_i网，与reset无关；此前同步根reset仍是合法
父上下文处理，但不能把它称作此次时钟缺口的修复。

本轮分两类处理，保留5ns/.2ns/1ns预算及原有根reset例外，不新增false path：

- 动态A8/RMS-A8、FP32 MAC/SUM、FP16 wide SUM、RoPE和INT8 LUT的RAM型tag/output
  FIFO，以及Online的V/分子bank，显式选择公共同步BRAM分支。读延迟、read-first、
  深度、valid/ready和RNE均不改变；已有两项/寄存器FIFO不变。
- 寄存父上下文的impl改为普通综合，保留真实IO/BUFG；仅u_complex放入SLR约束。
  裸核OOC不变，结果标签新增physical_parent_io_clock，禁止混用面积/时序报告。

干净归档基线 `4bf1788`，仅叠加上述9个RTL文件和核验Tcl，归档SHA-256为
`58fcc65bed990bc5e09bf3920dfd694be6402936a6d74ab824cacf1926949db6`。
远端 `complex_bram_hold_functional.log` 完成value-store、完整Complex正常/反压、
共享双FMA Online正常/反压及跨行/故障恢复、RoPE stream、FP32 MAC/SUM stream，
终止标志 **COMPLEX_BRAM_HOLD_FUNCTIONAL_ALL_PASS**。它证明存储选择未破坏功能，
不证明器件推断及hold已修复。

新物理任务实际PID **3737088**，日志 `complex_bram_real_clock_impl.log`；正在
综合完整通用核。另从连续行post-place DCP做DSP/BRAM寄存器重排与aggressive hold
修复实验，实际PID **3737077**、日志 `complex_dsp_hold_physopt.log`，仅在物理
优化阶段释放核根DONT_TOUCH，不改时序约束；实验尚未得到最终通过结论，不作为
生产RTL修改依据。相关Vivado选项按安装版帮助及AMD UG835 2024.2核对。

真实chat `soc_l1_convert_prefill_chat_20261024_0303` 保持运行，11M周期时错误0、
处理23674条指令，仍是第0个真实ChatML输入位置，无回答token。对相近指令位置的
观察：新版本10M周期处理21563条，旧连续PV版本12M周期处理21585条；仅可作为
局部prefill进度改善证据，不能把它转换成实测生成token/s。三轮语义与10 token/s
均未完成，32K指容量而非当前已有32K历史。没有重启旧仿真、没有装载固定KV。

以上日志目录均为远端
`/media/proj_tmp/Transformer_NPU/.work/logs/vu13p_timing_20261023/`。

### 本地转换 inline 信用与 CModel 同步

inline COPY_1D/COPY_ND 现仅对两个L1端点的INT16↔INT32转换展开4项信用，其他
COPY仍为1项。已有外部descriptor的显式额度及外存流式DMA不变。CModel同步采用
相同策略，并取其配置上限与默认额度的较小值；没有只改RTL而让CModel继续默认
16项，也不靠改变周期估算冒充加速。指令编码、权重及数值合同不变，不需重新导出包。

远端 `inline_local_conversion_credit_v3.log` 与公开入口
`make -C rtl inline-dma-credit-test`（日志 `inline_local_conversion_credit_public.log`）
均通过 **256项**组合：两种COPY、四种源/目标类型、四种空间组合及整块/短尾。
INT4仍拒绝，外存基址与合法性不变，本地转换为4项，其他为1项。公共目标仅包含
自己的新增hunk，测试Makefile SHA-256为
`329e81ab3d40ee0afbb6d6fd735898406e83b93e0d71e96c1b2162509fef379f`。

`inline_local_conversion_credit_cmodel_v2.log` 的 `test_inline()` 整套通过（result=0），
新增 **360项**合法COPY组合包含1/2/4/8/16的配置上限。干净CModel inline源SHA为
`c45d356e61c5a3f5a188d8d8ecf8ed7118d4f58a5dda1f159cec74434e26e2c9`；不包含工作区
既有argmax实验。测试归档基线 `00ca768`，SHA为
`6f75b16ed0f1c04fef0049261e133c7bdb47e40f0e6a18bce03d02301575d7b9`。
真实L1下4信用的数值及握手已由上一轮18项同源转换对照证明：256元素拓宽947→278
拍、窄化1074→309拍，是1信用与4信用的组件比较，不能直接套用到完整token。

最初脚本将Verilator的参数写成不接受的`-j32`；之后测试将DDR selector=0错误地
预期为input_base，改用明确的selector=1后，256项RTL和公开目标才通过。独立CModel
测试首次链接漏了test_main中的通用helper，随后从同一冻结源码提取原helper再链接，
整套才通过；没有修改RTL寻址或CModel数学行为迎合错误测试。

DSP/BRAM物理重排实验已完成post-place优化：估计setup +0.020ns、hold -0.193ns，
仍有10755个hold端点，不能与上一post-route的1173项直接作回退比较，也不能算
最终时序通过。真实时钟/显式BRAM的新任务仍在综合中。原chat在23M周期错误0、
处理49385条指令，尚无回答token；旧任务继续保留。

### 接入四信用与BRAM映射后的新SoC对照

功能提交 `00ca768`、信用提交 `c5db8bf` 已进入新的远端独立SoC二进制。
前缀 `soc_bram_credit4_prefill_chat_20261024_0345`，监督PID3744364、实际模拟器
PID **3745411**，03:48:21开始真实运行，32路-O3构建耗时65.307s，661项源码的
构建前后摘要一致。仍复用同一安全prefill包SHA `9644e516…60ba1`，没有重传模型、
没有固定前缀KV、没有终止旧任务；200MHz、NPU/系统256-bit、DDR timing、2线程、
32K容量、三轮中文每轮341上限不变。

首1M周期host96.319s，program_error_status=0，处理2109条指令，本地COPY活动
17392拍。仍处于第0个真实ChatML输入位置，没有回答token；不能以启动成功认证
推理正确、三轮语义或10 token/s。该包现仍是argmax诊断图，官方sampling未接入，
manifest的release_acceptance保持false。

远端可观察日志：

- `soc_bram_credit4_prefill_chat_20261024_0345.stdout`：前端及解码后的UART文字；
- 同前缀 `.sim.log`：原始UART和完整引擎/DDR/IRQ计数；
- 同前缀 `.build.log`、`.manifest.json`：构建及源码/包/运行配置。

显式BRAM+真实时钟父上下文已完成综合并进入布局，报告66562 LUT、48968 FF、
LUT RAM 8 LUT、34块BRAM36等效、76 DSP。该核验包含父寄存器与真实IO，不能与
裸核或旧源版作隔离面积A/B。其综合未布局setup=-1.583ns、hold=-0.282ns，尚未
取得post-route结果，不能用已推断BRAM或已有真实BUFG代替时序通过。

另用现有RoPE和mixed-FMA模块直接作寄存边界映射实验，没有新增DSP包装模块。
只在私有源中保留乘法输入/输出FF、请求重构加法留在carry fabric；未改算式、
流水级或生产RTL。归档基线c5db8bf，SHA
`2ffedeaeef0a0f8fa5caba31778effe5097892fff133cda94ead3378b3ccfb93`。
实际Vivado PID3746310，日志 `complex_arithmetic_register_boundary.log`；按两模块
baseline/boundary分别记录DSP内部hold端点、setup及资源，叶级综合不构成完整
Complex布局布线验收。此实验针对此前DSP寄存优化报告中实际移动寄存器数量为0，
避免继续假定仅提高phys_opt力度就能消除DSP内部短路径。

## 2026-10-24：保留算术寄存边界，消除叶级DSP内部hold

此前 `phys_opt_design -dsp_register_opt -bram_register_opt -aggressive_hold_fix`
报告DSP/BRAM实际移动数量均为0，不能依赖选项名称宣称修复。使用原模块直接做
干净叶级综合，对现有乘法输入/输出FF加保留属性，重构/蝶形加法明确留在carry；
没有新增DSP包装器、流水级或时序例外，5ns/.2ns uncertainty/1ns IO保持不变。

| 叶模块 | 配置 | LUT | FF | DSP | 综合setup WNS | DSP内部hold端点 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RoPE | 原边界 | 196 | 274 | 4 | +2.315ns | 96 |
| RoPE | 保留边界 | 263 | 468 | 4 | +1.930ns | 0 |
| mixed-FMA，4 FP16 lane | 原边界 | 4673 | 5440 | 5 | +1.361ns | 85 |
| mixed-FMA，4 FP16 lane | 保留边界 | 4784 | 5632 | 4 | +1.649ns | 0 |
| Q31 quant stream | 原边界 | 2958 | 1849 | 10 | +1.586ns | 96 |
| Q31 quant stream | 保留边界 | 3047 | 1913 | 10 | +1.761ns | 0 |
| Q31 quant stream | QMUL乘积改fabric，未选用 | 3608 | 1911 | 8 | +1.616ns | 0 |

Q31选保留边界，较fabric乘积候选少561 LUT且setup更好。FMA第五个DSP原本用于
乘积重构加法；新描述落实了原代码“重构留carry”的意图，尾数乘法仍正常使用DSP。
资源列为叶级同源比较，不能直接相加推导完整Complex面积。内部hold分类只统计
起止均为DSP内部pin的失败端点；裸叶的其他IO/hold仍须核验，零这一子集不等于
完整物理PASS。完整核的跨模块吸收和实例数不同，不能把三个叶级计数加为全核数。

数值/握手门禁在远端运行：

- `complex_arithmetic_register_boundary_functional.log`：独立FP32/FP16/I32字面量
  黄金、RoPE、1/2/4 FP16 lane共55296次word对照、回压/模式交错/clear、完整Complex
  正常/回压、Online共享双FMA/本地四FMA、跨行及故障恢复全部通过；终止标志
  `ARITHMETIC_REGISTER_BOUNDARY_FUNCTIONAL_ALL_PASS`。
- `complex_all_register_boundaries_functional.log`：加入Q31边界后完整Complex正常与
  回压再通过，含整数QADD/QMUL/REQUANT与逐拍valid/依赖断言；终止标志
  `COMPLEX_ALL_REGISTER_BOUNDARIES_FUNCTIONAL_PASS`。

前两个算术叶归档SHA `2ffedeaeef0a0f8fa5caba31778effe5097892fff133cda94ead3378b3ccfb93`；
Q31三路探针归档SHA `1d5e03e5f95e6a7e1b93a805986fdc75497ebc5e8c7fa46e93b2f639e05a9c2a`。
含全部三个生产修改的最终归档基线b6a3b22，SHA
`02d732452f601d93ef10cb7ae0dc0696f32ca13d01560757a1e80a1e43cd0615`。
独立完整通用核、真实IO/时钟父上下文的新物理任务实际PID **3757770**，日志
`complex_all_register_boundaries_impl.log`，尚在综合；上一BRAM/真实时钟任务PID
3737088继续运行，没有因等待时间长而重启，也未用综合结果替代post-route结论。

另启动同一安全Q25FUL2包的原生指令CModel数值诊断，真实ChatML“你好”、零初始KV、
30个prefill位置后生成8个token，共37个位置，所有位置24层KV均有写回；host285.07s
结束，exit=0。输出为 `你好! 您好? 请`，首token108386为“你好”，不是此前错误的311。
它只是短片段，不能认证完整回答或三轮语义；日志为
`native_cmodel_same_package_nihao.log`，解码文件为
`/tmp/npu_goal_20261024/native_cmodel_oracle/decoded.json`。
该CModel冻结当前工作源（包括既有未提交argmax同步），源码归档SHA
`75448805bcc6bd1c662c47c4c41127ada8b63464b8ab23a9159a2c694d859dc5`；其算子/数据
来自同一包，不把它当成独立Python质量参考。当前CModel DMA周期模型仍固定窄拍，
未表达SoC原生256-bit burst/L1路径，因此日志约44.34M估计周期不用于报告SoC速率。

RTL存在 `npu_dma_dispatch → npu_dma_burst_copy → L1 native wide` 的256-bit连续搬运，
64-bit `npu_dma_engine`是其他格式的兼容通路。不能只看到后者就断言整个SoC DMA
都受64-bit限制；后续带宽分析必须按真实准入与宽/窄路径分别计数。没有因为CModel
周期过高而修改估计常数来制造目标达标。

### SoC chat 前端的跨 token UTF-8 修复

使用同一包的真实tokenizer和原生CModel生成序列
`[108386,0,6567,60757,52801,30,220,14880]` 复现了显示层缺陷：第三个token
只有后续中文的部分UTF-8字节，decode暂时产生U+FFFD；旧前端立即输出它，第四个
token补齐“您”后，前缀一致性检查报错。这是确定的流式终端问题，不是采样或
量化算法的正确性证明。

`IncrementalDecoder` 现将尾部替代字符暂存，完整字符一旦可解码立即输出；回合
结束再flush真正不完整的尾部。已输出前缀的其他改写仍报错，EOS过滤和token计数
不变，返回给持久会话的assistant文本也不再包含中间乱码。未改NPU算子、量化
参数或性能周期计数。已启动的旧前端进程不会自动获得本次Python修改；新启动
的chat终端才使用新版本，没有为了更新显示层而重启长SoC仿真。

远端 `soc_chat_utf8_decoder_test.log` 的28项测试通过，包含分三token的中文、EOS、
真实替代字符、截断尾部、非法前缀改写及完整模拟UART回合。真实tokenizer对照
确认旧实现第4个token失败，新实现逐片输出 `你好! 您好? 请`，与整段decode一致。
此前37个位置的KV审计记录已实际检查，首尾均为24层写回，未加载固定前缀KV。

同一冻结CModel库已启动第二个独立数值检查，私有驱动仅增加SoC EOS `151645`
停止和实际输出长度记录，从零KV重新处理完整30-token ChatML“你好”，最多生成
64token。原runner SHA `fba9464fa347fd86172393c2c42cec20980eaf5645258c424ccd355baf238476`，
EOS私有驱动 SHA `ad41bee1abcdd5b18dc4da688da60db860d54e2f880f42814c9a40d957ee1ffe`。
实际runner PID3763023已确认活跃。日志前缀
`native_cmodel_same_package_nihao_eos`，`.raw.log`保存位置/指令/KV计数，`.stdout`
仅保存解码回答，`.log`保存配置与终止结果；均位于上述远端日志目录。该检查
仍是argmax数值诊断，不代表官方sampling、三轮语义或SoC吞吐验收。

### 四路 PV 完整 Complex 接入

四路候选复用现有pair并补两条FP32融合流水，不改变逐score累加顺序。归档基线
`729dec3`，SHA `e2b3ee676ad27eb1073a74cf6bf5b1a2da1dc47750cb090be75207b4660e4998`，
远端 `complex_online_quad_functional.log` 已以
`ONLINE_QUAD_FMA_FUNCTIONAL_PASS` 结束。包含独立Online正常/反压、INT16与FP32、
非均匀score、37/127尾部、跨chunk最大值变化、非对齐、故障排空及完整Complex
正常/反压的数值断言，不只测试空闲四路FMA峰值。

完整Complex、128个INT16 score夹具的INIT/UPDATE/FINAL正常服务周期为
`3602/3961/583`，反压为`3878/4246/605`；原双路同类夹具为`4884/5258/595`。
正常INIT减少26.25%，UPDATE减少24.67%。按24层×14头、8个128-score chunk及
一次FINAL外推，PV服务从14,207,760拍降至10,722,432拍，即200MHz下
`71.039→53.612ms`；这仍不包括QK和其他算子，不是完整token测速。

实际完整核正常PV工作窗口为2828拍，8192个FMA对应四路有效槽利用率72.42%；
反压约3083拍。它明确没有达到95%目标：当前行读取启动/排空与L1仲裁已限制
四路供数，继续盲目翻倍FMA不能解决。四路独立叶夹具也通过，但其3597拍INIT
不能替代带完整L1 fabric的3602拍结果。新配置的完整物理核验仍待运行。

同包CModel的EOS检查也已结束，host399.256s、exit=0，真实30-token ChatML前缀
及后续生成共44个位置；已逐条检查44项KV审计均为24层写回。15个输出token含
EOS151645，文字为 `你好! 您好? 请问有什么可以帮助您的吗？`。这是一个完整
问候的正向数值结果，仍不能代替Python独立质量参考、官方sampling或多轮语义。

### 复用score差值流水处理有序ADD

直接MATH_ADD候选复用现有五级score加法器；第一版独立数学测试通过，但完整
Complex的两个零输入Softmax输出为4/4，而应为2/2。原因是ADD返回后IDLE重新
选择recipe的旧结果，控制器在下一请求准备阶段读到了过期值。该失败未作为
有效优化提交。第二版增加统一完成值寄存，验证空闲态仍保持上次结果，修复
了接口合同而不是给Softmax增加特例。

远端 `complex_online_quad_fast_add_v2_functional.log` 以
`ONLINE_QUAD_FAST_ADD_FUNCTIONAL_PASS` 结束：1101项数学请求包含72项直接ADD、
NaN/异号无穷、正负零、次正规数、上溢和消去，普通/反压均通过；无反压直接ADD
响应延迟不超过6拍，连续EXP仍为II=1。原两路序列化器随机/稳态/clear门禁、
四路Online全部数值/故障恢复、完整Complex正常/反压也通过。

归档SHA `739c19868a8742bde5f06f8f9c8f643b663d1626370cc3563e4ef1f3dea60478`。
源码归档实际摘要以 `online_quad_fast_add/manifest_v2.json` 为准；对照文件
`complex_online_quad_fast_add_comparison.json` 确认两路、四路、四路+直接ADD各
138项正常及138项反压提交写记录逐字一致。

128-score完整核后台sum等待从1016拍降至635拍，但正常INIT/UPDATE/FINAL仍为
3602/3961/583拍；反压INIT仅3878→3876拍。不能将381拍隐藏等待下降宣称为
端到端收益，当前瓶颈已转为V行取数与排空。新的32bit完成值寄存没有扩大算术
精度或新增浮点单元，CPU/CModel数学参考不需改变；RTL吞吐变化仍需独立计时。

### 有符号零与请求选择实验复核

直接ADD另外补齐共享标量加法器的RNE零符号规则：`(+0)+(-0)`必须为`+0`，
`(-0)+(-0)`才为`-0`。底层score加法器的零输入直通不能直接替代这项规则。
`complex_ordered_add_zero_functional.log` 的1101项数学请求、两种零顺序与同号负零
字面量、完整Complex正常/反压均通过，终止标志
`COMPLEX_ORDERED_ADD_ZERO_FUNCTIONAL_PASS`。没有改变A8或weight scale策略。

真实时钟/BRAM基线已完整布线，setup=-1.162ns、hold=-0.100ns，失败端点分别
505/628，仍未通过。进一步打开该DCP分类得到：65项setup属于核验壳物理输出，
394项核内、46项父寄存器到核边界。核内最差-0.206ns来自FP32 MAC的slot_issue
到L1请求FIFO写标志；RoPE映射及RMS入口也存在setup违例，不能把总违例全归为
核验壳IO。628项hold仍是已识别的DSP内部路径，保留寄存边界的独立版本继续
布局布线，尚未得到最终结果。

针对L1选择试验了one-hot掩码归并。完整正常/反压通过，但同约束叶级综合的
LUT从513增加到766，FF均190，setup仅`+2.034→+2.052ns`。这不是正向面积优化，
因此撤回主工作树的该修改；归档探针保留在 `l1_owner_mux/`，日志为
`complex_onehot_request_mux_synth.log` 与 `complex_onehot_request_mux_functional.log`。
不以“更底层”的写法直接推断资源一定更少。

四路SoC对照已在远端后台实际启动：
`soc_quad_pv_prefill_chat_20261024_045707`，实际模拟器PID3775594，04:59:40运行，
32路-O3构建84.541s，仍是2线程仿真、200MHz、双侧256bit AXI、DDR时序、32K容量、
真实prefill与零初始KV、三轮每轮341-token上限。该冻结二进制包含one-hot候选和
有符号零补丁前的有序ADD；不是后续提交的逐文件完全相同版本，manifest与二进制
摘要为准，不能将其计数贴成未来版本的实测。它使用已修复的UTF-8前端，旧长
仿真均保留，未为了换前端或日志安静而重启。

同目录的 `.stdout` 是终端文字，`.sim.log` 保存UART协议及硬件周期计数，
`.build.log/.manifest.json` 保存构建与源码身份。仍为现有argmax诊断图，
`release_acceptance=false`；尚未取得该SoC完整回答、三轮质量及10 token/s结果。

另启动四路完整通用核的独立物理实验，实际Vivado PID3774514，日志
`complex_quad_onehot_io_impl.log`。归档基线97f760c，SHA
`abef6a19599f3127794388ab7388edcd56e27e95769da774f6f0114907cfde0f`，包含one-hot候选及
**私有核验壳**的独立输出IOB寄存级，以核验物理输出延迟；没有改生产核流水或
增加时序例外，仍是5ns、0.2ns uncertainty、1ns输出预算、SLR0。该实验不进入
SoC源表，也不能用壳IO改善代替核内394项setup或全部hold的闭合。

## 2026-10-24：连续 V chunk 读取与覆盖信用

将对齐INT16 V的128-byte逐行读取改为最多16KB的连续chunk，保持单组四bank存储、
原转换和逐score FP32 FMA次序，其他布局/模式仍逐行回退。实际行数由指令提供，
没有新增模型专属容量参数或静态prefill KV。通用读取器新增可选长度范围与故障
停发；默认256-byte、继续读完行的行为保持兼容。

首版在三行尾部用例发现数值错误：输出`403479e2`超出原2.5～2.75范围。原因是
index在旧行最后一组发射时先前进，旧行16项覆盖信用尚未清零，下一行未开始
读取便允许再下一行覆盖。第二版把覆盖信用限定在VEC_PRIME/VEC_ISSUE读窗口，
不通过增加双端口或改变golden绕过该错误。

归档基线5dc731c，SHA
`2b8dc2f265694d9a44c40c4c1024eddccc68795b2ce923dbe2006abb7f8963dc`。
远端 `complex_pv_chunk_stream_v2_leaf.log` 已以 `PV_CHUNK_STREAM_LEAF_PASS` 结束：
旧读取器边界/非对齐回归、16KB读取与行边界、首/中/末故障、请求反压后保持、
队列排空，以及四路Online正常/反压、非均匀score/V、37/127尾部、故障恢复均通过。
276条提交写记录与原四路基线逐字一致，包含全部状态/数据/进度/故障地址摘要。
`complex_pv_chunk_stream_v2_full.log` 的完整Complex正常/反压也以
`PV_CHUNK_STREAM_FULL_V2_PASS` 结束。

完整核128-score INIT/UPDATE/FINAL周期：正常`3348/3707/583`，反压`3368/3735/606`；
对比此前四路`3602/3961/583`，正常INIT减少7.05%。按24层、14头、8个128-score
chunk外推，PV服务为10,039,680拍，即200MHz下50.1984ms，不含QK及其他算子。
实际PV窗口2574拍，对应四路槽利用率79.56%，尚未达到95%；剩余508拍覆盖信用
等待及分子反馈需进一步分开处理，不能据此宣称完整token速度已达标。

### 写回旁路、末拍换行与四路响应对齐

继续核验了四个隔离候选：V3增加分子RAW旁路，V4省去四路输入寄存级，V5允许
末beat接受时换行，V6为新增两路补齐响应FIFO。前三者均通过完整正常/反压；
V6独立叶通过，但完整核长行出现completion timeout，没有接受为正式实现。
根因是旧行最后quad退休和新行换行同拍时，`next_value_prepared_q`的新信用被
后执行的退休分支清零。V7保留当拍新信用，新增对应时序断言后才通过。

远端 `complex_pv_chunk_stream_v7_credit.log` 终止标志为
`PV_CHUNK_STREAM_OVERLAP_CREDIT_ALL_PASS`；归档基线5dc731c，SHA
`aa27357f38ee4f453871793ebb7a8ef26c857db6d8f57918b48f7dce237e1baf`。
实际归档身份同时保存在 `pv_chunk_stream/manifest_v7.json`。独立旁路用例覆盖
同拍退休、read-first同拍写回、9拍消费者反压、非匹配slot及clear；原读取器和
16KB首/中/末故障、完整Online与完整Complex正常/反压均通过。276项提交写记录
与原四路基线逐字一致。两物理流水回退及原序列化器随机/稳态/clear门禁也通过，
日志 `complex_pv_chunk_stream_v7_fallback.log`，终止标志
`PV_CHUNK_STREAM_TWO_PIPELINE_FALLBACK_PASS`。

| 完整Complex，128-score INT16 | INIT | UPDATE | FINAL | PV窗口拍数 | 四路有效槽利用率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 四路，逐行读取 | 3602 | 3961 | 583 | 2828 | 72.42% |
| V2连续chunk | 3348 | 3707 | 583 | 2574 | 79.56% |
| V3增加RAW旁路 | 3347 | 3706 | 583 | 2573 | 79.60% |
| V4直接发射 | 3269 | 3627 | 582 | 2495 | 82.08% |
| V5末拍换行 | 2972 | 3330 | 582 | 2200 | 93.09% |
| V7队列对齐及同拍信用修复 | 2836 | 3193 | 581 | 2064 | **99.22%** |

利用率为`8192/(4×窗口周期)`，包含该窗口的启动/退休，排除权重准备、状态搬运和
最终归一化，不等于完整任务或模型利用率。最终INIT整任务算术槽比例仅72.21%。
外部反压时INIT/UPDATE/FINAL为3147/3513/604拍，窗口2355/2354拍，对应约87%，
不能把无反压99.22%扩展为所有带宽条件下的保证。

按24层、14头、8chunk夹具外推，PV服务8,658,048拍、200MHz下43.29024ms；此前
双路14,207,760拍、71.0388ms，降低39.06%。不含QK、Matrix、DMA及其他Complex，
仍不是整模型10 token/s证据。数值运算与ISA未变，CPU/CModel的数学参考无需
另换算法；其当前粗粒度周期模型不用于认证该RTL吞吐。

### 完整物理 hold 闭合与 route 报告校验

保留算术寄存边界版本的完整通用核物理任务已终止：5ns、0.2ns uncertainty、
真实时钟/IO父上下文、SLR0，post-route hold最差`+0.010ns`、THS=0、失败端点0。
setup仍为`-1.208ns`、TNS=-140.291ns、670端点，整体依然FAIL。进一步分类为
76项父输出、417项核内、177项其他边界；核内最差`-0.325ns`，从task_router的
descriptor length bit4（desc_route[548]）到标量控制器state寄存器，路径16级，
其中路由3.414ns、约69.87%。不能把全部setup归为核验壳或将hold通过宣称为
整个200MHz时序通过。日志 `complex_all_register_boundaries_impl.log`、
`complex_all_boundaries_setup_audit.log`，此版本还不包含后续四路/连续chunk修改。

同一实际route报告列出106297条routable nets、106297条fully routed nets、
routing errors=0；零缺口时Vivado省略explicit gaps行。原解析器把省略读作-1，
造成额外的“未知缺口”错误。新增`npu_ooc_parse_route_status`：仅在两项总数齐全
相等且routing errors为0时推断零缺口，部分/缺失报告仍未知，显式非零缺口及
routing error仍失败。未修改冻结报告、时钟或任何例外，setup失败结论不变。
远端 `ooc_route_status_parse_test.log` 覆盖完整/部分/缺失/显式缺口/路由错误、
原setup/hold拒绝门禁及两种生产OOC脚本综合前时钟/器件/指令配置，全部通过。

## 2026-10-24：Matrix FINAL 列流水与后续时序核验

基线bcb103a。将最终逐列串行等待改为列捕获/对齐、既有缩放乘法器、三拍RNE重叠，
只增加有界在途控制和标签，不复制乘法器、宽移位器或16列宽值表。所有group宽累加与
一次最终RNE规则保持。控制器为999个非空非注释代码行，新流水控制模块100行。

远端基线 `matrix_final_stream_baseline.log` 以 `MATRIX_FINAL_STREAM_BASELINE_PASS`
结束；候选 `matrix_final_stream_v2_integrated.log` 以
`MATRIX_FINAL_STREAM_INTEGRATED_PASS` 结束。覆盖完整Matrix执行、profile/Direct并行、
尾列、v2/v3宽值布局、v4四行batch、L1反压和FINAL读故障0/3/15、晚到数值错误排空
及两次合法饱和计数。所有功能断言通过。原始候选与整理版分别有独立冻结归档，
以 `.work/vu13p_goal_20261024/matrix_final_stream/manifest_v2.json` 为整理版身份。

| 完整FINAL任务 | 原逐列等待/拍 | 列流水/拍 | 周期降低 |
| --- | ---: | ---: | ---: |
| v3，16列，无外部停顿 | 275 | 126 | 54.18% |
| v3，16列，L1反压 | 298 | 149 | 50.00% |
| v4，四行16列，无外部停顿 | 1088 | 492 | 54.78% |
| v2，16列，无外部停顿 | 291 | 142 | 51.20% |

`matrix_final_rne_stream_unit.log` 的512组正负数、移位、tie和饱和输出与原标量RNE逐项
一致，以 `FINAL_RNE_STREAM_PASS results=512 output_interval=1` 结束。另通过
`matrix_final_stream_monitor.log` 的完整引擎绑定断言：16列发射窗口恰为16拍、提交16列，
内部含填充/排空共26拍；单列为11拍。终止标志 `MATRIX_FINAL_STREAM_MONITORED_PASS`。
这只证明内部连续服务，不将26拍或FINAL的54%改善扩展成整token加速比例。

Matrix/Vector OOC首轮因旧Tcl源表漏列 `npu_matrix_group_requant_numeric_events` 而终止，
不是时序通过或失败。补齐源表后另运行
`matrix_final_stream_v2_ooc_complete.log`，通用多位宽、16个物理PE、scalar关闭/vector开启，
目标VU13P-2、5ns、0.2ns uncertainty。RNE连续/标量隔离综合另见
`matrix_final_rne_stream_synth.log`；这些综合结果不代替完整布局布线setup/hold验收。

同时继续核验Complex的descriptor检查→状态关键路径：私有候选只登记校验结果及stage标签，
五个校验阶段各增加一拍，未复用旧任务结果、未改变错误优先级/数值路径。完整Complex正常/
反压和task mode回归通过，日志 `complex_registered_validation_functional.log`；400个阶段/任务
隔离测试为 `complex_registered_validation_unit.log`。`complex_registered_validation_impl.log`
进行相同5ns/.2ns/1ns IO、真实时钟父上下文、SLR0物理核验；该候选尚未合入生产RTL。

此前含四路PV、one-hot访存候选和私有输出IOB级的物理任务已终止，日志
`complex_quad_onehot_io_impl.log`：setup −1.006ns、TNS −78.354ns/268端点，hold +0.010ns、
THS=0/0端点，仍FAIL。其冻结脚本的零缺口解析问题与此前相同，实际路由完整性另核验；
该版本早于连续chunk和最新Matrix改动，不作为当前生产200MHz通过证据。

最新此前SoC真实prefill任务 `soc_pv99_prefill_chat_20261024_055616` 已完成构建，
05:59:30实际启动，模拟器PID3797650，构建前后源摘要稳定。容量32768、零初始KV、真实
ChatML输入、DDR时序开启、AXI256、200MHz、2仿真线程；现有argmax诊断图仍标记
`release_acceptance=false`。完整UART回答、官方sampling三轮语义和10 token/s仍未验收。
所有本节日志位于远端 `.work/logs/vu13p_timing_20261023/`。


上述正向流水改动已提交 `f3d2c5c`。生产Make目标
`matrix-group-requant-final-rne-stream` 在远端以
`MATRIX_FINAL_PRODUCTION_RNE_TARGET_PASS` 结束，日志
`matrix_final_production_unit_v2.log`；首次调用暴露目标未创建嵌套Mdir，补齐mkdir后才通过，
没有把调用失败视作测试通过。49组同身份phase记录的前后周期已保存
`matrix_final_stream_comparison.json`。RNE叶级472→464 LUT、FF142不变，详见面积日志；
连续和标量模式的clock-only综合setup分别为+3.149/+3.150ns，不作为物理通过证明。

四路PV私有物理任务的setup进一步分类为64项父输出、174项其他边界、30项核内，
核内最差−0.127ns，来自Online index→score BRAM enable；另有index→控制状态及跨引擎
ready/clear传播。父输出最差−1.006ns中包含2.964ns实际发送时钟插入延迟、1ns输出预算，
不能删除IO预算或把完整任务标记PASS。当前先针对score缓存范围加法/比较控制锥做等价精简，
其功能和新的物理结果另行记录。审计日志 `complex_quad_setup_audit.log`；该任务的冻结
源码不是当前最新连续PV实现，30项核内结果不直接外推到现版本。


### Online score 缓存控制锥精简

按真实物理报告的index→score RAM enable关键路径，将对齐score缓存的base+长度及双范围
比较换成高位tag相等。INT16四score/beat、FP32两score/beat，合法索引0..127；12288组
索引/对齐base穷举全部等价。新旧缓存valid、取数、尾部和故障语义不变，没有新增流水级。

远端 `complex_pv_score_cache_tag.log` 以 `COMPLEX_PV_SCORE_CACHE_TAG_PASS` 结束，包含
完整Complex正常/反压及四路Online全部数值、尾部、错误排空回归。276条
`ONLINE_PV_RETIRE_DIGEST` 提交地址/数据/状态记录与V7逐字相同，机器记录为
`complex_pv_score_cache_tag_comparison.json`。PV窗口仍2064拍，未用不同舍入换取收益。
候选来源与SHA见 `.work/vu13p_goal_20261024/pv_score_cache_tag/manifest.json`；真实全核
200MHz物理收益仍待取得，不能以删除加法/比较便宣称setup已经通过。


### 最新提交的整机与物理后台任务

score tag精简提交为 `7c714dc`；与 `f3d2c5c` 的Matrix FINAL流水一起进入远端新整机任务
`soc_final_stream_prefill_chat_20261024_0629`。06:32:35已完成132.736秒构建并实际进入仿真，
模拟器PID3812834、监督PID3811432，manifest确认构建期间源摘要稳定。仍是32768容量、
三轮每轮341-token上限、零初始KV、真实ChatML prefill、DDR时序开启、200MHz、AXI256、
32线程构建/2线程仿真；同一不可变包 `9644e516…60ba1`，没有预加载前缀KV或重传模型。
当前仍为argmax诊断图，不能称官方sampling、长对话语义或10 token/s已通过。

远端日志均在 `/media/proj_tmp/Transformer_NPU/.work/logs/vu13p_timing_20261023/`：

- `soc_final_stream_prefill_chat_20261024_0629.stdout`：解码后的UART对话界面。
- 同前缀 `.sim.log`：原始UART、周期/引擎/DDR遥测；`.build.log/.manifest.json`：构建与身份。
- `complex_current_production_impl.log`：提交7c714dc的通用全Complex真实父上下文物理核验，
  监督PID3811433，不含私有validation/one-hot/IOB覆盖，保持5ns/.2ns/1ns IO、SLR0。
- `matrix_final_stream_v2_ooc_complete.log`：修正完整源表后的Matrix/Vector综合，监督PID3806963。

最新生产Complex物理归档只包含RTL和Vivado源，约1MiB，身份为
`.work/vu13p_goal_20261024/current_complex_physical/manifest.json`；所有编译/仿真在远端执行。
旧仿真及私有validation物理任务继续保留，运行中的任务未被静默重启或覆盖。

## 2026-10-24：Q31 整行流水、控制关键路径与正式回归

基线58af639。保留两条 Q31 算术流水及六拍有效位，改为整行同步 RAM 缓存、连续缩放、
输出 bank 按 beat 写回。算术/控制分离为 package、169行算术模块和443行控制/访存模块；
行内索引及阶段独立登记。正式数值合同和描述符均未改变，CPU/CModel黄金算术不需修改。

首轮整行 v2 虽通过完整Complex正常/反压以及109组旧新RTL对照，叶级setup却为
−0.461ns。`synth_row/paths.rpt` 显示opcode→全局issue计数减法→phase选择→scaled提交
比较→source_ready，20级、含4个CARRY8，数据路径5.243ns。该候选未合入。

v3将mode、阶段/元素索引、输入beat计数寄存，以已提交的phase1 pair数决定QADD末段
能否读取同步RAM，消除上述控制链，不增加算术延迟。远端完整Complex两种模式均通过，
日志 `complex_quant_row_stream_v3_functional.log`，终止标志
`COMPLEX_QUANT_ROW_STREAM_FUNCTIONAL_PASS`。正常完整任务周期：

| 算子，256项 | 原块式/拍 | 整行流水/拍 | 周期减少 |
| --- | ---: | ---: | ---: |
| QADD INT8 | 943 | 506 | 46.34% |
| QADD INT16 | 1615 | 602 | 62.72% |
| QMUL INT8 | 559 | 250 | 55.28% |
| QMUL INT16 | 975 | 346 | 64.51% |
| REQUANT INT32→INT8 | 623 | 314 | 49.60% |
| REQUANT INT16→INT16 | 911 | 282 | 69.05% |

反压下上述INT16 QADD/QMUL及两种REQUANT分别632/375/338/302拍；其反压相位随
全套测试推进，不能把不同任务相位的旧新结果当成严格同相位A/B。计算窗口含填充/
排空：256项单通过128/134=95.522%，QADD384/390=98.462%；128项单通过64/70=
91.429%，没有将短任务或整任务宣称为95%。

`complex_quant_row_stream_v3_fuzz.log` 的109组对照通过，覆盖16/20/24/64/128/252/256项、
INT8/INT16/INT32输入与合法INT8/INT16输出、同址REQUANT、随机输入和Q31参数极值、
qparams故障、中/末输入故障、首/末输出故障及非法参数。正常逐字节等价；故障检查
状态/首次故障地址、无提前DONE、全部已接受请求退休，并断言反压请求载荷保持。
行级预取会改变读取失败之前是否已写出数据，因此故障进度按实际成功提交前缀报告，
不把旧块式部分写回数量作为必须一致的数值输出。

将旧参考明确放入test-only文件，加入 `make -C rtl/engines complex-quant-row-stream`。
正式命名/文件表整理后的归档为 `.work/vu13p_goal_20261024/quant_row_production/`，
`complex_quant_row_production_test.log` 同样109组通过并以
`COMPLEX_QUANT_ROW_PRODUCTION_TEST_PASS`结束。测试旧参考不进入生产源表。
全部构建/仿真在远端执行，32路构建、单线程单元仿真；源码/归档身份见对应manifest。

同器件VU13P-2、5ns/.2ns uncertainty、2综合线程，v3叶级setup为+1.824ns，旧块式
+1.753ns；两者综合后hold均−.149ns，不能称为物理时序通过。通用完整Complex另以
5ns/.2ns/1ns IO、真实寄存父上下文、SLR0执行布局布线，日志
`complex_quant_row_production_impl.log`，监督PID3836722；完整setup/hold/routing仍待取得。
原生产Complex、Matrix/Vector及私有validation物理任务未被终止或覆盖。

### 真正ChatML问候及三轮测试

原三轮任务 `soc_final_stream_prefill_chat_20261024_0629` 继续。另复用该已构建二进制启动
`soc_final_stream_nihao_real_prefill_20261024`，监督PID3832886、
实际模拟器PID3832951：输入“你好”，允许完整生成至EOS或64token，不是单token夹具。
保留32K容量、DDR时序、200MHz/AXI256、2仿真线程；初始KV全零，完整真实ChatML
前缀逐位置执行。没有使用固定前缀KV或host代算，冻结的frontend及binary哈希写入manifest。

该问候任务暂用Q31改造前的final-stream二进制，用于尽早取得完整SoC回答对照；不冒充
已经包含新Q31。首次启动因远端同步树不含.git而在 `git show` 处明确终止，尚未启动
模拟器；改为上传冻结frontend源码后再启动，旧三轮进程完全未动。日志目录统一为
`.work/logs/vu13p_timing_20261023/`，同前缀 `.stdout` 只显示解码后的UART对话，`.sim.log`
保留原始UART和周期遥测。当前图仍为argmax诊断，manifest的release_acceptance=false；
尚未取得完整UART回答，不能称长对话语义或10 token/s已验收。

另核对CPU等待方式：软件IRQ等待实际执行WFI，但当前CPU的idu_decode把WFI作为NOP。
因此等待NPU时仍会退休软件循环指令，不能把高CPU退休数解释为模型大量回落CPU。
本轮未修改CPU设计，也未通过跳过CPU执行或预填KV加速RTL验收。

### 正式提交后的32K/DDR三轮整机核验

正向实现与设计/面积/功能日志已提交 `4f828b3`。直接压缩同步当前工程的666个必要
源文件到远端同路径，没有remote_sync副本或模型重传。新整机任务
`soc_quant_row_prefill_chat_20261024_0730`，监督PID3838600，07:31:05完成127.755秒
Verilator构建并实际进入仿真，模拟器PID3840522。manifest的sources_stable_through_build
为true，源基线4f828b3；工作区已有typed-argmax集成仍按实际文件hash登记，不混称干净HEAD。
32线程构建/2线程仿真、O3/clang、200MHz、NPU/系统AXI256、DDR时序、32K容量、零初始KV、
真实ChatML、三轮每轮341生成token上限均保留。包SHA仍为9644e516…60ba1。

远端 `.work/logs/vu13p_timing_20261023/soc_quant_row_prefill_chat_20261024_0730.stdout`
已显示32K容量UART对话界面；同前缀.sim.log保存原始UART和性能计数，.build.log及
.manifest.json保存构建与身份。新Q31完整Complex物理任务日志仍为
`complex_quant_row_production_impl.log`，源为独立冻结的通用实现；此前物理/整机任务
全部保留。尚无完整回答回合或token/s实测，release_acceptance仍为false。

后续浮点后处理审查否定了一项不成立的推断：CModel的FP32_REQUANT循环会调用倒数函数，
但RTL已在 `control_admission_step` 发出MA_QFP32_RECIP_SCALE、在math_step保存结果，
逐元素MA_F2I只执行MATH_MUL。未增加重复的倒数缓存；实际待流化的是乘法/转换和访存
服务，不能按参考软件的函数调用次数推断硬件算术占用。


## 2026-10-24：通用 FP32 重量化流与数学入口队列

基线 a213f02。先核对 RTL，确认原 MA_QFP32_RECIP_SCALE 每任务只求一次倒数，逐元素
MA_F2I 为 MUL；本轮没有添加无意义的倒数缓存。新通路复用同一动态A8客户端、L1接口、
共享数学端口和两条FMA，增加两条标准转换流水及四个同步输出RAM bank。单行16～256项
完整beat、普通INT8/INT16和compact-A直接走流式路径；同址等未匹配合法任务保留旧路。
参数、指令、正有限任意FP32 scale和数值合同不变，没有模型特化或新增浮点乘法器。

私有v1已有完整Complex正常/反压与36组逐字节旧新对照；v2把源载荷改为标准两项
CUT_READY FIFO，并为math入口加队列。v2未显式保持原公开的标量单在途/同类流准入，
因此未合入其math实现。v3增加外部在途计数，将FIFO和核心内部请求共同计数，标量仍
单在途、EXP流只接同类并在切换前排空。正常连续EXP的前512次请求仍512拍发射。

远端 `complex_fp32_requant_stream_v3_full.log` 完整Complex正常与反压通过；数学分发
1101请求分别2419/3304拍，first_stream_span分别512/956，保留原ADD延迟限制、结果保持、
复位与反压检查，没有放宽断言。`complex_fp32_requant_stream_v3_equiv.log` 的36组通过：

| 实际完整引擎任务 | 标量/拍 | 流式/拍 |
| --- | ---: | ---: |
| 128项FP32→INT8，scale=1，正常 | 6356 | 322 |
| 256项FP32→INT16，scale=0.5，正常 | 12372 | 434 |
| 256项FP32→compact-A INT8，scale=1，正常 | 12372 | 434 |
| 256项FP32→INT8，scale=0.5，反压 | 13038 | 467 |
| 256项FP32→INT16，scale=1，反压 | 13042 | 509 |
| 16项FP32→INT16，同址兼容回退 | 1167 | 1167 |

该A/B的两个引擎都包含新math入口，差别仅为ENABLE_FP32_REQUANT_STREAM；不将它
冒称原a213f02标量的完全同周期比较。scale覆盖1、0.5、0.3、0.7、最小subnormal、最小normal、
最大finite及2的幂；输入含正负零、half tie、NaN/Inf、极值和随机位型。正常输出和padding
逐字节相同；参数读、中间输入、首/末输出故障、非法参数及描述符均检查状态/首次故障
地址、请求保持、无提前DONE、所有已接受访存排空。读取失败时新整行策略可能尚未写回，
不强求旧标量部分提交数量相同。尚不据此宣称CPU/CModel的全部IEEE边缘行为一致。

同一新流模块在 `complex_fp32_requant_stream_v2_asymmetric.log` 另通过6组不等延迟/反压
测试：两个身份lane模型分别7/23拍，且一lane每128拍有约50拍暂停，验证源FIFO、分lane
握手/返回、compact填充和输入/输出故障排空。该模型只证明握手，浮点数值仍由完整引擎
A/B证明。生产测试规范化为 `make -C rtl/engines complex-fp32-requant-stream`；test-only
identity模型和旧模式参数不引入额外生产算术资源。

新流模块v2/v3算术完全相同，VU13P-2、5ns/.2ns、2综合线程的叶级综合为1500 LUT、
1711 FF、2块BRAM36等效、0 DSP、0 distributed RAM（另7个shift-register LUT），setup
+2.219ns。这只是独立接口/控制/转换与RAM，不包含其复用的FMA/math；不能据此报告完整
Complex面积或物理通过。综合日志为 `complex_fp32_requant_stream_v3_synth.log`。

正式干净生产归档身份见 `.work/vu13p_goal_20261024/fp32_requant_production/manifest.json`。
完整通用Complex物理任务 `complex_fp32_requant_production_impl.log` 已启动，监督PID3858611，
实际Vivado PID3858787；保持5ns/.2ns/1ns IO、SLR0和真实寄存父上下文，全部操作参与，
只保留根复位false path，未放宽时钟或IO约束。旧物理与完整SoC任务均保留。

### 已终止的时序反例与修复依据

此前私有validation-register物理任务已于07:44:15明确失败，不再将它列为运行中：setup
−1.525ns、TNS−1113.062ns/2136端点，hold+0.010ns、零失败、routing error/gap均为0。
07:57完成的setup审查将失败端点分类为core2005、parent64、cross-boundary67；内部最差
从Online valid_length[2]进入共享ADD special_result0[10]，19级、数据延迟6.064ns，其中
逻辑1.820ns、布线4.244ns。证据为 `complex_registered_validation_setup_audit.log` 和
对应setup_audit报告。故不能把该违例全部归因于核验壳IO；新增math入口队列的物理收益
仍须等新的全核布线，validation候选本身没有合入。


生产命名/源清单整理后的独立归档再次执行正式target：
`complex_fp32_requant_production_test.log` 以 `FP32_REQUANT_PRODUCTION_TEST_PASS` 结束，
包含36组完整引擎数值/故障对照和6组不等lane反压/错误排空。该次编译与仿真均在远端，
32线程构建、单线程单元仿真；正式归档的candidate_tree为
`d5c01270f5f6dbfbd45dbdfb358d520c78fc02b2`，未夹带现有typed-argmax等外部工作区修改。


### 正式合入及新完整SoC任务

正向修改已提交 `f05c507`。直接压缩同步669个实际工程源文件后，启动
`soc_fp32_requant_prefill_chat_20261024_0820`，监督PID3860908、frontend PID3862326、
实际模拟器PID3862369。08:21:28完成142.415秒Verilator构建并进入运行；manifest确认
构建期间源摘要稳定。仍为32线程远端构建、2线程-O3/clang仿真、200MHz、AXI256、
DDR时序开启、32768容量、零初始KV、真实ChatML prefill、三轮每轮341生成token上限。
immutable package仍为9644e516…60ba1，没有重传模型或注入固定前缀KV。

远端日志目录 `/media/proj_tmp/Transformer_NPU/.work/logs/vu13p_timing_20261023/`：
`soc_fp32_requant_prefill_chat_20261024_0820.stdout` 为解码UART对话，`.sim.log`保存原始
UART/周期遥测，`.build.log/.manifest.json/.package.sha256/.build.sha256` 保存构建和身份。
已出现32K容量对话界面并接受输入，尚无完整回答回合；图仍为argmax诊断，官方sampling、
长对话语义和10 token/s均未验收，release_acceptance=false。所有旧后台任务继续保留。


### 二进制幂倒数的隔离实验与真实模型适用性

没有把一次任务倒数误写成逐元素开销。本轮另检查能否缩短这个固定启动成本：正常
二进制幂的倒数可直接变换指数，最大正常幂2^127须返回subnormal 2^-127。远端
`complex_recip_power_screen.log` 覆盖两种符号、254个normal指数，共508项，与当前
fp32_reciprocal_approx合同全部相同。随后冻结9b9ac4d源码，对原math recipe与仅增加
此分支的私有候选运行相同1625项完整math-dispatch测试；其中保留原1101项，增加508项
幂倒数和16项非幂/subnormal/零/NaN/Inf/极值，并保留ADD延迟、连续512项II=1、复位及
反压断言。原版正常/反压64675/67487拍，候选6140/7915拍，数值全部通过。
对应日志 `complex_recip_power_baseline.log`、`complex_recip_power_candidate.log`，候选仅在
`.work/vu13p_goal_20261024/recip_power_candidate/`，没有写入生产RTL或运行中的SoC。

然而真实不可变包的constants.bin中，24个通过QFR1完整参数检查的静态记录全部为
非二进制幂：例如0x3b21d053=0.00246908213、0x3cbb086d=0.02283116616。该数量仅统计
静态记录，不等同于动态调用次数；但足以否定“该微优化能加速当前主要FP32重量化”的
推断。因此不为合成夹具的周期改善修改默认RTL，更不会强迫模型scale变为2的幂而
改变既有精度。后续若要消除静态scale的任务倒数，应先研究由编译器预计算同合同的
倒数及显式参数格式，独立校验驱动/CModel/RTL和动态更新语义，不能隐式复用保留字段。


### 最新运行进度、布局审查与UART验收缺口

新f05c507整机任务推进至3M周期、host wall490.918s，提交7892条、处理7955条，program
error=0。FP32_REQUANT活动11928拍，Matrix/Complex活动1989100/379035拍，重叠120761拍。
仍在第一个真实prefill位置，没有把这些周期换算成回答token/s，也未把不同运行进度的
累计占比当作严格A/B性能结论。实际模拟器PID3862369当时仍在运行。

另直接复用同一新二进制启动 `soc_fp32_requant_nihao_real_prefill_20261024`，监督PID3867025。
输入完整ChatML“你好”，最多64生成token或EOS；保留32K容量、真实零KV prefill、DDR
时序和2线程，不重新编译、不使用固定前缀KV。frontend摘要须与父构建manifest相同。
同前缀 `.stdout/.sim.log/.manifest.json` 保留UART界面、原始记录和身份。旧“你好”和
全部三轮任务继续保留，未因等待过长重启。

对生产7c714dc的不可变post_place.dcp完成审查：global setup−1.176ns，最差为父上下文
activity_o[50]，clock insertion2.842ns、数据2.099ns、输出预算1ns；这是Fully Placed，
还不是最终route结论。`complex_current_production_place_audit.log` 保存完成标志；另运行
`complex_current_production_place_core_audit.log` 分类核内/父级/跨边界端点。不能因为最差
一条位于外部便声称内部时序通过，所有原完整route任务仍保留。

本轮进一步核查发现正式验收还存在软件输出范围差异：interactive的
flush_pending_uart仅由CPU发送 `SOC_QWEN25_CHAT_TOKEN` 数字记录，host frontend解码
并打印文字；固定oracle模式才通过CPU UART发送oracle词表中的文字和OSC时间记录。
因此目前交互任务用于整图推理/IRQ/KV/数值检查，不能直接等同于“CPU发出完整任意回答
文字”的性能验收，`analyze_qwen25_full_benchmark.py`也只接受固定FULL测试记录。

下一阶段需由编译器导出完整词表的token→原始字节表，CPU在NPU下一步推理期间查表并
发送UART文字；必须支持跨token UTF-8字节片段、特殊token空输出和非法ID拒绝，不能
使用测试答案的有限oracle词表替代。计时按最后一个可见UART字节完成，另列TTFT、
decode、prefill与宿主仿真耗时。现有官方sampling未接入也是独立未完成项；本轮没有
改变argmax来掩盖该缺口，完整长对话语义与10 token/s目标仍未验收。


## 2026-10-24：PV读取游标寄存与小位宽信用

生产7c714dc post_place审查完成：64个parent及461个core setup失败端点；核内最差
−0.722ns，从u_value_frontend/u_chunk.retired[5]到Online状态，24级逻辑，数据5.356ns
（逻辑1.350、布线4.006ns）。这只是Fully Placed，不是最终route；真实证据在
`complex_current_production_place_core_audit.log` 和place_core_audit/core_paths.rpt。

针对该路径，行读取器将字节游标/首beat偏移直接寄存，另以小位宽P保存在途信用，
不再把宽I-R及首beat移位减法接到PV覆盖判断和全局状态。I、R保留用于结束/故障，
断言P=I-R；无新增算术级或读延迟，没有使用false path掩盖问题。

远端 `complex_row_reader_cursor_functional.log` 通过独立行读取及完整Complex正常/反压；
`complex_row_reader_cursor_online.log` 通过4路共享FMA、隔离停顿相位的Online全套测试。
276条ONLINE_PV_RETIRE_DIGEST与score-cache-tag基线逐条一致，包含地址/数据/状态，
不能用两个空列表相等作为证明。前一次完整引擎日志中无该digest，未将其误记为等价。

16KiB chunk参数、VU13P-2、5ns/.2ns、2线程、同一叶级OOC：LUT211→177，FF102→121，
CARRY8 15→12，RAM/DSP均0；综合setup+3.052→+3.192ns。数据见
`complex_row_reader_cursor_synth.log`、/tmp/npu_goal_20261024/row_reader_cursor/synth/。
该局部资源和综合余量不能代替全核200MHz布局布线，原全核route继续运行。
候选身份见 `.work/vu13p_goal_20261024/row_reader_cursor/manifest.json`。

## 2026-10-24：完整词表的真实 UART 输出门禁

原交互固件只发送 ID，宿主解码；它不能证明 CPU UART 文字输出的完成时间。新路径将
tokenizer 编译为有边界检查的 NPUTOK1 表，固件对每个 token 按八字节记录查表，再输出
长度帧及原始字节。NN 指令、量化权重、常量、KV 与位置程序均未改变。升级工具生成新
包并保持原包不可变；全包对照证明摘要及 tokenizer 区域以外逐字节相同。

真实词表有151936项，151665个有效 ID、14个特殊 ID、271个缺失 ID 显式拒绝，最大
片段128字节，编译表2191622字节。所有有效 ID 的独立 C 查找与官方 Rust tokenizer
逐项对照；另检查中文/技术文本多 token 拼接。记录为远端
`/tmp/npu_goal_20261024/uart_text/real_table_validation.json`。

最终 `uart_text_final_compiler_driver_frontend.log` 完成34项 Python 检查、独立 C++ 串行
帧/时间线测试及 RV64 `-O3 -Werror` 正常模型固件编译，ITCM 25512字节。依赖文件生成
与显式默认目标同时加入 Makefile，避免头文件变化后旧对象未更新，或包含 .d 后默认只
构建某个对象。独立传输固件与正常模型固件使用不同源文件/输出目录。

完整 SoC 传输测试实际运行80222周期，发送12项：拆分中文字符、“!”、ESC/BEL/NUL/换行
及空 EOS，期望原始字节 `e682a8e5a5bd211b07000a`。最终分离 stdout/stderr 后，
`uart_text_soc_transport_smoke_split.verify.log` 为
`UART_TEXT_REAL_RV64_DDR_UART_TRANSPORT_PASS tokens=12 no_model_inference=1`。
真实波形记录回放再经最终前端，`uart_text_actual_wire_frontend_replay.log` 为
`UART_TEXT_ACTUAL_WIRE_FRONTEND_REPLAY_PASS no_model_inference=1`。不使用该测试时间
估算模型速度，也不宣称这12项为NN生成。

初次合并 stdout/stderr 的测试在 Python 解码阶段失败：导入 UART RTL 的 `$fwrite` 在
TX FIFO 入队时先回显字节，与串行接收生成的控制记录交织，导致重复或不合法UTF-8。
这不是串行引脚模型出错。前端现保存二进制 `.sim.log.stderr`，聊天 `.stdout` 只展示
实际引脚接收的字节；缺帧、与参考文字不一致及 EOS 处不完整字符均拒绝验收。

旧完整通用核 `complex_current_production_impl.log` 09:16终止：setup −1.156ns、
TNS −692.742ns/1807端点；hold +0.010ns、0失败。Q31行流版本终止为setup −1.293ns、
1808端点，hold亦通过。均不是200MHz通过。已用9f88eef干净提交归档启动新全核物理任务，
日志 `complex_row_cursor_production_impl.log`，监督PID3886325；原子块测试收益不替代它。
另对已终止的旧核 post-route DCP 审查内部/父上下文路径，PID3886326，日志
`complex_current_production_route_core_audit.log`。原Matrix、FP32行流和所有旧SoC仍保留。

以上日志目录为远端 `.work/logs/vu13p_timing_20261023/`。真实32K容量完整chat、正式
sampling语义及文字到达10 token/s均尚未验收；传输门禁只补齐输出来源及计时可信性。

### 真实文字输出的整机启动与布线内部审查

提交8e38e08后，远端源码压缩增量同步，新二进制使用clang O3、32构建线程/2仿真线程，
147.160秒完成Verilator构建。全部输入源摘要在构建前后相同。新包SHA-256为
`0366a0273919074f7f4a681ec11e708c7b2ec4124caa964587dbd2ed61e33aef`，仅增加完整词表
字节索引；零初始KV、200MHz换算、双侧256-bit与DDR时序模型保持。

三轮任务 `soc_uart_text_cursor_chat_20261024_0940` 实际PID3889397，收到固件
`CHAT_READY ... retained_context=0 kv_capacity=32768 uart_text=1`，第一轮104个真实
ChatML token。输入文件 `compiler/tests/data/qwen25_memory_explain_three_turn_zh.txt` 同时
包含开放解释与三项会话约定：项目“星河”、平台“山海”、数字314159，后两轮分别检查
延续和总结，不允许交换名称。每轮生成上限341，最多1023生成token，允许正常EOS；
实际生成数量、语义及输出速率须待完整结果后核验，不能由输入上限推断完成量。

另复用同一二进制并行启动 `soc_uart_text_cursor_nihao_20261024`，实际PID3890444：
完整ChatML“你好”30-token前缀、从零KV到EOS或64生成token，用来较早检查完整文字回答
及与同包CModel的关系，不作为长对话的替代。两个进程均确认R状态，未重启旧任务。
两个前缀的 `.stdout` 为真实UART文字界面，`.sim.log` 为ASCII遥测，`.sim.log.stderr`
为原始仿真诊断，`.manifest.json` 含源/包/配置身份。正式sampling仍未接入，故manifest
明确 `release_acceptance=false`，不能将argmax诊断版宣称正式长对话语义已通过。

旧通用核post-route审查结束：1807个setup失败端点分为父上下文64、核内1511、跨边界
232。核内最差 −1.092ns、数据5.729ns，其中逻辑1.804ns/布线3.925ns，共23级，从
`u_value_frontend/u_chunk/retired_q[8]` 经载荷覆盖/完成、后台SUM请求、共享数学ready回到
PV状态机。这说明不能仅把全局最差activity输出违例归为测试壳问题而忽略核内。

已有9f88eef游标/信用寄存和f05c507数学入口FIFO分别针对这条链的前后部分；新完整
物理任务PID3886469仍在运行，旧f05c507全核物理也保留。对后者post-place DCP另做
核内路径检查，PID3890052、日志 `complex_fp32_requant_place_core_audit.log`。尚无新
post-route通过证据，不通过放宽5ns/.2ns/1ns约束、添加false path或忽略setup来过门禁。
