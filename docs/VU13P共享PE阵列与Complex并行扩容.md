# VU13P共享PE阵列与Complex并行扩容

## 设计目标与计数口径

目标平台为 XCVU13P-2FHGB2104I，NPU 工作频率 200 MHz，L1 容量 2 MiB，外存 AXI
支持 64/128/256 bit，当前 SoC 性能配置采用 256 bit。完整模型吞吐目标为 10 token/s；
必须计入真实 prefill、持久 KV、DDR 时序和 CPU 串口输出，不能用局部峰值代替模型验收。

扩展阵列采用 128 个物理 outer PE，每 PE 每拍执行八个 W4A8 MAC。物理峰值为

$$
P=8\times16\times8=1024\ \mathrm{MAC/cycle},\qquad
2Pf=409.6\ \mathrm{GOPS}\quad(f=200\ \mathrm{MHz}).
$$

一次 MAC 按两次运算计数。该配置不等于 1.5 TOPS；需要更高峰值时必须继续增加物理运算资源。
W4A4 不属于本次实现。W6A8/W8A8、W16A16 和传统向量模式仍保留其既有数值语义。

## 同一PE bank的两种供数组织

物理 bank 按八个平面、每平面十六列组织。传统指令在 plane 0 上复用原有十六列；
其余平面不发射。扩展配置没有额外保留另一套传统 PE 阵列。4/8/16 PE 配置仍使用原来的
时分复用实现，通过公开的同一接口选择，便于保留面积配置与旧指令兼容。

M=1、K=128、N≤16 的 W4A8 group 将 K 分给八个平面。平面 p 对应 K[16p,16p+15]，
每平面只需两个 vector8 步。所有平面的第一个步与最后一个步分别同步发射，结果经三级
寄存加法树合并；每列为

$$
P_j=\sum_{p=0}^{7}\sum_{s=0}^{1}\sum_{i=0}^{7}
 A_{16p+8s+i}\,B_{16p+8s+i,j}.
$$

原始部分和以 48 bit 精确合并，不在平面间舍入。结果进入既有 group scale、仿射 zero-point
校正、宽定点累加和最终一次 RNE 路径，因此不改变 AWQ code、zero point 或模型量化合同。

传统 context clear 通过每 context/列的有效代际控制实现：未写入的新代际读零，首次有效 MAC
覆盖旧代际数据；seed 显式建立有效状态。非法/不执行的 dtype 不得使旧数据重新可见。

## L1取数与有界流水

独立 256-bit 读口由四个普通 64-bit bank 客户端组成。L1 仍是多 bank 伪双端 RAM，
没有引入真多端口 RAM，也不借助大 LUT RAM 复制数据。读口与 DMA 原生宽口、旧 Matrix
配置/结果端口独立排队，由原有 bank 仲裁处理冲突。

单 group 的 A 为 128 byte，K-major packed W4 的 B 为 1024 byte，共 36 个 256-bit beat。
最多八项读事务在途。八个 B bank 各为 512-bit×4，八个 A bank 各为 128-bit×2，保留
双 context 存储组织；每个 B 字容纳 K8×N16，固定连线转置给各 PE。当前执行控制逐 group
装入再计算，尚不能把两组缓存容量视作跨 group 取数/计算已完全重叠。

读响应带序返回；发现错误后停止新请求，但已呈现的反压请求保持到接受，并排空全部已接受
响应后才完成任务。错误 group 不发射 PE，后续合法任务不依赖复位恢复。

## 指令集成与兼容边界

扩展入口由 `PHYSICAL_PE_COUNT=128` 选择。Direct 私有子任务仅在完整 descriptor 与
既有 group Direct 描述一致，且 result-only、M=1、K=128、N∈[1,16]、地址满足对齐和
完整跨度检查时使用宽读前端。其余命令仍走同一 bank 的传统路径，并保留既有验证/错误状态。
编译器无需改变现有 group 静态指令或权重布局即可使用该路径。

`fast_l1_req_*`/`fast_l1_rsp_*` 从 Direct Engine 经 Matrix Engine、Matrix/Vector、
single-core engines 连接到 L1 fabric。SoC 仿真顶层开放实际物理 PE 参数，必须显式选择
128 后重新构建，不能把此前 16 PE 二进制的结果称作扩容成绩。

## Complex与后续吞吐匹配

Complex 通过 `ONLINE_LANES=4/8` 选择四或八个 FP32 PV lane，SoC 对应参数为
`NPU_COMPLEX_ONLINE_LANES`。八lane配置采用匹配的八 bank V/分子缓存以及独立128-bit V
读取口，复用原两条共享FMA并补齐六条FP32流水。逐 score 的 FP32 FMA 累加顺序保持不变；同一分子存在 RAW 相关，必须保留旁路、
覆盖信用和退休排空。参数容量不是实际吞吐，只有完整算子/模型测试才能证明扩容效果。

Matrix group 缩放、LM Head 的 W6/W8 传统路径、标量 EXP/分母递推和跨引擎事件调度仍须
分别测量。1024 MAC/cycle 是输入已就绪时的峰值；M=1 的权重流量至少为每 group 1024 byte，
而 256 bit×200 MHz 的原始上限为 6.4 GB/s。增加 PE 只能缩短计算部分，无法自动提高有效
DDR 带宽或消除重读取。10 token/s 必须按完整 UART 输出时间单独验收。

## 参考实现与物理核验边界

CModel的`matrix_physical_pes`允许4/8/16/128，`online_pv_lanes`允许4/8。新增硬件
没有改变数学定义，CPU量化golden仍适用；周期模型不能简单按PE数缩放。传统十六列命令在
128PE配置中使用plane0，不能把`16/128`截断为零，group controller与内存访问也不能删去。

Matrix OOC入口的第六个可选参数选择物理PE数；Complex OOC使用环境变量
`NPU_COMPLEX_ONLINE_LANES=8`。带父寄存上下文的物理核验同时驱动新宽读口的独立FF、
观察全部新握手输出，避免未连接端口使扩容逻辑被综合删除。目标仍为5ns时钟、0.2ns不确定度、
物理IO预算及真实setup/hold检查；不能将综合clock-only或post-place正WNS当作post-route通过。

## A取数与仿射校正归约融合

对于固定K=128的私有W4A8 group，仿射权重需要校正
$P_j-z_j\sum_i A_i$。A的四个256-bit响应已经在宽取数前端返回，因此用五级有符号
两输入加法树同时计算每拍32个INT8之和，再用16-bit寄存器合并四拍；范围为
$[-16384,16256]$，最后符号扩展为32 bit。该归约每拍接受一份响应，不额外访问L1，
不改变乘加、weight scale、宽定点合并或最终一次RNE。

Direct将归约能力、成功完成时的有效标志和结果分开传给group控制器。仅完整descriptor、
对齐和边界均符合宽路径条件时跳过独立ACT_SUM扫描；旧4/8/16 PE和不符合条件的命令保留原路径。
提前完成的下一组Direct结果必须同时保存对应的A和，并使用该Direct实际group索引更新缓存，
避免当前group控制状态已前移而污染后续命中。错误响应不提交有效校正和，仍排空在途读事务。

Profile退休逻辑独立为无额外存储的控制快照子模块，保持同拍Direct、对齐和profile更新优先级。
此组织只消除重复取数，不将硬件缓存大小或模型层号写死进控制器。端到端吞吐仍须由真实DDR
与完整对话测量，不能从单个group减少的拍数直接推断token/s。

编译器TargetConfig允许128物理PE，并将资源容量与普通命令的实际并行度分开记录。
普通DIRECT_GEMM仍仅启用plane0，`active_pe_count=min(16, physical_pe_count)`；
它的`logical_macs_per_cycle`不能写成1024。只有符合私有group入口的分K调度才能利用八个平面，
模型权重和既有指令无需重编码。此能力声明不等于编译器已完成大M批量prefill调度。

## Complex控制准入与tag时序

PV的下一score分母ADD由独立准备子模块保存待发状态。通用子模块允许clear取消未被接受的
REQUEST，但PV所有clear场景与有效REQUEST互斥：vector launch要求准备器空闲或READY，
row handoff要求READY，task start处于主IDLE且禁止请求。为该调用者显式启用互斥合同后，
请求valid只依赖寄存状态与allow_request，移除从V数据返回、行结束、clear绕回math准入的
冗余组合路径。通用默认行为不变；仿真断言继续禁止clear一个已接受的WAIT事务，并检查互斥前提。
这不引入新缓冲延迟、不改变请求次序或算术结果，也不能用不成立的时序例外代替合同证明。

FP32转换tag的七级、每级7-bit延迟与数据严格同行；禁止这一小段被提取为SRL，保留FF以便
物理实现修复短路径hold。转换延迟、tag索引和RAM写回时刻不变。物理核验壳另外将输出签名
观察寄存与核内反馈分离，并允许输出FF放入IO位置；只增加核验签名的一拍观察延迟，生产接口
不变，原IO时序预算与全部核内setup/hold约束保留。最终结论仍以post-route为准。

## SoC chat构建配置

根目录`make qwen25-soc-chat`的构建默认选择128PE、8路PV、NPU/系统AXI256；通用SoC RTL
默认仍保留16PE/4路配置，专用chat构建显式传参。可用`NPU_MATRIX_PHYSICAL_PE_COUNT`、
`NPU_COMPLEX_ONLINE_LANES`、`NPU_AXI_DATA_WIDTH`和`SYSTEM_AXI_DATA_WIDTH`选择其他配置。
chat对象目录同时编码两侧总线宽度、PE数与PV lane数，根前端启动的路径与子make实际构建目录
一致；显式指定模拟器路径时，构建也使用该路径的父目录。配置选项不改变模型ISA或量化包。

大阵列仿真的遥测在正常百万拍窗口前增加10000/100000/500000拍启动点，保持实际UART文本
与遥测分流。计时仍使用CPU输出完整文字的实际周期，启动进度不是输出token，也不代表性能验收。
