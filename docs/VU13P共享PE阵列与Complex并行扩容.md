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
没有改变数学定义，CPU量化golden仍适用；周期模型不能简单按PE数缩放。普通Direct的新宽入口
在M/K两个方向分配八个plane；未接入该入口的特殊分组/量化命令仍复用plane0。旧物理分期参数
不能把`16/128`截断为零，group controller与内存访问也不能删去。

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
128PE配置下，满足通用tile入口的普通DIRECT_GEMM记录`active_pe_count=128`，W4A8峰值为
1024 MAC/cycle；特殊入口保留plane0的容量声明。模型权重和既有指令无需重编码。峰值容量不是
任意尾块的有效运算量，也不等于完整模型已经采用按层批量prefill。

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

根目录`make qwen25-soc-chat`、通用SoC RTL和SoC仿真Makefile默认选择128PE、8路PV、
NPU/系统AXI256；较小阵列通过实例参数保留。可用`NPU_MATRIX_PHYSICAL_PE_COUNT`、
`NPU_COMPLEX_ONLINE_LANES`、`NPU_AXI_DATA_WIDTH`和`SYSTEM_AXI_DATA_WIDTH`选择其他配置。
chat对象目录同时编码两侧总线宽度、PE数与PV lane数，根前端启动的路径与子make实际构建目录
一致；显式指定模拟器路径时，构建也使用该路径的父目录。配置选项不改变模型ISA或量化包。

大阵列仿真的遥测在正常百万拍窗口前增加10000/100000/500000拍启动点，保持实际UART文本
与遥测分流。计时仍使用CPU输出完整文字的实际周期，启动进度不是输出token，也不代表性能验收。


## 通用Direct的M/K共享映射

128个PE仍是同一物理bank，不为M=1和prefill另建乘法阵列。公开Direct的普通W4A8、W8A8、
W16A16描述符可使用宽入口：单tile的M/N为1..16，K为1..4864，支持compact/padded A、
M=1的compact C及读取INT32 C继续累加。更大M/N由编译器分块；独立重量化和特殊部分和格式仍经
原控制端复用同一PE bank，不能把那些格式未经验证地解释成普通Direct。

令并行行数$R=2^{\lceil\log_2(\min(M,8))\rceil}$，K分片数$S=8/R$。plane $p$计算行
$p\bmod R$，K组为$step\times S+\lfloor p/R\rfloor$；每PE每拍分别容纳8/4/1个
W4A8/W8A8/W16A16 MAC。M>8使用第二行块，同一缓存中的B继续广播。三个精确48-bit合并级
只归约属于同一输出行的K部分和；行之间不相加。16个单读单写BRAM bank保存各行列的48-bit
部分和，输出时一次INT32饱和，C种子先符号扩展再参加累加。

操作数缓存用规范SDP RAM，保存最多16个K向量步；同步读和两项packet FIFO有独立信用。
A/B响应错误停止新请求、维持已经拉起的受阻请求并排空在途事务；C读写错误返回任务错误，后续
新命令可恢复。默认16PE路径和原私有K128分组入口均保留数值及反压兼容。

N=16、K充足且M按1/2/4/8分配时，所有128PE都能在计算拍工作，W4A8容量为1024 MAC/cycle，
200MHz对应409.6 GOPS（MAC计两次运算）；W8A8为512 MAC/cycle，W16A16为128 MAC/cycle。
N很窄、M非二次幂、K尾部或工作量不足时会掩码部分PE，不应声称这些任务也有1024个有效MAC。
输入装载、部分和合并、输出握手不属于满阵列计算拍；当前有界缓存控制仍有这些间隙，不能据此
声称全任务利用率达到95%。

## 快速prefill的量化Linear片段

`compiler/tvm_backend/quantized_prefill_linear.py`按可用L1选择1..4个token row及双缓冲面板组。
每个row保留独立的Dynamic A8、clipping、宽定点累加、最终INT16输出scale和一次RNE；静态W4
码本、zero point及profile不改。四行共用一次权重/profile DDR搬运，相关读取量为四次独立调用的
四分之一。source、codes、state、wide、shift、summary、output及两个权重/profile bank均有
不重叠的64-byte对齐分配；当前分组ABI将该scratch限定在第一MiB，2MiB硬件不等于已用满2MiB。

片段同时提供DMA AREF所需的GADDR基址表，禁止将40-bit地址截断为24-bit偏移。宽projection的
指令分成有界事件epoch，通过稀疏的ordered EVENT_REARM_RANGE排空旧任务再复用ID，保留epoch
内部DMA/Matrix重叠。编译器和驱动必须采用片段给出的基址配置。每行独立A8的最后一个操作成为
首个Matrix命令的依赖，避免把旧单行操作名误用于多行双缓冲。

该片段是批量Linear的可编译试验接口。分组控制器目前仍逐row调用私有split-K计算，再进行分组
scale合并；它并未自动改成一次多行raw-result回传。完整prefill必须按layer组织多个token、保持
各自activation，按绝对position做RoPE，并正确处理causal attention、KV更新和最后一行LM-head。
现有SoC chat程序尚未切换到完整按层批量入口；不能把片段的75%静态读取节省外推为完整首token
四倍加速，或据此宣称10 token/s通过。


批量描述符的wide、shift、FINAL output指针已经含当前tile列偏移，因此最小region长度必须为
$(rows-1)\times row\_stride+tile\_columns\times element\_bytes$，而非$rows\times N$
对应的完整行长度。shift按8byte、INT16输出row按8byte对齐；四行scale至少16byte，不能截断
row-count的高位。RTL/CModel/assembler采用同一检查。编译片段当前对非8列倍数的N选择单行，
避免把未填充的连续row布局误用成硬件的对齐stride；后续可由编译器显式padding推广。


原生cmd128前端会设置numeric_cfg的饱和位，并在compact-A的0x60字段写入整块A跨度；
旧手写descriptor也存在该字段使用单K组跨度的形式。宽入口只接受这两种已定义形式，并按
M/dtype推导真正的组步长；其余numeric扩展仍拒绝，不能通过照抄未知字段绕过验证。原生前端
到宽tile的组合回归覆盖1260组shape/精度/布局/累加配置；执行回归另外使用原生饱和位与整块
A跨度跑实际PE、RAM、反压和故障恢复，避免只以手写描述符证明软件入口吞吐。

C种子、输出偶数列暂存、打包输出和raw-result寄存器不需要异步复位，因为消费者受有效状态
控制。它们在独立posedge数据块更新，CE和原更新拍保持一致；状态、信用和请求有效位继续
异步复位。此分离避免把未复位payload与异步复位控制混在一个块中，便于综合推导规范数据FF。

## 有界多行 Linear 的 SoC 接口

`quantized_prefill_soc_package.py`把前述 planner 的真实 cmd128、静态描述符、原始 W4 panel、
profile、逐行 FP32 输入和可写工作区链接到一个连续 DDR 镜像。1..4 行均保留各自动态 A8
scale、64-byte 状态、宽累加区、INT16 输出和输出 scale；不能把第一行的量化状态广播给其他行。
数据搬运全部由指令中的 DMA 完成，RV64 仅设置地址窗口、提交程序、等待 PLIC 中断并校验小型结果。

回归镜像沿用 Q25M4S1 的 256-byte 包头，flag bit 3 表示批量扩展，原 reserved 字段保存行数，
byte 200 的 uint64 保存逐行输出 scale 在包中的偏移。DMA 使用 selector 1，GADDR1 为包的
物理基址，AREF 低 24 bit 是包内偏移；外部描述符指针为完整的 40-bit 绝对地址。编译时拒绝
超出 16 MiB DMA 窗口或 40-bit 地址空间的镜像。旧单行包不设置该标志，继续使用原窗口与工作区布局。

四行版本使用外部 v4 Matrix 描述符。scheduler 的准入合同必须与 Matrix decoder 一致：
field 48 允许 v2/v3/v4；单行 inline/continue 仍仅允许 v2/v3；Dynamic-A8 仍仅允许 v1。
v4 的行数和区域范围由真实 Matrix decoder 再验证。不能仅因计算单元支持 v4，就认为前端、
描述符缓存与 scheduler 已全部支持，也不能放宽未知版本的验证来使测试通过。

SoC 回归还执行一条原生 cmd128 `DIRECT_GEMM(M=4,N=16,K=128)`，使用同一组 128 PE。
C panel 的每个列对占 16 个 64-bit 行槽；DMA 只取四个有效行槽，与独立整数矩阵积精确比较，
不把 panel 误当作连续 row-major，也不依赖未写 padding 的初始值。128 PE/8 路 PV 及总线配置
同时编码进对象目录；小型回归的 ITCM/DTCM 路径可独立配置，重建不会覆盖后台对话的固件。

在远端使用如下入口；`PREFILL_LINEAR_ROOT`选择有足够空间的独立输出目录：

```bash
make -C soc sim-prefill-linear \
  PREFILL_LINEAR_ROOT=/tmp/npu_soc_prefill \
  CROSS_COMPILE=/usr/bin/riscv64-unknown-elf- \
  RISCV_SYSROOT=/usr/lib/picolibc/riscv64-unknown-elf
```

此入口验证真实 DDR 时序、取指、DMA、Matrix/Complex 和中断完成链路中的 Linear。
完整模型的层内多行排布、逐位置 RoPE、causal attention、KV 写入顺序及只对最后一行计算 LM-head
仍需由 full-model prefill 导出器整合；不能把这个片段的权重流量收益或单个 Linear 耗时当作
完整对话的性能和语义验收。Q25FUL2 的单 token prefill 入口保持原行为。

## 分组缩放的并行供给与统计合同

ACCUM 按列号模4交错分配四条 II=1 定点缩放流水，每路依次处理至多四列。
第零路与 REDUCE/FINAL 共享现有乘法器，其余三路仅服务 ACCUM。每路复用相同的
仿射校正、指数对齐、溢出检查与64-bit未舍入宽累加定义；Q31参数仍只有24个有效位。
公共行尺度在分组合并后应用，最终输出仍只做一次RNE，不引入逐group舍入。

控制器以所有有效lane的发射完成作为profile可覆盖条件，以所有已接收结果退休作为任务完成条件。
短tile屏蔽空lane，错误也要排空全部有效lane及已经接受的L1/Direct事务。按固定column/lane归属
写宽累加寄存器，避免任意四写口交叉开关；同拍各lane提交的common shift先更新对应列，tile shift
取最大值，保证不同group/列的公共指数不因提交顺序改变。

SoC遥测`matrix_perf_contract=2`逐拍采样物理PE执行、有效PE数、输入接受和计算请求窗口。
`active_slots/available_slots`是包含供给气泡与首尾排空的窗口利用率，不能与任务busy率混淆。
旧版在Matrix外层任务结束时读取Direct局部计数，无法可靠覆盖内部多个子任务；分析工具拒绝
把旧合同报告为真实PE利用率。DDR带宽则以实际AXI/DDR握手拍统计，原native DMA没有经过旧MIF
观察点，因此旧MIF idle计数不能代表外存空闲。

M=1、K128、N16时2048个MAC至少消耗128B激活加1024B权重。无跨行/跨token权重复用时，
其算术强度约1.78MAC/B，256-bit每拍满载也仅能持续供给约56.9MAC/cycle。1024MAC/cycle
峰值应通过多行prefill的权重复用发挥；持续decode不能仅靠增加PE达到95%的全时间峰值利用。
优化顺序是移除控制/缩放气泡、预取并重叠取数与计算，再依据实测bank冲突和驻留工作集决定L1扩容。
