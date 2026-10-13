# Matrix 多位宽共享端口与数值边界审查

日期：2026-10-11。范围为当前四物理 PE 的通用 Matrix/Vector 实现；OOC 目标 125 MHz，全 SoC 目标 100 MHz。

## 1. 统一端口的含义

相同物理计算网络在不同精度下必须保持相同的接口容量、握手和流水线边界，模式改变数据切片、符号解释、部分积位权和有效元素数量。不能为每个模式另建一套完整乘法器或输出网络。

这个要求不意味着输入、乘积、累加器三者必须有相同位数。乘法需要容纳完整乘积，累加还需要进位空间。例如八个 4×8 单元的原始部分积为 96 bit；拼接得到四个 8×8 完整乘积只需 64 bit，一个 16×16 完整乘积只需 32 bit。统一物理接口时，较窄模式应使用同一最大宽度接口的明确切片和扩展规则，不能截掉较宽模式需要的高位来凑齐宽度。

还要区分“物理叶端口总宽”和“唯一输入数据量”：拼成较宽乘法器时，多个叶单元会复用同一个输入切片。重复广播连线不会增加独立的外存读取需求。

## 2. 当前乘法网络

每个 PE 含八个 4×8 乘法叶；四个物理 PE 在四个 phase 中覆盖十六条逻辑 lane。现有接口和调度保持不变。

| 模式 | 每 PE 的数学运算/拍 | 每 PE 有效 A/B 输入 | 每 PE 原始叶乘积总宽 | 四 PE 峰值 |
| --- | --- | --- | --- | --- |
| W4A8 | 八个 INT8×INT4 | A 64 bit，B 32 bit | 8×12=96 bit | 32 MAC/cycle |
| W8A8 | 四个 INT8×INT8 | A 32 bit，B 32 bit | 8×12=96 bit | 16 MAC/cycle |
| W6A8 | 四个 INT8×INT6，权重先符号扩展为 INT8 | A 32 bit，B 四个 byte 槽 | 8×12=96 bit | 16 MAC/cycle |
| W16A16 | 一个 INT16×INT16 | A 16 bit，B 16 bit | 8×12=96 bit | 4 MAC/cycle |

所有模式的 PE 内部入口固定为 A 64 bit、B 32 bit；上游面板槽仍各为 64 bit，保持既有面板布局。W4A8 中叶单元的 4-bit 输入是权重，8-bit 输入是激活；W8A8/W16A16 中按激活 nibble 和权重 byte 构造部分积。因此叶端口名与模型的 A/B 语义不能直接等同。

对有符号 INT8，令低 nibble 为无符号 $a_0$，高 nibble 为有符号 $a_1$，则

$$a=a_0+2^4a_1,\qquad ab=a_0b+2^4a_1b.$$

INT16 则使用三个无符号低 nibble 和一个有符号高 nibble，以及无符号低 byte、有符号高 byte：

$$a=\sum_{i=0}^{3}2^{4i}a_i,\quad b=b_0+2^8b_1,\quad ab=\sum_{i=0}^{3}\sum_{j=0}^{1}2^{4i+8j}a_i b_j.$$

这样八个相同的 4×8 叶即可完成一个 INT16 乘法。低切片必须零扩展，高符号切片必须符号扩展；不能将所有 nibble 都解释为有符号 INT4。

当前 PE 把这些乘积归约成该输出上下文的贡献，并不是每个乘法叶独立输出一个矩阵结果。八个 MAC/拍也不等于八个独立输出元素/拍。端口宽度相同本身不能证明带宽或 PE 利用率达到目标。

## 3. 已统一的物理边界

在 `npu_engine_pkg.sv` 定义并应用明确的定宽类型：

| 边界 | 定宽 | 语义 |
| --- | --- | --- |
| `npu_matrix_pe_operand_t` | 64 bit | PE 激活 A 输入；模式选择有效切片 |
| `npu_matrix_pe_weight_operand_t` | 32 bit | PE 权重 B 输入；各模式共享，去掉无消费者的高 32 bit |
| `npu_matrix_cell_operand4_t` / `npu_matrix_cell_operand8_t` | 4 / 8 bit | 叶乘法器固定输入；符号位解释单独控制 |
| `npu_matrix_cell_product_t` | 12 bit/叶，八叶共 96 bit | 原始 4×8 部分积；另携带符号和模式信息 |
| `npu_matrix_pair_partial_t` | signed 17 bit/对，四对共 68 bit | 各精度共用的部分积合并边界 |
| `npu_matrix_accum_add_word_t` | 64 bit | standalone PE/分段加法器合同；正式通用阵列的折叠累加状态和加法均为 48 bit |
| `npu_matrix_accum_result_t` | signed 48 bit | PE seed、load、shift 和结果的共同外部合同 |
| `npu_matrix_logical_accums_t` | 16×48=768 bit | 十六逻辑 lane 的 load/read 接口 |

这些类型与原有 flat vector 完全同宽，不新增流水级、数据存储或有效吞吐量。叶乘法器的原始组合输出总宽始终为 96 bit，不能随 dtype 单独缩放接口。

还需要区别组合叶输出与真正的寄存边界。Direct 使用的 `PAIR_REDUCE_PIPE` 先合并同组两个叶产品，再保存四个 signed 17-bit group partial，共 68 bit；W4A8 合并相邻 dot 项，W8A8/W16A16 则包含高 nibble 的位权。W16A16 的无符号低 byte×低 byte 最大为 65025，需要 17-bit 有符号载荷。因此这里采用所有模式相同的 4×17-bit 边界是合理的，不能把它误写成八个 12-bit 产品寄存器，也不能只为低精度把公共边界压到 13 bit。原始部分积与合并后的部分和不是同一种数据格式。

通用 Direct 的上下文累加状态保留 48 bit；W4A8-only 内部可压缩为 33 bit，但对外仍符号扩展到 48 bit。Direct 结果暂存的 34-bit 编码保存 INT32 低位和两个饱和方向标志，普通输出进行 INT32 饱和，group partial 取原始低 INT32；它不是所有 48-bit 结果的无损编码。Vector 结果仍使用 PE 的完整 48-bit 读出路径。

位宽判断还必须包含 K 和已有部分和。若只考虑有符号乘积，且 $K\le8191$，保守的 dot 绝对值上界分别为

$$|P_{W4A8}|\le8191\cdot1024<2^{23},\quad
|P_{W8A8}|\le8191\cdot16384<2^{27},\quad
|P_{W16A16}|\le8191\cdot2^{30}<2^{43}.$$

因而 dot 本身分别需要 signed 24/28/44 bit；加上 INT32 C seed 后，W4A8 需要额外进位空间，不能直接使用 16-bit 累加器。跨任务部分和的 seed 范围、wrap/saturate 语义仍须另外遵守原合同，不能用一个 tile 的 K 上界证明任意次数的累加都不会溢出。

## 4. 输出与重量化匹配

Direct 数组公开完整逻辑结果向量，但写出按行和列对进行。当前 Direct 重量化实例显式使用两条 INT32 lane，而通用 `npu_matrix_requant_pipeline` 叶的默认参数是 32 lane。此前模块注释把默认叶参数与实际集成混在一起，本次已改正。两条 lane 能匹配当前每次提交的一对列，不意味着能在任意小 K 场景覆盖所有 PE 的持续计算；还要检查结果准备、写回和下一 tile 是否重叠。

分组重量化另有自己的数值边界：INT64×31-bit 正系数的完整乘积为 signed 95 bit；现有系数合同要求低七位为零，实际乘法使用两条 32×24 limb，并在合并后补回七个零。95-bit 产品、80-bit 对齐载荷、64-bit 宽累加状态是不同功能边界，不能只为端口“整齐”强制同宽或直接截断。它的当前 issue 是每三拍一列；16 列需要 48 个 issue 周期，最终排空和写回另计。

后续吞吐验收应比较同一 tile/group 的生产与消费时间，覆盖小 K、正常 K、不同精度和 DDR 回压。不能把“乘法器数×位宽”直接作为重量化 lane 数，也不能把一个逻辑向量端口当成一拍的实际结果带宽。

## 5. 本轮经过证明的位宽收紧

通用 scalar 重量化原来把 INT64×UINT32 的乘积及右移中间状态均保存为 128 bit。设

$$-2^{63}\le x\le2^{63}-1,\quad0\le m\le2^{32}-1,$$

则

$$-2^{95}<xm<2^{95}.$$

因此完整有符号乘积可由 96 bit 表示，绝对值和正右移后的商、舍入绝对值也可由 96 bit 保存。乘积、绝对值、商、舍入绝对值四处收紧；左移结果仍为 128 bit，保持负 shift 的原截断合同，公开的 128-bit product 端口仍从 96-bit 完整乘积符号扩展。

远端 8,192 组新旧数值对照覆盖 signed shift 的全部 256 种编码、四种 round mode、INT64 最值、UINT32 最值与随机值，并比较 product、移位结果、epilogue 输出、写数据和 strobe；全部通过。基线与候选 Matrix 完整回归均通过。

同一通用 Matrix/Vector Default OOC（125 MHz、uncertainty=0.200 ns、XC7A200T-3、threads=2）得到 **43,769→43,671 LUT，37,316→37,222 FF**。Setup WNS 保持 **+0.034 ns**，hold WHS 保持 **-0.011 ns**；仍存在 hold 失败，不能宣称全部时序约束通过。实验目录为 `.work/matrix_scalar_width_ab_20261011/`。

本轮统一 package 类型后的完整通用 OOC 复核已完成，仍为 **43,671 LUT、37,222 FF、0 LUTRAM、setup WNS +0.034 ns、hold WHS -0.011 ns**。多模式 PE 400,000 拍、W4A8 compact seed、array context、Matrix、Group Requant exec、Matrix/Vector 六项回归均通过。证据写入 `.work/matrix_port_contract_20261011/`；类型整理本身没有额外面积收益。

该 OOC 源码快照先于高/低 limb 的显式拼接书写清理；原来隐式截取低 96 bit 的表达式已改为显式拼出相同 96 bit，消除该处 WIDTHTRUNC 报警。清理后另一次完整 Matrix 回归和上述 8,192 组 actual-datapath 对照均通过。报告保留实际综合时的源码 SHA，不能把综合退出 0 等同于 hold 时序或全 SoC 部署通过。

## 6. 端口与拼接的可执行检查

叶乘法器输入、输出和 PE 的 pair partial 已使用同一 package 的定宽类型。PE 中 compact 与 generic 两个分支原本拥有完全相同的读出语句，现合并为一段共享读出逻辑，仅由既有扩展函数处理内部存储位宽。另删除了两个分支取值相同的 A-byte 索引表达式。没有改变握手、流水级、模式或数值合同；这次清理没有新增综合面积结论。

新增 `matrix-width-contract` 检查真实模块端口的 `$bits`：最初 A/B 各为 64 bit（第 8 节已将 B 收紧为 32 bit）、八叶原始输出 96 bit、四对合并载荷 68 bit、单上下文结果 48 bit、逻辑阵列结果 768 bit。它穷举 16,384 组叶 signed/unsigned 组合，并用完整有符号乘法作为独立参考，在真实 PE 组合归约边界比较 40,016 组 W4A8/W8A8/W6A8/W16A16 输入，包括极值和随机值。总共 56,400 个数值检查通过。

共享 64-bit 加法器的旧测试仍要求已经取消的四条 INT16 lane（INT4 dtype），现改为当前合同：INT8 dtype 的两条独立 32-bit lane，INT16 dtype 的一条 64-bit lane。`matrix-segmented-adder` 覆盖 200,000 组随机输入和进位边界，确保 lane 隔离与连接行为。

远端最终源码的上述两项检查、400,000 拍 PE 流水回归、W4A8 compact seed 回归和 array-context 回归均退出 0。日志及实际源码 SHA 位于 `.work/matrix_width_contract_20261011/`。复现命令：

```bash
make -C rtl/engines -j 2 VERILATOR='verilator -j 8' \
  matrix-width-contract matrix-segmented-adder \
  outer-pe-packed outer-pe-w4a8-compact matrix-array-context
```

统一端口是指**同一物理边界在各模式下容量固定**。叶输入总宽为 $8(4+8)=96$ bit，叶完整产品总宽为 $8\times12=96$ bit；拼接时重复广播较宽操作数的切片，合并时按位权相加。它不要求 PE 输入、部分积、部分和以及带 seed 的最终累加器都使用同一位数，也不要求每个模式都从外存读取相同数量的独立元素。


## 7. 共享物理载荷与冗余出口清理

本轮按实际连接重新检查端口，而不是仅让类型名称统一。PE 的 `int8_accum_o`（24 bit）与
`int16_accum_o`（48 bit）都是主结果的重复切片，正式阵列只接到 unused 信号；现删除这两个
出口及所有实例连接。各精度统一从 signed 48-bit `accum_o` 读出，另外三个 48-bit 出口用于
不同上下文的并行读出，不是为不同精度各建一条计算通路。芯片级接口、指令、流水级和吞吐不变。

数组的 A/B 输入面板、双缓冲出口统一使用 `npu_matrix_root_operands_t`（16×64 bit）；FIFO
容量取该类型的 `$bits`。结果暂存与公开结果使用同一 16×48-bit 类型。端口容量不随精度改变，
小位宽拆分和大位宽拼接都在固定物理载荷内完成。共享加法器继续保持 64 bit：两条 32-bit lane
隔离进位，或接通为一条 64-bit lane。

同时删除 PE 归约中的两项恒零叶项及由其产生的 `group_pair23_q`。每组真实输入本来只有两个
4×8 叶产品，旧的第三、第四项在所有模式下都只赋零，没有乘法器驱动。因此归约从“四项，其中
两项恒零”改为“两项真实产品”；流水部分和仍为四组 signed 17 bit，共 68 bit。此处是冗余描述
清理，不能把删掉的声明位数直接作为减少 FF/LUT 的综合结果。

拼接原则可具体表示为：

| 固定物理边界 | 低精度解释 | 较高精度解释 | 各模式总宽 |
| --- | --- | --- | --- |
| 八叶输入 | 八组 4-bit 权重、8-bit 激活 | 较宽操作数分片并广播到相同八叶 | 8×(4+8)=96 bit |
| 八叶原始产品 | 八个 12-bit 产品 | 构造较宽乘积的八个 12-bit 部分积 | 96 bit |
| pair 流水部分和 | 相邻 dot 项相加 | 加入 nibble 位权的部分积合并 | 4×17=68 bit |
| 共享加法器 | 两条独立 32-bit lane | 一条连通 64-bit lane | 64 bit |
| 单上下文结果 | dot、seed 与部分和的统一读出 | 相同读出合同 | signed 48 bit |

这里“拼接”是按位权加和，例如 `p0 + (p1 << 4)`，不是把两个产品直接连接为
`{p1,p0}`。公共总宽固定也不要求每个模式有效位都占满；符号扩展、无符号低切片和累加进位
必须保留。不能把 8×12-bit 原始部分积直接当成四个独立 24-bit 矩阵结果，或者要求累加器与
乘法输入同宽。

位宽合同测试已扩展到实际八叶输入总宽、组合/寄存产品数组、整个 pair 载荷、共享加法器载荷、
四个公开累加结果，以及逻辑面板/结果向量。远端七项回归退出 0：56,400 个叶/拼接数值检查、
200,000 组随机分段加法、400,000 拍多精度 PE 流水、W4A8 compact seed、384 组完整
48-bit seed/overflow/shift 数值检查、array context 和完整 Matrix 引擎。日志、退出状态与
源码 SHA 位于 `.work/matrix_shared_bus_cleanup_20261011/`。本项不沿用旧 OOC 报告声称
新的面积或时序收益。


## 8. 以真实消费者收紧 PE 输入总宽

再次沿各模式的叶输入索引检查，PE 的 B 在 W4A8 中只消费 `B[31:0]` 的八个 nibble，
W8A8/W6A8 只消费同一区间的四个 byte，W16A16 只消费 `B[15:0]`。原 B 64-bit 端口的
高 32 bit 在全部支持模式下均无消费者。现在新增 `npu_matrix_pe_weight_operand_t`，将物理
PE 的 B 和 `npu_matrix_operand_step_t.b` 统一为 32 bit；A 保持 64 bit。

因此共享输入和原始乘积的载荷容量现在为：

$$
W_{\text{PE input}}=64+32=96
=8(4+8)=W_{\text{leaf inputs}},\qquad
W_{\text{leaf products}}=8\cdot12=96.
$$

模式不再改变端口总宽，变化的是广播和解释规则：W4A8 消费八个激活 byte 与八个权重 nibble；
W8A8 把每个激活拆成两个 nibble、同一权重 byte 广播给两个叶；W16A16 把激活拆成四个
nibble、权重拆成两个 byte，并在八叶之间广播。较高精度模式的独立输入信息量会下降，不能把
重复广播的数据当作新增外存带宽，也不能为了填满端口而擅自增加独立输出的语义。

每个物理步的 FIFO 载荷由 135 bit 降为 103 bit，即 96-bit 操作数加 enable/context 的 7 bit；
四 PE 的总载荷由 540 bit 降为 412 bit。上游面板槽与寻址步长仍为 64 bit，数组从原 B 槽取
低 32 bit 后入 FIFO。指令、面板存储 ABI、编译器布局、物理步数、握手和算术延迟均保持不变。
原始产品 96 bit、pair 部分和 68 bit、共享加法载荷 64 bit、单上下文结果 48 bit 仍各自固定。
这些是不同数值阶段，位权归约与累加所需位数不同；“统一端口”不允许截掉进位或符号来强制
不同阶段同宽。

测试同时约束 PE A/B 总宽等于八叶输入总宽，并增加真实四组 pair partial 与独立完整乘法的
逐组对照，避免只比较最终 dot 时两处错误偶然抵消。功能证据及通用 125 MHz OOC A/B 源码
快照存放于 `.work/matrix_weight_bus_20261011/`。该清理是否减少 LUT/FF 以新 OOC 为准；
不能把删除的声明位数当成综合面积收益。


本项完整通用 125 MHz OOC 的冻结对照已完成：**43,771→43,603 LUT（-168）**，FF
37,220→37,222；setup WNS **+0.023→+0.039 ns**，TNS 均 0。hold WHS 均 -0.011 ns，
仍有 16 个失败端点。七项功能回归退出 0；宽度合同检查含 56,400 个完整乘法样本与
160,064 个独立 pair partial 样本。位宽统一在本项得到面积正向证据，但尚不是全 SoC 验收。


## 9. 实际集成边界与 B 缓冲候选

重新核对正式 `npu_reconfigurable_matrix_vector_array` 的实例参数，四个 PE 均为
`PIPELINED_PRODUCT=1`、`ACCUM_CONTEXTS=64`。在通用精度配置中实际采用
`FOLDED_GENERIC_SEED`：seed 与 dot contribution 在同一 48-bit 状态中相加，各支持精度
共享一条 48-bit 加法通路，load、shift 和四个上下文读出端口均为 signed 48 bit。
第 3/6/7 节所述 64-bit 分段加法器是 standalone/其他参数配置的模块合同，不能据此把正式
Direct 阵列描述为“每拍两条独立 32-bit 累加 lane”。新增阵列回归直接检查集成实例的
48-bit `active_contribution/lane_accum_sum/accum_o` 与 68-bit pair 流水载荷。

“拼接前后端口总宽统一”约束的是同一个物理边界在各精度下的容量；固定切片、广播、符号
扩展和进位连接解释该容量。它不要求把输入、原始乘积、按位权归约后的部分和、带 seed 的
累加状态强制变为同宽。特别是四个 8×8 完整产品只有 64 个有效产品位，一个 16×16 完整
产品只有 32 个有效产品位，但它们仍使用八个相同的 4×8 叶；其原始部分积总宽始终为 96 bit。
不能直接串接产品代替 `p0+(p1<<4)`，也不能为填满出口而改变 dot 的输出元素数量。

进一步发现 B 双缓冲的外部 16×64-bit 面板槽只有各槽低 32 bit 被 PE 消费。因此实验在 FIFO
入口固定打包为 16×32 bit，出口按槽选择同一个 32-bit B 操作数。A 缓冲保持 16×64 bit；
两侧独立 FIFO 的深度、握手、清空和四 phase 消费时机不变。外部面板端口、指令寻址、编译器
存储 ABI 仍保持原来的 64-bit 槽。这使内部面板载荷从 2048 bit 收紧为 1536 bit，深度为二的
总数据存储声明从 4096 bit 收紧为 3072 bit；声明减少 1024 bit 不等于综合一定减少 1024 FF。

冻结 A/B 对照位于 `.work/matrix_packed_weight_buffer_20261011/`。远端原 Matrix、Direct
Array、阵列上下文和 PE 端口合同回归均通过，Direct 各用例的周期与遥测一致。扩展回归覆盖
四种拓扑下的 W4A8/W6A8，以及逐元素 W8A8/W16A16；每个 B 槽的高半槽填有非零数据，golden
直接计算完整有符号 dot，避免重复实现 DUT 的部分积拼接。125 MHz 通用 OOC 的结果为 **43,603→43,450 LUT（−153）、37,222→37,141 FF（−81）**，
LUTRAM 均为 0、BRAM 均为 29.5 tiles、DSP 均为 71。但 setup WNS **+0.039→−0.197 ns**，
候选 TNS −2.252 ns、15 个失败端点，hold WHS 均 −0.011 ns/16 个失败端点。
因此候选判负，不合入正式 RTL；生产继续使用已验证的 96-bit PE 输入与原 B 面板缓冲。

层级报告还显示，两者 B FIFO 均为 1029 FF，工具已删除旧高半槽的存储；变化主要是该 FIFO
选择逻辑 **599→327 LUT**，整机其他逻辑优化抵消了部分节省。这再次说明声明减掉 1024 bit
不能直接宣称少 1024 FF。候选最差 setup 路径从 Direct 控制器状态经过预取/配置组合逻辑到
Group Requant 控制状态，具有 15 级逻辑，并非 4×8 乘法精度不足造成。后续若重做该候选，
必须同时切断此类跨控制通路的长路径，并重新验证，不能单凭缓冲容量更紧凑而宣称可部署。

在不减少 W4A8 八项并行度的前提下，每 PE 的共享操作数数据载荷至少需要 64-bit 激活和
32-bit 权重，即 96 bit；W8A8、W16A16 的有效独立输入量分别为 64 bit、32 bit，但仍沿用
同一个 96-bit 端口。较宽运算中部分切片广播给多个叶，不是额外读取独立数据。接口位宽表中
应将这些独立操作数位、叶广播连线以及符号/模式控制位分开统计，避免将广播误认为带宽增加。


## 10. 固定物理容量与精度切片的验收约束

本轮进一步区分“共享端口容量”和“当前精度的有效独立数据量”。设计约束是同一物理
边界不因 dtype 改变总位宽、握手或存储格式；较高精度通过相同小乘法叶的切片广播和
部分积位权相加实现。不能把广播到多个叶的数据当作额外的独立操作数，也不能把归约前后
不同数学对象要求成相同有效位数。

| 每 PE 边界 | W4A8 | W8A8 / W6A8 | W16A16 | 物理容量 |
| --- | --- | --- | --- | --- |
| 共享 A/B 端口 | 八个 A byte、八个 B nibble | 四个 A byte、四个 B byte 槽 | 一个 A halfword、一个 B halfword | A 64＋B 32＝96 bit |
| 叶输入总宽 | 八个独立 4×8 输入 | 每个较宽乘法占两叶 | 一个较宽乘法占八叶 | 八叶共 96 bit |
| 原始叶输出 | 八个 12-bit 产品 | 八个 12-bit 部分积 | 八个 12-bit 部分积 | 96 bit |
| pair 流水 | 相邻 dot 项相加 | 低/高 nibble 按位权相加 | 四组 byte 部分积 | 四组 signed 17＝68 bit |
| 正式通用累加/单上下文输出 | dot 与 seed | dot 与 seed | dot 与 seed | signed 48 bit |

W6A8 的每个 B byte 槽只消费低六位并重新符号扩展；槽内高两位不是独立 INT8 权重。
四个上下文结果读口是不同上下文的读出，不是为四种精度各建一条结果路径。
通用 Direct 在每个精度下都是同一个 48-bit 累加状态和结果合同。

`matrix-width-contract` 的测试操作数现与真实 PE 使用同一 64-bit A、32-bit B 类型，
不再通过额外的 64-bit 测试 B 信号切掉高半槽。新增独立的填充位扰动性质检查：保留有效
操作数不变，翻转 W8A8 的 A 高 32 bit、W6A8 的 A 高 32 bit 与 B byte 高两位、
W16A16 的 A 高 48 bit 与 B 高 16 bit。两次实际 DUT 求值的八叶输入、signed 标志、
四组 partial 和 contribution 必须完全一致；该检查不复制 DUT 的拼接算法。

远端 `ua437-tcp-relay` 回归退出 0，结果为 **56,400 个完整乘法检查、160,064 个 pair
检查、30,000 个填充位扰动检查**。源码 SHA、日志和退出状态保存在
`.work/matrix_precision_payload_invariance_20261011/`。这是端口与数值合同验收，未新增
生产算术电路，也未新增 LUT、时序或持续吞吐结论。后续面积改动仍必须通过完整 OOC，
不能因切片数更整齐而忽略进位、符号解释或时序失败。


## 11. 私有累加 lane 与公共端口的实际匹配缺陷

本轮进一步检查参数化 PE 的读出路径，发现此前端口容量检查没有覆盖的一处数值缺陷：
`W4A8_ONLY=1` 且不满足 `ACCUM_CONTEXTS=64 && PIPELINED_PRODUCT=1` 时，内部将两个
signed 24-bit lane 紧排为 48 bit，但归一化逻辑仍按 `[31:0]` 和 `[63:32]` 两个 signed
32-bit lane 拆分。公共输出端口虽然同为 48 bit，内部格式解释却不一致。

远端冻结旧 RTL 的实际测试中，A 为八个 byte `1`、B 为八个 nibble `1`、seed 为 0：

$$
P=\sum_{i=0}^{7}1\times1=8,\qquad
L_0=L_1=4,\qquad S=L_0+(L_1\ll24)=\texttt{0x04000004}.
$$

旧逻辑把低 32 bit 整体当作一个 lane，输出 **67,108,868** 而不是 **8**。这不是舍入误差，
而是 lane 边界读错；正式通用 Direct 的 48-bit folded 状态没有采用该错误分支。

修正后，读出切片直接取内部 `ACCUM_LANE_BITS`，对每条 lane 独立符号扩展后相加：

$$
P=\operatorname{sext}_{33}(S[b-1:0])+
  \operatorname{sext}_{33}(S[2b-1:b]),\qquad
b=\begin{cases}24,&\text{W4A8-only 非 compact},\\32,&\text{通用寄存器配置}.\end{cases}
$$

最后按原合同与 seed 相加，经公共 signed 48-bit 端口读出。compact/folded 配置继续直接
读取折叠状态。reset/clear/load/shift 对私有状态的清零改为 `'0`，避免对 48-bit 状态使用
固定 64-bit 常量。修改不增加乘法器、流水级或输出端口，也不调整指令及面板 ABI。

新增 `matrix-w4a8-lane-width` 验收覆盖 1、4、64 个上下文与组合/流水产品的六种配置，
golden 直接使用完整 INT8×INT4 dot 和 INT32 seed；覆盖正负极值、随机输入、seed/shift、
clear、四个读出口和固定 96-bit 输入/48-bit 输出容量。64-context 流水版的四个出口分别
对应四个 BRAM bank，同一 slot 的四个结果分别核对，不把它们误当成四份重复输出。
实际测试及源码快照保存在 `.work/matrix_w4a8_lane_width_20261011/`。

物理端口约束保持为：**各模式共享同一个输入容量、同一个部分和容量和同一个结果容量**。
每 PE 的输入为 96 bit，八叶原始产品为 96 bit，pair 流水为 68 bit，公共单上下文结果为
48 bit；这些阶段各自跨精度固定，但不同阶段之间允许按正确位权归约或增加累加进位位。
较高精度完整产品的有效位数减少，不能为填满端口而复制独立输出或增加无用结果存储。

远端最终验收七项均退出 0：六配置 lane 读出共 4,692 次检查；位宽合同含 56,400 个
完整乘法检查、160,064 个 pair partial 检查和 30,000 个填充位独立性检查；另外通过
W4A8 compact seed、384 次 full48 seed/overflow/shift、400,000 拍多精度 PE、完整阵列
上下文及 Matrix 引擎回归。此次为数值一致性修复，无新增 OOC 面积或时序结论。

复现命令（在远端仓库根目录执行）：

```bash
make -C rtl/engines -j 2 VERILATOR='verilator -j 8' \
  OBJ_ROOT=/tmp/matrix_lane_width_test TEMP_ROOT=/tmp/matrix_lane_width_tmp \
  matrix-w4a8-lane-width matrix-width-contract outer-pe-w4a8-compact \
  matrix-pe-seed-accum outer-pe-packed matrix-array-context matrix
```


## 12. 私有存储宽度直接连接公共结果边界

本轮将“跨精度端口容量固定”与“私有存储格式”分离到 RTL 的实际信号类型中。原 PE 的
四个私有读出信号全部为 64 bit，先经 `expand_accumulator_lanes` 扩宽，再在公共出口裁回
48 bit；compact W4A8 的 33-bit 状态和正式通用阵列的 48-bit 状态都经过这层转换。
现在四个读出使用同一个局部 `accum_state_word_t`，位宽直接取 `ACCUM_STATE_BITS`，
连接对应 RAM/寄存器存储字，不经过固定 64-bit 中间层。公共四个结果端口仍各为 signed
48 bit；A 64 bit、B 32 bit、八叶产品 96 bit、pair 流水 68 bit 均保持原值。

公共读出仅在必要的位置处理符号和进位：

| 内部组织 | 私有读出 | 公共 48-bit 结果 |
| --- | --- | --- |
| compact W4A8 | signed 33-bit 折叠状态 | 符号扩展至 48 bit |
| 正式通用 Direct | signed 48-bit 折叠状态 | 直接读出 |
| 非 compact W4A8 | 两条紧排的 signed 24-bit lane | 独立扩展、求和，再加 INT32 seed |
| 通用寄存器配置 | 64-bit 已归约状态，另存 seed | 保留状态低 48 bit，加 48-bit seed，按原合同 wrap |

只有第三种组织实例化 lane 合并表达式，其他组织不再写出无消费者的两条 32-bit lane
拆分。原来按 dtype 重复的归一化 case 合并为公共读出表达式；函数扩展层删除。
该整理不改变乘法叶数量、存储深度、公共端口容量、BRAM bank 分配、流水级、valid 时机
或指令 ABI。

对于通用寄存器配置，令内部状态为 S、seed 为 C，公共输出合同为

$$
R=(C+S)\bmod 2^{48}.
$$

因此先取 S 的低 48 bit 后再相加，与完整相加后取低 48 bit 等价；不能据此推导出
所有算子都可以提前截断或饱和。compact W4A8 则必须对 33-bit 状态符号扩展，不能零扩展；
紧排 lane 必须分别解释符号，不能将整个 48-bit 字当作一个累加数。

数值验收新增通用/仅 W4A8、1/4/64 上下文、组合/流水乘积的 12 种配置。golden 直接
使用完整有符号乘法和 48-bit wrap，不复制 DUT 的 nibble 部分积与 lane 拼接。
覆盖 W4A8/W8A8/W6A8/W16A16、INT32/full48 seed、正负边界、shift、clear、四个读出口，
共 9,384 次读出检查。实验与源码快照位于 `.work/matrix_private_width_normalize_20261011/`。

远端生产基线与候选的十二配置检查均退出 0；候选八项 Verilator 回归命令退出 0，
包括完整 Matrix 与 Direct Array。19 个 Direct Array 用例的周期和 PE 遥测与冻结基线
逐项相同。Icarus 的 Direct Array 测试在两端均触发 `vvp_cmp_ge recv_real` 内部断言，
两者均退出 2；这不是 DUT 数值检查失败，相关日志完整保留，最终使用 Verilator 运行
相同 Direct Array bench 校验，未把 Icarus 失败记为通过。

同一冻结 125 MHz Default OOC 对照已完成：两者均为 **43,603 LUT、37,222 FF、0 LUTRAM、
29.5 BRAM tiles、71 DSP**；setup WNS 均 **+0.039 ns、TNS 0**，hold WHS 均
**−0.011 ns、THS −0.171 ns、16 个失败端点**。因此采用该整理作为已验收的位宽/代码结构
改进，但不宣称额外 LUT 收益，也不宣称 hold 或全 SoC 部署已经通过。
综合源码 SHA 保留在各 OOC 目录；合入 RTL 仅在已测试候选基础上修正一条已失效的
“统一函数扩展”中文注释，不改变冻结候选的算术、寄存或握手逻辑。


## 13. 正式阵列贡献载荷直接匹配 48-bit 累加边界

数据端口总宽应按相同物理边界核对；符号模式、valid、context 等控制信号另计。
PE A/B 数据入口固定 64+32=96 bit；八个 4×8 叶的数据入口为 8×(4+8)=96 bit，
八个原始完整乘积也是 8×12=96 bit。不同精度改变切片复用、广播与位权，不新增数据端口。

此次发现正式通用阵列的 per-cycle contribution 原来固定为 64 bit，之后只取低 48 bit
进入 48-bit 累加状态。候选把 contribution 的定宽直接绑定到当前实例的累加组织。
这是生成时的私有表示选择，不是按每条指令的 dtype 切换端口宽度。

| 固定边界 | 正式通用阵列 | 独立通用寄存器 PE | W4A8-only |
| --- | --- | --- | --- |
| PE A/B 数据输入 | 96 bit | 96 bit | 96 bit |
| 八叶原始乘积 | 96 bit | 96 bit | 96 bit |
| 四组 pair partial | 68 bit | 68 bit | 68 bit |
| 每拍 contribution | 48 bit | 64 bit | 两条 signed 24-bit lane，紧排为 48 bit |
| 私有累加状态 | 48 bit | 64 bit，另存 seed | 非 compact 两条 24-bit lane；compact 折叠为 33 bit |
| 每个公共结果端口 | signed 48 bit | signed 48 bit | signed 48 bit |

正式通用阵列的低精度 dot contribution 为 signed 19 bit，INT16 单乘积为 signed 32 bit。
二者均能无损符号扩展到 48 bit。因此令 c 为本拍贡献，

$$
\operatorname{sext}_{64}(c)[47:0]=\operatorname{sext}_{48}(c),\qquad
R'=(R+c)\bmod 2^{48}
$$

在原来的 seed、wrap、shift 合同下保持不变。W4A8-only 的两条 lane 必须先分别解释符号
再折叠，不能把紧排的 48 bit 误读为一个 signed 48-bit 数。原 64-bit 分段加法器的模块合同
仍保留，用于对应独立配置；不将它误记成正式 Direct 的实际累加位宽。

两项 17-bit pair 组合信号同时改用 `npu_matrix_pair_partial_t`，保证组合生产端与寄存消费端
使用同一 signed 类型。没有新增流水级、变更 RAM 字格式、指令 ABI、MAC 数或任务等待拍。
隔离候选位于 `.work/matrix_contribution_width_20261011/`，全部编译/仿真/综合在远端执行。

九个远端回归目标退出 0：十二配置数值检查、叶/pair/填充位合同、多精度 lane 格式、
400,000 拍 PE 流水、W4A8 seed、full48 seed/overflow、array context、Matrix 与 Direct Array。
另以 `-O3` 单独运行十二配置的 contribution 位宽断言，退出 0。
数值证据为 9,384 次十二配置读出、56,400 次乘法、160,064 次 pair partial、30,000 次
填充位独立性和 384 次 full48 seed/overflow 检查。公开四个 48-bit bank 读出是不同
上下文，不是为了凑宽而复制同一个结果。综合与正式采用状态另以实际最终报告补充。

最终同条件通用 125 MHz Default OOC 已完成：**43,603 LUT / 37,222 FF / 0 LUTRAM /
29.5 BRAM tiles / 71 DSP**，与生产基线相同；setup **WNS +0.039 ns / TNS 0**，
hold **WHS −0.011 ns / THS −0.171 ns / 16 个失败端点**，也保持原值。采用本项为
经过数值和综合复核的位宽/结构整理，不声明新增 LUT 收益或全部时序约束通过。
合入代码与冻结候选除中文注释、测试诊断文字外的表达式等价检查另存
`adopted_source_equivalence.json`；实际 OOC 源码 SHA 和配置由综合脚本保存。


## 14. 公共端口宽度由乘法叶推导

共享端口的宽度来源统一到 package 的 4-bit、8-bit 叶输入类型和八叶数量：

| 声明 | 推导 | 实际展开 |
| --- | --- | --- |
| PE 激活数据入口 | 八叶 × 8-bit 叶输入 | 64 bit |
| PE 权重数据入口 | 八叶 × 4-bit 叶输入 | 32 bit |
| 单叶完整乘积 | 4-bit + 8-bit | 12 bit |
| 八叶输入、原始乘积载荷 | 64+32；8×12 | 均为 96 bit |

PE 叶入口选择器直接采用同一 package 类型；基础乘法器的扩展操作数与产品私有声明
也从类型推导。独立 signed/unsigned 控制需要 5/9-bit 扩展操作数，但额外位只表示
符号扩展或恒零，真实完整乘积仍在 12-bit 数据合同内，符号解释另行传递。

这不是将所有算术阶段强制到 96 bit。pair 归约涉及位权和相加，公共边界仍为四个
signed 17-bit 部分和；最终结果包含 K 方向累加与 seed，公共读出仍为 signed 48 bit。
不同运行精度共用这些固定边界，不能将八个原始部分积当作八个独立结果，或直接截断
较宽模式的进位以满足外观上的同宽。模式的独立有效输入信息量也可以小于物理端口容量。

指令 ABI、面板存储槽、流水级、握手和各精度 MAC 数均未改变；所有新声明展开到
原来的位数。这项修改消除宽度来源重复，不宣称新增 LUT 或时序收益。
冻结源码和远端测试证据保存在 `.work/matrix_shared_width_derivation_20261011/`。

远端四目标 `-O3` 回归退出 0：56,400 次乘法、160,064 次 pair partial、30,000 次
填充位检查；十二配置 9,384 次读出；200,000 组分段加法；实际阵列上下文读写。
另将新的类型/定宽声明展开成原数值后，对三份修改文件去注释、空白再比较，全部与
修改前表达式等价；证据为 `declaration_equivalence.json`。没有使用旧综合报告宣称
本次产生面积或时序改善。


## 15. Direct 重量化的实际响应总宽

进一步沿生产端、控制器连接和打包消费端追踪，发现 Direct 的实际重量化 lane 数默认为 2，
但 `npu_matrix_direct_requant_issue.result_o`、controller 的 `quant_result` 和
`npu_matrix_direct_quant_output_pack.quant_result_i` 仍都声明为 1024 bit。生产端仅驱动
低 `ROW_REQUANT_LANES×32` bit，其余位固定零。这是历史上 32-lane 通用叶接口遗留在
当前较小实例中的冗余表示，不是每拍产生 32 个有效结果。

三处接口现共同采用 `ROW_REQUANT_LANES×32` bit：

| 实例 lane 数 | 原响应端口 | 统一后的响应端口 | 精度切换 |
| --- | --- | --- | --- |
| 2（当前正式 Direct） | 1024 bit | 64 bit | 不改变容量或流水级 |
| 4 | 1024 bit | 128 bit | 不改变容量或流水级 |
| 8 | 1024 bit | 256 bit | 不改变容量或流水级 |
| 16 | 1024 bit | 512 bit | 不改变容量或流水级 |

这里 lane 数是实例配置，输出 INT4/INT8/INT16/INT32 是指令配置。每条 lane 的算术结果仍为
INT32；窄输出只在末端选择相应低位打包，因此精度切换不会导致响应端口扩容、额外排队或
分别实例化量化网络。INT4 输出格式仍可用，并不恢复已取消的 W4A4 乘法模式。

写回 `chunk_data` 保留十六个 64-bit 行槽，共 1024 bit，属于面板 ABI，而非重量化的
单拍算术响应。打包端只给实际存在的结果 lane 接线，其他行结果明确为零，保持既有行内移位、
M=1 分片更新和尾列填充。没有改变 L1 地址、strobe、面板步长、权重编码、流水有效时刻或
物理 PE 数。每条 INT32 lane 各自解释符号，整个响应向量是紧排的字段集合：
不能把两条 lane 的 64-bit 载荷当作一个 signed INT64，再隐式符号扩展到面板行槽。
那会把最高一条 lane 的符号位复制到没有结果的行。正式采用按行 generate 的切片连接，未存在的行直接接常量零。
另对照了显式高位补零、保留原打包表达式的组合行槽视图；两种写法均不保存额外数据，
公共端口均只有实际 lane 总宽，也不增加流水级。
综合通常会裁掉原来的恒零线，因此不能把删掉 960 个声明位直接算成 LUT/FF
收益；面积与时序必须采用实际综合报告。

验证使用独立逐位写回模型，覆盖 2/4/8/16/32 lane 的 helper 配置（controller 的既有合法配置
仍为 2/4/8/16）、四种输出 dtype、compact/普通行、全部列对、响应分片和 0–16 尾列。
冻结源码、远端测试与 125 MHz Default OOC 证据目录为
`.work/matrix_requant_result_width_20261011/`；打包表达式的另一个等价候选在
`.work/matrix_requant_result_width_flat_20261011/`。实际完成结果如下：

| 同配置 generic Matrix/Vector OOC | LUT | FF | setup WNS / TNS | hold WHS / THS / 失败端点 |
| --- | ---: | ---: | --- | --- |
| 已验收生产基线 | 43,603 | 37,222 | +0.039 / 0 ns | −0.011 / −0.171 ns / 16 |
| 收紧端口、按行固定切片（采用） | 43,686 | 37,195 | +0.047 / 0 ns | −0.011 / −0.171 ns / 16 |
| 收紧端口、补零视图沿用原表达式 | 43,734 | 37,195 | +0.047 / 0 ns | −0.011 / −0.171 ns / 16 |

三个配置均为 0 LUTRAM、29.5 BRAM tiles、71 DSP。本次为公共接口结构整理，实际
增加 83 LUT（约 0.19%），减少 27 FF；不登记为正向面积优化。采用两个新接口候选中
较小的按行固定切片实现，保持 125 MHz setup 正值；hold 仍未通过，不宣称全部时序
或 FPGA 板级部署已验收。不能把固定零的端口容量减少直接换算成资源收益。

两种候选各自的 87,040 次独立逐位写回检查、完整 Matrix 和 Direct 回归均通过。
19 个 Direct 用例的周期和全部 PE 遥测逐项等于冻结生产基线，比较结果保存为
`cycle_comparison.json`。未修改的 `npu_matrix_requant_pipeline` 在 Icarus 中触发
`vvp_vector4_t::set_vec` 内部断言，失败日志保留；同一 bench 改用 Verilator 后
得到 `generic=3 symmetric=1` 并退出 0，没有把 Icarus 失败当成通过。
最终生产三份 RTL 与已测试/综合快照完全同源；新增测试同时核对真实响应端口的
`$bits` 和实际完成次数。生产 RTL 仍为 146 个模块，全部不超过 1000 个有效行。
