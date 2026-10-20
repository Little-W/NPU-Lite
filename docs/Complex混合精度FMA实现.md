# Complex 混合精度 FMA 实现

## 目标与软件可见语义

当前 Complex 通过两个独立逻辑请求入口复用一个物理 `npu_mixed_fma_word_pipeline`。
每入口有请求队列，返回端有各自的响应 FIFO，owner tag 保留请求与消费者的对应关系。
两入口可吸收短时并发，但物理算术每拍只接受其中一项请求；不能把接口数量视作物理 FMA 数量。

- FP32 模式：公共 64-bit 字的低 32 位作为一个 binary32 元素；
- FP16 模式：公共字包含四个 binary16 元素，word 层按 `FP16_ELEMENTS` 分片送入算术叶。

当前 word 层默认 `FP16_ELEMENTS=1`，因此一字的四个 FP16 分四拍处理。独立算术叶
`npu_mixed_fma_pipeline` 默认参数 `FP16_LANES=4` 可并行四元素，但正式 word 实例把它设为
`FP16_ELEMENTS`；独立叶和旧双流水实验的并行度不能作为当前整引擎的峰值。
逐 lane 均计算 `D=A×B+C`，乘积与加数在扩展精度下对齐、相加，最终只执行一次 RNE。
NaN 规范化为 quiet NaN；保留无穷、零、非规格化数、上溢和渐进下溢语义。

公开指令为六位字段 47（内部 opcode `8'h8f`，Complex function 21）
`MIXED_FMA`，原地使用目的张量作为 C：

```text
dst[row, lane] = fma(src0[row, lane], src1[row, lane], dst[row, lane])
```

INT32 命令头表示 raw binary32 容器，每个 64-bit L1 beat 包含两个 lane；
INT16 命令头表示 raw binary16 容器，每个 16-byte block 包含八个 lane。三张量
必须使用相同容器格式，基址为 8-byte 对齐，行数为 1～32、行长为 1～256。
目的地址不得与两个源基址相同；尾 block 通过 byte write strobe 保留无效 lane。

`MIXED_FMA` 的 metadata `[11:0]` 定义为：bit 0 `input_fixed`、bit 1
`output_fixed`、bits `[6:2]` 输入小数位数、bits `[11:7]` 输出小数位数，
`[18:12]` 必须为零。输入开关置位时 A、B、C 都按同一 signed Q 格式解释，并在
实际 FMA 前转换成 binary16/binary32；输出开关置位时结果以最近偶数舍入和饱和
写回同宽定点容器。NaN 重量化为 0，正负无穷分别重量化为上下限。metadata 为零
保持原始浮点行为和吞吐率。

字段 31（内部 opcode `8'h85`，Complex function 22）定义专用双向转换，metadata
`[4:0]` 为小数位数、bit 5 为方向、`[18:6]` 必须为零。bit 5 为 0 的 `I2F`
读取 signed INT16/INT32 Q 格式并写出同宽 binary16/binary32；bit 5 为 1 的 `F2I`
执行反向最近偶数舍入与同宽饱和。需要独立 scale、zero point 或 INT4/INT8 目标时
仍使用 `FP32_REQUANTIZE`。

## 可重构乘法网络

算术叶在 `FP16_LANES=1` 时共用完整尾数乘积，FP16 与 FP32 不保留两套独立乘法器。
下述四 tile 组织适用于多 FP16 lane 参数化配置，不表示当前 word 默认实例使用四路物理 lane。
该配置使用四个 12×12 无符号乘法 tile。FP16 模式下，四个 tile 分别计算四路
11×11 significand 乘积。FP32 模式把两个 24-bit significand 拆成高低 12-bit：

```text
P = P00 + ((P01 + P10) << 12) + (P11 << 24)
```

这样两种精度共享同一组物理乘法 tile。乘积重构明确留在 carry/LUT 逻辑，避免综合器
额外吸收成第五个 DSP。指数差先选择绝对值较大的操作数，只有较小操作数进入带 sticky
位的分级移位器，因此每种计算路径不再同时保留两套对齐移位器。右移器按
32/16/8/4/2/1 位逐级构造并逐级累积 sticky，避免可变掩码及宽比较器。FP32 指数数据
按实际动态范围收窄为 10 位；FP32 内部有效数为 54 位，FP16 为 28 位。FP16 仍保持
四路独立的加减、LZC、规格化与舍入，避免 lane 间进位污染。由于 FP32 与 FP16 模式
互斥，FP16 lane 0 在对齐和最终规格化两处复用 54-bit 移位网络，另外三个 FP16 lane
保留独立 28-bit 移位网络。

## 流水与背压

核心依次完成输入捕获、可选 INT16/INT32→FP16/FP32、解包/规格化、tile 乘法、FP32 乘积重构、
指数差、C 对齐、加减、前导零规格化、非规格化右移、舍入/打包和输出登记。
流水采用全局 elastic enable：输出被阻塞时冻结所有有效位与载荷；输出可接收时每拍
整体前移，消除逐级 ready 组合链。

两个逻辑 FMA 请求入口由共享后端仲裁，供公开 `MIXED_FMA`、ADD/SUM/MAC 和
慢速复合数学控制共享。为保持旧二进制兼容，后三条指令的符号名仍带 `FP32`；实际
容器由命令头选择：INT32 为 binary32，INT16 为 packed binary16。ADD 映射成
`A×1+B`，普通 MAC 直接使用 fused 路径；SUM 在 FP16 模式先并行归约八个 lane，
再把块标量累加到行结果。显式 FP16 输入、FP32 输出的宽 SUM 则使用 signed53 精确整数
流水，跨片不舍入，最终一次 RNE；不占用共享 FMA。见 [FP16宽归约设计](FP16宽归约数值与指令设计.md)。
公开流接口设置多个在途 slot，把 L1 读取、共享算术计算和
尾部写回重叠。
隐式定点输入复用同一 FMA 前端，依次用 `x × 1 + 0` 转换 A、B、C，避免再实例化
独立 I2F 浮点打包网络；专用 I2F 也走同一路径。专用 F2I 与隐式输出转换复用流
末端的一套四级流水，每拍处理一个 lane。浮点直出不经过该串行段，继续保持每拍
当前物理算术能力；不能按两逻辑入口推算双倍持续吞吐。定点输出分别用 2 拍或 8 拍完成一个块。F2I 左移只保留结果所需
的 33 位，并在移位前识别必然饱和的指数；右移用 quotient/guard 与 sticky 两级运算
完成最近偶数舍入，不再生成独立 halfway 数值及宽余数比较器。饱和阶段利用 INT16
和 INT32 正上限之上的高位归约替代两套 34-bit 限值比较器。

FMA 请求标签按所有使用者的最大需求压缩为 23 位，两个结果端各放置两项寄存 FIFO，
隔离共享仲裁与使用者状态控制，同时允许连续每拍接收结果。慢速控制器直接使用任务
期间保持稳定的顶层描述符，不再保存第二份描述符副本。顶层描述符校验在已有的
route/validate 两级间分组寄存，地址长度乘加与范围比较分处相邻流水级，不增加指令
发射周期。五类快速浮点指令共用描述符保留区的宽全零归约结果，再补充各指令自己的
控制字段检查，避免复制相同的宽归约树。
流式任务以“输入分配结束、所有在途 slot 释放且标签 FIFO 为空”作为完成条件，
删除了重复的总元素/待写元素计数寄存器及行数乘长度的宽乘法器。

`ACT/SOFTMAX/NORM` 等整数接口复合指令也只通过同一 mixed FMA 后端完成内部
FP32 加乘，不再实例化独立浮点乘法器或加法器。它们包含跨元素归约、查表与有理式
微程序，软件可见输入/输出仍按各自定点语义定义；精度可切换与 packed word 接口适用于
软件可见的 FMA、ADD、SUM、普通 MAC、I2F 和 F2I 浮点数据通路。

## 验证与时序门禁

定向 RTL 测试覆盖 FP32/FP16 正常值、抵消、非规格化数、NaN、无穷与上溢，
并覆盖 Complex 端到端指令、尾 lane、行步长和 FP32 MAC 复用。软件回归覆盖
Assembler、Driver、CModel、inline decode 与控制调度。

130 MHz 门禁使用 Artix-7 `xc7a200tfbg484-3`、7.692 ns 周期、0.2 ns clock
uncertainty 和 1 ns I/O delay；最终结论以 OOC place-and-route timing summary
为准，不能用未布局的 post-synth 估算替代。

历史检查点的均衡综合 setup WNS 为 `+0.078 ns`；由该正 WNS 检查点执行完整
布局布线后，setup WNS 为 `+0.117 ns`、hold WHS 为 `+0.010 ns`，均无失败端点。
均衡实现使用 33,588 LUT。独立面积优先综合使用 29,976 LUT，达到低于 30,000
LUT 的面积目标，但 setup WNS 为 `-1.546 ns`，因此没有从该检查点进入实现，也
不把两组结果表述为同一检查点同时满足面积与时序；也不能将历史检查点的资源、时序
或双流水并行度自动继承给当前单物理 FMA 版本。详细数据见
`Complex混合精度FMA综合实现结果报告.md`。

RTL 不使用 `max_fanout`、`use_dsp` 等综合属性；时序与面积改善仅依靠明确位宽、资源
共享、易综合的定长运算和流水边界。

## 开源实现参考

- Tachyum `fma-rtl` 的多格式 FMA、53-bit merger、radix-4 CSA 与分层归约结构；
- OpenHW CVFPU 的 `fpnew_fma_multi.sv` 多格式入口和
  `fpnew_rounding.sv` 集中舍入结构。

本实现借鉴其“前端格式选择—扩展精度运算—末端统一舍入”的边界划分，但按本项目
binary32×1/binary16×4 的固定组合、L1 64-bit 接口和 Artix-7 OOC 时序重新实现，
没有直接复制第三方 RTL。
