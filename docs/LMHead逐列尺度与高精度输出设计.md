# LM Head 逐列尺度与高精度输出设计

## 1. 数值表示与适用范围

LM Head 为最后一个线性层，列对应词表 token。原生编译器对保留的高精度 tied 权重离线生成
group-128 W4，激活由前级 Norm 提供 A8。权重使用每 group、每输出列独立的 scale；输出
logit 码使用统一物理 scale，使不同列、不同片的整数码可以直接比较。

$$
w_{i,j}=s^W_{g,j}(q^W_{i,j}-z^W_{g,j}),\qquad
P_{g,j}=\sum_{i\in g}(q^A_i-z^A)(q^W_{i,j}-z^W_{g,j}).
$$

逐列独立的是权重尺度及导出的重量化系数 $s^A s^W_{g,j}/s^Y$，不是给每个输出 logit 一个
未经归一的独立 $s^Y_j$。若最终码仍处在不同的输出尺度中，直接比较整数值会改变排名，必须
先恢复到统一数值域。本文不改变原始 W4 code、zero point 或其 group 布局。

## 2. 逐列参数的传递

compositor 的 LM Head 路径以 `shared_output_columns=1` 量化 tied 权重。可选的 output-aware
correction 对每列 scale 相乘，不重新生成 W4 code/zp；校正文件的 SHA-256 写入 composition
来源信息。MQR3 profile 每个 64-byte 记录包含 16 个独立的 32-bit 列参数，分别保存有效乘数、
shift、signed W4 zero point 和输出 dtype。

执行链为：

1. 每列、每 group 的 scale 经现有 compact multiplier 编码写入参数镜像。
2. mixed-image 链接器逐段原样复制 LM Head 参数，保存源范围、目标范围和哈希。
3. 静态图将参数的原 work 地址映射到共享参数镜像的 KV window/byte offset。
4. NPU DMA 把对应 profile 放入 L1 参数槽；Direct profile loader 解出当前 tile 的各列参数。
5. 重量化发射端按实际输出列选择乘数、shift 和 zero point，不把 lane0 参数广播到所有列。

窗口重排不得对参数重新量化或合并列。已有格式的 22-bit 有效乘数精度仍然存在；它与共享
多个输出列的 scale 是两类不同误差，不能混称为逐列尺度丢失。

## 3. INT16 logit 出口

原生 compositor 默认输出 INT16 logits。设校准的对称 INT8 输出 scale 为 $s_8$，则

$$
s_{16}=\operatorname{FP32}(s_8\cdot127/32767),\qquad
q_j=\operatorname{clip}_{\mathrm{INT16}}\!left(\operatorname{RNE}(y_j/s_{16})\right).
$$

这保留了对称校准的正满量程 $127s_8$，分辨率约提高 258 倍。INT8 多出的一个负端码和
INT16 多出的一个负端码不完全等价，因此不声称两个格式的全部非对称编码边界相同。
该 FP32 scale 形成规则与 CPU INT16 logit profile 一致，但不因此推断整个 Linear 运算顺序相同。

命令和权重布局保持不变，profile 的输出 dtype 和 multiplier/shift 随新 $s_{16}$ 重新生成。
Make 变量 `QWEN25_LM_HEAD_OUTPUT_DTYPE` 默认 `int16`；compositor 参数
`--lm-head-output-dtype int8` 可复现旧输出。旧 composition 未携带输出 dtype 时，静态图仍
按 INT8 处理；明确声明不支持的输出类型会被拒绝。改变此设置需要重导完整参数与程序。

## 4. Integer ARGMAX 流水与寻址

`npu_complex_integer_argmax_stream` 复用同一请求与比较流水处理 INT8/INT16 Matrix compact-C。
每 64-byte tile 的前 16/32 byte 是有效的 16 个列元素，地址为

$$
a(i)=a_0+64\lfloor i/16\rfloor+b(i\bmod16),\qquad b\in\{1,2\}.
$$

流水每拍发出一个 64-bit 读请求，响应每拍分别归约八个 INT8 或四个 INT16。两级寄存比较树
传递带符号值和 beat 内编号，末端才形成全局索引。相等时保留先到候选，尾拍屏蔽无效 lane；
tile 后半部分的 padding 无论数值多大都不参与比较。宽计数器覆盖 INT16 长度 256 对应的
64 个读 beat，不允许把 64 截成零。

PARTIAL 保留最大值和有效元素总数；FINAL 写一个 INT32 全局索引。INT8/INT16 中途切换
返回 BAD_DESC 并中止原链；切回旧类型不能恢复被拒绝的最大值。正常完成及 L1 背压不改变
首个最大值规则。inline 的未使用源 dtype 复制字段和外部描述符的零字段都能进入此流式路径。
raw binary32 ARGMAX 仍走独立兼容路径，不与 tiled INT8/INT16 格式混合。

CPU 只取得最终索引，无须搬运完整 logit 张量。CModel、inline 解码、汇编器和 legacy 地址
计算同步使用相同的 tile/元素字节数；旧 INT8 指令编码不变。

## 5. 独立舍入与累计的剩余差异

当前 LM Head 仍连接旧 Direct/MQR3 分组路径。其对称参数下的实际操作近似写成

$$
q_j^{(0)}=0,\qquad
q_j^{(g+1)}=\operatorname{clip}_{D}\!\left(q_j^{(g)}+
\operatorname{RNE}\!\left(P_{g,j}M_{g,j}2^{-N_{g,j}}\right)\right).
$$

它并非分组缩放宽累加路径的“所有 group 先合并，最终只做一次数据 RNE”。保存 prior 的
寄存器有 32 位，也不能说明它保留了每组窄化之前的值。仅在没有中间饱和时，$G$ 个 group
独立舍入的绝对误差上界才可写成 $G s^Y/2$。INT16 减小 $s^Y$ 能降低这部分误差，但不能
恢复先前已发生的中间饱和；正负部分和抵消是必须单独检验的场景。

因此逐列尺度通过和 INT16 出口完成，仍不能证明原生 LM Head 与 CPU 的宽域、动态 A8、
最终一次 RNE 合同完全一致。后续应把 LM Head 接入共享的宽分组缩放路径，统一 group 合并、
输入尺度与最终输出，再做同输入 logits 和完整长对话对照。不要为得到同一输出而改变 reference
去模仿已知更粗的逐组窄化。

设计的逐次证据、周期和失败修复记录见 [LM Head 精度验证记录](logs/LMHead逐列尺度与INT16出口验证记录.md)。
