# CPU、CModel 与 RTL 的量化数值合同

## 参照关系与适用范围

量化 CPU 后端是硬件数值设计的快速参照，CModel 后端验证同一数值设计的功能执行。二者必须使用同一个导出包、相同的输入历史、采样配置与 KV 精度。Python 原生浮点模型仍是独立的模型质量参照，不能为了两端 token 一致而改变其计算方式。

CPU 的 W4A8 Matrix 采用独立的直接整数实现；CModel Matrix 通过 DYNAMIC_A8、ACCUM、REDUCE、FINAL、DMA 与输出缩放程序执行。浮点块在两端共用实际 Complex descriptor 的功能实现，避免一端调用宿主 `double/libm`、另一端使用硬件近似数学序列。共享组件使计算合同保持一致，但不构成两个独立实现互相证明；还必须使用真实 RTL 向量核验。

该功能参照不模拟完整 SoC 的总线、中断、CPU 指令或全部 Complex 流水周期。不能从其宿主 token/s 推导板端 token/s，也不能把聊天后端的 Matrix 周期统计当成完整模型周期。完整 SoC 的静态指令图还需要独立部署、逐阶段验证和性能测量。

## Matrix 的实际整数顺序

对于一个 token 的输入行，硬件先执行两次独立的 binary32 乘法：

$$
u=\operatorname{RN}_{32}(\operatorname{absmax}(x)\alpha),\qquad
s_A=\max\!\left(\operatorname{RN}_{32}(u\,c_{127}),2^{-24}\right),
$$

其中 $c_{127}$ 是 FP32 位模式 `0x3c010204`，不能用宿主 double 的精确除以 127 替代中间舍入。硬件共享数学序列生成近似倒数 $r_A$，再计算

$$
q^A_i=\operatorname{clip}_{[-128,127]}
\left(\operatorname{RNE}_{\mathbb Z}(\operatorname{RN}_{32}(x_i r_A))\right).
$$

scale 触发下限时，$r_A=2^{24}$。M4TS 状态中发布的是已经舍入的 FP32 $s_A$，随后使用相同的位模式生成 $M_A,N_A$。CPU 和重构特征都要模拟这条序列，不能分别采用 double scale、精确倒数或不同的半整数处理。

原生 AWQ W4 code 和 zero point 在同一有符号坐标中相减，不重新编码 W4。group-128 的部分和为

$$
P_{g,j}=\sum_{i\in g}q^A_i(q^W_{i,j}-z^W_{g,j}),\qquad |P_{g,j}|\le245760.
$$

静态权重 scale 编为 $s^W_{g,j}=M^W_{g,j}2^{-N^W_{g,j}}$。FP32 有效尾数保存在 Q31 容器中，低七位为零；RTL 可只乘 24 个有效位并补回位权。不能先动态形成 $s_A s_W$、再为每个 token 重编码静态 W profile。

组累加按硬件顺序进行。令当前公共指数为 $C$，下一个 group 的指数为 $N$，则

$$
C'=\max(C,N),\qquad
U'=U2^{C'-C}+P M^W2^{C'-N}.
$$

移位与相加都必须符合 signed64 和最多 15 位对齐窗口；发生溢出时显式报错，不能依靠宿主 `__int128` 继续执行并把结果视为硬件可实现。列间比较 absmax 前，要先确定整个 tile 的公共指数，再对所有列重对齐；逐列改变比较单位会低估先前列的幅值。

所有 tile 合并到同一 row 指数域后，只应用一次 token multiplier。最终选择统一的 power-of-two INT16 输出 scale，执行一次 RNE 和饱和；FP32 bias 在 INT16 归一化之后通过输出 MAC 加入。CPU 的 128 位临时整数用于承载和检查该有界表达式，不代表 RTL 拥有额外的 128 位累加能力。

## 浮点块的硬件映射

| 运算 | 数值程序与数据格式 | 必须遵守的顺序 |
| --- | --- | --- |
| RMSNorm | raw FP32 NORM；超过 256 的行用归约片和输出片 | 四 lane 全行 sumsq、共享 RECIP/RSQRT、输出重放；不允许每片独立归一化 |
| 残差 | FP32_ADD；INT32 容器存 FP32 位模式 | 与共享浮点加法器相同的舍入 |
| SwiGLU | raw FP32 SiLU ACT，随后 FP32_MAC 乘 up | SiLU 使用硬件近似 recipe，不调用宿主 `exp`；最后乘法保留 FP32 |
| RoPE | 编译期 FP32 sin/cos 表与 FP32_MAC | 先计算两个交叉乘积，再执行两次 FMA；普通定点 ROPE 的 Q1.15 格式继续保留 |
| QK | FP32_MAC 形成乘积、FP32_SUM 归约、FP32 乘 attention factor | SUM 采用相邻配对、八路交错部分和及平衡树，不能用 double 累加代替 |
| Softmax/PV | ONLINE_SOFTMAX_PV；每片最多 128 个 score、64 个 value lane | INIT/UPDATE 共享状态，跨片重缩放；FINAL 统一归一化；PV 使用真实 FMA |

FP32 RMSNorm 分片的每一轮分为两个阶段：先提交全部 `REDUCE0_PARTIAL/FINAL`，再重放全部 `OUTPUT_PARTIAL/FINAL`。最终片之前不输出归一化结果。部分和、总元素数和 inverse 属于同一逻辑行，不能在新片开始时重置。

ONLINE_SOFTMAX_PV 跨片的 max、sum 和 numerator 一起保留，padding 不进入最大值、指数与分母。不能对每片分别 Softmax 后再拼接；长上下文的注意力也不能因局部长度限制回退为不同的宿主运算。

### raw FP32 SiLU 的指令 ABI

现有 ACT 的非 QLT1 payload 使用原保留位 `bit 1` 表示 raw FP32 SiLU；function 必须是 SiLU，输入/输出 dtype 必须是 INT32 容器，scale 必须为 1。它直接保存 IEEE binary32 payload，不是把浮点位模式当成 INT32 数值执行 I2F。

inline decoder 将该标志展开至 descriptor 的 `0xaf` 字节；外部 descriptor 使用同一字段。该上下文中的字段不再仅表示 raw NORM。INT16 容器、其他 ACT function 和其余保留位组合必须拒绝。驱动入口为 `npu_drv_complex_fp32_silu_payload_encode()`，汇编器字段为 `raw_fp32: true`。该扩展沿用共享数学序列及浮点数据通路，没有新增 SiLU 乘法器。

## 导出包、上下文与实现配置

当前硬件数值包保留 v26 的全部 W4 code、zero point、weight scale、LM Head 逐列校正和模型权重。附加的 `rope.coefficients.fp32` 为 `[capacity, head_dim]`：前半维是 cos，后半维是 sin。默认 capacity 为 32768；64 维时表容量为 8 MiB，不包含预计算 KV。运行时不对模型数据计算 sin/cos，也不按 position 复制整套权重或指令。

完整导出器支持 `--max-context-tokens`。已有经核验权重包可通过 `prepare_hardware_float_package.py` 附加同一张表，避免重新下载或重新量化权重。运行时在开始推理前检查请求上限不超过编译期表容量。旧包缺失该数值合同标识时，正式量化聊天默认拒绝；历史诊断只有显式设置 `QWEN_ALLOW_LEGACY_NUMERICS=1` 才能继续，不允许混入验收。

实际 RTL 配置必须保留 FP32_SUM、raw RMSNorm 与 raw SiLU 所需的通用数学控制通路。完整 FPGA 配置和 SoC 的 NPU 默认项需启用 `COMPLEX_GENERIC_SUM_STREAMS` 与 `COMPLEX_LEGACY_SLOW_CONTROLLER`，关闭仅允许旧 NORM 子集的限制。裁剪配置不能继续宣称支持同一包。该配置要求只涉及 NPU 功能，不修改 CPU cache 或 CPU 微架构。

## 验收与证据

验收依次要求：硬件原语与 descriptor 向量逐 bit 对照；完整 ChatML 前缀与生成过程的逐层检查点、logits、token 对照；真实持久 KV 的多轮正文审查。相同渲染文字不等于相同 token，相同首 token 也不能替代全层数值检查。

`--max-context-tokens 32768` 证明的是容量配置。实际输入长度、KV 长度、生成量、EOS 和历史裁剪要分别记录；没有填满 32K 的测试不能作为满 32K prefill 验收。专业问答的事实正确性需要人工阅读，不能以退出码、token 相同或关键词命中代替。

执行命令、源码和模型哈希、反例及实际结果单独保存在[硬件数值对齐与长对话核验记录](logs/CPU_CModel_RTL数值对齐与32K长对话核验记录.md)。
