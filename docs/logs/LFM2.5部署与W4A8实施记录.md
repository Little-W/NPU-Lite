# LFM2.5-350M 部署与 W4A8/W6A8 设计

实际导出、CModel、裸机和 Verilator 操作步骤见
[LFM2.5-350M 部署与运行指南](../LFM2.5-350M部署与运行指南.md)。

## 1. 目标与量化原则

目标模型为 `LFM2.5-350M-QAD-Q4_0.gguf`，目标平台频率为 100 MHz，持续解码目标为 2 token/s。部署采用 INT8 activation 与 INT4 weight 的 W4A8 Matrix 路径；模型编译阶段完成权重解析、布局转换、地址分配、scale 参数生成和静态指令调度，裸机软件只提交编译后的 NPU 程序并处理中断或轮询。

量化选择遵循以下优先级：

1. 默认保持 LFM2.5 发布模型的原生量化格式和原生 scale，不执行隐式二次重量化。
2. 原生 Q4_0 权重只做无损的字节重排。每个 32 元素 block 的 FP16 scale 转成数值等价的 FP32 参数，交给 Complex 浮点流水使用。
3. 原生 Q6_K 张量默认保持 Q6_K。编译器把 6-bit 量化码和原生分组 scale 无损重排为 W6A8 布局，并由 Direct Matrix 与 Complex 分块归约执行；任何不支持该路径的目标仍必须显式拒绝，不得静默转成 Q4_0。
4. Q6_K→Q4_0 只允许通过显式实验开关启用，部署产物必须标记为 `experimental_q6_k_to_q4_0`。只有精度门禁与原生实现等价或满足既定阈值后，实验产物才能用于性能验证。
5. 如果额外量化导致回答质量、困惑度、终止 token 或思考模式异常，直接退回原生量化路径，再补充 Q6_K 硬件 lowering；不得通过放宽精度标准掩盖问题。

这一规则与 Liquid AI 的 QAD 目标一致：模型在量化约束下训练，部署应优先保留发布权重所使用的量化表示。[LFM2.5-350M 模型卡](https://huggingface.co/LiquidAI/LFM2.5-350M)、[GGUF 发布页](https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF)、[Liquid AI QAD 说明](https://huggingface.co/blog/LiquidAI/qad)。

## 2. 已解析模型结构

当前验证文件：

```text
.work/models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf
size   = 219312832 bytes
sha256 = 3d10b6ab8fc91a919534b9558e266255aca0bbc7f6d015963599aa9e74e05b1d
```

无第三方依赖的 `compiler/traditional/lfm2_gguf.py` 已解析 GGUF v3、F32、Q4_0 和 Q6_K。当前文件包含 148 个 tensor：

| GGML 类型 | Tensor 数 | 逻辑元素数 | 载荷字节数 | 默认处理 |
|---|---:|---:|---:|---|
| Q4_0 | 92 | 287309824 | 161611776 | 保留原始量化码和 block scale，重排为 W4A8 Direct B |
| Q6_K | 1 | 67108864 | 55050240 | 无损重排为 W6A8 Direct B；Matrix 每 16-K 输出部分和，Complex 应用原生 scale |
| F32 | 55 | 65280 | 261120 | 作为 Norm、scale 和其他编译期参数 |

模型为 16 层、hidden size 1024、FFN size 4608、16 个 attention head、8 个 KV head、词表 65536、最大 context 128K；10 层为 short convolution，6 层为 attention。架构语义以 Transformers 的 [LFM2 实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/lfm2/modeling_lfm2.py) 为准。

### 2.1 ShortConv 硬件映射和统计口径

ShortConv 的 `in_proj` 和 `out_proj` 已可由 Q4 Matrix 路径执行，10 层 3-tap depthwise Conv 的 122880-byte F32 权重也已计入固定权重流量。TVM 后端现已支持 ShortConv 内核 lowering：`B⊙x`、三行状态更新、3-tap Conv、FP32→INT8、`C⊙conv(u)` 和最终重量化均生成静态 NPU 命令。完整 LFM GGUF 图尚未实例化这套内核，因此整模型周期仍是预算而不是 token 实测。

每层需要 2048 次门控 MUL 和 3072 次 Conv MAC，10 层共 51200 个乘积项。静态映射使用共享 Matrix/Vector PE 执行两次 INT8 逐元素乘，使用四条 `FP32_REDUCE_MAC(rows=3,length=256)` 执行 1024 通道 Conv，并用 12 条 L1 `COPY_1D` 更新 `[4片,3行,256通道]` 状态。真实尺寸 CModel 门禁验证了 93 条编译器生成命令和 1024 个通道，实测 20454 cycle/layer，即 204540 cycle/token；低于 300000-cycle ShortConv 预算。首层 `in_proj`、gate、卷积和跨 token L1 状态现已连接，剩余工作是连接 `out_proj`、残差及后续层。详细命令、流量和周期表见 [LFM2.5-350M 2 token/s 精确性能预算](../LFM2.5-350M_2token性能预算.md)。

真实 GGUF 卷积权重也已接入同一生成链。源文件把每个通道的三个 FP32 tap 连续保存，
编译器在导出期重排为硬件使用的 `[4 tile,3 history row,256 channel]`，目标端不执行
权重转置。`blk.0.shortconv.conv.weight` 的 3,072 个真实 FP32 系数生成 12,480-byte
常量区和相同的 93 条命令；CModel 使用确定性 gate/state 输入逐位核对全部 1,024 个
卷积输出，仍为 20,454 cycle。输出重量化 scale 现由逐层校准结果固化；这项单核门禁
与后续首层连续程序门禁共同覆盖真实卷积权重、布局、scale 和状态，不代表完整 token
已可执行。

### 2.2 整模型静态导出规划与逐 token 串口输出

`compiler/tvm_backend/lfm2_static_frontend.py` 现可直接读取实际 GGUF，校验 16 层、
148 个张量和 ShortConv/Attention 层序列，并导出完整的逐层算子拓扑、外部权重绑定、
ShortConv/KV 常驻状态及所有原生 Q4_0/Q6_K 线性分段。实际模型导出值为 93 个线性
张量、19,072 条 Matrix、26,240 条 Reduce、354,418,688 MAC；这些数值与独立性能
预算器一致。外部权重已按执行顺序和 32 KiB 对齐分配为 265,502,720-byte 镜像，共
使用 16 个 16 MiB 窗口；全部 19,072 个 Matrix 分段的 weight code 和对应 scale
均被交织放入同一窗口。完整线性序列含恢复窗口 0 只需要 16 次切换。硬件、
CModel、驱动和汇编器已实现静态 `SET_WEIGHT_WINDOW` 屏障，窗口切换不需要 CPU 改写
基址寄存器。前端已经能够把任一真实 Q4_0/Q6_K 线性计划展开成可汇编的 cmd128，
按窗口变化插入屏障，并在内核结束时恢复窗口 0。规划 manifest 仍保留
`whole_model_npu_program_emitted=false`，因为全部线性内核、Norm、ShortConv、Attention
和跨 token 状态尚未连接成一个整 token program。

前端现提供 `--weight-output`，直接把 GGUF 的 Q4_0/Q6_K 张量离线重排为上述常驻
DDR 镜像，F32 参数按原始位型写入，布局空隙清零，并把镜像大小、SHA-256、对齐和
窗口数写回 manifest。真实模型导出生成 265,502,720-byte 镜像，SHA-256 为
`450fbad34e824e7543a96a6093646189576b7107268939df008b3b5c593dbcdf`；单核离线转换
耗时 72.30 秒，峰值常驻内存 297,604 KiB。该过程在模型编译期执行，目标 CPU 不参与
模型权重复制。

同一导出过程生成定长 token 记录表和连续字节区。目标端根据 token ID 进行 O(1)
查表，不运行 Python tokenizer，也不重新解码已生成的历史。生成的无动态内存 C 循环
在每次 `run_token` 返回后立即把该 token 的 ByteLevel 原始字节送给 UART 回调，完成后
才进入下一 token 计算；控制 token 不显示，EOS 立即结束。真实 65,536 词表产物为
1,445,911 byte，其中字节区 397,271 byte。Host 严格 C11 测试已按“你→好→EOS”顺序
验证输出为 UTF-8 `你好`，且 EOS 前恰好调用三次模型 token 接口。

KV Cache 已采用编译器控制的 layer-major K/V 布局。2K context 下，6 个 Attention
层的 12 个 cache 区各为 1,048,576 byte，总计 12,582,912 byte，可全部由当前单个
16 MiB `KV_BASE` 窗口寻址。编译器为每层生成两条静态 `DMA_SCATTER_ND`，运行时
只需在 L1 写入 4-byte position；K/V 结果分别按 `cache_base + position * 512`
落入 DDR。真实计划在 position=37 的 CModel 门禁中验证 1,024/1,024 byte 正确，
耗时 462 cycle。4K context 总计 25,165,824 byte，会跨两个 KV 窗口；硬件、CModel、
驱动和汇编器现已实现 ordered `SET_KV_WINDOW`。编译器在第二窗口的两条 Scatter 前
切到窗口 1，随后恢复窗口 0，CModel 已验证跨 16 MiB 边界的 1,024/1,024 byte 写回。
4K 导出计划的 `kv_scatter_kernel_available` 现为 true。

真实 `blk.0.shortconv.in_proj.weight[1024,3072]` Q4_0 内核生成 769 条命令：1 条
accumulator 清零、384 条权重/scale DMA、192 条 Direct Matrix 和 192 条
`FP32_REDUCE_MAC`。CModel 使用真实 GGUF 权重和全 1 INT8 输入验证 3,072/3,072 个
FP32 输出逐位一致，当前保守 ordered 调度为 741,510 cycle。该周期暴露了 DMA、Matrix
和 Reduce 被串行化的问题，后续整模型接入必须加入双缓冲与跨引擎流水，不能把这一
功能基线直接外推为最终性能。

首层入口现已形成可直接导出的连续 cmd128：Q6 embedding、INT8 重量化、首层
RMSNorm 和 `shortconv.in_proj` 共 789 条命令、12,624 byte。编译器让 Norm 输出和
Matrix A 使用同一 L1 地址，并在导出时拒绝生产者/消费者 scale 不一致的计划；目标
CPU 每 token 只写 4-byte token ID，中间张量 CPU 搬运为 0 byte。真实权重 CModel
验证 3,072/3,072 个 FP32 投影结果逐位一致，总计 746,569 cycle，即 100 MHz 下
7.46569 ms。这个周期是 ordered 功能基线；下述后继程序已经接入 ShortConv gate 与
状态，后续性能工作仍需重叠权重 DMA、Matrix 与 Reduce。

首层入口现已进一步接到完整 ShortConv core。编译器为 B/C/x 三个 gate 生成 12 条
`FP32_REQUANTIZE`，随后执行输入门控、三行状态移位、真实 3-tap depthwise Conv、
输出门控与最终重量化；`[4,3,256]` INT32 状态占 12,288 byte，在首次 token 前清零，
每轮由 NPU DMA 将 `next_state` 写回同一 L1 常驻区。组合程序共 889 条 cmd128、
14,224 byte，其中 DMA/Complex/Matrix/Vector 分别为 409/224/192/64 条。运行期 CPU
仍只写 4-byte token ID，中间激活和状态 CPU copy 均为 0 byte。真实校准 scale 与
真实 GGUF 权重的 CModel 门禁验证 1,024/1,024 个输出和 3,072/3,072 个状态字逐字节
一致，总计 762,775 cycle，即 100 MHz 下 7.62775 ms；相对 in-proj 入口新增
16,206 cycle。

卷积的 `input_gate_accumulator_scale=in_proj_output_scale²` 在编译期乘入 FP32 tap，
避免把 INT32 gate code 当作无尺度实数。10 层共重排 122,880 byte 卷积系数，并生成
1,920 byte 的 in-proj、conv 和 output-gate 重量化参数；参数全部放入原有对齐空隙，
完整权重镜像仍为 265,502,720 byte，SHA-256 为
`5ae647b06d25975c9cab8fecd1e81b1c7861087ae169cf80ef428d52564ff7c4`。对应首层命令
SHA-256 为 `89e6b44c6a1ec1bdcfe43915eab3a7af58e4b7e7ae0618502d13ca1d8c488913`。

首层 mixer 后半段也已接通。ShortConv 的 1,024 元素 INT8 输出直接作为真实
`blk.0.shortconv.out_proj.weight[1024,1024]` 的 Matrix A；out-proj 的 FP32 结果与
一直保留在 L1 的原始 Q6 embedding FP32 值通过 4 条 `FP32_ADD` 完成残差，再由 4 条
`FP32_REQUANTIZE` 转为 `layer_0_mixer_residual` 的校准 INT8 scale，供 FFN Norm 直接
使用。完整入口至 mixer residual 共 1,155 条 cmd128、18,480 byte，DMA/Complex/
Matrix/Vector 分别为 539/296/256/64 条。CModel 验证 1,024/1,024 个 FP32 residual、
1,024/1,024 个 INT8 residual 和 3,072/3,072 个状态字一致，共 1,010,582 cycle，
即 100 MHz 下 10.10582 ms；相对 ShortConv core 新增 247,807 cycle。

新增的 residual 重量化参数仍放在卷积绑定后的对齐空隙。10 层 ShortConv 静态参数
由 1,920 byte 增至 2,560 byte，权重镜像总大小不变；最新镜像 SHA-256 为
`8157e2a2dd181804a680bcded4a63d804993bf7fb6152ad4a7c0681165c1aafe`，mixer 命令
SHA-256 为 `56ff6191f7fe7fe1ba062d2e26547d3803465b01d5f144904a24327d80d5ce1e`。

首层 FFN Norm 已直接接在 mixer residual 的 INT8 L1 地址之后。编译器从既有权重
镜像加载真实 `blk.0.ffn_norm.weight` 的 1,024 个 INT8 gamma code 和 64-byte QNorm
参数，执行四个归约分片和四个输出分片，并把结果写到独立 L1 区供 FFN gate/up 两个
投影共享。新增 2 条 DMA 和 8 条 NORM 后，整链为 1,165 条 cmd128、18,640 byte；
CModel 验证 1,024/1,024 个 Norm INT8 输出、1,024/1,024 个 mixer FP32 residual 和
3,072/3,072 个状态字一致，共 1,012,798 cycle，即 100 MHz 下 10.12798 ms。命令
SHA-256 为 `d5d22ee1f649c40529801126a412b219cc5189834913e7c02f2693c3a8411946`。

首层 SwiGLU FFN 也已经接通。`ffn_gate[1024,4608]` 与 `ffn_up[1024,4608]` 共享
FFN Norm 的 L1 输出，随后执行量化 SiLU、4,608 元素 INT8×INT8→INT32、静态重量化、
`ffn_down[4608,1024]` 和 FP32 残差相加。最终 residual 同时保留 FP32 结果和供下一层
使用的校准 INT8 结果。16 层所需 gate/up/SiLU/product/residual 五类静态记录共
5,120 byte，全部放入既有对齐空隙；裸机不动态计算 scale 或 zero point。

从 token ID 到首层最终 residual 的连续程序为 4,405 条 cmd128、70,480 byte，
DMA/Complex/Matrix/Vector 分别为 1,957/1,280/960/208 条。真实 GGUF、真实校准配置
的 CModel 门禁验证 1,024/1,024 个 FP32 residual、1,024/1,024 个 INT8 residual 和
3,072/3,072 个 ShortConv 状态字逐字节一致，计数为 4,346,903 cycle，即 100 MHz 下
43.46903 ms。正式命令 SHA-256 为
`3acbbd0b7fbb69882fe9619178e8f45512216c4b60babe8073961eae7d657730`；包含 FFN 静态
记录的 265,502,720-byte 权重镜像 SHA-256 为
`a70cbcdd1c257f088493d6f521732e050649040ffb082e96a641ba6a09cca25a`。这证明第一个
Transformer 层已经完整静态化，但 15 个后续层、LM Head 和 Argmax 尚未拼成整 token
程序，因此 `whole_model_npu_program_emitted` 与 `one_token_cmodel_validated` 仍为
false。

线性内核的 activation、weight staging、partial、scale 和 FP32 accumulator 五个 L1
基址现均由编译器构造参数给出。生成前会检查 16-byte 对齐、1 MiB L1 边界和五段互不
重叠；因此 embedding、Norm、ShortConv 三路输出、Attention Q/K/V 和 FFN 分支可以
由整图分配器直接连接，目标 CPU 不需要在固定 `LINEAR_A_L1/LINEAR_ACC_L1` 之间搬运。
默认地址继续保持原单内核 ABI，已有 Q4/Q6 数值门禁不变。

全模型 93 次线性调用现已进一步合并为一份 Sequencer 镜像。83,456 条 Matrix/DMA/
Reduce 基础命令加上每次调用一次 accumulator 清零和 16 次权重窗口切换，共 83,565
条 cmd128、1,337,040 byte；完整汇编 SHA-256 为
`60b317ee5c15f00593766d71987ba99b2d92672a8ed5782c3e1afeac9ca8a404`。命令 ID 每
1,024 项循环复用，权重窗口跨 93 次调用持续跟踪，最后只恢复一次窗口 0。该镜像尚未
插入 activation producer、accumulator consumer 和非线性算子，故 manifest 保持
`whole_token_executable=false`。

6 个 Attention 层的前半段已统一为可执行静态片段。每个片段连续执行 mixer RMSNorm、
Q/K/V 原生 Q4 投影、16 个 query head 与 8 个 key head 的 RMSNorm、RoPE 和 K/V
append。RoPE 不在裸机动态调用 `sin/cos`：编译器按校准后的 norm/rope scale 比例生成
每 layer、Q/K、position 独立的 split-half INT16 Q1.15 系数记录；运行期共享 4-byte
position 由 `DMA_GATHER_ND` 选择系数，INT8→INT16、RoPE 和 INT16→INT8 全部在
NPU 内完成。2K context 下原 K/V cache 为 12,582,912 byte，12 份 RoPE 表增加
3,145,728 byte，整个 KV 常驻区为 15,728,640 byte，仍处于一个 16 MiB 地址窗口。

每个 Attention front 固定 575 条 cmd128，其中 DMA 276、Complex 170、Matrix 128、
Control 1 条；6/6 个真实层均成功汇编，结束 weight window 依次为 1/3/5/6/8/9。
layer 2 使用真实 GGUF Q/K/V、真实 gamma、校准 scale 和 position=11 的 CModel 门禁
验证 1,024 个 query、512 个 key、512 个 value 以及 key/value DDR append 全部逐字节
一致，计数为 501,537 cycle，即 100 MHz 下 5.01537 ms。当前验证边界止于 KV
append，QK、分段因果 Softmax、PV、output projection 与 residual 尚未接通，不能把
该结果表述为完整 Attention 层或完整 token。

固定有效长度不超过 16 token 的 Attention core 已形成独立可执行门禁。编译器仅读取
已经填充的 KV prefix，因此 decode 行不需要生成因果 mask；8 个 KV head 分别重排为
Direct B，并被对应的两个 Query head 复用。QK 的 M=1 query 和 PV 的概率向量都由
DMA 生成紧凑 A，量化 Softmax、score/context requant 参数全部来自模型编译阶段。
6/6 个 Attention 层均可汇编为 230 条 cmd128（DMA 101、Matrix 80、Complex 48、
Control 1）；layer 2、T=12 的合成等 K/V 数值门禁验证 QK 各列一致、Softmax 概率
一致，并逐字节核对 1,024 个 GQA context 输出，CModel 计数为 16,259 cycle，即
100 MHz 下 0.16259 ms。该结果用于确认数据布局和 GQA 共享关系，下一步仍须把相同
语义扩展到 2K/4K 分片并与 output projection、residual 连接。

长上下文实现现已使用相同 Direct 阵列覆盖 1～4096 个编译期固定有效 token。KV DDR
保持 token-major 512-byte record，DMA 每次顺序读取 16 个完整 record，从而避免按
head 对 DDR 做跨 512 byte 的碎片读取；head 提取、K 转置和 panel 排布全部在 L1 内
完成。score 与 probability 按 16 个 head 分行存储，行宽向上补齐到 16 byte；长度
超过 256 时，每一行独占一条三阶段 Softmax 分片链。PV 为每个 Query head 保留
64-lane INT32 context，后续 token tile 通过 Direct `accumulate_c` 读回并继续累加。

T=17 的 layer 2 真实校准 CModel 门禁覆盖两个 KV tile：408 条 cmd128、23,233 cycle，
均匀 K/V 用例的 1,024 个 context 输出全部逐字节匹配独立整数参考。最大 T=4096
结构门禁生成 46,372 条命令，其中 DMA 21,011、Matrix 20,480、Complex 4,880、
Control 1；每个 head 包含 16 个 max 分片、16 个 exp-sum 分片和 16 个 output 分片。
所有长度、地址、分片角色和累加标志均由编译器写死，运行期 CPU 不搬运张量也不参与
数值运算。

Attention 的后半段现已接入。`build_attention_mixer_layer_kernel_document()` 顺序拼接
Attention front、任意 1～4096 token 的 tiled core、真实
`blk.<layer>.attn_output.weight` 原生 Q4 output projection、四片 `FP32_ADD` residual
和四片 `FP32_REQUANTIZE`；`build_attention_layer_kernel_document()` 在其后直接拼接同层
SwiGLU FFN。整图分配器传入 residual ping-pong L1 地址，构建器拒绝 residual 之间及其
与长 score/probability arena 的重叠，地址不是硬件参数。入口/最终 weight window 显式
追踪，要求恢复时在完整 FFN 之后才返回调用者窗口。

T=17 时，6 个 Attention 层的完整 mixer+FFN 程序已全部汇编，命令数依次为
4,501/4,501/4,501/4,501/4,504/4,505；metadata 均声明 CPU 张量搬运、CPU vector
math 和中间 copy 为 0。layer 2 mixer 的真实 GGUF Q4 权重、真实 Norm/Attention 参数、
32-token KV/RoPE 初始化镜像和 position=16 已在单条 CModel 指令流中执行：1,248 条
cmd128 成功完成，并写入新的 FP32/INT8 residual，计数为 772,575 cycle，即 100 MHz 下
7.72575 ms。该串联门禁验证窗口切换、front→QK/Softmax/PV→output projection→residual
的可执行连接；front 与 tiled core 的数值结果仍由各自的逐字节参考测试覆盖。完整模型
Sequencer、末级 Norm、Q6_K LM Head、Argmax 和一 token SoC 验证仍未完成。

### 2.3 真实参考图校准和静态 scale 绑定

编译期工具 `compiler/tvm_backend/lfm2_reference_calibrate.py` 已按发布架构直接读取
GGUF，并以 float32 执行 RMSNorm、ShortConv、带 Q/K RMSNorm 与 RoPE 的因果
Attention、SwiGLU、末级 Norm 和绑定 Q6_K LM Head。Q4_0 与 Q6_K 均使用原生 code
和 scale 解码，不经过实验性 Q6_K→Q4_0。工具记录完整导出图的 299 个具名激活边界
和 93 个原生量化线性输入，生成带 5% headroom 的 symmetric INT8 binary32 scale；
该工具及其 PyTorch、NumPy、`tokenizers` 依赖只存在于开发主机。

以 `你好` chat 模板得到 11 个校准 token 的实测结果如下：

| 项目 | 结果 |
|---|---:|
| 主机参考执行时间 | 2.585 s（CUDA） |
| 激活 scale | 299/299 |
| 线性输入 scale | 93/93 |
| 参考 next-token | 6400（`好`） |
| 校准 JSON | 40,853 byte |
| 校准文件 SHA-256 | `f8d0ffdb6506a65fcd75a14fd51edcce0abd931bac172a5596f336d9ff76863c` |
| 校准后权重镜像 | 265,502,720 byte |
| 校准后权重 SHA-256 | `a54b19f495a19e7290d11a37278fb84394aa9c8de9f0b7aa6217f2e297eae893` |

静态前端会核对校准格式、源模型 SHA-256、全部 299 个激活名和 93 个线性 tensor 名，
缺项、额外项、非有限 scale 或不可表示的 binary32 数值均导致导出失败。93 个输入
scale 在权重导出时直接乘入对应原生 weight-scale record；例如
`blk.0.shortconv.in_proj.weight` 的首个原生 scale `-0.004596710205078125` 与输入
scale `0.06800971925258636` 折叠为 `-0.00031262097763828933`，产物逐位核对一致。
因此裸机不估算 scale、不计算模型参数，也不增加逐块 FP32 乘指令。

这次单提示校准证明了参考图、静态参数和权重导出的连接，不是最终精度结论。发布前
仍需用代表性语料累计范围，完成逐层误差、logit/top-k、困惑度、终止 token 和完整
对话验证。当前 `whole_model_npu_program_emitted` 与 `one_token_cmodel_validated` 仍为
false；下一步是把首层真实 RMSNorm、线性输出消费者及 ShortConv/Attention 数据流
拼成可执行 layer program。

校准后的静态前端现已完成真实 RMSNorm 内核绑定。模型中的 45 个 Norm 全部使用
GGUF F32 gamma 和对应的编译期输入/输出 scale 生成：33 个主干节点形状为
`[1,1024]`，6 个 Query Norm 为 `[16,64]`，6 个 Key Norm 为 `[8,64]`。F32 gamma
只在导出期量化成 symmetric INT8 常量，scale、zero point 和 epsilon 固化在 NPU
参数记录中，裸机不执行浮点参数计算。全模型合计生成 276 条 NORM cmd128；1024 宽
节点各使用 4 条 REDUCE0 和 4 条 OUTPUT 分片，64 宽多行节点各使用一条命令。

真实 `layer_0_mixer_norm` 使用输入 scale `0.0015421229181811213`、gamma scale
`0.00916607677936554`、输出 scale `0.06800971925258636` 和 binary32 epsilon
`9.999999747378752e-06`。真实 gamma 的最大量化绝对误差为
`0.004581227898597717`；确定性 INT8 输入经 CModel 验证 1,024/1,024 个输出与参考
量化结果一致，计数为 3,045 cycle。该门禁尚未比较 F32 gamma 与 INT8 gamma 对完整
模型 logit 的影响，若质量门禁不通过，应提高 Norm 参数精度或扩展混合类型指令，而
不能通过放宽误差阈值接受回归。

embedding 与首层 Norm 的跨算子通路也已接通。静态程序先执行原生 Q6 Gather 和
FP32 scale-MAC，再用 4 条 256 元素 `FP32_REQUANTIZE` 生成校准 INT8 activation，
随后直接执行 8 条分片 RMSNorm；中间结果始终留在 L1，CPU 每 token 只写 4-byte
token ID。真实 Q6 词条与真实 `blk.0.attn_norm.weight` 的端到端 CModel 门禁验证
1,024/1,024 个输出一致，共 20 条 cmd128、5,059 cycle。

45 组量化 gamma、QNorm 参数以及 embedding 重量化参数共 37,504 byte。编译器把它们
放入各 F32 gamma 绑定后的 32 KiB 对齐空隙，91 个静态区间与所有 148 个权重 payload
逐项检查无重叠，因此完整权重镜像仍为 265,502,720 byte。写入这些参数后的镜像
SHA-256 为 `18081fc9692846f1ad9a7c7b50e5bbbba618476a3ebc4112eafb475c5444a70e`；
manifest 为每项记录地址窗口、偏移、scale、量化误差和内容 SHA-256。此前
`a54b19...` 镜像只完成线性 activation-scale 折叠，本镜像是包含 Norm 静态参数的
后继产物。

## 3. 原生 Q4_0 到 NPU 的映射

GGML Q4_0 每个 block 含 32 个 signed 4-bit 权重和一个 FP16 scale。量化 nibble 在文件中使用偏移码，逻辑权重为 `q-8`；同一 packed byte 的低半字节对应 block 的 0～15 位置，高半字节对应 16～31 位置。编译器把它变换为 NPU 的 K-group-major、N-tile-major Direct B：

```text
logical weight: B[K,N]
Direct group:   8 K elements
Direct N tile:  16 output channels
group bytes:    64
scale record:   16 × FP32 = 64 bytes for each (N-tile,K-block)
```

该变换不改变量化码。尾部 N lane 填零，scale 同步填 0。实现依据 llama.cpp 的 [Q4_0/Q6_K 参考代码](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c) 和 [公共 block 定义](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) 校验。

Matrix 先产生 INT32 block dot，Complex 再执行：

```text
fp32_acc[n] += fp32(int32_partial[n]) * fp32(weight_block_scale[n])
```

activation scale 需要时作为第二个编译期参数乘入。不得把一个 tensor 的所有 Q4_0 block scale 合并成单个 per-channel scale；这样会改变发布模型的量化语义。

## 4. W4A8 算力与带宽预算

一个物理 PE 用两个 4×4 叶乘法器组合一个 signed 8×4 乘法，每拍完成 8 个 W4A8 MAC。16 个 PE 合计 128 MAC/cycle，在 100 MHz 下为 12.8 GMAC/s，即按一次乘法和一次加法分别计数为 25.6 GOPS。

当前模型稠密权重约需 354418688 MAC/token，其中普通 Q4_0 投影为 287309824 MAC，绑定 embedding/LM Head 为 67108864 MAC。若全部密集计算都达到 W4A8 峰值，纯计算上限约为 36.1 token/s，因此 2 token/s 的主要限制仍是 DDR 权重流量和任务调度。

TVM 文件产物现已支持外部 DDR 常驻权重：模型 C 文件不展开权重数组，生成入口的
workspace 排除 weight region，加载器把 `.const.bin` 放到 manifest 指定的 region
offset 后，`init` 直接配置物理地址根。CModel 连续两轮执行验证了计算结果一致且初始化
权重复制为 0 byte。该机制解决启动时重复保存和搬运权重的问题；完整模型的 Direct
权重仍超过单个 24-bit region offset 窗口，必须由后续指令级地址重定位拆成多个窗口。

全部权重额外转成 Q4_0 时，估算流量约为 199621632 byte/token，但这不是原生精度基线。按已实现的 Direct 布局计算，原生 Q4_0 的量化码与 FP32 block-scale record 共 179568640 byte，原生 Q6_K 直连布局为 83886080 byte，加上 F32 参数后约为 263.7 MB/token。800 MB/s 的有效 DDR 读带宽对应约 3.03 token/s 的裸权重上限；2 token/s 需要约 527.4 MB/s，即有效带宽的 65.9%。剩余带宽必须覆盖激活、KV Cache、命令和总线竞争，因此后续仍需压缩 scale 表示并保证每个 token 只读取一次主要权重。

## 5. 原生 Q6_K 到 NPU 的映射

模型中唯一的 Q6_K 张量是共享的 `token_embd.weight[65536,1024]`，同时用于输入 embedding 和最终 LM Head。每个原生 256 元素超块含 128 byte 低四位、64 byte 高两位、16 个 signed INT8 子块 scale 和一个 FP16 delta；每 16 个权重使用一个有效 scale。编译器新增 `pack_q6_k_direct_w6a8()`，只执行以下变换：

```text
signed Q6 code: 保持 -32..31，不重新量化
Direct group:  4 K × 16 output channels，每个 code 放在一个 byte 的低六位
group bytes:   64
scale record:  16 × FP32 = 64 bytes for each (N-tile,16-K subgroup)
effective scale = exact_fp32(fp16_delta × int8_subgroup_scale)
```

FP16 有效数的尾数与 INT8 整数相乘最多需要 18 个有效二进制位，可由 FP32 精确保存，因而 scale 变换不引入额外舍入。W6A8 将 INT8 activation 和 signed Q6 weight 各拆成两个小位宽段，复用每个 PE 的 16 个 4×4 叶乘法器，每拍完成 4 个 W6A8 MAC；16 PE 在 100 MHz 下为 6.4 GMAC/s。单次 67108864-MAC LM Head 的纯计算下限约 10.49 ms，明显低于 80 MiB 直连权重及 scale 的 DDR 读取时间，因此不会成为 2 token/s 的算力瓶颈。

实际模型整表重排得到 67108864 byte 量化码和 16777216 byte scale，SHA256 分别为 `f606d6103c5bb42556005f67007bd3ae9a04fa8df14dcc014d3b6c7295e023df` 与 `0d18cfab90dd098c75b31560edf91afde0c8792fece76f3f2ce6bdcb32780181`。`plan_native_q6_w6a8_linear()` 为一个 token 生成 4096 个 K=1024、N=16 Matrix tile；每个 tile 输出 64 行 16-K INT32 partial，随后由两条 32-row `COMPLEX_FP32_REDUCE_MAC` 完成原生 scale 归约，共 8192 条归约命令。所有地址和命令在模型编译期确定。

`DIRECT_GEMM` payload bit 5 已实现 `b_q6`：命令头保持 INT8，Q6 code 存在每个 B byte 的低 6 bit；该模式固定 M=1、紧凑 A/C、禁止 Matrix 旧 C 累加，并每 16-K 写出一行 16-lane INT32 partial。PE 把 Q6 拆为 unsigned low4 和 signed high2，复用既有 16 个 4×4 叶乘法器以及 INT8 的两条 signed32 累加 lane，没有复制乘法阵列。硬件不提供随模型变化的 A-cache 深度参数；每条命令按 K 和格式装载实际需要的 A root，A/B/partial 的 L1 地址与跨度全部由编译器安排。W6A8 单条 K 上限为 2048，更大的 K 在编译期切成多个 256-K 对齐段；本模型 LM Head 的 K=1024 只装载 256 个 64-bit A root。

Assembler、Driver、CModel、Inline Decode、Direct Controller、共享 PE 与随机数值门禁使用同一编码。Direct 命令的紧凑 A/C 标志、A/B/C L1 引用、K、tile stride 和 region size 构成软件调度合同；同一份 RTL 可执行不同模型与不同 K 分段。性能门禁同时要求计算窗口 `pe_steady_x1000=1000` 和空间利用率 `pe_space_x1000=1000`，保证 PE 活跃期间不因 A/B 握手产生气泡。命令前 A 装载和部分和写回仍是 Matrix→Complex 流水及跨 N tile A 驻留需要优化的对象。

输入 embedding 已生成独立的 token-indexed Q6 视图。每个词条占 2,048 byte：
前 1,024 byte 保存 signed Q6 code，后 1,024 byte 保存 64 个按 16 byte 对齐的
FP32 effective-scale slot。完整镜像为 134,217,728 byte，SHA-256 为
`ceb337cf247e76e7a11c14b3ae07c6c3954163fc96aab3fd459419478f6b41f1`，常驻
input 全局地址区；绑定 LM Head 的 80 MiB Direct 视图仍位于 weight 区。运行期
软件只写 4-byte token ID，`DMA_GATHER_ND` 直接读取对应 2,048-byte 记录，DMA
把 code 符号扩展为 INT32，两条 32×16 `FP32_MAC` 复用 Complex 的两路共享乘法器
应用 64 个 subgroup scale，输出 1,024 个 raw-binary32 embedding。真实 GGUF 第
一个词条的 CModel 门禁验证 1,024/1,024 个输出一致，整个内核只有 6 条静态命令，
功能模型计数为 2,527 cycle。
该方案以 128 MiB 常驻 DDR 空间换取每 token 2 KiB 的顺序读取和零 CPU 向量计算；
后续若 DDR 容量紧张，可在不改变命令 ABI 的前提下压缩 scale slot。

## 6. 原生分块执行现状与后续流水

Q4_0 的 block scale 语义要求每 32 个 K 元素形成一次独立部分和。当前已经实现 `DIRECT_GEMM.q4_block_partials`：一条 W4A8 Matrix 命令可连续覆盖最多 4096 个 K，并为每个 32-K block 写出一行 16-lane INT32 部分和。编译器的 `plan_native_q4_w4a8_linear()` 以 K segment 为外层、N tile 为内层生成计划，K=4608、N=17 时生成 4 个 Matrix 段，使同一个 A 段的全部消费者连续排列；scale record 的物理布局仍按 N-tile/K-block 连续排布。后继 `COMPLEX_FP32_REDUCE_MAC` 每条连续消费最多 32 行部分和与原生 scale，并归约到同一 FP32 输出行。K=4096 的一个 N tile 从 128 条逐块 scale-MAC 降到 4 条静态命令；K=4608 的 4096+512 两段共使用 5 条归约命令。Q6 planner 使用同样顺序，并按每四个 K 占一个 8-byte root 计算 compact-A 物理偏移 `2*k_start`。CModel 已通过 Matrix→批量 scale 归约的端到端数值门禁。

这一实现先建立原生量化正确性基线，还没有达到最终吞吐目标。RTL 的 M=1、N=13、K=65 用例为 65 总周期、9 个计算周期，计算窗口内 `pe_steady_x1000=1000`，但把每个 block 的 64B 部分和写到 L1 时会暂停 PE，命令时间利用率只有 13.8%。长 K 能摊薄任务启动开销，却不能消除逐 block 的 L1 写回开销。因此下一步采用以下流水：

1. Direct Matrix 保持单条长 K 命令和每 32-K 一组的部分和边界。
2. 已用 `COMPLEX_FP32_REDUCE_MAC` 实现多行归约并复用现有 FP32 MAC 算术流水，删除逐 block 命令开销；当前行间设置写回排空屏障以保证累加依赖。
3. Matrix 与 Complex 之间加入两块小型 ping-pong partial buffer；Matrix 处理下一个 block 时 Complex 缩放并累加上一个 block，避免每组都停机写回 L1。
4. 在不改变原生 Q4_0 舍入次序的前提下评估目标行前递或片上累加缓存，减少 `FP32_REDUCE_MAC` 行间读取旧目标的流量。
5. N tile 完成后直接连接 Requantize、RMSNorm、激活或 Argmax，避免写回 DDR 后再次装入。
6. 原生 Q6_K embedding 的 Gather、符号扩展与 scale-MAC 已接通；下一步把其
   FP32 输出接入首层 RMSNorm/投影，并把 LM Head 的 W6A8、scale 归约与分块
   Argmax 接成同一程序。完成前不得把实验性 Q4 权重作为精度基准。

## 7. 精度与性能门禁

每个候选部署包必须记录源 GGUF SHA256、每个 tensor 的源类型、转换方式和量化来源。精度检查至少包括：

- 与原生 GGUF Runtime 使用相同 tokenizer、prompt、采样参数和随机种子；
- 比较校准样本的逐层输出或选定 checkpoint，定位首次超差层；
- 比较验证集困惑度或固定 token 的 logit/top-k 误差；
- 验证 `<|im_end|>`、think/no-think 模板和至少一轮完整对话；
- 单独比较保留 Q6_K 与实验性 Q6_K→Q4_0 的 LM Head 结果。

性能验收使用 100 MHz SoC 周期数，不用主机仿真 wall time 代替。报告需给出 embedding、每层 Norm、QKV/卷积、Attention、O 投影、FFN、LM Head、Argmax、DMA 与 CPU glue 的周期和占比，并至少通过 RTL SoC 仿真输出一个 token。目标为持续解码不低于 2 token/s，即每个 token 不超过 50000000 个 100 MHz 周期。

TVM 的量化 RMSNorm 分区现支持末轴宽度 4096，LFM 的 1024-wide RMSNorm 会生成 4 条归约分片和 4 条输出分片；普通 LayerNorm 仍保持 256 元素上限。完整 LFM frontend 接入后，每 token 的 33 个 RMSNorm 都必须出现在 NPU manifest 中，CPU 端不得保留平方和、开方或逐元素归一化循环。
