# LFM2 最终 Token 尾部硬件化记录

## 目标与边界

本记录覆盖 LFM2.5-350M-QAD-Q4_0 解码 token 的末端三个算子：最终
RMSNorm、绑定的原生 Q6_K `token_embd.weight` 语言模型头、以及 logits
Argmax。输入是最后一个 Transformer 层已经驻留 L1BUF 的 INT8 residual，
输出是 L1BUF 中 4 byte 的 `next_token`。运行期不允许 CPU 扫描 hidden、
重排 A panel、读取 logits 或比较 vocabulary。

实现位于 `compiler/tvm_backend/lfm2_final_token.py`，与主 LFM frontend
分离；它只消费已校准的静态 export plan，因此可以由整 token 调度器作为
最后一个可组合片段调用。

## 数据与命令路径

```text
last FFN residual (INT8, L1)
        │
        ▼
Final RMSNorm ──► contiguous INT8
        │                  │
        │          DMA SPLIT ×4
        │                  ▼
        │           W6A8 compact-A (L1)
        │                  │
        ▼                  ▼
static gamma/qnorm   native Q6_K Direct GEMM + FP32_REDUCE_MAC
                               │
                               ▼
                        raw binary32 logits (L1)
                               │
                         sliced FP32 Argmax
                               ▼
                         next_token (INT32, L1)
```

W6A8 的 `M=1` compact-A 不是普通的 1024-byte 向量：每 4 个 INT8 元素
占一个 8-byte root，故 1024 hidden 实际需要 2048 byte。builder 显式分成
4 条 `DMA_SPLIT(segment_count=64, segment_bytes=4, stride=8)` 完成该布局。
这修正了仅按 `K` byte 计算该空间时可能漏检的重叠风险。

## Scale 闭合

本模型校准中 Final RMSNorm 输出 scale 为 `0.4505495727`，而原生 Q6_K
LM Head 输入 scale 为 `0.0977047905`。如果沿用普通 Final Norm 的 qnorm
参数，语义将与 LM Head 的已折叠 scale record 不一致。

builder 在编译期从 Final Norm 的 gamma、epsilon 和两个已校准 scale 构造
64-byte QNorm record，让 Final RMSNorm 直接量化到 LM Head 输入 scale。该
record 位于 `181572672` byte（weight window 10，window offset
`13800512`），是 Final Norm 常量后到 Q6_K tensor 前的对齐空洞，不移动
任何原生权重。命令 metadata 中的 `static_weight_patches` 保存内容和
SHA-256；导出阶段用 `apply_final_token_static_weight_patches()` 写入权重
镜像。此动作仅在模型编译/打包时发生，目标 CPU 不参与数值计算。

## 实测构造结果

对真实 LFM2 GGUF 与既有 calibration 组装的结果如下：

| 类别 | 命令数 | 说明 |
| --- | ---: | --- |
| Final RMSNorm | 10 | 2 DMA + 4 reduce + 4 output slice |
| Compact-A 打包 | 4 | 纯 DMA，不经过 CPU |
| Q6_K LM Head | 20,486 | 8,192 DMA、4,096 Direct GEMM、8,192 FP32 reduce、窗口切换 |
| FP32 Argmax | 256 | 255 partial + 1 final，覆盖 65,536 vocabulary |
| 全尾部 | 20,758 | 332,128 byte cmd128，结束时恢复 weight window 0 |

L1 关键分配为 residual `0x60000`、Norm output `0x60900`、compact-A
`0x61000`、Q6 scratch `0x62000..0x68000`、262,144-byte logits
`0x68000..0xa8000`、next token `0xa8000`。builder 在生成前检查所有范围，
包括 `2*K` compact-A 的真实大小。

## 验证

`compiler/tests/test_lfm2_final_token.py` 包含两级验证：

1. 256 hidden、16 vocabulary 的原生 Q6_K 合成权重在 CModel 中执行完整
   `RMSNorm → DMA SPLIT → Direct GEMM → FP32_REDUCE_MAC → FP32 Argmax`，
   输出 token `15`，并验证 scale patch 已装入。
2. 真实 LFM2 GGUF 组装并通过 cmd128 编码检查：4,096 个 `b_q6` Matrix
   命令、256 个 raw-binary32 Argmax slice、4 个 compact-A DMA，且 metadata
   明确为 `runtime_cpu_bytes_per_token=4`（只读取最终 token ID）、
   `runtime_cpu_large_tensor_bytes_per_token=0`、
   `runtime_cpu_vector_math=false`。

该验证证明末端硬件程序和地址/量化格式可执行；它不把 toy CModel 结果误称为
真实完整模型 token。真实第一 token 仍需在全层调度器把最后 residual 接到本
片段后进行完整 SoC 验证。

## 整合接口

整 token emitter 应按以下顺序调用：

1. 生成外部权重镜像；
2. 调用 `build_final_token_kernel_document(plan, final_residual_l1_addr=...)`；
3. 在编译机上调用 `apply_final_token_static_weight_patches(document, image)`；
4. 将该 document 的 operations 追加到最后一层 FFN residual producer 后；
5. Sequencer 完成后通过受控 L1 主机窗口从 `metadata.next_token_l1_addr` 读出唯一的
   4-byte token ID，随即交给已生成的 UART token-stream 程序逐字节输出。

前四步均为编译或 NPU 命令拼接。运行期 CPU 只允许读取最终 token ID 和执行
tokenizer 表查找/串口写入，不得读取 logits 或搬运 activation。
