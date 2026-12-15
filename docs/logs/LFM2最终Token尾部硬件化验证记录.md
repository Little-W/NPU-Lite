# LFM2 最终 Token 尾部硬件化验证记录

本文件保存[设计说明](../LFM2最终Token尾部硬件化设计.md)的具体构造数据与验证覆盖；这些数字仅对应记录所述 LFM2.5-350M-QAD-Q4_0 calibration 和编译器版本。

## 命令构造

对真实 LFM2 GGUF 与既有 calibration plan 组装的命令数量如下：

| 类别 | 命令数 | 构成 |
| --- | ---: | --- |
| Final RMSNorm | 10 | 2 DMA、4 reduce、4 output slice |
| Compact-A 打包 | 4 | DMA 分段搬排 |
| Q6_K LM Head | 20,486 | 8,192 DMA、4,096 Direct GEMM、8,192 FP32 reduce 及窗口切换 |
| FP32 Argmax | 256 | 255 partial、1 final，覆盖 65,536 vocabulary |
| 全尾部程序 | 20,758 | 332,128 byte cmd128，结束时恢复 weight window 0 |

L1 地址分配为 residual `0x60000`、Norm output `0x60900`、compact-A `0x61000`、Q6 scratch `0x62000..0x68000`、262,144-byte logits `0x68000..0xa8000`、next token `0xa8000`。builder 在生成前按 compact-A 的 $2K$ 字节实际容量检查所有范围，避免按 $K$ 字节估算造成重叠。

Final RMSNorm 输出尺度为 `0.4505495727`，原生 Q6_K LM Head 输入尺度为 `0.0977047905`。builder 从 Final Norm 的 gamma、epsilon 和两侧校准尺度生成 64-byte QNorm record。该 record 位于权重镜像偏移 `181572672` byte（weight window 10，window offset `13800512`），落在 Final Norm 常量与 Q6_K tensor 间的对齐空洞中，不移动原生权重。命令 metadata 中的 `static_weight_patches` 保存 patch 内容及 SHA-256，导出阶段由 `apply_final_token_static_weight_patches()` 写入镜像。

## 验证结果

`compiler/tests/test_lfm2_final_token.py` 的两类用例覆盖：

1. 256 hidden、16 vocabulary 的合成 Q6_K 权重在 CModel 中执行完整 `RMSNorm → DMA SPLIT → Direct GEMM → FP32_REDUCE_MAC → FP32 Argmax`，输出 token `15`，并检查静态尺度 patch 已装入。
2. 真实 LFM2 GGUF 组装与 cmd128 编码检查，确认生成 4,096 个 `b_q6` Matrix 命令、256 个 raw-binary32 Argmax slice 和 4 个 compact-A DMA。导出信息为 `runtime_cpu_bytes_per_token=4`、`runtime_cpu_large_tensor_bytes_per_token=0`、`runtime_cpu_vector_math=false`。

这些结果证明末端命令生成、地址/量化格式构造和合成权重 CModel 路径可执行；它们不等于真实完整模型首 token 已在 SoC 上通过。完整 SoC 验证仍须将最后 residual 接入整 token 调度器，并与高精度参考比较实际生成 token。
