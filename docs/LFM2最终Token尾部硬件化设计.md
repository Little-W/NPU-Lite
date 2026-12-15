# LFM2 最终 Token 尾部硬件化设计

## 1. 设计范围

解码末端由最终 RMSNorm、绑定的原生 Q6_K `token_embd.weight` 语言模型头和 logits Argmax 组成。输入是最后一个 Transformer 层产生并驻留在 L1BUF 的 INT8 residual；输出是 L1BUF 中的 4-byte `next_token`。运行时 CPU 不读取 hidden/logits、不重排 A panel，也不扫描词表，只在得到 token ID 后执行 tokenizer 查表和 UART 输出。

实现入口为 `compiler/tvm_backend/lfm2_final_token.py`。该模块消费编译期生成的 export plan，作为整 token 调度程序的末端片段；模型权重、量化参数和命令都在导出阶段确定。

## 2. 数据与指令流程

```text
last FFN residual (INT8, L1)
        │
        ▼
Final RMSNorm ──► contiguous INT8
        │                  │
        │             DMA SPLIT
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

W6A8 的 `M=1` compact-A 使用 Direct GEMM 的四路交错根布局，不是普通的连续 `K` 字节向量。每 4 个 INT8 元素需要一个 8-byte root，因此 hidden 长度为 $K$ 时，compact-A 的容量按 $2K$ 字节分配，并以 `segment_bytes=4`、`stride=8` 的 DMA 分段写入。编译器必须按实际布局验证容量和地址不重叠，不能仅以输入张量的 $K$ 字节估算。

## 3. 归一化尺度衔接

最终 RMSNorm 的量化输出尺度必须与 Q6_K LM Head 的 A 输入尺度一致。导出器依据最终 RMSNorm 的 $gamma$、$epsilon$、输出量化尺度和 LM Head 输入尺度生成 QNorm 参数记录，并将其放入权重镜像中预留的静态空间。该过程只在模型编译与打包时执行；运行时不改写参数记录，也不让 CPU 计算张量数值。

若最终 Norm 产生的尺度与 LM Head 已折叠的尺度记录不一致，输出会出现额外的全局比例误差。因此导出检查应核对两侧尺度、QNorm 参数及权重镜像中的记录内容，并保持同一舍入与饱和规则。

## 4. 编译器整合

整 token emitter 按以下顺序组成末端程序：

1. 生成外部权重镜像与静态 QNorm 参数；
2. 调用 `build_final_token_kernel_document(plan, final_residual_l1_addr=...)` 生成命令文档；
3. 将末端操作接在最后一层 FFN residual producer 之后；
4. 由 NPU 完成 RMSNorm、compact-A 搬排、Q6_K GEMM、logits 归约和 Argmax；
5. CPU 只读取 `next_token_l1_addr` 指向的 4-byte token ID，交给生成的 tokenizer/UART 输出程序。

编译器需检查所有 L1 临时区、权重静态区和输出地址之间没有覆盖；DMA 尾段按有效字节数处理；Argmax 分片覆盖完整词表且只在最终合并后发布 token。

## 5. 验证范围

命令数量、具体权重窗口地址、真实 GGUF 组装结果和 CModel 合成权重用例属于实施证据，统一记录在[尾部硬件化验证记录](logs/LFM2最终Token尾部硬件化验证记录.md)。该验证不能替代把真实模型最后 residual 接入整 token 调度器后的 SoC 完整首 token 测试。
