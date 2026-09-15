# DMA 参数预加载合并实验记录

日期：2026-09-16

## 动机

Qwen2.5 static-full 图中，每个 decoder layer 的
`post_attention_norm.constants` 与 `ffn.parameters` 都是独立的 `COPY_1D`。在当前
1 MiB L1 布局中，前者为 1920 B，后者为 640 B；两者在 DDR 和 L1 中均连续，且两个
操作都没有依赖边或 `ordered` 标志。保持两个操作会额外消耗一次 DMA 任务完成和一次
调度器入队/出队。

## 改动

`qwen25_static_full_token.py` 新增受约束的
`_merge_adjacent_parameter_dmas()` pass。它只匹配同一层、固定名称和相邻位置的这对
参数搬运，并同时检查：

* 两个操作都是 `dma/COPY_1D`，没有依赖和有序标志；
* 源和目标 tensor 的空间分别一致；
* DDR 地址和 L1 地址都严格连续；
* 两段的源/目标字节数相等。

通过检查后，第一条搬运的 region 和 `shape/count` 扩展为 2560 B，第二条操作删除，
第二个参数 tensor 的 L1 地址保持不变，因此消费者仍读到原地址。任意不满足条件的
图都会保留原始两条 DMA，不使用猜测性的合并。

## 验证

单元测试：

```text
compiler/tests/test_qwen25_dma_parameter_merge.py
compiler/tests/test_qwen25_static_full_token.py
21 passed
```

使用现有 ring4 结构包
`.work/qwen2_5_0_5b_int4/qwen25_static_full_ring4_candidate_20260916/full-token.structure.npuasm.json`
执行同一 pass，24 层全部匹配：

| 项目 | 合并前 | 合并后 | 变化 |
| --- | ---: | ---: | ---: |
| 操作数 | 73,483 | 73,459 | -24 |
| 参数搬运字节数 | 不变 | 不变 | 0 |
| 每层合并搬运 | 2 × (1920/640 B) | 1 × 2560 B | 任务数 -1 |

合并后的 73,459 条操作再次通过 `npu_assembler.compile_document()`。这是地址和数据
内容保持不变的结构性验证；当前 ring4 SoC 候选仍有独立的数值包 ABI 不匹配，不能把
该候选的 SoC 失败归因于本 pass。

## 预期收益与边界

24 个参数 DMA 完成/调度事件被消除，理论上减少相同数量的控制开销，并为每层参数
预取留下更完整的 DMA burst。由于这部分只占当前 73,483 条操作的一小部分，预计总
周期收益低于 0.1%；它不能单独解决 MIF inter-request idle 或 32K KV 带宽上限。后续
仍需在 ABI 一致的 SoC 数值包上以 `mif_inter_request_idle`、DDR 请求数和完整 token
周期复测，若无实测收益则不再扩大合并范围。
