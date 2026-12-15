# LFM2.5部署与运行验证记录

## 8. 当前验证状态与性能解释

| 项目 | 已有证据 | 不应据此推出的结论 |
| --- | --- | --- |
| Native GGUF reference | “你好”可生成原生 token，用于对照 tokenizer 和原生数学 | 不是 W4A8、CModel 或 NPU 性能 |
| W4A8 CModel session | “你好”经 position `0..11`、state-init 和反馈回灌完成 | 不是语义质量通过，也不是 RTL SoC 通过 |
| RTL SoC 固定 T17 | harness `FULL_PASS`、91,710 条命令全部退休、raw token `10053`、DDR 未映射访问为零 | 不是现实 ChatML prompt、连续 KV 对话或板级性能 |

历史完整运行记录在
`.work/logs/lfm2_static_qlt1_ordered_raw_token_profile_20260909_full_20260909_151731.log`：
`FULL_PASS cycles=205260062`，其中 decode program 为 `203505679` cycle。该历史日志将
百万周期 progress 行与 bit-level UART 同时写入 stdout，物理文本中的 `SOC_LFM2_STATIC_DECODE_PASS`
被插入字符打断；它是 harness 的 full-pass 与 raw-ID 证据，不能替代上节所列的新 run 的完整
文本标记检查。

当前完整 RTL T17 静态 run 的 token program 为 203,505,679 cycle，按 100 MHz 仅作调度换算为
约 0.491 token/s；与 2 token/s 的 50,000,000 cycle/token 目标仍有明显差距。profile 显示
ordered 图中 DMA、Matrix、Vector 和 Complex 的 active 时间没有任务级重叠，后续优化应优先：

1. 用实际 L1 byte-range 依赖替代全局 ordered 链，让 DMA 预取与 Matrix/Complex 消费重叠；
2. 对权重、scale 与 KV 使用双 buffer，并把 Matrix 紧凑输出直接交给 Complex；
3. 让 Complex 的 ShortConv、Norm、SiLU、Softmax 和 tail reduce 连续流式处理；
4. 保持静态 C runner 的标量边界，避免把模型数据搬运或数值计算回退给 CPU；
5. 用同一 ChatML prompt、同一 position bank 和 raw token 对照 CModel 与 SoC，再评估真实 DDR
   timing 和 100 MHz 实现。

更多量化数据见 [LFM2.5-350M SoC首Token仿真性能分析](<LFM2.5-350M SoC首Token仿真性能分析.md>)
与 [LFM2.5-350M T17 性能证据与2token收敛报告](<LFM2.5-350M_T17性能证据与2token收敛报告.md>)。
