# DMA 引擎

`npu_dma_engine` 连接任务、L1 和外存端口。`control/` 负责命令校验和生命周期，
`datapath/` 保存地址、转换及数据缓冲，`streams/` 负责外存或 AXI-Stream 连续事务。
任务只有在其已接受的读写都退休后才能发布完成，接口请求反压期间必须保持稳定。

## L1 中的整数格式转换

`npu_dma_l1_convert_admission` 选择一维、非重叠、源/目标8字节对齐、元素数为4的
整数倍的 L1 INT16↔INT32 COPY。它校验两个不同字节跨度及完整21-bit地址范围，
允许末地址恰好为2MiB，禁止指针回绕；其他合法任务由原逐元素通路执行。
准入只在任务初始游标进行，不能在已部分完成的任务中切换执行方式。

`npu_dma_l1_convert_pipeline` 使用4×64-bit寄存器FIFO、一个64-bit输出寄存器和
32-bit拼接寄存器；没有大 LUT RAM、浮点运算或新增量化参数。INT16→INT32执行
符号扩展，每读拍产生两写拍；INT32→INT16执行原有有符号饱和，每两读拍组成一写拍。
源/目标端各自维护在途信用，目前遵守descriptor上限并最多使用4项。
静态inline COPY_1D/COPY_ND 对本地INT16↔INT32转换默认展开4项信用，
其他COPY仍为1项；外部descriptor的显式额度不变。CModel采用相同策略，且遵守
其配置上限。此策略不改变128-bit指令编码或模型包，无需重新导出权重。
`ENABLE_L1_CONVERT_PIPELINE=0` 保留相同数值合同的逐元素对照。

出错后不再准备新数据，但已经呈现的请求不能在反压期间消失，已接受事务必须排空。
记录首个失败地址，完成进度按成功应答的目标写字节计数；错误任务不保证目标数据完整。
下一任务无需复位即可恢复。这个流水不改变指令编码、软件地址或截断/饱和规则。

标准验证入口：

```bash
make -C rtl inline-dma-credit-test
make -C rtl/engines dma-engine
make -C rtl/engines dma-l1-convert-admission dma-l1-convert-banked
```

测试的 `DMA_TEST_ARGS` 可选择 `-GENABLE_CONVERT=0` 对照；`dma-engine` 另支持
`-GMEMORY_STALL=1` 检验长时写回反压。性能实验与源码摘要见
[Matrix与Complex吞吐剖析记录](../../../docs/logs/Matrix与Complex吞吐剖析记录.md)。
