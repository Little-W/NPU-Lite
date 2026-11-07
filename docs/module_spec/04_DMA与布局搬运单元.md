# DMA 与布局搬运单元设计

## 1. 功能与层级

DMA 负责 DDR/L1 间搬运、L1 本地复制、布局整理及必要的数据格式转换，CPU 不承担
大规模张量复制。顶层为 `npu_dma_dispatch`，在原生宽 burst copy 与通用兼容引擎之间
选择；通用引擎内部再使用本地 copy、转置、分段和转换流水。

一个任务只有一个活动控制上下文。读写能够同时在途，是任务内部的流水并行，不等于
可以同时提交两个相反方向的 COPY 占据两套 DMA 引擎。

## 2. 两条路径为什么都要保留

| 路径 | 适合的访问 | 设计收益 | 代价 |
| --- | --- | --- | --- |
| 原生 `npu_dma_burst_copy` | 对齐、连续、无转换的 COPY | 数据拍与 AXI 宽度相同，可多 burst 在途 | 需要独立的地址、返回、数据和写确认队列 |
| 通用 DMA | 非连续步长、索引、转换及其他布局指令 | 保留通用性，非法任务有明确错误处理 | 逐元素或窄访问可能远低于 Master 峰值 |
| L1 本地流 | copy、分段、转置、部分转换 | 避免 DDR 往返，独立读写口允许重叠 | 受 L1 bank 竞争与布局影响 |

不把所有情况塞入一套宽组合选择器，可以减少高速路径上的复杂度；也不能为了让选择条件
简单而把不适合的 descriptor 当作合法原生任务。未被快速选择的记录交给通用检查，
“不适合快速路径”与“非法指令”是两个不同结论。

## 3. 原生路径的选择过程

`npu_dma_wide_decode` 检查 COPY_1D 或内维连续的 COPY_ND、相同 INT8/INT16/INT32
类型、无数据转换、首地址及行 stride 的物理拍对齐，并核对 shape、区域容量和重叠。
当前快速选择的行数限定只限制这条路径，不代表所有 DMA 指令都具有相同张量上限。

选择器先登记乘数，再分级计算跨度、端地址及范围。上游在接受任务前保持 descriptor，
不复制整份 2048-bit 记录以换取检查流水。这样避免把上游字段展开、乘法、端地址比较
和 dispatch ready 串在一拍，代价是任务启动前增加固定准备周期。

packed INT4 张量以 INT8 原始 byte 视图搬运，DMA 不发明半字节物理地址。末行填充与
W4 权重排列由模型编译阶段确定。

## 4. 读、数据、写三段怎样重叠

原生通路的数据宽度参数为 64/128/256 bit，SoC 为 256 bit。每个 burst 同时受配置上限、
剩余行长、在途信用和 4 KiB 段限制。

1. 地址游标生成下一段 AR，地址与长度共同进入两项 FIFO。
2. 接受地址记录时占用在途信用并保存同一长度标签。
3. MIF/AXI 接受 AR 后返回连续 R，数据进入有界 FIFO。
4. 目的为 L1 时宽拍展开成 bank lane；目的为 DDR 时 AW/W 独立推进。
5. W 可以与后续 R 重叠，但完成计数还须等待相应 B。
6. 行尾更新源/目的 stride，全部行、返回数据和写确认排空后才 DONE。

只登记 ready 而不保存地址记录是错误的：上游游标可能前进，使反压中的 AR 变成下一段。
只接收 R 而不计目的确认也不够，FIFO 中有数据不表示目的已经更新。

## 5. L1 宽拍与 byte 尾部

| 项目 | 64 bit | 128 bit | 256 bit |
| --- | ---: | ---: | ---: |
| 每拍 byte | 8 | 16 | 32 |
| L1 64-bit lane | 1 | 2 | 4 |
| WSTRB 位数 | 8 | 16 | 32 |
| 200 MHz 原始单方向带宽 | 1.6 GB/s | 3.2 GB/s | 6.4 GB/s |

每个 lane 使用有序请求/返回组织，整份数据的完成由全部有效 lane 确认。写 strobe 保留
尾部相邻 byte；读请求的完整物理尾拍仍要满足授权范围，不因为只使用部分 byte 就越界。
如果宽 R 最终又被压成一个 64-bit/拍的 L1 写口，256-bit 外端并不能提供四倍持续速度。

## 6. 本地复制、布局与 Ethernet 旁带

L1→L1 copy 使用源读和独立写接口，标准 FIFO 保存数据及目的地址。PACK/SPLIT 等规则
分段使用行长与 stride 游标，转置用小 tile 暂存，将规律的读写恢复为 bank 可服务的访问。
这避免先写回 DDR 再载入，但会占用与计算共享的 bank。

复杂 GATHER/SCATTER 的索引读取与地址生成不能简单按复制 byte 数估算；不规则访问可能
退回通用控制。转换路径还需按数值规则处理符号、舍入和饱和，不可以错误的 byte copy
替代合法类型转换。

Ethernet 旁带把 TKEEP/TLAST 和目的地址交给共享 DMA 写路径，入口控制与模型任务互斥
选择。旁带 done 接口与 LSC 保持型软件中断不是同一个信号，不能把旁带脉冲直接送 PLIC。

## 7. 错误与停止

非法形状、越界或危险区域重叠在访问前拒绝。运行中错误保存首个地址，停止新增请求，
继续消费已接受的 R、L1 返回和 B。progress 只统计已经成功提交的结果，不统计仅发出的
请求或 FIFO 接受数。复位不能回滚已经提交的部分目的数据。

宽写还须参与 Matrix/Vector 缓存失效和 Complex 写风险检查。只观察低 64 bit 的地址
会漏掉宽拍高 lane，对不同引擎造成旧数据命中，因此失效范围必须覆盖全部有效 byte。

## 8. 是否仍有瓶颈，怎样量测

原生连续任务可接近总线拍速率；大量小任务仍会暴露选择、启动、首拍和完成排空成本。
行短、尾拍多、burst 短、在途不足或 bank 写确认慢都可能让 DMA busy 很高而 payload 很低。

分别统计 AR 空窗、首 R 等待、R 间隙、R 反压、AW/W/B 等待及 L1 停顿。再按整个 token
统计有效 byte；不能只截取一段连续 R 就声称 DDR 利用率为 90%。
相同数据的重复读取应由地址区间和任务用途核对，不能仅凭带宽已满推断重复次数。

优先改进连续布局、常量重排、A/profile 驻留与下一块预取。增加 FIFO/在途项前，应证明
主要等待确为往返延迟，并确认返回容量、ID 和目的写口均能配合。

## 9. 源码及核验位置

- [dispatch](../../rtl/engines/dma/npu_dma_dispatch.sv)、[宽选择器](../../rtl/engines/dma/descriptor/npu_dma_wide_decode.sv)。
- [burst copy](../../rtl/engines/dma/streams/npu_dma_burst_copy.sv)、[通用引擎](../../rtl/engines/dma/npu_dma_engine.sv)。
- [L1 复制](../../rtl/engines/dma/datapath/npu_dma_l1_copy_pipeline.sv)、[转置](../../rtl/engines/dma/datapath/npu_dma_l1_transpose_pipeline.sv)。
- [dispatch 测试](../../rtl/engines/tb/tb_npu_dma_dispatch.sv)、[选择器独立参考](../../rtl/engines/tb/reference/npu_dma_wide_decode_reference.sv)。

需检查多宽度、跨 4 KiB、奇数尾长、读写同时在途、长反压、错误排空及目的邻接 byte 不变。
