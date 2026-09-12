# DMA 以太网 AXI-Stream 接收设计

`DMA_STREAM_RX`（命令字段 `48`，扩展 opcode `0x2a`）把 Vivado 以太网 IP 的 RX
AXI4-Stream 写入已有 DMA MIF AXI master 所访问的全局内存。它是 RX-only 数据入口，
不改变 CPU/NPU 控制 AXI，也不新增第二个 DDR master。

命令的 80-bit inline payload 为：`[79:52]` 全局目标 AREF、`[51:32]` 字节数
（1 至 1 MiB）、`[31:0]` 必须为零；header dtype 必须为 INT8。目标地址必须 8-byte
对齐。DMA 对每一拍生成一次 64-bit、单拍 MIF 写，`WSTRB=TKEEP`；只有写响应成功后才
接受下一拍 AXIS 数据。因此以太网数据与 DDR 之间没有组合路径。

`TKEEP` 必须是非零的低位连续掩码，`TLAST` 必须恰好落在命令指定的最后一个字节。
早到/迟到的 `TLAST`、稀疏 `TKEEP` 或超出字节数都会完成为 `BAD_DESC`；MIF 返回错误
会映射为既有总线错误状态。

SoC 顶层暴露 `eth_rx_axis_*` 64-bit AXI-Stream 端口。Vivado IP 创建脚本位于
`soc/vivado/add_ethernet_rx_ip.tcl`，创建 `tri_mode_ethernet_mac`、8-bit 到 64-bit
`axis_dwidth_converter` 和 1024-word 异步 `axis_data_fifo`。板级连接顺序是 MAC RX →
width converter → async FIFO → `eth_rx_axis_*`，FIFO 的 M clock/reset 必须接 SoC 的
`clk_i/reset_n_i`，避免 MAC RX 时钟域被 DMA 直接采样。MAC 的 PHY 类型、引脚约束以及 MAC
侧时钟/复位必须由具体板卡工程决定，因此不在通用 SoC RTL 中臆定。
