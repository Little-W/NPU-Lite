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
`clk_i/reset_n_i`（板级工程中为 125 MHz SoC 时钟），避免 MAC RX 时钟域被 DMA 直接采样。MAC 的 PHY 类型、引脚约束以及 MAC
侧时钟/复位必须由具体板卡工程决定，因此不在通用 SoC RTL 中臆定。

## 板卡例程适配（xc7k325tffg900-2）

`README_ETH_DDR.zip` 的板级信息已核对并保存为 Vivado 约束模板。目标器件是
`xc7k325tffg900-2`，板上 DDR3 为 64-bit 数据、8 个 DQS/DM、15-bit 行地址和 3-bit
bank 地址；MIG 参考时钟为 200 MHz 差分输入 `sys_clk_p/n`（AG10/AH10）。GMII RX 时钟
`e_rxc` 在 C25，`e_rxdv` 在 F25，`e_rxer` 在 F26，RX 数据 `e_rxd[7:0]` 依次为
`D24,B24,B23,A23,D23,E24,E23,F23`；TX 及 PHY 复位引脚也按例程保留。完整引脚列表在
`soc/vivado/xc7k325t_eth_ddr_pins.xdc`，不会把例程生成的 MIG 仿真 RTL 复制进默认 SoC
filelist。

MIG 应在 Vivado 中按例程的 `4Gb/x16` 器件、`BANK_WIDTH=3`、`ROW_WIDTH=15`、
`COL_WIDTH=10`、`DQ_WIDTH=64`、`nCK_PER_CLK=4` 配置。MIG 的 512-bit native UI 由
`soc/rtl/integration/npu_rv64_soc_top.sv` 导出的 AXI4-Full DDR 端口承接；AXI 地址仍是
SoC 的物理地址，`DDR_BASE_ADDR`/`DDR_SIZE_BYTES` 参数必须和 MIG 地址窗口及
`M_AXI_ADDR_BASE/LIMIT` 一致。板级 shell 将 512 MiB DDR 窗口放在
`0x0000_0080_0000_0000`（2^39），因为当前 NPU AXI master 的物理地址端口为 40 bit；烧板前
仍应由板级地址图确认该窗口未与其他主机地址区重叠。

板级 shell 使用 Vivado `npu_clk_wiz_125` 将 MIG 的 200 MHz `ui_clk` 转换为 125 MHz
SoC/GMII 主时钟；SoC 的 DDR AXI 通道通过 `npu_ddr_axi_clock_conv` 跨回 MIG 的 200 MHz
native UI 域。以太网 RX 的异步 FIFO M 端和 SoC 控制/计算逻辑均在 125 MHz 域。

Vivado 工程脚本为 `soc/vivado/create_xc7k325t_eth_ddr_project.tcl`。它只负责创建
`xc7k325tffg900-2` 工程、生成 125 MHz Clock Wizard、AXI clock converter、GMII MAC/AXIS
CDC IP、实例化 MIG 7 Series IP 并加入约束，
不会绕过综合门禁直接执行 synthesis/implementation。无参数运行时，脚本会从 Vivado 2024.2
自带的 K7/MIG 4:1 模板生成板级 `.prj`，替换为本板 DDR3 引脚和 Native UI 配置；如果使用
其他 Vivado 安装或其他内存颗粒，也可先在 Vivado MIG 向导中导出 XML/PRJ，再作为唯一参数执行：

```bash
vivado -mode batch \
  -source soc/vivado/create_xc7k325t_eth_ddr_project.tcl \
  -tclargs /absolute/path/to/mig_7series_0.xml
```

这样既使用 Vivado 的正式 MIG IP，又不会把例程中的仿真/内联 MIG RTL 混入通用 filelist。
无参数脚本生成的是完整 MIG 工程；只有在 Vivado 安装不含 K7 模板时才会退化为写入
`MIG_CONFIGURATION_REQUIRED.txt` 的占位工程，该模式禁止综合。生成完整工程后应先执行
项目规定的 125 MHz 时序与面积综合检查，只有 WNS/面积门禁通过才
进入 implementation。

## UDP 传输协议与上位机

Vivado Ethernet MAC、UDP 解包器和 AXIS FIFO 把每个 UDP datagram 变成一个 64-bit AXIS
payload。`rtl/engines/dma/streams/npu_eth_dma_axis_frontend.sv` 消费 16-byte 小端 header：

```text
offset  size  value
0       4     ASCII "NPU1"
4       1     version = 1
5       1     flags = 0
6       2     header_len = 16
8       6     destination AREF (48-bit, little endian)
14      2     payload byte count (1..65535, little endian)
16      N     payload bytes
```

有效 header 会在第二拍产生一次 `external_axis_dma_start`，随后 payload 直接进入原有
响应背压 DMA；目标地址要求 8-byte 对齐，`TKEEP` 和 `TLAST` 仍由 DMA 做最终检查。DMA
忙时不会接收下一帧 header，因此不会覆盖正在写入的目标区。错误状态从 DMA sideband
保留给板级状态寄存器/调试逻辑，未伪装成 CPU scheduler 完成事件。

最小上位机是 `tools/eth_ddr_send.py`（仅依赖 Python 标准库）：

```bash
python3 tools/eth_ddr_send.py weights.bin \
  --fpga-ip 192.168.0.2 --port 8080 \
  --dst-aref 0x8000000000 --chunk-size 1400 --repeat 2
```

工具按文件偏移递增 AREF、把每个片段限制在一个 UDP datagram 内，并支持 `--dry-run` 检查
header/地址；UDP 本身没有确认通道，`--repeat` 只是对同一地址的幂等重写，烧板验证仍应
读取 DDR 或使用板端校验器确认完整性。默认 IP/端口沿用例程的 `192.168.0.2:8080`，PC
应配置在同一网段。
