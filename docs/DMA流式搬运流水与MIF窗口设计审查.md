# DMA 流式搬运流水与 MIF 窗口设计审查

**日期：** 2026-09-09
**范围：** DDR→L1BUF 快速 DMA、MIF、L1BUF 普通客户端接口及编译器 L1 排布。本文是设计审查和后续实施门禁，不包含 RTL、编译器或 SoC 的实现修改。

## 1. 结论与证据边界

T17 参考 CModel profile 的主要 DMA 分类为：stream `46,363,780` cycle、L1 destination `33,264,755` cycle、element `28,082,747` cycle，目标为 `50,000,000` cycle/token。它们是 CModel 的 descriptor/reference-estimator 分类，**不是 RTL 波形、DDR 控制器计数器或 SoC 实测周期**。

当前对齐的 DDR→L1 快路径已经具有单 burst 内的 beat 流水：一个 R beat 可在同一拍进入 DMA stream FIFO，同时 FIFO 中前一个 beat 可发往 L1 请求端。因此不能把上述三个 CModel 项理解为 RTL 中严格串行的三个硬件阶段，更不能直接相加或直接相减得到 SoC 性能。

当前真正明确存在的结构限制如下：

- NPU MIF、MIF arbiter、SoC NPU AXI 边界和当前 DDR 仿真目标均按单个 read transaction 工作；DMA descriptor 的 `max_outstanding` 目前只做合法范围检查，并没有形成读窗口。
- DMA controller 在一个 fast burst 的所有 R beat 已接收、FIFO 已清空、**全部 L1 写完成响应**返回前，停留在 `ST_STREAM_WAIT`；之后还要经过 `ST_PREP`、`ST_FAST_LIMITS`、`ST_FAST_SELECT` 才能再次进入 `ST_READ_REQ`。
- 当前 DMA/计算 task 级重叠的 CModel 计数仅为 `1,074,969 / 108,155,644 = 0.994%`。这说明编译器尚未把多数高流量阶段组织成生产者/消费者重叠，但它不等于 RTL 中 R-channel 的利用率。

后续实施应先完成本文件第 7 节的 RTL telemetry 和局部联调，再以第 8 节门禁决定是否进入真双 outstanding 改造。

## 2. 当前硬件数据流与已实现重叠

```text
DDR AXI R
  │
  ▼
npu_axi_mif_master: 2-entry R response queue
  │  mif_rsp_valid / mif_rsp_ready
  ▼
npu_mif_arbiter: one active owner per burst
  │
  ▼
npu_dma_system_to_l1_stream: 2-entry payload FIFO
  │  l1_req_valid / l1_req_ready
  ▼
npu_l1buf DMA ordinary client: 2 request slots, bank arbitration
  │
  ▼
L1 bank 1R1W write port ──► registered L1 completion response
```

| 边界 | 当前具体实现 | 是否可稳态每拍推进 | 结论 |
| --- | --- | --- | --- |
| AXI R→MIF | [`npu_axi_mif_master.sv`](../rtl/memory/npu_axi_mif_master.sv) 的 `read_rsp_count_q` 为两项；`m_axi_rready_o` 在队列可接收或同拍 `read_rsp_pop` 时置位 | 可以，条件是下游持续弹出 | AXI 输入先进入寄存器队列，避免 AXI R 输入直接穿过 L1 仲裁和 DMA cursor 组合路径。 |
| MIF→DMA stream | [`npu_dma_system_to_l1_stream.sv`](../rtl/engines/dma/streams/npu_dma_system_to_l1_stream.sv) 的 `mif_rsp_ready_o = active_q && ((fifo_count_q < 2) || l1_req_fire)` | 可以 | FIFO 满时自动向 R-channel 回压；同时 push/pop 的数据移位逻辑保持顺序。 |
| stream FIFO→L1 request | `l1_req_valid_o = active_q && fifo_count_q != 0`，`l1_req_fire` 与 R push 可同拍发生 | 可以，条件是 `l1_req_ready_i` 连续有效 | 每拍可接受一个 64-bit 写请求；L1 实际 bank commit 在请求队列之后。 |
| L1 request→L1 写完成响应 | `write_issued_q` 与 `write_completed_q` 独立；后续 L1 write 不等待前一项 completion | 可以有多个在途 L1 写 | completion 只用于错误/尾部完成，不是每个 beat 的写发射条件。 |
| 当前 burst→下一 burst | controller 的 `ST_STREAM_WAIT` 等 `stream_done_i`；stream 的 `transfer_finished` 还要求全部 L1 completion | 不可以 | 这是当前固定的 inter-burst 串行依赖。 |
| DMA fast path→element datapath | fast 条件为 system source/L1 destination；cursor 在 `ST_STREAM_WAIT` 的 `stream_complete_i` 时整体前进 | 不适用 | 对齐 DDR→L1 fast copy 不逐元素走 `dp_read_capture_o`/`ST_CONVERT`。CModel 的 element 项不能被误认成 fast-path 中另一个逐 beat 硬件流水级。 |

`npu_dma_engine` 在 stream 活跃时将 L1 request、L1 response-ready 和 MIF response-ready 复用给 stream；见 [`npu_dma_engine.sv`](../rtl/engines/dma/npu_dma_engine.sv) 中 `stream_active` 的 mux。这个 mux 也是目前只有一个 stream context 的直接原因。

### 2.1 单 outstanding 的确定事实

- `npu_axi_mif_master` 仅当 `state_q == MIF_IDLE` 时给 `req_ready_o`；读地址握手后进入 `MIF_READ_DATA`，直到末 R beat 交给上游后才回到 idle。
- `npu_mif_arbiter` 只有一组 `active_q`、`owner_q` 和 `responses_remaining_q`。DMA 与 program sequencer 不能并发占用一笔读 burst。
- `npu_dma_controller` 从 `ST_READ_REQ` 进入 `ST_STREAM_WAIT` 后不再提交下一读请求，直到 `stream_done_i`。
- SoC 的 [`npu_axi_master_boundary.sv`](../soc/rtl/alkaid/fabric/npu_axi_master_boundary.sv) 保存单个 `read_id_q`，外部 `ARID` 固定为 0；[`axi_interconnect.sv`](../soc/rtl/alkaid/fabric/axi_interconnect.sv) 用 `m2_ddr_r_active_q` 限制 NPU M2 的单笔 DDR read；[`ddr_sim_axi_controller.sv`](../soc/rtl/alkaid/memory/ddr_sim_axi_controller.sv) 也只接受一笔读 burst。
- `max_outstanding` 在 [`npu_dma_controller.sv`](../rtl/engines/dma/control/npu_dma_controller.sv) 中现仅校验范围 `1..16`，没有 credit counter、AR queue 或 response context。因此不能通过修改 descriptor 值获得并发读。

## 3. L1BUF、buffer credit 与 bank 冲突

L1BUF 的地址映射为：

```text
bank = (byte_address >> 3) % 16
row  = (byte_address >> 3) / 16
```

每个普通 client 有两项 request slot 和三项 response credit；这是 [`npu_l1buf.sv`](../rtl/memory/npu_l1buf.sv) 中为保持一拍一发射而设置的寄存化边界。DMA 数据可暂存的名义容量为：

| 位置 | payload beat 容量 | 说明 |
| --- | ---: | --- |
| MIF R response queue | 2 | AXI R 已接收但尚未交给 DMA stream。 |
| DMA stream FIFO | 2 | 当前 `fifo_data0_q/fifo_data1_q`。 |
| L1 DMA client request queue | 2 | 已被 DMA 接收、尚未获得 L1 bank 发射。 |
| **合计** | **约 6 beat / 48 byte** | L1 response credit 不再保存待写 payload，不能重复计为数据 FIFO 容量。 |

这 6 beat 只能吸收短暂的 L1 仲裁气泡。若 L1 长期服务率小于外部 R 的平均到达率，任何有限 FIFO 最终都会让 `mif_rsp_ready_o` 降低；增大 FIFO 不能修复持续带宽不足。

L1 bank 为伪双端口 1R1W：同 bank、**不同 row** 的普通读和写可以同拍；同 row 时 `normal_alias_conflict` 轮转抑制一侧。Direct panel 读取时，A/C phase 使用全部 16 个 read bank，B phase 对 packed INT4/INT8/INT16 分别使用 16/8/4 个 bank。对 DMA→L1 的关键含义是：

- Matrix panel 正在读而 DMA 正在向相同 bank 的**不同 row**写时，可使用读口和写口并行；这正是 ping-pong L1 工作区可有效重叠的情形。
- DMA 写入 panel 当前读取的相同行会被阻塞；面板写阶段也会保留相应写 bank。
- 因为 Direct A/C phase 本身覆盖所有 bank，单纯改变 base 的 `bank_phase` 不能让 DMA 完全避开 Direct；并行的必要条件是 row range 不重叠和 event lifetime 正确，而不是仅宣称 A/B 位于不同 bank。

现有 [`l1_bank_allocator.py`](../compiler/traditional/l1_bank_allocator.py) 的 `bank_phase=(addr//8)%16` 只是启发式。它明确跳过 `DIRECT_GEMM`，且不能证明运行时 offset、row 或 lifetime 无冲突。静态 LFM 双 workspace 的“bank”名称也应理解为逻辑 ping-pong 工作区；若 base 均为 128-byte 对齐，它们可能具有相同物理 bank phase。

## 4. T17 周期预算的正确用法

T17 共有 `N=515,290` 个 stream transaction、`Q=32,966,240` 个 64-bit data beat。若只把外部读取量放进 `50,000,000` cycle/token 预算：

```text
每 transaction 总预算        = 50,000,000 / N = 97.033 cycle
平均 raw beat                = Q / N          = 63.976 beat
允许的非 raw-beat 平均开销    = 33.057 cycle/transaction
CModel stream 参考固定开销    = (46,363,780-Q)/N = 26 cycle/transaction
相对 stream 项的余量          = 3,636,220 cycle = 7.057 cycle/transaction
原始读带宽绝对下限            = 263,733,504/50,000,000
                              = 5.274670 byte/cycle = 527.467 MB/s @100 MHz
```

对单 burst 给出可测而不是虚构常数的分解。令 `A_i` 为 AR 受理等待，`F_i` 为 `ar_fire→first_r_fire`，`B_i` 为 beat 数，`G_i` 为相邻 R gap，`P_i` 为 R backpressure，`D_i` 为 `last_r_fire→最后 L1 completion`，`H_i` 为 controller 从完成到下一 AR 的控制空洞，则当前结构的条件上界为：

```text
T_i = A_i + F_i + B_i + G_i + P_i + D_i + H_i
```

这里的等式只在各项按互斥周期计数时成立；任一 AXI/L1 ready 可以无限期低，因此 RTL 不存在不附加环境假设的固定数值上界。在受控的无阻塞 testbench 中，`G_i=P_i=0`，快路径可达到：

```text
T_i = F_i + B_i + O(L1 pipeline tail + controller transition)
```

这说明一个 64 beat burst 的 R→FIFO→L1 write 可以一拍一 beat；它不说明真实 DDR 一拍一 beat。本文初版审查曾以 `DDR_T_CCD=2` 和关闭 LFM static DDR timing 的旧配置估算，该条件的连续上限只有 4 byte/cycle，不能作为 2 token/s 性能证据。2026-09-10 起所有模型 SoC 性能测试统一强制 `ENABLE_DDR_SIM=1`、`DDR_SIM_ENABLE_TIMING=1` 和 `DDR_T_CCD=1`，启动日志必须打印 `SOC_DDR_MODEL enabled=1 timing=1 ... t_ccd=1`。该行为模型的连续数据拍上限为 8 byte/cycle，但仍须用完整 token telemetry 计入首拍、换行、仲裁和回压；它不等同于板级 DDR 实测。

真双 read window 在外部目标确实支持多 AR、顺序连续回包、且 L1 每拍接收一项时，可将多数 `F_i` 隐藏在前一 64 beat burst 的传输内。仅按 CModel 的 `26N=13,397,540` cycle 首拍/transaction 参考项，理论上有足够头寸；这不是 SoC 加速承诺，物理 DDR/互连和 L1 的实际 telemetry 才决定收益。

## 5. 编译器 bank coloring 与任务流水要求

编译器应将“同一逻辑 ping-pong buffer”升级为可验证的物理约束：

1. 对每个可能同时执行的 `DMA write range` 与 Direct panel `read range` 计算按 128 byte interleave-group 的 row interval，并保证其在每个物理 bank 上不重叠。常用的保守检查可写为 range 对齐到 128 byte 后不相交。
2. 对两个普通 reader/writer 流继续使用 bank phase coloring；Direct A/C 的全 bank 读取不应作为可通过 phase 解决的冲突。
3. 只有在当前 Matrix/Complex 已取得最后需要的数据、或消费的 L1 row 与预取目标 disjoint 时，才发起下一 tile 的 DMA；在 descriptor/event 层建立 RAW、WAR、WAW 依赖，不依赖“地址看起来不同”的猜测。
4. 将现有尾部 ping-pong 预取扩展到 ShortConv、Attention 和 native linear 的高流量阶段。T17 目前的 task 级 overlap 只有约 1%，这比把单个 FIFO 从 2 项加深到 8 项更可能决定总周期。
5. 保持 Direct 所需 64/256 byte 对齐、4 KiB burst 边界和 L1 容量 fallback；bank coloring 不应以破坏 panel ABI 或越界扩大工作集为代价。

编译器输出应记录并可离线检查：`producer_range`、`consumer_range`、`bank_phase`、`row_interval`、有效 lifetime、所依赖 event 以及预期读取量。CModel bit-exact 回归只能证明调度/数据语义；它不是 RTL bank 无阻塞证明。

## 6. 分阶段的实现方案

### 6.1 Increment 0：先建立可归因 telemetry

这一步不改变功能或流水控制，只增加 `ifndef SYNTHESIS` 或显式 telemetry 开关下的计数器。现有 MIF 已有 AR accept、first-R wait、R gap、R backpressure、active 和 inter-request idle 计数；应补足下表信号。

| 位置 | 建议新增计数 | 直接回答的问题 |
| --- | --- | --- |
| `npu_dma_system_to_l1_stream` | `mif_rsp_fire`、`l1_req_fire`、`l1_rsp_fire`、`mif_rsp_valid&&!mif_rsp_ready`、`l1_req_valid&&!l1_req_ready`、FIFO high-water、`last_r_fire→done` | R 接收、L1 入队、L1 completion 是否真正重叠；阻塞来自何处。 |
| `npu_dma_controller` | `last_r_fire→next_mif_req_fire`、fast burst 数、每 burst `beats`、`ST_STREAM_WAIT` 周期 | 当前尾部 drain 与 `PREP/FAST_*` 控制空洞各占多少。 |
| `npu_l1buf` | DMA client request stall、因 panel 同 row 拒绝的次数、bank read/write grant | row coloring 是否实际消除了 conflict。 |
| SoC harness | MIF 现有计数加上上述 stream/L1 计数、按 command/weight/KV region 的 byte | 真实 RTL 的 raw byte/cycle、平均 burst、DMA/program 争用。 |

其中 `mif_rsp_fire`、`l1_req_fire` 和 `l1_rsp_fire` 已是 stream 内部具体信号，适合直接作为计数源。所有性能结论均应报告原始计数和运行配置；`DDR_SIM_ENABLE_TIMING=0` 的结果必须标为理想 RAM 功能结果。

### 6.2 Increment 1：单 AXI read、加深 stream FIFO

先保持 `AXI_RD_WINDOW=1`，不改 `npu_axi_mif_master`、`npu_mif_arbiter`、SoC boundary 或 interconnect 的事务语义。将 stream 的手工两项 payload FIFO 替换为已有的 [`npu_sync_fifo.sv`](../rtl/common/npu_sync_fifo.sv)：

```text
DATA_W = 64 bit
STREAM_FIFO_DEPTH = 8 beat
AXI_RD_WINDOW = 1
```

它把 DMA stream 自身的 burstiness 吸收能力从 2 beat 增至 8 beat。与 MIF 的 2 项 R queue 和 L1 DMA client 的 2 request slot 合看，名义 payload 弹性约为 12 beat/96 byte。L1 completion credit 仍不计为数据存储。

实现约束：

- `mif_rsp_ready_o` 只能依赖 stream 的已寄存 occupancy/credit 及本地 pop，不得从 AXI RREADY 组合穿透到 L1 bank grant 或 panel 仲裁。
- FIFO 满且同拍 L1 pop 时仍允许 replacement，以维持无冲突时 1 beat/cycle；已有 `npu_sync_fifo` 的 `s_ready_o = count < DEPTH || pop` 合同正适合该用途。
- 只在 telemetry 显示短时 `l1_req` 阻塞造成 R backpressure 时合入。若高水位长期贴顶，优先修复 row/lifetime/平均服务率，不继续盲目加深 FIFO。
- 保留 R error 的全 burst drain、L1 response 错误地址、4 KiB split、所有 dtype 的 byte-copy 语义。

该增量不隐藏 DDR 首拍延迟，也不允许两笔 AR；它只减少短暂 L1 仲裁导致的 R-channel 停顿，不能单独宣称达到 50M。

### 6.3 Increment 2：两个 DMA stream context，外部 AXI 仍为单笔

在不改 MIF/arbiter 的前提下，可先实现保守的 `STREAM_CONTEXTS=2, AXI_RD_WINDOW=1`。目标是去掉“最后 R 已接收但等待旧 L1 completion”期间的 controller 空洞，而不是声称支持两笔 AXI read。

每个 context 需要寄存：

```text
valid, read_done, write_done, discard, error_valid/error_status/error_addr
src_base, dst_base, beats, read_count, write_issued, write_completed
payload FIFO state
```

DMA engine 保留两个 pointer：`read_ctx_q` 接收当前 MIF R，`commit_ctx_q` 向 L1 发写。为保持现有错误可见性，L1 writer 始终优先并完成旧 context；新 context 在旧 context 的 L1 completion 全部返回前只能缓存 R，不能把新目标地址写入 L1。

controller/datapath 需要把现有单一 cursor 拆为：

- **reserved cursor**：在 `mif_req_valid && mif_req_ready` 时分配 `{src,dst,beats,ctx}`，用于准备下一 burst；
- **committed cursor**：只在 context 完成且无错误时推进 `progress/current_src/current_dst`；
- **最多一个 speculative context**：旧 context 的 L1 error 或 R error 后停止再分配，继续 drain 已接受的 R，丢弃新 context payload 且禁止它的 L1 write，随后按旧 context 的 fault 报告任务失败。

这样在旧 context 的最后 R 之后，controller 可以为新 context 提交下一 AR；如果新 R 在旧 L1 tail 完成前到达，FIFO/AXI RREADY 会安全回压。正常 L1 tail 短于下一次 DDR 首拍延迟时，二者重叠；零延迟 target 或长 L1 conflict 时功能仍正确，只是没有吞吐收益。

该增量只可能节省：

```text
last_r_fire → old L1 completion → PREP/FAST_LIMITS/FAST_SELECT → next AR
```

的尾部和控制空洞。它不能隐藏每一笔 transaction 的 `ar_fire→first_r_fire`，因此必须用 telemetry 证明收益，不能以 CModel `26 cycle/transaction` 推导收益。

### 6.4 Increment 3：真 `AXI_RD_WINDOW=2`

只有 Increment 1/2 已通过且板级/DDR AXI 契约确认支持多 AR 时，才实施真两笔 read window。第一版硬限制为 2，而不是描述符允许的 16：64 beat burst 已大于参考首拍延迟 25 cycle，两个 context 在连续、顺序回包的前提下足以隐藏一笔 look-ahead 的首拍空洞；更深窗口只会扩大 tag、错误和时序风险。

| 模块层级 | 必须改动 | 第一版限制 |
| --- | --- | --- |
| `npu_dma_controller/datapath` | 两项 burst reservation FIFO；`reserved_cursor` 在 AR handshake 前进；每项携带内部 `ctx_tag`、src/dst/beats；任务完成等待两个 context 均 retire | 最多 2；错误后停止分配，drain 已发请求。 |
| `npu_dma_engine/stream` | 两个接收 FIFO；依据 `ctx_tag` 接 R；旧 context 优先写 L1，或建立与 L1 completion 顺序一致的 3-entry write-tag FIFO | 不允许未验证的 L1 response 乱序。 |
| `npu_mif_arbiter` | 将单一 `active_q/responses_remaining_q` 改为深度 2 的 owner/beat/context 队列；DMA 窗口未清空时不把读 response 交给 program | 初版仍锁定 owner=DMA 至两个 burst retire，避免公平性/response 路由同时爆炸。 |
| `npu_axi_mif_master` | AR header FIFO、outstanding credit `0..2`、按返回顺序的 response-context FIFO；输出内部 `rsp_ctx_tag/rsp_last`；保留 2-entry data queue 的寄存切分 | 外部 `ARID=0` 可暂保留，但必须断言 target 同 ID、按 transaction 顺序且不交织 R。 |
| NPU AXI boundary / interconnect / DDR model | 将单 `read_id_q`/`m2_ddr_r_active_q`/`r_active_q` 改为深度 2 credit 和顺序 response 路由；仿真 DDR 要能接收两笔 AR | 物理 DDR IP 必须单独确认 outstanding/ordering 合约，仿真支持不等于板级支持。 |

内部 `ctx_tag` 不能只靠 AXI ID，因为当前边界把 ARID 固定为 0。最稳妥的初版是：内部 request 带 1-bit tag，MIF AR context queue 存该 tag，按顺序将 tag 和 `last` 随 R response 返回 DMA。外部仍要求同 ID 顺序回包；若目标支持不同 ID 或 R interleave，则需要额外的 reorder/storage 设计，不能作为本轮小改动隐含引入。

理论上，连续一拍一 R beat、L1 一拍一 request、无回压时，两个 AR window 可把总读取时间逼近：

```text
first-response latency of first burst + Q raw beats + terminal tail
```

而不是每 64 beat 重复一次首拍延迟。这个式子仅用于说明为什么窗口先取 2；它不预测 SoC 周期，也不覆盖 DRAM tCCD、row miss、CPU/SoC 仲裁、L1 conflict 和写回。

## 7. 验证门禁

| 阶段 | 必做测试 | 通过条件 |
| --- | --- | --- |
| 快路径基线 | 现有 `make -C rtl/engines dma`，再增加 `npu_dma_engine + npu_l1buf + npu_axi_mif_master` 的集成测试 | 64 beat、无冲突时首次填充后 64 个 `mif_rsp_fire` 连续，64 个 `l1_req_fire` 连续；数据、地址、错误 drain 全部正确。不能只使用隔离 stream TB 证明。 |
| L1 bank | Matrix panel read 与 DMA write 同 bank 不同行、同行；覆盖 16 起始 phase、INT4/INT8/INT16、4 KiB 边界 | 不同行用 1R1W 同拍推进且无 R backpressure；同行允许降速但无丢失、重复、死锁或跨 row 写。 |
| FIFO 深度 | 人为插入 1..N 拍 L1 request stall，记录 high-water、R backpressure 和恢复 | 小于 credit 的气泡不产生 R backpressure；超过 credit 时以 AXI handshake 安全暂停，恢复后顺序正确。不得把“FIFO 不溢出”误报为持续吞吐。 |
| 双 stream context | 旧 context 延迟 L1 completion、新 context 零延迟 R；旧 context R/L1 error | 无死锁；新 context 不会在旧 context 错误后写 L1；reserved/committed counter 不越界且最终 fault 地址和旧语义一致。 |
| 真双窗口 | 随机 ARREADY、RVALID/RREADY；两笔 AR 在首笔 RLAST 前受理；同 ID 顺序回包、错误/尾拍、program 2 beat 与 DMA 64 beat 争用 | tag、beat 数、RLAST、owner、地址和 payload 一一对应；窗口 high-water 不超过 2；无错误时数据与单窗口逐字一致。 |
| SoC 功能 | `ENABLE_NPU_AXI=1` 的完整静态 token；模型性能测试强制运行 timing-enabled DDR，理想 RAM 仅允许独立功能调试 | 性能日志必须包含 `SOC_DDR_MODEL enabled=1 timing=1 ...`；理想 RAM 结果不得用于 token/s 门禁。 |
| 时序/资源 | DMA、MIF、L1 局部综合后全 SoC 100 MHz 综合 | WNS 为正；RREADY 不新增跨 L1 bank 仲裁的长组合路径；FIFO/context RAM 推断符合预期。 |

性能门禁应直接使用 telemetry 而不是 CModel 分类项：

```text
R utilization       = mif_rsp_fire / stream_active_cycle
L1 enqueue utilization = l1_req_fire / stream_active_cycle
R backpressure ratio = r_backpressure_cycle / R-valid cycle
inter-burst gap      = next_ar_fire - last_r_fire
FIFO pressure        = high_water / DEPTH
```

对无冲突 64 beat 测试，R 与 L1 enqueue 的稳态利用率应为 1 beat/cycle；对 full-token SoC，必须同时报告原始 read byte/cycle、平均 burst、first-R wait、R gap、R backpressure、DMA/program owner 时间和 L1 bank conflict。只有 timing-enabled 仿真或板级控制器计数证明持续有效带宽不低于模型流量的需求时，才可把周期与 2 token/s 目标比较。

## 8. 实施决策

1. 先做 telemetry 和真实 L1 集成测试，确定当前 `D_i`、`H_i`、bank conflict 与 FIFO high-water 的实际分布。
2. 若 R backpressure 来自短 L1 气泡，先合入单窗口 depth-8 FIFO；若来自同 row/lifetime，先修编译器 row-aware ping-pong。
3. 若 `last_r→next_ar` 尾部/控制空洞显著，实施两个 DMA stream context、单 AXI read 的保守版本。
4. 只有外部 AXI target 证明可接收两笔未完成 read 且按约定返回时，才实施 `AXI_RD_WINDOW=2` 的跨 MIF/SoC 改造。
5. 每一阶段都以完整功能、错误路径、100 MHz 正时序和原始 telemetry 为门禁；不以 CModel 的 46.364M/33.265M/28.083M 分类值代替 RTL 或 SoC 结论。
