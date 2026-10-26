# 通用存储与队列

此目录放置跨模块复用的 RAM/FIFO。多项载荷通过独立子模块管理，控制器保留有效位、状态、地址和 tag 的所有权。

`npu_reset_distribution` 为单时钟域提供分区复位。外部低有效复位异步断言，经过两级同步
及每分区独立的末级寄存器后，在第三个上升沿同拍释放；调用方用 `ready_o` 阻止启动等待期
的事务握手。末级 FF 显式保留，避免相同值被综合合并回高扇出网络。分区不改变运算时的
流水吞吐，也不提供跨时钟域事务同步。运行 `make -C rtl/common reset-distribution` 检查
15 分区的释放时刻、非时钟沿窄复位脉冲和重复复位。

`npu_sync_fifo` 提供 `WIDTH`（默认 64 bit）和 `DEPTH`（默认 2 项）参数，支持任意正整数深度，包括非二次幂：

- 只有时钟上升沿接受数据，没有空队列的组合直通。
- 满队列在同拍出队时可以接收新项，持续吞吐为每拍一项。
- `m_data_o` 仅在 `m_valid_o` 有效时有意义，反压期间保持有效数据。
- 异步复位清除有效状态，不复位载荷；`clear_i` 同步清空并优先于当拍出入。
- `empty_after_o` 表示本拍正常 push/pop 后的空状态，不包含 `clear_i`；供已知没有 clear 的完成判断使用。
- `s_ready_o` 存在从下游 `m_ready_i` 回传的路径。需要切断 ready 链的调用者应使用带额度管理的队列，不直接替换接口时序不同的 FIFO。

深度 1、2 使用专用 FF 结构，避免浪费 BRAM。深度大于 2 使用独立 `npu_sync_sdp_ram`：单读单写、同步读、不复位载荷，允许综合器按容量选择 LUTRAM/BRAM。FIFO 保留已登记的头数据，出队时预取下一项；空队列入队或唯一项替换时使用寄存旁路，因此同步 RAM 不增加持续出队气泡。指针在 `DEPTH-1` 处回绕，非二次幂不访问无效地址。

```systemverilog
npu_sync_fifo #(.WIDTH(64), .DEPTH(8)) u_read_fifo (...);
```

`npu_sync_sdp_ram` 的同址同时读写返回旧数据；调用者必须保证地址在范围内。 `OUTPUT_REGISTER=0` 默认保持一拍同步读；设为 `1` 增加第二级读输出寄存，首字两拍、连续读仍每拍一字。读空拍时输出保持，载荷和读输出不复位，调用方必须将有效位/请求 tag 同步延迟两拍。部分输出寄存可由综合器吸收进 BRAM，是否吸收须检查实际 RAMB 属性。FIFO 的满队列替换读取下一槽、写入刚弹出的槽，两者不同址，不依赖 RAM 的冲突转发。

对容量较大的存储，调用者可通过 `BLOCK_RAM=1` 显式请求块 RAM 映射；默认值为 0，仍由综合器按容量和器件资源自动选择。该选项不改变同步读写时序，只约束物理资源类型。L1BUF 使用此模式，避免 bank 因综合启发式差异落入 LUTRAM；最终仍须检查 Vivado 原语计数，不能仅凭属性认定映射成功。

运行 `make -C rtl/common test lint` 验证深度 1/2/3/5/16/255/512 的队列次序、满时替换、反压、回绕与清空。实际 RAM 映射及面积仍须通过对应参数的综合报告核查。


`npu_byte_lookup_table` 是小容量256字节映射表，`READ_PORTS` 默认9（八向量读、一个标量读）。索引低2位选择byte bank，高6位选择64行；四bank各只有一个同步写端口，可每拍写一个byte或预加载一个32-bit word。两种写请求同时出现时word预加载优先；读为组合读，写入在时钟沿提交，不复位载荷，调用者用cache-valid管理可见性。它不适合作为大容量数据RAM；浅表的多读端口会复制少量LUTRAM，最终资源必须检查综合报告。

运行 `make -C rtl/common lookup-table` 检查所有索引、九并行读、随机byte/word覆盖和写优先级；`make -C rtl/common lint` 同时检查1/9读端口实例。Complex的静态和运行时生成INT8激活表复用此模块，数值和流水延迟不变。


`npu_unsigned_round_shift` 提供可复用的组合右移网络，参数 `WIDTH` 为 2–255，
`KEPT_BITS` 为 1–WIDTH−1。输出截取低位商、上部非零标志及 RNE 的 guard/sticky；
逐级固定移位时合并被丢弃位，避免另建逐位动态比较链。`shift=0` 不舍入，
`shift>WIDTH` 将全部辅助输出置零；这是调用方合同，不是一般 shift-jam 的超范围 sticky 规则。
模块不含寄存器，调用方负责放置流水边界。Complex RMSNorm→A8 的四条缩放 lane 使用此组件。
运行 `make -C rtl/common round-shift` 检查边界、所有移位编码及随机数值。

`make -C rtl/common ram-output-register BUILD_JOBS=32` 检查自动/BRAM 存储与一/两级读输出的四种组合，每种 8,000 次有效读，覆盖同址读写旧值、连续返回和空拍保持。
