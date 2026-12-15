# Packed INT4 存储 ABI

## 1. 编码与路径边界

INT4 使用 2-bit dtype 编码 `0`，数值范围为 `[-8, 7]`，采用 4-bit 二进制补码。dtype 只表示数值宽度；具体指令必须定义它采用 packed-nibble ABI 还是 byte-contained ABI。不得仅凭 `dtype=INT4` 推导张量的地址步长。

使用 packed-nibble ABI 的路径中，一个字节保存两个逻辑元素：

- 偶数逻辑下标 `2i` 保存在 byte `i` 的低半字节 `[3:0]`；
- 奇数逻辑下标 `2i+1` 保存在同一 byte 的高半字节 `[7:4]`；
- 一行含奇数个逻辑元素时，最后一个 byte 的高半字节必须写 0。

例如一行 `[-8, -1, 0, 3, 7]` 编码为 `f8 30 07`。Packed INT4 不增加可见的半字节地址，所有基址与步长仍以 byte 为单位。

兼容算子的 byte-contained INT4 则每个逻辑元素占一个 byte，低 nibble 为 signed INT4 值，高 nibble 按该算子的合同解释。公共 `dtype_bytes(INT4)` 返回 1，表示这种通用 byte 地址计算；它不覆盖 Vector packed tensor、Matrix W4A8 权重或 packed requant 输出的专用 ABI。编译器必须根据 opcode 选择布局。

## 2. Packed 张量的行对齐、容量与步长

多维 packed 张量的最后一维视为一行，每行独立补齐到 byte 边界。shape 为 `[d0,...,dn-1,L]` 时：

```text
row_bytes     = ceil(L / 2)
storage_bytes = product(d0,...,dn-1) * row_bytes
```

因此 `[2,5]` 占 6 B，而不是把 10 个元素跨行连续打包成 5 B。Vector 的普通逐元素 INT4 张量上下文使用 `elem_stride_bytes=1`、`row_stride_bytes=ceil(length/2)`；元素 `c` 位于 `floor(c/2)` 个 byte 步长处，并由 `c mod 2` 选择半字节。这里 `elem_stride_bytes=1` 是逻辑 dtype 字段的编码约定，不表示每个 INT4 元素占独立 byte。

公开 Vector 描述符没有 `start_nibble` 字段。Vector 分块只能从偶数 feature 下标开始；若切分点为奇数，编译器必须调整分块，不能把后半字节解释成新的元素 0。标量广播读取低半字节，row 广播的每一行各占一个 byte。Matrix Direct W4A8 面板也采用 packed W4，但使用 Matrix 专属 K/N 面板次序，不能套用普通 Vector 的 `[row][column]` 行布局。

## 3. DMA 和引擎支持边界

DMA Engine 不执行 INT4 元素打包、解包或位宽转换。编译器以 `INT8` 原始 byte 视图搬运 packed INT4 缓冲区，传输元素数等于 `storage_bytes`。驱动提供 `npu_packed_int4_pack_row` 和 `npu_packed_int4_unpack_row`；调用方按行使用，避免把上一行的填充半字节与下一行合并。

当前生产支持边界如下：

| 路径 | packed INT4 合同 |
| --- | --- |
| 编译器 artifact、常量与运行时张量 | 支持行级打包；DMA 以原始 byte 视图搬运 |
| Integer Vector 逐元素 ALU | 支持相应描述符定义的 packed INT4 读取和写回；分块起点必须落在 byte 边界 |
| Vector MUL/FMA | 不接受 INT4 乘数；只接受同类型 INT8 或 INT16，并通过 Matrix 共享 PE 执行 |
| Matrix Direct | 支持 W4A8：A 为 INT8 激活、B 为 packed signed INT4 权重；每个物理 PE 的八个 4×8 乘法叶各处理一个 `INT8×INT4` 乘积 |
| Matrix Scalar | 不接受 packed INT4 输入；只执行其解码器开放的同类型整数模式 |
| Complex | 普通输入运算不读取 packed INT4；`REQUANTIZE` 和 `FP32_REQUANTIZE` 支持 packed INT4 目标输出 |
| DMA dtype | 直接声明 INT4 的元素转换不属于 DMA ABI；按 INT8 byte 视图搬运 packed buffer |

Direct W4A8 面板由编译器按 Matrix 专属合同生成：每个 K 组最多包含 8 个激活位置，B 侧按 K 位置和输出列打包，A/B 根操作数分别经过独立 FIFO 进入共享 PE 阵列。M/N 为 1～16，W4A8 的 K 最大为 4864；AWQ group-requant 另要求 K 为 256～4864 且按 128 对齐。超出这些几何限制的计算必须由编译器选择其他受支持路径或合法分段，不能套用历史的 16-K packed ABI。

## 4. 验证要求

回归至少覆盖以下边界：

- 正负极值 `-8`、`7`、符号扩展与低/高 nibble 顺序；
- 偶数和奇数行长度，以及奇数尾部高半字节清零；
- 多行奇数长度，确认每行独立补齐；
- Vector inline decode 的 `elem_stride_bytes=1`、`row_stride_bytes=ceil(length/2)` 及偶数分块起点约束；
- Vector MUL/FMA 对 INT4 乘数的拒绝行为；
- DMA 对 packed buffer 的原始 byte 搬运，及对不支持 dtype 转换的拒绝行为；
- Matrix Direct W4A8 的 packed 权重解码、K/N 尾部填零和结果核对；
- Matrix Scalar 对 packed INT4 的拒绝行为；
- Complex packed INT4 重量化输出的偶数/奇数元素和行尾填充。
