# Packed INT4 存储 ABI

## 1. 编码与字节顺序

INT4 使用 2-bit dtype 编码 `0`，数值范围为 `[-8, 7]`，采用 4-bit 二进制补码。一个字节保存两个逻辑元素：

- 偶数逻辑下标 `2i` 保存在 byte `i` 的低半字节 `[3:0]`；
- 奇数逻辑下标 `2i+1` 保存在同一 byte 的高半字节 `[7:4]`；
- 一行含奇数个逻辑元素时，最后一个 byte 的高半字节必须写 0。

例如一行 `[-8, -1, 0, 3, 7]` 编码为 `f8 30 07`。INT4 不增加可见的半字节地址，所有基址与步长仍以 byte 为单位。

## 2. 行对齐、容量与步长

多维张量的最后一维视为一行，每行独立补齐到 byte 边界。shape 为 `[d0,...,dn-1,L]` 时：

```text
row_bytes     = ceil(L / 2)
storage_bytes = product(d0,...,dn-1) * row_bytes
```

因此 `[2,5]` 占 6 B，而不是把 10 个元素跨行连续打包成 5 B。编译器生成的 Vector Task Context 对普通二维 INT4 张量使用 `elem_stride_bytes=1`、`row_stride_bytes=ceil(length/2)`；元素 `c` 位于 `floor(c/2)` 个 byte 步长处，并由 `c mod 2` 选择半字节。

公开描述符没有 `start_nibble` 字段。Vector 分块只能从偶数 feature 下标开始；若切分点为奇数，编译器必须调整分块，不能把后半字节解释成新的元素 0。标量广播读取低半字节，row 广播的每一行各占一个 byte。

## 3. 数据搬运与模块边界

DMA Engine 不执行 INT4 元素打包、解包或位宽转换。编译器以 `INT8` 原始 byte 视图搬运 packed INT4 缓冲区，传输元素数等于 `storage_bytes`。驱动提供 `npu_packed_int4_pack_row` 和 `npu_packed_int4_unpack_row`；调用方按行使用，避免把上一行的填充半字节与下一行合并。

当前生产支持边界如下：

| 路径 | packed INT4 状态 |
| --- | --- |
| Compiler artifact、常量与运行时输入/输出 | 支持行级打包和原始 byte DMA |
| Integer Vector | 支持 INT4 普通运算；MUL/FMA 的 INT4 输入写 INT32 |
| Driver、CModel、inline decode | 支持编码、地址、读改写和奇数尾部清零 |
| Complex Engine | 不支持；软件和模型在提交前拒绝 |
| Matrix Engine | 软件暂不发射 INT4 Matrix 指令，直至生产 Matrix packed 数据路径合入并完成联合回归 |

Matrix 恢复后的固定面板合同为逻辑 `C=16x16`，每个 PE 每拍处理 16 个 INT4 K 项，`group_count=ceil(K/16)`；每组 A、B 各 128 B，即合计 32 个 64-bit beat。单条硬件命令的安全 K 上限为 511；更长 K 由编译器分段并通过 `accumulate_c` 累加。该合同用于后续解锁 Matrix 发射，不能视为当前软件已经开放 INT4 Matrix。

## 4. 验证要求

回归至少覆盖以下边界：

- 正负极值 `-8`、`7` 和符号扩展；
- 偶数/奇数长度以及奇数尾部高半字节为 0；
- 多行奇数长度，确认每行独立补齐；
- inline decode 的 `elem_stride_bytes=1` 和 `row_stride_bytes=ceil(length/2)`；
- Vector INT4 MUL 的 INT32 输出；
- DMA 指令中直接声明 INT4 被拒绝，原始 INT8 byte 搬运保持不变；
- Matrix INT4 在生产数据路径开放前被拒绝。
