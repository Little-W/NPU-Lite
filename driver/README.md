# NPU C 驱动库

本目录提供单核 NPU 的 C11 驱动。主控 CPU 作为 AXI Master，通过 NPU 的 AXI Slave 寄存器窗口配置设备，并把 128-bit 指令写入固定地址的命令 FIFO。NPU 发起 AXI Master 请求访问系统内存。

执行参数已经放入指令本身。驱动不再分配、填写、同步或提交外部 Descriptor。权重、输入、输出和 DMA 访问地址都是 SoC 物理字节地址。

## 1. 文件划分

| 文件 | 作用 |
|---|---|
| `include/npu_driver.h` | 公共类型、寄存器、指令字段和函数声明 |
| `src/npu_driver_command.c` | 80-bit payload、128-bit 指令编解码和 FIFO 提交 |
| `src/npu_driver_device.c` | 初始化、寄存器、启动、停止、中断和故障处理 |
| `src/npu_driver_memory.c` | 权重、输入和输出的 cache 同步 |
| `src/npu_driver_runtime.c` | 查询、等待、确认任务和 engine fence |
| `include/npu_direct_panel.h` | Direct Array 的 A/B 面板打包、INT32 C tile 还原和尺寸检查 |
| `src/npu_direct_panel.c` | Direct Array 面板存储辅助函数 |
| `include/npu_generated_model.h` | 编译器生成模型使用的薄平台 ABI、轮询/中断模式和 DMA 工作区物理地址 |
| `include/npu_tvm_runtime.h` | TVM 外部函数入口使用的模型记录、DMA arena 和平台注册接口 |
| `src/npu_tvm_runtime.c` | 输入与权重搬运、寄存器配置、指令提交、等待、输出复制和错误清理 |

## 2. 指令提交接口

单条指令：

```c
npu_drv_submit_result_t result;
int rc = npu_drv_submit(&driver, &command, &result);
```

批量指令：

```c
npu_drv_submit_result_t results[8];
npu_drv_submit_batch_result_t summary;

int rc = npu_drv_submit_batch(
    &driver,
    commands,
    command_count,
    results,
    &summary);
```

一次批量提交包含 1～8 条 128-bit 指令，对应 2～16 个 64-bit beat。平台回调必须满足：

- `AWADDR` 保持为 `NPU_DRV_CMD_FIFO_DATA`；
- `AWBURST=FIXED`；
- `AWSIZE=3`；
- 每条指令先写 low word，再写 high word；
- 只在本次 burst 的最后一个 beat 置 `WLAST`；
- 每个 beat 保持有效，直到 ready/valid 传输完成；
- 等待并检查 AXI 写响应。

驱动在发送命令前调用 `write_barrier`，但不会清理 Descriptor cache。权重和输入仍需在 CPU 修改后调用 `npu_drv_sync_for_device()`；输出由 NPU 写回后，CPU 读取前调用 `npu_drv_sync_for_cpu()`。

`npu_drv_irq_enable(driver, sources)` 的 `sources` 使用软件正逻辑：置 1 表示允许对应中断。驱动写入硬件 `IRQ_MASK` 时会自动取反；传入 `NPU_DRV_IRQ_ALL` 允许全部三类中断，传入 0 屏蔽全部中断。`npu_drv_irq_ack()` 直接使用 W1C 状态位，不取反。

`PROGRAM_STATUS (0x0318)` 的 `DONE[1]` 和 `ERROR[2]` 是保持型终端标志，sequencer
事件被采样后持续为 1，直到软件写 1 清除。使用 `npu_drv_program_status_ack()` 清除
对应位；`BUSY[0]` 仍是当前执行状态，错误码 `ERROR_STATUS[15:8]` 随 ERROR 清除。
在直接调用 `npu_drv_program_launch()` 前也必须先清除上一轮终端标志；SoC 平台的
`npu_soc_npu_irq_arm()` 已自动执行该软件清除。

### 2.1 物理地址寄存器

`NPU_DRV_REG_INPUT_BASE`、`NPU_DRV_REG_WEIGHT_BASE`、`NPU_DRV_REG_WORK_BASE`、`NPU_DRV_REG_OUTPUT_BASE`、`NPU_DRV_REG_KV_BASE`、`NPU_DRV_REG_M_AXI_ADDR_BASE` 和 `NPU_DRV_REG_M_AXI_ADDR_LIMIT` 保存 40-bit SoC 物理地址。地址必须按 8 byte 对齐。`npu_drv_set_base()` 会在 MMIO 写入前检查位宽和对齐要求。

下面的示例允许 NPU 的 AXI Master 访问从 `0x8000_0000` 到 `0x8fff_fff8` 的 64-bit beat 起始地址：

```c
int rc;

rc = npu_drv_set_base(
    &driver,
    NPU_DRV_REG_M_AXI_ADDR_BASE,
    UINT64_C(0x80000000));
if (rc == NPU_DRV_OK) {
    rc = npu_drv_set_base(
        &driver,
        NPU_DRV_REG_M_AXI_ADDR_LIMIT,
        UINT64_C(0x8ffffff8));
}
```

指令中的全局地址引用使用“基址寄存器加 24-bit byte offset”。相加结果必须仍在 40-bit 物理地址范围内，并且位于上述 AXI Master 允许访问的地址范围。驱动把检查通过的物理地址交给硬件，DMA 使用的地址保持不变。

### 2.2 L1BUF 主机标量窗口

`NPU_DRV_L1BUF_HOST_WINDOW` 是 AXI Slave 中的 1 MiB L1BUF 映射。它默认关闭，必须先用 `npu_drv_l1_host_access_enable(&driver, 1u)` 打开；仅在 NPU 空闲、前一批程序已完成时使用 `npu_drv_l1_read64()` 与 `npu_drv_l1_write64()` 访问 8-byte 对齐位置。该接口服务于 decode 的输入/输出 token 等标量交接，不能用于模型张量、权重或其他大规模搬运；后者仍由 DMA 完成。

## 3. 指令字段

`npu_drv_cmd_fields_t` 包含：

```c
typedef struct {
    npu_drv_payload80_t payload;
    uint16_t command_id;
    npu_drv_opcode_t opcode;
    npu_drv_dtype_t dtype;
    uint8_t timeout_class;
    uint8_t header_flags;
    npu_drv_event_t wait_event[2];
    npu_drv_event_t signal_event;
} npu_drv_cmd_fields_t;
```

公共 bit 分配为：

| bit | C 字段 |
|---:|---|
| 127:122 | `opcode` |
| 121:112 | `command_id` |
| 111:104 | `wait_event[0].id` |
| 103:96 | `wait_event[1].id` |
| 95:88 | `signal_event.id` |
| 87:84 | `header_flags` |
| 83:82 | `timeout_class` |
| 81:80 | `dtype` |
| 79:0 | `payload` |

header flag 宏如下：

```c
NPU_DRV_HEADER_IRQ_SUCCESS
NPU_DRV_HEADER_IRQ_ERROR
NPU_DRV_HEADER_STRICT_NUMERIC
NPU_DRV_HEADER_ORDERED
```

`opcode` 字段宽度为 6 bit。`dtype` 编码 0、1、2、3 分别表示 packed INT4、INT8、INT32、INT16。`npu_drv_cmd128_encode()` 检查 command ID、操作码、数据类型、超时组、事件 ID 和 signal/wait 冲突。`npu_drv_cmd128_decode()` 进行反向检查。当前定义的操作码数值为 0～56；57～63 会返回 `NPU_DRV_EINVAL`。操作码 31 由 `COMPLEX_I2F`/`COMPLEX_F2I` 共用，metadata bit 5 选择 signed Q 与同宽 binary16/binary32 的转换方向。操作码 44 和 46 分别用 4-bit 指令参数切换权重与 KV 的 16 MiB 地址窗口。操作码 47 `COMPLEX_MIXED_FMA` 以 INT32 容器执行两路 binary32 FMA，或以 INT16 容器执行八路 binary16 FMA，计算 `dst = src0 * src1 + dst`，并可在元数据中夹带输入 I2F 与输出定点重量化参数。兼容名称 `COMPLEX_FP32_ADD/SUM/MAC` 的普通形式也由 dtype 选择 FP32×2 或 FP16×8。`COMPLEX_FP32_REQUANTIZE` 保留为带 scale/zero-point 参数记录的专用 F2I 指令。操作码 48～50 使用外部 256-byte descriptor；`npu_drv_external_desc_payload_encode()` 将 64-byte 对齐的 40-bit 物理地址写入 `cmd[39:0]`，并保证其余 payload 位为零。操作码 55 `MQR4_INLINE` 复用最近一次成功的 ACCUM/tile0 描述符，只携带四个 tile-local L1 地址和 phase；操作码 56 `DYNAMIC_A8_INLINE` 使用 M4TS 状态和三个 tile-local L1 地址生成紧凑 per-token A8 描述符。软件提交前应使用 `npu_drv_require_isa_features()` 检查 `EXTERNAL_DESC_256/MQR4_V2/DYNAMIC_A8/MQR4_INLINE/DYNAMIC_A8_INLINE` 能力位。

## 4. 事件

事件字段只保存 ID：

```c
npu_drv_event_t event = {.id = 7u};
```

`0x00～0xFE` 是有效 ID，`NPU_DRV_EVENT_NONE` 等于 `0xFF`。

`EVENT_REARM` 的待重置 ID 放在 `signal_event.id` 中，两个 wait event 都使用 `NPU_DRV_EVENT_NONE`。generation 由 Event Table 在 NPU 内部记录并更新，软件不把 generation 写进指令。

## 5. payload 辅助函数

### 5.1 写入位段

```c
npu_drv_payload80_t payload = {0u, 0u};

int rc = npu_drv_payload_field_set(
    &payload,
    66u,   /* lsb */
    14u,   /* width */
    a_ref);
```

函数检查 80-bit 范围、数值宽度和重复写入。模型部署通常直接使用编译器生成的指令数组；手写测试可用此函数逐段构造 payload。

### 5.2 AREF28

```c
uint32_t src;
npu_drv_aref_encode(
    1u,        /* 系统内存 */
    2u,        /* weight base */
    0x400u,    /* byte offset */
    &src);
```

系统地址的 `base_select` 允许 0～5；L1 地址必须使用 0。byte offset 为 24 bit。

### 5.3 LREF

矩阵地址：

```c
uint16_t a_ref;
npu_drv_lref_encode(
    0x1000u,   /* L1 byte address */
    6u,        /* 64-byte unit */
    14u,
    &a_ref);
```

向量和复杂数学单元把 `unit_shift` 设为 4，字段宽度设为 16。函数检查地址对齐和字段容量。

### 5.4 Vector ADD payload

`npu_drv_vector_add_payload_encode()` 编码两个 LREF16 输入、一个 LREF16 输出、行数、行长度、两个输入广播方式和加法范围处理方式。`NPU_DRV_ADD_SATURATE` 将结果限制到目标整数范围，`NPU_DRV_ADD_WRAP` 保留目标位宽低位；其他取值会被拒绝。

### 5.5 GATHER_ND payload

`npu_drv_dma_gather_nd_payload_encode()` 把全局源 AREF28、索引表 LREF16、
目标 LREF16、块数和每块字节数写入 80-bit payload。块数范围为 1～256，
每块字节数范围为 1～4096。索引是 little-endian UINT32 记录号；硬件按
`src + index[i] * block_bytes` 读取 DDR，并把记录连续写入 L1。源与目标 dtype
必须一致，packed INT4 作为原始字节搬运。

`npu_drv_dma_scatter_nd_payload_encode()` 使用相同字段布局编码全局目标 AREF28、
索引表 LREF16、连续源 LREF16、块数和每块字节数。硬件从 L1 的第 `i` 个连续记录
读取，并写到 `dst + index[i] * block_bytes`，用于 KV Cache 和环形状态写回。

### 5.6 FP32 归约 payload

`npu_drv_complex_fp32_sum_payload_encode()` 编码 raw binary32 输入、标量输出、行数、当前片长度和 `slice_role`。`SINGLE` 可一次处理最多 32 行，每行最多 256 个元素；`REDUCE0_PARTIAL` 和 `REDUCE0_FINAL` 只接受单行，并由编译器为最多 4096 个元素生成有序事件链。部分片不写 L1 结果，最终片合并 CME 内的暂存和并写一个 binary32 位型。模型程序应直接提交编译期生成的 payload，无需在 CPU 上读取或合并部分和。

### 5.7 FP32 乘加 payload

`npu_drv_complex_fp32_mac_payload_encode()` 编码 `src0`、静态 binary32 scale 向量 `src1`、binary32 累加目标 `dst`、行数、长度和 `src0_i32`。该标志为 1 时，CME 先把 Matrix 的 signed INT32 累加值转换为 binary32；为 0 时，`src0` 直接保存 raw binary32。`npu_drv_complex_fp32_mac_row_scaled_payload_encode()` 进一步编码每行 16-byte activation-scale 记录 `src2`，并可让 `src1` 作为单行特征向量沿行广播。计算顺序为 `((src0 × src1) × src2) + dst`，每一级执行一次 IEEE-754 最近偶数舍入。地址和所有 scale 由模型编译器确定，驱动只提交 payload。

### 5.8 混合 FMA 与格式转换 payload

`npu_drv_complex_mixed_fma_q_payload_encode()` 在普通 mixed FMA 地址和尺寸之外编码 `input_fixed`、`output_fixed`、5-bit 输入小数位数和 5-bit 输出小数位数。输入转换对 A、B、C 使用同一 Q 格式，输出采用最近偶数舍入并饱和到 INT16/INT32；两个开关为零时与 `npu_drv_complex_mixed_fma_payload_encode()` 完全等价。`npu_drv_complex_i2f_payload_encode()` 编码专用同宽 I2F；同一 opcode 31 的 `COMPLEX_F2I` 别名通过 metadata bit 5 选择反向转换。需要任意 scale/zero-point 或 INT4/INT8 目标时使用 `npu_drv_complex_fp32_requantize_payload_encode()`。兼容名称 `COMPLEX_FP32_ADD/SUM/MAC` 的基本形式可把 command dtype 改为 INT16，选择 FP16 SIMD×8；INT32 选择 FP32 SIMD×2。

## 6. GEMM 构造示例

`examples/build_int8_gemm.c` 和 `examples/build_int16_gemm.c` 展示以下过程：

1. 将 A、B、C 的 L1 地址压缩为 LREF14；
2. 调用 `npu_drv_matrix_gemm_payload_encode()` 写入三个地址、M、N、K、
   偏置引用、C 数据类型和 5-bit `requant_shift`；
3. 设置 command ID、GEMM 操作码、A 数据类型和事件 ID；
4. 编码为 low/high 两个 64-bit word。

GEMM 的低 42 bit 为：

```text
[37:26] bias_lref12
[25:20] M-1
[19:14] N-1
[13:8]  K-1
[7]     保留为 0
[6:5]   C dtype
[4:0]   requant_shift
```

`npu_drv_matrix_bmm_payload_encode()` 使用 BMM 的 batch 和尺寸位段。两个
函数都会检查 1～64 的尺寸、0～31 的 shift、INT32 输出必须使用 shift 0，
以及 A、B、C 的数据类型。A、B 必须使用相同的 INT8 或 INT16 类型，C
可以使用 INT8、INT16 或 INT32。数据类型编码必须为 1、2 或 3，矩阵
保留位必须为 0；编码 0 会被拒绝。偏置引用使用 LREF12，数值 0 表示没有偏置。

INT8 示例使用 `requant_shift=5`，可以直接处理 Q5 数据；INT16 示例使用
`requant_shift=8`。

## 7. 编译器生成 C 包的使用

以 `demo_model_config` 为例：

```c
#include "demo_model.h"
#include "npu_driver.h"

int submit_model(npu_driver_t *driver)
{
    npu_drv_submit_result_t results[8];
    npu_drv_submit_batch_result_t summary;
    npu_drv_task_status_t task_status;
    uint32_t batch_index;

    npu_drv_sync_for_device(
        driver,
        demo_model_config.weights,
        demo_model_config.weight_bytes);

    for (batch_index = 0;
         batch_index < demo_model_config.command_batch_count;
         ++batch_index) {
        const demo_model_command_batch_t *batch =
            &demo_model_config.command_batches[batch_index];
        const demo_model_cmd128_t *commands =
            &demo_model_config.commands[batch->command_id_offset];
        int rc = npu_drv_submit_batch(
            driver,
            (const npu_drv_cmd128_t *)commands,
            batch->command_count,
            results,
            &summary);
        if (rc != NPU_DRV_OK) {
            return rc;
        }
        if (batch->host_sync_after != 0u) {
            uint32_t command_index;
            for (command_index = 0u;
                 command_index < batch->command_count;
                 ++command_index) {
                uint16_t command_id =
                    demo_model_config.batch_command_ids[
                        batch->command_id_offset + command_index];
                rc = npu_drv_wait_task(
                    driver, command_id, 1000000u, &task_status);
                if (rc != NPU_DRV_OK) {
                    return rc;
                }
                rc = npu_drv_ack_task_wait(
                    driver, command_id, 1000000u);
                if (rc != NPU_DRV_OK) {
                    return rc;
                }
            }
        }
    }
    return NPU_DRV_OK;
}
```

生成配置还提供每个输入和输出的 DDR/L1 地址。应用应把输入写到对应 DDR 地址，完成 cache clean 后提交任务；最后一组任务完成后，对输出区域做 cache invalidate 再读取。

批次中的 command ID 当前按编译顺序连续生成，因此 `command_id_offset` 可直接作为指令数组下标。若后续编译器允许非连续 ID，应按 `batch_command_ids` 查找；应用可在构建时增加一致性检查。

`host_sync_before` 表示提交当前批次前，上一批必须已完成并确认；
`host_sync_after` 表示提交后必须等待并确认该批次。编译器为当前所有批次写入
`host_sync_after=1`，并为第一批之后的批次写入
`host_sync_before=1`。`contains_event_rearm=1` 的批次只包含
`EVENT_REARM`，前后两次主机同步用于保证旧事件已经结束、等待者数量为 0，
并保证后续生产者看到已经重置的 Event ID。

### 7.1 TVM 后端生成入口的使用

TVM 后端为每个 NPU 子图生成 `<key>_model.c`、`<key>_model.h` 和 `<key>.tvm_entry.c`。模型源文件保存配置、指令数组和权重数组；入口源文件构造 `npu_tvm_runtime_model_t`，随后调用 `npu_tvm_runtime_invoke()`。这些文件与 TVM 的 CPU 文件、驱动源文件及板级代码一起参加固件编译，目标板不需要运行模型编译器或汇编器。

板级初始化阶段先建立 `npu_driver_t`，再注册 DMA arena 和可选的设备锁：

```c
#include "npu_driver.h"
#include "npu_tvm_runtime.h"

static npu_driver_t npu_driver;

static int dma_arena_alloc(
    void *context,
    size_t minimum_bytes,
    size_t alignment,
    npu_tvm_dma_arena_t *arena);

static void dma_arena_free(
    void *context,
    npu_tvm_dma_arena_t *arena);

int register_tvm_npu(void *platform_context)
{
    npu_tvm_runtime_platform_t platform = {
        .driver = &npu_driver,
        .context = platform_context,
        .arena_alloc = dma_arena_alloc,
        .arena_free = dma_arena_free,
        .lock = 0,
        .unlock = 0,
        .task_poll_limit = 1000000u,
        .fence_max_cycles = 1000000u,
    };

    return npu_tvm_runtime_register_platform(&platform);
}
```

`arena_alloc` 返回 CPU 可访问且物理连续的内存，CPU 地址和物理地址必须指向同一首字节，并满足 256 byte 对齐。运行函数取得可选设备锁后先调用 `npu_drv_soft_reset_wait()`，清除上一次模型入口的任务和 Event 状态；随后在 arena 内依次放置 input、weight、work、output 和 kv 区域，把各区域的物理基地址写入 NPU 寄存器，然后提交编译期已经生成的指令。驱动平台的 `cache_clean` 和 `cache_invalidate` 回调用于非一致性 cache；若 CPU 与 NPU 使用硬件一致性访问，这两个回调可以由平台实现为空操作。

若生成的模型记录包含兼容 Direct Array 面板项，`npu_tvm_runtime_invoke()` 会在 cache clean 前把行主序动态输入 A 打包成紧凑面板。INT4、INT8、INT16 每个 K group 的 A 空间分别为 `8M`、`8ceil(M/2)`、`8ceil(M/4)` byte；可分别通过 `npu_direct_panel_compact_a_bytes()` 和 `npu_direct_panel_pack_compact_a()` 查询并生成。常量 B 已经由编译器完成 K/N 补零和 Direct 分组重排，Runtime 直接搬运。兼容 `DIRECT_GEMM` 完成且 C 面板回写后，运行函数先同步该面板，再还原为行主序输出，最后复制到 TVM 的 `DLTensor`。自然 packed INT4 的 M=1 计划不生成面板记录：输入直接别名为紧凑 A，Matrix 把每个 16 列 C tile 写成连续 64B，后继 Complex 或 NPU DMA 在设备侧消费，无 CPU A pack 或 C restore。应用仍传入普通逻辑张量，不应自行修改 work 区域。

程序退出或设备不再使用时调用：

```c
npu_tvm_runtime_unregister_platform();
```

注册函数复制平台记录，但不接管 `npu_driver_t`、`context` 或 DMA 内存的所有权。应用必须保证这些对象在 NPU 调用期间持续有效。

## 8. 功能位操作码

驱动枚举包含以下带功能位的编码：

```c
NPU_DRV_OPCODE_DMA_GATHER_ND  /* 11 */
NPU_DRV_OPCODE_DMA_SCATTER_ND /* 45 */
NPU_DRV_OPCODE_COMPLEX_ROPE   /* 29 */
NPU_DRV_OPCODE_COMPLEX_I2F    /* 31 */
```

当前设备开启 `DMA_GATHER_ND`、`DMA_SCATTER_ND`、`COMPLEX_ROPE` 和
`COMPLEX_I2F`。`VSTAT=30`，`VADD_RESCALE=32`，`VMUL_RESCALE=36`，`VREQUANTIZE=37`。

## 9. 构建与测试

```bash
cd driver
make clean
make test
make example
```

完整编译器组合：

```bash
make clean
make regress
```

`make regress` 使用 GCC、Clang、AddressSanitizer 和 UndefinedBehaviorSanitizer。编译选项包含 `-Wall -Wextra -Werror -Wpedantic`，警告会使测试失败。
