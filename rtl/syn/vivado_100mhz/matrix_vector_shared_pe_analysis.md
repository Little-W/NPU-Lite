# Matrix 与 Vector 共享多精度 MAC PE 的设计分析

## 1. 分析对象与结论

本文检查当前 Matrix、Vector、任务调度器、顶层连接和 L1 Buffer，并给出 Matrix 与 Vector 物理合并、共享多精度 MAC PE 的建议结构。检查对象以当前 RTL 中的下列文件为主：

- `rtl/engines/npu_matrix_engine.sv`
- `rtl/engines/npu_matrix_scalar_engine.sv`
- `rtl/engines/npu_matrix_outer_engine.sv`
- `rtl/engines/npu_matrix_multi_dtype_outer_engine.sv`
- `rtl/engines/npu_matrix_multi_precision_group.sv`
- `rtl/engines/npu_vector_engine.sv`
- `rtl/engines/npu_vector_packed_mul.sv`
- `rtl/control/npu_task_scheduler.sv`
- `rtl/top/npu_single_core_top.sv`
- `rtl/memory/npu_l1buf.sv`

建议保留 Matrix 和 Vector 的两组任务握手及两组完成握手，在其下方加入 `npu_matrix_vector_engine`。对任务调度器而言，Matrix 和 Vector 仍是两个可独立调度的执行类别；在物理结构中，两者共享乘法阵列、乘积重组流水和乘加流水，非乘法类 Vector 指令继续由轻量整数 ALU 执行。

建议的主要结果如下：

1. Matrix 与 Vector 的外部指令编号、描述符格式、完成状态和软件调用方式保持不变。
2. `VMUL_I` 和 `VFMA_I` 使用共享 PE；其余 Vector 指令不占用 PE。
3. Matrix 的 `GEMM`、`BMM`、`GEMM_ACCUM` 和 `GEMM_ACCUM_HOLD` 使用共享 PE；两个清零指令不占用 PE。
4. Matrix 累加寄存器、局部部分和 RAM、Vector 结果后处理和轻量整数 ALU 分开保留，避免共享 PE 被比较、选择或写回操作长期占住。
5. 乘法流水、部分和更新、输出重标度和 L1 写回采用解耦队列。PE 计算下一个 K 分块时，累加流水可以处理前一个 PE 结果，写回流水可以提交更早完成的输出分块。
6. Matrix 和 Vector 的 L1 请求先在合并模块内部仲裁，再连接到一个 L1 客户端端口。响应按请求顺序携带内部来源标签，分别送回 Matrix 或 Vector 前端。
7. Matrix 到 Vector 的数据旁路采用带 L1 beat 地址标签的写穿缓存。命中时 Vector 直接读取缓存；未命中时照常读取 L1，因此不改变软件可见结果。

## 2. 当前外部接口

### 2.1 Matrix 与 Vector 任务接口

当前任务调度器分别给 Matrix 和 Vector 提供下列信号：

| 信号 | 位宽 | 方向 | 作用 |
|---|---:|---|---|
| `task_valid` | 1 | Scheduler → Engine | 当前任务有效 |
| `task_ready` | 1 | Engine → Scheduler | Engine 可以接收任务 |
| `opcode` | 8 | Scheduler → Engine | 展开后的操作码 |
| `command_id` | 12 | Scheduler → Engine | 完成信息使用的命令编号 |
| `desc` | 2048 | Scheduler → Engine | 内联描述符 |
| `done_valid` | 1 | Engine → Scheduler | 完成信息有效 |
| `done_ready` | 1 | Scheduler → Engine | Scheduler 可以接收完成信息 |
| `done_status` | 8 | Engine → Scheduler | 成功或错误状态 |
| `done_fault_addr` | 48 | Engine → Scheduler | 出错访问地址 |
| `done_progress` | 64 | Engine → Scheduler | 已处理元素数 |

任务调度器内部为 Matrix 和 Vector 分别保留 active 状态。Matrix 还有一项已解码任务寄存，可在当前 Matrix 任务执行期间预取下一条 Matrix 任务；Vector 只在 Vector 当前空闲时装入新的 Vector 任务。

合并模块不应把上述接口改成一组任务端口。保留两组端口有三个直接好处：

- 软件与指令格式不变；
- Scheduler 的 Event、等待关系和完成记录不需要重新定义；
- Vector 轻量整数 ALU 可以在 Matrix 占用 PE 时继续工作。

### 2.2 L1 请求接口

Matrix 和 Vector 当前各有一组 L1 客户端信号：

| 信号 | 位宽 | 方向 | 作用 |
|---|---:|---|---|
| `l1_req_valid` | 1 | Engine → L1 | 请求有效 |
| `l1_req_ready` | 1 | L1 → Engine | 请求被接收 |
| `l1_req_write` | 1 | Engine → L1 | 1 表示写，0 表示读 |
| `l1_req_addr` | 20 | Engine → L1 | 1 MiB L1 内的字节地址 |
| `l1_req_wdata` | 64 | Engine → L1 | 写数据 |
| `l1_req_wstrb` | 8 | Engine → L1 | 每个字节的写使能 |
| `l1_rsp_valid` | 1 | L1 → Engine | 响应有效 |
| `l1_rsp_ready` | 1 | Engine → L1 | Engine 接收响应 |
| `l1_rsp_rdata` | 64 | L1 → Engine | 读数据 |
| `l1_rsp_status` | 3 | L1 → Engine | 正常、地址错误或协议错误 |

虽然 L1 由 16 个 64 位 Bank 组成，当前 `npu_l1buf` 的请求入口每周期从全部客户端中选择一个请求，然后送入寄存请求级和完成级。因此，Matrix 与 Vector 保留两个顶层 L1 客户端并不会让两者在同一周期各提交一次 L1 请求。

物理合并后可在 `npu_matrix_vector_engine` 内加入两个虚拟请求端口和一个真实 L1 端口。内部仲裁器记录每个已接收请求的来源、请求类别和上下文编号。L1 响应保持请求顺序，响应标签 FIFO 也按相同顺序弹出。

推荐的内部请求标签至少包含：

| 字段 | 建议位宽 | 说明 |
|---|---:|---|
| `owner` | 1 | Matrix 或 Vector |
| `context` | 2 | 当前前端使用的操作数、输出或写回上下文 |
| `kind` | 3 | A、B、C、mask、bias、参数或 RMW |
| `lane` | 5 | beat 内元素编号或输出 lane |
| `last` | 1 | 当前小段的最后一次请求 |

若合并初期希望减少改动，也可以先保留两个 L1 客户端，只共享 PE。待共享 PE 功能回归完成后，再把 L1 入口合并。这样可以把算术改动与存储请求改动分开验证。

## 3. 指令与数据类型盘点

### 3.1 Matrix 指令

| 操作码 | 指令 | 主要工作 | 是否需要 PE |
|---:|---|---|---|
| `0x40` | `GEMM` | 一组矩阵乘法，可包含 bias、残差、ReLU 和输出整数缩放 | 是 |
| `0x41` | `BMM` | 多组矩阵乘法，每组使用描述符给出的批次步长 | 是 |
| `0x42` | `GEMM_ACCUM` | 计算乘积并与已有 INT32 部分和相加；局部部分和有效时也负责最终提交 | 是 |
| `0x43` | `GEMM_ZERO` | 将 L1 中的 INT32 输出区域写零 | 否 |
| `0x44` | `GEMM_ZERO_LOCAL` | 建立局部部分和元数据并把局部状态设为空 | 否 |
| `0x45` | `GEMM_ACCUM_HOLD` | 计算乘积并保存在片内部分和 RAM，暂不写回 L1 | 是 |

Matrix 的软件可见乘法组合为：

- INT4 × INT4；
- INT8 × INT4；
- INT8 × INT8；
- INT16 × INT16。

累加结果使用 INT32 定义。当前多个 RTL 路径在内部使用 64 位寄存器保存累加值，写 INT32 时执行饱和处理。最终输出还可以写成 INT4、INT8 或 INT16，但这属于输出整数缩放、舍入、限幅和写回，不需要占用乘法阵列，只有乘数重标度需要乘法资源。

当前活动结构中，`npu_matrix_engine` 先判断任务是否满足外积快速路径条件。严格匹配的 INT8 任务、局部部分和指令进入 `npu_matrix_outer_engine`，其余功能由 `npu_matrix_scalar_engine` 完成。标量路径覆盖 BMM、转置、bias、残差、不同舍入方式以及较广的描述符组合，但每次只计算一个输出元素的一项乘积。

新加入的多精度外积单元采用四个 arithmetic group。每组包含 16 个 4×4 基础乘法器，四组共 64 个基础乘法器。每组可以在一次请求中完成：

- 1 个 INT16 × INT16 逻辑乘积；
- 4 个 INT8 × INT8 逻辑乘积；
- 16 个 INT4 × INT4 逻辑乘积。

该结构目前对等宽操作数最直接。为了完全替代标量乘法器，还必须覆盖 INT8 × INT4。建议让 PE 请求分别携带 `dtype_a` 和 `dtype_b`，并增加 INT8 × INT4 的数字分解方式。每个 INT8 × INT4 逻辑乘积需要两个 4×4 基础乘法，16 个基础乘法器可并行得到 8 个逻辑乘积。

### 3.2 Vector 指令

| 操作码 | 指令 | 计算 | 推荐执行单元 |
|---:|---|---|---|
| `0x60` | `VADD_I` | `dst = src0 + src1` | 轻量加法器 |
| `0x61` | `VSUB_I` | `dst = src0 - src1` | 轻量加法器 |
| `0x62` | `VMUL_I` | `dst = src0 × src1` | 共享 PE |
| `0x63` | `VFMA_I` | `dst = src0 × src1 + src2` | 共享 PE + Vector 后加法器 |
| `0x64` | `VMAX_I` | 取两个输入中的较大值 | 比较器与选择器 |
| `0x65` | `VMIN_I` | 取两个输入中的较小值 | 比较器与选择器 |
| `0x66` | `VCMP_I` | 按 EQ、NE、LT、LE、GT、GE 比较，输出 0 或 1 | 比较器 |
| `0x67` | `VSEL_I` | mask 为真时选 src1，否则选 src0 | 选择器 |
| `0x68` | `VCLAMP_I` | 将 src0 限制在 scalar0 到 scalar1 之间 | 两级比较与选择 |
| `0x69` | `VRELU_I` | 负数写零，非负数保持 | 符号检查与选择 |

因此，真正需要共享 PE 的 Vector 指令只有 `VMUL_I` 和 `VFMA_I`。把 ADD、SUB、MAX、MIN、CMP、SELECT、CLAMP 和 ReLU 也送入 PE，会增加请求等待时间，还会让 Matrix 的乘法吞吐受简单整数操作影响。

Vector 的非乘法指令支持 INT4、INT8、INT16 和 INT32，具体限制如下：

- ADD、SUB、MAX、MIN、SELECT：两个输入和输出的数据类型相同；
- CMP：两个输入类型相同，输出为 INT8 的 0 或 1；
- CLAMP、ReLU：输入和输出类型相同；
- 所有指令都支持逐元素 mask；mask 为 INT8，每个元素用 0 或非 0 表示假或真；
- 广播支持普通访问、标量、每行一个值和每个特征一个值；
- INT4 输出从低半字节开始，写回需要先读原 64 位 beat，再更新目标半字节。

Vector 乘法的外部支持组合为：

- INT4 × INT4；
- INT4 × INT8；
- INT8 × INT4；
- INT8 × INT8；
- INT16 × INT16。

乘法和乘加的输出为 INT32，`VFMA_I` 的第三个输入也是 INT32。当前 Vector 快速路径只处理等宽、连续、无 mask、无广播的 `VMUL_I`。其他乘法组合走逐元素路径。共享 PE 必须保留混合 INT4/INT8 组合，不能只接受等宽输入。

### 3.3 当前重复的乘法硬件

当前源码中存在以下算术资源：

1. 多精度 Matrix group：每组 16 个 4×4 基础乘法器；
2. 多精度 Matrix 外积单元：四个 group，共 64 个 4×4 基础乘法器；
3. Vector packed multiply：另外 16 个 4×4 基础乘法器；
4. 旧 INT8 外积路径：8 个 INT8 乘法；
5. Matrix 标量路径：一个 INT16 级乘法；
6. Vector 逐元素路径：一个 16×32 级乘法表达式。

若这些路径同时进入顶层综合网表，面积会明显增加。建议使共享 PE 成为 Matrix 与 Vector 的乘法执行点，标量兼容路径也通过 PE 微操作完成。兼容路径可以降低并行 lane 数，但不应再例化另一套宽乘法器。

## 4. 推荐模块结构

```text
Matrix task ──> Matrix Frontend ──┐
                                  │
Vector task ──> Vector Frontend ──┼──> PE Request Arbiter
                                  │           │
                                  │           v
                                  │   Shared Multi-Precision MAC PE
                                  │      P0: operand pack
                                  │      P1: 4x4 products
                                  │      P2: product rebuild
                                  │      P3: contribution add
                                  │           │
                                  │      tagged response
                                  │           │
                 ┌────────────────┴───────────┴──────────────┐
                 v                                           v
        Matrix Accumulator                         Vector Post ALU
        local psum RAM                             FMA add/clip
        output scale/write                         light integer ALU
                 │                                           │
                 └──────────────> L1 Request Arbiter <────────┘
                                      │
                                      v
                               64-bit L1 client
```

### 4.1 `npu_matrix_vector_engine`

该模块保留两组任务输入、两组完成输出，并包含以下子模块：

- `npu_matrix_frontend`
- `npu_vector_frontend`
- `npu_shared_mp_mac`
- `npu_matrix_accumulator`
- `npu_vector_light_alu`
- `npu_vector_post_alu`
- `npu_mv_l1_arbiter`
- `npu_mv_bypass_cache`

Matrix 和 Vector 前端分别保存描述符、循环计数器、地址生成状态和错误信息。共享模块只接收已经打包的 PE 请求，不直接读取 2048 位描述符，可减少大扇出。

### 4.2 `npu_shared_mp_mac`

建议使用四个 PE group，每组含 16 个 4×4 基础乘法器。PE 请求建议包含：

| 字段 | 作用 |
|---|---|
| `owner` | Matrix 或 Vector |
| `tag` | 返回结果对应的任务内编号 |
| `group_mask` | 本次使用的 group |
| `dtype_a`、`dtype_b` | 两个输入各自的数据类型 |
| `operand_a[3:0]` | 四组 64 位打包输入 |
| `operand_b[3:0]` | 四组 64 位打包输入 |
| `lane_mask[3:0]` | 各组内有效逻辑 lane |
| `mode` | 普通乘积、Matrix 贡献值或 Vector FMA 乘积 |

返回值包含 `owner`、`tag`、有效 lane 和每个 lane 的有符号乘积或贡献值。`valid/ready` 必须贯穿全部流水级，以便部分和 RAM 或 Vector 后处理发生停顿时让 PE 安全暂停。

建议的流水为：

1. P0：锁存请求并生成 4×4 数字片；
2. P1：基础乘法；
3. P2：按 INT4、INT8、INT16 或 INT8×INT4 方式重组；
4. P3：对同一输出元素的 K 子项执行分级求和；
5. P4：形成带标签的结果，送入 Matrix contribution FIFO 或 Vector product FIFO。

P3 不直接访问 L1，也不直接写最终 C。这样，PE 不会因为 L1 响应等待而停止较长时间。

### 4.3 PE 仲裁

推荐先采用整组请求仲裁：

- Matrix 请求可使用四个 group；
- Vector 乘法按一个或多个 group 打包；
- 同一周期选择 Matrix 或 Vector 的一个请求；
- 使用轮转状态避免独立 Vector 任务长期等待；
- Matrix contribution FIFO 接近满时停止接收 Matrix 请求；
- Vector product FIFO 接近满时停止接收 Vector 请求。

整组仲裁功能清晰，适合作为第一版。功能稳定后，可以按 `group_mask` 分配空闲 group：

- Matrix 尾部行、尾部列未使用的 group 可接收 Vector 乘法；
- 两个来源在同一周期共同发出时，P0 生成组合后的四组输入；
- P4 按每个 group 的 owner 和 tag 分开发送结果。

按 group 分配可以提高尾部计算时的利用率，但验证状态数明显增加，不建议与首次物理合并同时完成。

### 4.4 Matrix 累加与提交

共享 PE 后，Matrix 仍需要自己的累加存储。建议把 Matrix 处理拆成三个并行部分：

1. Operand Loader：从 L1 读取 A、B 分块，写入 A/B 小缓存；
2. PE Issue：从 A/B 小缓存打包请求，持续送入共享 PE；
3. Accumulate/Commit：接收 PE contribution，更新输出累加项，并处理局部部分和、输出整数缩放和写回。

PE 返回结果先进入 4～8 项 contribution FIFO。累加级每周期处理一个带输出索引的 contribution。若连续两个 contribution 更新同一累加项，使用写后读前递转发，避免等待寄存器文件或 RAM 的读延迟。

输出分块使用 ping-pong 上下文：

- 上下文 A 接收当前分块的 PE 结果；
- 上下文 B 对上一个分块执行 bias、残差、ReLU、输出整数缩放和 L1 写回；
- B 完成后，两者交换用途。

这样，GEMM 的乘法计算可与早先分块的部分和更新和写回同时进行。

局部部分和 RAM 建议继续保持 64×64×32 bit 的有效容量。`GEMM_ZERO_LOCAL` 只更新形状、C 地址、行步长和 generation，不逐项写零。第一次 `GEMM_ACCUM_HOLD` 通过 `has_data=0` 把旧 RAM 内容视为零，随后写入新的 INT32 部分和。后续 HOLD 从 RAM 读取、与 PE 结果相加并写回。最终 `GEMM_ACCUM` 读取 RAM、加入最后一段 PE 结果并提交到 C。

为了让计算与部分和更新重叠，部分和 RAM 应使用以下任一种结构：

- 真双端口 BRAM：一个端口供累加流水读写，另一个端口供提交流水读取；
- 两个交错 Bank：按输出索引低位选择 Bank，每个 Bank 使用简单双端口 BRAM；
- contribution FIFO 加写后读前递转发：当同一地址尚未写回时直接使用流水中的新值。

### 4.5 Vector 前端和后处理

Vector 前端分为两条内部路径：

- Light 路径：ADD、SUB、MAX、MIN、CMP、SELECT、CLAMP、ReLU；
- PE 路径：MUL、FMA。

Light 路径至少保留一个 64 位加减器、两个 64 位比较器、选择器和数据类型限幅逻辑。它与 Matrix PE 可并行工作，只与 Matrix 竞争 L1 请求。

PE 路径负责把连续元素打包成共享 PE 请求。对普通连续数据，每个 64 位输入 beat 含：

- 16 个 INT4；
- 8 个 INT8；
- 4 个 INT16。

对于广播、mask、非连续步长或混合 INT4/INT8，前端可以先使用元素收集寄存器形成一组 PE 输入。这样仍使用共享 PE，只是装载周期较多。`VFMA_I` 的 INT32 src2 不进入基础乘法器，PE 返回乘积后由 Vector Post ALU 加上 src2，再执行溢出处理。

### 4.6 L1 仲裁与响应分发

内部 L1 仲裁器至少面对以下来源：

- Matrix A/B 装载；
- Matrix C 或局部参数读取；
- Matrix C 写回；
- Vector mask、src0、src1、src2 读取；
- Vector RMW 读取；
- Vector 写回。

推荐规则如下：

1. 已发出但未完成的 RMW 写回具有较高优先级，缩短读与写之间的间隔；
2. Matrix 和 Vector 主来源使用轮转；
3. Matrix A/B Loader 的小缓存接近空时提高其权重；
4. Matrix Commit FIFO 接近满时提高 C 写回权重；
5. 每个被接收的请求都写入响应标签 FIFO；
6. 响应只送到 FIFO 头部指定的来源，该来源未准备好时对 L1 拉低 `rsp_ready`。

由于当前 L1 每周期接收一个客户端请求，内部合并不会减少理论请求吞吐。它可以减少一组顶层客户端选择数据和响应寄存，同时让旁路命中在进入 L1 仲裁前被处理。

## 5. 内部数据旁路

### 5.1 局部部分和

`GEMM_ZERO_LOCAL`、一个或多个 `GEMM_ACCUM_HOLD`、最后一个 `GEMM_ACCUM` 已经构成最有价值的 Matrix 内部数据旁路。中间 INT32 部分和停留在片内 RAM，不在每个 K 分块后写 L1，也不需要下一条指令再从 L1 读回。

合并设计必须继续检查以下信息完全一致：

- C 的 L1 地址；
- M、N；
- C 行步长；
- C 数据类型和存储格式；
- generation 与 `has_data` 状态。

任一项不一致时应返回描述符错误并清除局部部分和有效状态，不能把旧任务的数据加入新任务。

### 5.2 Matrix 到 Vector 的写穿缓存

建议在 Matrix 写回与 L1 仲裁之间加入 8～32 项的全相联写穿缓存。每项保存：

- 20 位 beat 地址；
- 64 位数据；
- 8 位有效字节；
- 任务 generation；
- 有效位和替换年龄。

Matrix 每次成功生成 C 写数据时同时更新缓存并提交 L1。Vector 发起 src0、src1 或 src2 读取时先查缓存：

- 所需字节全部有效：直接返回缓存数据，不访问 L1；
- 只命中部分字节：与 L1 读出的 beat 合并；
- 未命中：正常访问 L1。

写穿方式确保缓存失效或容量不足时仍能得到正确结果。若编译器把大矩阵拆成较小输出块，并让后续 Vector 指令按块消费，缓存命中率会明显高于整层完成后再处理。

旁路命中不能绕过 Event 等待关系。Scheduler 仍决定任务何时可以开始；旁路只改变已就绪任务的数据来源。

## 6. 冒险处理

### 6.1 PE 所有权

PE 请求和响应都带 owner 与 tag。任一任务完成或出错前，必须满足：

- 该任务的 PE 请求已全部停止；
- 流水中的该任务响应已全部接收或丢弃；
- contribution/product FIFO 中不再有该任务条目；
- 该任务的写回响应已处理。

软复位或 abort 时增加 generation。旧 generation 的 PE 响应、L1 响应和旁路缓存项到达后直接丢弃，避免污染新任务。

### 6.2 累加读写冲突

Matrix contribution 可能连续更新同一输出项。推荐维护两级转发比较：

- 当前写回地址与下一项读地址相同：使用当前写回数据；
- 前一级流水地址与下一项读地址相同：使用前一级新数据；
- 其他情况读取累加 RAM。

若 BRAM 读延迟为一周期，地址、lane mask、dtype、last_k 和 task tag 必须与读数据同周期对齐。

### 6.3 L1 地址别名

Matrix 与 Vector 可以被 Scheduler 同时标记为运行。软件应使用 Event 和顺序标志描述真正的数据依赖；硬件旁路不能假设不同命令的地址一定不重叠。

内部 L1 仲裁器保持请求顺序，但对两个任务的任意地址重叠不做自动排序。若需要硬件检测，可在任务接收时比较描述符给出的主要区域，检测到不受 Event 保护的明显写读重叠时返回地址重叠状态。该功能应作为可选检查，避免把合法的原地 Vector 操作拒绝。

## 7. 推荐实施次序

### 第一步：建立共享 PE 独立接口

- 把多精度基础乘法、乘积重组和分级求和提取为 `npu_shared_mp_mac`；
- 支持 INT4×INT4、INT4×INT8、INT8×INT4、INT8×INT8、INT16×INT16；
- 加入 owner、tag、group mask 和反压；
- Matrix 与 Vector 原有控制状态机暂时不合并，只把乘法请求接到共享 PE。

### 第二步：合并物理外壳

- 新建 `npu_matrix_vector_engine`；
- 保留两组 Scheduler 任务与完成接口；
- 保留 Matrix、Vector 两个活动上下文；
- 删除旧 INT8 乘法阵列、Vector packed multiply 乘法阵列以及标量宽乘法的活动例化。

### 第三步：累加和提交解耦

- 加入 Matrix contribution FIFO；
- 加入 ping-pong 输出上下文；
- 让 PE、部分和更新、输出处理和写回可以同时处于工作状态；
- 对相同累加地址加入递转发。

### 第四步：合并 L1 入口

- 加入虚拟请求仲裁和响应标签 FIFO；
- 顶层将 Matrix、Vector 的两个 L1 客户端槽改成一个；
- 检查所有 L1 响应错误都返回到正确任务。

### 第五步：加入写穿缓存

- 先支持完整 64 位 beat 命中；
- 再支持部分字节合并和 INT4 RMW；
- 编译器按输出块安排 Matrix 与 Vector，提升命中次数。

## 8. 验证矩阵

### 8.1 PE 单元测试

| 类别 | 检查内容 |
|---|---|
| INT4 | `-8、-1、0、1、7` 的组合及随机向量 |
| INT8 | `-128、-1、0、1、127` 的组合及随机向量 |
| INT16 | `-32768、-1、0、1、32767` 的组合及随机向量 |
| 混合宽度 | INT4×INT8、INT8×INT4，检查符号扩展 |
| 多 lane | 每个 lane 使用不同符号和幅值，检查 lane 间进位互不影响 |
| 流水 | 连续请求、间断请求、输出反压、复位时有在途请求 |
| 标签 | Matrix 与 Vector 请求交错，返回 owner 和 tag 正确 |

### 8.2 Matrix 指令测试

每条乘法指令至少覆盖：

- M、N、K 分别为 1、小于分块、等于分块、比分块多 1；
- K 不是 16 的整数倍；
- M 或 N 为 64 的局部部分和最大形状；
- INT4×INT4、INT8×INT4、INT8×INT8、INT16×INT16；
- B 的 tiled 存储格式；
- BMM 的多个 batch；
- bias、残差、ReLU、输出整数缩放、不同舍入方式；
- L1 请求停顿、响应停顿和错误响应；
- `ZERO_LOCAL → HOLD → HOLD → ACCUM`；
- C 地址、M、N 或行步长不一致时局部部分和失效；
- contribution FIFO 满时 PE 正确停顿；
- 一个分块写回时下一个分块继续进入 PE。

### 8.3 Vector 指令测试

| 指令组 | 数据类型与功能 |
|---|---|
| ADD、SUB | INT4、INT8、INT16、INT32；饱和、报错、回绕 |
| MUL、FMA | 五种允许的乘法组合；FMA 的 INT32 src2 |
| MAX、MIN | 正数、负数、相等值 |
| CMP | EQ、NE、LT、LE、GT、GE，输出 INT8 0/1 |
| SELECT | mask 为 0 和非 0，两个输入均检查 |
| CLAMP | 小于下限、区间内、大于上限 |
| ReLU | 最小负数、-1、0、正数 |
| 通用访问 | 四种广播、mask、尾部 `valid_length`、非连续步长 |
| INT4 写回 | 低半字节和高半字节相邻元素，确认另一个半字节保持 |

### 8.4 并发与仲裁测试

1. Matrix GEMM 与 Vector ADD 同时运行，Vector 不等待 PE；
2. Matrix GEMM 与 Vector MUL 同时申请 PE，检查轮转与任务编号；
3. Vector MUL 输出反压时 Matrix 仍可使用可用 PE 时段；
4. Matrix contribution FIFO 接近满时 Vector PE 请求仍可前进；
5. Matrix 和 Vector 同时请求 L1，长期运行后两者都有请求被接收；
6. 两个任务分别发生 L1 错误，错误地址和状态回到正确完成端口；
7. abort、软复位发生在 PE、L1 读取、RMW 或写回阶段；
8. Matrix 完成与 Vector 完成同周期出现时，Scheduler 两组完成信息均正确记录。

### 8.5 旁路测试

- Matrix 写回后 Vector src0 完整 beat 命中；
- src1、src2 命中；
- 部分字节写使能后与 L1 原数据合并；
- 缓存容量不足和替换后从 L1 读取；
- 相同地址由新 generation 重写；
- Matrix 任务失败时不发布错误数据；
- Vector 原地写回时缓存内容更新；
- 开启和关闭旁路时最终 L1 数据逐字节一致。

### 8.6 端到端回归

建议至少运行：

- Transformer；
- RNN；
- GRU；
- LSTM；
- CNN 的 img2col 路径；
- 大参数量、大矩阵 Transformer；
- 有限 L1 的多次 DMA 装载与分块执行。

每个用例比较编译器输出、C model、RTL 的指令数、完成状态、输出摘要和逐元素结果。大矩阵用例还应记录 PE 有效请求周期、PE 空闲周期、Matrix contribution FIFO 停顿周期、L1 等待周期、旁路命中次数和总周期数。

## 9. 验收条件

功能方面：

- 外部 Matrix、Vector 指令和描述符保持兼容；
- 所有原有功能测试通过；
- 新增混合 INT4/INT8、INT16 和并发测试通过；
- C model 与 RTL 的整数结果符合相同的饱和、舍入和回绕规则；
- abort、软复位和错误返回不会留下可被后续任务使用的旧状态。

性能方面：

- Matrix 乘法、部分和更新和更早分块写回存在可观测的并行周期；
- Vector 轻量整数指令不因 Matrix 占用 PE而停止计算；
- Matrix 与 Vector 竞争 PE 和 L1 时不会长期得不到服务；
- 大矩阵测试的 PE 有效周期比例高于合并前结构；
- 局部部分和序列不产生中间 L1 C 读写。

资源方面：

- 顶层综合网表中只保留一套共享多精度基础乘法阵列；
- 旧 INT8 外积乘法、Vector packed multiply 的独立乘法阵列和标量宽乘法不再成为活动实例；
- 局部部分和 RAM 使用 BRAM；
- 合并后分别记录 Matrix/Vector 合并模块、共享 PE、调度器和 L1 Buffer 的 LUT、FF、BRAM、DSP 结果。

