# Matrix 与 Vector 合并执行单元及共享多精度 MAC PE（历史记录）

> [!warning] 历史数据说明
> 本文正文与各项数值来自删除 INT4 支持前的 RTL 快照。正文中出现的 INT4、混合输入或半字节地址只用于说明当时被测版本，不表示当前支持能力。当前软件可见张量类型为 INT8、INT16 和 INT32；dtype 0 为保留编码，硬件与软件均拒绝使用。Matrix 仅接受同类型的 INT8×INT8 或 INT16×INT16 输入。内部 4×4 基础乘法器继续用于组合较宽的整数乘法，不属于软件可选的 INT4 张量类型。
> 本文记录的是 Scalar Matrix 与 Vector MUL/FMA 共用乘法资源的历史结构。正文中的“当前 RTL”均指该历史快照，不表示独立 Scalar Matrix MAC 与 Vector Multiply Unit 的仓库设计；现行结构与性能对比见《访存调度优化与计算单元利用率优化》5.4 节。

> 本文的结构说明按当前 RTL 中的可配置阵列实现编写。第 11 节保留 RTL 提交 `4931d13` 的综合记录，对应当时的 4-group 配置，不代表默认 16×16 基础乘法器阵列的面积及时序。

## 1. 设计结论

当前 RTL 使用 `npu_matrix_vector_engine` 承载 Matrix 与 Integer Vector 任务。TaskScheduler 仍把二者视为不同任务类别，分别保留提交接口、active 记录和完成接口；合并只发生在执行单元内部，不改变操作码、任务描述、软件调用方法和 Event 依赖。

合并单元的主要结构如下：

1. Matrix 侧包含两个用途不同的任务 context。
   - Outer context，也就是 context0，直接例化 `npu_matrix_multi_dtype_outer_engine`，并启用本地部分和 RAM。
   - Scalar context，也就是 context1，直接例化 `npu_matrix_scalar_engine`。
2. 两个 Matrix context 先共用 Matrix PE 路由和 Matrix L1 路由，再由 Matrix 侧与 Vector 侧共用 MAC PE 和内部存储通道。
3. `GEMM`、`BMM`、`GEMM_ACCUM` 和 `GEMM_ACCUM_HOLD` 中需要的乘法由共享 PE 执行。
4. `VMUL_I` 和 `VFMA_I` 的乘法也由共享 PE 执行。
5. Vector 的 ADD、SUB、MAX、MIN、CMP、SELECT、CLAMP 和 ReLU 由 Vector 控制器内的轻量整数 ALU 执行，不申请共享 PE。
6. Outer context 保存本地部分和状态时，普通 `GEMM` 可以在 Scalar context 中推进；Outer context 同时继续部分和累加任务。两者在 PE 或 L1 请求同时有效时仍要经过对应路由器选择。
7. Matrix 与 Vector 的 L1 请求由 `npu_mv_memory_path` 选择，并在请求进入深度为 2 的 `npu_mv_l1_request_fifo` 前记录来源。
8. L1 请求 FIFO 使用寄存式、非直通结构，按进入次序向 L1BUF 提交请求。L1 返回不经过该请求 FIFO，而是直接返回 `npu_mv_memory_path`。
9. Matrix 成功写回的 64-bit beat 可以填入 2 项内部旁路缓存。写请求被接收或进入请求 FIFO时不会提前填充；只有成功写响应返回后才允许填充。
10. TaskScheduler 保存两项 Matrix active 记录。Matrix 完成消息携带 `command_id`，Scheduler 按编号结束相应任务，不依赖完成先后次序。

## 2. 当前 RTL 层次

```mermaid
%%{init: {"flowchart": {"useMaxWidth": true, "nodeSpacing": 18, "rankSpacing": 24}, "themeVariables": {"fontSize": "13px"}}}%%
flowchart TB
    TS["TaskScheduler<br/>2 项 Matrix active<br/>1 项 Vector active"]

    subgraph MVE["npu_matrix_vector_engine"]
        direction TB

        subgraph MDC["npu_matrix_dual_context"]
            direction LR
            DISP["npu_matrix_context_dispatch<br/>任务选择 / 完成选择"]
            OUTER["context0：Outer<br/>npu_matrix_multi_dtype_outer_engine<br/>本地部分和 RAM"]
            SCALAR["context1：Scalar<br/>npu_matrix_scalar_engine"]
            MPR["npu_matrix_context_pe_router<br/>PE owner FIFO"]
            MLR["npu_matrix_context_l1_router<br/>L1 owner FIFO"]
            DISP --> OUTER
            DISP --> SCALAR
            OUTER --> MPR
            SCALAR --> MPR
            OUTER --> MLR
            SCALAR --> MLR
        end

        VEC["npu_vector_engine<br/>轻量整数 ALU<br/>MUL/FMA 请求生成"]
        MACARB["npu_mv_shared_mac<br/>Matrix / Vector 轮转"]
        PE["npu_shared_mac_pe_array<br/>BASE_MUL_ROWS × BASE_MUL_COLS<br/>默认 16×16 个 4-bit 基础乘法器<br/>每 4×4 个组成 1 group，共 16 groups"]
        MEM["npu_mv_memory_path<br/>Matrix / Vector L1 选择<br/>owner FIFO + 2 项旁路缓存"]
        REQFIFO["npu_mv_l1_request_fifo<br/>DEPTH=2，非直通<br/>93-bit 请求"]

        MPR -->|"Matrix PE 请求"| MACARB
        VEC -->|"Vector MUL/FMA 请求"| MACARB
        MACARB --> PE
        PE --> MACARB
        MACARB -->|"Matrix PE 返回"| MPR
        MACARB -->|"Vector PE 返回"| VEC

        MLR -->|"Matrix L1 请求"| MEM
        VEC -->|"Vector L1 请求"| MEM
        MEM -->|"Matrix L1 返回"| MLR
        MEM -->|"Vector L1 返回或旁路命中"| VEC
        MEM -->|"FIFO 输入握手时已记录 owner"| REQFIFO
    end

    L1["L1BUF Controller<br/>64-bit 客户端端口"]
    TS -->|"Matrix Task"| DISP
    TS -->|"Vector Task"| VEC
    DISP -->|"Matrix done + command_id"| TS
    VEC -->|"Vector done"| TS
    REQFIFO -->|"按进入次序提交请求"| L1
    L1 -->|"返回直接进入 memory path"| MEM
```

图中两条返回路径需要分别理解：

- PE 返回先进入 `npu_mv_shared_mac`，再按 Matrix 或 Vector 来源分发；Matrix 返回还要由 `npu_matrix_context_pe_router` 送回 Outer 或 Scalar context。
- L1 返回不进入 `npu_mv_l1_request_fifo`。L1BUF 直接把响应送到 `npu_mv_memory_path`，该模块读取先前保存的 owner，再把响应送回 Matrix 或 Vector。Matrix 响应随后由 Matrix L1 路由送回正确的 context。

### 2.1 子模块职责

| RTL 模块 | 主要职责 |
| --- | --- |
| `npu_matrix_vector_engine` | 合并执行单元顶层；连接双 Matrix context、Vector 控制器、共享 PE、内部存储通道和 L1 请求 FIFO；向 L1BUF 暴露一组 64-bit 客户端端口 |
| `npu_matrix_dual_context` | 直接例化 Outer context 与 Scalar context；组合任务选择、完成选择、PE 请求路由和 L1 请求路由 |
| `npu_matrix_multi_dtype_outer_engine` | 执行支持的外积型 Matrix 任务；保存本地部分和 RAM、有效状态及相关元数据；通过 `task_supported_o` 报告当前任务是否可由 Outer 路径处理 |
| `npu_matrix_scalar_engine` | 执行 Scalar 路径支持的 Matrix 任务，包括 Outer 不接收的普通 Matrix 任务 |
| `npu_matrix_context_dispatch` | 按操作码、Outer 支持结果和本地部分和状态选择 context；保存两个 `command_id`；两个完成同时有效时轮转提交 |
| `npu_matrix_context_pe_router` | 在 Outer 与 Scalar context 之间轮转选择 PE 请求；owner FIFO 保存每个已接收请求的来源，并据此分发 PE 返回 |
| `npu_matrix_context_l1_router` | 在 Outer 与 Scalar context 之间轮转选择 L1 请求；owner FIFO 保存请求来源，并据此分发 L1 返回 |
| `npu_mv_shared_mac` | 在 Matrix 与 Vector 乘法请求之间轮转；给请求标签加入来源位；统计授予、等待、冲突和空闲周期 |
| `npu_shared_mac_pe_array` | 按 `BASE_MUL_ROWS` 和 `BASE_MUL_COLS` 例化基础乘法器阵列；每 4 行×4 列组成一个 `npu_shared_mac_group`；执行多精度乘法、乘积重组和分段贡献值生成；保持标签、数据类型和 group 使能与返回对齐 |
| `npu_shared_mac_group` | 使用 4 行×4 列、共 16 个 4-bit×4-bit 基础乘法器组成多精度乘法资源，并按输入数据格式重组逻辑乘积 |
| `npu_vector_engine` | 执行 Vector 任务；轻量整数操作使用内部 ALU，MUL/FMA 生成共享 PE 请求 |
| `npu_mv_memory_path` | 选择 Matrix 或 Vector L1 请求；在 FIFO 输入握手时记录 owner；管理 Matrix 写回元数据；连接旁路缓存并处理外部写失效 |
| `npu_mv_l1_arbiter` | 选择 Matrix 或 Vector L1 请求；owner FIFO 记录已被下游接收请求的来源，并依据 FIFO 头部分发 L1 返回 |
| `npu_mv_l1_request_fifo` | 保存两项 L1 请求；使用非直通时序把内部请求与顶层 L1 ready 路径隔开；按进入次序向 L1BUF 提交 |
| `npu_mv_bypass_cache` | 在单核配置中保存 2 个 64-bit beat 的地址标签、数据和逐字节有效位 |
| `npu_matrix_psum_pipeline` | 保存一项未返回 PE 请求的 tag 与末步标志；返回到达时按数据类型更新四个 64-bit 分段累加值；最后一步产生当前输出块的部分和 |
| `npu_matrix_segmented_adder64` | 按 INT16、INT8 或 INT4 的分段宽度完成各段独立的部分和加法，不让进位跨越分段 |

## 3. 对外接口与内部请求 FIFO

### 3.1 TaskScheduler 到合并执行单元

Matrix 和 Vector 仍使用两组任务握手。TaskScheduler 可以让 Matrix 与 Vector 任务同时处于运行状态，也可以保存两个 Matrix active 记录。两组任务接口表示两类调度对象，不表示 RTL 中存在两套物理乘法资源。

| 信号组 | 位宽 | 说明 |
| --- | ---: | --- |
| `*_task_valid` / `*_task_ready` | 1 | 任务提交握手 |
| `*_opcode` | 8 | Matrix 或 Vector 操作码 |
| `*_command_id` | 12 | 任务编号 |
| `*_desc` | 2048 | 片上展开的 Task Context |
| `*_done_valid` / `*_done_ready` | 1 | 完成握手 |
| `*_done_status` | 8 | 完成状态 |
| `*_done_fault_addr` | 48 | 出错访问地址 |
| `*_done_progress` | 64 | 已成功处理的元素数 |

Matrix 还向 Scheduler 返回 `matrix_done_command_id_o[11:0]`。该编号来自任务被某个 context 接收时保存的记录。Scheduler 在两项 Matrix active 记录中查找相同编号并结束对应任务；完成先后次序可以与提交次序不同。

### 3.2 合并单元到 L1BUF

合并单元对 L1BUF 提供以下接口：

| 信号 | 位宽 | 说明 |
| --- | ---: | --- |
| `l1_req_valid_o` / `l1_req_ready_i` | 1 | 请求握手 |
| `l1_req_write_o` | 1 | 1 为写，0 为读 |
| `l1_req_addr_o` | 20 | L1 字节地址 |
| `l1_req_wdata_o` | 64 | 写数据 |
| `l1_req_wstrb_o` | 8 | 逐字节写使能 |
| `l1_rsp_valid_i` / `l1_rsp_ready_o` | 1 | 返回握手 |
| `l1_rsp_rdata_i` | 64 | 读数据 |
| `l1_rsp_status_i` | 3 | L1 访问状态 |

请求在内部依次经过：

```text
Outer / Scalar
  → Matrix L1 router
  → npu_mv_memory_path
  → npu_mv_l1_request_fifo
  → L1BUF
```

Vector 请求从 `npu_vector_engine` 进入 `npu_mv_memory_path`，再与 Matrix 请求共用请求 FIFO和顶层 L1 接口。

### 3.3 `npu_mv_l1_request_fifo`

当前顶层以 `DEPTH=2` 例化请求 FIFO。每项负载为 93 bit：

| 字段 | 位宽 |
| --- | ---: |
| `write` | 1 |
| `addr` | 20 |
| `wdata` | 64 |
| `wstrb` | 8 |
| 合计 | 93 |

FIFO 的时序属性如下：

1. `s_ready_o` 只由寄存器 `count_q` 决定。
2. `m_valid_o` 只由已保存项数决定，输出数据来自寄存器数组的队首。
3. 空 FIFO 在输入握手周期不会把输入组合直送到输出；最早在下一周期对下游显示有效请求。
4. 满 FIFO 即使同周期 `m_ready_i=1`，也不会把该 ready 组合传回 `s_ready_o`。先弹出一项后，下一周期才重新允许输入。
5. `head_q`、`tail_q` 与 `count_q` 保证请求严格按进入次序到达 L1BUF。
6. 复位时指针、计数和存储项清零，`m_valid_o=0`。

`npu_mv_memory_path` 中的 L1 仲裁器以 FIFO 输入握手作为“请求已被下游接收”。该时钟沿已经把 Matrix 或 Vector owner 写入响应 owner FIFO，随后 93-bit 请求才由请求 FIFO排队。请求 FIFO不需要再保存 owner。

L1BUF 返回顺序与请求接收顺序一致，因此响应到达时可以直接送回 `npu_mv_memory_path`，由响应 owner FIFO 的队首决定接收方。请求 FIFO只处理请求方向，不增加响应级。

## 4. Matrix 指令分配

### 4.1 分配条件

`npu_matrix_context_dispatch` 计算三个条件：

```text
outer_required =
    opcode == GEMM_ZERO_LOCAL
 || opcode == GEMM_ACCUM_HOLD
 || (opcode == GEMM_ACCUM
     && (outer_task_supported || outer_local_psum_valid))

outer_eligible =
    outer_required
 || (opcode == GEMM
     && outer_task_supported
     && !outer_local_psum_valid)

scalar_eligible = !outer_required
```

其中：

- `outer_task_supported` 表示 Outer engine 检查当前操作码、数据格式、形状和任务描述后确认可以执行。
- `outer_local_psum_valid` 表示 Outer context 中已有有效的本地部分和状态。
- `outer_required` 为 1 时，任务必须等待 Outer context。
- `outer_eligible` 与 `scalar_eligible` 同时为 1，且两个 context 都空闲并 ready 时，`next_task_context_q` 进行轮转选择。

### 4.2 各操作码的实际去向

| 操作码 | 指令 | 分配规则 |
| ---: | --- | --- |
| `0x40` | `GEMM` | Outer 支持且本地部分和无有效状态时，Outer 与 Scalar 都可接收；两者同时空闲时轮转。Outer 不支持或本地部分和有有效状态时进入 Scalar |
| `0x41` | `BMM` | 进入 Scalar |
| `0x42` | `GEMM_ACCUM` | Outer 支持当前任务，或 Outer 已有有效本地部分和状态时，固定进入 Outer；两个条件都不满足时进入 Scalar |
| `0x43` | `GEMM_ZERO` | 进入 Scalar |
| `0x44` | `GEMM_ZERO_LOCAL` | 固定进入 Outer，用于初始化本地部分和元数据与有效状态 |
| `0x45` | `GEMM_ACCUM_HOLD` | 固定进入 Outer，更新并保留本地部分和，不提交最终 C |

这组规则有两个需要特别注意的情况：

1. 普通 `GEMM` 并非固定进入某个 context。只要 Outer 支持当前任务且没有待续的本地部分和状态，Outer 与 Scalar 都可执行；两者同时可接收时采用轮转。
2. Outer 保存本地部分和状态时，普通 `GEMM` 不再进入 Outer，但 Scalar 仍可接收。因此 Outer 可以继续执行 `GEMM_ACCUM_HOLD` 或 `GEMM_ACCUM`，Scalar 同时推进普通 `GEMM`。

`0x41`、`0x43`、Outer 不支持的 `0x40`，以及未满足 Outer 条件的 `0x42` 均由 Scalar 处理。当前生产结构不是两份功能相同的 Matrix engine，也不是一份完整控制器加一份受限复制品。

## 5. Vector 指令资源

| 指令 | 计算资源 | 是否申请共享 PE |
| --- | --- | --- |
| `VADD_I`、`VSUB_I` | 轻量整数加减器 | 否 |
| `VMUL_I` | 共享 PE，返回 INT32 乘积 | 是 |
| `VFMA_I` | 共享 PE 产生乘积，Vector 后处理再加 INT32 `src2` | 是 |
| `VMAX_I`、`VMIN_I` | 比较器和选择器 | 否 |
| `VCMP_I` | 比较器，按比较类型产生 INT8 0 或 1 | 否 |
| `VSEL_I` | mask 控制的选择器 | 否 |
| `VCLAMP_I` | 两级比较与选择 | 否 |
| `VRELU_I` | 符号检查与选择 | 否 |

Matrix 占用共享 PE 时，Vector 的轻量整数操作仍可执行，但可能与 Matrix 竞争内部 L1 请求机会。Vector MUL/FMA 与 Matrix 同时申请 PE 时，由 `npu_mv_shared_mac` 轮转选择。

## 6. 共享 PE 与 Matrix 内部路由

### 6.1 多精度乘法资源

`npu_shared_mac_pe_array` 的基础乘法器行数和列数分别由 `BASE_MUL_ROWS`、`BASE_MUL_COLS` 配置。两个参数都必须是 4 的正整数倍，每 4 行×4 列、共 16 个 4-bit×4-bit 基础乘法器组成一个 `npu_shared_mac_group`。group 数按下式计算：

$$
\text{GROUP\_COUNT}
=
\frac{\text{BASE\_MUL\_ROWS}}{4}
\times
\frac{\text{BASE\_MUL\_COLS}}{4}
$$

默认 `BASE_MUL_ROWS=16`、`BASE_MUL_COLS=16`，所以阵列包含 $4\times4=16$ 个 group，也就是 256 个 4-bit×4-bit 基础乘法器。合并执行单元当前接受 4、8 或 16 个 group 的配置。每组根据 `dtype_a` 和 `dtype_b` 配置数字片、符号位和乘积重组方式：

| A 类型 | B 类型 | 每组逻辑乘积数 | 每组 64-bit 局部贡献格式 |
| --- | --- | ---: | --- |
| INT16 | INT16 | 1 | 1×64 bit |
| INT8 | INT8 | 4 | 2×32 bit |
| INT4 | INT4 | 16 | 4×16 bit |
| INT8 | INT4 | 8 | 4×16 bit |
| INT4 | INT8 | 8 | 2×32 bit |

INT16×INT16 使用 16 个 4×4 基础乘法结果重组一个 signed32 逻辑乘积，并以 signed64 形式输出贡献值。INT8×INT8 每四个基础乘法结果重组一个 signed32 逻辑乘积，每两个逻辑乘积相加形成一个 32-bit 局部贡献。INT4×INT4 形成 16 个 signed8 乘积，每四个相加形成一个 16-bit 局部贡献。两种 INT4/INT8 混合次序都形成 8 个逻辑乘积，但分组方式随输入次序改变。

PE 请求的主要字段如下：

| 字段 | 位宽 | 作用 |
| --- | ---: | --- |
| `req_client_tag` | 12 | 最高位标识 Matrix 或 Vector，其余位由请求方定义 |
| `req_elementwise` | 1 | 1 表示返回逐元素乘积，0 表示返回分段贡献值 |
| `req_dtype_a` / `req_dtype_b` | 各 2 | 两个操作数的数据类型 |
| `req_group_enable` | `GROUP_COUNT` | 指定本次有效的 group；Matrix 可使用全部 group |
| `req_operand_a` / `req_operand_b` | 各 `GROUP_COUNT×64` | 每个 group 对应一个 64-bit 打包操作数 |

因此，Matrix 请求端口随 group 数变化。默认 16-group 配置的 group 使能为 16 bit，A、B 打包操作数各为 1024 bit，分段贡献值返回端口也是 1024 bit。Vector 控制器保留 4-bit group 使能和每个操作数 256-bit 的接口，并通过适配逻辑使用共享阵列的低 4 个 group；其余 group 在 Vector 请求中保持禁用。Vector 的逐元素乘积结果接口保持 512 bit。

### 6.2 两级 PE 选择

PE 请求包含两级选择：

1. `npu_matrix_context_pe_router` 在 Outer 与 Scalar context 之间轮转，并用深度为 8 的 owner FIFO记录 Matrix 内部来源。
2. `npu_mv_shared_mac` 在 Matrix 与 Vector 请求之间轮转，并把 Matrix/Vector 来源加入请求标签。

PE 返回先根据 Matrix/Vector 标签送到对应客户端。Matrix 返回再根据 Matrix owner FIFO队首送回 Outer 或 Scalar。任一级收到没有 owner 记录的返回都会置起协议错误。

### 6.3 两级 L1 选择

L1 请求也包含两级选择：

1. `npu_matrix_context_l1_router` 在 Outer 与 Scalar context 之间轮转，并保存 Matrix 内部 owner。
2. `npu_mv_l1_arbiter` 在 Matrix 与 Vector 之间轮转，在请求进入 2 项请求 FIFO时保存 Matrix/Vector owner。

两个 context 可以处于不同阶段。例如，Outer 等待本地部分和 RAM 或写响应时，Scalar 可以准备 A/B 地址并提交请求。若二者同周期申请 Matrix L1 端口，Matrix L1 路由每周期选择一项。

## 7. 并行执行关系

### 7.1 普通 GEMM 与本地部分和任务

当 Outer 已保存有效的本地部分和状态时，调度器不会把普通 `GEMM` 送入 Outer。此时可以形成以下执行组合：

```text
Outer context：GEMM_ACCUM_HOLD 或 GEMM_ACCUM
Scalar context：普通 GEMM
```

二者可以同时保持 active，并在地址准备、L1 请求、PE 计算、部分和 RAM 访问和写回等不同阶段交错推进。PE 与 Matrix L1 端口仍是共享资源；请求冲突时每个路由器每周期选择一项。

对一个外积块，`npu_matrix_psum_pipeline` 保存一项尚未返回的 PE 请求。该请求返回并完成部分和更新前，请求槽保持不可用，因此不能把这一行为描述成 Outer context 每周期连续发出同一块的 PE 请求。

### 7.2 Matrix 与 Vector

Matrix 与 Vector 的并行关系分为两类：

- Vector 轻量整数 ALU 操作不申请共享 PE，可以与 Matrix PE 计算同时推进。
- Vector MUL/FMA 与 Matrix 共用 PE；双方同时请求时采用轮转。

两类 Vector 任务都可能访问内部 L1 通道，因此仍可能与 Matrix 发生 L1 请求竞争。

## 8. 内部旁路与写完成要求

`npu_mv_memory_path` 为已接收的 Matrix 请求保存写标志、地址、数据、strobe 和是否允许缓存填充。旁路缓存填充条件为：

```text
matrix_response_accept
&& matrix_meta_count != 0
&& head.write
&& head.fill
&& matrix_rsp_status == 0
```

因此，下列时刻都不能发布新缓存项：

- Matrix 写请求刚被 Matrix/Vector 仲裁器接收；
- Matrix 写请求刚进入 `npu_mv_l1_request_fifo`；
- Matrix 写请求刚从 FIFO送到 L1BUF，但成功响应尚未返回。

只有对应写响应被 `npu_mv_memory_path` 接收且状态为 0 时，缓存才可使用保存的地址、数据和逐字节写使能更新条目。该要求防止 Vector 读到尚未被 L1 确认的数据。

Vector 读只有在以下条件同时成立时才使用旁路：

- 请求为读；
- 缓存中对应 64-bit beat 的 8 个字节都有效；
- 没有更早送往 L1、尚未收到返回的 Vector 请求；
- 当前没有 Matrix 对相同 beat 的待接收写；
- 顶层没有报告其他 L1 客户端对相同 beat 的写风险。

Vector 写、DMA 写、L1 外部窗口写或 Complex 写会按字节使相应缓存数据失效。较新的 Matrix 写也会阻止较早待完成写在稍后响应时重新发布旧数据。

## 9. 功能时序

### 9.1 Outer 累加与 Scalar GEMM

```text
T0  Outer 已保存有效的本地部分和状态
T1  Scheduler 向 Outer 提交 GEMM_ACCUM_HOLD 或 GEMM_ACCUM
T2  Scheduler 向空闲 Scalar 提交普通 GEMM
T3  Outer 与 Scalar 分别准备 L1 或 PE 请求
T4  Matrix 内部路由对同周期冲突请求进行选择并记录 owner
T5+ 返回根据 owner 交给发出该请求的 context
Ta  Outer 更新或读取本地部分和 RAM
Tb  Scalar 同时继续地址准备、L1 访问、PE 请求或写回
Tc  两者同时申请 PE 或 L1 时，未获选择的一方保持请求
```

### 9.2 L1 请求 FIFO

下面以空 FIFO收到一个 Matrix 写请求为例：

```text
T0  memory path 选择 Matrix 写；s_valid && s_ready
    Matrix/Vector owner 与 Matrix 写回元数据在该时钟沿记录
    93-bit 请求写入 FIFO尾部
T1  FIFO非空，m_valid=1；若 L1 ready=0，队首字段保持稳定
T2  m_valid && m_ready，请求被 L1BUF接收并从 FIFO弹出
T3+ L1BUF完成访问
Tn  L1 响应直接进入 memory path，不经过请求 FIFO
Tn  响应 owner FIFO队首选择 Matrix 接收方
Tn  若为成功 Matrix 写响应，才允许填充内部旁路缓存
```

如果 FIFO已满，即使 T0 的 L1 端准备接收队首，输入端在 T0 仍保持 `s_ready=0`。弹出后计数在时钟沿更新，T1 才能接收下一项内部请求。这一规则切断了顶层 `l1_req_ready_i` 到 memory path 输入 ready 的同周期组合路径。

### 9.3 Matrix 与 Vector 同时申请 PE

```text
T0  Matrix PE 请求有效，Vector MUL/FMA PE 请求也有效
T1  npu_mv_shared_mac 按轮转状态接收其中一项
T2  未获选择的一方保持请求；满足发射间隔后被接收
T3+ PE 标签、数据类型和乘积逐级寄存
Tn  返回标签中的来源位选择 Matrix 或 Vector 返回端口
```

### 9.4 Matrix 完成返回

```text
T0  Scalar 先于 Outer 完成，提交 done + Scalar command_id
T1  Scheduler 在两项 Matrix active 记录中查找该编号
T2  Scheduler 结束匹配任务，Outer active 记录继续保留
T3  Outer 随后提交 done + Outer command_id
T4  Scheduler 结束另一项任务
```

两个 context 同时完成时，`next_done_context_q` 轮转选择本周期提交者。完成握手后只清除对应 context 的 active 位。

## 10. 验证项目

### 10.1 任务分配

| 测试 | 预期结果 |
| --- | --- |
| `0x44`、`0x45` | 只送入 Outer；Outer 忙时输入保持等待 |
| `0x42` 且 Outer 支持 | 送入 Outer |
| `0x42` 且本地部分和有效 | 送入 Outer，即使当前支持检查为 0 |
| `0x42` 且上述两个条件都为 0 | 送入 Scalar |
| Outer 支持的 `0x40`，两个 context 都空闲 | 连续任务在 Outer 与 Scalar 间轮转 |
| Outer 不支持的 `0x40` | 送入 Scalar |
| 本地部分和有效时的普通 `0x40` | 送入 Scalar |
| `0x41`、`0x43` | 送入 Scalar |
| Outer 累加任务与 Scalar GEMM | 两项任务同时 active，完成编号分别正确 |

### 10.2 PE 与 Matrix 路由

- INT4、INT8、INT16 和两种 INT4/INT8 混合输入；
- Outer 与 Scalar 同周期请求 PE时的轮转；
- Matrix 与 Vector 同周期请求 PE时的轮转；
- PE 请求标签、数据类型、group 使能与返回对齐；
- 两级 owner FIFO在不同返回等待周期下仍把结果送回正确客户端；
- 没有 owner 记录时的协议错误；
- 本地部分和流水中一项尚未返回请求的限制。

### 10.3 L1 请求 FIFO

| 测试 | 预期结果 |
| --- | --- |
| 空 FIFO输入握手 | 输出不会在同周期直通，下一周期最早出现 `m_valid` |
| 下游暂停 | 队首 `write/addr/wdata/wstrb` 保持稳定 |
| 两项连续进入 | L1 接收次序与输入次序相同 |
| 满 FIFO同周期弹出 | 输入端当周期仍不 ready，下一周期恢复 |
| 同周期 push 与 pop | 计数保持，头尾指针各自前移，次序正确 |
| 复位 | 计数、指针和输出 valid 清零 |
| Matrix/Vector混合请求 | owner 在输入握手时记录，响应返回对应客户端 |
| 请求排队后写失败 | 不填充旁路缓存 |
| 请求排队后写成功 | 仅在成功响应握手时填充旁路缓存 |

### 10.4 系统回归

- Matrix 的 INT4×INT4、INT8×INT4、INT8×INT8 和 INT16×INT16；
- Vector 的 INT4×INT4、INT4×INT8、INT8×INT4、INT8×INT8 和 INT16×INT16；
- `GEMM_ZERO_LOCAL → GEMM_ACCUM_HOLD → GEMM_ACCUM_HOLD → GEMM_ACCUM`；
- 普通 GEMM 与本地部分和任务同时活动；
- Matrix GEMM 与 Vector ADD 同时运行；
- Matrix GEMM 与 Vector MUL/FMA 同时申请 PE；
- 两个 Matrix context 的 L1 返回使用不同等待周期；
- 两个 Matrix 完成消息改变次序；
- Matrix 写回后 Vector 完整 beat 旁路命中；
- 部分字节写、相同 beat 新写、DMA 写和外部窗口写引起的缓存失效；
- 复位、停止和协议错误清除；
- Transformer、RNN、GRU、LSTM、CNN 端到端输出对比。

> 当前提交的回归结果应以相应测试日志为准。本文不把尚未在本次记录中重新运行的项目写成已通过。

## 11. 综合与时序检查

### 11.1 当前结构检查项

综合后的层次与存储资源应满足以下要求：

1. `npu_matrix_vector_engine` 下只出现一套 `npu_shared_mac_pe_array`。
2. Outer、Scalar 和 Vector MUL/FMA 都连接到该 PE，不再各自保留活动乘法阵列。
3. `npu_matrix_dual_context` 中直接出现一个 `npu_matrix_multi_dtype_outer_engine` 和一个 `npu_matrix_scalar_engine`。
4. 本地部分和 RAM 位于 Outer context；Scalar context 不包含该 RAM。
5. `npu_mv_l1_request_fifo` 的深度为 2，负载宽度为 93 bit。
6. 大容量 L1BUF 和本地部分和存储应使用 BRAM，避免以大量 LUT 或触发器保存数组。
7. 时序报告需要分别检查 PE 数字片重组、Matrix context PE 路由、Matrix/Vector PE 选择、Matrix context L1 路由、memory path 到请求 FIFO、请求 FIFO到 L1、部分和分段加法和旁路缓存查找。

### 11.2 当前结构综合结果

本节数据来自提交 `4931d13` 对应 RTL。文档提交不改变 RTL。执行命令为：

```bash
make syn BUILD_DIR=build_shared_mv_outer_scalar_fifo_final JOBS=1
```

综合报告位于 `rtl/syn/vivado_100mhz/build_shared_mv_outer_scalar_fifo_final/`。

| 项目 | 当前记录 |
| --- | --- |
| 顶层 | `npu_single_core_top` |
| 器件 | `xc7a200tfbg484-3` |
| Vivado | 2024.2 |
| 时钟要求 | 100MHz，周期 10.000ns，时钟不确定度 0.200ns |
| Slice LUT | 92,344 / 134,600，68.61% |
| Slice Register | 36,594 / 269,200，13.59% |
| RAMB36 / RAMB18 | 260 / 4 |
| DSP | 180 |
| 综合后 WNS / TNS | -10.177ns / -22,634.737ns |
| 综合后 setup 失败端点数 | 5,168 |
| 综合后 WHS / THS | -0.010ns / -1.052ns |
| 综合后 hold 失败端点数 | 118 |
| 最差 setup 数据路径延迟 | 19.693ns |
| 最差 setup 逻辑级数 | 35 |
| 最差 setup 起点 | Outer context 的 `b_load_k_q_reg[0]/C` |
| 最差 setup 终点 | Scalar context 的状态寄存器 `CE` |

综合后的主要模块面积如下：

| 模块 | LUT | FF | RAMB36 | DSP |
| --- | ---: | ---: | ---: | ---: |
| `npu_matrix_vector_engine` | 54,120 | 16,079 | 4 | 114 |
| `npu_matrix_dual_context` | 42,760 | 10,048 | 4 | 72 |
| Outer context | 37,877 | 6,672 | 4 | 16 |
| Scalar context | 4,694 | 3,311 | 0 | 56 |
| 共享 MAC PE | 5,633 | 2,304 | 0 | 0 |
| 内部存储通道 | 1,240 | 1,035 | 0 | 0 |
| L1 请求 FIFO | 99 | 190 | 0 | 0 |

L1BUF 使用 256 个 RAMB36，本地部分和 RAM 使用 4 个 RAMB36。报告没有发现 LUTRAM，L1 存储数组也没有改用触发器阵列。大容量 RAM 因而均由 BRAM 实现。

在加入 L1 请求 FIFO 前，`build_shared_mv_outer_scalar_final` 的综合结果为 92,242 LUT、36,410 FF、WNS -11.855ns、TNS -31,558.292ns、5,699 个 setup 失败端点、39 级逻辑和 21.371ns 最差数据路径。加入 FIFO 后增加 102 LUT 和 184 FF，WNS 改善 1.678ns，TNS 减少 8,923.555ns，setup 失败端点减少 531 个，最差路径减少 4 级逻辑和 1.678ns。该 FIFO 对较长 ready 组合路径形成了有效的寄存隔离。

100MHz 与 40,000 LUT 目标尚未满足。当前顶层比面积目标多 52,344 LUT，约为目标的 2.31 倍；仅 `npu_matrix_vector_engine` 就使用 54,120 LUT。后续面积工作必须优先缩减 Outer context 的地址计算、控制选择和部分和处理逻辑，不能只调整实现工具选项。

### 11.3 当前实现进展

`place_design` 与 `phys_opt_design` 已完成。物理优化给出的估计 WNS 为 -8.628ns、估计 TNS 为 -63,648.709ns。`route_design` 在 Phase 5.2 报告拥堵，节点重叠数先为 105,299，随后降为 33,735；该轮没有生成 post-route DCP、时序摘要或资源报告。因此：

1. 不能把中间 WNS -8.285ns 当作布局布线后的结果；
2. 当前没有证据说明 100MHz 已经满足；
3. 下一轮应先降低 Outer context 的组合扇出和跨模块 ready 依赖，再重新执行完整实现；
4. 实现报告中没有出现 `core_clk_i` 缺少 `HD.CLK_SRC` 的警告；OOC 顶层端口仍报告 `HD.PARTPIN_LOCS` 提示，该提示不等同于时钟来源约束缺失。

### 11.4 旧方案对照

此前考虑过放置两套完整 Outer 控制器。`build_shared_mv_dual_final3` 的综合报告显示 Slice LUT 为 133,321 / 134,600，即 99.05%；WNS 为 -12.239ns，最差数据路径为 21.501ns。该结构的布局没有完成，当前 RTL也没有采用它。

当前 Outer 加 Scalar 结构相对上述方案减少 40,977 LUT，Slice LUT 使用率从 99.05% 降到 68.61%，同时保留本地部分和任务与普通 GEMM同时推进的能力。

## 12. 结论

当前生产结构可以概括为：

```text
Outer context（含本地部分和 RAM）
          \
           Matrix PE/L1 routers
          /
Scalar context

Matrix + Vector
      → shared MAC PE
      → shared memory path
      → depth-2 registered L1 request FIFO
      → L1BUF
```

任务功能保留在原操作码体系中；资源复用发生在执行单元内部。Outer 与 Scalar 的分工由操作码、Outer 支持检查和本地部分和状态共同决定。普通 GEMM与部分和累加可以同时处于运行状态，而乘法 PE 和 L1 访问仍通过仲裁共享。请求 FIFO为 L1 请求提供两项缓冲并隔离 ready 组合路径，响应则直接返回 memory path；Matrix 写只有在成功响应后才能填入旁路缓存。
