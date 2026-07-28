# Matrix 与 Vector 合并执行单元及共享多精度 MAC PE

## 1. 设计结论

当前 RTL 已将 Matrix 与 Integer Vector 合并到物理模块 `npu_matrix_vector_engine`。TaskScheduler 仍把 Matrix 和 Vector 视为两类任务，分别使用任务提交接口、发射暂存、active 记录和完成接口。因此，指令编码、软件调用方法、Event 依赖和两类完成消息保持不变；合并模块内部共用一套可配置多精度 MAC PE、一组 64-bit L1 客户端端口以及 Matrix 到 Vector 的内部旁路。

合并设计遵循以下规则：

1. `GEMM`、`BMM`、`GEMM_ACCUM` 和 `GEMM_ACCUM_HOLD` 的乘法都由共享 PE 完成。
2. `VMUL_I` 和 `VFMA_I` 的乘法也由共享 PE 完成。
3. Vector 的 ADD、SUB、MAX、MIN、CMP、SELECT、CLAMP 和 ReLU 保留在 Vector 控制器内的轻量整数 ALU，不占用共享 PE。
4. Matrix 有两个任务 context。context0 包含标量分支、多数据类型外积分支和本地部分和 RAM，可接收全部 Matrix 指令。context1 只包含多数据类型外积分支，可接收该分支在任务到达时确认支持的普通 `GEMM`，不包含标量分支和本地部分和 RAM。
5. `GEMM_ACCUM`、`GEMM_ZERO_LOCAL` 和 `GEMM_ACCUM_HOLD` 固定进入 context0。`BMM`、`GEMM_ZERO` 以及不能由多数据类型外积分支处理的普通 `GEMM` 也由 context0 执行。
6. 两个 Matrix context 共用 PE 请求端口和 L1 请求端口。两个请求路由器使用轮转仲裁，并用 owner FIFO 把返回数据送回原 context。
7. 本地部分和 RAM 只存在于 context0。context1 的 `LOCAL_PSUM_ENABLE=0`，综合时不会为 context1 生成第二份本地部分和 RAM。
8. `npu_matrix_psum_pipeline` 保存当前外积块的一项未返回 PE 请求，并在返回有效时完成四组分段部分和更新。该 context 等返回完成后才允许发出同一块的下一项 PE 请求，不把这一级描述为同一 context 每周期连续发出请求。
9. TaskScheduler 保存两项 Matrix active 记录。Matrix 完成消息携带 `command_id`，Scheduler 按编号找到对应任务，而不是依赖完成先后次序。
10. 单核顶层把内部旁路缓存配置为 2 项。Matrix 成功写回的 64-bit beat 可进入缓存；后续 Vector 读命中时由合并单元直接产生响应，不再向 L1BUF 发请求。

## 2. RTL 层次

```mermaid
%%{init: {"flowchart": {"useMaxWidth": true, "nodeSpacing": 18, "rankSpacing": 22}, "themeVariables": {"fontSize": "13px"}}}%%
flowchart TB
    TS["TaskScheduler<br/>两项 Matrix active<br/>一项 Vector active"]

    subgraph MVE["npu_matrix_vector_engine"]
        direction TB

        subgraph MDC["npu_matrix_dual_context"]
            direction LR
            DISP["npu_matrix_context_dispatch<br/>任务分配 / 完成选择"]
            M0["Matrix context0<br/>Scalar + Outer<br/>本地部分和 RAM"]
            M1["Matrix context1<br/>Outer only<br/>无本地部分和 RAM"]
            MPR["npu_matrix_context_pe_router<br/>PE owner FIFO"]
            MLR["npu_matrix_context_l1_router<br/>L1 owner FIFO"]
            DISP --> M0
            DISP --> M1
            M0 --> MPR
            M1 --> MPR
            M0 --> MLR
            M1 --> MLR
        end

        VEC["npu_vector_engine<br/>轻量整数 ALU<br/>MUL/FMA 请求生成"]
        ARB["npu_mv_shared_mac<br/>Matrix / Vector 轮转"]
        PE["npu_shared_mac_pe_array<br/>4 组 × 16 个 4×4 乘法器"]
        MEM["npu_mv_memory_path<br/>L1 仲裁 / owner FIFO<br/>2 项内部旁路缓存"]

        MPR -->|"Matrix PE 请求"| ARB
        VEC -->|"Vector MUL/FMA 请求"| ARB
        ARB --> PE
        PE --> ARB
        ARB -->|"Matrix PE 返回"| MPR
        ARB -->|"Vector PE 返回"| VEC
        MLR -->|"Matrix L1 请求"| MEM
        VEC -->|"Vector L1 请求"| MEM
        MEM -->|"Matrix L1 返回"| MLR
        MEM -->|"Vector L1 返回或旁路命中"| VEC
    end

    L1["L1BUF Controller<br/>64-bit 客户端端口"]
    TS -->|"Matrix Task"| DISP
    TS -->|"Vector Task"| VEC
    DISP -->|"Matrix done + command_id"| TS
    VEC -->|"Vector done"| TS
    MEM <--> L1
```

### 2.1 子模块职责

| RTL 模块 | 主要职责 |
| --- | --- |
| `npu_matrix_vector_engine` | 合并执行单元顶层；连接双 Matrix context、Vector 控制器、共享 PE 和内部存储通道；向 L1BUF 暴露一组 64-bit 客户端端口 |
| `npu_matrix_dual_context` | 例化两个 `npu_matrix_engine`；context0 参数为 `LOCAL_PSUM_ENABLE=1、SCALAR_ENABLE=1`，context1 参数为 `LOCAL_PSUM_ENABLE=0、SCALAR_ENABLE=0`；组合任务分配、完成选择、PE 请求路由和 L1 请求路由 |
| `npu_matrix_context_dispatch` | context0 可接收全部 Matrix 任务；context1 还必须满足 `context1_eligible_i=1`；保存每个 context 的 `command_id`；在两个完成同时有效时轮转选择并输出完成编号 |
| `npu_matrix_context_pe_router` | 在两个 Matrix context 之间轮转选择 PE 请求；owner FIFO 保存每个已接收请求的来源；按 FIFO 头部把 PE 返回送回 context0 或 context1 |
| `npu_matrix_context_l1_router` | 在两个 Matrix context 之间轮转选择 L1 请求；owner FIFO 保存请求来源；L1 返回只交给 FIFO 头部指定的 context |
| `npu_mv_shared_mac` | 在 Matrix 与 Vector 请求之间轮转；给请求标签加入 owner 位；控制 PE 发出间隔；统计授予、等待、冲突和空闲周期 |
| `npu_shared_mac_pe_array` | 例化四个 `npu_shared_mac_group`；执行多精度乘法、乘积重组和分段贡献值生成；保持请求标签、数据类型和 group 使能与返回结果对齐 |
| `npu_shared_mac_group` | 使用 16 个 4×4 基础乘法器组成一组可配置乘法资源，并按数据格式重组逻辑乘积 |
| `npu_vector_engine` | 执行 Vector 任务；轻量整数操作使用内部 ALU，MUL/FMA 生成共享 PE 请求 |
| `npu_mv_memory_path` | 在 Matrix 与 Vector L1 请求之间仲裁；记录返回 owner；管理 Matrix 写回元数据；连接 2 项旁路缓存并处理外部写失效 |
| `npu_mv_l1_arbiter` | 选择 Matrix 或 Vector L1 请求，并依据 owner FIFO 分发 L1 返回 |
| `npu_mv_bypass_cache` | 在单核配置中保存 2 个 64-bit beat 的地址标签、数据和逐字节有效位 |
| `npu_matrix_psum_pipeline` | 保存一项未返回 PE 请求的 tag 与末步标志；返回到达时按数据类型更新四个 64-bit 分段累加值；最后一步产生当前输出块的部分和 |
| `npu_matrix_segmented_adder64` | 按 INT16、INT8 或 INT4 的分段宽度完成无跨段进位的部分和加法 |

## 3. 外部接口保持方式

### 3.1 TaskScheduler 到合并执行单元

Matrix 和 Vector 仍使用两组任务握手。TaskScheduler 可以让 Matrix 任务与 Vector 任务同时处于运行状态，也可以保存两个 Matrix active 记录。这里的两组接口表示两类调度任务，不表示 RTL 中存在两个物理执行模块。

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

Matrix 还向 Scheduler 返回 `matrix_done_command_id_o[11:0]`。该字段来自 `npu_matrix_context_dispatch` 保存的 context 编号记录。Scheduler 中的两项 `matrix_active_valid_q` 和 `matrix_active_slot_q` 按该编号查找完成任务。如果收到的编号没有匹配项或同时匹配两项，Scheduler 接收该完成消息并置起 `matrix_done_protocol_error_o`，但不会释放无关任务。

Vector 完成接口没有独立的 `command_id` 输出，TaskScheduler 使用 Vector 的一项 active 记录确定完成任务。Matrix 允许两个任务同时处于 active 状态，因此必须由合并模块返回完成编号。

### 3.2 合并单元到 L1BUF

Matrix 与 Vector 在合并单元外只占用一组 L1 客户端端口：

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

`npu_matrix_context_l1_router` 先把两个 Matrix context 合成一组 Matrix 请求，随后 `npu_mv_memory_path` 再把 Matrix 与 Vector 请求合成一组外部请求。两级路由都保存 owner FIFO，因此多个请求在途时仍可按接收次序交回正确控制器。

## 4. 指令执行资源分配

### 4.1 Matrix 指令

| 操作码 | 指令 | 共享 PE | 本地部分和 RAM | 可用 context |
| ---: | --- | --- | --- | --- |
| `0x40` | `GEMM` | 使用 | 不要求 | context0 支持全部合法配置；context1 只支持外积分支确认可执行的普通 GEMM |
| `0x41` | `BMM` | 使用 | 不要求 | context0 |
| `0x42` | `GEMM_ACCUM` | 使用 | 可读取并最终提交 | context0，固定选择 |
| `0x43` | `GEMM_ZERO` | 不使用 | 不要求 | context0 |
| `0x44` | `GEMM_ZERO_LOCAL` | 不使用 | 初始化元数据与有效状态 | context0 |
| `0x45` | `GEMM_ACCUM_HOLD` | 使用 | 读取或写入，不提交最终 C | context0 |

context0 的 `npu_matrix_engine` 使用 `LOCAL_PSUM_ENABLE=1、SCALAR_ENABLE=1`，因此保留合并前的全部 Matrix 能力。context1 使用 `LOCAL_PSUM_ENABLE=0、SCALAR_ENABLE=0`，任务到达时由外积分支组合检查 `task_outer_supported_o`；该信号为 1 时，调度器才允许把任务交给 context1。三条本地部分和相关指令固定进入 context0。普通 `GEMM` 只有在外积分支接受其数据格式、形状和 Task Context 组合时才能进入 context1。

合并没有删除指令。Matrix 指令由 context0 与受限的 context1 共同承载，Vector 指令由同一物理模块内的 Vector 控制器承载；context1 是提高任务阶段交叠机会的辅助 context，不是完整 Matrix 功能的副本。

### 4.2 Vector 指令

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

因此 Matrix 占用共享 PE 时，Vector 的轻量操作仍可执行，只会与 Matrix 竞争内部 L1 端口。Vector 的 MUL/FMA 与 Matrix 同时申请 PE 时，由 `npu_mv_shared_mac` 轮转选择。

## 5. 共享 PE 结构

### 5.1 基础乘法器组合

`npu_shared_mac_pe_array` 包含四个 `npu_shared_mac_group`，每组包含 16 个 4×4 基础乘法器。每组根据 `dtype_a` 和 `dtype_b` 配置数字片、符号位和乘积重组方式：

| A 类型 | B 类型 | 每组逻辑乘积数 | 每组 64-bit 局部贡献格式 |
| --- | --- | ---: | --- |
| INT16 | INT16 | 1 | 1×64 bit |
| INT8 | INT8 | 4 | 2×32 bit |
| INT4 | INT4 | 16 | 4×16 bit |
| INT8 | INT4 | 8 | 4×16 bit |
| INT4 | INT8 | 8 | 2×32 bit |

INT16×INT16 使用 16 个 4×4 基础乘法结果重组一个 signed32 逻辑乘积，并以 signed64 形式输出贡献值。INT8×INT8 每四个基础乘法结果重组一个 signed32 逻辑乘积，每两个逻辑乘积相加形成一个 32-bit 局部贡献。INT4×INT4 直接形成 16 个 signed8 乘积，每四个相加形成一个 16-bit 局部贡献。两种 INT4/INT8 混合次序都产生 8 个 signed32 逻辑乘积，但分组方式根据输入次序不同。

PE 请求的主要字段如下：

| 字段 | 位宽 | 作用 |
| --- | ---: | --- |
| `req_client_tag` | 12 | 最高位标识 Matrix 或 Vector，其余位由请求方定义 |
| `req_elementwise` | 1 | 1 表示返回逐元素乘积，0 表示返回分段贡献值 |
| `req_dtype_a` / `req_dtype_b` | 各 2 | 两个操作数的数据类型 |
| `req_group_enable` | 4 | 指定四个 group 中本次有效的部分 |
| `req_operand_a` / `req_operand_b` | 各 256 | 四组 64-bit 打包操作数 |

`npu_shared_mac_group` 依次寄存基础乘积、重组后的逻辑乘积和输出结果。`npu_shared_mac_pe_array` 使用三段标签寄存器，使 owner、任务内 tag、数据类型、逐元素标志和 group 使能与 PE 结果保持同步。`req_ready_o` 当前固定为 1；`npu_mv_shared_mac` 的 `ISSUE_INTERVAL` 参数决定连续请求之间是否插入等待周期，基准值为 1。

### 5.2 Matrix 与 Vector 仲裁

当 Matrix 和 Vector 请求同时有效时，`npu_mv_shared_mac` 使用 `next_owner_q` 选择本次来源；请求被 PE 接收后翻转下一优先来源。只有一方请求时直接选择该方。请求标签的最高位保存来源，返回阶段按该位分别产生 `matrix_rsp_valid_o` 或 `vector_rsp_valid_o`。

该模块还输出以下 32-bit 计数：

- `matrix_grant_count_o`：Matrix 请求被 PE 接收的次数；
- `vector_grant_count_o`：Vector 请求被 PE 接收的次数；
- `matrix_wait_cycle_count_o`：Matrix 请求有效但未获接收的周期数；
- `vector_wait_cycle_count_o`：Vector 请求有效但未获接收的周期数；
- `request_conflict_cycle_count_o`：两方同时请求的周期数；
- `pe_idle_cycle_count_o`：该周期没有新请求被 PE 接收。

## 6. 双 Matrix context

### 6.1 任务分配和完成

`npu_matrix_context_dispatch` 分别保存 `context0_active_q`、`context1_active_q` 以及两个 context 的 12-bit `command_id`。`GEMM_ACCUM`、`GEMM_ZERO_LOCAL` 和 `GEMM_ACCUM_HOLD` 只在 context0 空闲且可接收时拉高 `task_ready_o`。其他任务优先检查可用 context；context1 除了空闲与 ready，还要求 `context1_eligible_i=1`。两个 context 都可以接收当前任务时，使用 `next_task_context_q` 轮转。若 context1 不符合要求而 context0 忙，输入任务保持等待，不会先进入 context1 再返回错误。

两个 context 同时报告完成时，`next_done_context_q` 决定本周期提交哪一个完成消息，成功握手后切换下一优先 context。输出的 status、fault address、progress 和 command ID 都来自同一个 context。完成握手清除对应 active 位。

### 6.2 PE 请求路由

`npu_matrix_context_pe_router` 对两个 context 的 PE 请求使用轮转选择。每个外部 PE 请求握手时，把来源写入深度为 8 的 owner FIFO；PE 返回时读取 FIFO 头部，把同一组返回字段送给对应 context，并弹出一项。收到没有 owner 记录的 PE 返回时置起保持型协议错误。

这一级只在两个 Matrix context 之间选择。随后，选出的 Matrix 请求还要进入 `npu_mv_shared_mac`，与 Vector MUL/FMA 请求进行第二级选择。

### 6.3 L1 请求路由

`npu_matrix_context_l1_router` 的工作方法与 PE 路由相同，但它还对返回握手进行反压：FIFO 头部属于 context0 时，`l1_rsp_ready_o` 只读取 context0 的 ready；属于 context1 时只读取 context1 的 ready。请求 owner FIFO 默认深度为 8。

两个 Matrix context 因此可以处于不同阶段。例如，context0 在等待 C 写响应或更新本地部分和时，context1 可以准备 A/B 地址并提交新的 L1 请求；若两者同周期申请 L1，路由器轮转选择。

### 6.4 两类并行

同时推进发生在两个任务 context 之间。context0 可以执行 `GEMM_ACCUM_HOLD` 或 `GEMM_ACCUM` 的本地部分和读取、更新及保存，context1 同时执行受支持普通 `GEMM` 的地址准备、A/B 读取或 PE 请求。两者共用 PE 和 L1，因此同周期申请同一资源时仍由对应路由器选择一个请求。

对同一个外积块，`npu_matrix_psum_pipeline` 只保存一项未返回请求。`request_slot_ready_o` 在该请求返回并完成部分和更新前保持为 0，所以同一 context 不会在前一项返回前继续发出下一项 PE 请求。返回握手所在时钟沿更新四组分段累加寄存器；下一周期控制器才可使用空闲请求槽继续工作。

矩阵乘法与部分和累加指令可以同时保持 active，并在地址准备、L1 访问、PE 计算、部分和 RAM 访问和写回等不同阶段交错推进。这不表示两条指令各占一套乘法器；共享 PE 每周期至多接收一个来自 Matrix 或 Vector 的请求。

## 7. 内部 L1 通道与 Matrix 到 Vector 旁路

### 7.1 L1 仲裁

`npu_mv_l1_arbiter` 使用轮转选择 Matrix 或 Vector 请求，并为每个已接收请求把 owner 写入深度为 8 的 tag FIFO。返回有效时，FIFO 头部决定向 Matrix 还是 Vector 拉高响应 valid。所选接收方未准备好时，外部 `l1_rsp_ready_o` 保持为 0；没有 owner 记录却收到 L1 返回时，模块接收并丢弃该返回，同时置起保持型协议错误。

### 7.2 内部旁路

`npu_mv_memory_path` 为已接收的 Matrix 请求保存写标志、地址、数据和 strobe。只有 Matrix 写请求收到成功响应后，对应数据才允许填入 `npu_mv_bypass_cache`。缓存按对齐后的 64-bit beat 保存地址标签、数据和逐字节有效位；单核顶层以 `BYPASS_ENTRIES=2` 例化，因此可同时保存 2 个地址标签。

Vector 读只有在下列条件全部满足时才使用内部旁路：

- 请求为读；
- 缓存中该 beat 的 8 个字节都有效；
- 没有早先转发到 L1、尚未收到返回的 Vector 请求；
- 当前没有 Matrix 对同一 beat 的待接收写请求；
- 顶层没有报告其他 L1 客户端对同一 beat 的写风险。

命中后，合并单元保存本地响应并向 Vector 返回 status 0，不产生外部 L1 请求。Vector 写、DMA 写、L1 外部窗口写或 Complex 写会按字节使缓存中对应数据失效。较新的 Matrix 写请求也会先使同一 beat 中较早数据失效，避免较早写响应在较晚时刻重新发布旧值。

这一旁路位于 `npu_matrix_vector_engine` 内部，不增加软件可见端口，也不改变 Event 依赖。Scheduler 仍负责保证使用者在生产者完成后才开始；旁路只减少满足条件的 L1 读取。

## 8. 功能时序

### 8.1 普通 Matrix 与 Vector MUL 同时申请 PE

```text
T0  Matrix context 发出 PE valid；Vector MUL 也发出 PE valid
T1  npu_mv_shared_mac 按轮转状态接收其中一项，并更新下一优先来源
T2  未获选择的一方保持请求；若 ISSUE_INTERVAL=1，PE 可接收该请求
T3+ PE 标签与乘积逐级寄存
Tn  返回标签的 owner 位选择 Matrix 或 Vector 返回端口
```

若第一项来自 Matrix，则下一次两方冲突时优先 Vector。连续只有 Matrix 请求时不会为不存在的 Vector 请求保留空周期。

### 8.2 本地部分和任务与普通 GEMM

```text
T0  Scheduler 向 context0 提交 GEMM_ACCUM_HOLD
T1  Scheduler 向空闲的 context1 提交普通 GEMM
T2  context0 与 context1 分别准备 L1 请求
T3  Matrix L1 路由接收其中一项并写入 owner FIFO
T4+ 两个 context 按返回 owner 各自推进
Ta  context0 提交 PE 请求，用于本地部分和任务
Tb  context1 提交 PE 请求，用于普通 GEMM
Tc  Matrix PE 路由和 Matrix/Vector PE 仲裁依次选择请求
Td  context0 更新本地部分和时，context1 可继续地址准备、L1 访问或等待自己的 PE 请求机会
```

context1 不含标量分支和本地部分和 RAM，因此只接收外积分支确认支持的普通 `GEMM`。`GEMM_ZERO_LOCAL`、`GEMM_ACCUM_HOLD` 和 `GEMM_ACCUM` 固定交给 context0，它们的先后关系由 context0 中保存的元数据和有效状态维持。

### 8.3 完成返回

```text
T0  context1 先于 context0 完成，提交 done + context1 command_id
T1  Scheduler 在两项 Matrix active 记录中查找该 command_id
T2  只结束匹配任务，并保留 context0 对应的 active 记录
T3  context0 随后提交自己的 done + command_id
T4  Scheduler 结束另一项任务
```

完成次序可以与提交次序不同。若返回编号未知或重复，Scheduler 置起 Matrix 完成协议错误，避免错误释放其他任务。

## 9. 验证要求与当前结果

### 9.1 模块级检查

| 测试 | 主要检查内容 |
| --- | --- |
| shared MAC | INT4、INT8、INT16 和两种 INT4/INT8 混合次序；Matrix/Vector 冲突轮转；标签返回 |
| dual Matrix context | 两个任务接收；context1 eligibility 检查；三条本地部分和相关指令固定 context0；两个 context 的 PE/L1 owner FIFO；完成编号 |
| merged engine | Matrix 与 Vector 同时工作；共享 PE 计数；内部 L1 仲裁；Matrix 到 Vector 旁路；外部写失效 |
| scheduler dual Matrix | 两项 active；完成次序改变；同周期完成与新任务接收；未知或重复编号错误 |
| psum pipeline | 连续 K 步；tag、数据类型和 group 检查；一项未返回请求限制；返回后更新部分和并释放请求槽 |

当前模块测试、全部 engine 测试、Matrix 多数据类型测试、Scheduler 双 Matrix 测试、RTL lint 和单核系统测试已经通过。单核 CModel 测试还覆盖 Matrix GEMM 与 Vector VMUL/VFMA 的共享 PE 周期，以及 INT4、INT16 的最小请求组合。

### 9.2 继续保留的回归项目

- Matrix 的 INT4×INT4、INT8×INT4、INT8×INT8 和 INT16×INT16；
- Vector 的 INT4×INT4、INT4×INT8、INT8×INT4、INT8×INT8 和 INT16×INT16；
- `GEMM_ZERO_LOCAL → GEMM_ACCUM_HOLD → GEMM_ACCUM_HOLD → GEMM_ACCUM`；
- 普通 GEMM 与本地部分和任务同时处于活动状态；
- Matrix GEMM 与 Vector ADD 同时运行，Vector 不申请 PE；
- Matrix GEMM 与 Vector MUL/FMA 同时申请 PE；
- 两个 Matrix context 的 L1 返回发生不同延迟；
- 两个 Matrix 完成消息改变次序；
- Matrix 写回后 Vector 完整 beat 旁路命中；
- 部分字节写、同 beat 新写、DMA 写和外部窗口写引起的缓存失效；
- 复位、停止和协议错误清除；
- Transformer、RNN、GRU、LSTM、CNN 端到端输出对比。

## 10. 综合检查

综合后的层次与存储资源应满足以下要求：

1. `npu_matrix_vector_engine` 下只出现一套 `npu_shared_mac_pe_array`。
2. Vector MUL/FMA 和两个 Matrix context 都连接到该 PE，不再例化各自的活动乘法阵列。
3. context0 生成标量分支和本地部分和 RAM；context1 不生成标量分支，并通过 `g_no_local_psum_ram` 分支省去第二份 RAM。
4. 大容量 L1BUF 和本地部分和存储使用 BRAM，不用大量 LUT 或触发器保存数组。
5. 时序报告分别检查共享 PE 数字片重组、两级请求选择、owner FIFO、部分和分段加法和内部旁路查找。
6. 资源报告分别记录合并执行单元、共享 PE、context0 完整控制器、context1 外积控制器、Vector 控制器和内部存储通道的 LUT、FF、BRAM 与 DSP 使用量。

合并后的单元规模较大，因此保持当前子模块分层。若后续时序报告显示两级仲裁或大数据选择成为关键路径，应在 `npu_matrix_context_pe_router → npu_mv_shared_mac`、`npu_matrix_context_l1_router → npu_mv_memory_path` 或 PE 操作数入口增加寄存级，同时保持 owner 与 tag 同步前移。
