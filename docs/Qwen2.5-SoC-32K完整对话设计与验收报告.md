# Qwen2.5 SoC 32K 完整对话设计与验收报告

日期：2026-09-14

## 目标

Qwen2.5-0.5B SoC 对话程序需要支持最多 32,768 个历史 token，并允许继续生成新
token。验收必须同时覆盖：

- KV 环地址、回绕和分块边界正确；
- 编译器、Q25FUL1 驱动和 UART 终端不会把较短的程序包误当成 32K 可运行；
- 每层 Attention 的数值结果、长对话记忆和事实一致性正确；
- DDR 时序模型下统计完整 token 的周期、DDR 利用率和 PE 利用率。

## 已固化的内存合同

Qwen2.5 的两个 KV head、64 维 head 和 INT16 K/V 记录组成一个 token 的 512 字节
层内记录：

\[
  B_{token}=2\;\text{(K,V)}\times2\;\text{(head)}
  \times64\;\text{(dimension)}\times2\;\text{(INT16 bytes)}=512\ \text{B}.
\]

因此单层 32K KV 环需要 16 MiB，24 层合计 384 MiB。硬件的 256 个 16 MiB 地址
窗口可容纳最多 256K token 的 24 层环。L1BUF 为 1 MiB，其中
`0xF0000..0xFFFFF` 的 64 KiB 用作历史分块缓存，一次可容纳 128 个 token；
在线 Softmax/PV 状态占 320 字节，包含运行最大值、归一化和 64 路分子累加。

新增 `compiler/tvm_backend/qwen25_32k_context.py` 统一产生这份合同：

- 每个 DMA 分块最多 128 token、64 KiB；
- 逻辑历史区间为 `[position + 1 - valid_tokens, position]`；
- 写槽为 `position % capacity_tokens`；
- 分块遇到 KV 环回绕或 16 MiB 窗口边界时自动拆开；
- 对位置、容量、记录对齐、L1 边界和 4 GiB 窗口总量执行检查。

`qwen25_static_vertical_slice.kv_history_dma_plan()` 已改为使用同一实现，避免编译器
的 DMA 计划和后续硬件合同出现两套计算方式。

## 已完成的保护和测试

Q25FUL1 前端现在读取 header 的 flags 和独立 KV 容量。请求的上下文超过
`position_count` 时，位置专用 Q25FUL1 会在启动仿真前报错，并明确提示需要可复用
命令图和运行时描述符更新；不会再静默把 32K 请求缩短为包内位置数。当前
`FLAG_REUSABLE_CONTEXT` 仅作为未来包格式的保留位，现有 Q25FUL1 不会设置它。

裸机 runtime 同样保留严格的 Q25FUL1 flags 检查。容量参数可以写到 262,144，但
它不等于已经拥有 262,144 个可执行位置程序。

本机回归结果：

```text
python3 -m unittest compiler.tests.test_qwen25_32k_context
..... OK

python3 -m unittest compiler.tests.test_qwen25_static_vertical_slice
............. OK

python3 -m unittest soc.tools.test_qwen25_soc_chat_frontend
.......... OK

python3 -m unittest compiler.tests.test_qwen25_static_full_package
..... OK
python3 -m unittest compiler.tests.test_qwen25_static_full_prompt
.... OK
python3 -m unittest compiler.tests.test_qwen25_static_full_runtime
. OK
```

结构测试覆盖 32K 位置的 256 个分块、256K 环容量、环回绕拆分、在线 Softmax 32K 分块
递推和非法容量拒绝。

## 当前 SoC 32K 验收结论

**尚未通过完整 32K 对话验收。** 原因是现有执行路径仍有两个明确缺口：

1. Q25FUL1 的 position table 为每个绝对位置保存独立 command range，runtime 的
   `qwen25_full_run_token()` 也按该表取指令。当前已生成的 Q25FUL1 包仍只有有限的
   position program；增加 `kv_capacity_tokens` 不会自动增加可执行程序。
2. 编译器的流式 Attention 仍在超过 32 token 时停止生成旧式 score/PV 图；虽然
   `ONLINE_SOFTMAX_PV` 已写入 ISA 和 CModel，`npu_complex_controller.sv` 尚未实现
   该 opcode 的 RTL 数据通路。因此不能把 CModel 的在线递推结果直接宣称为 SoC
   结果。

所以本轮验收通过的是**32K 地址与分块合同**和**错误请求保护**，不是数值、语义或
性能验收。当前 Q25FUL1 运行 `--max-context-tokens 32768` 会 fail-closed，这是
预期行为。

## 完成 32K 所需的下一版设计

1. 定义 Q25FUL2：一份可复用 token command template，位置、有效 token 数、KV 写槽、
   RoPE 系数和分块描述由运行时寄存器或 256 字节描述符提供；权重、词表和初始 KV
   仍作为共享 DDR 区段。
2. 在 Complex RTL 增加 `ONLINE_SOFTMAX_PV` 流处理：每个 128-token 分块连续读取
   score/V，更新 320 字节状态，最终分块只做一次归一化写回；DMA 可以在前一块计算
   时准备下一块。
3. 编译器把 `qwen25_32k_context` 的分块计划降为 Q25FUL2 描述符，并让 RoPE、KV
   scatter、QK、PV 使用绝对位置和环槽地址；不能重新生成 32K 份完整指令图。
4. 先用 CModel 对 1、128、1024、4096、32768 token 历史做逐层数值对照，再用 SoC
   DDR 模型做三轮中文对话、最多 1024 个输出 token 的记忆和事实一致性测试。
5. 只有 SoC 完整 token 的周期统计、DDR 利用率、PE 利用率和语义输出都通过后，才记录
   1.95 token/s（以及后续 2.1 token/s）目标结果。

在 Q25FUL2 和 RTL 在线 Softmax/PV 完成前，不生成虚假的 32K SoC 包，也不把容量字段
扩展当作完整长对话支持。

## 32K 自动前置检查

新增 `soc.tools.qwen25_soc_32k_acceptance`，在启动 Verilator 或 VCS 之前检查包头、可复用
指令图、KV 容量，以及 Complex RTL 的 `ONLINE_SOFTMAX_PV` 解码、路由和数据通路。当前工程
执行：

```bash
python3 -m soc.tools.qwen25_soc_32k_acceptance \
  --package .work/qwen2_5_0_5b_int4/qwen25_static_full_three_turn.bin \
  --rtl-root rtl --requested-context-tokens 32768 \
  --report .work/logs/qwen25_soc_32k_preflight.json
```

也可使用 `make -C soc qwen25-32k-check`。当前检查结果为未就绪：默认 Q25FUL1 包尚未生成，
Complex RTL 的在线 Softmax/PV 三部分也都未实现；命令以状态码 2 退出并写出机器可读报告。
这一步用于阻止无效的长时间仿真，不能替代最终的数值、语义和性能验收。

## 2026-09-14：Q25FUL2 描述符与复用命令段

本轮先完成了可被编译器、裸机 runtime 和 SoC 前端共同读取的 Q25FUL2 ABI。包头保持
256 字节；`position_table_offset` 指向单个 256 字节 `Q25CTX2` 描述符，命令段只保存
一份。描述符字段包括绝对位置、有效 token 数、保留起点、KV 写槽、容量、首个分块、分块
数量、命令偏移/长度、DDR 与 L1 地址、在线 Softmax/PV 状态地址和最大周期数。每个后续
token 通过 `PROGRAM_CONTEXT` 更新位置和有效长度，不再为每个位置复制完整命令图。

`compiler/tvm_backend/qwen25_static_full_package.py` 的
`build_reusable_context_package()` 已能生成该包，容量范围为 1..262144；
`qwen25_static_full_runtime.c` 已能验证并消费 Q25FUL2，同时保留 Q25FUL1 行为。
Python ABI 测试和裸机内存测试通过，裸机编译使用 `-O3 -Wall -Wextra -Werror -Wpedantic`
通过。当前 Q25FUL2 仍不能进入 SoC 32K 数值验收，因为 Complex RTL 尚未接通
`ONLINE_SOFTMAX_PV` 的解码、路由和实际计算；前置检查仍会 fail-closed。下一步先完成
该 RTL 数据通路和真实模型命令段，再执行 1/128/1024/4096/32768 历史长度的逐层对照及
DDR 长对话测试。

## 2026-09-15：在线 Softmax/PV 接入 Complex RTL

`ONLINE_SOFTMAX_PV` 已从 ABI/门禁推进到 RTL：Complex controller 接受 function=23，
inline decoder 生成严格的 score、V、state 地址与 INIT/UPDATE/FINAL 模式，engine 完成
任务选择、L1 请求复用、完成状态和故障地址路由。独立 Verilator 测试覆盖 INIT 与 FINAL，
在两周期 L1 响应模型下通过（`progress=64`、`sum=0x40000000`），并加入
`make -C rtl/engines complex-online-softmax-pv` 回归目标。

该结果只证明硬件单元接口和状态更新可运行；Q25FUL2 的真实 Qwen2.5 command graph 仍需
由编译器生成，当前 full-token 编译器的 Q/K/V/RoPE 和历史访问仍按 position 专用图组织。
因此 32K DDR SoC 数值、长对话记忆/事实一致性和性能验收继续保持未通过状态。

## 2026-09-15：32K 分块地址定位补齐

Q25FUL2 的 `CONTEXT_PATCH` 现在支持有符号 22 位 `position_bias`。编译器将每个 KV 分块的
`first_token - runtime_position` 写入该字段；sequencer 在环回掩码之前计算有效 token 位置，
因此同一份 command graph 可以访问当前 token 之前的任意 128-token 分块。负位置由 guard 跳过，
未被跳过时以 `ADDR_FAULT` 终止，避免无符号下溢把错误地址送入 DDR。

assembler、CModel、RTL 和裸机校验使用相同编码，71 项 Python、44 项 CModel 以及 RTL
program-sequencer 回归通过。该修改只解决命令图的地址表达能力，当前仍缺少真实的 Qwen2.5
全层 Q25FUL2 graph（尤其是动态 RoPE 系数、QK/PV 数据类型与在线 Softmax 的完整连接），
所以报告的最终结论仍是 **SoC 32K 完整推理未通过**，不能用 ABI 或独立单元测试替代长对话验收。

## 2026-09-15：SoC Chat 前端复用图门禁

交互式 SoC Chat 前端现在与裸机 runtime、`qwen25_soc_32k_acceptance` 使用同一条
Q25FUL2 结构门禁：除包头、容量和 flags 外，还检查 `Q25CTX2` 描述符、命令范围、
`CONTEXT_PATCH` 和 `ONLINE_SOFTMAX_PV`。只有同时存在这两类命令的可复用图才会启动
32K 对话；缺少命令图或只有一个伪造的 Q25FUL2 头会在启动前报错，避免进入长时间
仿真后才发现包不可执行。

该门禁的 12 项前端测试通过。它改善了错误包的 fail-closed 行为，但不改变当前结论：
工程仍缺少由真实 Qwen2.5 全层图生成的 Q25FUL2 包，因此尚未进行 SoC 32K 数值、语义
或性能验收。

SoC Verilator 的 DDR 映射入口也增加了同一检查。直接运行 `sim-qwen25-interactive` 或
`sim-qwen25-full` 时，C++ testbench 会再次核对 Q25FUL2 描述符和命令段，缺少
`CONTEXT_PATCH`/`ONLINE_SOFTMAX_PV` 会在 `mmap` 后立即退出；因此绕过 Python 前端也不会
把不完整模型送入长仿真。

## 2026-09-15：在线 Attention 尾分块有效长度

Q25FUL2 的 128-token 分块现在允许尾块携带独立的 `valid_length`。INT16
`ONLINE_SOFTMAX_PV` 元数据 `[8:1]` 编码有效元素个数，零表示 `length` 全部有效；固定的
score/V 行跨度仍按 `length` 分配，CModel 与 RTL 的归约循环只遍历 `valid_length`。因此
32K 上下文不是 128 整除时，填充数据不会进入 max、sum 或 PV 累加。assembler、inline
decoder、Complex CModel、Complex engine 和在线流水 RTL 已统一该合同，并由带垃圾尾元素
的 CModel/RTL 回归覆盖。此项是完整 32K 图的必要修复，仍不能替代真实 Q25FUL2 全层图和
SoC 长对话验收。

## 2026-09-15：可复用图动态修补在线尾块长度

在相对 AREF 定位之外，`CONTEXT_PATCH` 新增 `online_valid_length` 目标。该目标使用运行时
`valid_tokens` 加有符号 `position_bias`，修补下一条 INT16 `ONLINE_SOFTMAX_PV` 的 metadata
`[8:1]`；满块保持零编码，尾块写入真实有效长度。sequencer 还校验下一条 opcode 必须为
在线 Attention，避免把该目标误用于普通 Complex 指令。assembler、Python/C/SoC 门禁和 RTL
回归已同步，覆盖 `position=129`、`bias=-128` 的尾块场景。

这一步完成了 32K 分块尾部的运行时控制合同，仍没有把 position-specialized 静态图自动变成
可复用全层图；Q/K/V、RoPE、KV 写回、24 层 block 和 LM head 的 Q25FUL2 命令图及其 SoC
长对话结果仍待实际导出和验收。

## 2026-09-15：32K 可复用 Attention 编译计划

编译器新增 `reusable_tiled_attention_schedule()`，基于 32K 环合同生成 256 个
128-token 分块的命令计划。每个分块有独立的有效长度 guard、KV 源地址相对修补和
`ONLINE_SOFTMAX_PV` 尾长度修补，分块处理顺序固定为：

```text
CONTEXT_GUARD
CONTEXT_PATCH(src0_aref)
COPY_1D(K/V chunk)
MATRIX_QK
CONTEXT_PATCH(online_valid_length)
ONLINE_SOFTMAX_PV
```

这份计划不复制 KV、不在 CPU 物化 score，也不把 32K 展开成 32K 张 position 图；32K
容量通过 15-bit 环 mask 表达。编译器对非 2 的幂容量拒绝生成可复用模板，避免把硬件
mask 错当成通用 modulo。当前计划已经有 256 分块的结构测试，但还没有接入
`qwen25_static_full_token.py` 的 Q/K/V、RoPE、24 层 MLP 和 LM head 生成链路，因此
真实 Q25FUL2 包和 SoC 32K 数值/语义验收仍未完成。

## 2026-09-15：尾长度 patch 的跨实现字段校准

对 `online_valid_length` 的后继命令检查已在 RTL、CModel、SoC 前端和包校验器统一。关键
字段是完整 cmd128 的高 64 位 `[17:16]`，对应总线位 `[81:80]`；此前 RTL 误读完整命令的
`[17:16]`，实际检查了低拍 payload，可能把错误 dtype 的在线命令放行或把合法 INT16
命令拒绝。现在 target=2 只允许紧邻的 INT16 `ONLINE_SOFTMAX_PV`，且要求其有效长度元数据
使能位为 1。RTL program-sequencer、Python assembler/package validator、SoC 32K preflight
和 CModel helper 使用同一编码。

本轮回归结果：Python assembler/ABI/32K planner/SoC 前端共 89 项通过，CModel 为 44 项、0
failures，RTL program-sequencer Verilator 测试通过（`window=4 commands=1032 id_wraps=1`）。
这项修复证明命令级尾块合同一致，但仍不等于真实 Q25FUL2 全层图或 SoC 32K 数值验收完成。

## 2026-09-15：Q25FUL2 描述符记录完整环模板

复用包 builder 改用 `for_reusable_capacity()` 生成描述符。初始调用仍记录
`absolute_position=0/valid_tokens=1`，但 `chunk_tokens=128`、`chunk_count=256` 明确表示
32K 环由 256 个 128-token 分块组成；不再把首 token 的单块状态误当成整张模板。裸机
runtime 对这些字段做同样的校验，非 2 的幂容量在 compiler 层拒绝，以匹配 RTL 的环 mask。
这一项修正了 Q25FUL2 元数据合同，但真实 Q/K/V、RoPE、24 层 block、LM head 命令图仍需
生成并在 DDR SoC 上完成数值和语义验收。
