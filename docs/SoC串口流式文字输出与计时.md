# SoC 串口流式文字输出与计时

## 1. 执行边界

交互前端负责输入文本的 ChatML 编码；RV64 SoC 执行模型指令、维护持久 KV，并将每次生成的
token 在 CPU 上查表转换为原始字节，写入真实 UART 外设。仿真器在串行引脚上采样数据，
前端显示这些实际收到的字节。宿主 tokenizer 同时解码 token ID，只用于验证 CPU 输出，
不替代 UART 文字，也不提供预先编写的回答。

词表查找是每个 token 一次八字节记录读取和少量载荷读取，没有大规模 CPU 内存搬运、
浮点运算或运行时模型参数生成。下一次 NPU 指令程序启动后，CPU 才发送前一个 token；
末 token 则在退出本轮前排空。是否实际重叠由每帧的 `overlapped_with_npu` 记录，不能仅从
软件函数的调用顺序推断重叠覆盖率。

32K 指 KV 容量与程序支持的上下文上限；验收还必须记录每轮实际历史长度。已有少量输入
的正确输出不能证明实际 32K 历史的推理语义或性能。

## 2. 编译期字节词表

`compiler/tvm_backend/token_byte_table.py` 将 ByteLevel BPE tokenizer 编译为 `NPUTOK1`。
它是完整词表的解码索引，不含模型权重或已知问题的回答。特殊 token 映射为空字节，缺失
的 ID 保持无效，不允许把非法输出静默显示为空。

所有字段均为小端。64 字节头部如下：

| 偏移 | 字段 | 位宽/取值 |
| --- | --- | --- |
| 0 | magic | 8 字节 `NPUTOK1\0` |
| 8 | version | uint32，1 |
| 12 | header_bytes | uint32，64 |
| 16 | vocabulary_size | uint32 |
| 20 | record_bytes | uint32，8 |
| 24 | flags | uint32，1，ByteLevel 原始字节 |
| 28 | reserved | uint32，0 |
| 32 | records_offset | uint64，64 |
| 40 | blob_offset | uint64 |
| 48 | blob_bytes | uint64 |
| 56 | total_bytes | uint64，不含保留区填充 |

每条记录包含两个 uint32：字节区相对偏移，以及标志和长度。后者 bit31 为有效位，bit30
为特殊 token，低 30 位为字节长度；单条长度上限为 4096 字节。初始化只读头部并检查边界，
查找时再检查该记录的合法性，不扫描或复制整个词表。

ByteLevel token 可能仅包含一个中文字符的一部分 UTF-8 字节，CPU 必须原样发送，不能为
每个 token 单独做有损 UTF-8 解码。终端使用持久增量解码器，直到收到完整字符才显示。
EOS 时若仍有未完成 UTF-8 字符则报错；达到生成上限时的截断字符另行处理，不能算成完整
文字的吞吐收益。

新导出器在 Q25FUL2 的 tokenizer 区域写入该表。已有包可通过工具生成一个新包：保留
命令、权重、常量、KV 及所有区域地址，仅替换 tokenizer 区域并重新计算包摘要。工具拒绝
覆盖原包。将表填充到原 tokenizer JSON 的长度可保持旧包的静态布局；这不是每 position
复制词表或指令。

## 3. UART 帧与原始输出的区分

每次输出先发送长度帧头：

```text
ESC ] 777;Q25T;<turn>;<index>;<token>;<context>;<program_cycles>;<overlapped>;<byte_count> BEL
<恰好 byte_count 个原始字节>
```

长度已知后，数据中的 ESC、BEL、NUL、换行均是载荷，不再作为控制分隔符。仿真器按
实际 UART 波形接收，记录最后一个字节停止位结束的周期。特殊 token 的空载荷保留身份
记录，但不推进“可见文字完成”时间。

帧号必须连续；重复的最后一帧只有在全部身份和载荷相同才可去重。前端在轮结束时检查
收到的帧数等于固件生成数，并检查整轮 UART 字节与独立 tokenizer 解码文本一致。
`--require-uart-text` 强制要求本路径，旧版只发 ID 的诊断固件不能混入文字性能验收。

导入的 UART RTL 带有仿真用 TX FIFO 调试回显，它发生在字节真正到达串行接收端之前，
不能参与输出或计时。前端将 simulator stderr 保存为二进制 `.sim.log.stderr`，仅从 stdout
中的波形解码记录生成界面。`.stdout` 为可读聊天界面，`.sim.log` 为 ASCII 遥测和 UART
控制记录。这样不需要修改 UART 硬件，也不会因调试回显与半个 UTF-8 字符交织而重复显示。

## 4. 计时合同

设核频率为 f，C0 为本轮 `TURN_BEGIN` 控制行串行接收完成时刻，C1 为第一个完整 Unicode
字符到达时刻，Cn 为最后一段完整文字到达时刻。令 N 为截至 Cn、参与已完成文字前缀的
非空 token 字节片段数，N1 为截至 C1 的对应数量。

$$
T_{first}=(C_1-C_0)/f,
\qquad R_{turn}=Nf/(C_n-C_0).
$$

本轮速度包含真实 prefill、推理及 UART 输出，起点不包含主机输入分词和输入 UART 传输。
同时单独报告首次文字之后的生成速度：

$$
R_{decode}=(N-N_1)f/(C_n-C_1).
$$

跨 token 字符在完整到达前不能定义 TTFT。空 EOS 和其他空特殊 token 不增加 N，不能用
其控制帧时间替代最后文字时间。实际频率可换算为 200MHz；该换算不等于 FPGA 布线已经
满足 5ns 时序。

三轮验收应同时报告各轮 TTFT、prefill/生成 token 数、实际 KV 长度、整轮文字速度、decode
速度、宿主仿真时间及错误状态。正式模型语义和 sampling 配置仍须独立核验；传输测试或
argmax 诊断图不能替代完整对话验收。实验数据和失败记录见功能及吞吐剖析日志。
