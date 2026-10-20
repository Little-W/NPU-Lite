# Qwen2.5 CPU 与 CModel 的 32K 上下文上限实推验证

## 2026-10-20：测试定义与执行环境

本次验证使用真实 Qwen2.5-0.5B-Instruct AWQ 衍生模型、完整 ChatML 前缀、真实 prefill、
逐 token 生成和跨轮持久 KV。`--max-context-tokens 32768` 表示可配置上限；实际 KV 占用
另行记录。本轮没有把 KV 填充至 32768，因此不作为满 32K 输入长度的检索精度或吞吐验收。
不使用预置前缀 KV、teacher forcing、裁短前缀或合成缓存。

构建和执行位置为 `ssh ua437-tcp-relay`。当前工作树通过 `-O3 -march=native -fopenmp`
构建；构建目录为 `/tmp/npu_precision_validation/chat32k_20261020/`。原有验证任务的二进制
与后续边界修复构建分别放在 `bin/`、`bin_bounded/`，不覆盖运行中的程序及共享库。

CPU 与 CModel 使用同一包：

```text
/media/proj_tmp/Transformer_NPU/.work/qwen2_5_0_5b_int4/qwen25_mqr4_v25_perchannel_head_release.npu
SHA-256: 8bb7900988d21a1d2f06850a274ed86812c5a53fe6fa5aaaf67c630277ea4ae2
```

这是当前 Make 默认的 v25 发布包，并非旧 v20 实验包。本次远端未找到历史 v26 `.npu`
文件，因此没有把现存的 scale-correction 文件伪称为已重导出的 v26 模型。包内模型配置为
24 层、hidden=896、14 个 Q head、2 个 KV head、head_dim=64、词表 151936。包的
指令合同为 group-128、per-token A8、W4、宽累加、动态 INT16 出口、1 MiB L1。

必须区分本次 CModel 聊天后端和纯 NPU 全图：当前 `--backend cmodel` 通过真实指令编码、
提交和 CModel 执行 Linear 的 Dynamic A8、ACCUM/REDUCE/FINAL、DMA 和 FP32_MAC；
Norm、RoPE、Attention、SwiGLU、残差仍走与 CPU 共用的 FP32 block reference。
所以其 Linear 周期不等于完整 SoC 周期，也不能据此宣布 SoC 达到某个 token/s。

采样参数统一为 temperature=0.7、top-p=0.8、top-k=20、repetition penalty=1.1、seed=42。
CPU 设置 16 个 OpenMP 线程，CModel 设置 12 个。CPU 和 CModel 的记忆、开放会话四个
任务独立并行启动；未因进度日志暂时不增长就重启任务。

远端日志目录：

```text
/media/proj_tmp/Transformer_NPU/.work/logs/qwen25_cpu_cmodel_32k_20261020/
```

每个 case 分别保存 `.stdout` 正文、`.stderr` 进度与 token 指标、`.json` 检查结果、
`.input.txt` 完整输入、`.launcher.log` 启动器结果。`source_sha256.json` 保存构建时源码
指纹。历史程序正文中的默认 `Qwen3` 标签是共用前端的显示名称；模型形状及实际包均已
核对为 Qwen2.5。新增验证器显式设置模型标签，后续运行不再沿用该显示默认值。

## 首批已完成结果

| 后端／用例 | 上限 | 实际最大 KV | 生成 token 数 | 真实墙钟时间 | 结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| CPU／三轮记忆 | 32768 | 117 | 18，不含 EOS | 41.80 s | 事实和自然结束检查通过 |
| CPU／三轮开放中文 | 32768 | 690 | 582，不含 EOS | 104.72 s | 执行完成，语义不能直接判为通过 |
| CPU／当前程序三轮开放复核 | 32768 | 690 | 582，不含 EOS | 69.41 s | 与旧程序全部 token ID 一致，严格语义未通过 |
| CModel／三轮记忆 | 32768 | 117 | 18，不含 EOS | 1213.25 s | 事实、自然结束和 CPU token 对照通过 |
| CModel／宿主加速版三轮记忆 | 32768 | 117 | 18，不含 EOS | 78.07 s | 与原版 token、周期和 DMA 计数一致 |
| CModel／三轮开放中文，宿主加速版 | 32768 | 779 | 671，不含 EOS | 632.53 s | 三轮自然结束，严格开放语义未通过 |

CPU 记忆用例三轮分别输出 `已记住。`、`314159`、`Qwen 314159`；所有轮次均输出 EOS，
KV 长度单调增长，没有重置会话。开放用例采用版本控制中的
`compiler/tests/data/qwen25_open_three_turn_zh.txt`，每轮上限 341 token，总输出上限 1023。
实际各轮生成 136、274、172 个 token，KV 终点分别为 182、489、690，三轮均自然结束。

CModel 的三轮记忆测试随后正常退出，退出码 0；响应与 CPU 完全相同，含三个 EOS 的
21 个 token ID 也逐项相同。对照报告为 `memory_comparison.json`：模型包哈希一致、
两端 32768 上限、三轮事实语义、全 token ID 相等及实际上下文未越界五项检查全部通过。
它验证的是一次持续会话，而非每轮新建 KV；prefill 分别只计算 45、19、35 个未缓存 token。
实际窗口仍只有 117 token，报告的 `full_32k_occupancy_verified` 明确保持为 false。

为缩短长对话验证的宿主时间，随后增加连续 DMA 功能复制及精确整数宿主 SIMD，提交为
`29bd833`；没有减少实际 prefill、替换模型输出或减少模拟周期。完整三轮记忆从 1213.25 s
缩短至 78.07 s，三轮 token ID、所有 `QWEN_MQR4_TOKEN_PROFILE` 记录仍逐项一致。
推导、功能回退条件及对照见 [CModel 宿主加速验证记录](CModel功能仿真宿主加速验证记录.md)。

人工阅读开放正文发现：第一轮自我介绍基本相关；第二轮把推理加速混入训练加速；第三轮
列出五条建议，但部分内容空泛，不能视为严格回答了全部问题。该结果只能证明会话执行、
流式输出和持久 KV 工作，不能把进程退出码 0 等价为语义正确。已额外启动同提示、同采样的
AWQ 浮点算子 CPU 基线 `awq_float_open.*`，用于辅助判断原始模型能力与量化误差；自由
采样对话历史分叉后的差异也不能直接解释为单层量化误差。

该 AWQ 浮点算子对照随后完成：墙钟 83.16 s，实际 KV 最大 692，三轮输出 64、180、341
个非 EOS token；第三轮达到 token 上限，没有自然停止。第二轮同样通过训练过程来解释推理
加速；第三轮把 NPU 错误展开为“非图处理单元”，并把选用 GPU/NN 当成 NPU 设计建议。
因此本次专业问答偏差不是量化后才出现的独有症状，但这也不构成量化回答全部正确的证明。
本基线保留 AWQ 权重、采用浮点算子，并非 Transformers/Python 原生全精度模型验收。

## 验证中发现的上下文容量问题

原 `trimmed_prompt()` 仅限制输入前缀，生成循环继续使用完整 `max-new-tokens`，因而
`prompt_tokens + generated_tokens` 可能超过声明上限。修复后的合同为

$$
N_{\mathrm{generate}}=\min(N_{\mathrm{request}},\ C_{\max}-N_{\mathrm{prompt}}).
$$

减法前检查 `prompt >= capacity`，避免无符号下溢。历史裁剪按完整 user/assistant 对进行，
并为至少一个响应 token 留出空间；不能在单个请求中途越过容量。生成预算的测试覆盖
32767、32768、32769 前缀以及空容量边界。实际模型的小窗口测试和最终结果在后续追加，
不把头文件辅助函数测试冒充为满 32K prefill 测试。

远端前端测试 7 项通过。修复后 CPU 以 48-token 总窗口执行同一首轮事实输入：实际输入
45 token，仅生成 `已记住。` 的 3 个 token，最后一次 KV 长度为 47，未为读取 EOS 再执行
一次前向；输入加可见响应正好为 48。修复后 CPU 的 32K 上限三轮记忆复跑同样通过，
实际 KV 最大 117，日志为 `cpu_memory_bounded.*`。该次墙钟 13.05 s 与先前 41.80 s 的
并发负载不同，不能用两者比值宣称容量修复带来推理提速。CModel 随后也完成相同小窗口实推：
仅生成 `已记住。`，token 指标最后停在 context=47、KV=47，正文返回输入提示符并执行
`/exit`；没有再为 EOS 执行前向。该小窗口进程由独立启动器拉起，未单独保存退出码，
结论限定为正文、token 数量和实际容量边界检查通过。

另用 46-token 容量直接复现修复前后的行为：相同 45-token 输入，旧程序输出三个 token 的
`已记住。`，在 KV=48 时才读取 EOS，已经超过配置；新程序只输出单 token `已`，KV=45，
输入和可见输出合计 46。日志分别为 `cpu_capacity46_before.*` 与
`cpu_capacity46_bounded.*`。该结果验证的是容量约束生效，不把容量耗尽导致的短回答误判为
记忆能力退化。实现与首批验证记录提交为 `7e5e73a`。

新增可复现入口：

```bash
python3 compiler/examples/qwen3_int8/qwen25_context_acceptance.py \
  --chat /path/to/qwen25_chat --package /path/to/release.npu \
  --backend cmodel --case memory --max-context-tokens 32768 \
  --max-new-tokens 32 --threads 12 --output-prefix /path/to/cmodel_memory
```

开放中文测试改用 `--case open --max-new-tokens 341`。CPU 改用 `--backend cpu`。
验证器记录包与程序哈希、实际 KV 长度、每个 token、自然结束状态和正文；开放语义始终
保留为人工检查项，不用关键词出现替代对回答内容的审阅。

## 2026-10-21：完整三轮开放会话完成与人工判定

当前宿主加速版 `cmodel_open_simd.*` 完成完整真实 prefill 和三轮生成，退出码 0。
每轮分别生成 175、212、284 个非 EOS token，KV 终点为 221、466、779；所有轮次都自然
输出 EOS，未触及 341-token 单轮输出上限。测试没有卡死，没有在轮间重置 KV，没有使用
固定前缀 KV。每轮的实际 token 和墙钟指标均保存在 `.stderr`，正文独立放在 `.stdout`。

人工阅读得到的结论是：**执行、容量约束及受控数字记忆通过；开放技术问答的严格语义未通过。**
主要证据为：

1. 第二轮将“人工智能加速器”解释为“基于深度学习的算法”，并把加速效果归因于不必收集
   大量训练数据。这不是正确的 NPU 推理加速原理。
2. 第三轮把第一轮总结为“人工智能加速器”，但实际第一轮是自我介绍；因此仍存在多轮主题
   回顾混淆。虽然最终给出五条建议，其中多项仍围绕生成预训练模型，不能判为正确回答。
3. CPU 量化后端与 AWQ 浮点算子基线也存在训练／推理混淆；浮点基线还错误展开 NPU。
   所以不能把全部问题都归因于量化，但也不能因此认定 CPU/CModel 的所有数值差异无害。
   自由采样形成不同历史，本次不构成固定历史 logits 的数值等价证明。

`acceptance_summary.json` 分别保存执行、记忆与开放语义结论，明确设置
`memory_semantics_passed=true`、`open_technical_semantics_passed=false` 和
`full_32k_occupancy_verified=false`。最大上下文设置 32768 与实际占用 779 必须分开解读，
本次不宣称满 32K 长度的记忆检索、语言精度或速度已验收。

两个较慢的重复开放任务 `cmodel_open.*`、`cmodel_open_fast.*` 在当前完整任务完成后停止。
停止前，其已观测 token 均与完整宿主 SIMD 版本的对应前缀完全相同：原版观测到第一轮
176 个 token（含 EOS），DMA-only 版观测到第一轮 176 个、第二轮 149 个 token。
原始 stdout/stderr 保留；JSON 用 `superseded` 和取消原因标识，不能把受控停止误读为
模型推理卡死或验收通过。清理记录为 `superseded_runs.json`。

容量修复与宿主加速后的同一个可执行文件也完成 CPU 后端三轮开放复核，退出码 0，
各轮仍为 136、274、172 个 token，全部自然结束；582 个响应 token 及三个 EOS 与原 CPU
记录完全相同。该次墙钟为 69.41 s，当前正式正文为 `cpu_open_current.stdout`。
两次 CPU 时间受宿主并发负载影响，不能据此声称 CPU 数值算法提速；本次证明的是容量修复
和 CModel 宿主优化没有改变 CPU 实际输出。

主要完整正文为 `cpu_open_current.stdout`、`cmodel_open_simd.stdout`；受控记忆正文为
`cpu_memory_bounded.stdout`、`cmodel_memory_simd.stdout`。当前生产源码指纹另外保存在
`optimized_source_sha256.json`，每个正式结果 JSON 还保存实际程序和 CModel 共享库哈希。
