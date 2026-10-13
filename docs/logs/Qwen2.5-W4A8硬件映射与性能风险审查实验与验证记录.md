# Qwen2.5-W4A8硬件映射与性能风险审查：实验与验证记录

原设计文档中按日期追加的实验和实施内容保存在此。记录描述当时版本，不代表当前验收状态。

## 2026-09-12：Complex SIMD 的 CModel 同步复核

最新 mixed-FMA 合并已经同步了 **功能语义**。主仓库
`cmodel/src/npu_complex.c` 与 mixed-FMA 来源仓库对应文件的 SHA-256 均为
`fcefe4a0efd0b0bda726574f055dc28f4760d6d94280de5344e0e2dcd6a523c4`；CModel、
inline decoder、driver 和 assembler 都识别 `MIXED_FMA`、FP32/FP16
`ADD/SUM/MAC`、I2F/F2I 等格式。现有 CModel 优化构建的 44 项回归全部通过，
其中包括 `matrix_mqr4`、`complex`、`inline` 和 `wire_e2e`。因此新指令的解码与
数值参考不是当前缺口。

但是 **周期模型和尚未更新的 Qwen 静态图没有同步 SIMD 实际路由**：

1. `cmodel/src/npu_core.c:npu_complex_timing()` 仍把所有 Complex 函数统一按
   `ceil(elements / 4)` 计组，只对函数增加一个固定 latency。它没有复现 RTL 的
   descriptor eligibility、FP16×8/FP32×2 lane 数、QLT1 首次建表/命中状态，也没有
   区分 generic controller 和各 stream controller。
2. RTL 仅在描述符满足严格格式、步长、地址和不重叠条件时，把 RoPE、FP32
   ADD/SUM/MAC、MIXED_FMA/I2F 分流到专用 stream；普通 ACT、Softmax、Norm 和
   Requant 仍会进入兼容 controller。
3. 对 256 元素 INT8 SiLU，CModel 当前公式给出 `97` 周期。现有 RTL 回归的同一
   任务实测为：QAT1 legacy `122136` 周期，QLT1 首次建表 `122927` 周期，QLT1
   缓存命中 `1604` 周期。即使采用 QLT1 命中，当前 CModel 也仍乐观约 16.5 倍；
   legacy 路径则相差约 1259 倍。
4. 已生成的旧静态 Qwen position-0 图没有 opcode 47 `MIXED_FMA`。它仍大量使用
   ACT、Softmax、Norm、RoPE、ADD/MUL_RESCALE 和 standalone Requant；因此不能因
   RTL 已加入 mixed-FMA SIMD 就假定模型自动获得相应吞吐。

这会直接污染 token/s 判断。旧静态 CModel position 0 的 Complex active 约为
`0.354 Mcycle`，同一代 RTL SoC 数值回归在失败点累计约 `23.679 Mcycle`；虽然后者
还包含实际握手和任务等待，约 67 倍的差距已经足以否定现有 CModel Complex 周期作为
SoC 性能代理。后续验收必须先按 RTL route 重写周期模型，并让编译器显式生成满足
stream eligibility 的描述符；QLT1、Norm、Softmax 和 Requant 还要分别给出命中率、
切片长度与周期证据。

另一个独立的 P0 缺口是 MQR4：当前 v20 CModel 通过 C++ runtime 直接调用
`npu_matrix_mqr4_wide_dynamic_execute()`，并没有对应的 cmd128、driver 提交和 RTL
执行状态。因此这个入口可以做 CPU/CModel 数值对照，却不是 RTL 同构 CModel。现有
Direct MQR3 会在每个 AWQ group 后舍入并回写 32-bit 结果，Complex SIMD 也不能保留
PE 内部 partial 并等价完成 64--72 bit common-exponent 累加。完整 CModel/SoC 对话
必须在 MQR4 Direct profile mode 和上述 Complex 周期合同接通后重跑，旧 v7/MQR3
结果只保留为结构及性能基线。
