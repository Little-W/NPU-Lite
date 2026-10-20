# NPU 数值精度与异常监测实施记录

## 2026-10-20：Matrix 诊断旁带与 FINAL 范围契约

本轮优先落实精度损失可观测性。设计定义见
[数值精度与异常监测设计](../NPU数值精度与异常监测设计.md)。

- 为 FINAL RNE 增加独立 `saturated_o`；合法饱和继续按 INT16 范围输出，不触发 NUMERIC_EXCEPTION。
- Matrix、Matrix/Vector、计算集群将结构化事件旁带传给 LSC。三类事件分别保存保持型状态、
  32-bit 饱和计数及首条命令；W1C 按类别清除，同拍新事件优先，软件复位计算流水不清记录。
- 新增 `0x0380–0x03b0` CSR，驱动头和 LSC CModel 同步定义；CModel 功能事件接入周期桥。
- 发现 CModel FINAL 依靠宿主 `__int128` 可接受超出 RTL signed64 对齐域的值，现加入 signed64
  及最大 15-bit 对齐检查。合法数值保持原结果；超界按 NUMERIC_EXCEPTION 返回并报告类别 1。
- 修复 RTL Makefile 中 `npu_complex_register_write_pkg` 必须先于 control-step package 的依赖顺序。

远端机器为 `ua437-tcp-relay`，源码直接同步当前工程。测试构建置于
`/tmp/npu_precision_validation`，避免污染已有模型和综合输出。远端系统盘空间不足时，清理
可重新生成的编译缓存，以及已确认没有运行进程使用的 `.work/rtl_verilator` 目录中的
`.o/.a/.gch` 文件；未删除源代码、模型包、日志或正在运行的仿真目录。

已执行的验证与证据：

| 检查 | 证据与结论 |
| --- | --- |
| 独立 RNE 数值测试 | 2,823 组向量，包括正负端点、半值、所有 0–255 shift、随机 signed95 输入；除法/余数 oracle；通过 |
| 诊断寄存器单元测试 | 事件消失后保持、多类别独立、首条身份保持、W1C 同拍新事件优先；通过 |
| LSC/CRG/WDT RTL | CSR 读写、诊断跨计算流水软件复位保持、W1C 清除及原有中断测试；通过 |
| 全核 RTL lint | 修复 package 顺序后通过；现有 warning 未以全局屏蔽替代修复 |
| RTL 模块行数 | 155 个模块、非注释代码超过 1,000 行的模块为 0 |

真实 GROUP_REQUANT 集成测试在 L1 回压下验证：正负两个 FINAL 输出饱和都保持任务成功，
计数恰为 2；非法 legacy 高字被拒绝并产生 1 次内部范围错误；低 7 位非零的 multiplier
被拒绝并产生 1 次非法量化参数事件。三类状态、计数和首条命令互不混淆。

CModel 验证进一步暴露 legacy 参数校验原先只检查 multiplier 为正，没有检查规格化最高位和
低七位。现在普通读取、直接指针快路及动态 activation multiplier 都检查相同的 24-bit 有效
尾数合同。FINAL 先计算整个 tile 的码再写回，与 RTL 的结果暂存顺序保持一致。

当前工作区的 CModel 为 44 项中 42 项通过；修改前的工作区快照同样失败于 Vector 的 1407 行
与 inline 的 367 行。本轮新增的 Matrix 饱和/溢出/非法参数、LSC W1C 和功能到周期模型桥接
测试均通过；原有两项失败不能宣称已修复。对暂存区树 `7cb97f6377d9abe336e00a7deff5deae14db36af` 独立导出源码构建后，同样为
42/44，通过本轮相关检查，仅失败于相同两项。暂存区不包含本轮开始前已有的其他未提交修改。

复现命令（在远端工程目录执行）：

```bash
make -C rtl numeric-precision-test BUILD_DIR=/tmp/npu_precision_validation/rtl
make -C rtl numeric-integration-test BUILD_DIR=/tmp/npu_precision_validation/rtl
make -C rtl lint module-line-audit
make -C cmodel -j8 BUILD_DIR=/tmp/npu_precision_validation/cmodel test
```

原始日志在远端 `/tmp/npu_precision_validation/`：`group.log`、`lsc_build.log`、
`round_build.log`、`lint.log`、`module_lines.log`、`cmodel.log`、`baseline.log`，以及暂存区独立
验证的 `staged_cmodel.log`、`staged_rtl.log`。主要日志同时保存在本机
`.work/precision_observability/evidence/`。
完整长对话、FP16 宽累加、PV FMA、RoPE/KV 范围优化和 LM Head 静态包检查仍需继续推进，
本记录不把监测功能通过表述为完整精度优化完成。
