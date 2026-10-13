# RTL目录组织与命名规范：实验与验证记录

原设计文档中按日期追加的实验和实施内容保存在此。记录描述当时版本，不代表当前验收状态。

## 本轮验证结果

远端 `ua437-tcp-relay`、Verilator 5.048 下，目录整理后的以下检查通过：

- 146 个生产模块的行数审计，超限 0（仅测试使用的 FP32 乘法参考已迁至 `tb/reference/`）；RTL lint、SoC filelist 和 integration lint。
- Control/Engine/System 回归；Complex 普通与回压连续流、input-cache。
- 矩阵分组缩放重量化 scale-align、v2/v3/v4 完整执行、compact profile、K=256/896/4864、
  Direct/scale 窗口重叠、错误排空与分批行状态；另注入 FINAL 第 0/3/15 个响应故障。
- SoC chat 的 full、interactive 和 smoke 三种配置 lint；这仅验证编译和层级连接，
  不代表本轮执行了完整模型对话或语义验收。

日志根目录：`/media/proj_tmp/Transformer_NPU/.work/organized_rtl_validation_20261011/`。
本轮还将 scale-align 组合响应集中到单个过程，修复跨过程旧值依赖；关闭 FP16 mixed 路径时
仅由 arithmetic fabric 驱动响应记录，避免多驱动。指令数值 ABI 与模型 package 不变。
