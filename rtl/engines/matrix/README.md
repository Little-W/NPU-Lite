# 矩阵引擎目录

`npu_matrix_engine.sv` 负责在 Direct、分组重量化和可选 scalar 路径间选择任务及共享 L1 端口。
子模块按计算职责组织，package 与使用它的模块放在同一目录。

| 目录 | 职责 |
| --- | --- |
| `array/` | 可重构 PE 阵列、4×8 乘法叶、分段加法器和部分和 |
| `direct/` | 外积阵列控制、输入/输出、profile 存储及直接重量化 |
| `group_requant/control/` | 分组缩放重量化任务的 setup、accum、reduce、final 控制及寄存器 |
| `group_requant/datapath/` | group 宽累加、缩放乘法、公共指数对齐、最终 RNE 和写出 |
| `group_requant/descriptor/` | 描述符/profile 解码、地址派生和动态缩放上下文 |
| `scalar/` | 通用兼容 scalar 路径；是否实例化由既有配置选择 |

正式名称为“矩阵分组缩放重量化”（Matrix Group Requantization），代码前缀为
`npu_matrix_group_requant_`。该路径先缩放并宽累加各 weight group 部分和，再应用 token scale，
最后执行输出归一化和一次 RNE。软件包历史格式标识仍保持原二进制值，不改变已有模型布局。

多位宽共享端口、部分积拼接、累加位宽证明与实际重量化带宽见
[Matrix 多位宽共享端口与数值边界审查](../../../docs/Matrix多位宽共享端口与数值边界审查.md)。
模式只改变统一物理接口中的有效切片及算术解释；原始部分积不能当作独立的完整乘积。

Direct 重量化响应使用 `ROW_REQUANT_LANES×32` bit 的共同端口（正式两 lane 为 64 bit），
各输出 dtype 只在末端选择打包切片。1024-bit 写回面板是独立的存储布局，不代表
32 个有效重量化结果。可用 `make -C rtl/engines matrix-quant-output-width` 校验端口和尾列打包。
