# FPGA 综合目标切换记录

## 2026-10-20：切换为 XCVU13P-2FHGB2104I

本次按用户要求将默认综合目标从 XC7A200T 切换为
`XCVU13P-2FHGB2104I`，配置中的 Vivado part 为
`xcvu13p-fhgb2104-2-i`。AMD 官方封装资料列出该器件的
[FHGB2104 封装](https://www.xilinx.com/support/package-pinout-files/ultrascale-pkgs.html)。

### 实现范围

- `soc/vivado/fpga_target.part` 是公共默认值；SoC、NPU 单核、Matrix、Complex、重量化及控制器/PE 子模块 OOC 入口均读取该配置。显式 `PART=...` 允许复现历史器件。
- 取消 SoC/NPU 验收脚本中锁定 Artix-7 的器件检查，增加器件安装检查；缺少目标器件时立即终止，不自动换用其他器件。
- UltraScale+ 的 OOC 时钟源改为 `BUFGCE_X0Y0`；显式选择 7 Series 时仍使用 `BUFGCTRL_X0Y0`。
- 资源硬上限改为查询 Vivado part 的 `LUT_ELEMENTS`、`FLIPFLOPS`、`DSP`、`BLOCK_RAMS`，不继续使用 A200 容量。
- 默认输出目录包含器件和频率，防止不同器件报告混用。全 SoC 100 MHz、模块 OOC 125 MHz、1 MiB L1 和现有面积/存储映射门禁均保持原配置。
- XC7K325T 专用板级 shell、引脚 XDC、DDR3 MIG 工程保留为对应板卡流程；它们不构成 VU13P 板级工程。历史面积/时序报告保留原器件身份。

### 远端验证与限制

验证主机：`ua437-tcp-relay`；工具：Vivado 2024.2。本机未启动编译或综合。

| 检查 | 结果 |
| --- | --- |
| 公共目标选择、显式历史覆盖、时钟站点选择、器件属性查询及缺失器件拒绝 | `FPGA_TARGET_TEST_PASS` |
| SoC 时钟、通用功能配置、资源溢出及布线 hold 门禁回归 | `SOC_FPGA_ACCEPTANCE_TEST_PASS` |
| Matrix/Complex OOC 125 MHz、综合策略及新器件参数传递 | 通过 |
| SoC/NPU Make 命令预览 | 默认传入 `xcvu13p-fhgb2104-2-i` |
| 实际 Vivado 器件查询 | `get_parts -quiet xcvu13p-fhgb2104-2-i` 为空；`get_parts -quiet xcvu*` 也为空 |
| 生产 SoC 综合入口预检查 | 正确以非零状态终止，提示安装目标器件支持；没有启动 RTL 综合或回退器件 |

远端当前安装缺少 Virtex UltraScale+ 器件支持，因此**尚无新器件综合、布局布线或时序通过结果**。
配置测试中的人工资源容量只用于检查器逻辑测试，不是 VU13P 实测资源报告。

远端证据目录：`/tmp/npu_target_check/`，其中 `check.log` 是实际目标器件查询，
`list.log` 是已安装器件/属性查询，`config_tests.log` 是配置回归与 Make 命令预览，
`production_preflight.log` 是生产 SoC 入口的实际拒绝记录。
安装对应器件支持后，需重新执行全 SoC 与各模块综合，才能更新面积与时序结论。
