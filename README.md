# Transformer NPU

本仓库保存 Transformer NPU 的可执行设计代码、验证代码、构建脚本与设计文档。

## 文档

- [文档分类与实验日志目录](docs/README.md)

- [模型编译与部署](docs/模型编译与部署.md)
- [NPU 指令与硬件架构设计 Spec](<docs/NPU 指令与硬件架构设计 Spec.md>)
- [模型编译器与软件驱动设计](docs/模型编译器与软件驱动设计.md)
- [面向 Transformer、LSTM、GRU 和 RNN 加速的 NPU 设计目标](docs/面向Transformer和LSTM加速的NPU设计目标.md)

## 目录

| 目录 | 内容 |
|---|---|
| `rtl/` | SystemVerilog RTL、模块测试、系统测试和综合脚本 |
| `cmodel/` | C 参考模型、单元测试和模型端到端示例 |
| `compiler/` | 模型前端、低层 JSON IR、汇编器和测试 |
| `driver/` | C 驱动库、测试和示例 |
| `axi_tvip_test/` | AXI TVIP/UVM 验证环境 |

## 常用命令

从仓库根目录运行：

```bash
make compiler-test
make cmodel-test
make driver-test
make rtl-lint
make rtl-test
```

完整 RTL 测试耗时较长。Vivado 100 MHz 流程位于 `rtl/syn/vivado_100mhz`：

```bash
make -C rtl/syn/vivado_100mhz synth-only
make -C rtl/syn/vivado_100mhz syn
```

目标器件和时钟周期可以在命令行覆盖：

```bash
make -C rtl/syn/vivado_100mhz syn \
  PART=xcvu13p-fhgb2104-2-i PERIOD_NS=10.000 JOBS=1
```
