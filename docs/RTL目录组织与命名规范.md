# RTL 目录组织与命名规范

## 矩阵分组缩放重量化命名

原 `MQR4` 代号不再用于 RTL 模块、类型、实例或 RTL 测试目标。正式名称为
**矩阵分组缩放重量化（Matrix Group Requantization）**，统一前缀 `npu_matrix_group_requant_`，
实例前缀 `group_requant`，Make 测试入口前缀 `matrix-group-requant`。

“分组”指 W4 group 的 INT32 部分和分别使用静态 weight scale；“缩放重量化”包含宽定点
对齐累加、一次 token scale、输出归一化及末端一次 RNE，而不是每 group 独立舍入后再相加。

此次重命名只改变 RTL 工程组织。指令 opcode 数值、descriptor/profile/context 字段、
二进制魔数、位宽、时钟周期和请求/响应握手不变。已导出的模型无需重新编码。
编译器/CModel 的既有软件 ABI 名称、profile 名称和旧日志中的格式代号暂留作兼容标识，
不得据此重新引入同名 RTL wrapper 或第二份硬件实现。

## 目录层级

```text
rtl/
├── common/                         # 通用 RAM、FIFO、查表等基础组件
├── memory/                         # L1BUF、MIF 与 AXI master
├── control/
│   ├── frontend/                   # 指令接收、译码与 fetch
│   ├── scheduler/
│   │   ├── admission/              # 依赖检查与 event 登记
│   │   ├── dispatch/               # 就绪任务选择及派发
│   │   ├── lifecycle/              # 完成回收、控制事务与 fence
│   │   └── storage/                # cmd/descriptor/result/status RAM
│   └── system/                     # LSC、CRG、WDT
├── engines/
│   ├── matrix/
│   │   ├── array/                  # PE、乘法叶及分段加法器
│   │   ├── direct/                 # Direct 阵列控制与输入/输出
│   │   ├── group_requant/
│   │   │   ├── control/            # 分组任务阶段与寄存器
│   │   │   ├── datapath/           # 缩放、宽累加、RNE、写出
│   │   │   └── descriptor/         # 参数、profile、地址和上下文
│   │   └── scalar/                 # 可选通用兼容路径
│   ├── complex/
│   │   ├── control/                # 任务和控制阶段
│   │   ├── descriptor/             # 参数与合法性检查
│   │   ├── arithmetic/             # 可复用算术组件
│   │   ├── streams/                # 连续发射的流算子
│   │   └── memory/                 # L1 客户端路由与请求 FIFO
│   ├── dma/{control,datapath,streams}/
│   ├── context/                    # Matrix/Vector 共享访存
│   └── vector/                     # 向量引擎
└── top/
    ├── axi/                        # NPU AXI slave 接口
    └── interconnect/               # L1/MIF 客户端连接与危险检查
```

顶层 engine、scheduler 和 core wrapper 留在本层；package 与其职责子模块放在一起。
不设置 `misc` 或按版本编号分目录，也不保留转发旧模块名的 wrapper。文件、module 和 package
名称保持一致；大量成组信号通过明确请求/返回记录传递。

## 构建和验证

RTL Makefile 对生产引擎目录递归收集模块，并显式排列有依赖的 package；测试平台不混入
生产源列表。SoC、VCS 和 Vivado Tcl 同步登记新路径。仍使用同一份 NPU RTL，不在 SoC
目录复制实现。后台源码同步需要先将新路径纳入 Git，再移除远端对应的旧路径，不能依靠
双份源文件并存来维持构建。

```sh
make -C rtl module-line-audit lint
make -C rtl/engines lint
make -C soc filelist-check
make -C rtl/engines matrix-group-requant-exec matrix-group-requant-group-pipeline \
  matrix-group-requant-profile matrix-group-requant-long-group complex-throughput
make -C rtl control-test engine-test system-test
```

功能门禁保持数值、回压、错误排空及任务完成断言。原严格 group 发射间隔目标仍需独立的
`+strict-performance` 验收，不得将目录整理和功能测试通过解释为吞吐提升。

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
