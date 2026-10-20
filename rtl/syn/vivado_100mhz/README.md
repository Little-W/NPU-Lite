# NPU 单核 Vivado 时序检查

该目录使用 Vivado 2024.2 对 `npu_single_core_top` 执行综合、布局和布线。
默认目标器件是 `xcvu13p-fhgb2104-2-i`（`XCVU13P-2FHGB2104I`），两个时钟均按 200 MHz（5 ns）约束。
器件默认值统一读取 `soc/vivado/fpga_target.part`；可用 `PART=...` 显式复现历史器件。
UltraScale+ 的 OOC 时钟源使用 `BUFGCE_X0Y0`。远端 Vivado 必须安装对应器件支持，缺失时立即报错，不能回退到 Artix-7。

运行方式：

```sh
cd "/home/etc/FPGA/Transformer_NPU/rtl/syn/vivado_100mhz"
make clean
make syn
```

主要结果位于 `build/`：

- `summary.txt`：器件、目标周期、最差 setup slack 和最差 hold slack；
- `summary_post_synth.txt`：综合后的主要时序和资源数字；
- `summary_post_route.txt`：布线后的主要时序和资源数字；
- `timing_summary_post_synth.rpt`：综合后的时序摘要；
- `timing_paths_setup_post_synth.rpt`：综合后的详细 setup 路径；
- `timing_summary_post_route.rpt`：布线后的时序摘要；
- `timing_paths_setup_post_route.rpt`：布线后的详细 setup 路径；
- `clock_utilization_post_synth.rpt`：综合后的时钟资源报告；
- `clock_utilization_post_route.rpt`：布线后的时钟资源报告；
- `utilization_post_route.rpt`：层次化资源使用报告。

输入、输出延迟均设为 1.0 ns，时钟不确定度设为 0.2 ns。`core_clk_i` 与 `noc_clk_i` 被声明为异步时钟组；跨时钟数据必须通过设计中的异步 FIFO。

运行前先执行 `make clean`，不要复用旧的 `build/` 报告。脚本每次都会重新读取 RTL 和 XDC 并执行综合，不提供从旧综合检查点继续验收的入口。若源文件发生变化，必须重新执行完整流程，最终结论以最新的 `summary.txt` 和详细时序报告为准。

GROUP_REQUANT final-RNE 子模块的同参数 OOC A/B 可单独运行：

```sh
make group_requant-final-rne-ooc-ab \
  BUILD_DIR="/media/proj_tmp/Transformer_NPU/.work/group_requant_final_rne_ab" \
  PART=xcvu13p-fhgb2104-2-i PERIOD_NS=5.000 JOBS=2
```

该目标将 `HEAD` 中的 RTL 与当前工作树 RTL 各自冻结到独立目录，并记录 source SHA-256、LUT/FF、时序摘要和综合检查点。它只用于筛查候选，不替代 Matrix engine 或 SoC 层级的面积、时序与吞吐验收。按项目约定，应在远端执行该目标；本机不启动 Vivado。


完整 OOC 的 `summary.txt` 记录 `post_route_timing_check`。布线后 setup/hold
slack 必须非负、失败端点数必须为零；缺失或非数字 slack 也会报错并以状态 2
退出。只完成综合、只生成报告、或进程退出状态为零都不能单独作为时序通过证据。

VU13P 可设置 `NPU_OOC_SLR=SLR0` 将当前 NPU 的放置限制在一个 SLR 内，减少跨 SLR
连线。默认不限制区域；单 SLR 配置必须检查 `physical_region_utilization.rpt`，不适合
资源超过该区域容量的大阵列。区域约束不改变 5 ns 时钟、I/O 延迟或异步 FIFO 要求。
