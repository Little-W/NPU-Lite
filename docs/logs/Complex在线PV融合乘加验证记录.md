# Complex 在线 PV 融合乘加验证记录

## 2026-10-20：以共享 FP32 FMA 取代分离 MUL/ADD

### 修改与数值合同

- `npu_complex_online_softmax_pv.sv` 对每个有效 score 使用 `n=FMA(p,V,n)`，取消舍入后乘积
  回写和第二轮 ADD 遍历。V bank 与分子 bank 同步预取，直接写分子 bank；保留旧最大值
  变化时的状态重缩放、FP32 分母及 FINAL 乘倒数。
- 沿用四逻辑 lane 到两逻辑请求入口的 pair-share；正式 fabric 再共享一条物理 word FMA，
  不增加 RAM 或浮点运算实例。leaf 对照另有两条独立物理 FMA，不能与正式 fabric 混用资源口径。
- CModel 用 `fmaf` 实现相同更新，NaN 规范化，Inf 不再在中间乘积阶段被有限饱和值替代。
  CPU 浮点 attention 也显式使用 `std::fma`。该行变更不证明 CPU 完整 attention 的分片、
  指数近似与在线 RTL 相同；严格 INT16 context 分支没有改成浮点。
- 不改变指令、descriptor、状态区布局或 ABI；舍入语义由两次改为 fused 一次，旧二进制的
  部分末位允许因正确融合而变化。

### 同平台周期对照

基线为 `0fb61b2` 的隔离暂存树，使用原始 PV bench 的四条私有向量 FMA 与独立标量数学。
候选使用相同原始 bench 和资源配置，未加入后续新增 case。以下仅比较相同任务和配置：

| 任务 | 基线周期 | 融合周期 | 减少周期 | 降幅 |
| --- | ---: | ---: | ---: | ---: |
| INIT，2 项 | 1068 | 1004 | 64 | 5.99% |
| UPDATE，2 项 | 1632 | 1568 | 64 | 3.92% |
| INIT，4 项中 3 项有效 | 1499 | 1403 | 96 | 6.40% |
| INIT，128 项 | 55501 | 51405 | 4096 | 7.38% |
| UPDATE，128 项 | 56065 | 51969 | 4096 | 7.31% |
| FINAL | 609 | 609 | 0 | 0% |

128 项 INIT 的 L1 请求仍为 4291，UPDATE 仍为 4326；消除的是内部 bank 的乘积回写与
向量 ADD，不应宣称 DDR 或 L1 流量因此减半。每项从 64 MUL+64 ADD 变成 64 FMA；旧状态
重缩放和 FINAL 的算术量保持。标量 EXP 与既有访存仍占大量时间，因此算术操作减少并不等于
整个算子周期减半，更不能外推完整模型 token/s。

### 独立数值与协议核验

抵消向量使用二进制输入，而非从候选 RTL 推导期望：

```text
weight = 3f475f7d   (当前 EXP(-0.25) 的值)
V      = 3f800001
old_n  = bf475f7f   (负的单独舍入乘积)
fmaf   = b2e2820c
```

原先 MUL/ADD 得到 0；融合结果与宿主 libm `fmaf` 一致。RTL 检查全部 64 lane；CModel
另覆盖 7 种 V 尾数、INIT 后清除旧状态、最大值升高后的重缩放，以及最大值不变时整片与
四次单项更新的状态逐位一致。最大值变化会改变舍入顺序，不对任意分片声称 bit 相同。

`make -C rtl online-pv-fma-test BUILD_DIR=/tmp/npu_precision_validation/pv_shared`
使用真实 pair-share 与两条物理 FMA，分别正常执行及 `+stall`；覆盖 raw FP32、compact
INT16、128 项、尾项、最大值上升、EXP 在途故障排空与恢复。带反压测试记录 4733 个阻塞拍。
抵消任务含旧状态重缩放，共接受 128 次逻辑向量 FMA；分离实现需 192 次乘/加。
该 leaf bench 的标量数学仍有独立 FMA，不能当作整引擎资源配置的性能测量。

完整引擎回归入口为 `make -C rtl online-pv-engine-test`，经正式 task router、标量数学、
共享算术 fabric 和 L1 端口执行，增加全部 64 lane 抵消断言。正常与 `+stall` 两轮均通过，
均输出 `ONLINE_PV_SHARED_FABRIC_FMA_CANCELLATION_PASS` 和 `tb_npu_complex_engine PASS`。
整引擎测试也不代替完整模型语义验收。

全量 CModel 为 43/45，新增 `online_pv_fma` 通过。Vector 1407 行和 inline 367 行两项与
改动前已复现的失败相同，不计作本轮修复。全核 lint 通过；155 个生产 RTL 模块非注释行数
均不超过 1000。CPU runtime 在关闭隐式 contraction 的远端 `-O3` 语法检查下通过，显式
`std::fma` 不依赖编译器自动融合。

提交前另外导出隔离暂存树 `8d7655ee9ce7fcb56ed90fbc8009b9d898423f9e` 的 CModel 源码，
在远端独立构建并再次得到相同 43/45 与新增 PV 测试通过。暂存只包含本轮融合 delta，
工作区其他 RMS/A8、权重缓存及诊断修改不混入本提交。

### 证据位置和范围

所有编译和仿真在 `ua437-tcp-relay` 执行；远端临时证据为
`/tmp/npu_precision_validation/pv_{baseline_run,fused_run,shared,engine,cmodel,cpp,lint}.log`。
归档副本位于本机 `.work/pv_fma/evidence/`。远端 C++ 语法检查以独立解压的 pcre2 头文件和
已有 ICU 头完成，没有在本机编译，也没有更改远端系统安装。

当前结论只包含融合、局部数值、协议和回归范围。FP16 宽归约、RoPE/KV 诊断、静态 LM Head
尺度检查及完整对话仍是后续工作。
