# 大矩阵 Transformer 端到端测试

该用例使用 32 个 token、64 个特征、4 个注意力头和 7680 个 FFN 隐藏特征。模型包含 1000720 个参数，主要矩阵运算包括 `[32,64] × [64,7680]` 和 `[32,7680] × [7680,64]`，用于检查编译器分块调度、INT32 部分和累加、L1 访问以及 RTL 执行期间的等待周期。FFN 使用线性激活，使统计结果更集中地反映大矩阵、DMA 与 L1 的执行情况；常规 `large_transformer` 和 `million_transformer` 用例继续检查 GELU。

运行 CModel 端到端测试：

```bash
make clean
make test
```

运行 RTL 端到端测试：

```bash
cd ../../../rtl
make large-matrix-transformer-e2e
```
