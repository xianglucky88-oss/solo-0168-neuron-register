# Neuron Register · 神经元置换对齐

对等形状的稠密网络交换隐藏神经元坐标并保持前向语义，为权重插值给出性能证据。

`network(width, layers)` 读取定形矩阵、偏置和激活类型。兼容网络拥有相同的输入、各层和激活形状。`relabel` 可重排隐藏层，同步重排行、偏置与下一层列。最终输出坐标固定。

## 运行

需要 Node.js 20 或更新版本。在仓库根目录执行以下命令。

```sh
npm run build
npm run example
node examples/workflows.js inference
node examples/workflows.js station
npm test
```

`station` 工作流演示分站预测差分析、置信幅度、候选组单独停用、集中复核一致性与切换看板的撤销/恢复。`src/index.js` 为公共 ES module 入口，`examples/workflows.js` 包含完整调用示例，`.project-runtime.json` 列出可独立运行的工作流。输入约束及模块职责见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
