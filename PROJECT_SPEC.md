# Neuron Register · 神经元置换对齐

对等形状的稠密网络交换隐藏神经元坐标并保持前向语义，为权重插值给出性能证据。

## 输入、计算和边界

- `network(width, layers)` 读取定形矩阵、偏置和激活类型。兼容网络拥有相同的输入、各层和激活形状。`relabel` 可重排隐藏层，同步重排行、偏置与下一层列。最终输出坐标固定。
- `align` 在现有连接坐标下为一个隐藏层构造匹配费用，使用 Hungarian 算法求解并轮换各层。逐层离散最优无法保证全网络全局最优。`probeGap` 用输入探针比较功能差距。
- `mergeStudy` 对比对齐前后的插值损失，在固定网格上比较相对端点损失连线的超额。观测屏障只覆盖提供的样本和比例。

## 可运行工作流

### 稠密网络前向

`forward` 的示例命令是 `node examples/workflows.js inference`。输出固定顺序的预测向量。错误输入维度拒绝。

### 隐藏坐标重排

`relabel` 的示例命令是 `node examples/workflows.js permutation`。同步重排两层权重和偏置。重复索引拒绝。

### 隐藏单元匹配

`align` 的示例命令是 `node examples/workflows.js matching`。输出降低权重差异的对应关系。架构不匹配拒绝。

### 参数距离

`disparity` 的示例命令是 `node examples/workflows.js objective`。计算兼容网络的参数平方差。维数或激活不匹配拒绝。

### 权重插值

`interpolate` 的示例命令是 `node examples/workflows.js interpolate`。产生共享架构的中间模型。插值比例越界拒绝。

### 前向差异探针

`probeGap` 的示例命令是 `node examples/workflows.js probe`。检测同样输入的最大预测差。空探针集拒绝。

### 样本目标损失

`averageLoss` 的示例命令是 `node examples/workflows.js loss`。比较真实目标与输出的平均平方损失。空样本集拒绝。

### 插值损失曲线

`curve` 的示例命令是 `node examples/workflows.js curve`。在指定比例得到沿途损失。比例无效时报错。

### 损失屏障

`barrier` 的示例命令是 `node examples/workflows.js barrier`。给出相对端点直线的最大超额损失。缺少任一端点拒绝。

### 模型合并研究

`mergeStudy` 的示例命令是 `node examples/workflows.js merge`。对比对齐前后的屏障并产出中点模型。输入架构或采样不匹配拒绝。

### 跨站激活接续

`continueActivation` / `continueBatch` 的示例命令是 `node examples/workflows.js continue`。各站持有上一版网络某个隐藏层的激活缓存，原始输入与旧模型不可得；校准探针在两版上的实际读数陆续到达。

- 调用形式：`(新模型, 隐藏层下标, 缓存, 读数, 选项)`，或 `(隐藏层之后的各层, 缓存, 读数, 选项)`。批量形式把单个缓存换成请求列表，请求可带 `id`。
- 读数形如 `{ old, next }`（按各自通道编号的激活向量）或二元组；未观测通道可写 `null`。
- 读数淘汰不相容的通道对照。若剩余对照对某请求给出同一预测，则该请求交付该新版预测；否则请求保持待定，返回去重后的候选预测，可在新读数到达后重算。
- 同批请求共用一套对照；分站处理与集中处理结果一致。
- 读数彼此矛盾（某通道无候选、不存在一一对应）时明确报错。

### 批次损失范围

`lossRange` 的示例命令是 `node examples/workflows.js bound`。在现有证据下给出整批平均平方损失的最紧范围：全批共用一个编号对照，范围取遍所有仍被支持的完整对照的最小与最大损失，不逐条混合对照。

- `lossSummary` 在持有端按记录子集产出逐对照损失总计；`combineLoss` 合并同一证据的分站小计；`lossRangeFromSummary` 求范围。三者组合与集中调用 `lossRange` 完全一致。
- 证据不同的小计不能合并；矛盾读数或证据过大而无法精确枚举时明确报错。
- 原始校准读数、缓存、目标值与逐条预测留在持有端。

## 源码职责

- `src/activation.js` 定义支持的激活。
- `src/tensor.js` 校验张量的数值和尺寸。
- `src/layer.js` 规范单层系数。
- `src/network.js` 按层宽编译网络。
- `src/evaluate-layer.js` 计算一层前向的仿射与激活。
- `src/forward.js` 执行全网络前向。
- `src/shape.js` 确认模型架构兼容。
- `src/permutation.js` 校验一一索引置换。
- `src/order.js` 构造初始隐藏坐标顺序。
- `src/incoming.js` 重排输入权重行和偏置。
- `src/outgoing.js` 重排下一层的输入列。
- `src/relabel.js` 同步应用隐藏置换。
- `src/signatures.js` 提取隐藏单元连接特征。
- `src/square-error.js` 累计参数平方差。
- `src/cost-table.js` 构造连接特征的匹配费用。
- `src/slack.js` 更新未访问列的松弛量。
- `src/dual.js` 推进 Hungarian 对偶变量。
- `src/augment.js` 沿增广链更新匹配。
- `src/hungarian.js` 求层内一对一最小费用匹配。
- `src/match.js` 由连接特征求匹配映射。
- `src/disparity.js` 计算全网络参数差。
- `src/sweep.js` 做一次分层坐标更新。
- `src/align.js` 管理坐标对齐与停止条件。
- `src/interpolate.js` 构造定比例权重插值。
- `src/probes.js` 比较指定输入上的预测差。
- `src/loss.js` 汇总样本均方损失。
- `src/curve.js` 生成指定比例的损失测量。
- `src/barrier.js` 相对端点连线测量损失屏障。
- `src/merge.js` 比较重排前后的模型混合。
- `src/reading.js` 校验并规范校准读数。
- `src/arguments.js` 解析接续接口调用形式。
- `src/correspondence.js` 由读数求通道对应集合。
- `src/candidates.js` 判定缓存激活的可用预测。
- `src/continuation.js` 跨站接续缓存激活。
- `src/loss-range.js` 汇总可支持的批次损失范围。
- `src/index.js` 暴露对外入口。
