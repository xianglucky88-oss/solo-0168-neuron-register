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

### 分站预测差与切换上线

`analyzeStationDifferences` 的示例命令是 `node examples/workflows.js station`（别名 `station-analysis`、`rollout`）。两套输入输出兼容的仿射与 ReLU 模型共享同一批探针；同一探针的特征可按 `stations` 分到不同站点，每个特征随同一个在给定矩形内均匀分布的二维扰动 `u` 仿射变化（`x_j(u)=base_j+B_j·u`）。

- 报告在指定 `confidence` 下给出覆盖整批（同一扰动下所有探针、所有输出坐标的 `|新-旧|` 最大值）所需的最小幅度 `amplitude`：分段线性胞分解加多边形面积反解的精确分位；含非分段线性激活或胞数过大时退化为确定性分层网格分位。
- 现场确认读数带 `tolerance`，与仿射轨迹共同把扰动限制为可行多边形 `F`。仅当 `F` 在原矩形分布下面积概率为正（`basis:true`）时，报告才有置信结论（否则 `amplitude:null`、决定为 `insufficient-basis`）和上线依据。
- 给定 `cap` 不足时，`candidateGroups` 给出每个候选组单独停用（其探针改走旧模型，残差在组外探针上重算）后的幅度与 `sufficient` 标记，`soloSufficient` 列出单独停用即可达标的组。
- `decision` 给出复核后的切换决定：全量达标 `full-new`；仅某组单停达标 `partial-switch` 并在 `deactivate` 中指定该组；均不达标 `no-qualifying-group`；无依据 `insufficient-basis`。
- `createSwitchBoard` 让在线预测遵守决定：`confirm(report)`（复核+确认）后 `predict` 对停用组路由旧模型、其余路由新模型；`receiveReport` 发现新回报使现行方案失去达标依据时立即撤销为 `old-only`，全部新请求恢复旧模型；后续切换必须重新 `review`/`approve`。
- `centralReview` 与 `reconcileReports` 把分站协同报告和集中重算的规范字段逐项核对；`createHoldingEnd` 把原始特征（`rawProbes`）和逐条探针预测（`probePredictions`）留在持有端，报告只含聚合结论。错误维度、空探针集、非法置信/矩形/上限与不兼容输入一律 `RangeError`。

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
- `src/geometry.js` 二维矩形规范化、多边形半平面裁剪、面积/重心与确定性分位、网格与种子采样。
- `src/reading-region.js` 规范探针仿射轨迹与带容差读数，求读数共同允许的扰动区域及正概率门。
- `src/coverage.js` 分段线性胞分解、整批预测差的置信幅度面积反解与网格回退。
- `src/station-analysis.js` 拼装分站特征份额，产出差异报告、候选组单停分析与切换决定。
- `src/reconcile.js` 分站报告与集中复核的字段一致性核对。
- `src/switch-board.js` 复核/批准/新回报撤销的上线看板与按组路由预测。
- `src/holding-end.js` 持有原始特征与逐条探针预测，切片发出站点份额并生成脱敏报告。
- `src/index.js` 暴露对外入口。
