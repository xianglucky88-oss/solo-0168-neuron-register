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

### 分布式积分梯度归因

`attribute` 的示例命令是 `node examples/workflows.js attribution`。样本沿各自基线与当前输入的连线同步移动，按批次均方根误差的积分梯度，把整批误差变化分摊到各原始特征。`shard` 在持有端只根据本地样本与其候选目标算出每格系数，`combine` 把各片汇总；`range` 在目标尚未全部确认时给出每个特征当前仍可能的贡献区间，并标出方向是否已定。ReLU 在零处按未激活计，整批误差为零的区间不计贡献，非仿射或 ReLU 激活拒绝。样本或特征的分片方式不影响逐特征结果，目标收齐后与直接用实际目标集中计算逐位一致。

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
- `src/jacobian.js` 求单点前向值与其输入雅可比。
- `src/path.js` 生成样本基线与输入连线上的点。
- `src/breakpoints.js` 求沿连线各 ReLU 的切换点及其并集。
- `src/exact-sum.js` 做不依赖顺序的精确浮点累加。
- `src/analytic.js` 闭式积分单格误差倒数与其一次矩。
- `src/cells.js` 汇总单格误差与逐特征分子的系数。
- `src/sample.js` 校验样本、候选目标并确认或重开目标。
- `src/attribution.js` 规划分格、分片、汇总与候选区间。
- `src/index.js` 暴露对外入口。