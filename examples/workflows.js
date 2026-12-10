import assert from 'node:assert/strict';
import * as n from '../src/index.js';
const a = n.network(2, [{ weights: [[2, 0], [0, 3]], bias: [0, 1], activation: 'relu' },
  { weights: [[4, -2]], bias: [0.5] }]);
const b = n.relabel(a, 0, [1, 0]);
const examples = [[1, 0], [0, 1], [-1, 1], [2, 3]].map(input => ({ input, target: n.forward(a, input) }));
const points = examples.map(row => row.input);
const positions = [0, 0.25, 0.5, 0.75, 1];
const other = n.network(1, [{ weights: [[1]], bias: [0] }]);
const runs = {
  inference() {
    const result = n.forward(a, [1, 0]);
    assert.deepEqual(result, [6.5]);
    assert.throws(() => n.forward(a, [1]), RangeError);
    return result;
  },
  permutation() {
    assert.notDeepEqual(a, b);
    assert.equal(n.probeGap(a, b, points), 0);
    assert.throws(() => n.relabel(a, 0, [0, 0]), RangeError);
    return b;
  },
  matching() {
    assert.throws(() => n.align(a, other), RangeError);
    const result = n.align(a, b);
    assert.deepEqual(result.order, [[1, 0]]);
    assert.deepEqual(result.candidate, a);
    assert.equal(result.history.at(-1), 0);
    return result;
  },
  objective() {
    assert.throws(() => n.disparity(a, other), RangeError);
    const result = [n.disparity(a, b), n.disparity(a, n.align(a, b).candidate)];
    assert(result[0] > 0 && result[1] === 0);
    return result;
  },
  interpolate() {
    const middle = n.interpolate(a, b, 0.5);
    const score = n.forward(middle, [1, 0]);
    assert.notDeepEqual(score, n.forward(a, [1, 0]));
    assert.throws(() => n.interpolate(a, b, 2), RangeError);
    return score;
  },
  probe() {
    assert.throws(() => n.probeGap(a, b, []), RangeError);
    const before = n.probeGap(a, b, points);
    const midpoint = n.interpolate(a, b, 0.5);
    const after = n.probeGap(a, midpoint, points);
    assert.equal(before, 0);
    assert(after > 0);
    return [before, after];
  },
  loss() {
    const result = n.averageLoss(n.interpolate(a, b, 0.5), examples);
    assert(result > 0 && n.averageLoss(a, examples) === 0);
    assert.throws(() => n.averageLoss(a, []), RangeError);
    return result;
  },
  curve() {
    assert.throws(() => n.curve(a, b, [-1], examples), RangeError);
    const result = n.curve(a, b, positions, examples);
    assert.equal(result.at(-1).loss, 0);
    assert(result[2].loss > 0);
    return result;
  },
  barrier() {
    const actual = n.barrier(n.curve(a, b, positions, examples));
    assert(actual > 0);
    assert.throws(() => n.barrier(n.curve(a, b, [0.5], examples)), RangeError);
    return actual;
  },
  merge() {
    assert.throws(() => n.mergeStudy(a, other, examples, positions), RangeError);
    const result = n.mergeStudy(a, b, examples, positions);
    assert.equal(result.gap, 0);
    assert(result.barriers[0] > result.barriers[1]);
    assert.deepEqual(result.midpoint, a);
    return { barriers: result.barriers, gap: result.gap };
  },
  station() {
    // 仿射旧模型 output = x0 + x1；ReLU 新模型 output = relu(x0) + relu(x1)。
    const oldModel = n.network(2, [{ weights: [[1, 1]], bias: [0] }]);
    const newModel = n.network(2, [
      { weights: [[1, 0], [0, 1]], bias: [0, 0], activation: 'relu' },
      { weights: [[1, 1]], bias: [0] },
    ]);
    const rectangle = [[-1, -1], [1, 1]]; // u 在 [-1,1]^2 均匀
    // pA 的特征随扰动恒等变化（差距大）；pB 的载荷缩小到 0.1（差距小）。
    const probes = [
      { id: 'pA', input: [0, 0], sensitivity: [[1, 0], [0, 1]], reading: [0, 0], tolerance: [2, 2] },
      { id: 'pB', input: [0, 0], sensitivity: [[0.1, 0], [0, 0.1]], reading: [0, 0], tolerance: [2, 2] },
    ];
    const groups = [
      { id: 'gA', name: '大差队列', probeIds: ['pA'] },
      { id: 'gB', name: '小差队列', probeIds: ['pB'] },
    ];
    const report = n.analyzeStationDifferences({
      oldModel, newModel, rectangle, confidence: 0.95, cap: 0.5, probes, groups,
    });
    // 解析分位：D = (-u0)_+ + (-u1)_+，c=0.95 时 ε = 2 - sqrt(8(1-c))。
    const expectedAmplitude = 2 - Math.sqrt(0.4);
    assert.ok(Math.abs(report.amplitude - expectedAmplitude) < 1e-8);
    assert.equal(report.basis, true);
    assert.deepEqual(report.soloSufficient, ['gA']);
    assert.equal(report.decision.state, 'partial-switch');
    assert.deepEqual(report.decision.deactivate, ['gA']);

    // 同一研究按站点切分特征（site-0 持特征 0，site-1 持特征 1），
    // 分站协同报告与集中复核必须一致；原始特征与逐条预测留在持有端。
    const holder = n.createHoldingEnd({
      oldModel, newModel, probes, rectangle, confidence: 0.95, cap: 0.5, groups,
    });
    assert.equal(holder.rawProbes.length, 2);
    assert.equal(holder.probePredictions.length, 2);
    const partition = [{ id: 'site-0', features: [0] }, { id: 'site-1', features: [1] }];
    const stationReport = n.analyzeStationDifferences(holder.fragmentedStudy(partition));
    const review = n.centralReview({
      oldModel, newModel, rectangle, confidence: 0.95, cap: 0.5, probes, groups,
    }, stationReport);
    assert.equal(review.consistent, true, JSON.stringify(review.reconciliation.mismatches));
    assert.equal(n.reconcileReports(report, stationReport).consistent, true);

    // 上线预测遵守复核后的切换决定：停用组 gA 走旧模型，其余走新模型。
    const board = holder.createBoard();
    assert.equal(board.getStatus(), 'old-only');
    board.confirm(report);
    assert.equal(board.getStatus(), 'live');
    assert.deepEqual(board.predict({ probeId: 'pA', input: [-0.5, -0.5] }).output, [-1]);
    assert.deepEqual(board.predict({ probeId: 'pB', input: [0.5, -0.5] }).output, [0.5]);

    // 新回报的读数共同允许区域在原分布下零概率：方案失去依据，新请求全回旧模型。
    const invalidReport = n.analyzeStationDifferences({
      oldModel, newModel, rectangle, confidence: 0.95, cap: 0.5,
      probes: [probes[0], { ...probes[1], reading: [10, 10], tolerance: [0.1, 0.1] }],
      groups,
    });
    assert.equal(invalidReport.basis, false);
    assert.equal(invalidReport.amplitude, null);
    assert.equal(board.receiveReport(invalidReport).revoked, true);
    assert.equal(board.getStatus(), 'old-only');
    assert.deepEqual(board.predict({ probeId: 'pB', input: [0.5, -0.5] }).output, [0]);

    // 后续切换仍需复核确认：review 不放行，approve 后恢复混合方案。
    board.review(report);
    assert.equal(board.getStatus(), 'old-only');
    board.approve();
    assert.equal(board.getStatus(), 'live');
    assert.deepEqual(board.predict({ probeId: 'pB', input: [0.5, -0.5] }).output, [0.5]);

    return {
      amplitude: report.amplitude,
      confidence: report.confidence,
      coverage: report.coverage,
      worstCase: report.worstCase,
      sufficientGroups: report.soloSufficient,
      decision: report.decision.state,
      consistentWithCentral: review.consistent,
      finalStatus: board.getStatus(),
    };
  },
};
// 新工作流的常用别名，便于按业务称谓调用。
for (const alias of ['station-analysis', 'stationAnalysis', 'station-difference', 'rollout', 'switch-decision']) {
  runs[alias] = runs.station;
}
const id = process.argv[2];
if (id && !Object.hasOwn(runs, id)) throw new RangeError('unknown workflow');
console.log(JSON.stringify(id ? runs[id]() : Object.fromEntries(Object.entries(runs).map(([k, f]) => [k, f()]))));
