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
};
const id = process.argv[2];
if (id && !Object.hasOwn(runs, id)) throw new RangeError('unknown workflow');
console.log(JSON.stringify(id ? runs[id]() : Object.fromEntries(Object.entries(runs).map(([k, f]) => [k, f()]))));
