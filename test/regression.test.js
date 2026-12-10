import test from 'node:test';
import assert from 'node:assert/strict';
import {
  network,
  relabel,
  probeGap,
  curve,
  barrier,
  averageLoss,
  interpolate,
  forward,
} from '../src/index.js';

// The endpoint pair from the project workflow: b is a coordinate renumbering of a,
// so the two networks implement exactly the same function.
function endpoints() {
  const a = network(2, [
    { weights: [[2, 0], [0, 3]], bias: [0, 1], activation: 'relu' },
    { weights: [[4, -2]], bias: [0.5] },
  ]);
  const b = relabel(a, 0, [1, 0]);
  const inputs = [[1, 0], [0, 1], [-1, 1], [2, 3]];
  const examples = inputs.map(input => ({ input, target: forward(a, input) }));
  const positions = [0, 0.25, 0.5, 0.75, 1];
  return { a, b, inputs, examples, positions };
}

test('probe gap is unchanged when both endpoints receive the same renumbering', () => {
  const { a, b, inputs } = endpoints();
  const baseline = probeGap(a, b, inputs);
  for (const order of [[1, 0], [0, 1]]) {
    const a2 = relabel(a, 0, order);
    const b2 = relabel(b, 0, order);
    assert.equal(probeGap(a2, b2, inputs), baseline);
  }
});

test('curve losses and barrier are invariant under a common renumbering', () => {
  const { a, b, examples, positions } = endpoints();
  const before = curve(a, b, positions, examples);
  const q = [1, 0];
  const after = curve(relabel(a, 0, q), relabel(b, 0, q), positions, examples);
  before.forEach((point, i) => {
    assert.equal(point.t, positions[i]);
    assert.ok(Number.isFinite(point.loss));
    assert.ok(Math.abs(point.loss - after[i].loss) <= 1e-12 * Math.max(1, point.loss));
  });
  assert.ok(Math.abs(barrier(before) - barrier(after)) < 1e-12);
});

test('curve reports the batch mean squared loss and barrier keeps the true excess', () => {
  const { a, b, examples, positions } = endpoints();
  const points = curve(a, b, positions, examples);
  assert.deepEqual(points.map(p => p.loss), [0, 78.46875, 144.25, 78.46875, 0]);
  assert.equal(barrier(points), 144.25);
  // Barrier is usable standalone on any curve-shaped points.
  assert.equal(barrier([{ t: 0, loss: 0 }, { t: 0.5, loss: 7 }, { t: 1, loss: 0 }]), 7);
});

test('batch mean stays finite when the accumulated sum would overflow first', () => {
  // A width-1 affine chain with weight 10 over 154 layers predicts ~1e154,
  // so one squared error is ~1e308 (finite). Two samples make the raw sum
  // overflow (Infinity) even though the batch-averaged MSE is representable.
  const layers = Array.from({ length: 154 }, () => ({
    weights: [[10]],
    bias: [0],
    activation: 'identity',
  }));
  const model = network(1, layers);
  const prediction = forward(model, [1])[0];
  assert.ok(Number.isFinite(prediction) && prediction > 1e150);
  const examples = [
    { input: [1], target: [0] },
    { input: [1], target: [0] },
  ];
  const loss = averageLoss(model, examples);
  assert.ok(Number.isFinite(loss));
  assert.ok(Math.abs(loss - prediction * prediction) <= 1e-12 * prediction * prediction);
});

test('invalid positions and empty cohorts are rejected', () => {
  const { a, b, examples } = endpoints();
  assert.throws(() => curve(a, b, [-1], examples), RangeError);
  assert.throws(() => probeGap(a, b, []), RangeError);
  assert.throws(() => averageLoss(a, []), RangeError);
  assert.throws(() => barrier([{ t: 0, loss: 1 }]), RangeError);
  assert.throws(() => interpolate(a, b, 2), RangeError);
});
