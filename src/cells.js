import { jacobian } from './jacobian.js';
import { pathPoint } from './path.js';

// On an interval free of activation switches every prediction is affine in
// alpha. With base = prediction(mid) - target and d = the path velocity pushed
// through the local Jacobian,
//   prediction(alpha) - target = base + (alpha - mid) * d,
// so the batch squared error is q(alpha) = sum_o (base + (alpha - mid) d)^2 and
// each feature's derivative numerator is
//   P_i(alpha) = sum_o (base + (alpha - mid) d) * J[o][i] * velocity_i.
// Around alpha = 0 this is q = A alpha^2 + B alpha + C and P_i = P0_i + P1_i
// alpha. Every coefficient is a per-sample quantity: coefficients add across
// samples and are untouched by how samples or features are sharded.
export function terms(model, item, target, left, right, features) {
  const mid = (left + right) / 2;
  const { output, rows } = jacobian(model, pathPoint(item.baseline, item.input, mid));
  const velocity = item.input.map((value, i) => value - item.baseline[i]);
  const direction = rows.map(row => row.reduce((sum, w, i) => sum + w * velocity[i], 0));
  const width = model.width;
  let A = 0;
  let S = 0;
  let C = 0;
  const P0 = Array(width).fill(0);
  const P1 = Array(width).fill(0);
  for (let o = 0; o < output.length; o++) {
    const base = output[o] - target[o];
    A += direction[o] * direction[o];
    S += base * direction[o];
    C += base * base;
    for (const i of features) {
      const share = rows[o][i] * velocity[i];
      P0[i] += base * share;
      P1[i] += direction[o] * share;
    }
  }
  for (const i of features) P0[i] -= mid * P1[i];
  return { A, B: 2 * (S - A * mid), C: C - 2 * S * mid + A * mid * mid, P0, P1 };
}
