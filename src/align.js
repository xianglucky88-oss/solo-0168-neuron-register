import { compatible } from './shape.js';
import { natural } from './order.js';
import { sweep } from './sweep.js';
import { disparity } from './disparity.js';
export function align(reference, candidate, sweeps = 12) {
  compatible(reference, candidate);
  if (!Number.isSafeInteger(sweeps) || sweeps < 1) throw new RangeError('invalid sweep count');
  const indices = natural(candidate.layers.length - 1);
  let order = indices.map(i => natural(candidate.layers[i].bias.length));
  const history = [disparity(reference, candidate)];
  const edits = [];
  for (let i = 0; i < sweeps; i++) {
    const pass = sweep(reference, candidate, order, i % 2 ? indices.slice().reverse() : indices);
    ({ candidate, order } = pass);
    edits.push(pass.edits);
    history.push(disparity(reference, candidate));
    if (!pass.changed) return { candidate, order, history, edits, converged: true };
  }
  return { candidate, order, history, edits, converged: false };
}
