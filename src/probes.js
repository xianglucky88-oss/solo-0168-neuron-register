import { forward } from './forward.js';
import { compatible } from './shape.js';
export function probeGap(a, b, inputs) {
  compatible(a, b);
  if (!inputs.length) throw new RangeError('empty probe cohort');
  return inputs.reduce((max, input) => {
    const x = forward(a, input);
    const y = forward(b, input);
    return x.reduce((value, coordinate, i) => Math.max(value, Math.abs(coordinate - y[i])), max);
  }, 0);
}
