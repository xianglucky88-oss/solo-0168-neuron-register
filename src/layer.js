import { coefficients } from './tensor.js';
import { activate } from './activation.js';
export function layer(raw, width) {
  const { weights, bias, activation = 'identity' } = raw;
  activate(activation, 0);
  if (!weights.length) throw new RangeError('layer has no units');
  return Object.freeze({ weights: Object.freeze(weights.map(row => coefficients(row, width))),
    bias: coefficients(bias, weights.length), activation });
}
