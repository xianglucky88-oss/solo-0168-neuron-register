import { compatible } from './shape.js';
import { network } from './network.js';
export function interpolate(a, b, t) {
  compatible(a, b);
  if (!(t >= 0 && t <= 1)) throw new RangeError('interpolation position outside [0,1]');
  const mix = (left, right) => left.map((x, i) => (1 - t) * x + t * right[i]);
  return network(a.width, a.layers.map((left, j) => ({ activation: left.activation,
    weights: left.weights.map((row, i) => mix(row, b.layers[j].weights[i])), bias: mix(left.bias, b.layers[j].bias) })));
}
