import { activate } from './activation.js';
export function evaluateLayer(layer, input) {
  return layer.weights.map((row, j) => {
    const logit = row.reduce((sum, w, i) => sum + w * input[i], layer.bias[j]);
    if (!Number.isFinite(logit)) throw new RangeError('nonfinite activation');
    return activate(layer.activation, logit);
  });
}
