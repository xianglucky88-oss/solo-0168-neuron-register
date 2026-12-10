import { activate, slope } from './activation.js';

// Forward value and local input Jacobian of the whole network at one input.
// rows[o][i] = d output[o] / d input[i]. Activation slopes are taken at the
// visited point; a ReLU sitting exactly at zero contributes no slope.
export function jacobian(model, input) {
  const width = model.width;
  let activation = input.slice();
  let rows = Array.from({ length: width }, (_, o) => Array.from({ length: width }, (_, i) => (o === i ? 1 : 0)));
  for (const layer of model.layers) {
    const logits = layer.weights.map((row, j) => {
      const logit = row.reduce((sum, w, i) => sum + w * activation[i], layer.bias[j]);
      if (!Number.isFinite(logit)) throw new RangeError('nonfinite activation');
      return logit;
    });
    const gated = layer.weights.map((row, j) => row.map(w => w * slope(layer.activation, logits[j])));
    rows = gated.map(row => Array.from({ length: width }, (_, i) =>
      row.reduce((sum, w, p) => sum + w * rows[p][i], 0)));
    activation = logits.map(logit => activate(layer.activation, logit));
  }
  return { output: activation, rows };
}
