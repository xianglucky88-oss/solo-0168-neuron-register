import { activate } from './activation.js';
import { pathPoint } from './path.js';

const LIMIT = 4096;

function hidden(model, sample, upto, alpha) {
  let value = pathPoint(sample.baseline, sample.input, alpha);
  for (let index = 0; index < upto; index++) {
    const layer = model.layers[index];
    value = layer.weights.map((row, j) =>
      activate(layer.activation, row.reduce((sum, w, i) => sum + w * value[i], layer.bias[j])));
  }
  return value;
}

function logits(model, sample, upto, alpha) {
  const value = hidden(model, sample, upto, alpha);
  const layer = model.layers[upto];
  return layer.weights.map((row, j) => row.reduce((sum, w, i) => sum + w * value[i], layer.bias[j]));
}

// Alphas at which some ReLU unit switches between active and inactive along the
// sample's straight path. Segments are split by the switches of earlier layers,
// so each unit's logit is affine inside a segment and its zero is exact. The
// points depend only on the network and on the sample's two endpoints; a target
// never enters, so reviewers and shards share them.
export function breakpoints(model, sample) {
  const found = [];
  for (let index = 0; index < model.layers.length; index++) {
    if (model.layers[index].activation !== 'relu') continue;
    const bounds = [0, ...found, 1].sort((a, b) => a - b);
    const here = [];
    for (let k = 0; k < bounds.length - 1; k++) {
      const left = bounds[k];
      const right = bounds[k + 1];
      if (!(right > left)) continue;
      const start = logits(model, sample, index, left);
      const end = logits(model, sample, index, right);
      for (let j = 0; j < start.length; j++) {
        if (end[j] === start[j]) continue;
        const root = left + (right - left) * (start[j] / (start[j] - end[j]));
        if (root > 0 && root < 1) here.push(root);
      }
    }
    for (const root of here) if (!found.includes(root)) found.push(root);
    if (found.length > LIMIT) throw new RangeError('too many activation switch points');
  }
  return found.sort((a, b) => a - b);
}

// Union of cut points. Values are deduplicated exactly: a sample's own switches
// are reproduced bit for bit in the union, so every sample's affine pieces stay
// aligned with the shared cell grid. Near-equal points are deliberately not
// merged, because merging would move a boundary off a sample's switch.
export function union(lists) {
  const out = [];
  for (const value of lists.flat()) if (value > 0 && value < 1) out.push(value);
  return out.filter((value, i) => out.indexOf(value) === i).sort((a, b) => a - b);
}
