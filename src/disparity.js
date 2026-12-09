import { compatible } from './shape.js';
import { squareError } from './square-error.js';
export function disparity(reference, candidate) {
  compatible(reference, candidate);
  return reference.layers.reduce((sum, layer, i) => {
    const other = candidate.layers[i];
    return sum + squareError(layer.bias, other.bias) + layer.weights.reduce((t, row, j) => t + squareError(row, other.weights[j]), 0);
  }, 0);
}
