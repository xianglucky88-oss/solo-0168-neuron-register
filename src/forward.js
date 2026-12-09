import { coefficients } from './tensor.js';
import { evaluateLayer } from './evaluate-layer.js';
export function forward(model, input) {
  return model.layers.reduce((row, layer) => evaluateLayer(layer, row), coefficients(input, model.width));
}
