import { forward } from './forward.js';
import { coefficients } from './tensor.js';
import { squareError } from './square-error.js';
export function averageLoss(model, examples) {
  if (!examples.length) throw new RangeError('empty examples');
  return examples.reduce((sum, { input, target }) => {
    const prediction = forward(model, input);
    return sum + squareError(prediction, coefficients(target, prediction.length));
  }, 0) / examples.length;
}
