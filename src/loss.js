import { forward } from './forward.js';
import { coefficients } from './tensor.js';
import { squareError } from './square-error.js';
export function averageLoss(model, examples) {
  if (!examples.length) throw new RangeError('empty examples');
  // Accumulate the batch mean sample by sample. Scaling each squared error by
  // 1/n keeps the running total at the scale of the reported mean instead of
  // accumulating the full sum first (which can overflow to Infinity even when
  // the batch-averaged loss is representable).
  const weight = 1 / examples.length;
  return examples.reduce((mean, { input, target }) => {
    const prediction = forward(model, input);
    return mean + squareError(prediction, coefficients(target, prediction.length)) * weight;
  }, 0);
}
