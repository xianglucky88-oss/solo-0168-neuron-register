import { averageLoss } from './loss.js';
import { interpolate } from './interpolate.js';
export function curve(a, b, positions, examples) {
  return positions.map(t => ({ t, loss: averageLoss(interpolate(a, b, t), examples) }));
}
