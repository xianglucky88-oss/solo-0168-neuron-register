import { matchLayer } from './match.js';
import { relabel } from './relabel.js';
import { composeOrder } from './order.js';
export function sweep(reference, candidate, order, direction) {
  let changed = 0;
  const parameters = order.slice();
  const edits = [];
  for (const index of direction) {
    const match = matchLayer(reference, candidate, index);
    if (match.after >= match.before) continue;
    candidate = relabel(candidate, index, match.order);
    parameters[index] = composeOrder(parameters[index], match.order);
    edits.push({ index, improvement: match.before - match.after });
    changed++;
  }
  return { candidate, order: parameters, changed, edits };
}
