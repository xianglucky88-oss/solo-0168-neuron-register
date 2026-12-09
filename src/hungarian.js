import { relax } from './slack.js';
import { updateDual } from './dual.js';
import { assignPath } from './augment.js';
export function minimumAssignment(costs) {
  const n = costs.length;
  const owner = Array(n + 1).fill(0);
  const u = Array(n + 1).fill(0);
  const v = u.slice();
  for (let row = 1; row <= n; row++) {
    owner[0] = row;
    const used = Array(n + 1).fill(false);
    const slack = Array(n + 1).fill(Infinity);
    const predecessor = Array(n + 1).fill(0);
    let column = 0;
    do {
      used[column] = true;
      const { next, delta } = relax(costs, owner[column], u, v, used, slack, predecessor, column);
      if (!Number.isFinite(delta)) throw new RangeError('unrepresentable unit assignment');
      updateDual(owner, used, slack, u, v, delta);
      column = next;
    } while (owner[column] !== 0);
    assignPath(owner, predecessor, column);
  }
  const order = Array(n);
  for (let column = 1; column <= n; column++) order[owner[column] - 1] = column - 1;
  return order;
}
