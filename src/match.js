import { signatures } from './signatures.js';
import { costTable } from './cost-table.js';
import { minimumAssignment } from './hungarian.js';
export function matchLayer(reference, candidate, index) {
  const costs = costTable(signatures(reference, index), signatures(candidate, index));
  const order = minimumAssignment(costs);
  return { order, before: costs.reduce((sum, row, i) => sum + row[i], 0),
    after: costs.reduce((sum, row, i) => sum + row[order[i]], 0) };
}
