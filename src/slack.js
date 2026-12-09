export function relax(costs, row, u, v, used, slack, predecessor, column) {
  let next = -1;
  let delta = Infinity;
  for (let j = 1; j < slack.length; j++) {
    if (used[j]) continue;
    const reduced = costs[row - 1][j - 1] - u[row] - v[j];
    if (reduced < slack[j]) {
      slack[j] = reduced;
      predecessor[j] = column;
    }
    if (slack[j] < delta) {
      next = j;
      delta = slack[j];
    }
  }
  return { next, delta };
}
