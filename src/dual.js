export function updateDual(owner, used, slack, u, v, delta) {
  for (let j = 0; j < owner.length; j++) {
    if (used[j]) {
      u[owner[j]] += delta;
      v[j] -= delta;
    } else slack[j] -= delta;
  }
}
