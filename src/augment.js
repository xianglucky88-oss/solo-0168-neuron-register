export function assignPath(owner, predecessor, endpoint) {
  for (let next = endpoint; next !== 0;) {
    const before = predecessor[next];
    owner[next] = owner[before];
    next = before;
  }
}
