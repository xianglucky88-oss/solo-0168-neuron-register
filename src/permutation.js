export function permutation(order, size) {
  if (order.length !== size || new Set(order).size !== size ||
      !order.every(i => Number.isSafeInteger(i) && i >= 0 && i < size)) throw new RangeError('invalid permutation');
  return order.slice();
}
