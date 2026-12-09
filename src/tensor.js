export function coefficients(row, length) {
  if (!Array.isArray(row) || row.length !== length || !row.every(x => Number.isFinite(x) && Math.abs(x) <= 1e12)) {
    throw new RangeError('invalid coefficient shape or value');
  }
  return Object.freeze(row.slice());
}
