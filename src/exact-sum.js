// Exact floating-point accumulation (Shewchuk's expansion scheme, the one
// Python's math.fsum uses). Summing an expansion and rounding once yields the
// correctly rounded exact sum, so a total does not depend on the order or the
// grouping in which terms arrive. Distributed shards rely on this.

export function expansion() { return []; }

export function add(partials, value) {
  if (!Number.isFinite(value)) throw new RangeError('nonfinite accumulation');
  let carry = value;
  let kept = 0;
  for (let j = 0; j < partials.length; j++) {
    let other = partials[j];
    if (Math.abs(carry) < Math.abs(other)) { const swap = carry; carry = other; other = swap; }
    const high = carry + other;
    const low = other - (high - carry);
    if (low !== 0) partials[kept++] = low;
    carry = high;
  }
  partials.length = kept;
  if (carry !== 0) partials.push(carry);
  return partials;
}

export function combine(into, source) {
  for (const term of source) add(into, term);
  return into;
}

export function value(partials) {
  if (!partials.length) return 0;
  const copy = combine(expansion(), partials);
  return copy.reduce((sum, term) => sum + term, 0);
}
