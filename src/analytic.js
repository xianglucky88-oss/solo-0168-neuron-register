// Closed-form integrals of 1 / sqrt(q) and alpha / sqrt(q) over a cell, where
// q(alpha) = A alpha^2 + B alpha + C is the batch squared error. On an affine
// or ReLU network each activation switch is a cell boundary, so inside a cell
// every prediction is affine in alpha: q is exactly this quadratic and every
// feature's derivative numerator is exactly P0[i] + P1[i] alpha.
//
// q is a sum of squares of affine functions, so A >= 0 and 4AC - B^2 >= 0.
// A negative discriminant is only rounding and is treated as zero. Where q
// touches zero the numerator touches zero too (every sample is exact there),
// so the ratio stays finite; that case is integrated from the identity
// P0 + P1 alpha = P1 (alpha - r) instead of in separate divergent pieces.

// q is a positive constant. A zero constant means the whole batch error is
// zero on the cell, which by definition contributes nothing.
function flat(C, P0, P1, a, b) {
  if (!(C > 0)) return P0.map(() => 0);
  const root = Math.sqrt(C);
  return P0.map((p0, i) => (p0 * (b - a) + P1[i] * (b * b - a * a) / 2) / root);
}

// q = B alpha + C, linear (A = 0). A real batch forces B = P1 = 0 here, but the
// form is still evaluated correctly for any nonnegative linear q, splitting at
// any endpoint zero so the square roots stay real.
function linear(B, C, P0, P1, a, b) {
  const qa = B * a + C;
  const qb = B * b + C;
  if (qa < 0 || qb < 0) throw new RangeError('batch error changed sign inside a cell');
  const root = -C / B;
  if (root > a && root < b) {
    const first = linear(B, C, P0, P1, a, root);
    const second = linear(B, C, P0, P1, root, b);
    return first.map((value, i) => value + second[i]);
  }
  const sa = Math.sqrt(Math.max(0, qa));
  const sb = Math.sqrt(qb);
  // I0 = 2 (sqrt(qb) - sqrt(qa)) / B ; I1 = 2/3 (qb^{3/2} - qa^{3/2}) / B^2
  //     - 2 C (sqrt(qb) - sqrt(qa)) / B^2
  const I0 = 2 * (sb - sa) / B;
  const I1 = (2 / 3) * (sb * qb - sa * qa) / (B * B) - 2 * C * (sb - sa) / (B * B);
  return P0.map((p0, i) => p0 * I0 + P1[i] * I1);
}

// q = A (alpha - r)^2 with a zero at r. The integrand is P1 / sqrt(A) on one
// side of r and -P1 / sqrt(A) on the other, so the integral is signed length.
function touching(A, B, P1, a, b) {
  const r = -B / (2 * A);
  const left = Math.min(b, Math.max(a, r)) - a;
  const right = b - Math.max(a, Math.min(b, r));
  return P1.map(p1 => p1 * (right - left) / Math.sqrt(A));
}

// q stays positive on the cell; disc > 0 means the two real roots of q lie
// outside, so asinh of the shoulder is evaluated directly. `smooth` is written
// against the roots rather than the discriminant to avoid cancellation when
// disc is small but not a tangent.
function smooth(A, B, C, P0, P1, a, b) {
  const disc = Math.max(0, 4 * A * C - B * B);
  const root = Math.sqrt(disc);
  const shoulder = (value) => 2 * A * value + B;
  const I0 = (Math.asinh(shoulder(b) / root) - Math.asinh(shoulder(a) / root)) / Math.sqrt(A);
  const qb = A * b * b + B * b + C;
  const qa = A * a * a + B * a + C;
  const I1 = (Math.sqrt(qb) - Math.sqrt(qa)) / A - (B / (2 * A)) * I0;
  return P0.map((p0, i) => p0 * I0 + P1[i] * I1);
}

// One raw integral per feature, before the 1 / sqrt(cohort) factor. When a zero
// of q lands strictly inside a closed cell, the cell is recursed once on each
// side; the zero-free leaves then take the smooth form. This only happens if
// the caller omitted a cut point, since a properly planned grid puts every
// point where the whole batch error vanishes on a cell boundary.
export function integrateCell(A, B, C, P0, P1, a, b) {
  if (!(b > a)) return P0.map(() => 0);
  if (A === 0) return B === 0 ? flat(C, P0, P1, a, b) : linear(B, C, P0, P1, a, b);
  const disc = 4 * A * C - B * B;
  // A double root can land on either side of zero after rounding; treat a
  // discriminant within rounding of zero as the tangent limit.
  if (disc <= 1e-12 * Math.max(4 * A * C, B * B, Number.MIN_VALUE)) return touching(A, B, P1, a, b);
  const r = -B / (2 * A);
  if (r > a && r < b) {
    const within = A * r * r + B * r + C;
    if (within <= 0) {
      const first = integrateCell(A, B, C, P0, P1, a, r);
      const second = integrateCell(A, B, C, P0, P1, r, b);
      return first.map((value, i) => value + second[i]);
    }
  }
  return smooth(A, B, C, P0, P1, a, b);
}
