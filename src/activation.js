export function activate(name, x) {
  switch (name) {
    case 'identity': return x;
    case 'relu': return Math.max(0, x);
    case 'tanh': return Math.tanh(x);
    default: throw new RangeError('unsupported activation');
  }
}

// Slope used when differentiating. A ReLU unit sitting exactly at zero is
// treated as inactive, matching the forward value of max(0, 0) = 0.
export function slope(name, x) {
  switch (name) {
    case 'identity': return 1;
    case 'relu': return x > 0 ? 1 : 0;
    case 'tanh': { const value = Math.tanh(x); return 1 - value * value; }
    default: throw new RangeError('unsupported activation');
  }
}
