export function activate(name, x) {
  switch (name) {
    case 'identity': return x;
    case 'relu': return Math.max(0, x);
    case 'tanh': return Math.tanh(x);
    default: throw new RangeError('unsupported activation');
  }
}
