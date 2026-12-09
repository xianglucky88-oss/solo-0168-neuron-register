export function permuteOutgoing(layer, order) {
  return { ...layer, weights: layer.weights.map(row => order.map(i => row[i])) };
}
