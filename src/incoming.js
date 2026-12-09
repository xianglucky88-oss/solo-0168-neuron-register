export function permuteIncoming(layer, order) {
  return { ...layer, weights: order.map(i => layer.weights[i]), bias: order.map(i => layer.bias[i]) };
}
