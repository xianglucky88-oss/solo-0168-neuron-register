export function signatures(model, index) {
  const incoming = model.layers[index];
  const outgoing = model.layers[index + 1];
  return incoming.weights.map((row, j) => [...row, incoming.bias[j], ...outgoing.weights.map(w => w[j])]);
}
