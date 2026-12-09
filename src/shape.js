export function compatible(a, b) {
  if (a.width !== b.width || a.layers.length !== b.layers.length ||
    a.layers.some((layer, i) => layer.bias.length !== b.layers[i].bias.length || layer.activation !== b.layers[i].activation)) {
    throw new RangeError('networks have incompatible architecture');
  }
}
