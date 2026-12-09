import { layer } from './layer.js';
export function network(width, layers) {
  if (!Number.isSafeInteger(width) || width < 1 || !layers.length) throw new RangeError('empty network');
  let inputs = width;
  const validated = layers.map(raw => {
    const item = layer(raw, inputs);
    inputs = item.bias.length;
    return item;
  });
  return Object.freeze({ width, layers: Object.freeze(validated) });
}
