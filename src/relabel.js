import { network } from './network.js';
import { permutation } from './permutation.js';
import { permuteIncoming } from './incoming.js';
import { permuteOutgoing } from './outgoing.js';
export function relabel(model, index, rawOrder) {
  if (!Number.isSafeInteger(index) || index < 0 || index >= model.layers.length - 1) throw new RangeError('not a hidden layer');
  const layers = model.layers.slice();
  const order = permutation(rawOrder, layers[index].bias.length);
  layers[index] = permuteIncoming(layers[index], order);
  layers[index + 1] = permuteOutgoing(layers[index + 1], order);
  return network(model.width, layers);
}
