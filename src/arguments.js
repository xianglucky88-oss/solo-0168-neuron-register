/**
 * Shared argument parsing for the continuation APIs.
 *
 * Supported calling forms:
 *
 *   (newModel, layerIndex, payload, readings, options)
 *   (downstreamLayers, payload, readings, options)
 *   (downstreamModel, payload, readings, options)
 *   ({ model, layer, cache | requests, readings, ...options })
 *
 * `payload` is one cached activation for a single request or a list of them
 * for a batch. A downstream layer list is recognized positively - an array of
 * objects that each carry `weights` - so a cache of plain numbers can never be
 * mistaken for it.
 */
export function isNetwork(value) {
  return Boolean(value) && !Array.isArray(value) && typeof value === 'object' && Array.isArray(value.layers);
}

export function isDownstreamList(value) {
  return Array.isArray(value) && value.length > 0 &&
    value.every(item => item && typeof item === 'object' && !Array.isArray(item) && Array.isArray(item.weights));
}

function trailingLayers(model) {
  return model.layers.map(({ weights, bias, activation }) => ({ weights, bias, activation }));
}

const MODEL_KEYS = ['model', 'network', 'newModel', 'current'];
const LAYER_KEYS = ['layer', 'index', 'hiddenLayer', 'cachedLayer'];
const PAYLOAD_KEYS = ['cache', 'activation', 'activations', 'cacheActivation', 'requests', 'items', 'payload'];
const READINGS_KEYS = ['readings', 'probes', 'calibration', 'observations', 'evidence'];
const OPTION_KEYS = ['tolerance', 'limit', 'alternatives', 'arrangements', 'size'];

function firstKey(object, keys) {
  for (const key of keys) {
    if (Object.hasOwn(object, key) && object[key] !== undefined) return { key, value: object[key] };
  }
  return null;
}

function isBag(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value) || ArrayBuffer.isView(value)) return false;
  return Boolean(firstKey(value, MODEL_KEYS) || firstKey(value, PAYLOAD_KEYS) || Object.hasOwn(value, 'downstream'));
}

function fromBag(bag, label) {
  const payload = firstKey(bag, PAYLOAD_KEYS);
  if (!payload) throw new RangeError(`${label}: request payload is required`);
  const readings = firstKey(bag, READINGS_KEYS);
  const options = {};
  for (const key of OPTION_KEYS) if (bag[key] !== undefined) options[key] = bag[key];
  if (bag.options && typeof bag.options === 'object') Object.assign(options, bag.options);

  if (bag.downstream !== undefined) {
    return { downstream: bag.downstream, model: null, layer: null, payload: payload.value, readings: readings?.value ?? [], options };
  }
  const model = firstKey(bag, MODEL_KEYS);
  if (!model) throw new RangeError(`${label}: new-version network or downstream layers are required`);
  const layer = firstKey(bag, LAYER_KEYS);
  if (!readings && layer) throw new RangeError(`${label}: calibration readings are required`);
  if (layer) {
    return { downstream: null, model: model.value, layer: layer.value, payload: payload.value, readings: readings?.value ?? [], options };
  }
  return { downstream: trailingLayers(model.value), model: null, layer: null, payload: payload.value, readings: readings?.value ?? [], options };
}

/**
 * Returns `{ downstream, model, layer, payload, readings, options }`. `layer`
 * is the cached hidden-layer index for the full-network form; `downstream`
 * holds the trailing layers for the other forms.
 */
export function parseArguments(args, label) {
  if (isBag(args[0]) && args.length <= 2 && !isNetwork(args[1])) {
    return fromBag(args[0], label);
  }
  const [first, second, third, fourth, fifth] = args;
  if (isNetwork(first) && Number.isSafeInteger(second)) {
    if (fourth === undefined) throw new RangeError(`${label}: calibration readings are required`);
    return { downstream: null, model: first, layer: second, payload: third, readings: fourth, options: fifth ?? {} };
  }
  if (isNetwork(first)) {
    if (third === undefined) throw new RangeError(`${label}: calibration readings are required`);
    return { downstream: trailingLayers(first), model: null, layer: null, payload: second, readings: third, options: fourth ?? {} };
  }
  if (isDownstreamList(first)) {
    if (third === undefined) throw new RangeError(`${label}: calibration readings are required`);
    return { downstream: first, model: null, layer: null, payload: second, readings: third, options: fourth ?? {} };
  }
  throw new RangeError(`${label}: pass the new-version network and hidden layer, or the downstream layers`);
}
