import { channelEvidence, layerSize } from './correspondence.js';
import { network } from './network.js';
import { parseArguments } from './arguments.js';
import { activationVerdict } from './candidates.js';

/**
 * Read a cached activation from the shapes holders keep it in. The cache stays
 * in the previous version's channel numbering and never needs to be shared.
 */
export function cacheVector(raw) {
  let row = raw;
  if (row && !Array.isArray(row) && !ArrayBuffer.isView(row) && typeof row === 'object') {
    row = raw.cache ?? raw.cacheActivation ?? raw.activation ?? raw.activations ?? raw.values;
  }
  const values = ArrayBuffer.isView(row) ? Array.from(row) : row;
  if (!Array.isArray(values) || !values.length ||
      !values.every(x => Number.isFinite(x) && Math.abs(x) <= 1e12)) {
    throw new RangeError('invalid cached activation');
  }
  return Object.freeze(values.slice());
}

/**
 * Compile the new-version layers after the cached hidden layer into a narrow
 * network whose input width is the hidden layer's width.
 */
export function downstreamNetwork(model, layer, size) {
  if (!Number.isSafeInteger(layer) || layer < 0) {
    throw new RangeError('activation cache must precede a downstream layer');
  }
  layerSize(model, layer);
  return network(size, model.layers.slice(layer + 1).map(({ weights, bias, activation }) => ({
    weights, bias, activation,
  })));
}

function context(parsed, size) {
  const downstream = parsed.downstream
    ? network(size, parsed.downstream)
    : downstreamNetwork(parsed.model, parsed.layer, size);
  const evidence = channelEvidence(size, parsed.readings, parsed.options);
  return { downstream, evidence };
}

function judge(downstream, cache, evidence, options) {
  return activationVerdict(downstream, cache, evidence, options);
}

function validateCache(cache) {
  return cacheVector(cache);
}

function resolvedResult(prediction, evidence) {
  return Object.freeze({ status: 'resolved', prediction, correspondences: evidence.count });
}

function ambiguousResult(alternatives, evidence) {
  return Object.freeze({
    status: 'ambiguous',
    prediction: null,
    correspondences: evidence.count,
    alternatives: Object.freeze(alternatives),
  });
}

/**
 * Continue one cached activation into the current version.
 *
 * `continueActivation(newModel, layer, cache, readings, options)` uses the full
 * new-version network and the index of the hidden layer the cache belongs to.
 * `continueActivation(downstreamLayers, cache, readings, options)` uses only
 * the layers after that hidden layer, already in new-version numbering.
 *
 * Calibration readings are actual activation readouts of the same probes on
 * both versions. They may rule out some channel correspondences, and some may
 * still leave channels indistinguishable. The request resolves exactly when
 * every surviving correspondence produces the same downstream prediction; that
 * shared prediction is returned. Otherwise the result is ambiguous and lists
 * distinct candidate predictions, so a later batch of readings can re-judge
 * the request simply by calling again. Contradictory readings raise a
 * RangeError.
 */
export function continueActivation(...args) {
  const parsed = parseArguments(args, 'continueActivation');
  const cache = validateCache(parsed.payload);
  const { downstream, evidence } = context(parsed, cache.length);
  const outcome = judge(downstream, cache, evidence, parsed.options);
  return outcome.resolved
    ? resolvedResult(outcome.prediction, evidence)
    : ambiguousResult(outcome.alternatives, evidence);
}

function requestId(request, index) {
  return request && !Array.isArray(request) && !ArrayBuffer.isView(request) &&
    typeof request === 'object' && request.id !== undefined ? request.id : index;
}

/**
 * Continue a batch of cached activations. Every request shares one evidence set
 * from the readings, but each request is judged on its own: it is delivered
 * only when all remaining correspondences agree on its prediction. Requests
 * still in disagreement stay pending and can be re-judged when more readings
 * arrive. Sharding the batch across stations yields the same verdicts as
 * processing it in one place, because the evidence is identical everywhere.
 */
export function continueBatch(...args) {
  const parsed = parseArguments(args, 'continueBatch');
  if (!Array.isArray(parsed.payload) || !parsed.payload.length) {
    throw new RangeError('empty activation batch');
  }
  const caches = parsed.payload.map(validateCache);
  const size = caches[0].length;
  if (caches.some(cache => cache.length !== size)) {
    throw new RangeError('cached activation does not match layer width');
  }
  const { downstream, evidence } = context(parsed, size);
  const delivered = [];
  const pending = [];
  caches.forEach((cache, index) => {
    const outcome = judge(downstream, cache, evidence, parsed.options);
    const id = requestId(parsed.payload[index], index);
    if (outcome.resolved) delivered.push(Object.freeze({ id, prediction: outcome.prediction }));
    else pending.push(Object.freeze({ id, alternatives: Object.freeze(outcome.alternatives) }));
  });
  return Object.freeze({
    status: pending.length ? 'partial' : 'resolved',
    correspondences: evidence.count,
    delivered: Object.freeze(delivered),
    pending: Object.freeze(pending),
  });
}
