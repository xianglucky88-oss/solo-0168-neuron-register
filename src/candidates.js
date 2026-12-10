import { renumber, representativeOrder, orderStream, DEFAULT_TOLERANCE } from './correspondence.js';
import { forward } from './forward.js';

const DEFAULT_ALTERNATIVES = 16;
const DEFAULT_ARRANGEMENTS = 1_000_000;

function toleranceOf(options = {}) {
  const tolerance = options.tolerance != null ? options.tolerance : DEFAULT_TOLERANCE;
  if (!Number.isFinite(tolerance) || tolerance < 0) throw new RangeError('invalid prediction tolerance');
  return tolerance;
}

function predictionLimit(options = {}) {
  const limit = options.alternatives != null ? options.alternatives : DEFAULT_ALTERNATIVES;
  if (!Number.isSafeInteger(limit) || limit < 2) throw new RangeError('invalid alternative limit');
  return limit;
}

function arrangementLimit(options = {}) {
  const limit = options.arrangements != null ? options.arrangements : DEFAULT_ARRANGEMENTS;
  if (!Number.isSafeInteger(limit) || limit < 1) throw new RangeError('invalid arrangement limit');
  return limit;
}

function sameVector(a, b, tolerance) {
  if (a.length !== b.length) return false;
  return a.every((x, i) => Math.abs(x - b[i]) <= tolerance * Math.max(1, Math.abs(x), Math.abs(b[i])));
}

function add(predictions, prediction, tolerance, cap) {
  if (predictions.some(value => sameVector(value, prediction, tolerance))) return predictions.length >= cap;
  predictions.push(prediction);
  return predictions.length >= cap;
}

/** Distinct orderings of a multiset; exactly equal values are collapsed. */
function* permutationsOf(values) {
  const sorted = values.slice().sort((a, b) => a - b);
  const size = sorted.length;
  const used = Array(size).fill(false);
  const current = [];
  function* walk() {
    if (current.length === size) {
      yield current.slice();
      return;
    }
    for (let i = 0; i < size; i++) {
      if (used[i]) continue;
      if (i > 0 && !used[i - 1] && sorted[i] === sorted[i - 1]) continue;
      used[i] = true;
      current.push(sorted[i]);
      yield* walk();
      current.pop();
      used[i] = false;
    }
  }
  yield* walk();
}

/**
 * Compose the leading run of linear (`identity`) layers into one affine map.
 *
 * Downstream predictions see the cached activation only through this map
 * followed by the first nonlinear layer (or the output, if every layer is
 * linear). Permutations inside a class that leave `matrix * x` unchanged
 * therefore cannot affect the prediction at all.
 */
function headMap(downstream) {
  const layers = downstream.layers;
  let matrix = layers[0].weights.map(row => row.slice());
  let index = 1;
  while (index < layers.length && layers[index - 1].activation === 'identity') {
    const next = layers[index].weights;
    matrix = next.map(row => {
      const composed = Array(matrix[0].length).fill(0);
      for (let i = 0; i < row.length; i++) {
        const weight = row[i];
        if (weight === 0) continue;
        for (let k = 0; k < composed.length; k++) composed[k] += weight * matrix[i][k];
      }
      return composed;
    });
    index++;
  }
  return matrix;
}

/**
 * A class is inert when permuting the cached values it supplies cannot change
 * the prediction at all:
 *
 *  - all its cached values are exactly equal, so every arrangement yields the
 *    identical activation vector; or
 *  - the composed leading affine map - the only path by which the cached
 *    activation reaches the prediction - gives every new channel in the class
 *    an identical column, so its input to the first nonlinear layer is
 *    unchanged.
 *
 * Both tests are exact. Near-equal values stay active and are compared against
 * the prediction tolerance, so downstream amplification can never turn a real
 * difference into a false resolution.
 */
function isInert(group, cache, matrix) {
  const values = group.old.map(channel => cache[channel]);
  if (values.every(value => value === values[0])) return true;
  const first = group.next[0];
  return matrix.every(row => group.next.every(column => row[column] === row[first]));
}

/**
 * Decide a cached activation against all correspondences the readings still
 * admit.
 *
 * `resolved` is true exactly when every admitted correspondence yields the
 * same downstream prediction, and then `prediction` holds that value. Otherwise
 * `alternatives` lists distinct candidate predictions (up to
 * `options.alternatives`). The verdict is deterministic, so every station
 * reaches the same decision from the same evidence.
 *
 * For class-structured evidence, each indistinguishable class is expanded over
 * its distinct cached-value arrangements - exactly the distinct activation
 * vectors reachable - and inert classes are skipped. Otherwise every admitted
 * correspondence is examined. Proving the verdict may take at most
 * `options.arrangements` evaluations; beyond that a RangeError is raised
 * rather than returning an unverified answer.
 */
export function activationVerdict(downstream, cache, evidence, options = {}) {
  const tolerance = toleranceOf(options);
  const cap = predictionLimit(options);
  const budget = arrangementLimit(options);
  const predictions = [];

  if (!evidence.groups) {
    let steps = 0;
    for (const order of orderStream(evidence, budget + 1)) {
      if (++steps > budget) throw new RangeError('too many channel arrangements to judge the request');
      if (add(predictions, forward(downstream, renumber(cache, order)), tolerance, cap)) break;
    }
    if (!predictions.length) throw new RangeError('no channel correspondence fits the calibration readings');
    if (predictions.length === 1) return { resolved: true, prediction: predictions[0], alternatives: null };
    return { resolved: false, prediction: null, alternatives: predictions };
  }

  const { size, groups } = evidence;
  const matrix = headMap(downstream);
  const base = renumber(cache, representativeOrder(groups, size));
  const current = base.slice();
  let steps = 0;
  function* walk(k) {
    if (predictions.length >= cap) return;
    if (k === groups.length) {
      if (++steps > budget) throw new RangeError('too many channel arrangements to judge the request');
      const prediction = forward(downstream, current);
      if (!predictions.some(value => sameVector(value, prediction, tolerance))) predictions.push(prediction);
      return;
    }
    const group = groups[k];
    if (isInert(group, cache, matrix)) {
      yield* walk(k + 1);
      return;
    }
    for (const arrangement of permutationsOf(group.old.map(channel => cache[channel]))) {
      group.next.forEach((column, index) => { current[column] = arrangement[index]; });
      yield* walk(k + 1);
      if (predictions.length >= cap) return;
    }
  }
  for (const _ of walk(0)) void _;
  if (!predictions.length) throw new RangeError('no channel correspondence fits the calibration readings');
  if (predictions.length === 1) return { resolved: true, prediction: predictions[0], alternatives: null };
  return { resolved: false, prediction: null, alternatives: predictions };
}
