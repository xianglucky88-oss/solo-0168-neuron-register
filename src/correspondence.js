import { calibrationReadings, readingSize } from './reading.js';

const DEFAULT_TOLERANCE = 1e-9;
const DEFAULT_LIMIT = 1_000_000;
const MATERIALIZE_LIMIT = 10_000;

function toleranceOf(options = {}) {
  const tolerance = options.tolerance != null ? options.tolerance : DEFAULT_TOLERANCE;
  if (!Number.isFinite(tolerance) || tolerance < 0) throw new RangeError('invalid calibration tolerance');
  return tolerance;
}

function limitOf(options = {}) {
  const limit = options.limit != null ? options.limit : DEFAULT_LIMIT;
  if (!Number.isSafeInteger(limit) || limit < 1) throw new RangeError('invalid correspondence limit');
  return limit;
}

/** Two values agree up to a relative tolerance. */
export function closeValue(a, b, tolerance = DEFAULT_TOLERANCE) {
  return Math.abs(a - b) <= tolerance * Math.max(1, Math.abs(a), Math.abs(b));
}

export function sameValues(a, b, tolerance = DEFAULT_TOLERANCE) {
  if (a.length !== b.length) return false;
  return a.every((x, i) => closeValue(x, b[i], tolerance));
}

/** Validate a hidden-layer index of a full new-version network. */
export function layerSize(model, layer) {
  if (!model || !Array.isArray(model.layers) || !model.layers.length) throw new RangeError('invalid network');
  if (!Number.isSafeInteger(layer) || layer < 0 || layer >= model.layers.length - 1) {
    throw new RangeError('activation cache must precede a downstream layer');
  }
  return model.layers[layer].bias.length;
}

function pairAllowed(reading, oldChannel, newChannel, tolerance) {
  if (reading.oldMask && !reading.oldMask[oldChannel]) return true;
  if (reading.nextMask && !reading.nextMask[newChannel]) return true;
  return closeValue(reading.old[oldChannel], reading.next[newChannel], tolerance);
}

/** Kuhn's algorithm: does `allowed` (old -> new) admit a perfect matching? */
function hasPerfectMatching(allowed) {
  const size = allowed.length;
  const owner = Array(size).fill(-1);
  const visit = (row, seen) => {
    for (const column of allowed[row]) {
      if (seen[column]) continue;
      seen[column] = true;
      if (owner[column] === -1 || visit(owner[column], seen)) {
        owner[column] = row;
        return true;
      }
    }
    return false;
  };
  for (let row = 0; row < size; row++) {
    if (!visit(row, Array(size).fill(false))) return false;
  }
  return true;
}

/**
 * Pairwise channel compatibility. Previous channel `i` may take new channel
 * number `j` only when every calibration probe read the same activation on
 * both sides. Returns `allowed[i]`, the new channels open to previous i.
 *
 * Readings that leave a channel with no possible partner, or that admit no
 * one-to-one correspondence at all, are rejected as contradictory.
 */
export function allowedChannels(readings, size, options = {}) {
  if (!Number.isSafeInteger(size) || size < 1) throw new RangeError('invalid activation width');
  if (readingSize(readings) && readingSize(readings) !== size) {
    throw new RangeError('calibration readings do not match layer width');
  }
  const tolerance = toleranceOf(options);
  const allowed = Array.from({ length: size }, (_, i) => {
    const row = [];
    for (let j = 0; j < size; j++) {
      if (readings.every(reading => pairAllowed(reading, i, j, tolerance))) row.push(j);
    }
    return row;
  });
  if (allowed.some(row => !row.length)) {
    throw new RangeError('calibration readings are mutually contradictory');
  }
  const reachable = new Set(allowed.flat());
  if (reachable.size !== size || !hasPerfectMatching(allowed)) {
    throw new RangeError('calibration readings are mutually contradictory');
  }
  return allowed;
}

/**
 * Split the compatibility relation into complete bipartite blocks when it
 * decomposes that way. Inside a block every previous channel may take any new
 * channel, so the admitted correspondences are exactly the products of
 * per-block permutations.
 */
export function allowedClasses(allowed) {
  const size = allowed.length;
  const reverse = Array.from({ length: size }, () => []);
  for (let i = 0; i < size; i++) for (const j of allowed[i]) reverse[j].push(i);
  const groups = new Map();
  for (let i = 0; i < size; i++) {
    const key = allowed[i].join(',');
    if (!groups.has(key)) groups.set(key, { columns: allowed[i], rows: [] });
    groups.get(key).rows.push(i);
  }
  const blocks = [];
  const seen = new Set();
  for (const { columns, rows } of groups.values()) {
    if (columns.length !== rows.length) return null;
    for (const j of columns) {
      if (seen.has(j) || reverse[j].length !== rows.length) return null;
      for (let k = 0; k < rows.length; k++) {
        if (reverse[j][k] !== rows[k]) return null;
      }
      seen.add(j);
    }
    blocks.push({ old: rows.slice(), next: columns.slice() });
  }
  if (seen.size !== size) return null;
  blocks.sort((a, b) => a.old[0] - b.old[0]);
  return blocks;
}

function factorial(n) {
  let value = 1;
  for (let i = 2; i <= n; i++) value *= i;
  return value;
}

export function classCount(groups) {
  return groups.reduce((total, group) => total * factorial(group.old.length), 1);
}

/**
 * Canonical correspondence: new channel `group.next[k]` takes previous channel
 * `group.old[k]`. The array is indexed by new channel and stores the previous
 * channel that supplies it.
 */
export function representativeOrder(groups, size) {
  const order = Array(size).fill(-1);
  for (const group of groups) group.next.forEach((column, k) => { order[column] = group.old[k]; });
  return order;
}

/** All one-to-one matchings `old -> new`, pruned by option count. */
export function* matchings(allowed, limit = DEFAULT_LIMIT) {
  const size = allowed.length;
  const used = Array(size).fill(false);
  const assignment = Array(size).fill(-1);
  let yielded = 0;
  function* search(rows) {
    if (!rows.length) {
      yielded++;
      yield assignment.slice();
      return;
    }
    let pick = 0;
    for (let i = 1; i < rows.length; i++) {
      if (allowed[rows[i]].length < allowed[rows[pick]].length) pick = i;
    }
    const row = rows[pick];
    const rest = rows.slice(0, pick).concat(rows.slice(pick + 1));
    for (const column of allowed[row]) {
      if (used[column]) continue;
      used[column] = true;
      assignment[row] = column;
      yield* search(rest);
      assignment[row] = -1;
      used[column] = false;
      if (yielded >= limit) return;
    }
  }
  yield* search(Array.from({ length: size }, (_, i) => i));
}

export function compareOrders(a, b) {
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return a[i] - b[i];
  }
  return 0;
}

function* permutations(indices, limit) {
  if (indices.length <= 1) {
    yield indices.slice();
    return;
  }
  for (let i = 0; i < indices.length; i++) {
    if (i > 0 && indices[i] === indices[i - 1]) continue;
    const rest = [...indices.slice(0, i), ...indices.slice(i + 1)];
    for (const tail of permutations(rest, limit)) {
      yield [indices[i], ...tail];
      if (--limit < 1) return;
    }
  }
}

/**
 * Stream admitted correspondences (indexed by new channel) in a deterministic
 * order without materializing them. Block-structured evidence expands block by
 * block; other relations use a pruned backtracking search. Identical evidence
 * always yields an identical sequence, so partial results from different
 * stations line up. Exceeding `limit` entries raises rather than truncating.
 */
export function* orderStream(evidence, limit = DEFAULT_LIMIT) {
  const { size, allowed, groups } = evidence;
  let produced = 0;
  if (groups) {
    function* expand(k, order) {
      if (produced > limit) throw new RangeError('too many channel correspondences to enumerate');
      if (k === groups.length) {
        produced++;
        yield order.slice();
        return;
      }
      const group = groups[k];
      for (const perm of permutations(group.old, limit - produced + 1)) {
        const copy = order.slice();
        group.next.forEach((column, index) => { copy[column] = perm[index]; });
        yield* expand(k + 1, copy);
        if (produced > limit) return;
      }
    }
    yield* expand(0, Array(size).fill(-1));
    return;
  }
  for (const assignment of matchings(allowed, limit + 1)) {
    if (++produced > limit) throw new RangeError('too many channel correspondences to enumerate');
    const order = Array(size).fill(-1);
    for (let old = 0; old < size; old++) order[assignment[old]] = old;
    yield order;
  }
}

/** All admitted correspondences as explicit orders, or null past `limit`. */
export function enumerateOrders(evidence, limit = DEFAULT_LIMIT) {
  if (!(evidence.count <= limit)) return null;
  const orders = [];
  for (const order of orderStream(evidence, limit + 1)) {
    orders.push(order);
    if (orders.length > limit) return null;
  }
  if (orders.length !== evidence.count) throw new RangeError('inconsistent channel evidence');
  orders.sort(compareOrders);
  return orders;
}

/**
 * Complete evidence set for one activation layer of width `size`.
 *
 * `groups` describes the channel classes the readings cannot distinguish and
 * `count` is how many one-to-one correspondences remain. `orders` materializes
 * them (sorted) when `count` is at most the enumeration limit, which keeps
 * evidence from consuming unbounded memory; callers that need the full list
 * can stream it with `orderStream`. The result is a pure function of the
 * readings, so sharded and centralized work see identical evidence.
 */
export function channelEvidence(size, rawReadings, options = {}) {
  if (!Number.isSafeInteger(size) || size < 1) throw new RangeError('invalid activation width');
  const readings = calibrationReadings(rawReadings);
  if (readingSize(readings) && readingSize(readings) !== size) {
    throw new RangeError('calibration readings do not match layer width');
  }
  const allowed = allowedChannels(readings, size, options);
  const groups = allowedClasses(allowed);
  const limit = limitOf(options);
  let count;
  if (groups) {
    count = classCount(groups);
  } else {
    if (!hasPerfectMatching(allowed)) {
      throw new RangeError('no channel correspondence fits the calibration readings');
    }
    const found = [...matchings(allowed, limit + 1)];
    if (!found.length) throw new RangeError('no channel correspondence fits the calibration readings');
    if (found.length > limit) throw new RangeError('too many channel correspondences to enumerate');
    count = found.length;
  }
  if (!(count >= 1)) throw new RangeError('no channel correspondence fits the calibration readings');
  const evidence = { size, readings, allowed, groups, count };
  const orders = enumerateOrders(evidence, Math.min(limit, MATERIALIZE_LIMIT));
  return Object.freeze({
    size,
    readings: Object.freeze(readings),
    allowed: Object.freeze(allowed.map(row => Object.freeze(row))),
    groups: groups ? Object.freeze(groups.map(group => Object.freeze({
      old: Object.freeze(group.old),
      next: Object.freeze(group.next),
    }))) : null,
    count,
    orders: orders ? Object.freeze(orders.map(order => Object.freeze(order))) : null,
  });
}

/**
 * Renumber a cached activation into current channel numbering. `order[i]` is
 * the previous channel that supplies new channel `i`, matching `relabel`.
 */
export function renumber(cache, order) {
  if (cache.length !== order.length) {
    throw new RangeError('cached activation does not match channel correspondence');
  }
  return order.map(index => cache[index]);
}

export { DEFAULT_TOLERANCE, DEFAULT_LIMIT };
