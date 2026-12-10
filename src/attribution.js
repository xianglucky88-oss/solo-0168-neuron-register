import { breakpoints, union } from './breakpoints.js';
import { terms } from './cells.js';
import { integrateCell } from './analytic.js';
import { forward } from './forward.js';
import { squareError } from './square-error.js';
import { pathPoint } from './path.js';
import { resolved } from './sample.js';
import { add, expansion, value } from './exact-sum.js';

// Cut points shared by every shard of a batch. They depend only on the network
// and on each sample's endpoints, never on targets, so the cell decomposition
// is fixed before any target is confirmed and re-confirming a target cannot
// change it.
export function plan(model, list) {
  assertAffine(model);
  return union(list.map(item => breakpoints(model, item)));
}

// Merge the cut lists that several holders derived from their own samples. A
// coordinator can call this without ever seeing the inputs or targets.
export function mergePlan(lists) {
  if (!Array.isArray(lists) || !lists.length) throw new RangeError('no cut lists');
  for (const list of lists) {
    if (!Array.isArray(list)) throw new RangeError('invalid cut list');
  }
  return union(lists);
}

const AFFINE = new Set(['identity', 'relu']);

// The closed forms are exact only when every activation is affine or ReLU, so
// that the prediction is piecewise affine in alpha. Anything else is rejected
// instead of silently approximated.
function assertAffine(model) {
  for (const layer of model.layers) {
    if (!AFFINE.has(layer.activation)) throw new RangeError('attribution requires affine or ReLU activations');
  }
}

export function featuresOf(model, requested) {
  const features = requested ?? Array.from({ length: model.width }, (_, i) => i);
  if (!Array.isArray(features) || !features.length) throw new RangeError('empty feature set');
  if (new Set(features).size !== features.length) throw new RangeError('duplicate feature index');
  for (const i of features) {
    if (!Number.isSafeInteger(i) || i < 0 || i >= model.width) throw new RangeError('invalid feature index');
  }
  return features.slice().sort((a, b) => a - b);
}

// Locate a sample's affine pieces on the shared grid. A sample's switches are a
// subset of the grid, so each grid cell sits inside exactly one piece.
function place(model, item, cuts) {
  const bounds = [0, ...breakpoints(model, item), 1];
  const grid = [0, ...cuts, 1];
  const piece = [];
  for (let k = 0; k < grid.length - 1; k++) {
    const left = grid[k];
    const right = grid[k + 1];
    let found = -1;
    for (let j = 0; j < bounds.length - 1; j++) {
      if (bounds[j] <= left && right <= bounds[j + 1]) { found = j; break; }
    }
    if (found < 0) throw new RangeError('cell not covered by sample');
    piece.push(found);
  }
  return { bounds, piece };
}

// Coefficient sets for one sample, one per candidate target (or one for a
// confirmed target), on its own pieces. Coefficients are pure per-sample sums.
function coefficientsFor(model, item, bounds, features) {
  const targets = item.target ? [item.target] : item.candidates;
  return targets.map(target => bounds.slice(0, -1).map((left, j) => {
    const right = bounds[j + 1];
    return right > left ? terms(model, item, target, left, right, features) : null;
  }));
}

// A holder's local evaluation. `held` are examples this holder owns and
// `indices` are their positions in the whole cohort; `cohort` is the cohort
// size. Only aggregate coefficients leave the holder, never the baselines,
// inputs, targets or per-example predictions.
export function shard(model, held, cohort, options = {}) {
  assertAffine(model);
  const features = featuresOf(model, options.features);
  const cuts = options.cuts ?? plan(model, held);
  const indices = options.indices ?? Array.from({ length: held.length }, (_, i) => i);
  if (!Array.isArray(indices) || indices.length !== held.length) throw new RangeError('index count mismatch');
  if (new Set(indices).size !== indices.length) throw new RangeError('duplicate example index');
  for (const i of indices) {
    if (!Number.isSafeInteger(i) || i < 0 || i >= cohort) throw new RangeError('invalid example index');
  }
  if (!Number.isSafeInteger(cohort) || cohort < held.length || cohort < 1) {
    throw new RangeError('invalid cohort size');
  }
  const placed = held.map((item, e) => {
    const { bounds, piece } = place(model, item, cuts);
    const coefficients = coefficientsFor(model, item, bounds, features);
    return Object.freeze({
      index: indices[e],
      piece: Object.freeze(piece.slice()),
      coefficients: Object.freeze(coefficients),
      settled: item.target !== null,
    });
  });
  return Object.freeze({
    width: model.width,
    features: Object.freeze(features),
    cohort,
    held: held.length,
    indices: Object.freeze(indices.slice()),
    cuts: Object.freeze(cuts.slice()),
    placed,
  });
}

// Batch RMSE at one alpha, for the endpoints shown to a reviewer. Only the
// holder that owns every example can compute this.
export function lossAt(model, list, alpha) {
  if (!list.length) throw new RangeError('empty examples');
  const items = resolved(list);
  const mean = items.reduce((sum, item) =>
    sum + squareError(forward(model, pathPoint(item.baseline, item.input, alpha)), item.target), 0) / list.length;
  if (!Number.isFinite(mean)) throw new RangeError('nonfinite loss');
  return Math.sqrt(mean);
}

// Per-example predictions stay with the holder.
export function predictions(model, held) {
  return held.map(item => forward(model, item.input));
}

function sameGrid(shards) {
  const first = shards[0];
  for (const part of shards) {
    if (part.width !== first.width || part.cohort !== first.cohort) throw new RangeError('shard cohort mismatch');
    if (part.cuts.length !== first.cuts.length || part.cuts.some((value, i) => value !== first.cuts[i])) {
      throw new RangeError('shards used different cell grids');
    }
  }
  return first;
}

// For one feature, the shards that reported it must cover every cohort index
// exactly once. That is what makes a split by samples or by features harmless:
// each cohort position enters the sum once, through whichever shard owns it.
function covering(shards, feature) {
  const owners = shards.filter(part => part.features.includes(feature));
  if (!owners.length) throw new RangeError('feature not covered by any shard');
  const seen = new Set();
  for (const part of owners) {
    for (const index of part.indices) {
      if (seen.has(index)) throw new RangeError('example covered twice for one feature');
      seen.add(index);
    }
  }
  const cohort = shards[0].cohort;
  if (seen.size !== cohort) throw new RangeError('examples do not cover the cohort');
  return owners;
}

// Combine shards for one fixed target per sample. `select(shardIndex,
// exampleIndex, count)` chooses the candidate index for a pending example.
// Cells are integrated per feature; since the per-feature integral factorizes,
// asking for a subset of features in one pass gives the same values as asking
// for all of them, and merging uses exact summation, so the result is identical
// for every split of samples or features.
export function combine(shards) {
  if (!Array.isArray(shards) || !shards.length) throw new RangeError('no shards');
  const first = sameGrid(shards);
  const cohort = first.cohort;
  const grid = [0, ...first.cuts, 1];
  const features = [...new Set(shards.flatMap(part => part.features))].sort((a, b) => a - b);
  const contributions = Array(first.width).fill(0);
  const scale = 1 / Math.sqrt(cohort);
  for (const feature of features) {
    const owners = covering(shards, feature);
    const totals = expansion();
    for (let k = 0; k < grid.length - 1; k++) {
      const left = grid[k];
      const right = grid[k + 1];
      if (!(right > left)) continue;
      const A = expansion();
      const B = expansion();
      const C = expansion();
      const P0 = expansion();
      const P1 = expansion();
      owners.forEach(part => part.placed.forEach(sample => {
        const choice = typeof part.select === 'function'
          ? part.select(sample.index, sample.coefficients.length)
          : 0;
        if (!(Number.isSafeInteger(choice) && choice >= 0 && choice < sample.coefficients.length)) {
          throw new RangeError('invalid candidate choice');
        }
        const cell = sample.coefficients[choice][sample.piece[k]];
        if (!cell) return;
        add(A, cell.A);
        add(B, cell.B);
        add(C, cell.C);
        add(P0, cell.P0[feature]);
        add(P1, cell.P1[feature]);
      }));
      const raw = integrateCell(value(A), value(B), value(C), [value(P0)], [value(P1)], left, right)[0];
      if (raw !== 0) add(totals, scale * raw);
    }
    contributions[feature] = value(totals);
  }
  return contributions;
}

// Envelope of each feature's contribution over the candidate combinations of
// the pending examples, while confirmed examples stay at their target. The
// batch error normalizes by the whole batch, so samples are not separable and
// the attainable range is found by enumerating every combination of the current
// discrete candidates. `limit` bounds that enumeration; a wider candidate set is
// rejected rather than silently truncated.
export function range(shards, limit = 1 << 16) {
  if (!Array.isArray(shards) || !shards.length) throw new RangeError('no shards');
  const first = sameGrid(shards);
  const pending = shards.flatMap((part, s) => part.placed
    .filter(sample => !sample.settled)
    .map(sample => ({ s, index: sample.index, count: sample.coefficients.length })));
  const features = [...new Set(shards.flatMap(part => part.features))].sort((a, b) => a - b);
  const low = Array(first.width).fill(Infinity);
  const high = Array(first.width).fill(-Infinity);
  const absorb = (point) => {
    for (const feature of features) {
      if (point[feature] < low[feature]) low[feature] = point[feature];
      if (point[feature] > high[feature]) high[feature] = point[feature];
    }
  };
  if (pending.length === 0) absorb(combine(shards));
  else {
    const total = pending.reduce((product, entry) => product * entry.count, 1);
    if (total > limit) throw new RangeError('too many candidate combinations');
    const chosen = new Map();
    const view = () => shards.map((part, s) => ({
      ...part,
      select: (index) => chosen.get(`${s}:${index}`) ?? 0,
    }));
    const visit = (depth) => {
      if (depth === pending.length) { absorb(combine(view())); return; }
      const entry = pending[depth];
      for (let c = 0; c < entry.count; c++) {
        chosen.set(`${entry.s}:${entry.index}`, c);
        visit(depth + 1);
      }
    };
    visit(0);
  }
  return features.map(feature => ({
    feature, low: low[feature], high: high[feature],
    settled: low[feature] > 0 || high[feature] < 0,
  }));
}

// Convenience for a single process: plan, evaluate and combine the whole batch.
export function attribute(model, list, options = {}) {
  const cohort = list.length;
  if (!cohort) throw new RangeError('empty examples');
  const cuts = plan(model, list);
  const part = shard(model, list, cohort, { ...options, cuts });
  return {
    contributions: combine([part]),
    start: list.every(item => item.target) ? lossAt(model, list, 0) : null,
    end: list.every(item => item.target) ? lossAt(model, list, 1) : null,
    pending: list.reduce((out, item, i) => (item.target ? out : [...out, i]), []),
  };
}
