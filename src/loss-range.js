import { channelEvidence, renumber, orderStream } from './correspondence.js';
import { network } from './network.js';
import { forward } from './forward.js';
import { cacheVector } from './continuation.js';
import { parseArguments } from './arguments.js';

const DEFAULT_LIMIT = 100_000;

function limitOf(options = {}) {
  const limit = options.limit != null ? options.limit : DEFAULT_LIMIT;
  if (!Number.isSafeInteger(limit) || limit < 1) throw new RangeError('invalid correspondence limit');
  return limit;
}

function targetVector(target, width) {
  const values = ArrayBuffer.isView(target) ? Array.from(target) : target;
  if (!Array.isArray(values) || values.length !== width ||
      !values.every(x => Number.isFinite(x) && Math.abs(x) <= 1e12)) {
    throw new RangeError('target does not match output width');
  }
  return Object.freeze(values.slice());
}

function recordParts(record) {
  if (!record || typeof record !== 'object' || Array.isArray(record) || ArrayBuffer.isView(record)) {
    throw new RangeError('loss record must pair a cache with a target');
  }
  const cache = record.cache ?? record.cacheActivation ?? record.activation ?? record.activations;
  if (cache === undefined) throw new RangeError('loss record is missing its cache');
  if (record.target === undefined) throw new RangeError('loss record is missing its target');
  return { cache, target: record.target };
}

function context(parsed, size) {
  let layers;
  if (parsed.downstream) {
    layers = parsed.downstream;
  } else {
    const { model, layer } = parsed;
    if (!Number.isSafeInteger(layer) || layer < 0 || !model || !Array.isArray(model.layers) ||
        layer >= model.layers.length - 1) {
      throw new RangeError('activation cache must precede a downstream layer');
    }
    layers = model.layers.slice(layer + 1);
  }
  const downstream = network(size, layers.map(({ weights, bias, activation }) => ({
    weights, bias, activation,
  })));
  const width = downstream.layers[downstream.layers.length - 1].bias.length;
  const evidence = channelEvidence(size, parsed.readings, parsed.options);
  return { downstream, width, evidence };
}

/** Squared error of one record under one correspondence. */
function recordError(downstream, order, cache, target) {
  const prediction = forward(downstream, renumber(cache, order));
  let total = 0;
  for (let i = 0; i < prediction.length; i++) total += (prediction[i] - target[i]) ** 2;
  return total;
}

/**
 * Stable identity of the evidence that fixes the meaning of every total. Two
 * batches with the same allowed channel pairs enumerate correspondences in the
 * same canonical order, so their partial totals add exactly.
 */
export function evidenceKey(evidence) {
  return JSON.stringify({ size: evidence.size, allowed: evidence.allowed });
}

/**
 * Per-correspondence total squared error for a set of records.
 *
 * `totals[k]` sums the squared error of every record under the k-th admitted
 * correspondence, in canonical order. Totals add across record subsets, so a
 * station summarizing its own records produces partial totals that combine
 * exactly into the centralized result while caches, targets and per-record
 * predictions stay on the holding side.
 *
 * Proving the totals may take at most `options.limit` correspondences; beyond
 * that a RangeError is raised instead of an incomplete summary.
 */
export function lossSummary(...args) {
  const parsed = parseArguments(args, 'lossSummary');
  if (!Array.isArray(parsed.payload) || !parsed.payload.length) throw new RangeError('empty loss records');
  const parts = parsed.payload.map(recordParts);
  const values = parts.map(part => cacheVector(part.cache));
  const size = values[0].length;
  if (values.some(cache => cache.length !== size)) {
    throw new RangeError('cached activation does not match layer width');
  }
  const { downstream, width, evidence } = context(parsed, size);
  const records = parts.map((part, index) => ({
    cache: values[index],
    target: targetVector(part.target, width),
  }));
  const limit = limitOf(parsed.options);
  const totals = [];
  for (const order of orderStream(evidence, limit + 1)) {
    if (totals.length > limit) throw new RangeError('too many channel correspondences for an exact loss range');
    totals.push(records.reduce(
      (sum, { cache, target }) => sum + recordError(downstream, order, cache, target), 0));
  }
  if (totals.length > limit) throw new RangeError('too many channel correspondences for an exact loss range');
  if (totals.length !== evidence.count) throw new RangeError('inconsistent channel evidence');
  return Object.freeze({
    count: records.length,
    correspondences: evidence.count,
    evidence: evidenceKey(evidence),
    totals: Object.freeze(totals),
  });
}

function aligned(summaries) {
  if (!Array.isArray(summaries) || !summaries.length) throw new RangeError('empty loss summaries');
  const length = summaries[0].totals?.length;
  if (!length) throw new RangeError('invalid loss summary');
  const { correspondences, evidence } = summaries[0];
  for (const summary of summaries) {
    if (!summary.totals || summary.totals.length !== length ||
        summary.correspondences !== correspondences || summary.evidence !== evidence) {
      throw new RangeError('loss summaries disagree on calibration evidence');
    }
  }
  return { length, correspondences, evidence };
}

/**
 * Add partial summaries produced from the same calibration evidence. Because
 * every summary lists correspondence totals in the same canonical order, the
 * sum is exactly the summary a single station would obtain from all records.
 */
export function combineLoss(summaries) {
  const { length, correspondences, evidence } = aligned(summaries);
  const totals = Array(length).fill(0);
  let records = 0;
  for (const summary of summaries) {
    if (!Number.isSafeInteger(summary.count) || summary.count < 1) throw new RangeError('invalid loss summary count');
    records += summary.count;
    for (let k = 0; k < length; k++) totals[k] += summary.totals[k];
  }
  return Object.freeze({ count: records, correspondences, evidence, totals: Object.freeze(totals) });
}

function range(totals, count, correspondences) {
  if (!Number.isSafeInteger(count) || count < 1) throw new RangeError('invalid loss record count');
  let min = Infinity;
  let max = -Infinity;
  for (const total of totals) {
    const loss = total / count;
    if (loss < min) min = loss;
    if (loss > max) max = loss;
  }
  if (!Number.isFinite(min)) throw new RangeError('invalid loss summary');
  return Object.freeze({ min, max, count, correspondences });
}

/**
 * Tightest batch average squared loss supported by the current evidence.
 *
 * All records in the batch share a single correspondence, so the range runs
 * over complete correspondences: the minimum and maximum of `total / count`
 * across admitted orders. Per-record choices are never mixed.
 */
export function lossRangeFromSummary(summary) {
  if (!summary || !summary.totals) throw new RangeError('invalid loss summary');
  return range(summary.totals, summary.count, summary.correspondences);
}

/**
 * Tightest batch loss range computed in one place from raw records. Accepts
 * the same calling forms as `continueActivation`.
 */
export function lossRange(...args) {
  return lossRangeFromSummary(lossSummary(...args));
}
