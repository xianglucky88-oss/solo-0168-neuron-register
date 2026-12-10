import { coefficients } from './tensor.js';

export function outputSize(model) {
  return model.layers[model.layers.length - 1].bias.length;
}

function zeros(width) { return Array(width).fill(0); }

function choices(raw, length) {
  if (!Array.isArray(raw) || !raw.length) throw new RangeError('empty candidate targets');
  return Object.freeze(raw.map(candidate => coefficients(candidate, length)));
}

// A batch example is one straight input path: `baseline` (where the sample
// started, defaulting to the zero vector) and `input` (where it is now). Its
// target is either confirmed as `target`, or still under review as the
// `candidates` a reviewer currently considers possible. Endpoint and target
// values are validated as coefficient vectors and are only ever read.
export function examples(raw, model) {
  if (!Array.isArray(raw) || !raw.length) throw new RangeError('empty examples');
  const length = outputSize(model);
  return Object.freeze(raw.map(item => {
    if (!item || typeof item !== 'object') throw new RangeError('invalid example');
    const fixed = item.target !== undefined && item.target !== null;
    const open = item.candidates !== undefined && item.candidates !== null;
    if (fixed && open) throw new RangeError('example has both target and candidates');
    if (!fixed && !open) throw new RangeError('example has no target');
    return Object.freeze({
      baseline: coefficients(item.baseline ?? zeros(model.width), model.width),
      input: coefficients(item.input, model.width),
      target: fixed ? coefficients(item.target, length) : null,
      candidates: open ? choices(item.candidates, length) : null,
    });
  }));
}

function position(list, at) {
  if (!Number.isSafeInteger(at) || at < 0 || at >= list.length) throw new RangeError('invalid example index');
  return at;
}

// Confirm one pending example. An integer selects one of the offered
// candidates; a vector records the actual target directly.
export function confirm(list, at, choice) {
  position(list, at);
  const item = list[at];
  if (!item.candidates) throw new RangeError('target already confirmed');
  const target = Number.isSafeInteger(choice)
    ? (choice >= 0 && choice < item.candidates.length ? item.candidates[choice] : null)
    : coefficients(choice, item.candidates[0].length);
  if (target === null) throw new RangeError('invalid candidate choice');
  return list.map((entry, i) => (i === at
    ? Object.freeze({ baseline: entry.baseline, input: entry.input, target, candidates: null })
    : entry));
}

// Reopen one example with a fresh set of possible targets.
export function propose(list, at, options) {
  position(list, at);
  const length = (list[at].target ?? list[at].candidates[0]).length;
  const candidates = choices(options, length);
  return list.map((entry, i) => (i === at
    ? Object.freeze({ baseline: entry.baseline, input: entry.input, target: null, candidates })
    : entry));
}

export function pending(list) {
  const out = [];
  list.forEach((item, i) => { if (!item.target) out.push(i); });
  return out;
}

export function resolved(list) {
  return list.map(item => {
    if (!item.target) throw new RangeError('unconfirmed target');
    return item;
  });
}
