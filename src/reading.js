const PREVIOUS_KEYS = [
  'old', 'before', 'previous', 'prior', 'source', 'was', 'from', 'oldVersion', 'previousVersion',
  'oldActivation', 'oldActivations', 'previousActivation', 'previousActivations', 'priorActivation',
];
const CURRENT_KEYS = [
  'next', 'after', 'current', 'now', 'new', 'became', 'to', 'newVersion', 'currentVersion',
  'newActivation', 'newActivations', 'currentActivation', 'currentActivations', 'nextActivation',
];
const VECTOR_KEYS = ['activation', 'activations', 'values', 'readout', 'output', 'channels'];

function asArray(value) {
  if (Array.isArray(value)) return value;
  if (ArrayBuffer.isView(value)) return Array.from(value);
  return null;
}

/**
 * One side of a reading. A `null` (or omitted) entry marks a channel the probe
 * did not observe; those channels carry no information and are skipped when
 * pairing. Values must be finite and bounded like every other tensor.
 */
function side(value, label) {
  let row = asArray(value);
  if (row == null && value && typeof value === 'object' && !Array.isArray(value)) {
    for (const key of VECTOR_KEYS) {
      if (Object.hasOwn(value, key)) {
        row = asArray(value[key]);
        if (row != null) break;
      }
    }
  }
  if (row == null || !row.length) throw new RangeError(`invalid calibration ${label} reading`);
  const values = [];
  const mask = [];
  for (const entry of row) {
    if (entry === null || entry === undefined) {
      values.push(0);
      mask.push(false);
      continue;
    }
    if (!Number.isFinite(entry) || Math.abs(entry) > 1e12) {
      throw new RangeError(`invalid calibration ${label} reading`);
    }
    values.push(entry);
    mask.push(true);
  }
  return { values: Object.freeze(values), mask: Object.freeze(mask) };
}

function pick(item, keys, label) {
  for (const key of keys) {
    if (Object.hasOwn(item, key)) return item[key];
  }
  throw new RangeError(`calibration reading is missing its ${label} side`);
}

/**
 * Normalize one calibration observation. A reading pairs the activation vector
 * recorded on the previous version with the vector read on the new version for
 * the same probe. Both vectors are expressed in their own channel numbering;
 * entries may be `null` where the probe observed nothing.
 *
 * Accepted forms: `[previousVector, currentVector]` or an object carrying a
 * previous side (`old`, `before`, `previous`, ...) and a current side (`next`,
 * `after`, `current`, ...).
 */
export function calibrationReading(raw) {
  let previous;
  let current;
  if (Array.isArray(raw) || ArrayBuffer.isView(raw)) {
    const pair = asArray(raw);
    if (pair.length !== 2 || asArray(pair[0]) == null || asArray(pair[1]) == null) {
      throw new RangeError('calibration reading must pair two vectors');
    }
    [previous, current] = pair;
  } else if (raw && typeof raw === 'object') {
    previous = pick(raw, PREVIOUS_KEYS, 'previous');
    current = pick(raw, CURRENT_KEYS, 'new');
  } else {
    throw new RangeError('invalid calibration reading');
  }
  const old = side(previous, 'previous');
  const next = side(current, 'new');
  if (old.values.length !== next.values.length) {
    throw new RangeError('calibration readings have mismatched channel counts');
  }
  const probe = raw && !Array.isArray(raw) && !ArrayBuffer.isView(raw) && raw.probe !== undefined
    ? raw.probe
    : undefined;
  return Object.freeze({
    old: old.values,
    next: next.values,
    oldMask: old.mask,
    nextMask: next.mask,
    probe,
  });
}

export function calibrationReadings(raw) {
  if (raw == null) return Object.freeze([]);
  if (!Array.isArray(raw)) throw new RangeError('calibration readings must be a list');
  const readings = raw.map(calibrationReading);
  const size = readings.length ? readings[0].old.length : 0;
  if (readings.some(reading => reading.old.length !== size)) {
    throw new RangeError('calibration readings have mismatched channel counts');
  }
  return Object.freeze(readings);
}

export function readingSize(readings) {
  return readings.length ? readings[0].old.length : 0;
}
