import { align } from './align.js';
import { probeGap } from './probes.js';
import { curve } from './curve.js';
import { barrier } from './barrier.js';
import { interpolate } from './interpolate.js';
export function mergeStudy(a, b, examples, positions = [0, 0.5, 1]) {
  const fit = align(a, b);
  const gap = probeGap(b, fit.candidate, examples.map(e => e.input));
  const before = curve(a, b, positions, examples);
  const after = curve(a, fit.candidate, positions, examples);
  return { fit, gap, before, after, barriers: [barrier(before), barrier(after)], midpoint: interpolate(a, fit.candidate, 0.5) };
}
