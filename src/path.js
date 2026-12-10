// Point on the straight input path. alpha = 0 is the baseline, alpha = 1 is
// the sample's own input.
export function pathPoint(baseline, input, alpha) {
  return baseline.map((value, i) => value + alpha * (input[i] - value));
}
