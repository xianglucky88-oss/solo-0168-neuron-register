export function barrier(points) {
  const start = points.find(p => p.t === 0);
  const end = points.find(p => p.t === 1);
  if (!start || !end) throw new RangeError('missing interpolation endpoints');
  return points.reduce((worst, point) => Math.max(worst, point.loss - (1 - point.t) * start.loss - point.t * end.loss), 0);
}
