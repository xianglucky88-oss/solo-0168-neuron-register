// 二维共同扰动与现场带容差读数：
// 每个特征随同一个 u=(u0,u1) 仿射变化 x_j(u)=base_j + B_j0*u0 + B_j1*u1。
// 读数 r_j 与容差 t_j 把扰动限制为若干条带的交集 F；
// 只有 F 在原均匀矩形分布下面积概率为正，差异报告才有置信结论与上线依据。

import {
  normalizeRectangle,
  polygonArea,
  intersectHalfPlanes,
  rectanglePolygon,
  finiteNumber,
} from './geometry.js';

function asNumberArray(value, length, name, fallback) {
  if (value === undefined || value === null) return fallback.slice();
  const arr = Array.isArray(value) ? value : [value];
  if (arr.length !== length || !arr.every(x => typeof x === 'number' && Number.isFinite(x))) {
    throw new RangeError(`${name} must be a length-${length} finite number array`);
  }
  return arr.slice();
}

// 把单个探针描述规范为 { id, base, B[d][2], reading, tolerance }。
export function normalizeProbe(raw, width, index) {
  if (!raw || typeof raw !== 'object') throw new RangeError('probe must be an object');
  const id = raw.id === undefined || raw.id === null ? `probe-${index}` : String(raw.id);
  const base = asNumberArray(raw.input ?? raw.features ?? raw.x ?? raw.value, width, `probe ${id} input`, new Array(width).fill(0));

  // 仿射载荷 B：d 行、每行 [du0, du1]。
  let B;
  const sensitivity = raw.sensitivity ?? raw.drift ?? raw.coefficients ?? raw.loadings;
  if (sensitivity === undefined || sensitivity === null) {
    B = Array.from({ length: width }, () => [0, 0]);
  } else if (Array.isArray(sensitivity) && sensitivity.length === width &&
    sensitivity.every(row => Array.isArray(row) && row.length === 2 && row.every(Number.isFinite))) {
    B = sensitivity.map(row => [row[0], row[1]]);
  } else {
    throw new RangeError(`probe ${id} sensitivity must be a ${width}x2 matrix`);
  }

  // 逐特征的仿射系数写法：trajectory: [{ coefficient: [a,b] }]
  if (Array.isArray(raw.trajectory)) {
    if (raw.trajectory.length !== width) throw new RangeError(`probe ${id} trajectory length mismatch`);
    B = raw.trajectory.map((item, j) => {
      const coef = item?.coefficient ?? item?.slope ?? item;
      if (!Array.isArray(coef) || coef.length !== 2 || !coef.every(Number.isFinite)) {
        throw new RangeError(`probe ${id} trajectory[${j}] needs [a,b]`);
      }
      return [coef[0], coef[1]];
    });
  }

  const reading = asNumberArray(raw.reading ?? raw.readings ?? raw.measurement ?? raw.confirmed,
    width, `probe ${id} reading`, base);
  const tolRaw = raw.tolerance ?? raw.tolerances ?? raw.tol ?? raw.toleranceBand ?? 0;
  let tolerance;
  if (Array.isArray(tolRaw)) {
    tolerance = asNumberArray(tolRaw, width, `probe ${id} tolerance`, new Array(width).fill(0));
  } else {
    finiteNumber(tolRaw, `probe ${id} tolerance`);
    if (tolRaw < 0) throw new RangeError(`probe ${id} tolerance must be nonnegative`);
    tolerance = new Array(width).fill(tolRaw);
  }
  if (!tolerance.every(t => t >= 0)) throw new RangeError(`probe ${id} tolerance must be nonnegative`);

  return Object.freeze({ id, base: Object.freeze(base), B: Object.freeze(B.map(r => Object.freeze(r))),
    reading: Object.freeze(reading), tolerance: Object.freeze(tolerance) });
}

export function normalizeProbes(probes, width) {
  if (!Array.isArray(probes) || probes.length === 0) throw new RangeError('empty probe cohort');
  const normalized = probes.map((p, i) => normalizeProbe(p, width, i));
  const ids = new Set(normalized.map(p => p.id));
  if (ids.size !== normalized.length) throw new RangeError('duplicate probe id');
  return normalized;
}

// 由带容差读数生成扰动平面上的条带半平面约束。
// |base_j + B_j·u - reading_j| <= tolerance_j
export function readingHalfPlanes(probe) {
  const planes = [];
  for (let j = 0; j < probe.base.length; j++) {
    const [a, b] = probe.B[j];
    const delta = probe.base[j] - probe.reading[j]; // x - r = delta + a u0 + b u1
    const t = probe.tolerance[j];
    // delta + a u0 + b u1 <= t  -> a u0 + b u1 <= t - delta
    planes.push({ a, b, c: t - delta, source: `${probe.id}:${j}`, side: 'upper' });
    // delta + a u0 + b u1 >= -t -> -a u0 - b u1 <= t + delta
    planes.push({ a: -a, b: -b, c: t + delta, source: `${probe.id}:${j}`, side: 'lower' });
  }
  return planes;
}

// 读数共同允许的扰动区域 F = R ∩ 所有容差条带。
export function buildAllowedRegion(rectInput, probes) {
  const rect = normalizeRectangle(rectInput);
  const planes = probes.flatMap(readingHalfPlanes);
  const polygon = intersectHalfPlanes(rect.polygon, planes);
  const area = polygonArea(polygon);
  const probability = area / rect.area;
  const feasible = polygon.length >= 3 && probability > 1e-12;
  return Object.freeze({
    rectangle: rect,
    polygon: Object.freeze(polygon.map(p => Object.freeze(p))),
    area,
    rectangleArea: rect.area,
    probability,
    feasible,
    constraints: planes.length,
  });
}

// 仅判断给定读数约束在原分布下是否有正概率（严格正面积）。
export function hasPositiveProbability(rectInput, probes) {
  return buildAllowedRegion(rectInput, probes).feasible;
}

export { rectanglePolygon };
