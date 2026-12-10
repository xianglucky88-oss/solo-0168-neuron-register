// 二维扰动几何：矩形规范化、凸多边形裁剪、面积与确定性分位数。
// 全部为无依赖纯函数，供分站差异分析的精确覆盖率计算使用。

export const GEOM_EPS = 1e-12;

export function finiteNumber(value, name) {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new RangeError(`${name} must be a finite number`);
  }
  return value;
}

export function checkConfidence(confidence) {
  if (confidence === undefined) return 0.95;
  finiteNumber(confidence, 'confidence');
  if (!(confidence > 0 && confidence <= 1)) throw new RangeError('confidence must lie in (0, 1]');
  return confidence;
}

// 接受 [[xmin,ymin],[xmax,ymax]]、{ min, max } 或 { x0,y0,x1,y1 }。
export function normalizeRectangle(rect) {
  let min;
  let max;
  if (Array.isArray(rect) && rect.length === 2 && Array.isArray(rect[0]) && Array.isArray(rect[1])) {
    min = rect[0];
    max = rect[1];
  } else if (rect && typeof rect === 'object' && Array.isArray(rect.min) && Array.isArray(rect.max)) {
    min = rect.min;
    max = rect.max;
  } else if (rect && typeof rect === 'object' && ['x0', 'y0', 'x1', 'y1'].every(k => Number.isFinite(rect[k]))) {
    min = [rect.x0, rect.y0];
    max = [rect.x1, rect.y1];
  } else {
    throw new RangeError('invalid perturbation rectangle');
  }
  if (min.length !== 2 || max.length !== 2 ||
    !min.every(Number.isFinite) || !max.every(Number.isFinite)) {
    throw new RangeError('rectangle coordinates must be finite pairs');
  }
  if (!(max[0] > min[0]) || !(max[1] > min[1])) {
    throw new RangeError('rectangle must have positive area');
  }
  const bounds = { min: [min[0], min[1]], max: [max[0], max[1]] };
  return Object.freeze({ ...bounds, area: (max[0] - min[0]) * (max[1] - min[1]), polygon: rectanglePolygon(bounds) });
}

// 逆时针矩形顶点。
export function rectanglePolygon({ min, max }) {
  return [
    [min[0], min[1]],
    [max[0], min[1]],
    [max[0], max[1]],
    [min[0], max[1]],
  ];
}

export function polygonArea(poly) {
  if (!Array.isArray(poly) || poly.length < 3) return 0;
  let twice = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x0, y0] = poly[i];
    const [x1, y1] = poly[(i + 1) % poly.length];
    twice += x0 * y1 - x1 * y0;
  }
  return Math.abs(twice) / 2;
}

export function polygonCentroid(poly) {
  if (poly.length < 3) {
    const n = poly.length || 1;
    return poly.reduce((q, p) => [q[0] + p[0] / n, q[1] + p[1] / n], [0, 0]);
  }
  let twice = 0;
  let cx = 0;
  let cy = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x0, y0] = poly[i];
    const [x1, y1] = poly[(i + 1) % poly.length];
    const cross = x0 * y1 - x1 * y0;
    twice += cross;
    cx += (x0 + x1) * cross;
    cy += (y0 + y1) * cross;
  }
  if (Math.abs(twice) < GEOM_EPS) {
    const n = poly.length;
    return poly.reduce((q, p) => [q[0] + p[0] / n, q[1] + p[1] / n], [0, 0]);
  }
  return [cx / (3 * twice), cy / (3 * twice)];
}

// 去除连续重合点与闭合重复点。
export function cleanPolygon(poly, scale = 1) {
  const tol = 1e-10 * Math.max(1, Math.abs(scale));
  const out = [];
  for (const p of poly) {
    if (!Array.isArray(p) || p.length !== 2 || !p.every(Number.isFinite)) continue;
    const last = out[out.length - 1];
    if (!last || Math.hypot(p[0] - last[0], p[1] - last[1]) > tol) out.push([p[0], p[1]]);
  }
  if (out.length > 1) {
    const first = out[0];
    const last = out[out.length - 1];
    if (Math.hypot(first[0] - last[0], first[1] - last[1]) <= tol) out.pop();
  }
  return out.length >= 3 && polygonArea(out) > GEOM_EPS * Math.max(1, scale * scale) ? out : [];
}

// Sutherland–Hodgman：保留满足 a*x + b*y <= c 的部分。
export function clipHalfPlane(poly, a, b, c) {
  if (!poly.length) return [];
  const signed = p => a * p[0] + b * p[1] - c;
  const inside = v => v <= GEOM_EPS * Math.max(1, Math.abs(a), Math.abs(b), Math.abs(c));
  const out = [];
  let s = poly[poly.length - 1];
  let fs = signed(s);
  for (const e of poly) {
    const fe = signed(e);
    const sin = inside(fs);
    const ein = inside(fe);
    if (ein) {
      if (!sin) {
        const t = fs / (fs - fe);
        out.push([s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])]);
      }
      out.push([e[0], e[1]]);
    } else if (sin) {
      const t = fs / (fs - fe);
      out.push([s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])]);
    }
    s = e;
    fs = fe;
  }
  return cleanPolygon(out);
}

// 保留 lo <= a*x + b*y <= hi。
export function clipSlab(poly, a, b, lo, hi) {
  let next = clipHalfPlane(poly, a, b, hi);
  next = clipHalfPlane(next, -a, -b, -lo);
  return next;
}

// 用一组半平面（a*x+b*y<=c）裁剪初始多边形。
export function intersectHalfPlanes(poly, halfPlanes) {
  let current = poly;
  for (const { a, b, c } of halfPlanes) {
    current = clipHalfPlane(current, a, b, c);
    if (!current.length) break;
  }
  return current;
}

// 用凸多边形（顶点逆时针）裁剪任意多边形。
export function clipByConvex(poly, convex) {
  let current = poly;
  for (let i = 0; i < convex.length; i++) {
    const [ax, ay] = convex[i];
    const [bx, by] = convex[(i + 1) % convex.length];
    // 逆时针边左侧为内部，化为 a*x + b*y <= c。
    current = clipHalfPlane(current, by - ay, -(bx - ax), (by - ay) * ax - (bx - ax) * ay);
    if (!current.length) break;
  }
  return current;
}

export function pointInPolygon(p, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    const intersect = ((yi > p[1]) !== (yj > p[1])) &&
      (p[0] < ((xj - xi) * (p[1] - yi)) / (yj - yi || 1e-300) + xi);
    if (intersect) inside = !inside;
  }
  return inside;
}

// 确定性分层网格中心点（无随机），用于通用回退与核对。
export function gridPoints(rect, resolution) {
  const n = Number.isSafeInteger(resolution) && resolution >= 2 ? resolution : 96;
  const points = [];
  for (let i = 0; i < n; i++) {
    const u0 = rect.min[0] + ((i + 0.5) / n) * (rect.max[0] - rect.min[0]);
    for (let j = 0; j < n; j++) {
      const u1 = rect.min[1] + ((j + 0.5) / n) * (rect.max[1] - rect.min[1]);
      points.push([u0, u1]);
    }
  }
  return points;
}

// 最小的顺序统计量，使至少 confidence 比例的样本不超过它。
export function orderStatistic(values, confidence) {
  const c = checkConfidence(confidence);
  if (!Array.isArray(values) || values.length === 0) throw new RangeError('empty sample set');
  if (!values.every(Number.isFinite)) throw new RangeError('nonfinite sample');
  const sorted = values.slice().sort((a, b) => a - b);
  const index = Math.min(sorted.length - 1, Math.ceil(c * sorted.length) - 1);
  return sorted[index];
}

// 可复现的 Mulberry32 随机数，用于可选的蒙特卡洛核对。
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function sampleRectangle(rect, count, seed = 20261210) {
  if (!Number.isSafeInteger(count) || count < 1) throw new RangeError('invalid sample count');
  const random = mulberry32(seed);
  return Array.from({ length: count }, () => [
    rect.min[0] + random() * (rect.max[0] - rect.min[0]),
    rect.min[1] + random() * (rect.max[1] - rect.min[1]),
  ]);
}
