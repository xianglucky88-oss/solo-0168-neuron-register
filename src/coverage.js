// 整批预测差的置信幅度。
//
// 输入特征随同一个二维扰动 u 在矩形 R 内仿射变化；仿射/ReLU 网络的输出是 u 的
// 连续分段仿射函数。这里递归收集所有 ReLU 折点直线，把 R 切成固定激活模式的凸胞，
// 胞内每条“新-旧输出差”都是仿射式，整批差距 D(u)=max|Δ| 为若干仿射绝对值之 max。
// 于是“置信水平 c 下覆盖整批所需的最小幅度”等价于求面积分布的 c 分位：
// 用多边形裁剪精确计算 {D <= eps} 的面积，再对 eps 二分反解。
// 对含 tanh 等非分段线性激活或胞数过大的情形，退化为确定性分层网格分位。

import { forward } from './forward.js';
import {
  normalizeRectangle,
  polygonArea,
  polygonCentroid,
  clipHalfPlane,
  clipByConvex,
  cleanPolygon,
  gridPoints,
  orderStatistic,
  checkConfidence,
  GEOM_EPS,
} from './geometry.js';

export function ioCompatible(oldModel, newModel) {
  if (!oldModel || !newModel || !Array.isArray(oldModel.layers) || !Array.isArray(newModel.layers)) {
    throw new RangeError('models must be compiled networks');
  }
  if (oldModel.width !== newModel.width) {
    throw new RangeError('models have incompatible input width');
  }
  const oldOut = oldModel.layers[oldModel.layers.length - 1].bias.length;
  const newOut = newModel.layers[newModel.layers.length - 1].bias.length;
  if (oldOut !== newOut) throw new RangeError('models have incompatible output width');
  return { outputCount: oldOut };
}

function piecewiseLinear(model) {
  return model.layers.every(layer => layer.activation === 'identity' || layer.activation === 'relu');
}

// 探针在扰动 u 下的完整特征向量。
export function probeInputAt(probe, u) {
  return probe.base.map((base, j) => base + probe.B[j][0] * u[0] + probe.B[j][1] * u[1]);
}

// 同一扰动下，指定探针集合中所有输出坐标的最大绝对差。
export function batchGapAt(u, probes, oldModel, newModel, indices = null) {
  const chosen = indices ? indices.map(i => probes[i]) : probes;
  let worst = 0;
  for (const probe of chosen) {
    const input = probeInputAt(probe, u);
    const oldOut = forward(oldModel, input);
    const newOut = forward(newModel, input);
    for (let o = 0; o < oldOut.length; o++) {
      const gap = Math.abs(newOut[o] - oldOut[o]);
      if (gap > worst) worst = gap;
    }
  }
  return worst;
}

// 在胞心 q 处确定 ReLU 分支，返回经过前 layerCount 层后的仿射表示 c + G·u。
function affineThrough(probe, model, q, layerCount) {
  let c = probe.base.slice();
  let g = probe.B.map(row => [row[0], row[1]]);
  for (let l = 0; l < layerCount; l++) {
    const layer = model.layers[l];
    const zc = layer.bias.map((b, k) => b + layer.weights[k].reduce((sum, w, i) => sum + w * c[i], 0));
    const zg = layer.weights.map(row => [
      row.reduce((sum, w, i) => sum + w * g[i][0], 0),
      row.reduce((sum, w, i) => sum + w * g[i][1], 0),
    ]);
    if (layer.activation === 'relu') {
      c = zc.map((z, k) => (z + zg[k][0] * q[0] + zg[k][1] * q[1] > 0 ? z : 0));
      g = zg.map((row, k) => (zc[k] + row[0] * q[0] + row[1] * q[1] > 0 ? row : [0, 0]));
    } else {
      c = zc;
      g = zg;
    }
  }
  return { c, g };
}

// 用一组直线（c + a*x + b*y = 0）把一个凸多边形细分为符号固定的子胞。
function splitCellByLines(poly, lines) {
  let parts = [poly];
  for (const line of lines) {
    const { a, b, c } = line;
    if (Math.abs(a) < GEOM_EPS && Math.abs(b) < GEOM_EPS) continue;
    const next = [];
    for (const part of parts) {
      const negative = clipHalfPlane(part, a, b, -c);          // f <= 0
      const positive = clipHalfPlane(part, -a, -b, c);        // f >= 0
      if (negative.length) next.push(negative);
      if (positive.length) next.push(positive);
    }
    parts = next;
    if (!parts.length) return [];
  }
  return parts;
}

const MAX_CELLS = 4000;

// 构造覆盖整个矩形的分段线性胞分解。
function buildCells(rect, probes, oldModel, newModel) {
  let cells = [rect.polygon.map(p => p.slice())];
  const entities = probes.flatMap((probe, p) => [
    { probe, p, model: oldModel },
    { probe, p, model: newModel },
  ]);
  for (const entity of entities) {
    const { probe, model } = entity;
    for (let l = 0; l < model.layers.length; l++) {
      const layer = model.layers[l];
      if (layer.activation !== 'relu') continue;
      const refined = [];
      for (const cell of cells) {
        const q = polygonCentroid(cell);
        const prefix = affineThrough(probe, model, q, l);
        const lines = layer.weights.map((row, k) => ({
          a: row.reduce((sum, w, i) => sum + w * prefix.g[i][0], 0),
          b: row.reduce((sum, w, i) => sum + w * prefix.g[i][1], 0),
          c: layer.bias[k] + row.reduce((sum, w, i) => sum + w * prefix.c[i], 0),
        }));
        const pieces = splitCellByLines(cell, lines);
        refined.push(...pieces);
        if (refined.length > MAX_CELLS) return null;
      }
      cells = refined;
      if (cells.length > MAX_CELLS) return null;
    }
  }
  return cells.map(cell => cleanPolygon(cell) || cell);
}

// 每个胞内，每条探针-输出的新旧差都是仿射式 d0 + d1*u0 + d2*u1。
function buildCellForms(cells, probes, oldModel, newModel) {
  return cells.map((cell) => {
    const q = polygonCentroid(cell);
    const forms = [];
    probes.forEach((probe, p) => {
      const oldAff = affineThrough(probe, oldModel, q, oldModel.layers.length);
      const newAff = affineThrough(probe, newModel, q, newModel.layers.length);
      for (let o = 0; o < newAff.c.length; o++) {
        forms.push({
          p, o,
          d0: newAff.c[o] - oldAff.c[o],
          d1: newAff.g[o][0] - oldAff.g[o][0],
          d2: newAff.g[o][1] - oldAff.g[o][1],
        });
      }
    });
    return forms;
  });
}

// {D <= eps} 在给定探针范围内、可选附加凸域内的面积。
function areaBelow(cells, formsByCell, scopeSet, eps, domainClip) {
  let area = 0;
  for (let ci = 0; ci < cells.length; ci++) {
    let poly = cells[ci];
    if (domainClip) poly = clipByConvex(poly, domainClip);
    if (!poly.length) continue;
    for (const form of formsByCell[ci]) {
      if (!scopeSet.has(form.p)) continue;
      // d0 + d1 u0 + d2 u1 <= eps
      poly = clipHalfPlane(poly, form.d1, form.d2, eps - form.d0);
      if (!poly.length) break;
      // -(d0 + d1 u0 + d2 u1) <= eps
      poly = clipHalfPlane(poly, -form.d1, -form.d2, eps + form.d0);
      if (!poly.length) break;
    }
    area += polygonArea(poly);
  }
  return area;
}

function quantileByArea(cells, formsByCell, scopeSet, confidence, totalArea, upperBound, domainClip) {
  if (scopeSet.size === 0) return { amplitude: 0, coverage: 1 };
  if (!(upperBound > 0)) return { amplitude: 0, coverage: 1 };
  // 置信水平 1 即全域最坏幅度：分段线性 D 的最大值必在胞顶点取得。
  if (confidence >= 1) return { amplitude: upperBound, coverage: 1 };
  const target = confidence * totalArea;
  let low = 0;
  let high = upperBound;
  for (let iter = 0; iter < 64; iter++) {
    const mid = (low + high) / 2;
    if (areaBelow(cells, formsByCell, scopeSet, mid, domainClip) >= target) high = mid;
    else low = mid;
  }
  const coverage = Math.min(1, areaBelow(cells, formsByCell, scopeSet, high, domainClip) / totalArea);
  return { amplitude: high, coverage };
}

function uniqueVertices(cells) {
  const map = new Map();
  for (const cell of cells) {
    for (const [x, y] of cell) {
      const key = `${Math.round(x * 1e9)},${Math.round(y * 1e9)}`;
      if (!map.has(key)) map.set(key, [x, y]);
    }
  }
  return [...map.values()];
}

function gridMeasurement(rect, probes, oldModel, newModel, confidence, scopes, resolution) {
  const points = gridPoints(rect, resolution ?? 96);
  const gaps = scopes.map(() => []);
  for (const u of points) {
    scopes.forEach((scope, si) => {
      gaps[si].push(batchGapAt(u, probes, oldModel, newModel, scope.indices));
    });
  }
  const result = {};
  scopes.forEach((scope, si) => {
    result[scope.id] = {
      amplitude: orderStatistic(gaps[si], confidence),
      coverage: confidence,
      worstCase: Math.max(...gaps[si]),
      method: 'deterministic-grid',
      samples: points.length,
    };
  });
  return { method: 'deterministic-grid', measurements: result };
}

// 主入口：对一组作用域（每个作用域是探针下标集合）求置信幅度。
// allowedPolygon 给定时，额外计算读数允许区域 F 内的条件分位（键 allowed）。
export function computeCoverage(options) {
  const {
    rectangle, probes, oldModel, newModel, confidence = 0.95,
    scopes = [{ id: 'all', indices: probes.map((_, i) => i) }],
    allowedPolygon = null,
    gridResolution = 128,
    forceGrid = false,
  } = options;
  const rect = normalizeRectangle(rectangle);
  const c = checkConfidence(confidence);
  ioCompatible(oldModel, newModel);
  if (!Array.isArray(probes) || probes.length === 0) throw new RangeError('empty probe cohort');
  if (!Array.isArray(scopes) || scopes.length === 0) throw new RangeError('empty scope set');
  for (const scope of scopes) {
    if (!scope || !Array.isArray(scope.indices) ||
      scope.indices.some(i => !Number.isSafeInteger(i) || i < 0 || i >= probes.length)) {
      throw new RangeError(`invalid scope ${scope?.id ?? ''}`);
    }
  }

  const linear = piecewiseLinear(oldModel) && piecewiseLinear(newModel);
  const cells = forceGrid || !linear ? null : buildCells(rect, probes, oldModel, newModel);

  if (!cells) {
    const grid = gridMeasurement(rect, probes, oldModel, newModel, c, scopes, gridResolution);
    if (allowedPolygon) {
      // 网格路径下条件分位用拒绝采样式的网格过滤代价高；以同一网格在 F 内的点重算。
      const inside = gridPoints(rect, gridResolution).filter(u =>
        allowedPolygon.some((p, i) => {
          const [ax, ay] = allowedPolygon[i];
          const [bx, by] = allowedPolygon[(i + 1) % allowedPolygon.length];
          return (by - ay) * (u[0] - ax) - (bx - ax) * (u[1] - ay) >= -1e-9;
        }));
      if (inside.length >= 2) {
        const values = inside.map(u => batchGapAt(u, probes, oldModel, newModel));
        grid.measurements.allowed = {
          amplitude: orderStatistic(values, c), coverage: c, worstCase: Math.max(...values),
          method: 'deterministic-grid-allowed', samples: inside.length,
        };
      }
    }
    return grid;
  }

  const formsByCell = buildCellForms(cells, probes, oldModel, newModel);
  const vertices = uniqueVertices(cells);
  const allIndices = probes.map((_, i) => i);
  const worstAtVertex = vertices.map(u => batchGapAt(u, probes, oldModel, newModel, allIndices));
  const globalWorst = Math.max(0, ...worstAtVertex);

  const measurements = {};
  for (const scope of scopes) {
    const set = new Set(scope.indices);
    const scopeWorst = scope.indices.length === probes.length
      ? globalWorst
      : Math.max(0, ...vertices.map(u => batchGapAt(u, probes, oldModel, newModel, scope.indices)));
    const q = quantileByArea(cells, formsByCell, set, c, rect.area, scopeWorst || globalWorst, null);
    measurements[scope.id] = { ...q, worstCase: scopeWorst, method: 'exact-polygon' };
  }

  if (allowedPolygon && allowedPolygon.length >= 3 && polygonArea(allowedPolygon) > 0) {
    const areaF = polygonArea(allowedPolygon);
    const qf = quantileByArea(cells, formsByCell, new Set(allIndices), c, areaF, globalWorst, allowedPolygon);
    measurements.allowed = { ...qf, worstCase: globalWorst, method: 'exact-polygon-conditional' };
  }

  return { method: 'exact-polygon', cells: cells.length, vertices: vertices.length, worstCase: globalWorst, measurements };
}

// 单作用域便捷入口：整批探针在置信水平下的最小覆盖幅度。
export function coverageAmplitude(options) {
  const result = computeCoverage({ ...options, scopes: [{ id: 'all', indices: options.probes.map((_, i) => i) }] });
  return result.measurements.all.amplitude;
}
