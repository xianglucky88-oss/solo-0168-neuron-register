// 分站预测差分析主入口。
//
// 同一条探针的特征可以分散在多个站点：normalizeStationShares 把各站点持有的
// 特征切片按探针拼回完整的仿射轨迹描述，再交给 coverage 内核计算置信幅度。
// 报告只含聚合结论（幅度、覆盖率、候选组指标、切换决定），不含原始特征或逐条预测。

import {
  checkConfidence,
  finiteNumber,
  normalizeRectangle,
} from './geometry.js';
import { normalizeProbes, buildAllowedRegion } from './reading-region.js';
import { computeCoverage, ioCompatible } from './coverage.js';

const CAP_COMPARE_EPS = 1e-10;

function pick(obj, keys) {
  for (const key of keys) if (obj[key] !== undefined && obj[key] !== null) return obj[key];
  return undefined;
}

function normalizeStationMetadata(rawStations, width, probeIds) {
  if (rawStations === undefined || rawStations === null) {
    return [{ id: 'station-all', name: '集中站点', features: Array.from({ length: width }, (_, j) => j),
      probeCount: probeIds.length, slabCount: 2 * probeIds.length * width, hasShares: false }];
  }
  if (!Array.isArray(rawStations) || rawStations.length === 0) throw new RangeError('empty station list');
  const ids = new Set();
  const blocks = rawStations.map((station, i) => {
    if (!station || typeof station !== 'object') throw new RangeError('station must be an object');
    const id = String(station.id ?? station.stationId ?? station.siteId ?? `station-${i}`);
    if (ids.has(id)) throw new RangeError(`duplicate station id ${id}`);
    ids.add(id);
    let features = station.features ?? station.featureIds ?? station.indices ?? station.columns;
    if (features === undefined) features = [];
    if (!Array.isArray(features) || features.some(j => !Number.isSafeInteger(j) || j < 0 || j >= width)) {
      throw new RangeError(`station ${id} features must be indices within [0,${width})`);
    }
    if (new Set(features).size !== features.length) throw new RangeError(`station ${id} has repeated features`);
    const rows = station.rows ?? station.shares ?? station.data ?? station.records;
    return {
      id,
      name: station.name ?? station.title ?? id,
      features: features.slice(),
      probeCount: probeIds.length,
      slabCount: 2 * probeIds.length * features.length,
      hasShares: Array.isArray(rows) && rows.length > 0,
    };
  });
  return blocks;
}

// 把分站持有的特征切片拼装为完整探针描述（仅在未直接给出完整 probes 时使用）。
function assembleProbesFromStations(input, width, probeIds) {
  const stations = input.stations;
  if (!Array.isArray(stations) || stations.length === 0) throw new RangeError('station shares required');
  const drafts = new Map(probeIds.map(id => [id, {
    id,
    input: new Array(width).fill(0),
    sensitivity: Array.from({ length: width }, () => [0, 0]),
    reading: new Array(width).fill(0),
    tolerance: new Array(width).fill(0),
    filled: new Array(width).fill(false),
  }]));

  const resolveProbeId = (row, rowIndex) => {
    const pid = row.probeId ?? row.probe ?? row.id ?? (Number.isSafeInteger(row.index) ? probeIds[row.index] : undefined)
      ?? (Number.isSafeInteger(row.probeIndex) ? probeIds[row.probeIndex] : undefined);
    if (pid === undefined || !drafts.has(String(pid))) {
      throw new RangeError(`station row ${rowIndex} references unknown probe`);
    }
    return String(pid);
  };

  for (const station of stations) {
    const features = station.features ?? station.featureIds ?? station.indices;
    if (!Array.isArray(features) || !features.length) {
      throw new RangeError(`station ${station.id ?? ''} must declare its feature indices`);
    }
    const rows = station.rows ?? station.shares ?? station.data ?? station.records;
    if (!Array.isArray(rows)) throw new RangeError(`station ${station.id ?? ''} has no share rows`);
    rows.forEach((row, rowIndex) => {
      if (!row || typeof row !== 'object') throw new RangeError('station share row must be an object');
      const pid = resolveProbeId(row, rowIndex);
      const draft = drafts.get(pid);
      const values = row.values ?? row.features ?? row.input ?? row.measurements ?? row.reading;
      if (!Array.isArray(values) || values.length !== features.length) {
        throw new RangeError(`station ${station.id} row ${rowIndex} values length must match its features`);
      }
      const drift = row.sensitivity ?? row.drift ?? row.coefficients ?? row.loadings;
      const reading = row.reading ?? row.readings ?? row.confirmed;
      const tolerance = row.tolerance ?? row.tolerances ?? row.tol ?? 0;
      const tolArray = Array.isArray(tolerance) ? tolerance : new Array(features.length).fill(tolerance);
      if (tolArray.length !== features.length || tolArray.some(t => typeof t !== 'number' || !Number.isFinite(t) || t < 0)) {
        throw new RangeError(`station ${station.id} row ${rowIndex} invalid tolerance`);
      }
      features.forEach((featureIndex, k) => {
        if (draft.filled[featureIndex]) throw new RangeError(`feature ${featureIndex} shared by multiple stations`);
        draft.filled[featureIndex] = true;
        draft.input[featureIndex] = values[k];
        draft.reading[featureIndex] = Array.isArray(reading) ? (reading[k] ?? values[k]) : values[k];
        draft.tolerance[featureIndex] = tolArray[k];
        if (drift !== undefined && drift !== null) {
          if (Array.isArray(drift) && drift.length === features.length &&
            drift[k] !== undefined && Array.isArray(drift[k]) && drift[k].length === 2) {
            draft.sensitivity[featureIndex] = [drift[k][0], drift[k][1]];
          } else if (Array.isArray(drift) && drift.length === 2 && typeof drift[0] === 'number') {
            draft.sensitivity[featureIndex] = [drift[0], drift[1]];
          } else {
            throw new RangeError(`station ${station.id} row ${rowIndex} drift must align with features`);
          }
        }
      });
    });
  }

  for (const pid of probeIds) {
    const draft = drafts.get(pid);
    const missing = draft.filled.map((ok, j) => ok ? -1 : j).filter(j => j >= 0);
    if (missing.length) throw new RangeError(`probe ${pid} missing station features ${missing.join(',')}`);
  }
  return probeIds.map(pid => {
    const draft = drafts.get(pid);
    return {
      id: pid,
      input: draft.input.slice(),
      sensitivity: draft.sensitivity.map(r => r.slice()),
      reading: draft.reading.slice(),
      tolerance: draft.tolerance.slice(),
    };
  });
}

function resolveProbeIds(input, fullProbes) {
  if (Array.isArray(input.probeIds) && input.probeIds.length) return input.probeIds.map(String);
  if (fullProbes) return fullProbes.map((p, i) => String(p.id ?? `probe-${i}`));
  const ids = [];
  for (const station of input.stations ?? []) {
    const rows = station.rows ?? station.shares ?? station.data ?? station.records ?? [];
    rows.forEach((row, i) => {
      const pid = row.probeId ?? row.probe ?? row.id;
      if (pid !== undefined) ids.push(String(pid));
      else ids.push(`${station.id ?? 'station'}:row-${i}`);
    });
  }
  const unique = [...new Set(ids)];
  if (!unique.length) throw new RangeError('probe cohort required');
  return unique;
}

// 候选组（可路由队列）规范化。组不必覆盖全部探针：未入组探针在混合方案中走新模型。
export function normalizeGroups(rawGroups, probeIds) {
  if (rawGroups === undefined || rawGroups === null) {
    return [{ id: 'group-all', name: '整批', probeIds: probeIds.slice(), defaulted: true, order: 0 }];
  }
  const list = Array.isArray(rawGroups) ? rawGroups : [rawGroups];
  if (!list.length) throw new RangeError('empty candidate group list');
  const known = new Set(probeIds);
  const groupIds = new Set();
  const groups = list.map((raw, i) => {
    let id;
    let members;
    let name;
    if (Array.isArray(raw)) {
      id = `group-${i}`;
      members = raw;
      name = id;
    } else if (raw && typeof raw === 'object') {
      id = String(raw.id ?? raw.groupId ?? raw.key ?? `group-${i}`);
      name = raw.name ?? raw.title ?? id;
      members = pick(raw, ['probeIds', 'probes', 'members', 'ids', 'cohort']);
      if (members === undefined) members = [];
      if (!Array.isArray(members)) members = [members];
    } else {
      throw new RangeError('candidate group must be an object or id array');
    }
    if (groupIds.has(id)) throw new RangeError(`duplicate candidate group id ${id}`);
    groupIds.add(id);
    const probeIdsInGroup = members.map(m => String(m));
    for (const pid of probeIdsInGroup) {
      if (!known.has(pid)) throw new RangeError(`group ${id} references unknown probe ${pid}`);
    }
    return { id, name: String(name), probeIds: probeIdsInGroup, order: i };
  });
  return groups;
}

function meetsCap(amplitude, cap) {
  if (cap === null || cap === undefined) return null;
  return amplitude <= cap + CAP_COMPARE_EPS * Math.max(1, Math.abs(cap), Math.abs(amplitude));
}

// 由测量结果构造切换决定。供主分析与复核/看板复用。
export function decideSwitch(report, options = {}) {
  const cap = options.cap !== undefined ? options.cap : report.cap;
  const confidence = report.confidence;
  const basis = report.basis ?? report.feasible ?? false;
  const allAmplitude = report.amplitude ?? report.batch?.amplitude ?? null;
  const candidates = report.candidateGroups ?? report.candidates ?? [];
  if (!basis || allAmplitude === null || allAmplitude === undefined) {
    return {
      state: 'insufficient-basis', approved: false, deactivate: [], mode: 'old-only',
      confidence, cap: cap ?? null, amplitude: null, soloSufficient: [],
      reason: 'field readings do not jointly allow positive-probability perturbations under the original distribution',
    };
  }
  if (cap === null || cap === undefined) {
    return {
      state: 'measurement-only', approved: false, deactivate: [], mode: 'new-only-unconfirmed',
      confidence, cap: null, amplitude: allAmplitude, soloSufficient: [],
      reason: 'no upper bound supplied; report amplitude is informational and switch needs a reviewed cap',
    };
  }
  if (meetsCap(allAmplitude, cap)) {
    return {
      state: 'full-new', approved: true, deactivate: [], mode: 'new',
      confidence, cap, amplitude: allAmplitude, soloSufficient: [],
      reason: `confidence-${confidence} batch amplitude ${allAmplitude} is within cap ${cap}`,
    };
  }
  const sufficient = candidates
    .filter(c => c.sufficient === true || c.meetsCap === true || meetsCap(c.amplitude, cap))
    .slice()
    .sort((a, b) => (a.order ?? 0) - (b.order ?? 0));
  if (sufficient.length) {
    const chosen = sufficient[0];
    return {
      state: 'partial-switch', approved: true, deactivate: [chosen.groupId ?? chosen.id], mode: 'mixed',
      confidence, cap, amplitude: chosen.amplitude, chosenGroup: chosen.groupId ?? chosen.id,
      soloSufficient: sufficient.map(c => c.groupId ?? c.id),
      reason: `cap ${cap} exceeded by full batch; solo deactivation of group ${chosen.groupId ?? chosen.id} leaves amplitude ${chosen.amplitude} within cap`,
    };
  }
  return {
    state: 'no-qualifying-group', approved: false, deactivate: [], mode: 'old-only',
    confidence, cap, amplitude: allAmplitude, soloSufficient: [],
    reason: 'no candidate group reaches the cap when deactivated alone; keep the old model pending further review',
  };
}

// 主入口：分站预测差分析。
export function analyzeStationDifferences(input = {}) {
  if (!input || typeof input !== 'object') throw new RangeError('study input must be an object');
  const oldModel = pick(input, ['oldModel', 'old', 'baseline', 'previous', 'legacy']);
  const newModel = pick(input, ['newModel', 'new', 'candidate', 'next', 'replacement', 'challenger']);
  if (!oldModel || !newModel) throw new RangeError('both old and new models are required');
  const rectInput = pick(input, ['rectangle', 'rect', 'region', 'perturbation', 'domain']);
  if (rectInput === undefined) throw new RangeError('perturbation rectangle is required');
  const rect = normalizeRectangle(rectInput);
  const confidence = checkConfidence(input.confidence ?? input.level ?? input.conf ?? input.quantile);
  let cap = pick(input, ['cap', 'limit', 'upperBound', 'maxDifference', 'budget', 'amplitudeCap']);
  if (cap !== undefined) {
    cap = finiteNumber(cap, 'cap');
    if (cap < 0) throw new RangeError('cap must be nonnegative');
  } else cap = null;

  ioCompatible(oldModel, newModel);
  const width = oldModel.width;

  const rawProbes = Array.isArray(input.probes) ? input.probes : null;
  const fullProbes = rawProbes && rawProbes.length &&
    rawProbes.some(p => p && typeof p === 'object' &&
      (p.input !== undefined || p.features !== undefined || p.x !== undefined || p.value !== undefined));
  const probeIds = resolveProbeIds(input, fullProbes ? rawProbes : null);

  let probes;
  if (fullProbes) {
    probes = normalizeProbes(rawProbes, width);
    // 以规范化后的 id 为准（补齐缺省 id）。
    const canonicalIds = probes.map(p => p.id);
    if (canonicalIds.length === probeIds.length) {
      probeIds.splice(0, probeIds.length, ...canonicalIds);
    }
  } else {
    const assembled = assembleProbesFromStations(input, width, probeIds);
    probes = normalizeProbes(assembled, width);
  }

  const stationBlocks = normalizeStationMetadata(input.stations, width, probeIds);
  const groups = normalizeGroups(input.groups ?? input.candidateGroups ?? input.cohorts, probeIds);

  const region = buildAllowedRegion(rect, probes);

  const allIndices = probes.map((_, i) => i);
  const idToIndex = new Map(probes.map((p, i) => [p.id, i]));
  const scopes = [{ id: 'all', indices: allIndices }];
  for (const group of groups) {
    // 单独停用该组后，仍走新模型的是组外探针：残差幅度在补集上计算。
    const memberIndices = new Set(group.probeIds.map(id => idToIndex.get(id)).filter(i => i !== undefined));
    const residualIndices = allIndices.filter(i => !memberIndices.has(i));
    if (residualIndices.length) scopes.push({ id: `group:${group.id}`, indices: residualIndices });
    else scopes.push({ id: `group:${group.id}`, indices: [], emptyResidual: true });
  }

  const coverage = computeCoverage({
    rectangle: rect,
    probes,
    oldModel,
    newModel,
    confidence,
    scopes,
    allowedPolygon: region.polygon,
    gridResolution: input.gridResolution ?? 128,
    forceGrid: input.forceGrid === true,
  });
  const m = coverage.measurements;
  const all = m.all;

  const candidates = groups.map((group, order) => {
    const meas = m[`group:${group.id}`] ?? all;
    const sufficient = meetsCap(meas.amplitude, cap);
    return {
      groupId: group.id,
      id: group.id,
      name: group.name,
      order,
      probeIds: group.probeIds.slice(),
      size: group.probeIds.length,
      amplitude: meas.amplitude,
      coverage: meas.coverage,
      worstCase: meas.worstCase,
      method: meas.method,
      meetsCap: sufficient,
      sufficient,
    };
  });

  const basis = region.feasible;
  const report = {
    format: 'station-difference-report/v1',
    kind: 'station-difference-report',
    confidence,
    cap,
    rectangle: { min: rect.min.slice(), max: rect.max.slice(), area: rect.area },
    basis,
    feasible: region.feasible,
    feasibleProbability: region.probability,
    allowedRegion: {
      vertices: region.polygon.map(p => p.slice()),
      area: region.area,
      constraintCount: region.constraints,
    },
    amplitude: basis ? all.amplitude : null,
    coverage: all.coverage,
    worstCase: coverage.worstCase ?? all.worstCase,
    method: all.method,
    cellCount: coverage.cells ?? null,
    conditionedAmplitude: m.allowed ? m.allowed.amplitude : null,
    conditionedCoverage: m.allowed ? m.allowed.coverage : null,
    stations: stationBlocks,
    groups: groups.map(g => ({ id: g.id, name: g.name, probeIds: g.probeIds.slice(), size: g.probeIds.length })),
    candidateGroups: candidates,
    candidates,
    deactivationCandidates: candidates,
    soloDeactivations: candidates.filter(c => c.sufficient === true).map(c => c.groupId),
    groupAmplitudes: Object.fromEntries(candidates.map(c => [c.groupId, c.amplitude])),
  };

  report.decision = decideSwitch(report);
  report.soloSufficient = report.decision.soloSufficient;
  return Object.freeze(report);
}

// 分站视角的报告束：每个站点一份脱敏片段 + 合并报告。
export function buildStationBundle(input = {}) {
  const report = analyzeStationDifferences(input);
  const stationReports = report.stations.map(station => Object.freeze({
    stationId: station.id,
    name: station.name,
    features: station.features.slice(),
    featureCount: station.features.length,
    probeCount: station.probeCount,
    toleranceSlabs: station.slabCount,
    ownsShares: station.hasShares,
    mergedAmplitude: report.amplitude,
    basis: report.basis,
    decisionState: report.decision.state,
    deactivate: report.decision.deactivate.slice(),
  }));
  return Object.freeze({ report, stationReports: Object.freeze(stationReports) });
}

export const stationDifferenceReport = analyzeStationDifferences;
export const analyzeStations = analyzeStationDifferences;
export const stationAnalysis = analyzeStationDifferences;
export const stationGapReport = analyzeStationDifferences;
export const stationGap = analyzeStationDifferences;
export const stationProbeGap = analyzeStationDifferences;
export const stationDifferenceAnalysis = analyzeStationDifferences;
export { assembleProbesFromStations };
