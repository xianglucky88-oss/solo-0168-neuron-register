// 持有端：原始特征与逐条探针预测只留在这里，不进入分站/集中报告。
// 持有端可以把完整特征按站点切片发出（分站协同输入），也可以直接产出脱敏差异报告
// 并创建遵守复核决定的切换看板。

import { forward } from './forward.js';
import { analyzeStationDifferences, buildStationBundle } from './station-analysis.js';
import { createSwitchBoard } from './switch-board.js';

function cloneProbe(probe, index) {
  const copy = { ...probe };
  for (const key of ['input', 'features', 'x', 'value', 'reading', 'readings', 'tolerance', 'tolerances']) {
    if (Array.isArray(copy[key])) copy[key] = copy[key].slice();
  }
  if (Array.isArray(copy.sensitivity)) copy.sensitivity = copy.sensitivity.map(row => Array.isArray(row) ? row.slice() : row);
  if (Array.isArray(copy.drift)) copy.drift = copy.drift.map(row => Array.isArray(row) ? row.slice() : row);
  if (copy.id === undefined || copy.id === null) copy.id = `probe-${index}`;
  return Object.freeze(copy);
}

export class HoldingEnd {
  constructor(options = {}) {
    const { oldModel, newModel, probes, ...study } = options;
    if (!oldModel || !newModel) throw new RangeError('holding end requires both models');
    if (!Array.isArray(probes) || probes.length === 0) throw new RangeError('holding end requires a probe cohort');
    this.oldModel = oldModel;
    this.newModel = newModel;
    this.study = study;
    // 原始特征留在持有端。
    this.rawProbes = Object.freeze(probes.map(cloneProbe));
    // 逐条探针预测（两套模型在完整给定输入上的输出）留在持有端。
    this.probePredictions = Object.freeze(this.rawProbes.map((probe) => {
      const input = probe.input ?? probe.features ?? probe.x ?? probe.value ?? probe.reading;
      if (!Array.isArray(input)) throw new RangeError(`probe ${probe.id} has no complete input for held predictions`);
      return Object.freeze({
        probeId: probe.id,
        old: Object.freeze(forward(oldModel, input.slice())),
        new: Object.freeze(forward(newModel, input.slice())),
      });
    }));
  }

  getRawFeatures() {
    return this.rawProbes;
  }

  getProbePredictions() {
    return this.probePredictions;
  }

  // 按特征分区把完整探针切成站点份额形式（同一探针的特征可分在不同站点）。
  stationShares(partition) {
    if (!Array.isArray(partition) || partition.length === 0) throw new RangeError('station partition required');
    const assigned = new Set();
    const stations = partition.map((site, stationIndex) => {
      const id = String(site.id ?? site.stationId ?? `station-${stationIndex}`);
      const features = site.features ?? site.featureIds ?? site.indices;
      if (!Array.isArray(features) || !features.length) throw new RangeError(`station ${id} needs features`);
      for (const j of features) {
        if (assigned.has(j)) throw new RangeError(`feature ${j} assigned to multiple stations`);
        assigned.add(j);
      }
      const rows = this.rawProbes.map(probe => ({
        probeId: probe.id,
        values: features.map(j => (probe.input ?? probe.features ?? probe.x ?? probe.value)[j]),
        sensitivity: features.map(j => (probe.sensitivity ?? probe.drift ?? [[0, 0]])[j] ?? [0, 0]),
        reading: features.map(j => (probe.reading ?? probe.input ?? probe.features)[j]),
        tolerance: features.map(j => {
          const tol = probe.tolerance ?? probe.tolerances ?? 0;
          return Array.isArray(tol) ? (tol[j] ?? 0) : tol;
        }),
      }));
      return { id, name: site.name ?? id, features: features.slice(), rows };
    });
    return Object.freeze(stations);
  }

  // 产出与分站输入等价的研究描述（供集中复核重算）。
  fragmentedStudy(partition, overrides = {}) {
    return {
      oldModel: this.oldModel,
      newModel: this.newModel,
      probes: this.rawProbes.map(p => ({ id: p.id })),
      stations: this.stationShares(partition),
      ...this.study,
      ...overrides,
      oldModel: this.oldModel,
      newModel: this.newModel,
    };
  }

  analyze(overrides = {}) {
    return analyzeStationDifferences({
      oldModel: this.oldModel,
      newModel: this.newModel,
      probes: this.rawProbes,
      ...this.study,
      ...overrides,
      oldModel: this.oldModel,
      newModel: this.newModel,
    });
  }

  bundle(overrides = {}) {
    return buildStationBundle({
      oldModel: this.oldModel,
      newModel: this.newModel,
      probes: this.rawProbes,
      ...this.study,
      ...overrides,
      oldModel: this.oldModel,
      newModel: this.newModel,
    });
  }

  createBoard(overrides = {}) {
    return createSwitchBoard({
      oldModel: this.oldModel,
      newModel: this.newModel,
      groups: overrides.groups ?? this.study.groups,
    });
  }

  // 在线预测便捷入口：请求未显式带输入时，使用持有端留存的现场确认读数
  // （两套模型共用的带容差读数的中心值），路由完全由看板的复核决定控制。
  predict(board, request = {}) {
    const probe = request.probeId === undefined || request.probeId === null
      ? null
      : this.rawProbes.find(p => String(p.id) === String(request.probeId)) ?? null;
    const input = request.input ?? probe?.reading ?? probe?.readings ?? probe?.input ?? probe?.features;
    if (!Array.isArray(input)) throw new RangeError('prediction input or a held confirmed reading is required');
    return board.predict({ ...request, input });
  }
}

export function createHoldingEnd(options) {
  return new HoldingEnd(options);
}
