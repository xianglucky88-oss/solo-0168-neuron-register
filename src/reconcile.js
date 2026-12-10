// 集中复核：把分站协同得出的差异报告与集中端重算结果逐项核对。
// 比较只针对决定相关的规范字段（置信幅度、可行性门、候选组指标与切换决定），
// 不要求、也不暴露原始特征或逐条探针预测。

import { analyzeStationDifferences } from './station-analysis.js';

const DECISION_FIELDS = ['state', 'approved', 'mode', 'deactivate', 'soloSufficient', 'chosenGroup'];

function approxEqual(a, b, tol = 1e-9) {
  if (a === b) return true;
  if (typeof a === 'number' && typeof b === 'number' && Number.isFinite(a) && Number.isFinite(b)) {
    const scale = Math.max(1, Math.abs(a), Math.abs(b));
    return Math.abs(a - b) <= tol * scale;
  }
  if (Array.isArray(a) && Array.isArray(b)) {
    return a.length === b.length && a.every((x, i) => approxEqual(x, b[i], tol));
  }
  if (a && b && typeof a === 'object' && typeof b === 'object') {
    const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
    return [...keys].every(k => approxEqual(a[k], b[k], tol));
  }
  return false;
}

function canonicalDecision(report) {
  const d = report?.decision ?? {};
  const out = {};
  for (const field of DECISION_FIELDS) out[field] = d[field] ?? null;
  return out;
}

// 比较两份报告（例如分站束报告与集中复核报告），返回一致性结论与差异清单。
export function reconcileReports(stationReport, centralReport) {
  const mismatches = [];
  const compare = (path, actual, expected) => {
    if (!approxEqual(actual, expected)) mismatches.push({ path, station: actual ?? null, central: expected ?? null });
  };

  if (!stationReport || !centralReport) {
    return { consistent: false, mismatches: [{ path: 'report', station: !!stationReport, central: !!centralReport }] };
  }

  compare('confidence', stationReport.confidence, centralReport.confidence);
  compare('cap', stationReport.cap ?? null, centralReport.cap ?? null);
  compare('basis', !!stationReport.basis, !!centralReport.basis);
  compare('feasibleProbability', stationReport.feasibleProbability, centralReport.feasibleProbability);
  compare('amplitude', stationReport.amplitude, centralReport.amplitude);
  compare('coverage', stationReport.coverage, centralReport.coverage);
  compare('conditionedAmplitude', stationReport.conditionedAmplitude, centralReport.conditionedAmplitude);
  compare('soloDeactivations', stationReport.soloDeactivations ?? [], centralReport.soloDeactivations ?? []);
  compare('decision', canonicalDecision(stationReport), canonicalDecision(centralReport));

  const stationGroups = new Map((stationReport.candidateGroups ?? []).map(c => [c.groupId, c]));
  const centralGroups = new Map((centralReport.candidateGroups ?? []).map(c => [c.groupId, c]));
  for (const [id, central] of centralGroups) {
    const station = stationGroups.get(id);
    if (!station) {
      mismatches.push({ path: `candidateGroups.${id}`, station: null, central: { amplitude: central.amplitude } });
      continue;
    }
    compare(`candidateGroups.${id}.amplitude`, station.amplitude, central.amplitude);
    compare(`candidateGroups.${id}.sufficient`, !!station.sufficient, !!central.sufficient);
  }
  for (const id of stationGroups.keys()) {
    if (!centralGroups.has(id)) mismatches.push({ path: `candidateGroups.${id}`, station: 'present', central: null });
  }

  return { consistent: mismatches.length === 0, mismatches, comparedFields: 10 + centralGroups.size * 2 };
}

// 集中复核：用完整研究描述重算报告；若同时给了分站报告则核对一致性。
export function centralReview(input, stationReport = null) {
  const report = analyzeStationDifferences(input);
  const reconciliation = stationReport
    ? reconcileReports(stationReport, report)
    : { consistent: true, mismatches: [], comparedFields: 0, note: 'central recomputation only' };
  return Object.freeze({
    report,
    decision: report.decision,
    reconciliation,
    consistent: reconciliation.consistent,
    reviewedAt: null,
  });
}

export const reviewCentral = centralReview;

// 便捷布尔判断：两份报告的决定相关结论是否一致。
export function reportsConsistent(stationReport, centralReport) {
  return reconcileReports(stationReport, centralReport).consistent;
}
