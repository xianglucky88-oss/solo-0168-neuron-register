import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as n from '../src/index.js';

const { network } = n;

function fixture() {
  const oldModel = network(2, [{ weights: [[1, 1]], bias: [0] }]);
  const newModel = network(2, [
    { weights: [[1, 0], [0, 1]], bias: [0, 0], activation: 'relu' },
    { weights: [[1, 1]], bias: [0] },
  ]);
  const rectangle = [[-1, -1], [1, 1]];
  const probes = [
    { id: 'pA', input: [0, 0], sensitivity: [[1, 0], [0, 1]], reading: [0, 0], tolerance: [2, 2] },
    { id: 'pB', input: [0, 0], sensitivity: [[0.1, 0], [0, 0.1]], reading: [0, 0], tolerance: [2, 2] },
  ];
  const groups = [
    { id: 'gA', probeIds: ['pA'] },
    { id: 'gB', probeIds: ['pB'] },
  ];
  return { oldModel, newModel, rectangle, probes, groups };
}

const Q95 = 2 - Math.sqrt(0.4);

test('confidence amplitude is the exact batch quantile over the uniform rectangle', () => {
  const f = fixture();
  const report = n.analyzeStationDifferences({ ...f, confidence: 0.95, cap: 0.5 });
  assert.equal(report.method, 'exact-polygon');
  assert.ok(Math.abs(report.amplitude - Q95) < 1e-8);
  assert.ok(report.coverage >= 0.95 - 1e-9);
  assert.ok(Math.abs(report.worstCase - 2) < 1e-9);
  assert.equal(report.basis, true);
  assert.ok(Math.abs(report.feasibleProbability - 1) < 1e-12);
});

test('solo deactivation candidates are computed on group complements', () => {
  const f = fixture();
  const report = n.analyzeStationDifferences({ ...f, confidence: 0.95, cap: 0.5 });
  const gA = report.candidateGroups.find(c => c.groupId === 'gA');
  const gB = report.candidateGroups.find(c => c.groupId === 'gB');
  assert.ok(Math.abs(gA.amplitude - 0.1 * Q95) < 1e-8);
  assert.equal(gA.sufficient, true);
  assert.equal(gB.sufficient, false);
  assert.deepEqual(report.soloSufficient, ['gA']);
  assert.equal(report.decision.state, 'partial-switch');
  assert.deepEqual(report.decision.deactivate, ['gA']);
  assert.equal(report.decision.approved, true);
});

test('full compliance and no-qualifying-group regimes', () => {
  const f = fixture();
  const full = n.analyzeStationDifferences({ ...f, confidence: 0.95, cap: 5 });
  assert.equal(full.decision.state, 'full-new');
  assert.deepEqual(full.decision.deactivate, []);

  const none = n.analyzeStationDifferences({ ...f, confidence: 0.95, cap: 0.05 });
  assert.equal(none.decision.state, 'no-qualifying-group');
  assert.equal(none.decision.approved, false);
  assert.deepEqual(none.soloSufficient, []);

  const worst = n.analyzeStationDifferences({ ...f, confidence: 1, cap: 0.5 });
  assert.ok(Math.abs(worst.amplitude - 2) < 1e-9);
});

test('zero-probability reading intersection withholds the conclusion and go-live basis', () => {
  const f = fixture();
  const report = n.analyzeStationDifferences({
    ...f, confidence: 0.95, cap: 0.5,
    probes: [f.probes[0], { ...f.probes[1], reading: [10, 10], tolerance: [0.1, 0.1] }],
  });
  assert.equal(report.basis, false);
  assert.equal(report.feasible, false);
  assert.equal(report.feasibleProbability, 0);
  assert.equal(report.amplitude, null);
  assert.equal(report.decision.state, 'insufficient-basis');
  assert.equal(report.decision.approved, false);
});

test('fragmented station shares reconcile with central assembled review', () => {
  const f = fixture();
  const holder = n.createHoldingEnd({ ...f, confidence: 0.95, cap: 0.5 });
  assert.equal(holder.rawProbes.length, 2);
  assert.equal(holder.probePredictions.length, 2);
  assert.deepEqual(holder.probePredictions[0].old, [0]);
  assert.deepEqual(holder.probePredictions[0].new, [0]);

  const partition = [{ id: 'site-0', features: [0] }, { id: 'site-1', features: [1] }];
  const stationReport = n.analyzeStationDifferences(holder.fragmentedStudy(partition));
  const central = n.centralReview({ ...f, confidence: 0.95, cap: 0.5 }, stationReport);
  assert.equal(central.consistent, true, JSON.stringify(central.reconciliation.mismatches));
  assert.equal(n.reportsConsistent(stationReport, central.report), true);

  const bundle = n.buildStationBundle(holder.fragmentedStudy(partition));
  assert.deepEqual(bundle.stationReports.map(s => s.stationId), ['site-0', 'site-1']);
});

test('switch board routes deactivated groups to old and the rest to new', () => {
  const f = fixture();
  const report = n.analyzeStationDifferences({ ...f, confidence: 0.95, cap: 0.5 });
  const board = n.createSwitchBoard({ oldModel: f.oldModel, newModel: f.newModel, groups: f.groups });
  assert.equal(board.getStatus(), 'old-only');
  assert.equal(board.route('pA'), 'old');
  assert.throws(() => board.approve(), RangeError);

  board.confirm(report);
  assert.equal(board.getStatus(), 'live');
  assert.equal(board.route('pA'), 'old');
  assert.equal(board.route('pB'), 'new');
  assert.deepEqual(board.predict({ probeId: 'pA', input: [-0.5, -0.5] }).output, [-1]);
  assert.deepEqual(board.predict({ probeId: 'pB', input: [0.5, -0.5] }).output, [0.5]);
});

test('invalid new report revokes the live plan and restores old-only routing', () => {
  const f = fixture();
  const report = n.analyzeStationDifferences({ ...f, confidence: 0.95, cap: 0.5 });
  const board = n.createSwitchBoard({ oldModel: f.oldModel, newModel: f.newModel, groups: f.groups });
  board.confirm(report);

  const invalid = n.analyzeStationDifferences({
    ...f, confidence: 0.95, cap: 0.5,
    probes: [f.probes[0], { ...f.probes[1], reading: [10, 10], tolerance: [0.1, 0.1] }],
  });
  const result = board.receiveReport(invalid);
  assert.equal(result.revoked, true);
  assert.equal(board.getStatus(), 'old-only');
  assert.equal(board.getActivePlan(), null);
  assert.deepEqual(board.predict({ probeId: 'pB', input: [0.5, -0.5] }).output, [0]);
  assert.ok(board.getHistory().some(e => e.type === 'revoked'));

  // re-switch requires a fresh review + confirmation
  board.review(report);
  assert.equal(board.getStatus(), 'old-only');
  board.approve();
  assert.equal(board.getStatus(), 'live');
  assert.deepEqual(board.predict({ probeId: 'pB', input: [0.5, -0.5] }).output, [0.5]);
});

test('valid new report that keeps the basis does not silently change the plan', () => {
  const f = fixture();
  const report = n.analyzeStationDifferences({ ...f, confidence: 0.95, cap: 0.5 });
  const board = n.createSwitchBoard({ oldModel: f.oldModel, newModel: f.newModel, groups: f.groups });
  board.confirm(report);
  const result = board.receiveReport(report);
  assert.equal(result.revoked, false);
  assert.equal(board.getStatus(), 'live');
  assert.deepEqual(board.getActivePlan().deactivate, ['gA']);
});

test('input validation follows project RangeError conventions', () => {
  const f = fixture();
  assert.throws(() => n.analyzeStationDifferences({ ...f, confidence: 1.5 }), RangeError);
  assert.throws(() => n.analyzeStationDifferences({ ...f, probes: [] }), RangeError);
  assert.throws(() => n.analyzeStationDifferences({ ...f, rectangle: [[0, 0], [0, 1]] }), RangeError);
  const otherWidth = n.network(1, [{ weights: [[1]], bias: [0] }]);
  assert.throws(() => n.analyzeStationDifferences({ ...f, oldModel: otherWidth }), RangeError);
  assert.throws(() => n.analyzeStationDifferences({ ...f, cap: -1 }), RangeError);
});

test('deterministic seeded sampling and grid quantile utilities agree approximately', () => {
  const f = fixture();
  const norm = n.normalizeProbes(f.probes, 2);
  const rect = n.normalizeRectangle(f.rectangle);
  const grid = n.gridPoints(rect, 96);
  const values = grid.map(u => n.batchGapAt(u, norm, f.oldModel, f.newModel));
  const q = n.orderStatistic(values, 0.95);
  assert.ok(Math.abs(q - Q95) < 0.05);
  assert.deepEqual(n.sampleRectangle(rect, 50, 7), n.sampleRectangle(rect, 50, 7));
});
