// 上线切换看板：让在线预测遵守复核后的切换决定。
//
// 状态机：
//   old-only ── review(report) + approve/confirm ──▶ live（按决定路由）
//   live ── receiveReport(新回报失去达标依据) ──▶ old-only（全部请求恢复旧模型）
//   old-only ── 再次复核确认 ──▶ live
// 停用组（deactivate 中的候选组）的请求沿用旧模型；其余走新模型。
// 新回报不会自动改写已批准方案；任何后续切换都必须重新复核确认。

import { forward } from './forward.js';

const COMPARE_EPS = 1e-10;

function withinCap(amplitude, cap) {
  if (amplitude === null || amplitude === undefined || cap === null || cap === undefined) return false;
  return amplitude <= cap + COMPARE_EPS * Math.max(1, Math.abs(cap), Math.abs(amplitude));
}

function buildMembership(groups) {
  const membership = new Map();
  for (const group of groups ?? []) {
    const id = group.id ?? group.groupId;
    const members = group.probeIds ?? group.probes ?? group.members ?? [];
    for (const pid of members) membership.set(String(pid), String(id));
  }
  return membership;
}

// 纯路由：返回 'old' 或 'new'。
// plan 既可以是看板的活动方案快照（{ active:true, deactivate }），
// 也可以是复核决定本身（{ approved:true, state, deactivate }）。
export function routeModel(plan, probeId, membership = new Map(), explicitGroupId = null) {
  if (!plan) return 'old';
  const active = plan.active === true || plan.approved === true;
  if (!active) return 'old';
  const deactivate = Array.isArray(plan.deactivate) ? plan.deactivate : [];
  const groupId = explicitGroupId ?? (probeId === null || probeId === undefined ? null : membership.get(String(probeId)) ?? null);
  if (groupId !== null && deactivate.map(String).includes(String(groupId))) return 'old';
  return 'new';
}

// 按切换决定执行一次预测；input 为现场确认读数（两套模型共用）。
export function switchedPredict({ oldModel, newModel, plan, probeId, groupId = null, input, membership = null, groups = null }) {
  const map = membership ?? buildMembership(groups ?? plan?.groups ?? null);
  const modelName = routeModel(plan, probeId, map, groupId);
  const model = modelName === 'old' ? oldModel : newModel;
  if (!model) throw new RangeError(`missing ${modelName} model`);
  if (!Array.isArray(input)) throw new RangeError('prediction input required');
  return { model: modelName, groupId: groupId ?? (probeId != null ? map.get(String(probeId)) ?? null : null), output: forward(model, input) };
}

export function createSwitchBoard(options = {}) {
  const { oldModel = null, newModel = null, groups = null } = options;
  let membership = buildMembership(groups ?? options.report?.groups ?? null);
  let status = 'old-only';
  let revision = 0;
  let activePlan = null; // { active:true, deactivate, state, approved, confidence, cap, amplitude, revision, basis }
  let pending = null;    // { decision, reportBasis, receivedSeq }
  const history = [];
  let reportSeq = 0;

  function record(type, details = {}) {
    const event = Object.freeze({ seq: history.length + 1, type, ...details });
    history.push(event);
    return event;
  }

  function membershipFromReport(report) {
    if (Array.isArray(report?.groups)) membership = buildMembership(report.groups);
  }

  function planStillGrounded(plan, report) {
    if (!report || report.basis !== true) return { grounded: false, reason: 'new report lacks positive-probability basis' };
    const cap = plan.cap ?? report.cap;
    const deactivate = plan.deactivate ?? [];
    if (deactivate.length === 0) {
      if (!withinCap(report.amplitude, cap)) {
        return { grounded: false, reason: `full-new basis lost: amplitude ${report.amplitude} exceeds cap ${cap}` };
      }
      return { grounded: true };
    }
    const amplitudes = deactivate.map(gid => {
      const candidate = (report.candidateGroups ?? report.candidates ?? [])
        .find(c => String(c.groupId ?? c.id) === String(gid));
      return candidate ? candidate.amplitude : (report.groupAmplitudes?.[gid] ?? null);
    });
    if (amplitudes.some(a => a === null || a === undefined)) {
      return { grounded: false, reason: `new report has no metric for deactivated group ${deactivate.join(',')}` };
    }
    const worst = Math.max(...amplitudes);
    if (!withinCap(worst, cap)) {
      return { grounded: false, reason: `deactivated scheme basis lost: residual amplitude ${worst} exceeds cap ${cap}` };
    }
    return { grounded: true };
  }

  const board = {
    // 复核：根据报告形成切换决定（不自动上线）。
    review(report) {
      if (!report || typeof report !== 'object') throw new RangeError('report required for review');
      membershipFromReport(report);
      const decision = report.decision ?? null;
      if (!decision) throw new RangeError('report carries no switch decision');
      pending = { decision, basis: report.basis === true, reportAmplitude: report.amplitude ?? null };
      record('reviewed', { state: decision.state, approved: decision.approved === true, deactivate: decision.deactivate.slice() });
      return decision;
    },

    // 复核确认：批准待决决定并激活上线方案。
    approve(decisionArg = null) {
      const decision = decisionArg ?? pending?.decision;
      if (!decision) throw new RangeError('no pending switch decision to approve');
      if (decision.approved !== true) {
        throw new RangeError(`decision state ${decision.state} is not approvable`);
      }
      revision += 1;
      activePlan = Object.freeze({
        active: true,
        revision,
        state: decision.state,
        deactivate: (decision.deactivate ?? []).map(String),
        mode: decision.mode,
        confidence: decision.confidence ?? null,
        cap: decision.cap ?? null,
        amplitude: decision.amplitude ?? null,
        chosenGroup: decision.chosenGroup ?? null,
      });
      status = 'live';
      pending = null;
      record('approved', { revision, state: decision.state, deactivate: activePlan.deactivate.slice() });
      return board.getActivePlan();
    },

    // 一步完成“复核 + 确认”，对应集中复核后放行。
    confirm(report) {
      board.review(report);
      return board.approve();
    },

    // 采纳集中复核给出的决定（要求与分站报告一致由 reconcile 保证）。
    adopt(decision) {
      if (!decision || decision.approved !== true) throw new RangeError('cannot adopt an unapproved decision');
      pending = { decision, basis: true };
      return board.approve(decision);
    },

    // 新回报到达：若已上线方案失去达标依据，立即恢复全旧模型。
    receiveReport(report) {
      if (!report || typeof report !== 'object') throw new RangeError('report required');
      reportSeq += 1;
      membershipFromReport(report);
      if (status === 'live' && activePlan) {
        const check = planStillGrounded(activePlan, report);
        if (!check.grounded) {
          const previous = board.getActivePlan();
          activePlan = null;
          status = 'old-only';
          pending = null;
          record('revoked', { reportSeq, reason: check.reason, previousRevision: previous.revision });
          return Object.freeze({ revoked: true, reason: check.reason, status, reportSeq });
        }
        record('report-received', { reportSeq, stillGrounded: true });
        return Object.freeze({ revoked: false, reason: null, status, reportSeq });
      }
      record('report-received', { reportSeq, stillGrounded: false, reason: 'board not live' });
      return Object.freeze({ revoked: false, reason: null, status, reportSeq });
    },

    // 路由单次请求使用的模型。未登记分组的探针视为“其余”，上线时走新模型；
    // 看板处于 old-only 或方案不含该组时一律走旧模型。
    route(probeIdOrRequest, maybeGroupId = null) {
      const request = typeof probeIdOrRequest === 'object' && probeIdOrRequest !== null ? probeIdOrRequest : { probeId: probeIdOrRequest, groupId: maybeGroupId };
      const probeId = request.probeId ?? null;
      const explicitGroupId = request.groupId ?? maybeGroupId ?? null;
      return routeModel(board.getActivePlan(), probeId, membership, explicitGroupId);
    },

    // 执行在线预测并遵守当前切换决定。
    predict(request) {
      const { probeId = null, groupId = null, input } = request ?? {};
      if (!Array.isArray(input)) throw new RangeError('prediction input required');
      const modelName = board.route({ probeId, groupId, input });
      const model = modelName === 'old' ? oldModel : newModel;
      if (!model) throw new RangeError(`missing ${modelName} model on switch board`);
      return Object.freeze({
        model: modelName,
        groupId: groupId ?? (probeId != null ? membership.get(String(probeId)) ?? null : null),
        output: forward(model, input),
      });
    },

    getActivePlan() {
      return activePlan ? Object.freeze({ ...activePlan, deactivate: activePlan.deactivate.slice() }) : null;
    },

    getStatus() {
      return status;
    },

    getMembership() {
      return new Map(membership);
    },

    getHistory() {
      return history.slice();
    },

    getState() {
      return Object.freeze({
        status,
        revision,
        activePlan: board.getActivePlan(),
        pendingDecision: pending ? pending.decision : null,
        reportSeq,
        historyLength: history.length,
      });
    },

    // 测试/运维复位到全旧模型（不删除历史）。
    reset() {
      activePlan = null;
      pending = null;
      status = 'old-only';
      revision = 0;
      record('reset');
      return board.getState();
    },
  };

  return board;
}

export const createRollout = createSwitchBoard;
export const createSwitchPolicy = createSwitchBoard;
export const SwitchBoard = createSwitchBoard;
