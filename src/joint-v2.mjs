import {workflowRisk} from './constrained.mjs';
import {prepareState, transition} from './state-aware.mjs';

const EPS = 1e-9;
const reserved = new Set(['__proto__', 'constructor', 'prototype', '@reset']);
const observation = (history, id) => (Object.hasOwn(history, id) ? history[id] : undefined);
const hasSet = (state, reqs = []) => reqs.every(x => state.has(x));

function computeEffectiveRisk(h, {exploreMode = 'none', exploreWeight = 0, totalRuns = 0, currentCycle = 0} = {}) {
  const base = workflowRisk(h);
  if (exploreMode === 'none' || exploreWeight <= 0) return base;
  const runs = h?.runs ?? 0;
  if (exploreMode === 'ucb') {
    const bonus = exploreWeight * Math.sqrt(Math.log(totalRuns + 2) / (runs + 1));
    return Math.min(1, base + bonus);
  }
  if (exploreMode === 'staleness') {
    const lastCycle = h?.lastCycle ?? -1;
    const age = lastCycle < 0 ? Math.max(1, currentCycle + 1) : Math.max(0, currentCycle - lastCycle);
    const bonus = exploreWeight * (1 - Math.exp(-age / 4)) * (lastCycle < 0 ? 1.25 : 1.0);
    return Math.min(1, base + bonus);
  }
  return base;
}

function validateInput({actions, checks, budget, history, state, completed, maxStates}) {
  if (!Array.isArray(actions) || !Array.isArray(checks) || checks.length > 30) {
    throw Error('Expected arrays and at most 30 checks');
  }
  if (!Number.isFinite(budget) || budget < 0 || !Number.isInteger(maxStates) || maxStates < 1) {
    throw Error('Invalid planning options');
  }
  if (!(completed instanceof Map) || ![...completed.values()].every(v => ['passed', 'failed'].includes(v))) {
    throw Error('Invalid completed results');
  }
  const byId = new Map();
  const ids = new Set();
  for (const t of [...actions, ...checks]) {
    if (typeof t.id !== 'string' || !t.id || reserved.has(t.id) || ids.has(t.id)) {
      throw Error('Invalid or duplicate ID');
    }
    ids.add(t.id);
    if (!Number.isFinite(t.cost) || t.cost <= 0 || (t.weight !== undefined && (!Number.isFinite(t.weight) || t.weight <= 0))) {
      throw Error('Invalid cost or weight');
    }
    if ((t.provides ?? []).some(x => (t.invalidates ?? []).includes(x))) {
      throw Error('Contradictory effects');
    }
  }
  for (const t of checks) byId.set(t.id, t);
  const visiting = new Set(), done = new Set();
  const visit = id => {
    if (visiting.has(id)) throw Error('Dependency cycle');
    if (done.has(id)) return;
    const t = byId.get(id);
    if (!t) throw Error('Unknown check dependency');
    visiting.add(id);
    for (const d of t.after ?? []) visit(d);
    visiting.delete(id);
    done.add(id);
  };
  checks.forEach(t => visit(t.id));
  if (!history || typeof history !== 'object' || Array.isArray(history)) throw Error('Invalid history');
  return byId;
}

export function planJointBnB({
  actions,
  checks,
  budget,
  history = {},
  state = [],
  completed = new Map(),
  maxStates = 100000,
  exploreMode = 'none',
  exploreWeight = 0,
  currentCycle = 0,
  useDominance = true,
  useBound = true,
  useRelevantActions = true,
  useWarmStart = true,
}) {
  const byId = validateInput({actions, checks, budget, history, state, completed, maxStates});

  const urgent = new Set();
  const mark = id => {
    if (urgent.has(id)) return;
    urgent.add(id);
    for (const d of byId.get(id).after ?? []) mark(d);
  };
  checks.filter(t => t.mandatory).forEach(t => mark(t.id));
  if ([...urgent].some(id => completed.get(id) === 'failed')) {
    return {feasible: false, optimal: true, reason: 'mandatory-failed', expanded: 0, prunedBound: 0, prunedDom: 0, path: [], value: 0, cost: 0};
  }

  const remaining = checks.filter(t => !completed.has(t.id));
  const n = remaining.length;
  const totalRuns = Object.values(history).reduce((s, h) => s + (h?.runs ?? 0), 0);
  const values = remaining.map(t => (t.weight ?? 1) * computeEffectiveRisk(observation(history, t.id), {exploreMode, exploreWeight, totalRuns, currentCycle}));
  const costs = remaining.map(t => t.cost);
  const index = new Map(remaining.map((t, i) => [t.id, i]));
  const isUrgent = remaining.map(t => urgent.has(t.id));
  const requiredMask = remaining.reduce((m, t, i) => (isUrgent[i] ? m | (1 << i) : m), 0);
  const fullMask = n === 30 ? 0x3fffffff : (1 << n) - 1;

  const depMasks = remaining.map(t => {
    let m = 0;
    for (const id of t.after ?? []) {
      if (completed.get(id) === 'passed') continue;
      if (index.has(id)) m |= (1 << index.get(id));
      else return -1;
    }
    return m;
  });

  const factList = [];
  const factIdx = new Map();
  const addFact = f => {
    if (!factIdx.has(f)) {
      factIdx.set(f, factList.length);
      factList.push(f);
    }
  };
  for (const f of state) addFact(f);
  for (const t of [...actions, ...remaining]) {
    for (const k of ['requires', 'provides', 'invalidates']) {
      for (const f of t[k] ?? []) addFact(f);
    }
  }
  const useBitmask = factList.length <= 30;
  if (!useBitmask) {
    throw Error('Too many distinct facts for bitmask BnB (>30)');
  }
  const toMask = arr => {
    let m = 0;
    for (const f of arr ?? []) m |= (1 << factIdx.get(f));
    return m;
  };
  const initFacts = toMask(state);

  const actObjs = actions.map(a => ({
    id: a.id,
    cost: a.cost,
    req: toMask(a.requires),
    prov: toMask(a.provides),
    inv: toMask(a.invalidates),
  }));

  const chkReq = remaining.map(t => toMask(t.requires));
  const chkProv = remaining.map(t => toMask(t.provides));
  const chkInv = remaining.map(t => toMask(t.invalidates));

  let activeActions = actObjs;
  if (useRelevantActions && actObjs.length > 0) {
    let useful = 0;
    for (let i = 0; i < n; i++) {
      if (depMasks[i] !== -1) useful |= chkReq[i];
    }
    let changed = true;
    while (changed) {
      changed = false;
      for (const a of actObjs) {
        if ((a.prov & useful) !== 0 && (a.req & ~useful) !== 0) {
          useful |= a.req;
          changed = true;
        }
      }
    }
    activeActions = actObjs.filter(a => (a.prov & useful) !== 0);
  }

  const optOrder = [];
  for (let i = 0; i < n; i++) {
    if (!isUrgent[i] && depMasks[i] !== -1) optOrder.push(i);
  }
  optOrder.sort((a, b) => (values[b] / costs[b]) - (values[a] / costs[a]) || a - b);

  const mandOrder = [];
  for (let i = 0; i < n; i++) {
    if (isUrgent[i]) mandOrder.push(i);
  }
  const mandValueAll = mandOrder.reduce((s, i) => s + values[i], 0);
  const mandCostAll = mandOrder.reduce((s, i) => s + costs[i], 0);

  if (mandCostAll > budget + EPS) {
    return {feasible: false, optimal: true, reason: 'no-feasible-mandatory-plan', expanded: 0, prunedBound: 0, prunedDom: 0, path: [], value: 0, cost: 0};
  }

  function upperBound(mask, remBudget) {
    let mandRemCost = 0;
    let mandRemVal = 0;
    if ((mask & requiredMask) !== requiredMask) {
      for (let j = 0; j < mandOrder.length; j++) {
        const i = mandOrder[j];
        if (!(mask & (1 << i))) {
          mandRemCost += costs[i];
          mandRemVal += values[i];
        }
      }
      if (mandRemCost > remBudget + EPS) return -1;
    }
    let avail = remBudget - mandRemCost;
    let ub = mandRemVal;
    for (let j = 0; j < optOrder.length; j++) {
      const i = optOrder[j];
      if (mask & (1 << i)) continue;
      if (costs[i] <= avail + EPS) {
        avail -= costs[i];
        ub += values[i];
      } else {
        ub += values[i] * (avail / costs[i]);
        break;
      }
    }
    return ub;
  }

  const domByMask = new Map();
  let prunedDom = 0;
  let prunedBound = 0;

  function checkAndInsert(mask, facts, cost) {
    let arr = domByMask.get(mask);
    if (!arr) {
      domByMask.set(mask, [{f: facts, c: cost}]);
      return true;
    }
    if (!useDominance) {
      for (let i = 0; i < arr.length; i++) {
        const e = arr[i];
        if (e.f === facts) {
          if (e.c <= cost + EPS) {
            prunedDom++;
            return false;
          }
          e.c = cost;
          return true;
        }
      }
      arr.push({f: facts, c: cost});
      return true;
    }
    for (let i = 0; i < arr.length; i++) {
      const e = arr[i];
      if (e.c <= cost + EPS && (e.f & facts) === facts) {
        prunedDom++;
        return false;
      }
    }
    let write = 0;
    for (let i = 0; i < arr.length; i++) {
      const e = arr[i];
      if (cost <= e.c + EPS && (facts & e.f) === e.f) continue;
      arr[write++] = e;
    }
    arr.length = write;
    arr.push({f: facts, c: cost});
    return true;
  }

  let best = null;
  let expanded = 0;

  if (useWarmStart) {
    const ws = greedyWarmStart({actions, remaining, urgent, budget, values, state, completed});
    if (ws) best = ws;
  }

  const stack = [{mask: 0, facts: initFacts, cost: 0, value: 0, path: []}];

  while (stack.length) {
    const s = stack.pop();
    if (!checkAndInsert(s.mask, s.facts, s.cost)) continue;

    const mandDone = (s.mask & requiredMask) === requiredMask;
    if (useBound && best) {
      const ub = upperBound(s.mask, budget - s.cost);
      if (ub < 0) {
        prunedBound++;
        continue;
      }
      if (s.value + ub < best.value - EPS) {
        prunedBound++;
        continue;
      }
      if (mandDone && s.value + ub <= best.value + EPS && s.cost >= best.cost - EPS) {
        prunedBound++;
        continue;
      }
    }

    if (++expanded > maxStates) {
      throw Error('Search limit exceeded; optimality not certified.');
    }

    if (mandDone && (!best || s.value > best.value + EPS || (Math.abs(s.value - best.value) <= EPS && s.cost < best.cost - EPS))) {
      best = s;
    }
    if (s.mask === fullMask) continue;

    const children = [];
    for (let i = 0; i < n; i++) {
      const bit = 1 << i;
      if (s.mask & bit) continue;
      if (!mandDone && !isUrgent[i]) continue;
      const dm = depMasks[i];
      if (dm === -1 || (s.mask & dm) !== dm) continue;
      if ((s.facts & chkReq[i]) !== chkReq[i]) continue;
      if (s.cost + costs[i] > budget + EPS) continue;
      const nf = (s.facts & ~chkInv[i]) | chkProv[i];
      children.push({
        mask: s.mask | bit,
        facts: nf,
        cost: s.cost + costs[i],
        value: s.value + values[i],
        path: [...s.path, {id: remaining[i].id, kind: 'check'}],
        prio: values[i] / costs[i] + (isUrgent[i] ? 10 : 0),
      });
    }
    for (let j = 0; j < activeActions.length; j++) {
      const a = activeActions[j];
      if (s.cost + a.cost > budget + EPS) continue;
      if ((s.facts & a.req) !== a.req) continue;
      const nf = (s.facts & ~a.inv) | a.prov;
      if (nf === s.facts || (useDominance && (s.facts & nf) === nf)) continue;
      children.push({
        mask: s.mask,
        facts: nf,
        cost: s.cost + a.cost,
        value: s.value,
        path: [...s.path, {id: a.id, kind: 'setup'}],
        prio: -a.cost * 0.01,
      });
    }

    children.sort((a, b) => a.prio - b.prio || b.cost - a.cost);
    for (let k = 0; k < children.length; k++) stack.push(children[k]);
  }

  return best
    ? {feasible: true, optimal: true, value: best.value, cost: best.cost, path: best.path, expanded, prunedBound, prunedDom}
    : {feasible: false, optimal: true, reason: 'no-feasible-mandatory-plan', value: 0, cost: 0, path: [], expanded, prunedBound, prunedDom};
}

function greedyWarmStart({actions, remaining, urgent, budget, values, state, completed}) {
  let facts = new Set(state);
  let mask = 0;
  let cost = 0;
  let value = 0;
  const path = [];
  const doneSet = new Set([...completed.entries()].filter(([, v]) => v === 'passed').map(([k]) => k));
  const requiredMask = remaining.reduce((m, t, i) => (urgent.has(t.id) ? m | (1 << i) : m), 0);

  while (true) {
    const mandDone = (mask & requiredMask) === requiredMask;
    let pick = null;
    for (let i = 0; i < remaining.length; i++) {
      if (mask & (1 << i)) continue;
      const t = remaining[i];
      if (!mandDone && !urgent.has(t.id)) continue;
      if (!(t.after ?? []).every(id => doneSet.has(id))) continue;
      const p = prepareState(actions, facts, t.requires ?? []);
      if (!p || cost + p.cost + t.cost > budget + EPS) continue;
      const stepCost = p.cost + t.cost;
      const score = values[i] / stepCost;
      if (!pick || score > pick.score + EPS) {
        pick = {i, t, p, stepCost, score};
      }
    }
    if (!pick) break;
    for (const a of pick.p.path) path.push({id: a.id, kind: 'setup'});
    path.push({id: pick.t.id, kind: 'check'});
    facts = transition(pick.p.state, pick.t);
    mask |= (1 << pick.i);
    doneSet.add(pick.t.id);
    cost += pick.stepCost;
    value += values[pick.i];
  }
  return (mask & requiredMask) === requiredMask ? {mask, cost, value, path} : null;
}

export async function executeJointBnB({
  actions,
  checks,
  budget,
  history = {},
  initialFacts = [],
  execute,
  maxStates = 100000,
  exploreMode = 'none',
  exploreWeight = 0,
  currentCycle = 0,
  planOptions = {},
}) {
  if (typeof execute !== 'function') throw Error('Missing executor');
  const past = structuredClone(history);
  const nextHistory = structuredClone(history);
  const completed = new Map();
  const unavailable = new Set();
  const events = [];
  let facts = new Set(initialFacts), spent = 0, planningMs = 0, searchStates = 0, prunedBound = 0, prunedDom = 0;
  let initialPlan = null, lastPlan = null;
  const byId = new Map([...actions, ...checks].map(t => [t.id, t]));
  while (true) {
    const started = performance.now();
    const plan = planJointBnB({
      actions: actions.filter(a => !unavailable.has(a.id)),
      checks,
      budget: budget - spent,
      history: past,
      state: facts,
      completed,
      maxStates,
      exploreMode,
      exploreWeight,
      currentCycle,
      ...planOptions,
    });
    planningMs += performance.now() - started;
    searchStates += plan.expanded;
    prunedBound += plan.prunedBound ?? 0;
    prunedDom += plan.prunedDom ?? 0;
    initialPlan ??= plan;
    lastPlan = plan;
    if (!plan.feasible || !plan.path.length) break;
    let failed = false;
    for (const step of plan.path) {
      const t = byId.get(step.id);
      if (!hasSet(facts, t.requires) || spent + t.cost > budget + EPS || (t.after ?? []).some(id => completed.get(id) !== 'passed')) {
        throw Error('Internal plan invariant violation');
      }
      const before = [...facts], start = performance.now();
      let result;
      try {
        result = await execute(t, {kind: step.kind, facts: new Set(facts)});
      } catch (e) {
        result = {status: 'failed', reason: e.message};
      }
      spent += t.cost;
      facts = result.status === 'passed' ? transition(facts, t) : result.stateUnchanged === true && step.kind === 'check' ? facts : new Set();
      events.push({id: t.id, kind: step.kind, cost: t.cost, status: result.status, factsBefore: before, factsAfter: [...facts], measuredMs: performance.now() - start});
      if (step.kind === 'check') {
        completed.set(t.id, result.status);
        const h = observation(nextHistory, t.id) ?? {runs: 0, failures: 0, recent: []};
        nextHistory[t.id] = {
          ...h,
          runs: h.runs + 1,
          failures: h.failures + Number(result.status === 'failed'),
          recent: [...h.recent, Number(result.status === 'failed')].slice(-32),
          lastCycle: currentCycle,
        };
      } else if (result.status === 'failed') {
        unavailable.add(t.id);
      }
      if (result.status === 'failed') {
        failed = true;
        break;
      }
    }
    if (!failed) break;
  }
  const criticalPassed = checks.filter(t => t.mandatory).every(t => completed.get(t.id) === 'passed');
  const weightedUtility = checks.filter(t => completed.has(t.id)).reduce((s, t) => s + (t.weight ?? 1) * workflowRisk(observation(past, t.id)), 0);
  return {
    method: exploreMode === 'none' ? 'joint-bnb' : `joint-bnb-${exploreMode}`,
    budget,
    spent,
    status: !initialPlan.feasible ? 'insufficient-or-unreachable-mandatory' : criticalPassed ? 'critical-passed' : 'critical-unverified',
    initialPlan,
    lastPlan,
    events,
    facts: [...facts],
    historyBefore: past,
    historyAfter: nextHistory,
    summary: {
      executed: completed.size,
      failed: [...completed.values()].filter(s => s === 'failed').length,
      planningMs,
      searchStates,
      prunedBound,
      prunedDom,
      weightedUtility,
      preparationActions: events.filter(e => e.kind === 'setup').length,
      preparationCost: events.filter(e => e.kind === 'setup').reduce((s, e) => s + e.cost, 0),
    },
  };
}
