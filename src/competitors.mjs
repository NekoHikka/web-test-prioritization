import {workflowRisk} from './constrained.mjs';
import {prepareState, transition} from './state-aware.mjs';

const EPS = 1e-9;
const observation = (history, id) => (Object.hasOwn(history, id) ? history[id] : undefined);
const hasSet = (state, reqs = []) => reqs.every(x => state.has(x));

function markMandatory(checks) {
  const byId = new Map(checks.map(t => [t.id, t]));
  const urgent = new Set();
  const mark = id => {
    if (urgent.has(id)) return;
    urgent.add(id);
    for (const d of byId.get(id).after ?? []) mark(d);
  };
  checks.filter(t => t.mandatory).forEach(t => mark(t.id));
  return {byId, urgent};
}

function satisfyMandatory(actions, checks, urgent, facts, budget, completed, scoreFn) {
  const done = new Set([...completed.entries()].filter(([, v]) => v === 'passed').map(([k]) => k));
  const path = [];
  let curFacts = new Set(facts);
  let spent = 0;
  let value = 0;
  const mandDone = new Set();
  const mandIds = checks.filter(t => urgent.has(t.id) && !completed.has(t.id));
  while (mandDone.size < mandIds.length) {
    let pick = null;
    for (const t of mandIds) {
      if (mandDone.has(t.id)) continue;
      if (!(t.after ?? []).every(id => done.has(id))) continue;
      const p = prepareState(actions, curFacts, t.requires ?? []);
      if (!p || spent + p.cost + t.cost > budget + EPS) continue;
      const sc = scoreFn(t, p.cost + t.cost);
      if (!pick || sc > pick.sc + EPS) pick = {t, p, sc};
    }
    if (!pick) return null;
    for (const a of pick.p.path) path.push({id: a.id, kind: 'setup'});
    path.push({id: pick.t.id, kind: 'check'});
    curFacts = transition(pick.p.state, pick.t);
    spent += pick.p.cost + pick.t.cost;
    value += pick.t.value ?? 0;
    done.add(pick.t.id);
    mandDone.add(pick.t.id);
  }
  return {path, facts: curFacts, spent, done, value};
}

export function planRetecsLike({actions, checks, budget, history = {}, state = [], completed = new Map(), currentCycle = 0}) {
  const {urgent} = markMandatory(checks);
  if ([...urgent].some(id => completed.get(id) === 'failed')) {
    return {feasible: false, optimal: false, reason: 'mandatory-failed', path: [], value: 0, cost: 0, expanded: 0};
  }
  const maxDur = Math.max(...checks.map(t => t.cost), 1);
  const retecsPriority = (t, totalCost) => {
    const h = observation(history, t.id);
    const failRate = h && h.runs > 0 ? (h.recent.length ? h.recent.reduce((a, b) => a + b, 0) / h.recent.length : h.failures / h.runs) : 0.5;
    const lastCycle = h?.lastCycle ?? -1;
    const recency = lastCycle < 0 ? 1.0 : Math.min(1.0, (currentCycle - lastCycle) / 10);
    const durBonus = 1 - Math.min(1, totalCost / (maxDur * 2));
    return (t.weight ?? 1) * (0.55 * failRate + 0.30 * recency + 0.15 * durBonus);
  };
  const mres = satisfyMandatory(actions, checks, urgent, state, budget, completed, retecsPriority);
  if (!mres) return {feasible: false, optimal: false, reason: 'no-feasible-mandatory-plan', path: [], value: 0, cost: 0, expanded: 0};

  let {path, facts, spent, done} = mres;
  let expanded = 0;
  const remaining = checks.filter(t => !completed.has(t.id) && !urgent.has(t.id));
  while (true) {
    let pick = null;
    for (const t of remaining) {
      if (done.has(t.id)) continue;
      if (!(t.after ?? []).every(id => done.has(id))) continue;
      const p = prepareState(actions, facts, t.requires ?? []);
      expanded++;
      if (!p || spent + p.cost + t.cost > budget + EPS) continue;
      const sc = retecsPriority(t, p.cost + t.cost) / (p.cost + t.cost);
      if (!pick || sc > pick.sc + EPS) pick = {t, p, sc};
    }
    if (!pick) break;
    for (const a of pick.p.path) path.push({id: a.id, kind: 'setup'});
    path.push({id: pick.t.id, kind: 'check'});
    facts = transition(pick.p.state, pick.t);
    spent += pick.p.cost + pick.t.cost;
    done.add(pick.t.id);
  }
  const value = checks.filter(t => done.has(t.id) && !completed.has(t.id)).reduce((s, t) => s + (t.weight ?? 1) * workflowRisk(observation(history, t.id)), 0);
  return {feasible: true, optimal: false, path, value, cost: spent, expanded};
}

export function planRocketCost({actions, checks, budget, history = {}, state = [], completed = new Map()}) {
  const {urgent} = markMandatory(checks);
  if ([...urgent].some(id => completed.get(id) === 'failed')) {
    return {feasible: false, optimal: false, reason: 'mandatory-failed', path: [], value: 0, cost: 0, expanded: 0};
  }
  const ownScore = t => (t.weight ?? 1) * workflowRisk(observation(history, t.id)) / t.cost;
  const mres = satisfyMandatory(actions, checks, urgent, state, budget, completed, ownScore);
  if (!mres) return {feasible: false, optimal: false, reason: 'no-feasible-mandatory-plan', path: [], value: 0, cost: 0, expanded: 0};

  let {path, facts, spent, done} = mres;
  let expanded = 0;
  const opt = checks.filter(t => !completed.has(t.id) && !urgent.has(t.id))
    .sort((a, b) => ownScore(b) - ownScore(a) || a.cost - b.cost);

  while (true) {
    let pickedAny = false;
    for (const t of opt) {
      if (done.has(t.id)) continue;
      if (!(t.after ?? []).every(id => done.has(id))) continue;
      const p = prepareState(actions, facts, t.requires ?? []);
      expanded++;
      if (!p || spent + p.cost + t.cost > budget + EPS) continue;
      for (const a of p.path) path.push({id: a.id, kind: 'setup'});
      path.push({id: t.id, kind: 'check'});
      facts = transition(p.state, t);
      spent += p.cost + t.cost;
      done.add(t.id);
      pickedAny = true;
      break;
    }
    if (!pickedAny) break;
  }
  const value = checks.filter(t => done.has(t.id) && !completed.has(t.id)).reduce((s, t) => s + (t.weight ?? 1) * workflowRisk(observation(history, t.id)), 0);
  return {feasible: true, optimal: false, path, value, cost: spent, expanded};
}

export function planKnapsackFlat({actions, checks, budget, history = {}, state = [], completed = new Map()}) {
  const {urgent} = markMandatory(checks);
  if ([...urgent].some(id => completed.get(id) === 'failed')) {
    return {feasible: false, optimal: false, reason: 'mandatory-failed', path: [], value: 0, cost: 0, expanded: 0};
  }
  const ownScore = t => (t.weight ?? 1) * workflowRisk(observation(history, t.id));
  const mres = satisfyMandatory(actions, checks, urgent, state, budget, completed, (t, c) => ownScore(t) / c);
  if (!mres) return {feasible: false, optimal: false, reason: 'no-feasible-mandatory-plan', path: [], value: 0, cost: 0, expanded: 0};

  let {path, facts, spent, done} = mres;
  const remBudget = budget - spent;
  const opt = checks.filter(t => !completed.has(t.id) && !urgent.has(t.id));
  const scale = 100;
  const cap = Math.floor(remBudget * scale + 1e-6);
  const dp = new Float64Array(cap + 1);
  const keep = Array.from({length: opt.length}, () => new Uint8Array(cap + 1));
  for (let i = 0; i < opt.length; i++) {
    const w = Math.max(1, Math.round(opt[i].cost * scale));
    const v = ownScore(opt[i]);
    if (w > cap) continue;
    for (let c = cap; c >= w; c--) {
      if (dp[c - w] + v > dp[c] + EPS) {
        dp[c] = dp[c - w] + v;
        keep[i][c] = 1;
      }
    }
  }
  const chosen = new Set();
  let c = cap;
  for (let i = opt.length - 1; i >= 0; i--) {
    if (keep[i][c]) {
      chosen.add(opt[i].id);
      c -= Math.max(1, Math.round(opt[i].cost * scale));
    }
  }
  const ordered = [
    ...opt.filter(t => chosen.has(t.id)).sort((a, b) => ownScore(b) / b.cost - ownScore(a) / a.cost),
    ...opt.filter(t => !chosen.has(t.id)).sort((a, b) => ownScore(b) / b.cost - ownScore(a) / a.cost),
  ];
  let expanded = opt.length;
  while (true) {
    let progressed = false;
    for (const t of ordered) {
      if (done.has(t.id)) continue;
      if (!(t.after ?? []).every(id => done.has(id))) continue;
      const p = prepareState(actions, facts, t.requires ?? []);
      expanded++;
      if (!p || spent + p.cost + t.cost > budget + EPS) continue;
      for (const a of p.path) path.push({id: a.id, kind: 'setup'});
      path.push({id: t.id, kind: 'check'});
      facts = transition(p.state, t);
      spent += p.cost + t.cost;
      done.add(t.id);
      progressed = true;
      break;
    }
    if (!progressed) break;
  }
  const value = checks.filter(t => done.has(t.id) && !completed.has(t.id)).reduce((s, t) => s + ownScore(t), 0);
  return {feasible: true, optimal: false, path, value, cost: spent, expanded};
}

export function planBeamJoint({actions, checks, budget, history = {}, state = [], completed = new Map(), beamWidth = 32}) {
  const {urgent} = markMandatory(checks);
  if ([...urgent].some(id => completed.get(id) === 'failed')) {
    return {feasible: false, optimal: false, reason: 'mandatory-failed', path: [], value: 0, cost: 0, expanded: 0};
  }
  const remaining = checks.filter(t => !completed.has(t.id));
  const values = remaining.map(t => (t.weight ?? 1) * workflowRisk(observation(history, t.id)));
  const index = new Map(remaining.map((t, i) => [t.id, i]));
  const isUrgent = remaining.map(t => urgent.has(t.id));
  const reqCount = isUrgent.filter(Boolean).length;
  const maxSteps = remaining.length * 2 + 4;
  const factKey = s => JSON.stringify([...s].sort());
  const stateKey = (doneSet, facts) => [...doneSet].sort().join(',') + '|' + factKey(facts);

  let beam = [{done: new Set(), mandDone: 0, facts: new Set(state), cost: 0, value: 0, path: [], util: 0}];
  let best = null;
  let expanded = 0;

  for (let depth = 0; depth < maxSteps && beam.length > 0; depth++) {
    const nextMap = new Map();
    for (const s of beam) {
      expanded++;
      const mandComplete = s.mandDone === reqCount;
      if (mandComplete && (!best || s.value > best.value + EPS || (Math.abs(s.value - best.value) <= EPS && s.cost < best.cost - EPS))) {
        best = s;
      }
      for (let i = 0; i < remaining.length; i++) {
        const t = remaining[i];
        if (s.done.has(t.id)) continue;
        if (!mandComplete && !isUrgent[i]) continue;
        if (!(t.after ?? []).every(id => completed.get(id) === 'passed' || s.done.has(id))) continue;
        if (!hasSet(s.facts, t.requires)) continue;
        if (s.cost + t.cost > budget + EPS) continue;
        const nd = new Set(s.done);
        nd.add(t.id);
        const nf = transition(s.facts, t);
        const nc = s.cost + t.cost;
        const nv = s.value + values[i];
        const key = stateKey(nd, nf);
        const prev = nextMap.get(key);
        if (!prev || nc < prev.cost - EPS) {
          nextMap.set(key, {
            done: nd,
            mandDone: s.mandDone + (isUrgent[i] ? 1 : 0),
            facts: nf,
            cost: nc,
            value: nv,
            path: [...s.path, {id: t.id, kind: 'check'}],
            util: nv / Math.max(1e-6, nc) + (s.mandDone + (isUrgent[i] ? 1 : 0)) * 2 + nf.size * 0.01,
          });
        }
      }
      for (const a of actions) {
        if (s.cost + a.cost > budget + EPS) continue;
        if (!hasSet(s.facts, a.requires)) continue;
        const nf = transition(s.facts, a);
        const fk = factKey(nf);
        if (fk === factKey(s.facts)) continue;
        const nc = s.cost + a.cost;
        const key = stateKey(s.done, nf);
        const prev = nextMap.get(key);
        if (!prev || nc < prev.cost - EPS) {
          nextMap.set(key, {
            done: s.done,
            mandDone: s.mandDone,
            facts: nf,
            cost: nc,
            value: s.value,
            path: [...s.path, {id: a.id, kind: 'setup'}],
            util: s.value / Math.max(1e-6, nc) + s.mandDone * 2 + nf.size * 0.02,
          });
        }
      }
    }
    const next = [...nextMap.values()];
    next.sort((a, b) => b.util - a.util || b.value - a.value || a.cost - b.cost);
    beam = next.slice(0, beamWidth);
  }
  return best
    ? {feasible: true, optimal: false, path: best.path, value: best.value, cost: best.cost, expanded}
    : {feasible: false, optimal: false, reason: 'no-feasible-mandatory-plan', path: [], value: 0, cost: 0, expanded};
}

export async function executePlanner({method, plannerFn, actions, checks, budget, history = {}, initialFacts = [], execute, currentCycle = 0, dynamicCorrelation = null}) {
  const past = structuredClone(history);
  const workingRiskHistory = structuredClone(history);
  const nextHistory = structuredClone(history);
  const completed = new Map();
  const unavailable = new Set();
  const events = [];
  let facts = new Set(initialFacts), spent = 0, planningMs = 0, searchStates = 0;
  let initialPlan = null, lastPlan = null;
  const byId = new Map([...actions, ...checks].map(t => [t.id, t]));

  while (true) {
    const started = performance.now();
    const plan = plannerFn({
      actions: actions.filter(a => !unavailable.has(a.id)),
      checks,
      budget: budget - spent,
      history: dynamicCorrelation ? workingRiskHistory : past,
      state: facts,
      completed,
      currentCycle,
    });
    planningMs += performance.now() - started;
    searchStates += plan.expanded ?? 0;
    initialPlan ??= plan;
    lastPlan = plan;
    if (!plan.feasible || !plan.path.length) break;
    let failed = false;
    for (const step of plan.path) {
      const t = byId.get(step.id);
      if (!hasSet(facts, t.requires) || spent + t.cost > budget + EPS || (t.after ?? []).some(id => completed.get(id) !== 'passed')) {
        throw Error(`Invariant violation in ${method}: ${step.id}`);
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
        if (dynamicCorrelation && result.status === 'failed') {
          const corrRow = dynamicCorrelation[t.id] ?? {};
          for (const [otherId, prob] of Object.entries(corrRow)) {
            if (!completed.has(otherId) && prob > 0.5) {
              const oh = workingRiskHistory[otherId] ?? {runs: 0, failures: 0, recent: []};
              workingRiskHistory[otherId] = {
                ...oh,
                recent: [...oh.recent, 1, 1].slice(-32),
              };
            }
          }
        }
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
    method,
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
      weightedUtility,
      preparationActions: events.filter(e => e.kind === 'setup').length,
      preparationCost: events.filter(e => e.kind === 'setup').reduce((s, e) => s + e.cost, 0),
    },
  };
}
