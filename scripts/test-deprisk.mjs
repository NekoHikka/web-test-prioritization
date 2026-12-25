import {writeFile, readFile} from 'node:fs/promises';
import {performance} from 'node:perf_hooks';
import {workflowRisk} from '../src/constrained.mjs';
import {planJoint, executeJoint} from '../src/joint-planner.mjs';
import {jointProfile, JOINT_FAMILIES} from '../src/joint-demo.mjs';
import {planJointBnB, executeJointBnB} from '../src/joint-v2.mjs';
import {planRetecsLike, planRocketCost, planKnapsackFlat, planBeamJoint, executePlanner} from '../src/competitors.mjs';

const EPS = 1e-9;

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function applyDepRiskWeights(checks, history, completed, lambda = 1.0) {
  if (lambda <= 0) return checks;
  const byId = new Map(checks.map(t => [t.id, t]));
  const memo = new Map();
  function ancestors(id) {
    if (memo.has(id)) return memo.get(id);
    const set = new Set();
    for (const d of byId.get(id)?.after ?? []) {
      set.add(d);
      for (const a of ancestors(d)) set.add(a);
    }
    memo.set(id, set);
    return set;
  }
  return checks.map(t => {
    if (t.mandatory || completed?.get(t.id)) return t;
    let survival = 1.0;
    for (const ancId of ancestors(t.id)) {
      if (completed?.get(ancId) === 'passed') continue;
      const h = Object.hasOwn(history, ancId) ? history[ancId] : undefined;
      const pFail = h && h.runs > 0 ? workflowRisk(h) : 0.1;
      survival *= Math.max(0.05, 1 - lambda * pFail);
    }
    return {...t, weight: (t.weight ?? 1) * survival};
  });
}

async function executeJointBnBDep({actions, checks, budget, history = {}, initialFacts = [], execute, lambda = 1.0, exploreMode = 'none', exploreWeight = 0, currentCycle = 0, method = 'joint-bnb-dep'}) {
  const past = structuredClone(history);
  const nextHistory = structuredClone(history);
  const completed = new Map();
  const unavailable = new Set();
  const events = [];
  let facts = new Set(initialFacts), spent = 0, planningMs = 0, searchStates = 0;
  const byId = new Map([...actions, ...checks].map(t => [t.id, t]));
  const hasSet = (s, reqs = []) => reqs.every(x => s.has(x));

  while (true) {
    const started = performance.now();
    const adjChecks = applyDepRiskWeights(checks, past, completed, lambda);
    const plan = planJointBnB({
      actions: actions.filter(a => !unavailable.has(a.id)),
      checks: adjChecks,
      budget: budget - spent,
      history: past,
      state: facts,
      completed,
      exploreMode,
      exploreWeight,
      currentCycle,
    });
    planningMs += performance.now() - started;
    searchStates += plan.expanded;
    if (!plan.feasible || !plan.path.length) break;
    let failed = false;
    for (const step of plan.path) {
      const t = byId.get(step.id);
      if (!hasSet(facts, t.requires) || spent + t.cost > budget + EPS) throw Error('Invariant violation');
      let result;
      try { result = await execute(t, {kind: step.kind, facts: new Set(facts)}); }
      catch (e) { result = {status: 'failed'}; }
      spent += t.cost;
      const before = [...facts];
      if (result.status === 'passed') {
        const nf = new Set(facts);
        for (const f of t.invalidates ?? []) nf.delete(f);
        for (const f of t.provides ?? []) nf.add(f);
        facts = nf;
      } else if (!(result.stateUnchanged === true && step.kind === 'check')) {
        facts = new Set();
      }
      events.push({id: t.id, kind: step.kind, cost: t.cost, status: result.status, factsBefore: before, factsAfter: [...facts]});
      if (step.kind === 'check') {
        completed.set(t.id, result.status);
        const h = Object.hasOwn(nextHistory, t.id) ? nextHistory[t.id] : {runs: 0, failures: 0, recent: []};
        nextHistory[t.id] = {
          ...h,
          runs: h.runs + 1,
          failures: h.failures + Number(result.status === 'failed'),
          recent: [...h.recent, Number(result.status === 'failed')].slice(-32),
          lastCycle: currentCycle,
        };
      } else if (result.status === 'failed') unavailable.add(t.id);
      if (result.status === 'failed') { failed = true; break; }
    }
    if (!failed) break;
  }
  const weightedUtility = checks.filter(t => completed.has(t.id)).reduce((s, t) => s + (t.weight ?? 1) * workflowRisk(Object.hasOwn(past, t.id) ? past[t.id] : undefined), 0);
  return {method, events, historyAfter: nextHistory, summary: {executed: completed.size, planningMs, searchStates, weightedUtility}};
}

async function runCISuite(name, faultMode, nSeeds = 20, nCycles = 60) {
  const methods = ['joint-bnb', 'joint-bnb-dep', 'joint-bnb-dep-ucb', 'canonical', 'retecs-like', 'rocket-cost', 'knapsack-dep', 'beam-joint'];
  const stats = Object.fromEntries(methods.map(m => [m, {det: 0, tot: 0, newDet: 0, newTot: 0, util: 0, exec: 0, ms: 0}]));

  for (let seed = 1; seed <= nSeeds; seed++) {
    const rng = mulberry32(seed * 919 + (faultMode === 'blocking' ? 17 : 503));
    const actions = [
      {id: 'prep-basic', cost: 1, provides: ['session'], invalidates: ['verified']},
      {id: 'prep-full', cost: 3, provides: ['session', 'verified'], invalidates: []},
    ];
    const baseChecks = [
      {id: 'health', cost: 1, weight: 1, mandatory: true, requires: [], after: [], addedAt: 0},
      {id: 'c1', cost: 1, weight: 2, mandatory: false, requires: ['session'], after: ['health'], addedAt: 0},
      {id: 'c2', cost: 1, weight: 3, mandatory: false, requires: ['session', 'verified'], after: ['c1'], addedAt: 0},
      {id: 'c3', cost: 1, weight: 2, mandatory: false, requires: ['session'], after: ['health'], addedAt: 0},
      {id: 'c4', cost: 2, weight: 2, mandatory: false, requires: ['session', 'verified'], after: ['health'], addedAt: 0},
      {id: 'c5', cost: 1, weight: 1, mandatory: false, requires: ['session'], after: ['health'], addedAt: 0},
      {id: 'new1', cost: 2, weight: 1, mandatory: false, requires: ['session', 'verified'], after: ['c1'], addedAt: 10},
      {id: 'new2', cost: 2, weight: 1, mandatory: false, requires: ['session'], after: [], addedAt: 15},
      {id: 'new3', cost: 1, weight: 1, mandatory: false, requires: ['session', 'verified'], after: [], addedAt: 20},
      {id: 'new4', cost: 2, weight: 1, mandatory: false, requires: ['session'], after: ['c1'], addedAt: 25},
    ];
    const faultSchedule = [];
    for (let cyc = 0; cyc < nCycles; cyc++) {
      const f = new Set();
      if (faultMode === 'blocking') {
        if (rng() < 0.25) { f.add('c1'); if (rng() < 0.75) f.add('c2'); }
        if (rng() < 0.15) f.add('c3');
        if (rng() < 0.10) f.add('c4');
        if (rng() < 0.08) f.add('c5');
      } else {
        if (rng() < 0.12) f.add('c1');
        if (rng() < 0.28) f.add('c2');
        if (rng() < 0.16) f.add('c3');
        if (rng() < 0.14) f.add('c4');
        if (rng() < 0.09) f.add('c5');
      }
      if (cyc >= 10 && cyc < 22 && rng() < 0.55) f.add('new1');
      if (cyc >= 15 && cyc < 28 && rng() < 0.50) f.add('new2');
      if (cyc >= 20 && cyc < 35 && rng() < 0.45) f.add('new3');
      if (cyc >= 25 && cyc < 40 && rng() < 0.50) f.add('new4');
      faultSchedule.push(f);
    }

    const budget = 7;
    for (const method of methods) {
      let history = {
        health: {runs: 10, failures: 0, recent: Array(10).fill(0), lastCycle: -1},
        c1: {runs: 10, failures: faultMode === 'blocking' ? 3 : 1, recent: faultMode === 'blocking' ? [0,0,1,0,0,1,0,0,1,0] : [0,0,0,0,1,0,0,0,0,0], lastCycle: -1},
        c2: {runs: 10, failures: 3, recent: [0,0,1,0,0,1,0,0,1,0], lastCycle: -1},
        c3: {runs: 10, failures: 2, recent: [0,1,0,0,0,1,0,0,0,0], lastCycle: -1},
        c4: {runs: 10, failures: 1, recent: [0,0,0,0,1,0,0,0,0,0], lastCycle: -1},
        c5: {runs: 10, failures: 1, recent: [0,0,0,0,0,0,0,1,0,0], lastCycle: -1},
      };
      for (let cyc = 0; cyc < nCycles; cyc++) {
        const checks = baseChecks.filter(c => c.addedAt <= cyc);
        const failing = faultSchedule[cyc];
        const exec = async (t, {kind}) => kind === 'setup' ? {status: 'passed'} : {status: failing.has(t.id) ? 'failed' : 'passed', stateUnchanged: true};
        const t0 = performance.now();
        let res;
        if (method === 'joint-bnb') res = await executeJointBnB({actions, checks, budget, history, execute: exec, currentCycle: cyc});
        else if (method === 'joint-bnb-dep') res = await executeJointBnBDep({actions, checks, budget, history, execute: exec, currentCycle: cyc, lambda: 1.0});
        else if (method === 'joint-bnb-dep-ucb') res = await executeJointBnBDep({actions, checks, budget, history, execute: exec, currentCycle: cyc, lambda: 1.0, exploreMode: 'ucb', exploreWeight: 0.12, method});
        else if (method === 'canonical') res = await executeJoint({actions, checks, budget, history, mode: 'canonical', execute: exec});
        else {
          const fn = {'retecs-like': planRetecsLike, 'rocket-cost': planRocketCost, 'knapsack-dep': planKnapsackFlat, 'beam-joint': o => planBeamJoint({...o, beamWidth: 32})}[method];
          res = await executePlanner({method, plannerFn: fn, actions, checks, budget, history, execute: exec, currentCycle: cyc});
        }
        stats[method].ms += performance.now() - t0;
        stats[method].util += res.summary.weightedUtility;
        const ran = new Set(res.events.filter(e => e.kind === 'check').map(e => e.id));
        stats[method].exec += ran.size;
        history = res.historyAfter;
        for (const c of checks) {
          const isNew = c.id.startsWith('new');
          if (failing.has(c.id)) {
            stats[method].tot++;
            if (isNew) stats[method].newTot++;
            if (ran.has(c.id)) {
              stats[method].det++;
              if (isNew) stats[method].newDet++;
            }
          }
        }
      }
    }
  }
  console.log(`\n=== ${name} (${nSeeds} seeds x ${nCycles} cycles) ===`);
  const rows = methods.map(m => ({
    method: m,
    detected: `${stats[m].det}/${stats[m].tot}`,
    detPct: +((stats[m].det / stats[m].tot) * 100).toFixed(1),
    newDet: `${stats[m].newDet}/${stats[m].newTot}`,
    newPct: +((stats[m].newDet / stats[m].newTot) * 100).toFixed(1),
    avgExec: +(stats[m].exec / (nSeeds * nCycles)).toFixed(2),
    totalUtil: +stats[m].util.toFixed(1),
    ms: +stats[m].ms.toFixed(1),
  }));
  console.table(rows);
  return rows;
}

const rA = await runCISuite('Suite A: Correlated blocking faults (parent c1 fails -> c2 blocked)', 'blocking', 20, 60);
const rB = await runCISuite('Suite B: Mixed realistic faults (c2 fails independently too)', 'mixed', 20, 60);

function makeScalableSuite(seed, nChecks) {
  const rng = mulberry32(seed);
  const actions = [
    {id: 'login-basic', cost: 1, provides: ['auth'], invalidates: ['verified']},
    {id: 'login-full', cost: 3, provides: ['auth', 'verified'], invalidates: []},
    {id: 'fill-cart', cost: 2, requires: ['auth'], provides: ['cart'], invalidates: []},
    {id: 'bundle-checkout', cost: 4, provides: ['auth', 'verified', 'cart', 'coupon'], invalidates: []},
  ];
  const checks = [{id: 'c0', cost: 1, weight: 2, mandatory: true, requires: [], after: []}];
  for (let i = 1; i < nChecks; i++) {
    const bucket = i % 4;
    const req = bucket === 0 ? ['auth'] : bucket === 1 ? ['auth', 'verified'] : bucket === 2 ? ['auth', 'cart'] : ['auth', 'cart', 'coupon'];
    const after = i === 1 ? ['c0'] : (rng() < 0.35 ? [`c${Math.max(1, i - 1 - Math.floor(rng() * 3))}`] : []);
    checks.push({id: `c${i}`, cost: 1 + (i % 3 === 0 ? 1 : 0), weight: 1 + (i % 3), mandatory: false, requires: req, after});
  }
  const history = {};
  for (const t of checks) {
    if (rng() < 0.65) {
      const runs = 4;
      const recent = Array.from({length: runs}, () => (rng() < 0.3 ? 1 : 0));
      history[t.id] = {runs, failures: recent.reduce((a, b) => a + b, 0), recent, lastCycle: Math.floor(rng() * 8)};
    }
  }
  const budget = Math.floor(nChecks * 0.75) + 4;
  return {actions, checks, history, budget};
}

console.log('\n=== Extended Scalability Check (n=12, 16, 20, 24; 10 seeds each) ===');
const extRows = [];
for (const n of [12, 16, 20, 24]) {
  const row = {checks: n};
  for (const m of ['joint', 'joint-bnb', 'beam-joint', 'retecs-like', 'rocket-cost', 'knapsack-dep']) {
    let ok = 0, ms = 0, u = 0;
    for (let s = 1; s <= 10; s++) {
      const suite = makeScalableSuite(n * 1000 + s * 31, n);
      const t0 = performance.now();
      try {
        let p;
        if (m === 'joint') p = planJoint({...suite, mode: 'joint', maxStates: 100000});
        else if (m === 'joint-bnb') p = planJointBnB({...suite, maxStates: 100000});
        else if (m === 'beam-joint') p = planBeamJoint({...suite, beamWidth: 32});
        else if (m === 'retecs-like') p = planRetecsLike(suite);
        else if (m === 'rocket-cost') p = planRocketCost(suite);
        else if (m === 'knapsack-dep') p = planKnapsackFlat(suite);
        ms += performance.now() - t0;
        u += p.value;
        ok++;
      } catch { /* cap */ }
    }
    row[m] = ok ? `${(ms / ok).toFixed(2)}ms / u=${(u / ok).toFixed(2)} (${ok}/10)` : 'LIMIT';
  }
  extRows.push(row);
}
console.table(extRows);

await writeFile(new URL('../results/results-deprisk.json', import.meta.url), JSON.stringify({createdAt: new Date().toISOString(), suiteA_blocking: rA, suiteB_mixed: rB, scalability_ext: extRows}, null, 2) + '\n');
console.log('Saved results to results/results-deprisk.json');
