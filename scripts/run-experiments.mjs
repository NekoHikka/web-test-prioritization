import {writeFile, readFile} from 'node:fs/promises';
import {performance} from 'node:perf_hooks';
import {planJoint, executeJoint} from '../src/joint-planner.mjs';
import {executeStateAware} from '../src/state-aware.mjs';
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

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function makeDemoExecutor(family, fault) {
  let session = false, verified = false, cart = [];
  return async (t, {kind}) => {
    const id = t.id;
    let ok = true, body = {ok: true};
    if (id === 'prepare-basic') { session = true; verified = false; cart = []; }
    else if (id === 'prepare-full') { session = true; verified = true; cart = [{price: 5, quantity: 2}, {price: 3, quantity: 1}]; }
    else if (id === 'logout') { if (!session) ok = false; else { session = false; verified = false; cart = []; } }
    else if (id === 'health') body = {service: 'ready'};
    else if (['overview', 'total', 'settings', 'audit'].includes(id)) {
      if (family !== 'independent' && !session) ok = false;
      else if (family !== 'independent' && ['total', 'audit'].includes(id) && (family === 'cart' ? !cart.length : !verified)) ok = false;
      if (id === 'overview') body = {user: fault === id ? 'wrong-user' : 'student'};
      if (id === 'settings') body = {language: fault === id ? 'en' : 'uk'};
      if (id === 'total') body = {amount: (family === 'cart' ? cart.reduce((s, x) => s + x.price * x.quantity, 0) : 13) + (fault === id ? 1 : 0)};
      if (id === 'audit') body = {count: (family === 'cart' ? cart.reduce((s, x) => s + x.quantity, 0) : 3) + (fault === id ? 1 : 0)};
    }
    const expected = {health: () => body.service === 'ready', overview: () => body.user === 'student', settings: () => body.language === 'uk', total: () => body.amount === 13, audit: () => body.count === 3};
    const passed = ok && (expected[id]?.() ?? body.ok === true);
    return {status: passed ? 'passed' : 'failed', stateUnchanged: ok && kind === 'check' && id !== 'logout'};
  };
}

function buildDemoHistory(profile, historyLevel) {
  const history = {};
  for (const [i, t] of profile.checks.entries()) {
    if (historyLevel === 'full' || (historyLevel === 'partial' && i % 2 === 0)) {
      history[t.id] = {runs: 4, failures: 1, recent: [0, 0, 1, 0]};
    }
  }
  return history;
}

const ALL_METHODS = [
  'joint',
  'joint-bnb',
  'canonical',
  'state-aware',
  'state-greedy',
  'retecs-like',
  'rocket-cost',
  'knapsack-dep',
  'beam-joint',
];

async function runMethod(method, {actions, checks, budget, history, execute, currentCycle = 0, dynamicCorrelation = null}) {
  if (method === 'joint' || method === 'canonical') {
    return executeJoint({actions, checks, budget, history, mode: method, execute});
  }
  if (method === 'joint-bnb') {
    return executeJointBnB({actions, checks, budget, history, execute, currentCycle});
  }
  if (method === 'state-aware' || method === 'state-greedy') {
    return executeStateAware({actions, checks, budget, history, method, execute});
  }
  const map = {
    'retecs-like': planRetecsLike,
    'rocket-cost': planRocketCost,
    'knapsack-dep': planKnapsackFlat,
    'beam-joint': o => planBeamJoint({...o, beamWidth: 32}),
  };
  return executePlanner({method, plannerFn: map[method], actions, checks, budget, history, execute, currentCycle, dynamicCorrelation});
}

function generateRandomSuite(seed, nChecks, nActions = 4) {
  const rng = mulberry32(seed);
  const facts = ['f0', 'f1', 'f2', 'f3', 'f4'].slice(0, Math.min(5, Math.max(2, nActions)));
  const actions = [];
  actions.push({id: 'a0', cost: 1, provides: [facts[0]], invalidates: facts.slice(1).filter(() => rng() < 0.5)});
  for (let i = 1; i < nActions; i++) {
    const prov = facts.filter((_, idx) => idx === (i % facts.length) || rng() < 0.45);
    if (!prov.length) prov.push(facts[i % facts.length]);
    const inv = facts.filter(f => !prov.includes(f) && rng() < 0.25);
    const req = i >= 2 && rng() < 0.3 ? [facts[0]] : [];
    actions.push({
      id: `a${i}`,
      cost: 1 + Math.floor(rng() * 4),
      requires: req,
      provides: prov,
      invalidates: inv,
    });
  }
  const checks = [];
  for (let i = 0; i < nChecks; i++) {
    const mandatory = i === 0;
    const req = i === 0 ? [] : facts.filter(() => rng() < 0.35).slice(0, 2);
    const after = [];
    if (i > 0 && rng() < 0.45) {
      after.push(`c${Math.floor(rng() * i)}`);
    }
    const inv = i > 0 && rng() < 0.12 ? [facts[Math.floor(rng() * facts.length)]] : [];
    checks.push({
      id: `c${i}`,
      cost: 1 + Math.floor(rng() * 3),
      weight: 1 + Math.floor(rng() * 4),
      mandatory,
      requires: req,
      after,
      invalidates: inv,
    });
  }
  const history = {};
  for (const t of checks) {
    if (rng() < 0.7) {
      const runs = 1 + Math.floor(rng() * 8);
      const recent = Array.from({length: runs}, () => (rng() < 0.35 ? 1 : 0));
      const failures = recent.reduce((a, b) => a + b, 0);
      history[t.id] = {runs, failures, recent, lastCycle: Math.floor(rng() * 10)};
    }
  }
  const totalCheckCost = checks.reduce((s, c) => s + c.cost, 0);
  const budget = Math.max(4, Math.floor(totalCheckCost * (0.45 + rng() * 0.45)));
  return {actions, checks, history, budget};
}

console.log('1) Checking exact equivalence of joint-bnb vs original joint...');
let eqTested = 0, eqMatched = 0, eqFailures = [];
let sumOrigStates = 0, sumBnbStates = 0, sumOrigMs = 0, sumBnbMs = 0;
for (let seed = 1; seed <= 250; seed++) {
  const nChecks = 4 + (seed % 5);
  const nActions = 2 + (seed % 4);
  const s = generateRandomSuite(seed * 97 + 13, nChecks, nActions);
  let r0, r1;
  const t0 = performance.now();
  try {
    r0 = planJoint({...s, mode: 'joint', maxStates: 100000});
  } catch {
    continue;
  }
  sumOrigMs += performance.now() - t0;
  const t1 = performance.now();
  r1 = planJointBnB({...s, maxStates: 100000});
  sumBnbMs += performance.now() - t1;
  eqTested++;
  sumOrigStates += r0.expanded;
  sumBnbStates += r1.expanded;
  const ok = r0.feasible === r1.feasible &&
    (!r0.feasible || (Math.abs(r0.value - r1.value) <= EPS && Math.abs(r0.cost - r1.cost) <= EPS));
  if (ok) eqMatched++;
  else eqFailures.push({seed, r0: {f: r0.feasible, v: r0.value, c: r0.cost}, r1: {f: r1.feasible, v: r1.value, c: r1.cost}});
}
console.log(`   Matched: ${eqMatched}/${eqTested} | States: orig=${sumOrigStates} vs bnb=${sumBnbStates} (${((1 - sumBnbStates / sumOrigStates) * 100).toFixed(1)}% fewer) | Time: orig=${sumOrigMs.toFixed(1)}ms vs bnb=${sumBnbMs.toFixed(1)}ms (${(sumOrigMs / sumBnbMs).toFixed(2)}x speedup)`);
if (eqFailures.length) {
  console.log('   MISMATCHES:', eqFailures.slice(0, 5));
  process.exit(1);
}

console.log('2) Benchmarking 144 healthy inputs (2 warmup + 9 measured rounds)...');
const healthyInputs = [];
for (const family of JOINT_FAMILIES) {
  for (const price of ['normal', 'expensive']) {
    for (const historyLevel of ['none', 'partial', 'full']) {
      for (const budget of [3, 5, 7, 9, 12, 20]) {
        const profile = jointProfile(family, price);
        healthyInputs.push({family, price, historyLevel, budget, ...profile, history: buildDemoHistory(profile, historyLevel)});
      }
    }
  }
}

const b1Stats = Object.fromEntries(ALL_METHODS.map(m => [m, {roundMs: [], utility: 0, executed: 0, prepCost: 0, states: 0}]));
const noopExec = async () => ({status: 'passed', stateUnchanged: true});

for (let round = -2; round < 9; round++) {
  const rotated = [...ALL_METHODS.slice((round + 9) % ALL_METHODS.length), ...ALL_METHODS.slice(0, (round + 9) % ALL_METHODS.length)];
  for (const method of rotated) {
    const t0 = performance.now();
    let util = 0, exec = 0, prep = 0, states = 0;
    for (const inp of healthyInputs) {
      const r = await runMethod(method, {...inp, execute: noopExec});
      util += r.summary.weightedUtility;
      exec += r.summary.executed;
      prep += r.summary.preparationCost;
      states += r.summary.searchStates;
    }
    const elapsed = performance.now() - t0;
    if (round >= 0) {
      b1Stats[method].roundMs.push(elapsed);
      if (round === 0) {
        b1Stats[method].utility = util;
        b1Stats[method].executed = exec;
        b1Stats[method].prepCost = prep;
        b1Stats[method].states = states;
      }
    }
  }
}
const b1Summary = ALL_METHODS.map(m => ({
  method: m,
  medianMs: +median(b1Stats[m].roundMs).toFixed(3),
  utility: +b1Stats[m].utility.toFixed(3),
  executed: b1Stats[m].executed,
  prepCost: b1Stats[m].prepCost,
  states: b1Stats[m].states,
}));
console.table(b1Summary);

console.log('3) Running 720-case fault-injection grid across 9 methods (6480 runs)...');
const b2Stats = {};
for (const m of ALL_METHODS) {
  b2Stats[m] = {runs: 0, utility: 0, detected: 0, faultyRuns: 0, prepCost: 0, executed: 0, planningMs: 0, states: 0};
}
const b2ByCase = new Map();
for (const family of JOINT_FAMILIES) {
  for (const price of ['normal', 'expensive']) {
    for (const historyLevel of ['none', 'partial', 'full']) {
      for (const budget of [3, 5, 7, 9, 12, 20]) {
        for (const fault of [null, 'overview', 'total', 'settings', 'audit']) {
          const profile = jointProfile(family, price);
          const history = buildDemoHistory(profile, historyLevel);
          const caseId = JSON.stringify([family, price, historyLevel, budget, fault]);
          const row = {};
          for (const method of ALL_METHODS) {
            const r = await runMethod(method, {...profile, budget, history, execute: makeDemoExecutor(family, fault)});
            const detected = r.events.some(e => e.id === fault && e.status === 'failed');
            const st = b2Stats[method];
            st.runs++;
            st.utility += r.summary.weightedUtility;
            st.detected += Number(detected);
            st.faultyRuns += Number(fault !== null);
            st.prepCost += r.summary.preparationCost;
            st.executed += r.summary.executed;
            st.planningMs += r.summary.planningMs;
            st.states += r.summary.searchStates;
            row[method] = {utility: r.summary.weightedUtility, detected};
          }
          b2ByCase.set(caseId, row);
        }
      }
    }
  }
}

const refJson = JSON.parse(await readFile(new URL('../results/joint-validation.json', import.meta.url), 'utf8'));
const refJoint = refJson.summary.byMethod.joint;
const refCanon = refJson.summary.byMethod.canonical;
console.log(`   Cross-check vs joint-validation.json: joint util diff=${Math.abs(b2Stats.joint.utility - refJoint.utility).toFixed(9)}, detected=${b2Stats.joint.detected}/${refJoint.detected}; canonical util diff=${Math.abs(b2Stats.canonical.utility - refCanon.utility).toFixed(9)}, detected=${b2Stats.canonical.detected}/${refCanon.detected}`);

const b2PairsVsJoint = {};
for (const m of ALL_METHODS) {
  if (m === 'joint') continue;
  let uw = 0, ut = 0, ul = 0, dw = 0, dt = 0, dl = 0;
  for (const row of b2ByCase.values()) {
    const du = row.joint.utility - row[m].utility;
    if (du > EPS) uw++; else if (du < -EPS) ul++; else ut++;
    const dd = Number(row.joint.detected) - Number(row[m].detected);
    if (dd > 0) dw++; else if (dd < 0) dl++; else dt++;
  }
  b2PairsVsJoint[m] = {utility: `${uw}/${ut}/${ul}`, detection: `${dw}/${dt}/${dl}`};
}
const b2Table = ALL_METHODS.map(m => ({
  method: m,
  utility: +b2Stats[m].utility.toFixed(3),
  vsJointPct: +(((b2Stats[m].utility / b2Stats.joint.utility) - 1) * 100).toFixed(2),
  detected: `${b2Stats[m].detected}/${b2Stats[m].faultyRuns}`,
  prepCost: b2Stats[m].prepCost,
  states: b2Stats[m].states,
  wltVsJointUtil: b2PairsVsJoint[m]?.utility ?? '-',
  wltVsJointDet: b2PairsVsJoint[m]?.detection ?? '-',
}));
console.table(b2Table);

console.log('4) Running scalability benchmark (8..18 checks, competing setup actions)...');
function makeScalableSuite(seed, nChecks) {
  const rng = mulberry32(seed);
  const facts = ['auth', 'verified', 'cart', 'coupon'];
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
    checks.push({
      id: `c${i}`,
      cost: 1 + (i % 3 === 0 ? 1 : 0),
      weight: 1 + (i % 3),
      mandatory: false,
      requires: req,
      after,
    });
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

const scaleMethods = ['joint', 'joint-bnb', 'canonical', 'beam-joint', 'retecs-like', 'rocket-cost', 'knapsack-dep'];
const scaleResults = [];
for (const n of [8, 10, 12, 14, 16, 18]) {
  const row = {checks: n};
  for (const m of scaleMethods) {
    let solved = 0, totalMs = 0, totalUtil = 0, totalStates = 0;
    for (let s = 1; s <= 10; s++) {
      const suite = makeScalableSuite(n * 1000 + s * 31, n);
      const t0 = performance.now();
      try {
        let p;
        if (m === 'joint') p = planJoint({...suite, mode: 'joint', maxStates: 100000});
        else if (m === 'canonical') p = planJoint({...suite, mode: 'canonical', maxStates: 100000});
        else if (m === 'joint-bnb') p = planJointBnB({...suite, maxStates: 100000});
        else if (m === 'beam-joint') p = planBeamJoint({...suite, beamWidth: 32});
        else if (m === 'retecs-like') p = planRetecsLike(suite);
        else if (m === 'rocket-cost') p = planRocketCost(suite);
        else if (m === 'knapsack-dep') p = planKnapsackFlat(suite);
        totalMs += performance.now() - t0;
        totalUtil += p.value;
        totalStates += p.expanded ?? 0;
        solved++;
      } catch {
      }
    }
    row[m] = solved ? `${(totalMs / solved).toFixed(2)}ms / u=${(totalUtil / solved).toFixed(2)} (${solved}/10)` : 'LIMIT';
  }
  scaleResults.push(row);
}
console.table(scaleResults);

const bnbAblation = [];
for (const n of [8, 10, 12]) {
  const configs = [
    ['joint (orig)', s => planJoint({...s, mode: 'joint', maxStates: 100000})],
    ['bnb-bitmask-only', s => planJointBnB({...s, useDominance: false, useBound: false, useRelevantActions: false, useWarmStart: false})],
    ['bnb+dom', s => planJointBnB({...s, useDominance: true, useBound: false, useRelevantActions: true, useWarmStart: false})],
    ['bnb+bound+warm', s => planJointBnB({...s, useDominance: false, useBound: true, useRelevantActions: true, useWarmStart: true})],
    ['bnb-full', s => planJointBnB({...s, useDominance: true, useBound: true, useRelevantActions: true, useWarmStart: true})],
  ];
  for (const [label, fn] of configs) {
    let ms = 0, st = 0, val = 0, ok = 0;
    for (let s = 1; s <= 10; s++) {
      const suite = makeScalableSuite(n * 1000 + s * 31, n);
      const t0 = performance.now();
      try {
        const p = fn(suite);
        ms += performance.now() - t0;
        st += p.expanded;
        val += p.value;
        ok++;
      } catch { /* cap */ }
    }
    bnbAblation.push({n, config: label, solved: `${ok}/10`, avgMs: ok ? +(ms / ok).toFixed(3) : null, avgStates: ok ? Math.round(st / ok) : null, avgVal: ok ? +(val / ok).toFixed(3) : null});
  }
}
console.log('4b) Ablation of exact joint-bnb speedups (n=8,10,12):');
console.table(bnbAblation);

console.log('5) Running multi-cycle CI (60 cycles × 10 seeds, new tests + correlated faults)...');
const ciMethods = ['joint-bnb', 'joint-bnb-staleness', 'joint-bnb-ucb', 'canonical', 'retecs-like', 'rocket-cost', 'knapsack-dep', 'beam-joint', 'joint-bnb-corr'];
const ciStats = Object.fromEntries(ciMethods.map(m => [m, {detected: 0, totalFaults: 0, executed: 0, maxStarve: 0, avgMaxStarve: 0, newTestDet: 0, newTestFaults: 0, ms: 0}]));

for (let seed = 1; seed <= 10; seed++) {
  const rng = mulberry32(seed * 733 + 17);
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
  for (let cyc = 0; cyc < 60; cyc++) {
    const failing = new Set();
    if (rng() < 0.25) { failing.add('c1'); if (rng() < 0.75) failing.add('c2'); }
    if (rng() < 0.15) failing.add('c3');
    if (cyc >= 10 && cyc < 22 && rng() < 0.6) { failing.add('new1'); if (rng() < 0.7) failing.add('c4'); }
    if (cyc >= 15 && cyc < 28 && rng() < 0.5) { failing.add('new2'); if (rng() < 0.7) failing.add('c3'); }
    if (cyc >= 20 && cyc < 35 && rng() < 0.45) failing.add('new3');
    if (cyc >= 25 && cyc < 40 && rng() < 0.5) failing.add('new4');
    if (rng() < 0.1) failing.add('c4');
    if (rng() < 0.08) failing.add('c5');
    faultSchedule.push(failing);
  }
  const corrMatrix = {
    c1: {c2: 0.75}, c2: {c1: 0.75},
    c4: {new1: 0.70}, new1: {c4: 0.70},
    c3: {new2: 0.70}, new2: {c3: 0.70},
  };
  const budget = 7;

  for (const method of ciMethods) {
    let history = {
      health: {runs: 10, failures: 0, recent: Array(10).fill(0), lastCycle: -1},
      c1: {runs: 10, failures: 3, recent: [0, 0, 1, 0, 0, 1, 0, 0, 1, 0], lastCycle: -1},
      c2: {runs: 10, failures: 3, recent: [0, 0, 1, 0, 0, 1, 0, 0, 1, 0], lastCycle: -1},
      c3: {runs: 10, failures: 2, recent: [0, 1, 0, 0, 0, 1, 0, 0, 0, 0], lastCycle: -1},
      c4: {runs: 10, failures: 1, recent: [0, 0, 0, 0, 1, 0, 0, 0, 0, 0], lastCycle: -1},
      c5: {runs: 10, failures: 1, recent: [0, 0, 0, 0, 0, 0, 0, 1, 0, 0], lastCycle: -1},
    };
    const lastSeen = {};
    let seedMaxStarve = 0;

    for (let cyc = 0; cyc < 60; cyc++) {
      const checks = baseChecks.filter(c => c.addedAt <= cyc);
      const failing = faultSchedule[cyc];
      const exec = async (t, {kind}) => {
        if (kind === 'setup') return {status: 'passed'};
        return {status: failing.has(t.id) ? 'failed' : 'passed', stateUnchanged: true};
      };
      const t0 = performance.now();
      let res;
      if (method === 'joint-bnb') res = await executeJointBnB({actions, checks, budget, history, execute: exec, currentCycle: cyc});
      else if (method === 'joint-bnb-staleness') res = await executeJointBnB({actions, checks, budget, history, execute: exec, currentCycle: cyc, exploreMode: 'staleness', exploreWeight: 0.25});
      else if (method === 'joint-bnb-ucb') res = await executeJointBnB({actions, checks, budget, history, execute: exec, currentCycle: cyc, exploreMode: 'ucb', exploreWeight: 0.12});
      else if (method === 'joint-bnb-corr') {
        res = await executePlanner({
          method,
          plannerFn: o => planJointBnB({...o, exploreMode: 'staleness', exploreWeight: 0.2}),
          actions, checks, budget, history, execute: exec, currentCycle: cyc, dynamicCorrelation: corrMatrix,
        });
      }
      else res = await runMethod(method, {actions, checks, budget, history, execute: exec, currentCycle: cyc});
      ciStats[method].ms += performance.now() - t0;

      history = res.historyAfter;
      const ranSet = new Set(res.events.filter(e => e.kind === 'check').map(e => e.id));
      ciStats[method].executed += ranSet.size;
      for (const c of checks) {
        const isNew = c.id.startsWith('new');
        if (failing.has(c.id)) {
          ciStats[method].totalFaults++;
          if (isNew) ciStats[method].newTestFaults++;
          if (ranSet.has(c.id)) {
            ciStats[method].detected++;
            if (isNew) ciStats[method].newTestDet++;
          }
        }
        if (ranSet.has(c.id)) lastSeen[c.id] = cyc;
        else {
          const gap = cyc - (lastSeen[c.id] ?? (c.addedAt - 1));
          if (gap > seedMaxStarve) seedMaxStarve = gap;
        }
      }
    }
    ciStats[method].maxStarve = Math.max(ciStats[method].maxStarve, seedMaxStarve);
    ciStats[method].avgMaxStarve += seedMaxStarve / 10;
  }
}

const ciTable = ciMethods.map(m => ({
  method: m,
  faultsDetected: `${ciStats[m].detected}/${ciStats[m].totalFaults}`,
  detRatePct: +((ciStats[m].detected / ciStats[m].totalFaults) * 100).toFixed(1),
  newTestDet: `${ciStats[m].newTestDet}/${ciStats[m].newTestFaults}`,
  newRatePct: +((ciStats[m].newTestDet / ciStats[m].newTestFaults) * 100).toFixed(1),
  avgMaxStarve: +ciStats[m].avgMaxStarve.toFixed(1),
  worstStarve: ciStats[m].maxStarve,
  totalMs: +ciStats[m].ms.toFixed(1),
}));
console.table(ciTable);

const out = {
  createdAt: new Date().toISOString(),
  equivalence: {eqTested, eqMatched, sumOrigStates, sumBnbStates, sumOrigMs, sumBnbMs},
  benchmark1_144_healthy: b1Summary,
  benchmark2_720_faults: {table: b2Table, pairsVsJoint: b2PairsVsJoint},
  benchmark3_scalability: scaleResults,
  benchmark3_ablation: bnbAblation,
  benchmark4_multicycle_ci: ciTable,
};
await writeFile(new URL('../results/results.json', import.meta.url), JSON.stringify(out, null, 2) + '\n');
console.log('\nSaved results to results/results.json');
