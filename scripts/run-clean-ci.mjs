import {writeFile} from 'node:fs/promises';
import {performance} from 'node:perf_hooks';
import {executeJoint} from '../src/joint-planner.mjs';
import {executeJointBnB} from '../src/joint-v2.mjs';
import {planRetecsLike, planRocketCost, planKnapsackFlat, planBeamJoint, executePlanner} from '../src/competitors.mjs';

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

async function runCleanCI(name, faultMode, nSeeds = 20, nCycles = 60) {
  const methods = ['joint-bnb', 'joint-bnb-ucb', 'canonical', 'retecs-like', 'rocket-cost', 'knapsack-dep', 'beam-joint'];
  const stats = Object.fromEntries(methods.map(m => [m, {det: 0, tot: 0, newDet: 0, newTot: 0, util: 0, exec: 0, ms: 0, prep: 0}]));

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
        else if (method === 'joint-bnb-ucb') res = await executeJointBnB({actions, checks, budget, history, execute: exec, currentCycle: cyc, exploreMode: 'ucb', exploreWeight: 0.12});
        else if (method === 'canonical') res = await executeJoint({actions, checks, budget, history, mode: 'canonical', execute: exec});
        else {
          const fn = {'retecs-like': planRetecsLike, 'rocket-cost': planRocketCost, 'knapsack-dep': planKnapsackFlat, 'beam-joint': o => planBeamJoint({...o, beamWidth: 32})}[method];
          res = await executePlanner({method, plannerFn: fn, actions, checks, budget, history, execute: exec, currentCycle: cyc});
        }
        stats[method].ms += performance.now() - t0;
        stats[method].util += res.summary.weightedUtility;
        stats[method].prep += res.summary.preparationCost ?? 0;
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
  console.log(`\n=== ${name} ===`);
  console.table(rows);
  return rows;
}

const A = await runCleanCI('Suite A: Blocking faults (c1 fails -> c2 blocked)', 'blocking', 20, 60);
const B = await runCleanCI('Suite B: Mixed realistic faults (c2 fails independently)', 'mixed', 20, 60);
await writeFile(new URL('../results/results-clean-ci.json', import.meta.url), JSON.stringify({createdAt: new Date().toISOString(), suiteA_blocking: A, suiteB_mixed: B}, null, 2) + '\n');
console.log('Saved results to results/results-clean-ci.json');
