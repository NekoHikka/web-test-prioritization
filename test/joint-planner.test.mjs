import test from 'node:test';
import assert from 'node:assert/strict';
import {planJoint,executeJoint} from '../src/joint-planner.mjs';
import {runJointDemo} from '../src/joint-demo.mjs';

const actions=[{id:'basic',cost:1,provides:['session'],invalidates:['verified']},{id:'full',cost:3,provides:['session','verified']}];
const checks=[{id:'profile',cost:1,requires:['session']},{id:'secure',cost:1,requires:['session','verified'],after:['profile']}];
test('external IDs matching Object prototype names keep their own history across cycles',async()=>{
  for(const id of ['toString','valueOf','hasOwnProperty']){
    const input={actions:[],checks:[{id,cost:1}],budget:1,execute:async()=>({status:'passed'})};
    const first=await executeJoint(input);assert.equal(first.historyAfter[id].runs,1);assert.equal(first.summary.weightedUtility,.5);
    const second=await executeJoint({...input,history:first.historyAfter});assert.equal(second.historyAfter[id].runs,2);assert.equal(second.summary.weightedUtility,.25);
  }
});
test('history rejects more recent successes than the total number of successes',()=>{
  for(const history of [
    {runs:1,failures:1,recent:[0]},
    {runs:5,failures:4,recent:[0,0]},
  ])assert.throws(()=>planJoint({actions:[],checks:[{id:'check',cost:1}],budget:1,history:{check:history}}),/history/);
});
test('partial recent history accepts older successes and failures and preserves totals',async()=>{
  const history={check:{runs:10,failures:4,recent:[1,0,1,0]}};
  const result=await executeJoint({actions:[],checks:[{id:'check',cost:1}],budget:1,history,execute:async()=>({status:'passed'})});
  assert.equal(result.summary.executed,1);
  assert.deepEqual(result.historyBefore,history);
  assert.deepEqual(result.historyAfter.check,{runs:11,failures:4,recent:[1,0,1,0,0]});
});
test('joint preparation fits two checks in five units; canonical preparation cannot',()=>{
  const input={actions,checks,budget:5};
  const joint=planJoint(input),canonical=planJoint({...input,mode:'canonical'});
  assert.equal(joint.value,1);assert.equal(canonical.value,.5);
  assert.deepEqual(joint.path.map(x=>x.id),['full','profile','secure']);
  assert.equal(planJoint({...input,budget:6,mode:'canonical'}).cost,6);
});
test('mandatory chain reserves richer preparation; insufficient budget spends nothing',async()=>{
  const required=checks.map(t=>({...t,mandatory:true}));
  const good=await executeJoint({actions,checks:required,budget:5,execute:async()=>({status:'passed'})});
  assert.equal(good.status,'critical-passed');assert.equal(good.spent,5);
  const bad=await executeJoint({actions,checks:required,budget:4,execute:async()=>assert.fail('Must not execute')});
  assert.equal(bad.events.length,0);assert.equal(bad.initialPlan.feasible,false);
});
test('setup failure invalidates facts and replans; skipped checks never acquire history',async()=>{
  const r=await executeJoint({actions,checks,budget:9,execute:async t=>({status:t.id==='full'?'failed':'passed'})});
  assert.equal(r.events.filter(e=>e.id==='full').length,1);
  assert.deepEqual(r.events.find(e=>e.id==='full').factsAfter,[]);
  assert.equal(r.historyAfter.secure,undefined);assert.equal(r.historyAfter.profile.runs,1);
});
test('failed critical check blocks all optional work even if independent',async()=>{
  const r=await executeJoint({actions:[],checks:[{id:'health',cost:1,mandatory:true},{id:'public',cost:1}],budget:4,execute:async()=>({status:'failed',stateUnchanged:true})});
  assert.deepEqual(r.events.map(e=>e.id),['health']);assert.equal(r.status,'critical-unverified');
});
test('read-only failure preserves facts but failed after dependency cannot be satisfied',async()=>{
  const r=await executeJoint({actions,checks,budget:10,execute:async()=>({status:'failed',stateUnchanged:true})});
  assert.equal(r.summary.executed,0);
  const r2=await executeJoint({actions:[],checks,initialFacts:['session','verified'],budget:4,execute:async()=>({status:'failed',stateUnchanged:true})});
  assert.deepEqual(r2.facts,['session','verified']);assert.equal(r2.summary.executed,1);assert.equal(r2.historyAfter.secure,undefined);
});
test('metadata, history and search limit are validated rather than silently claiming an optimum',()=>{
  assert.throws(()=>planJoint({actions,checks,budget:5,maxStates:1}),/not certified/);
  assert.throws(()=>planJoint({actions:[],checks:[{id:'a',cost:1,after:['a']}],budget:2}),/cycle/);
  assert.throws(()=>planJoint({actions:[],checks:[{id:'__proto__',cost:1}],budget:2}),/ID/);
  assert.throws(()=>planJoint({actions,checks,budget:5,history:{profile:{runs:0,failures:1,recent:[]}}}),/history/);
});
test('independent exhaustive action enumeration agrees on 80 small random problems',()=>{
  let seed=707;const rand=()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/2**32);
  for(let trial=0;trial<80;trial++){
    const aa=[{id:'a',cost:1+Math.floor(rand()*2),provides:['x'],invalidates:rand()<.5?['y']:[]},{id:'b',cost:1+Math.floor(rand()*2),provides:['x','y']}];
    const cc=Array.from({length:3},(_,i)=>({id:'c'+i,cost:1+Math.floor(rand()*2),weight:1+Math.floor(rand()*4),requires:rand()<.5?['x']:['y'],invalidates:rand()<.3?['x']:[],after:i&&rand()<.3?['c0']:[],mandatory:i===0&&trial%3===0}));
    const budget=3+Math.floor(rand()*4);let best=null;
    function enumerate(state,done,cost,value){
      const requiredDone=cc.filter(t=>t.mandatory).every(t=>done.has(t.id));
      if(requiredDone&&(!best||value>best.value||value===best.value&&cost<best.cost))best={value,cost};
      for(const t of [...aa,...cc]){
        const check=cc.includes(t);
        if(cost+t.cost>budget||done.has(t.id)||(t.requires??[]).some(f=>!state.has(f))||(t.after??[]).some(id=>!done.has(id))||check&&!requiredDone&&!t.mandatory)continue;
        const next=new Set(state);for(const f of t.invalidates??[])next.delete(f);for(const f of t.provides??[])next.add(f);
        enumerate(next,check?new Set([...done,t.id]):done,cost+t.cost,value+(check?t.weight*.5:0));
      }
    }
    enumerate(new Set(),new Set(),0,0);
    const plan=planJoint({actions:aa,checks:cc,budget});assert.equal(plan.feasible,!!best);
    if(best){assert.equal(plan.value,best.value);assert.equal(plan.cost,best.cost);}
    const restricted=planJoint({actions:aa,checks:cc,budget,mode:'canonical'});
    if(restricted.feasible){assert.ok(plan.feasible);assert.ok(plan.value+1e-9>=restricted.value);}
  }
});
test('HTTP setup is reused, real assertions detect injected faults without future leakage',async()=>{
  const good=await runJointDemo({budget:6,historyLevel:'none'}),bad=await runJointDemo({budget:6,historyLevel:'none',fault:'audit'}),old=await runJointDemo({budget:6,historyLevel:'none',method:'canonical'});
  assert.equal(good.invalidExecutions,0);assert.equal(bad.invalidExecutions,0);
  assert.ok(good.summary.weightedUtility>old.summary.weightedUtility);assert.equal(bad.detected,true);
  const prefix=r=>r.events.slice(0,r.events.findIndex(e=>e.id==='audit')+1).map(e=>e.id);
  assert.deepEqual(prefix(good),prefix(bad));
});
test('logout clears actual service state; no stale facts start a request',async()=>{
  const r=await runJointDemo({family:'destructive',budget:20});
  assert.deepEqual(r.events.find(e=>e.id==='logout').factsAfter,[]);assert.equal(r.invalidExecutions,0);assert.equal(r.summary.executed,6);
});
