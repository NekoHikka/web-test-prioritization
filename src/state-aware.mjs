import {workflowRisk} from './constrained.mjs';

export const STATE_METHODS=['state-aware','state-greedy','isolated','reuse-fixed'];
export const STATE_LABELS={'state-aware':'Планування набору з урахуванням стану','state-greedy':'Актуальний стан, жадібний вибір','isolated':'Окрема ізоляція кожної перевірки','reuse-fixed':'Актуальний стан, фіксована вартість ранжування'};
const has=(state,requirements=[])=>requirements.every(x=>state.has(x));
export function transition(state,action){
  const next=new Set(state);
  for(const fact of action.invalidates??[])next.delete(fact);
  for(const fact of action.provides??[])next.add(fact);
  return next;
}
function validate(actions,checks){
  const ids=new Set();
  for(const t of [...actions,...checks]){
    if(typeof t.id!=='string'||!t.id||ids.has(t.id))throw Error('Invalid or duplicate ID');ids.add(t.id);
    if(!Number.isFinite(t.cost)||t.cost<=0)throw Error('Invalid cost');
    if(t.weight!==undefined&&(!Number.isFinite(t.weight)||t.weight<=0))throw Error('Invalid weight');
    for(const key of ['requires','provides','invalidates','after'])if(!Array.isArray(t[key]??[])||(t[key]??[]).some(x=>typeof x!=='string'))throw Error('Invalid fact metadata');
    if((t.provides??[]).some(x=>(t.invalidates??[]).includes(x)))throw Error('Contradictory effects');
  }
  const byId=new Map(checks.map(t=>[t.id,t])),visiting=new Set(),done=new Set();
  function visit(id){if(visiting.has(id))throw Error('Dependency cycle');if(done.has(id))return;const t=byId.get(id);if(!t)throw Error('Unknown check dependency');visiting.add(id);for(const dep of t.after??[])visit(dep);visiting.delete(id);done.add(id);}
  checks.forEach(t=>visit(t.id));
}
export function prepareState(actions,state,requirements){
  const queue=[{state:new Set(state),cost:0,path:[]}],best=new Map();
  const key=s=>JSON.stringify([...s].sort());
  while(queue.length){
    queue.sort((a,b)=>a.cost-b.cost);const item=queue.shift(),k=key(item.state);
    if(best.has(k)&&best.get(k)<=item.cost)continue;best.set(k,item.cost);
    if(best.size>4096)throw Error('Fixture state space exceeds 4096 states');
    if(has(item.state,requirements))return item;
    for(const action of actions)if(has(item.state,action.requires)){
      const next=transition(item.state,action);
      if(key(next)!==k)queue.push({state:next,cost:item.cost+action.cost,path:[...item.path,action]});
    }
  }
  return null;
}
export function planStateSequence({actions,checks,state,budget,history={},completed=new Map()}){
  const remaining=checks.filter(t=>!completed.has(t.id));
  if(remaining.length>12)throw Error('Sequence search supports at most 12 remaining checks');
  const bestCost=new Map();let best={value:0,cost:0,order:[]},expanded=0;
  function visit(mask,facts,cost,value,order){
    const key=mask+'|'+JSON.stringify([...facts].sort());
    if(bestCost.has(key)&&bestCost.get(key)<=cost+1e-9)return;bestCost.set(key,cost);
    if(++expanded>100000)throw Error('Sequence search exceeds 100000 states');
    if(value>best.value+1e-9||(Math.abs(value-best.value)<1e-9&&cost<best.cost))best={value,cost,order};
    for(let i=0;i<remaining.length;i++){
      if(mask&(1<<i))continue;const t=remaining[i];
      if(!(t.after??[]).every(id=>completed.get(id)==='passed'||order.includes(id)))continue;
      const p=prepareState(actions,facts,t.requires??[]);if(!p||cost+p.cost+t.cost>budget+1e-9)continue;
      visit(mask|(1<<i),transition(p.state,t),cost+p.cost+t.cost,value+(t.weight??1)*workflowRisk(history[t.id]),[...order,t.id]);
    }
  }
  visit(0,new Set(state),0,0,[]);return {...best,expanded};
}
export async function executeStateAware({actions,checks,budget,history={},method='state-aware',initialFacts=[],resetCost=1,execute}){
  validate(actions,checks);
  if(!STATE_METHODS.includes(method)||!Number.isFinite(budget)||budget<0||!Number.isFinite(resetCost)||resetCost<=0||typeof execute!=='function')throw Error('Invalid state-aware input');
  const past=structuredClone(history),nextHistory=structuredClone(history),events=[],completed=new Map(),unavailable=new Set();
  if(method==='state-aware'&&checks.length>12)throw Error('Sequence search supports at most 12 checks');
  let state=new Set(initialFacts),spent=0,planningMs=0,searchStates=0;
  const urgent=new Set(),byId=new Map(checks.map(t=>[t.id,t]));
  function mark(id){if(urgent.has(id))return;urgent.add(id);for(const dep of byId.get(id).after??[])mark(dep);}
  checks.filter(t=>t.mandatory).forEach(t=>mark(t.id));
  function bundle(t,facts=state){
    const isolated=method==='isolated';
    const p=prepareState(actions.filter(a=>!unavailable.has(a.id)),isolated?[]:facts,t.requires??[]);
    return p?{...p,cost:p.cost+t.cost+(isolated?resetCost:0)}:null;
  }
  let predicted=new Set(state),requiredCost=0;const reserved=new Set();
  while(reserved.size<urgent.size){
    const t=checks.find(t=>urgent.has(t.id)&&!reserved.has(t.id)&&(t.after??[]).every(id=>reserved.has(id)));
    const p=bundle(t,predicted);if(!p)return finish('unreachable-mandatory');
    requiredCost+=p.cost;predicted=transition(p.state,t);reserved.add(t.id);
  }
  if(requiredCost>budget+1e-9)return finish('insufficient-budget');
  async function runAction(t,kind){
    if(!has(state,t.requires))throw Error('Internal error: stale prerequisite');
    const started=performance.now();let result;
    try{result=await execute(t,{facts:new Set(state),kind});}catch(e){result={status:'failed',reason:e.message};}
    if(!['passed','failed'].includes(result?.status))throw Error('Executor must return passed or failed');
    spent+=t.cost;
    events.push({id:t.id,kind,cost:t.cost,status:result.status,reason:result.reason??'',factsBefore:[...state],measuredMs:performance.now()-started});
    state=result.status==='passed'?transition(state,t):result.stateUnchanged===true&&kind==='check'?state:new Set();
    events.at(-1).factsAfter=[...state];
    if(kind==='check'){
      completed.set(t.id,result.status);
      const h=nextHistory[t.id]??{runs:0,failures:0,recent:[]};
      nextHistory[t.id]={runs:h.runs+1,failures:h.failures+Number(result.status==='failed'),recent:[...h.recent,Number(result.status==='failed')].slice(-32)};
    }else if(result.status==='failed')unavailable.add(t.id);
    return result.status==='passed';
  }
  while(true){
    const remaining=checks.filter(t=>!completed.has(t.id));
    const required=remaining.filter(t=>urgent.has(t.id));
    const candidates=(required.length?required:remaining).filter(t=>(t.after??[]).every(id=>completed.get(id)==='passed'))
      .map(t=>({t,p:bundle(t)})).filter(x=>x.p&&spent+x.p.cost<=budget+1e-9);
    if(!candidates.length)break;
    if(!required.length&&method==='state-aware'){
      const started=performance.now();
      const plan=planStateSequence({actions:actions.filter(a=>!unavailable.has(a.id)),checks,state,budget:budget-spent,history:past,completed});
      planningMs+=performance.now()-started;searchStates+=plan.expanded;
      candidates.sort((a,b)=>Number(b.t.id===plan.order[0])-Number(a.t.id===plan.order[0]));
    }else{
    candidates.sort((a,b)=>{
      if(required.length)return checks.indexOf(a.t)-checks.indexOf(b.t);
      const score=x=>(x.t.weight??1)*workflowRisk(past[x.t.id])/(method==='reuse-fixed'?x.t.cost+prepareState(actions,[],x.t.requires??[]).cost:x.p.cost);
      return score(b)-score(a)||checks.indexOf(a.t)-checks.indexOf(b.t);
    });
    }
    const {t,p}=candidates[0];
    if(method==='isolated'&&!await runAction({id:'@reset',cost:resetCost,invalidates:[...state]},'reset'))break;
    let ready=true;
    for(const action of p.path)if(!await runAction(action,'setup')){ready=false;break;}
    if(ready)await runAction(t,'check');
  }
  return finish(checks.filter(t=>t.mandatory).every(t=>completed.get(t.id)==='passed')?'critical-passed':'critical-unverified');
  function finish(status){return {method,budget,spent,requiredCost,status,events,facts:[...state],historyBefore:past,historyAfter:nextHistory,
    checks:checks.map(t=>({id:t.id,mandatory:!!t.mandatory,status:completed.get(t.id)??'not-executed'})),
    summary:{executed:completed.size,failed:[...completed.values()].filter(s=>s==='failed').length,planningMs,searchStates,weightedUtility:checks.filter(t=>completed.has(t.id)).reduce((s,t)=>s+(t.weight??1)*workflowRisk(past[t.id]),0),preparationActions:events.filter(e=>e.kind!=='check').length,preparationCost:events.filter(e=>e.kind!=='check').reduce((s,e)=>s+e.cost,0)}};}
}
