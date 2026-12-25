import {workflowRisk} from './constrained.mjs';
import {prepareState,transition} from './state-aware.mjs';

const EPS=1e-9;
const has=(state,requirements=[])=>requirements.every(x=>state.has(x));
const factKey=s=>JSON.stringify([...s].sort());
const reserved=new Set(['__proto__','constructor','prototype','@reset']);
const observation=(history,id)=>Object.hasOwn(history,id)?history[id]:undefined;

function validate({actions,checks,budget,history,state,completed,mode,maxStates}){
  if(!Array.isArray(actions)||!Array.isArray(checks)||checks.length>12)throw Error('Expected arrays and at most 12 checks');
  if(!Number.isFinite(budget)||budget<0||!['joint','canonical'].includes(mode)||!Number.isInteger(maxStates)||maxStates<1)throw Error('Invalid planning options');
  if(!(completed instanceof Map)||![...completed.values()].every(v=>['passed','failed'].includes(v)))throw Error('Invalid completed results');
  if(!Array.isArray(state)&&!(state instanceof Set))throw Error('Invalid initial facts');
  if([...state].some(x=>typeof x!=='string'||!x))throw Error('Invalid initial facts');
  const ids=new Set();
  for(const t of [...actions,...checks]){
    if(typeof t.id!=='string'||!t.id||reserved.has(t.id)||ids.has(t.id))throw Error('Invalid or duplicate ID');ids.add(t.id);
    if(!Number.isFinite(t.cost)||t.cost<=0||t.weight!==undefined&&(!Number.isFinite(t.weight)||t.weight<=0))throw Error('Invalid cost or weight');
    for(const k of ['requires','provides','invalidates','after'])if(!Array.isArray(t[k]??[])||(t[k]??[]).some(x=>typeof x!=='string'||!x))throw Error('Invalid fact metadata');
    if((t.provides??[]).some(x=>(t.invalidates??[]).includes(x)))throw Error('Contradictory effects');
    if(t.mandatory!==undefined&&typeof t.mandatory!=='boolean')throw Error('Invalid mandatory flag');
  }
  if(actions.some(t=>t.after?.length||t.mandatory))throw Error('Setup dependencies must use requires, not after/mandatory');
  const byId=new Map(checks.map(t=>[t.id,t])),visiting=new Set(),done=new Set();
  function visit(id){if(visiting.has(id))throw Error('Dependency cycle');if(done.has(id))return;const t=byId.get(id);if(!t)throw Error('Unknown check dependency');visiting.add(id);for(const d of t.after??[])visit(d);visiting.delete(id);done.add(id);}
  checks.forEach(t=>visit(t.id));
  for(const id of completed.keys())if(!byId.has(id))throw Error('Unknown completed check');
  if(!history||typeof history!=='object'||Array.isArray(history))throw Error('Invalid history');
  for(const [id,h] of Object.entries(history)){
    if(reserved.has(id)||!h||!Number.isInteger(h.runs)||h.runs<0||!Number.isInteger(h.failures)||h.failures<0||h.failures>h.runs||!Array.isArray(h.recent)||h.recent.length>h.runs||h.recent.some(x=>x!==0&&x!==1))throw Error('Invalid history');
    const recentFailures=h.recent.reduce((a,b)=>a+b,0);
    if(recentFailures>h.failures||h.recent.length-recentFailures>h.runs-h.failures)throw Error('Invalid history');
  }
  return byId;
}

export function planJoint({actions,checks,budget,history={},state=[],completed=new Map(),mode='joint',maxStates=100000}){
  const byId=validate({actions,checks,budget,history,state,completed,mode,maxStates});
  const urgent=new Set();
  function mark(id){if(urgent.has(id))return;urgent.add(id);for(const d of byId.get(id).after??[])mark(d);}
  checks.filter(t=>t.mandatory).forEach(t=>mark(t.id));
  if([...urgent].some(id=>completed.get(id)==='failed'))return {feasible:false,optimal:true,reason:'mandatory-failed',expanded:0,path:[],value:0,cost:0};
  const remaining=checks.filter(t=>!completed.has(t.id)),index=new Map(remaining.map((t,i)=>[t.id,i]));
  const requiredMask=remaining.reduce((m,t,i)=>urgent.has(t.id)?m|(1<<i):m,0);
  const values=remaining.map(t=>(t.weight??1)*workflowRisk(observation(history,t.id)));
  const stack=[{mask:0,facts:new Set(state),cost:0,value:0,path:[]}],bestCost=new Map();
  let best=null,expanded=0;
  while(stack.length){
    const s=stack.pop(),key=s.mask+'|'+factKey(s.facts);
    if(bestCost.has(key)&&bestCost.get(key)<=s.cost+EPS)continue;
    bestCost.set(key,s.cost);
    if(++expanded>maxStates)throw Error('Search limit exceeded; optimality not certified. Reduce suite or raise maxStates explicitly.');
    const mandatoryDone=(s.mask&requiredMask)===requiredMask;
    if(mandatoryDone&&(!best||s.value>best.value+EPS||Math.abs(s.value-best.value)<=EPS&&s.cost<best.cost-EPS))best=s;
    if(s.mask===(1<<remaining.length)-1)continue;
    const children=[];
    if(mode==='joint')for(const a of actions){
      if(s.cost+a.cost>budget+EPS||!has(s.facts,a.requires))continue;
      const facts=transition(s.facts,a);if(factKey(facts)===factKey(s.facts))continue;
      children.push({...s,facts,cost:s.cost+a.cost,path:[...s.path,{id:a.id,kind:'setup'}]});
    }
    for(let i=0;i<remaining.length;i++){
      const t=remaining[i];if(s.mask&(1<<i)||!mandatoryDone&&!urgent.has(t.id))continue;
      if(!(t.after??[]).every(id=>completed.get(id)==='passed'||index.has(id)&&!!(s.mask&(1<<index.get(id)))))continue;
      const p=mode==='canonical'?prepareState(actions,s.facts,t.requires??[]):has(s.facts,t.requires)?{cost:0,state:s.facts,path:[]}:null;
      if(!p||s.cost+p.cost+t.cost>budget+EPS)continue;
      children.push({mask:s.mask|(1<<i),facts:transition(p.state,t),cost:s.cost+p.cost+t.cost,value:s.value+values[i],path:[...s.path,...p.path.map(a=>({id:a.id,kind:'setup'})),{id:t.id,kind:'check'}]});
    }
    children.sort((a,b)=>a.value-b.value||b.cost-a.cost);
    stack.push(...children);
  }
  return best?{feasible:true,optimal:true,value:best.value,cost:best.cost,path:best.path,expanded}:{feasible:false,optimal:true,reason:'no-feasible-mandatory-plan',value:0,cost:0,path:[],expanded};
}

export async function executeJoint({actions,checks,budget,history={},initialFacts=[],mode='joint',execute,maxStates=100000}){
  if(typeof execute!=='function')throw Error('Missing executor');
  const past=structuredClone(history),nextHistory=structuredClone(history),completed=new Map(),unavailable=new Set(),events=[];
  let facts=new Set(initialFacts),spent=0,planningMs=0,searchStates=0,initialPlan=null,lastPlan=null;
  const byId=new Map([...actions,...checks].map(t=>[t.id,t]));
  while(true){
    const started=performance.now();
    const plan=planJoint({actions:actions.filter(a=>!unavailable.has(a.id)),checks,budget:budget-spent,history:past,state:facts,completed,mode,maxStates});
    planningMs+=performance.now()-started;searchStates+=plan.expanded;initialPlan??=plan;lastPlan=plan;
    if(!plan.feasible||!plan.path.length)break;
    let failed=false;
    for(const step of plan.path){
      const t=byId.get(step.id);
      if(!has(facts,t.requires)||spent+t.cost>budget+EPS||(t.after??[]).some(id=>completed.get(id)!=='passed'))throw Error('Internal plan invariant violation');
      const before=[...facts],start=performance.now();let result;
      try{result=await execute(t,{kind:step.kind,facts:new Set(facts)});}catch(e){result={status:'failed',reason:e.message};}
      if(!['passed','failed'].includes(result?.status))throw Error('Executor must return passed or failed');
      spent+=t.cost;
      facts=result.status==='passed'?transition(facts,t):result.stateUnchanged===true&&step.kind==='check'?facts:new Set();
      events.push({id:t.id,kind:step.kind,cost:t.cost,status:result.status,reason:result.reason??'',factsBefore:before,factsAfter:[...facts],measuredMs:performance.now()-start});
      if(step.kind==='check'){
        completed.set(t.id,result.status);const h=observation(nextHistory,t.id)??{runs:0,failures:0,recent:[]};
        nextHistory[t.id]={...h,runs:h.runs+1,failures:h.failures+Number(result.status==='failed'),recent:[...h.recent,Number(result.status==='failed')].slice(-32)};
      }else if(result.status==='failed')unavailable.add(t.id);
      if(result.status==='failed'){failed=true;break;}
    }
    if(!failed)break;
  }
  const criticalPassed=checks.filter(t=>t.mandatory).every(t=>completed.get(t.id)==='passed');
  return {method:mode==='joint'?'joint':'canonical',budget,spent,status:!initialPlan.feasible?'insufficient-or-unreachable-mandatory':criticalPassed?'critical-passed':'critical-unverified',initialPlan,lastPlan,
    events,facts:[...facts],historyBefore:past,historyAfter:nextHistory,
    checks:checks.map(t=>({id:t.id,mandatory:!!t.mandatory,status:completed.get(t.id)??'not-executed'})),
    summary:{executed:completed.size,failed:[...completed.values()].filter(s=>s==='failed').length,planningMs,searchStates,weightedUtility:checks.filter(t=>completed.has(t.id)).reduce((s,t)=>s+(t.weight??1)*workflowRisk(observation(past,t.id)),0),preparationActions:events.filter(e=>e.kind==='setup').length,preparationCost:events.filter(e=>e.kind==='setup').reduce((s,e)=>s+e.cost,0)}};
}
