import {performance} from 'node:perf_hooks';

export const WORKFLOW_METHODS=['dependency-risk','dependency-shortest','flat-risk'];
export const WORKFLOW_LABELS={'dependency-risk':'Критичність + залежності + історія','dependency-shortest':'Ті самі обмеження, короткі набори першими','flat-risk':'Історія / час без обмежень (контроль)'};
const TERMINAL=new Set(['passed','failed','blocked','timeout']);

export function validateWorkflow(tests){
  const byId=new Map();
  for(const t of tests){
    if(typeof t.id!=='string'||!t.id||byId.has(t.id))throw Error('Invalid or duplicate test ID');
    if(!Number.isFinite(t.estimatedSeconds)||t.estimatedSeconds<=0)throw Error(`Invalid duration: ${t.id}`);
    if(t.weight!==undefined&&(!Number.isFinite(t.weight)||t.weight<=0))throw Error(`Invalid weight: ${t.id}`);
    for(const key of ['dependsOn','requires','provides'])if(!Array.isArray(t[key]??[])||(t[key]??[]).some(x=>typeof x!=='string'))throw Error(`Invalid ${key}: ${t.id}`);
    byId.set(t.id,t);
  }
  const visiting=new Set(),done=new Set();
  const visit=id=>{
    if(visiting.has(id))throw Error(`Dependency cycle: ${id}`);
    if(done.has(id))return;
    const t=byId.get(id);if(!t)throw Error(`Unknown prerequisite: ${id}`);
    visiting.add(id);for(const dep of t.dependsOn??[])visit(dep);visiting.delete(id);done.add(id);
  };
  for(const t of tests)visit(t.id);
  return byId;
}

export function workflowRisk(h){
  let sum=0,mass=0;
  for(const result of (h?.recent??[]).slice(-32)){sum=.9*sum+Number(result);mass=.9*mass+1;}
  return (sum+.5)/(mass+1);
}
const estimate=(t,history)=>history[t.id]?.seconds>0?history[t.id].seconds:t.estimatedSeconds;
const value=(t,history)=>(t.kind==='setup'?0:(t.weight??1)*workflowRisk(history[t.id]));

export function planWorkflow({tests,history={},budget,completed={},facts=[],method='dependency-risk'}){
  if(!WORKFLOW_METHODS.includes(method)||!Number.isFinite(budget)||budget<0)throw Error('Invalid workflow input');
  const byId=validateWorkflow(tests),selected=new Set(),order=[],blocked={},factSet=new Set(facts);
  let spent=0;
  const remaining=tests.filter(t=>!TERMINAL.has(completed[t.id]?.status));
  const append=(bundle,reason)=>{
    for(const id of bundle)if(!selected.has(id)){
      const t=byId.get(id);selected.add(id);spent+=estimate(t,history);
      order.push({id,estimatedSeconds:estimate(t,history),risk:workflowRisk(history[id]),weight:t.weight??1,reason,mandatory:!!t.mandatory});
    }
  };
  if(method==='flat-risk'){
    const sorted=remaining.map((t,index)=>({t,index,score:workflowRisk(history[t.id])/estimate(t,history)})).sort((a,b)=>b.score-a.score||a.index-b.index);
    for(const {t} of sorted)if(spent+estimate(t,history)<=budget+1e-9)append([t.id],'Історія / час; обмеження не враховано');
    return {method,status:'ready',order,estimatedSeconds:spent,requiredIds:[],requiredEstimatedSeconds:null,blocked};
  }
  function closure(target,already=selected){
    const list=[],local=new Set();
    const visit=id=>{
      if(completed[id]?.status==='passed')return true;
      if(TERMINAL.has(completed[id]?.status))return false;
      if(local.has(id))return true;
      const t=byId.get(id);
      for(const dep of t.dependsOn??[])if(!visit(dep)){blocked[target]=`Неуспішна передумова: ${dep}`;return false;}
      const available=new Set(factSet);
      const ancestorSeen=new Set();
      const addAncestorFacts=dep=>{if(ancestorSeen.has(dep))return;ancestorSeen.add(dep);const ancestor=byId.get(dep);if(!completed[dep])for(const x of ancestor.provides??[])available.add(x);for(const x of ancestor.dependsOn??[])addAncestorFacts(x);};
      for(const dep of t.dependsOn??[])addAncestorFacts(dep);
      for(const fact of t.requires??[])if(!available.has(fact)){blocked[target]=`Відсутня передумова: ${fact}`;return false;}
      local.add(id);if(!already.has(id))list.push(id);return true;
    };
    return visit(target)?list:null;
  }
  const mandatory=[],required=new Set();let criticalBlocked=false;
  for(const t of remaining.filter(t=>t.mandatory)){
    const bundle=closure(t.id,new Set());
    if(bundle===null){criticalBlocked=true;continue;}
    for(const id of bundle)if(!required.has(id)){required.add(id);mandatory.push(id);}
  }
  const requiredEstimatedSeconds=mandatory.reduce((s,id)=>s+estimate(byId.get(id),history),0);
  if(requiredEstimatedSeconds>budget+1e-9)return {method,status:'insufficient-budget',order:[],estimatedSeconds:0,
    requiredIds:mandatory,requiredEstimatedSeconds,blocked,warning:'Часу недостатньо для обов’язкових перевірок та їхніх передумов. Додаткові тести не підміняють цей набір.'};
  append(mandatory,'Обов’язкова перевірка або її передумова');
  while(true){
    let best=null;
    for(const t of remaining){
      if(selected.has(t.id)||t.kind==='setup')continue;
      const bundle=closure(t.id);if(!bundle?.length)continue;
      const cost=bundle.reduce((s,id)=>s+estimate(byId.get(id),history),0);
      if(spent+cost>budget+1e-9)continue;
      const utility=bundle.reduce((s,id)=>s+value(byId.get(id),history),0);
      const score=method==='dependency-shortest'?1/cost:utility/cost;
      if(!best||score>best.score+1e-12)best={bundle,score};
    }
    if(!best)break;
    append(best.bundle,'Додатковий набір з усіма невиконаними передумовами');
  }
  for(const t of remaining)if(!selected.has(t.id))closure(t.id);
  return {method,status:criticalBlocked?'critical-blocked':'ready',order,estimatedSeconds:spent,
    requiredIds:mandatory,requiredEstimatedSeconds,blocked};
}

export async function executeWorkflow({tests,history={},budget,method='dependency-risk',initialFacts=[],execute}){
  validateWorkflow(tests);
  if(typeof execute!=='function')throw Error('Missing executor');
  const past=structuredClone(history),nextHistory=structuredClone(history),completed={},facts=new Set(initialFacts),events=[];
  let time=0,dependencyViolations=0;
  const initialPlan=planWorkflow({tests,history:past,budget,method,facts:[...facts]});
  let latestPlan=initialPlan;
  if(initialPlan.status!=='insufficient-budget')while(true){
    latestPlan=planWorkflow({tests,history:past,budget:Math.max(0,budget-time),completed,facts:[...facts],method});
    if(latestPlan.status==='insufficient-budget'||!latestPlan.order.length)break;
    const item=latestPlan.order[0],t=tests.find(t=>t.id===item.id);
    const missingDependencies=(t.dependsOn??[]).filter(id=>completed[id]?.status!=='passed');
    const missingFacts=(t.requires??[]).filter(f=>!facts.has(f));
    if(missingDependencies.length||missingFacts.length){
      if(method!=='flat-risk'){
        completed[t.id]={status:'blocked',reason:`Немає передумов: ${[...missingDependencies,...missingFacts].join(', ')}`};continue;
      }
      dependencyViolations++;
    }
    const started=performance.now();let result;
    try{result=await execute(t,{facts:new Set(facts),remainingBudget:budget-time});}
    catch(error){result={status:'failed',actualCost:item.estimatedSeconds,message:error.message};}
    const measuredMs=performance.now()-started;
    if(!['passed','failed','blocked'].includes(result?.status)||!Number.isFinite(result.actualCost)||result.actualCost<0)throw Error(`Invalid execution result: ${t.id}`);
    const remaining=budget-time;
    const timeout=result.actualCost>remaining+1e-9;
    const status=timeout?'timeout':result.status;
    time+=Math.min(result.actualCost,remaining);
    const event={id:t.id,status,reason:timeout?'Перевищено доступний бюджет':result.message??item.reason,
      actualCost:Math.min(result.actualCost,remaining),measuredMs,completedAt:time,mandatory:!!t.mandatory,
      missingDependencies,missingFacts};
    events.push(event);completed[t.id]=event;
    if(status==='passed')for(const fact of result.provides??[])if((t.provides??[]).includes(fact))facts.add(fact);
    if(status==='passed'||status==='failed'){
      const h=nextHistory[t.id]??={runs:0,failures:0,recent:[],seconds:t.estimatedSeconds};
      h.runs++;h.failures+=Number(status==='failed');h.recent=[...h.recent,Number(status==='failed')].slice(-32);
      if(result.actualCost>0)h.seconds=.7*h.seconds+.3*result.actualCost;
    }
    if(timeout)break;
  }
  const finalPlan=planWorkflow({tests,history:past,budget:Math.max(0,budget-time),completed,facts:[...facts],method});
  const rows=tests.map(t=>{
    const actual=completed[t.id];
    if(actual)return {id:t.id,label:t.label,...actual};
    const reason=finalPlan.blocked[t.id];
    return {id:t.id,label:t.label,mandatory:!!t.mandatory,status:reason?'blocked':'not-selected',reason:reason??(initialPlan.status==='insufficient-budget'?initialPlan.warning:'Не включено в доступний бюджет')};
  });
  const mandatory=tests.filter(t=>t.mandatory),unmet=mandatory.filter(t=>completed[t.id]?.status!=='passed').map(t=>t.id);
  const insufficient=initialPlan.status==='insufficient-budget'||latestPlan.status==='insufficient-budget';
  return {method,label:WORKFLOW_LABELS[method],budget,time,initialPlan,events,rows,historyBefore:past,historyAfter:nextHistory,
    facts:[...facts],summary:{status:insufficient?'insufficient-budget':unmet.length?'critical-unverified':'critical-passed',
      mandatoryTotal:mandatory.length,mandatoryPassed:mandatory.length-unmet.length,unverifiedMandatory:unmet,
      passed:events.filter(e=>e.status==='passed').length,failed:events.filter(e=>e.status==='failed').length,
      blocked:rows.filter(r=>r.status==='blocked').length,notSelected:rows.filter(r=>r.status==='not-selected').length,
      dependencyViolations,measuredExecutionMs:events.reduce((s,e)=>s+e.measuredMs,0),
      observationsAdded:events.filter(e=>['passed','failed'].includes(e.status)).length}};
}
