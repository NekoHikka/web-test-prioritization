import http from 'node:http';
import {once} from 'node:events';
import {executeJoint} from './joint-planner.mjs';
import {executeStateAware} from './state-aware.mjs';

export const JOINT_METHODS=['joint','canonical','state-aware','state-greedy'];
export const JOINT_LABELS={joint:'Спільний вибір підготовки й тестів',canonical:'Той самий пошук, лише найдешевша підготовка','state-aware':'Попередній метод 0.7', 'state-greedy':'Жадібний вибір з актуальним станом'};
export const JOINT_FAMILIES=['session','cart','destructive','independent'];
export function jointProfile(family='session',price='normal'){
  if(!JOINT_FAMILIES.includes(family)||!['normal','expensive'].includes(price))throw Error('Invalid fixture profile');
  const extra=family==='cart'?'cart':'verified';
  const actions=family==='independent'?[]:[
    {id:'prepare-basic',cost:1,provides:['session'],invalidates:[extra]},
    {id:'prepare-full',cost:price==='normal'?3:7,provides:['session',extra]}
  ];
  const checks=[{id:'health',cost:1,mandatory:true}];
  if(family==='destructive')checks.push({id:'logout',cost:1,mandatory:true,after:['health'],requires:['session'],invalidates:['session',extra]});
  const first=family==='destructive'?'logout':'health';
  for(const [i,id] of ['overview','total','settings','audit'].entries())checks.push({id,cost:1,weight:i%2?3:2,after:[i===0?first:'overview'],requires:family==='independent'?[]:i%2?['session',extra]:['session']});
  return {actions,checks};
}

export async function runJointDemo({family='session',price='normal',historyLevel='partial',budget=6,method='joint',fault=null}={}){
  if(!JOINT_METHODS.includes(method)||!['none','partial','full'].includes(historyLevel))throw Error('Invalid method/history');
  if(fault!==null&&!['overview','total','settings','audit'].includes(fault))throw Error('Invalid injected fault');
  const profile=jointProfile(family,price),requests=[];let session=false,verified=false,cart=[];
  const service=http.createServer((req,res)=>{
    const id=req.url.slice(1);let status=200,body={ok:true};
    if(req.method!=='POST'){res.writeHead(405);res.end();return;}
    if(id==='prepare-basic'){session=true;verified=false;cart=[];}
    else if(id==='prepare-full'){session=true;verified=true;cart=[{price:5,quantity:2},{price:3,quantity:1}];}
    else if(id==='logout'){if(!session)status=401;else{session=false;verified=false;cart=[];}}
    else if(id==='health')body={service:'ready'};
    else if(['overview','total','settings','audit'].includes(id)){
      if(family!=='independent'&&!session)status=401;
      else if(family!=='independent'&&['total','audit'].includes(id)&&(family==='cart'?!cart.length:!verified))status=409;
      if(id==='overview')body={user:fault===id?'wrong-user':'student'};
      if(id==='settings')body={language:fault===id?'en':'uk'};
      if(id==='total')body={amount:(family==='cart'?cart.reduce((s,x)=>s+x.price*x.quantity,0):13)+(fault===id?1:0)};
      if(id==='audit')body={count:(family==='cart'?cart.reduce((s,x)=>s+x.quantity,0):3)+(fault===id?1:0)};
    }else status=404;
    requests.push({id,status,body});res.writeHead(status,{'Content-Type':'application/json'});res.end(JSON.stringify(body));
  }).listen(0,'127.0.0.1');
  await once(service,'listening');const base=`http://127.0.0.1:${service.address().port}`;
  const history={};for(const [i,t] of profile.checks.entries())if(historyLevel==='full'||historyLevel==='partial'&&i%2===0)history[t.id]={runs:4,failures:1,recent:[0,0,1,0]};
  try{
    const execute=async(t,{kind})=>{
      const response=await fetch(`${base}/${t.id}`,{method:'POST',signal:AbortSignal.timeout(2000)}),body=await response.json();
      const expected={health:()=>body.service==='ready',overview:()=>body.user==='student',settings:()=>body.language==='uk',total:()=>body.amount===13,audit:()=>body.count===3};
      const passed=response.ok&&(expected[t.id]?.()??body.ok===true);
      return {status:passed?'passed':'failed',stateUnchanged:response.ok&&kind==='check'&&t.id!=='logout',reason:passed?'':response.ok?'Результат не відповідає очікуванню':`HTTP ${response.status}`};
    };
    const run=['joint','canonical'].includes(method)?await executeJoint({...profile,budget,history,mode:method,execute}):await executeStateAware({...profile,budget,history,method,execute});
    return {...run,family,price,historyLevel,fault,requests,detected:run.events.some(e=>e.id===fault&&e.status==='failed'),invalidExecutions:requests.filter(r=>[401,409].includes(r.status)).length};
  }finally{service.closeAllConnections();await new Promise(resolve=>service.close(resolve));}
}
export async function compareJointDemo(options={}){
  const results=[];for(const method of JOINT_METHODS)results.push(await runJointDemo({...options,method}));
  return {labels:JOINT_LABELS,results,disclaimer:'Реальні локальні HTTP-запити; штучні дефекти й історія. Бюджет у модельних одиницях. Точний пошук малих наборів, а не гарантія знайти всі помилки.'};
}
