"""Resumable node state machine; role proposals never authorize business or fabricate evidence."""
import json,time,uuid
from typing import Literal
from pydantic import BaseModel,Field,ConfigDict
from fastapi import APIRouter,Depends,HTTPException
from sqlalchemy import select,update
from sqlalchemy.exc import IntegrityError
from app.business.database import Session,collaboration_tasks,product_runs
from app.business.security import current_user
from app.business.product_service import Consult,evaluate,STEPS,NOTICE
from app.services.providers import ModelClient
from app.core.config import Settings

router=APIRouter(prefix='/api/collaboration')
class Start(BaseModel):
    model_config=ConfigDict(extra='forbid')
    requestKey:str=Field(min_length=1,max_length=100)
    context:Consult
    strategy:Literal['single','cooperative']='cooperative'
    mode:Literal['fake','live']='fake'
    monitors:int=Field(default=1,ge=1,le=4)
    maxRounds:int=Field(default=6,ge=1,le=12)
class Input(BaseModel):
    revision:int
    context:Consult|None=None
    feedback:Literal['failed','resolved','not_applicable']|None=None
class Proposal(BaseModel):
    model_config=ConfigDict(extra='forbid')
    decision:str=Field(max_length=50)
    reason:str=Field(min_length=1,max_length=1000)
    evidenceIds:list[str]=Field(max_length=10)
    adaptationStatus:Literal['supported','unsupported','insufficient']|None=None
    stepId:str|None=None
    hypothesis:str=Field(default='',max_length=1000)
    missingFields:list[str]=Field(default_factory=list,max_length=10)

def owned(ident,user):
    with Session() as db:r=db.execute(select(collaboration_tasks).where(collaboration_tasks.c.id==ident,collaboration_tasks.c.user_id==user['id'])).mappings().first()
    if not r:raise HTTPException(404,'Task not found for this account')
    return dict(r),json.loads(r['payload_json'])
def render(row,p):return {'taskId':row['id'],'revision':row['revision'],**p}
def commit(row,p,lease=0):
    with Session.begin() as db:
        changed=db.execute(update(collaboration_tasks).where(collaboration_tasks.c.id==row['id'],collaboration_tasks.c.revision==row['revision']).values(payload_json=json.dumps(p,ensure_ascii=False),revision=row['revision']+1,lease_until=lease))
        if changed.rowcount!=1:raise HTTPException(409,'Task changed; reload')
    return {**row,'revision':row['revision']+1,'lease_until':lease}
def event(p,delegator,executor,status,summary,result=None,error=None):
    p['events'].append({'sequence':len(p['events'])+1,'delegator':delegator,'executor':executor,'inputSummary':summary,'inputContextSummary':{'skus':p['context']['skus'],'target':p['context'].get('target'),'monitors':p['monitors'],'previousSteps':[s['stepId'] for s in p['troubleshooting']]},'result':result,'status':status,'error':error,'attempt':p['attempts'],'at':time.time()})

def adaptation(context,monitors):
    facts=evaluate(Consult(**context));states=[a['status'] for a in facts['assessments']]
    status='insufficient' if facts['clarifications'] or 'insufficient_evidence' in states else 'unsupported' if 'unsupported' in states else 'supported'
    evidence=facts['evidence'][:]
    if monitors>1 and any(p['category']=='hub' for p in facts['productCandidates']):
        status='unsupported';evidence.append({'sourceId':'teaching-hub-single-output','version':'supplement-20261124-v1','quote':'教学补充资料：上述单HDMI集线器仅一个外接显示输出，不支持两台独立外接显示器；并非真实厂商结论。'})
    return {'status':status,'conditions':facts['assessments'],'missingFields':[q['field'] for q in facts['clarifications']],'evidence':evidence,'notice':NOTICE}

def diagnostic(adapt,p):
    if adapt['missingFields']:return {'decision':'clarify','reason':'缺少决定适配的声明条件，不能继续故障推断。','step':None}
    if adapt['status']=='unsupported':return {'decision':'specification_limit','reason':'已知规格或声明条件不支持目标，应解释限制，不重复当故障排查。','step':None}
    if adapt['status']=='insufficient':return {'decision':'human','reason':'证据不足，不猜设备能力。','step':None}
    done={s['stepId'] for s in p['troubleshooting']}
    step=next(({'stepId':i,'instruction':t} for i,t in STEPS if i not in done),None)
    return {'decision':'next_step' if step else 'human','reason':'按已试记录选择未重复步骤。' if step else '已无新步骤，人工核实。','step':step}

def proposal(p,role,expected,evidence):
    if p['mode']=='fake':return {'decision':expected,'reason':'合同fake按确定性证据决策，非真实模型评价。','evidenceIds':[e['sourceId'] for e in evidence]}
    settings=Settings()
    if settings.mode!='live':raise ValueError('Explicit live provider required')
    system=('你是商品适配Agent。独立按设备声明、接口、目标和教学资料判断；缺必要字段/资料不覆盖为insufficient，明确规格不支持为unsupported，仅声明条件被资料覆盖为supported，不能认证特定真实设备。' if role=='adaptation' else '你是故障诊断Agent。消费适配Agent结果和用户已试反馈：缺字段clarify，规格不支持specification_limit，证据不足human，仍有未试步骤next_step，已试完human。不能将规格限制当故障继续循环。')+'返回JSON {"decision":"独立所选决策","reason":"证据理由","evidenceIds":["来源ID"],"stepId":null,"hypothesis":"诊断假设","missingFields":[]}。next_step时stepId必须从可用步骤选择；可以保守转human但需说明，不保证适配或退款。'
    if role=='single':system='你是单Agent，使用相同适配约束工具结果和已试记录综合诊断。缺字段clarify，规格不支持specification_limit，证据不足human，有未试步骤next_step，否则human。只输出JSON {"decision":"独立所选诊断决策","adaptationStatus":"supported或unsupported或insufficient","reason":"理由","evidenceIds":["来源ID"],"stepId":null,"hypothesis":"假设","missingFields":[]}；next_step选择未试stepId，禁止承诺退款或认证设备。'
    system+=' decision只可使用列出的英文枚举，不可复制说明文字。适配枚举supported/unsupported/insufficient；诊断枚举clarify/specification_limit/next_step/human。missingFields只可为'+','.join(Consult.model_fields)+'。不得推测原文未写的电路、芯片、固件或DP具体版本；hypothesis仅是待核实的假设，不写成硬件事实。requiredW是充电功率，不是显示链路带宽。supported仅为声明条件与教学资料相容，非设备认证。'
    dependency=p.get('adaptation') if role in ['diagnosis','single'] else None
    p['modelCalls']+=1
    raw=ModelClient(settings).generate(system,json.dumps({'context':p['context'],'adaptation':dependency,'monitors':p['monitors'],'tried':p['troubleshooting'],'availableSteps':[{'stepId':i,'instruction':t} for i,t in STEPS if i not in {s['stepId'] for s in p['troubleshooting']}],'evidence':evidence},ensure_ascii=False))
    p['rawOutputs'].append({'role':role,'raw':raw})
    result=Proposal.model_validate_json(raw).model_dump()
    text=result['reason']+' '+result['hypothesis'];source=' '.join(e['quote'] for e in evidence)
    if any(term in text and term not in source for term in ['电路','芯片','固件','HBR2','HBR3','USB4']):raise ValueError('Unsupported technical inference')
    for phrase in ['已完成退款','已批准退款','退款成功','已核验订单','保证兼容','确保兼容']:
        offset=result['reason'].find(phrase)
        if offset>=0 and not any(word in result['reason'][max(0,offset-4):offset] for word in ['不','未','无法','不能']):raise ValueError('Untrusted business promise')
    if role=='adaptation' and result['decision'] in ['supported','unsupported'] and not result['evidenceIds']:raise ValueError('Missing adaptation evidence')
    if not set(result['evidenceIds'])<= {e['sourceId'] for e in evidence}:raise ValueError('Invented evidence')
    if not set(result['missingFields'])<=set(Consult.model_fields):raise ValueError('Unsupported clarification fields')
    if role=='adaptation':validate_adapt(result['decision'],p['adaptation'])
    else:
        adapt=p['adaptation'].copy()
        if role=='single':
            validate_adapt(result['adaptationStatus'],adapt);adapt['status']=result['adaptationStatus'];p['adaptation']=adapt
        validate_plan(result,adapt,p)
    return result


def validate_adapt(status,facts):
    if status not in ['supported','unsupported','insufficient']:raise ValueError('Invalid adaptation result')
    if status=='unsupported' and facts['status']!='unsupported':raise ValueError('Unsupported negative compatibility assertion')
    if facts['missingFields'] and status!='insufficient':raise ValueError('Required conditions missing')
    if facts['status'] in ['unsupported','insufficient'] and status=='supported':raise ValueError('Model violated hard capability evidence')
def validate_plan(result,adapt,p):
    allowed={'supported':['next_step','human','clarify'],'unsupported':['specification_limit','human'],'insufficient':['clarify','human']}[adapt['status']]
    if result['decision'] not in allowed:raise ValueError('Plan violated capability constraints')
    if result['decision']=='next_step':
        remaining={i for i,t in STEPS}-{s['stepId'] for s in p['troubleshooting']}
        if result['stepId'] not in remaining:raise ValueError('Repeated or unsupported step')
def plan_from_proposal(result):
    step=next(({'stepId':i,'instruction':t} for i,t in STEPS if i==result.get('stepId')),None) if result['decision']=='next_step' else None
    return {'decision':result['decision'],'reason':result['reason'],'hypothesis':result.get('hypothesis',''),'missingFields':result.get('missingFields',[]),'step':step}

@router.post('/tasks')
def start(body:Start,user=Depends(current_user)):
    canonical=body.model_dump(mode='json');canonical.pop('requestKey')
    with Session() as db:old=db.execute(select(collaboration_tasks).where(collaboration_tasks.c.user_id==user['id'],collaboration_tasks.c.request_key==body.requestKey)).mappings().first()
    if old:
        payload=json.loads(old['payload_json'])
        if payload['request']!=canonical:raise HTTPException(409,'Request key already used for different input')
        return render(old,payload)
    ident=uuid.uuid4().hex;p={'request':canonical,'context':canonical['context'],'strategy':body.strategy,'mode':body.mode,'monitors':body.monitors,'maxRounds':body.maxRounds,'state':'READY','nextNode':'adaptation','rounds':0,'attempts':0,'modelCalls':0,'events':[],'rawOutputs':[],'troubleshooting':[],'adaptation':None,'result':None,'originRunId':None}
    complex_task=bool(body.context.symptoms) or body.monitors>1;p['complex']=complex_task
    if complex_task and body.strategy=='cooperative':event(p,'user','diagnosis','delegated','复杂故障先委托适配确定规格依赖',{'delegate':'adaptation'})
    try:
        with Session.begin() as db:db.execute(collaboration_tasks.insert().values(id=ident,user_id=user['id'],request_key=body.requestKey,payload_json=json.dumps(p,ensure_ascii=False)))
    except IntegrityError:raise HTTPException(409,'Concurrent duplicate request; reload by same key') from None
    return render({'id':ident,'revision':1},p)
@router.get('/tasks/{ident}')
def get(ident:str,user=Depends(current_user)):
    r,p=owned(ident,user);return render(r,p)
@router.post('/tasks/{ident}/advance')
def advance(ident:str,user=Depends(current_user)):
    row,p=owned(ident,user)
    if p['state']=='RUNNING' and row['lease_until']>time.time():raise HTTPException(409,'Node executing; wait for lease')
    if p['state'] not in ['READY','RUNNING']:return render(row,p)
    if p['rounds']>=p['maxRounds'] or p['attempts']>=p['maxRounds']+2:
        p.update(state='WAITING_HUMAN',result={'reason':'Round budget reached'});row=commit(row,p);return render(row,p)
    if p['state']=='RUNNING':
        p['uncertainExternalCallOnRecovery']=True
        event(p,'dispatcher',p['nextNode'],'recovered','过期运行租约重接管；可能重复外部调用，不保证exactly-once')
    node=p['nextNode'];p['attempts']+=1;p['state']='RUNNING';row=commit(row,p,time.time()+180)
    started=time.monotonic()
    try:
        if node=='adaptation':
            adapt=adaptation(p['context'],p['monitors']);p['adaptation']=adapt
            expected=diagnostic(adapt,p)['decision'] if p['complex'] and p['strategy']=='single' else adapt['status']
            role='single' if p['complex'] and p['strategy']=='single' else 'adaptation'
            result=proposal(p,role,expected,adapt['evidence']);event(p,'diagnosis' if p['complex'] else 'user','adaptation','completed','设备/接口/目标与资料约束',{'proposal':result,'toolFacts':adapt})
            if p['mode']=='live' and role=='adaptation':
                adapt['status']=result['decision'];adapt['selectedEvidenceIds']=result['evidenceIds'];adapt['hypothesis']=result['hypothesis'];p['adaptation']=adapt
            if p['complex'] and p['strategy']=='cooperative':p.update(state='READY',nextNode='diagnosis')
            else:
                decision=diagnostic(adapt,p) if p['complex'] else {'decision':'clarify' if adapt['missingFields'] else 'answer','reason':'简单任务不强制协作。','step':None}
                if p['mode']=='live' and role=='single':decision=plan_from_proposal(result)
                p['result']=decision;p['state']={'clarify':'WAITING_CLARIFICATION','next_step':'WAITING_FEEDBACK','human':'WAITING_HUMAN'}.get(decision['decision'],'COMPLETED')
        else:
            result=diagnostic(p['adaptation'],p);model=proposal(p,'diagnosis',result['decision'],p['adaptation']['evidence']);result['proposal']=model
            if p['mode']=='live':result={**plan_from_proposal(model),'proposal':model}
            p['result']=result
            event(p,'adaptation','diagnosis','completed','适配约束与已试反馈决定下一步',result)
            p['state']={'clarify':'WAITING_CLARIFICATION','next_step':'WAITING_FEEDBACK','human':'WAITING_HUMAN'}.get(result['decision'],'COMPLETED')
        p['rounds']+=1
        if time.monotonic()-started>120:
            if p['events'] and p['events'][-1]['status']=='completed':p['events'][-1]['status']='discarded_late'
            raise TimeoutError('Node exceeded wall time; result withheld')
    except Exception as error:
        code='NODE_TIMEOUT' if isinstance(error,TimeoutError) else 'MODEL_UNAVAILABLE' if type(error).__name__=='ProviderError' else 'INVALID_ROLE_RESULT' if isinstance(error,ValueError) else 'NODE_TOOL_FAILURE'
        event(p,'dispatcher',node,'failed','节点执行失败，保留错误及尝试',error=type(error).__name__)
        p['events'][-1]['errorCode']=code
        p['events'][-1]['errorDetail']=str(error)[:500] if isinstance(error,(ValueError,TimeoutError)) else type(error).__name__
        p.update(state='WAITING_HUMAN',result={'reason':'Node failed: '+code,'errorCode':code})
    if p['events']:p['events'][-1]['elapsedMs']=round((time.monotonic()-started)*1000,2)
    row=commit(row,p);return render(row,p)
@router.post('/tasks/{ident}/input')
def provide(ident:str,body:Input,user=Depends(current_user)):
    row,p=owned(ident,user)
    if row['revision']!=body.revision:raise HTTPException(409,'Stale input revision')
    if p['state']=='WAITING_CLARIFICATION' and body.context:
        p['context']=body.context.model_dump();p.update(state='READY',nextNode='adaptation')
    elif p['state']=='WAITING_FEEDBACK' and body.feedback:
        p['troubleshooting'].append({**p['result']['step'],'feedback':body.feedback,'note':'用户声明反馈'})
        if body.feedback=='resolved':p.update(state='COMPLETED',result={'decision':'resolved','reason':'用户声明已解决。'})
        else:p.update(state='READY',nextNode='diagnosis' if p['strategy']=='cooperative' else 'adaptation')
    else:raise HTTPException(409,'Task is not waiting for this input')
    event(p,'user','dispatcher','input','用户补充或步骤反馈',body.model_dump(mode='json'));row=commit(row,p);return render(row,p)
@router.post('/tasks/{ident}/handoff')
def handoff(ident:str,user=Depends(current_user)):
    from app.business.product_service import handoff as original_handoff,Handoff
    row,p=owned(ident,user)
    if p['state']=='RUNNING':raise HTTPException(409,'Wait for executing node before snapshot')
    if not p['originRunId']:
        run_id=uuid.uuid4().hex;payload=evaluate(Consult(**p['context']));payload['troubleshooting']=p['troubleshooting'];payload['agentEvents']=p['events'];payload['collaborationTaskId']=ident
        if p['adaptation']:payload['evidence']=p['adaptation']['evidence']
        summary={'taskId':ident,'state':p['state'],'result':p['result'],'delegations':[{'from':e['delegator'],'to':e['executor'],'status':e['status'],'error':e['error']} for e in p['events']]}
        payload['evidence'].append({'sourceId':'collaboration:'+ident,'version':'multi-agent-20261124-v1','quote':json.dumps(summary,ensure_ascii=False)[:1800]})
        with Session.begin() as db:
            db.execute(product_runs.insert().values(id=run_id,user_id=user['id'],payload_json=json.dumps(payload,ensure_ascii=False)))
            p['originRunId']=run_id
            if db.execute(update(collaboration_tasks).where(collaboration_tasks.c.id==ident,collaboration_tasks.c.revision==row['revision']).values(payload_json=json.dumps(p,ensure_ascii=False),revision=row['revision']+1)).rowcount!=1:raise HTTPException(409,'Task changed before handoff')
    return original_handoff(p['originRunId'],Handoff(unresolvedReason=(p['result'] or {}).get('reason','用户明确申请售后，适配/排查仍需核实')),user)
