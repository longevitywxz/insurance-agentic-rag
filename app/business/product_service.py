"""Teaching accessory evidence, bounded troubleshooting, authenticated durable handoff.

No real manufacturer compatibility, stock, pricing or order facts are asserted.
"""
import json,uuid,time,os,hmac
from datetime import datetime,timezone
from fastapi import APIRouter,Depends,HTTPException,Header
from pydantic import BaseModel,Field,ConfigDict
from sqlalchemy import select,update
from app.business.database import Session,product_runs,product_handoffs
from app.business.security import current_user
from app.services.providers import ModelClient
from app.core.config import Settings

router=APIRouter(prefix='/api/product-service')
CATALOG=[
 {'sku':'QH-C60-1M','model':'QH-C60','variant':'1m','category':'cable','documentVersion':'teaching-20261124-v1','port':'USB-C','maxW':60,'video':False,'evidence':'教学USB-C充电线，最高60W；不支持视频；数据速率未说明。'},
 {'sku':'QH-C100-2M','model':'QH-C100','variant':'2m','category':'cable','documentVersion':'teaching-20261124-v1','port':'USB-C','maxW':100,'video':False,'evidence':'教学USB-C充电线，最高100W；不支持视频；功率还取决于设备及充电器协议。'},
 {'sku':'QH-H4K30-GR','model':'QH-H4K30','variant':'grey','category':'hub','documentVersion':'teaching-20261124-v1','port':'USB-C','maxW':None,'video':True,'maxHz4K':30,'evidence':'教学USB-C转HDMI集线器，要求设备支持DP Alt Mode；资料声明4K最高30Hz；未说明特定设备型号兼容。'},
 {'sku':'QH-H4K60-BK','model':'QH-H4K60','variant':'black','category':'hub','documentVersion':'teaching-20261124-v1','port':'USB-C','maxW':None,'video':True,'maxHz4K':60,'evidence':'教学USB-C转HDMI集线器，要求设备支持DP Alt Mode及相应链路带宽；资料声明4K最高60Hz；不保证任意主机和显示器组合。'}]
NOTICE='商品资料为教学构造，设备能力/症状/反馈是用户声明，未认证订单；价格、库存、订单与物流须可信业务接口，本服务未接通这些实时事实。'
class Consult(BaseModel):
    model_config=ConfigDict(extra='forbid')
    skus:list[str]=Field(min_length=1,max_length=4)
    userDevice:str=Field(default='',max_length=500)
    devicePort:str|None=None
    supportsDpAltMode:bool|None=None
    target:str|None=Field(default=None,pattern='^(charge|display|data)$')
    requiredW:int|None=Field(default=None,ge=1,le=240)
    requiredHz4K:int|None=Field(default=None,ge=1,le=240)
    symptoms:str=Field(default='',max_length=2000)
class Feedback(BaseModel):
    revision:int=Field(ge=1)
    stepId:str
    feedback:str=Field(pattern='^(resolved|failed|not_applicable)$')
    note:str=Field(default='',max_length=1000)
class Handoff(BaseModel):
    unresolvedReason:str=Field(min_length=1,max_length=2000)
class KnowledgeInput(BaseModel):
    kbId:int=Field(gt=0)
    question:str=Field(min_length=1,max_length=2000)
    refreshSources:bool=True

@router.post('/runs/{run_id}/knowledge')
def attach_knowledge(run_id:str,body:KnowledgeInput,user=Depends(current_user)):
    from app.business.lifecycle import owned_kb,kb_operation,require_consistent
    from app.business.web_sources import ensure_fresh,source_rows,display
    from app.business.routes import rag
    row,payload=owned(run_id,user);kb=owned_kb(body.kbId,user)
    if body.refreshSources:ensure_fresh(body.kbId,user,rag)
    with kb_operation(body.kbId):
        require_consistent(body.kbId,rag)
        sources={str(r['document_id']):display(r) for r in source_rows(body.kbId) if r['status']=='READY'}
        if not sources:raise HTTPException(409,'No ready public source documents in this knowledge base')
        result=rag.index_store.explain_search(str(body.kbId),body.question,kb['search_mode'].lower(),4,0,doc_ids=list(sources))
        evidence=[]
        for hit in result['selected']:
            source=sources[hit.chunk.doc_id]
            evidence.append({'sourceId':'web:'+str(body.kbId)+':'+hit.chunk.chunk_id,'version':source['sha256'],
                'quote':'外部厂商资料，仅适用于原文明确的产品和条件，不认证教学SKU：\n'+hit.chunk.content,
                'sourceUrl':source['url'],'sourceCheckedAt':source['last_success'],'sourceFresh':source['fresh']})
    payload['evidence']=[e for e in payload['evidence'] if not e['sourceId'].startswith('web:')]+evidence
    with Session.begin() as db:
        if db.execute(update(product_runs).where(product_runs.c.id==run_id,product_runs.c.revision==row['revision']).values(payload_json=json.dumps(payload,ensure_ascii=False),revision=row['revision']+1)).rowcount!=1:raise HTTPException(409,'Consultation changed; reload before attaching evidence')
    return {'runId':run_id,'revision':row['revision']+1,**payload,'nextStep':next_step(payload)}

def owned(run_id,user):
    with Session() as db:r=db.execute(select(product_runs).where(product_runs.c.id==run_id,product_runs.c.user_id==user['id'])).mappings().first()
    if not r:raise HTTPException(404,'Consultation not found for current account')
    return dict(r),json.loads(r['payload_json'])
def evaluate(body):
    selected=[next((p for p in CATALOG if p['sku']==sku),None) for sku in body.skus]
    if any(p is None for p in selected):raise HTTPException(422,'Unknown SKU; no compatibility evidence')
    missing=[k for k in ['userDevice','devicePort','target'] if not getattr(body,k)]
    if body.target=='display' and body.supportsDpAltMode is None:missing.append('supportsDpAltMode')
    if body.target=='charge' and body.requiredW is None:missing.append('requiredW')
    if body.target=='display' and body.requiredHz4K is None:missing.append('requiredHz4K')
    evidence=[{'sourceId':p['sku']+':manual','version':p['documentVersion'],'quote':p['evidence']} for p in selected]
    assessments=[]
    for p in selected:
        status='needs_clarification' if missing else 'conditional'
        reason='请补充'+','.join(missing) if missing else '仅依据声明条件解释资料，不保证设备组合实测结果。'
        if not missing:
            if body.devicePort!='USB-C':status,reason='unsupported','资料只覆盖USB-C接口，不能确认其他接口适配。'
            elif body.target=='data':status,reason='insufficient_evidence','资料未提供数据速率/协议，不能臆测兼容。'
            elif body.target=='display' and (not p['video'] or not body.supportsDpAltMode):status,reason='unsupported','线材不支持视频，或设备声明不支持DP Alt Mode。'
            elif body.target=='display' and body.requiredHz4K>p['maxHz4K']:status,reason='unsupported','目标刷新率超过该SKU教学资料上限。'
            elif body.target=='charge' and (p['maxW'] is None or body.requiredW>p['maxW']):status,reason='insufficient_evidence','资料没有覆盖所需供电能力；仍需设备/充电器协议核实。'
        assessments.append({'sku':p['sku'],'status':status,'reason':reason})
    return {'notice':NOTICE,'context':body.model_dump(),'productCandidates':selected,'confirmedProduct':selected[0] if len(selected)==1 else None,'clarifications':[{'field':k,'question':'请明确'+k,'answer':None} for k in missing],'assessments':assessments,'evidence':evidence,'troubleshooting':[],'resolved':False}
STEPS=[('connection','重新检查接口与连接方向，确认设备供电正常。'),('protocol','核对设备接口协议和目标显示/供电要求；未知时查设备说明，不猜兼容。'),('cross_test','如有安全可用的已知正常设备/线材，做替换对照并记录结果。')]
def next_step(payload):
    if payload['resolved']:return None
    done={s['stepId'] for s in payload['troubleshooting']}
    return next(({'stepId':sid,'instruction':instruction} for sid,instruction in STEPS if sid not in done),None)
@router.get('/catalog')
def catalog(user=Depends(current_user)):return {'notice':NOTICE,'products':CATALOG,'realTimeBusinessFactsAvailable':False}
@router.post('/consult')
def consult(body:Consult,user=Depends(current_user)):
    payload=evaluate(body);rid=uuid.uuid4().hex
    with Session.begin() as db:db.execute(product_runs.insert().values(id=rid,user_id=user['id'],payload_json=json.dumps(payload,ensure_ascii=False)))
    return {'runId':rid,'revision':1,**payload,'nextStep':next_step(payload)}
@router.get('/runs/{run_id}')
def get_run(run_id:str,user=Depends(current_user)):
    row,payload=owned(run_id,user);return {'runId':run_id,'revision':row['revision'],**payload,'nextStep':next_step(payload)}
@router.post('/runs/{run_id}/explain')
def model_explain(run_id:str,user=Depends(current_user)):
    from app.models.schemas import Reference
    from app.services.answer_contract import SYSTEM,validate_contract
    row,payload=owned(run_id,user);settings=Settings()
    if settings.mode!='live':raise HTTPException(409,'Model explanation requires explicitly configured live mode')
    refs=[Reference(chunkId=e['sourceId'],docId=str(i),filename=e['sourceId'],content=e['quote'],score=1) for i,e in enumerate(payload['evidence'],1)]
    prompt='用户声明及确定性约束：'+json.dumps({'context':payload['context'],'assessments':payload['assessments']},ensure_ascii=False)+'\n请只解释资料中实际支持的差异，不推断特定型号兼容。\n'+'\n'.join(f'[{i}] {r.content}' for i,r in enumerate(refs,1))
    raw=ModelClient(settings).generate(SYSTEM,prompt);checked=validate_contract(raw,refs)
    result={'modelCalled':True,'mode':'live','model':settings.llm_model,'rawAnswer':raw,**checked,'evidence':payload['evidence'],'baseline':{'assessments':payload['assessments'],'quotes':payload['evidence']},'notice':'模型解释不改变确定性约束结论；非营销推荐或设备实测。'}
    payload['modelExplanation']=result
    with Session.begin() as db:
        if db.execute(update(product_runs).where(product_runs.c.id==run_id,product_runs.c.revision==row['revision']).values(payload_json=json.dumps(payload,ensure_ascii=False),revision=row['revision']+1)).rowcount!=1:raise HTTPException(409,'Consultation changed while model was running; reload')
    return result
@router.post('/runs/{run_id}/feedback')
def feedback(run_id:str,body:Feedback,user=Depends(current_user)):
    row,payload=owned(run_id,user);step=next_step(payload)
    if not step or step['stepId']!=body.stepId:raise HTTPException(409,'Step already handled or out of sequence')
    payload['troubleshooting'].append({**step,'feedback':body.feedback,'note':body.note});payload['resolved']=body.feedback=='resolved'
    with Session.begin() as db:
        changed=db.execute(update(product_runs).where(product_runs.c.id==run_id,product_runs.c.user_id==user['id'],product_runs.c.revision==body.revision).values(payload_json=json.dumps(payload,ensure_ascii=False),revision=body.revision+1))
        if changed.rowcount!=1:raise HTTPException(409,'Consultation changed; reload before feedback')
    return get_run(run_id,user)
@router.patch('/runs/{run_id}/context')
def clarify(run_id:str,body:Consult,user=Depends(current_user)):
    row,previous=owned(run_id,user)
    if previous['troubleshooting'] and body.model_dump()!=previous['context']:raise HTTPException(409,'Context changed after troubleshooting; start a new consultation to avoid mixing devices')
    payload=evaluate(body)
    history=previous.get('clarifications',[])
    for qa in history:
        value=body.model_dump().get(qa['field'])
        if value is not None and value!='':qa['answer']=json.dumps(value,ensure_ascii=False)
    payload['clarifications']=history+[q for q in payload['clarifications'] if q['field'] not in {x['field'] for x in history}]
    payload['troubleshooting']=previous['troubleshooting'];payload['resolved']=previous['resolved']
    with Session.begin() as db:
        if db.execute(update(product_runs).where(product_runs.c.id==run_id,product_runs.c.revision==row['revision']).values(payload_json=json.dumps(payload,ensure_ascii=False),revision=row['revision']+1)).rowcount!=1:raise HTTPException(409,'Consultation changed; reload')
    return get_run(run_id,user)
@router.post('/runs/{run_id}/handoff')
def handoff(run_id:str,body:Handoff,user=Depends(current_user)):
    row,payload=owned(run_id,user)
    with Session.begin() as db:
        # Run-row lock serializes creation; unique run_id is a second idempotency guard.
        locked=db.execute(select(product_runs).where(product_runs.c.id==run_id).with_for_update()).mappings().one()
        payload=json.loads(locked['payload_json'])
        previous=db.execute(select(product_handoffs).where(product_handoffs.c.run_id==run_id)).mappings().first()
        if previous:ident=previous['id'];expires=previous['expires_at']
        else:
            ident=uuid.uuid4().hex;expires=time.time()+86400
            snapshot={'version':'product-service-handoff-v1','source':'project-one','issuedAt':datetime.now(timezone.utc).isoformat(),'handoffId':ident,'expiresAt':datetime.fromtimestamp(expires,timezone.utc).isoformat(),'originRunId':run_id,'productCandidates':payload['productCandidates'],'confirmedProduct':payload['confirmedProduct'],'userDevice':payload['context']['userDevice'],'symptoms':payload['context']['symptoms'] or ('明确售后诉求：'+body.unresolvedReason),'clarifications':payload['clarifications'],'troubleshooting':payload['troubleshooting'],'unresolvedReason':body.unresolvedReason,'evidence':payload['evidence'],'notice':NOTICE}
            from app.business import database as dbm
            from sqlalchemy.dialects.postgresql import insert as pg_insert
            from sqlalchemy.dialects.sqlite import insert as sqlite_insert
            insert=pg_insert if dbm.engine.dialect.name=='postgresql' else sqlite_insert
            db.execute(insert(product_handoffs).values(id=ident,run_id=run_id,user_id=user['id'],snapshot_json=json.dumps(snapshot,ensure_ascii=False),expires_at=expires).on_conflict_do_nothing(index_elements=['run_id']))
            persisted=db.execute(select(product_handoffs).where(product_handoffs.c.run_id==run_id)).mappings().one()
            ident=persisted['id'];expires=persisted['expires_at']
    if expires<time.time():raise HTTPException(410,'Handoff expired; start a fresh consultation')
    url=os.getenv('P2_HANDOFF_CONFIRM_URL','')
    return {'handoffId':ident,'expiresAt':expires,'status':'awaiting_p2_login_confirmation','confirmUrl':url+('?handoffId='+ident) if url else None,'message':'尚未建单。请使用P2自身账号登录确认并核对订单商品；未建立共享身份。' if url else 'P2登录确认入口尚未配置，转接快照已保存但尚未建单。'}
def snapshot(ident):
    with Session() as db:r=db.execute(select(product_handoffs).where(product_handoffs.c.id==ident)).mappings().first()
    if not r:raise HTTPException(404,'Handoff not found')
    if r['expires_at']<time.time():raise HTTPException(410,'Handoff expired')
    return json.loads(r['snapshot_json'])
@router.get('/handoffs/{ident}')
def owned_handoff(ident:str,user=Depends(current_user)):
    with Session() as db:r=db.execute(select(product_handoffs.c.user_id).where(product_handoffs.c.id==ident)).first()
    if not r or r[0]!=user['id']:raise HTTPException(404,'Handoff not found for current account')
    return snapshot(ident)
@router.get('/integration/handoffs/{ident}')
def integration_handoff(ident:str,authorization:str|None=Header(default=None)):
    secret=os.getenv('PRODUCT_SERVICE_HANDOFF_TOKEN') or os.getenv('HANDOFF_SHARED_SECRET','')
    if not secret:raise HTTPException(503,'Handoff integration is not configured')
    if not authorization or not hmac.compare_digest(authorization,'Bearer '+secret):raise HTTPException(401,'Integration authentication required')
    return snapshot(ident)

integration_router=APIRouter()
@integration_router.get('/api/service-handoffs/{ident}')
def integration_alias(ident:str,x_handoff_token:str|None=Header(default=None)):
    secret=os.getenv('PRODUCT_SERVICE_HANDOFF_TOKEN','')
    if not secret:raise HTTPException(503,'Handoff integration not configured')
    if not x_handoff_token or not hmac.compare_digest(x_handoff_token,secret):raise HTTPException(401,'Integration authentication required')
    return snapshot(ident)
