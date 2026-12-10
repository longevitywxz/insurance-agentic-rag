"""Frozen commercial teaching contract. P1 inputs are consultation declarations, not trusted orders."""
import hashlib,json
from pathlib import Path
from datetime import date
from pydantic import BaseModel,ConfigDict
CONTRACT_PATH=Path(__file__).resolve().parents[1]/'data/digital-after-sales-contract.json'
CONTRACT_HASH='006649aa6a6176f67a4eec4dc450dca9f96d7273548312b995d32c2fc8984164'
assert hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest()==CONTRACT_HASH
CONTRACT=json.loads(CONTRACT_PATH.read_text(encoding='utf-8'))
NOTICE='仅依据您提供的购买、签收、申请日期和商品渠道作教学规则咨询；未核验订单、物流、凭证或照片，不构成批准、已退款或法定权益结论。'
class DigitalDetails(BaseModel):
    model_config=ConfigDict(extra='forbid')
    contractPolicyId:str|None=None
    channel:str='direct'
    category:str='standard_accessory'
    action:str='return'
    disposition:str='policy'

def validate_metadata(body):
    details=DigitalDetails.model_validate(body.digital or {})
    if body.identities:raise ValueError('Digital scope uses channel/category/action, not staff identity')
    if details.disposition not in ['policy','manual','conflict']:raise ValueError('Invalid disposition')
    if details.channel not in ['direct','marketplace'] or details.category not in ['standard_accessory','customized'] or details.action not in ['return','exchange']:raise ValueError('Invalid digital scope')
    if details.disposition=='policy':
        rule=next((r for r in CONTRACT['policies'] if r['policyId']==details.contractPolicyId),None)
        if not rule or body.policyKey!=rule['policyKey'] or str(body.validFrom)!=rule['purchaseValidFrom'] or (str(body.validUntil) if body.validUntil else None)!=rule['purchaseValidUntil']:raise ValueError('Policy dates/id must match frozen contract')
        if (details.channel,details.category,details.action)!=('direct','standard_accessory','return'):raise ValueError('Frozen return policy scope mismatch')

def select_digital(rows,body):
    rows=[r for r in rows if r.get('domain')=='digital-after-sales' and r['policyKey']==(body.policyKey or 'digital-return')]
    trace={'domain':'digital-after-sales','contractHash':CONTRACT_HASH,'contextSource':'user_declared_unverified','notice':NOTICE,'purchasedOn':str(body.purchasedOn) if body.purchasedOn else None,'deliveredOn':str(body.deliveredOn) if body.deliveredOn else None,'applicationOn':str(body.applicationOn) if body.applicationOn else None,'channel':body.channel,'category':body.category,'action':body.action,'selectedDocumentIds':[],'candidates':rows}
    def result(status,message):return {'status':status,'message':message+' '+NOTICE,'trace':trace}
    missing=[k for k in ['purchasedOn','deliveredOn','applicationOn','channel','category','action'] if getattr(body,k) is None]
    if missing:return result('clarification_required','请补充'+ '、'.join(missing)+'；购买日决定版本，申请日减签收日计算窗口。')
    if body.purchasedOn>body.deliveredOn or body.applicationOn<body.deliveredOn:return result('context_conflict','日期事实冲突，请核实购买、签收与申请先后。')
    delta=(body.applicationOn-body.deliveredOn).days;trace['elapsedDays']=delta
    selected=[r for r in rows if all(r['digital'].get(k)==getattr(body,k) for k in ['channel','category','action']) and (not r['validFrom'] or str(body.purchasedOn)>=r['validFrom']) and (not r['validUntil'] or str(body.purchasedOn)<=r['validUntil'])]
    removed={i for r in selected for i in r['supersedes']};selected=[r for r in selected if r['documentId'] not in removed]
    trace['selectedDocumentIds']=[r['documentId'] for r in selected]
    if not selected:return result('not_applicable','现有资料没有对应渠道/品类/行为及购买日期的已说明商业规则，请转人工核实，不能套用直营政策。')
    if len(selected)>1 or any(r['digital']['disposition']=='conflict' for r in selected):return result('policy_conflict','同范围来源冲突且无优先级，需人工核实。')
    if selected[0]['digital']['disposition']=='manual':return result('manual_review','需人工核实定制约定或换货库存、差价与条件；未集成真实库存，不承诺办理成功，不推断法律上不可退。')
    rule=next(r for r in CONTRACT['policies'] if r['policyId']==selected[0]['digital']['contractPolicyId']);trace['windowDays']=rule['windowDays'];trace['withinWindow']=0<=delta<=rule['windowDays']
    if not trace['withinWindow']:return result('outside_window','按声明日期已超出该商业受理窗口，请人工核实其他约定；不是法定权益否定。')
    if any(word in body.question for word in ['运费','优惠','退款金额','退多少钱']):return result('manual_review','资料不足以核实运费或单位实付/订单优惠分摊；不得猜测退款金额或承诺免运费，需人工核实。')
    return result('applicable','在声明日期的商业受理窗口内，仅可继续核实凭证、照片、可申请数量和已确认单位实付分；仍须人工审核。')


def check_sources(decision,rows,rag,kb_id):
    import re
    selected=set(decision['trace']['selectedDocumentIds']);evidence=[];mismatch=False
    for row in rows:
        if row['documentId'] not in selected:continue
        content='\n'.join(c.content for c in rag.chunks(kb_id,row['documentId']))
        rule=next((r for r in CONTRACT['policies'] if r['policyId']==(row.get('digital') or {}).get('contractPolicyId')),None)
        matched=rule is None or re.sub(r'\s+','',rule['terms']) in re.sub(r'\s+','',content)
        mismatch |= not matched
        evidence.append({'documentId':row['documentId'],'contentHash':hashlib.sha256(content.encode()).hexdigest(),'metadataRevision':row['revision'],'contractPolicyId':(row.get('digital') or {}).get('contractPolicyId'),'contractTextPresent':matched})
    decision['trace']['evidenceDocuments']=evidence
    if mismatch:return {**decision,'status':'policy_conflict','message':'原文与绑定的冻结商业规则不一致，请人工核实，不能据此承诺窗口。 '+NOTICE}
    return decision
