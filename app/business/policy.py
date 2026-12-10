"""Deterministic applicability before retrieval; no model guesses or filename priority."""
import json
from datetime import date,datetime
from pydantic import BaseModel,Field,model_validator,ConfigDict
from sqlalchemy import select
from app.business.database import Session,policies,documents

class PolicyInput(BaseModel):
    model_config=ConfigDict(extra='forbid')
    policyKey:str=Field(min_length=1,max_length=128)
    version:str=Field(min_length=1,max_length=128)
    validFrom:date|None=None
    validUntil:date|None=None
    identities:list[str]=Field(default_factory=list,max_length=30)
    source:str=Field(min_length=1,max_length=2000)
    supersedes:list[int]=Field(default_factory=list,max_length=30)
    domain: str = Field(default='generic',pattern='^(generic|digital-after-sales)$')
    digital: dict | None = None
    @model_validator(mode='after')
    def dates(self):
        if self.domain=='digital-after-sales':
            from app.business.digital import validate_metadata
            validate_metadata(self)
            from app.business.digital import DigitalDetails
            self.digital=DigitalDetails.model_validate(self.digital or {}).model_dump()
        elif self.digital is not None:raise ValueError('Digital details require digital domain')
        if self.policyKey=='__legacy__':raise ValueError('Reserved legacy scope')
        if self.validFrom and self.validUntil and self.validFrom>self.validUntil:raise ValueError('Invalid validity range')
        if any(not x.strip() or len(x)>128 for x in self.identities):raise ValueError('Invalid identity')
        if len(set(self.supersedes))!=len(self.supersedes):raise ValueError('Duplicate supersedes')
        return self

def serialize(row):
    return {'documentId':row['document_id'],'policyKey':row['policy_key'],'version':row['version'],
        'validFrom':row['valid_from'],'validUntil':row['valid_until'],'identities':json.loads(row['identities_json']),
        'source':row['source'],'supersedes':json.loads(row['supersedes_json']),'revision':row['revision'],'updatedAt':row['updated_at'].isoformat()}

def metadata_for(kb_id):
    with Session() as db:
        from app.business.database import policy_domains
        extras={r['document_id']:{'domain':r['domain'],'digital':json.loads(r['details_json'])} for r in db.execute(select(policy_domains).join(documents,documents.c.id==policy_domains.c.document_id).where(documents.c.knowledge_base_id==kb_id)).mappings()}
        return [{**serialize(r),**extras.get(r['document_id'],{'domain':'generic','digital':None})} for r in db.execute(select(policies).join(documents,documents.c.id==policies.c.document_id).where(documents.c.knowledge_base_id==kb_id,documents.c.status.in_(['READY','INDEXED']))).mappings()]

def select_policy(rows,key=None,on=None,identity=None):
    trace={'policyKey':key,'policyDate':str(on) if on else None,'identity':identity,'selectedDocumentIds':[],'candidates':rows}
    if not rows and not key:return {'status':'legacy','trace':trace}
    keys=sorted({r['policyKey'] for r in rows})
    if key is None:
        if len(keys)!=1:return {'status':'clarification_required','message':'请明确政策主题policyKey。','trace':trace}
        key=keys[0];trace['policyKey']=key
    group=[r for r in rows if r['policyKey']==key]
    missing=[]
    if any(r['validFrom'] or r['validUntil'] for r in group) and on is None:missing.append('policyDate（适用日期）')
    if any(r['identities'] for r in group) and not identity:missing.append('identity（适用身份）')
    if missing:return {'status':'clarification_required','message':'请补充'+ '、'.join(missing)+'，不能默认当前日期或身份。','trace':trace}
    applicable=[r for r in group if (not r['identities'] or identity in r['identities']) and (not r['validFrom'] or (on and str(on)>=r['validFrom'])) and (not r['validUntil'] or (on and str(on)<=r['validUntil']))]
    removed={i for r in applicable for i in r['supersedes']}
    selected=[r for r in applicable if r['documentId'] not in removed]
    trace['selectedDocumentIds']=[r['documentId'] for r in selected]
    trace['applicableBeforeReplacement']=[r['documentId'] for r in applicable]
    if not selected:return {'status':'not_applicable','message':'没有符合所给主题、日期和身份的有效政策；无法给出适用规则。','trace':trace}
    if len(selected)>1:return {'status':'policy_conflict','message':'存在重叠政策且没有明确替代关系，无法确定适用版本；请核对来源。','trace':trace}
    return {'status':'applicable','trace':trace}
