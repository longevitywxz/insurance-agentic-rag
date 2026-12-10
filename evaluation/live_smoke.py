import json, os, sys, time, hashlib
from pathlib import Path
from evaluation.live_budget import ROOT, key, reserve, summary, initialize
import argparse
parser=argparse.ArgumentParser(description="Paid frozen-case smoke evaluation; no requests without --execute")
parser.add_argument("--execute",action="store_true")
args=parser.parse_args()
if not args.execute: parser.error("Pass --execute only after configuring a provider key and understanding request costs")
initialize()

project=ROOT
os.chdir(project);sys.path.insert(0,str(project))
os.environ.update(RAG_MODE='live',RAG_API_KEY=key(),RAG_MAX_ATTEMPTS='1',RAG_MODEL_PROXY='direct',
    APP_JWT_SECRET='live-evaluation-only-secret-32characters',
    DATABASE_URL='sqlite:///'+str(ROOT/'runs/p1-live.sqlite'),
    RAG_STORAGE_DIR=str(ROOT/'runs/p1-live-storage'),
    INSURANCE_COORDINATION_MODE='collaborative')
from app.business import database, insurance
from app.business.routes import rag
from app.services.providers import agent_request_usage
database.initialize()
from sqlalchemy import insert, select
with database.Session.begin() as db:
    if not db.execute(select(database.users.c.id).where(database.users.c.id==1)).first():
        db.execute(insert(database.users).values(id=1,username='release-evaluator',email='eval@example.invalid',password_hash='not-a-login-hash'))
user={'id':1,'username':'release-evaluator'}
CASES=[
 {'id':'R1','question':'住院需要哪些申请材料？','version':'v1','expect':'answered','facets':['materials']},
 {'id':'R2','question':'v1能不能按v2的范围解释普通门诊？','version':'v1','expect':'answered','facets':[]},
 {'id':'R3','question':'等待期多久，要核对哪些日期和机构条件？','version':'v1','expect':'answered','facets':[]},
 {'id':'R4','question':'请给我这款产品的准确保费金额。','version':'v1','expect':'model_refusal','facets':[]},
 {'id':'R5','question':'我的理赔材料今天收齐了吗？','version':'v1','expect':'personal_claim_status_unavailable','facets':[]},
 {'id':'R6','question':'v2的特定门诊需要什么材料，是否所有门诊都覆盖？','version':'v2','expect':'answered','facets':['materials']},
]
folder=ROOT/'runs/p1-live';folder.mkdir(exist_ok=True)
(folder/'frozen-cases.json').write_text(json.dumps(CASES,ensure_ascii=False,indent=2),'utf-8')
results=[]
with agent_request_usage(lambda operation: reserve('insurance',operation)):
    # Only the two versions in the frozen cases are imported; no external PDFs.
    for v in ('v1','v2'):
        insurance.install('TEACH-MED-01',v,user)
    for case in CASES:
        began=time.perf_counter();before=summary()['requests']
        try:
            result=insurance.consult(insurance.Ask(productId='TEACH-MED-01',productVersion=case['version'],claimType='inpatient',question=case['question'],live=True),user)
            (folder/(case['id']+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str),'utf-8')
            checked=result.get('modelResult') or {}
            observed=result.get('fallbackKind') if case['id']=='R5' else checked.get('answerStatus')
            source_ok=all(e.get('sourceId')=='teach-med-01-'+case['version'] and e.get('version')==case['version'] for e in result.get('evidence',[]))
            selected='\n'.join(e.get('quote','') for e in (checked.get('contract') or {}).get('evidence',[]))
            words=['申请表','身份材料','保单信息','费用发票','病历'] if case['facets'] else []
            if case['id']=='R6': words.append('特定门诊说明')
            facets_ok=all(word in selected for word in words)
            passed=observed==case['expect'] and source_ok and facets_ok
            row={**case,'observed':observed,'state':result.get('state'),'sourceScopeOK':source_ok,'requiredFacetsPresent':facets_ok,'accepted':checked.get('accepted'),'passed':passed,'fallbackKind':result.get('fallbackKind')}
        except Exception as exc:
            row={**case,'passed':False,'errorType':type(exc).__name__}
        row.update(requests=summary()['requests']-before,elapsedSeconds=round(time.perf_counter()-began,2));results.append(row)
        print(json.dumps(row,ensure_ascii=True),flush=True)
        (folder/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),'utf-8')
public={'date':'2026-12-10','mode':'real-qwen-plus','corpus':'two synthetic versions; not historical 990-page corpus','casesSha256':hashlib.sha256((folder/'frozen-cases.json').read_bytes()).hexdigest(),'scoring':'Frozen expected answerStatus + source/version binding + selected material facet. No independent semantic judging; no production generalization.','pass':sum(r['passed'] for r in results),'total':len(results),'results':results,'ledger':summary()}
(folder/'report.json').write_text(json.dumps(public,ensure_ascii=False,indent=2),'utf-8')
print(json.dumps({'finished':True,'pass':public['pass'],'total':public['total'],'ledger':summary()}),flush=True)
