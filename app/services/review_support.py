"""Human judgments are versioned annotations; raw model reports stay immutable."""
import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from app.services.json_storage import write_json, _lock

STAGES={'retrieval','context','generation','citation','refusal','data','none'}
LABELS={'supported','unsupported','insufficient'}

def output_hash(row):
    return hashlib.sha256(json.dumps({k:row.get(k) for k in ('question','rawAnswer','answer','references','expectedEvidence')},ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def report_path(root,kb,run):
    if not re.fullmatch(r'[a-f0-9]{32}',run): raise ValueError('Invalid runId')
    return root/'evaluation-history'/str(int(kb))/(run+'.json')

def read_review(root,kb,run):
    source=report_path(root,kb,run)
    if not source.exists(): raise ValueError('Evaluation run not found')
    report=json.loads(source.read_text(encoding='utf-8'))
    directory=root/'support-reviews'/str(int(kb))/run
    pointer=directory/'latest.json'
    if not pointer.exists():
        return {'runId':run,'revision':None,'annotations':[],'supportRate':None,'unsupportedRate':None,'coverage':0,'total':len(report.get('generationCases',[]))}
    return json.loads(pointer.read_text(encoding='utf-8'))

def save_review(root,kb,run,payload):
    with _lock:
        source=report_path(root,kb,run)
        if not source.exists(): raise ValueError('Evaluation run not found')
        report=json.loads(source.read_text(encoding='utf-8'))
        outputs=report.get('generationCases',[])
        if not outputs: raise ValueError('Run has no generated answers to judge; retrieval metrics are not factual support labels')
        annotations=payload.get('annotations')
        if not isinstance(annotations,list) or not annotations: raise ValueError('annotations must be nonempty')
        rows={row['caseIndex']:row for row in read_review(root,kb,run)['annotations']}
        seen=set()
        for annotation in annotations:
            index=annotation.get('caseIndex')
            if type(index) is not int or not 0<=index<len(outputs) or index in seen: raise ValueError('Invalid or duplicate caseIndex')
            seen.add(index)
            if annotation.get('outputHash')!=(outputs[index].get('outputHash') or output_hash(outputs[index])): raise ValueError('Annotation does not match original answer outputHash')
            if annotation.get('support') not in LABELS or annotation.get('failureStage') not in STAGES: raise ValueError('Invalid support or failureStage')
            reviewer=annotation.get('reviewer','').strip()
            if not reviewer or len(reviewer)>100: raise ValueError('Human reviewer is required')
            rows[index]={'caseIndex':index,'outputHash':annotation['outputHash'],'support':annotation['support'],
                'failureStage':annotation['failureStage'],'reviewer':reviewer,'note':str(annotation.get('note',''))[:2000]}
        values=list(rows.values()); determinate=[x for x in values if x['support']!='insufficient']
        result={'runId':run,'revision':uuid.uuid4().hex,'updatedAt':datetime.now(timezone.utc).isoformat(),
            'annotations':sorted(values,key=lambda x:x['caseIndex']),'total':len(outputs),'coverage':len(values)/len(outputs),
            'supportRate':sum(x['support']=='supported' for x in determinate)/len(determinate) if determinate else None,
            'unsupportedRate':sum(x['support']=='unsupported' for x in determinate)/len(determinate) if determinate else None,
            'failureStages':{stage:sum(x['failureStage']==stage for x in values) for stage in sorted(STAGES)},
            'insufficientCount':sum(x['support']=='insufficient' for x in values),
            'protocol':'Judge each answer against the retrieved source and question conditions. supported=all material claims supported; unsupported=any material claim contradicted/invented; insufficient=cannot decide. Rates exclude insufficient and unreviewed; coverage includes insufficient. This is human annotation, not automatic truth.'}
        directory=root/'support-reviews'/str(int(kb))/run;directory.mkdir(parents=True,exist_ok=True)
        write_json(directory/(result['revision']+'.json'),result);write_json(directory/'latest.json',result)
        return result
