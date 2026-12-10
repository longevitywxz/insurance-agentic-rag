"""Evidence-labeled retrieval evaluation; generation is an explicit opt-in."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import re
import time
import uuid
from pathlib import Path

from app.services.text_processing import tokenize
from app.services.json_storage import write_json
from app.services.review_support import output_hash

DATA_ROOT = Path(__file__).resolve().parents[1] / 'data'


def implementation_fingerprint():
    root=Path(__file__).resolve().parents[1]
    names=['services/providers.py','services/rag_engine.py','services/index_store.py',
           'services/evaluation.py','services/text_processing.py','models/schemas.py','services/answer_contract.py','services/evidence_gate.py']
    return hashlib.sha256(''.join(hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names).encode()).hexdigest()


def sample_dataset():
    return json.loads((DATA_ROOT / 'rag-learning-set.json').read_text(encoding='utf-8'))


def validate_dataset(cases):
    if not isinstance(cases, list) or not 1 <= len(cases) <= 200:
        raise ValueError('评测集必须有 1–200 个用例。')
    for i, case in enumerate(cases, 1):
        if not isinstance(case, dict) or not isinstance(case.get('question'), str) or not case['question'].strip():
            raise ValueError(f'第 {i} 题缺少 question。')
        if len(case['question']) > 2000:
            raise ValueError(f'第 {i} 题问题过长。')
        if not isinstance(case.get('answer'), str) or not case['answer'].strip():
            raise ValueError(f'第 {i} 题缺少标准答案 answer。')
        evidence = case.get('evidence')
        if not isinstance(evidence, list):
            raise ValueError(f'第 {i} 题 evidence 必须是列表。')
        if case.get('unanswerable') is True:
            if evidence:
                raise ValueError(f'第 {i} 题无答案时 evidence 必须为空。')
        elif not evidence:
            raise ValueError(f'第 {i} 题必须标注证据；无答案题请设置 unanswerable=true。')
        for item in evidence:
            if not isinstance(item, dict) or not all(isinstance(item.get(k), str) and item[k].strip() for k in ('filename', 'quote')):
                raise ValueError(f'第 {i} 题证据必须含 filename 和 quote 原文。')
    return cases


def retrieval_metrics(ranked_ids, gold):
    if not gold:
        return dict(recallAt1=None, recallAt3=None, recallAt5=None, mrr=None, hitAt5=None)
    return {
        **{f'recallAt{k}': len(set(ranked_ids[:k]) & gold) / len(gold) for k in (1, 3, 5)},
        'mrr': next((1 / rank for rank, item in enumerate(ranked_ids, 1) if item in gold), 0.0),
        'hitAt5': float(bool(set(ranked_ids[:5]) & gold)),
    }


def answer_f1(answer, gold):
    def tokens(text):
        return tokenize(re.sub(r'\[\d+\]', '', text))
    predicted, expected = tokens(answer), tokens(gold)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    return 2 * overlap / (len(predicted) + len(expected)) if predicted or expected else 1.0


def mean(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return round(sum(values) / len(values), 6) if values else None


class Evaluator:
    def __init__(self, engine):
        self.engine = engine
        self.store = engine.index_store

    def run(self, kb_id, cases=None, generate=False, top_k=8, dataset_role="unspecified", resume=False):
        cases = validate_dataset(cases if cases is not None else sample_dataset()['cases'])
        chunks = self.store.list_chunks(str(kb_id))
        labels = []
        for case in cases:
            gold = set()
            for evidence in case['evidence']:
                matched = {c.chunk_id for c in chunks if c.filename == evidence['filename'] and evidence['quote'] in c.content}
                if not matched:
                    raise ValueError(f'证据未在当前索引找到：{evidence["filename"]} / {evidence["quote"][:40]}。请先导入匹配资料或修正评测集。')
                gold.update(matched)
            labels.append(gold)
        digest = lambda value: hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        checkpoint_key=digest({'cases':cases,'corpus':[(c.chunk_id,c.content) for c in chunks],
            'fingerprint':self.engine.settings.fingerprint,'models':self.engine.model_status().model_dump(),
            'prompt':self.engine._system_prompt(),'topK':top_k,'generate':generate,'role':dataset_role,
            'contextChars':self.engine.settings.context_chars,'rerankEnabled':self.engine.settings.rerank_enabled,
            'vectorBackend':self.engine.settings.vector_backend,'chunkStrategy':self.engine.settings.chunk_strategy,
            'generationTopN':5,'scoreThreshold':0.0,'implementation':implementation_fingerprint(),'protocol':'evidence-support-v3'})
        progress_dir=self.engine.settings.storage_dir/'evaluation-progress'/str(kb_id)
        progress_dir.mkdir(parents=True,exist_ok=True)
        checkpoint=progress_dir/(checkpoint_key+'.json')
        progress={'retrieval':{},'generation':{},'errors':[],'complete':False}
        if resume and checkpoint.exists():progress=json.loads(checkpoint.read_text(encoding='utf-8'))
        if resume and progress.get('complete'):return progress['report']
        def record_error(stage,error):
            from app.services.providers import ProviderError
            progress['errors'].append({'at':datetime.now(timezone.utc).isoformat(),'stage':stage,
                'error':str(error) if isinstance(error,ProviderError) else type(error).__name__})
            if resume:write_json(checkpoint,progress)
        specs = [('BM25', 'keyword', False)]
        if self.engine.settings.mode != 'offline':
            specs += [('Vector', 'vector', False), ('Hybrid RRF', 'hybrid', False)]
            if self.engine.settings.rerank_enabled:
                specs += [('Hybrid RRF + Rerank', 'hybrid', True)]
        strategies = []
        all_rows = []
        # All baselines return the same top_k to keep Recall@5 and MRR comparable.
        for name, mode, rerank in specs:
            rows = []
            for index, (case, gold) in enumerate(zip(cases, labels), 1):
                cache_key=name+':'+str(index)
                if resume and cache_key in progress['retrieval']:
                    rows.append(progress['retrieval'][cache_key]);continue
                started = time.perf_counter()
                try:
                    hits = self.store.search(str(kb_id), case['question'], mode, top_k, top_k if rerank else 0)
                except Exception as error:
                    record_error(cache_key,error);raise
                ids = [h.chunk.chunk_id for h in hits]
                row = {'id': case.get('id', str(index)), 'question': case['question'],
                       'unanswerable': case.get('unanswerable', False), 'strategy': name,
                       'goldChunkIds': sorted(gold), 'retrievedChunkIds': ids,
                       'latencyMs': round((time.perf_counter() - started) * 1000, 2),
                       **retrieval_metrics(ids, gold)}
                rows.append(row)
                if resume:
                    progress['retrieval'][cache_key]=row;write_json(checkpoint,progress)
            strategies.append({'strategy': name, **{k: mean(rows, k) for k in ('recallAt1', 'recallAt3', 'recallAt5', 'mrr', 'hitAt5', 'latencyMs')}})
            all_rows.extend(rows)
        generation_rows = []
        if generate:
            mode = 'hybrid' if self.engine.settings.mode != 'offline' else 'keyword'
            for number,(case,gold) in enumerate(zip(cases,labels),1):
                cache_key=str(number)
                if resume and cache_key in progress['generation']:
                    generation_rows.append(progress['generation'][cache_key]);continue
                gen_started=time.perf_counter()
                try:
                    result=self.engine.explain(kb_id,case['question'],mode,top_k,5)
                except Exception as error:
                    record_error('generation:'+cache_key,error);raise
                refused = result.confidenceStatus != 'grounded'
                semantic_refusal = result.answerStatus in ('model_refusal', 'no_evidence','evidence_insufficient')
                ids = [ref.chunkId for ref in result.references]
                # Measure raw provider output before the UI safety guard changes it.
                cited = set(int(x) for x in re.findall(r'\[(\d+)\]', result.rawAnswer or ''))
                if result.answerProtocol=='structured':
                    cited={item['source'] for item in (result.evidenceContract or {}).get('evidence',[])}
                valid = {i for i in cited if 1 <= i <= len(ids)}
                generation_rows.append({'question': case['question'], 'answer': result.answer,
                    'latencyMs':round((time.perf_counter()-gen_started)*1000,2),
                    'queryId':result.queryId,'references':[ref.model_dump() for ref in result.references],
                    'expectedEvidence':case['evidence'],'category':case.get('category','unspecified'),
                    'rawAnswer': result.rawAnswer, 'modelCalled': result.modelCalled, 'answerStatus': result.answerStatus,
                    'answerProtocol':result.answerProtocol,'evidenceContract':result.evidenceContract,
                    'contractValidationError':result.contractValidationError,'conditionCompleteness':result.conditionCompleteness,
                    'goldAnswer': case['answer'], 'unanswerable': case.get('unanswerable', False),
                    'refused': refused, 'answerF1': answer_f1(result.answer, case['answer']) if gold else None,
                    'citationValidity': (len(valid) / len(cited) if cited else 0.0) if result.modelCalled and result.answerStatus != 'model_refusal' else None,
                    'inconsistentResponse':float(result.answerStatus=='inconsistent_response') if result.modelCalled else None,
                    'citationInvalid': float(result.answerStatus == 'citation_invalid') if result.modelCalled else None,
                    'citationEvidencePrecision': sum(ids[i - 1] in gold for i in valid) / len(valid) if valid and gold else (0.0 if gold else None),
                    'refusalCorrect': float(semantic_refusal) if not gold else None,
                    'falseRefusal': float(refused) if gold else None})
                if resume:
                    progress['generation'][cache_key]=generation_rows[-1];write_json(checkpoint,progress)
        for i,row in enumerate(generation_rows):
            row['caseIndex']=i
            row['outputHash']=output_hash(row)
            row['outputHashScheme']='qa+evidence-v2'
            row['humanSupport']=None
            row['failureStage']=None
        digest = lambda data: hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        report = {'runId': uuid.uuid4().hex, 'createdAt': datetime.now(timezone.utc).isoformat(),
                  'kbId': kb_id, 'mode': self.engine.settings.mode, 'total': len(cases),
                  'answerable': sum(bool(gold) for gold in labels), 'unanswerable': sum(not gold for gold in labels),
                  'topK': top_k, 'mrrCutoff': top_k, 'datasetHash': digest(cases),
                  'corpusHash': digest([{'id': c.chunk_id, 'text': c.content} for c in chunks]),
                  'models': self.engine.model_status().model_dump(),
                  'chunkStrategy': self.engine.settings.chunk_strategy,
                  'vectorBackend': self.engine.settings.vector_backend,
                  'strategies': strategies, 'cases': all_rows,
                  'generationEvaluated': generate, 'generationCases': generation_rows,
                  'generationAttempts': sum(row['modelCalled'] for row in generation_rows),
                  'generation': {k: mean(generation_rows, k) for k in ('answerF1', 'citationValidity', 'inconsistentResponse', 'citationInvalid', 'citationEvidencePrecision', 'refusalCorrect', 'falseRefusal')},
                  'hallucinationRate': None,
                  'humanSupportRate': None,
                  'datasetRole': 'development' if cases == sample_dataset()['cases'] else dataset_role,
                  'evaluationProtocol': 'evidence-support-v3',
                  'implementationHash':implementation_fingerprint(),
                  'contextChars':self.engine.settings.context_chars,
                  'rerankEnabled':self.engine.settings.rerank_enabled,
                  'promptHash':digest(self.engine._system_prompt()),
                  'resumable':resume,'checkpointErrors':progress['errors'],
                  'notes': ['Recall/MRR 仅对有答案题计算；MRR 截断于 topK。', '无答案题单独评估拒答，不计检索得分。',
                            '引用有效性只检查编号；证据命中也不等于语义正确。幻觉需人工核对。',
                            '引用有效性基于未拦截前的生成文本；合规模型拒答不要求引用，缺失或非法引用记0。citationInvalid以实际生成次数为分母。',
                            'refusalCorrect只奖励模型明确拒答或检索无证据，不奖励非法引用拦截。',
                            '内置题集为合成教学集，适合回归验收，不能代表真实业务效果。']}
        path = self.engine.settings.storage_dir / f'kb_{kb_id}_evaluation.json'
        # Preserve each run before updating the backwards-compatible latest pointer.
        history = self.engine.settings.storage_dir / 'evaluation-history' / str(kb_id)
        history.mkdir(parents=True, exist_ok=True)
        write_json(history / f'{report["runId"]}.json', report)
        write_json(path, report)
        if resume:
            progress.update(complete=True,report=report);write_json(checkpoint,progress)
        return report
