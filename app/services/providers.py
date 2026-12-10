"""Explicit HTTP adapters. A model failure never falls back to demo output."""
import json
import math
import re
import socket
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from urllib.parse import urlsplit
from app.services.json_storage import append_json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REFUSAL = '知识库中没有足够依据，无法回答这个问题。'
_agent_policy = ContextVar('insurance_provider_policy', default=False)
_agent_usage = ContextVar('insurance_provider_usage', default=None)


@contextmanager
def agent_request_usage(observer):
    """Observe every nested HTTP attempt before dispatch, including embedding/rerank."""
    previous = _agent_usage.get()
    def notify(operation):
        if previous is not None and previous is not observer:
            previous(operation)
        observer(operation)
    token = _agent_usage.set(notify)
    try:
        yield
    finally:
        _agent_usage.reset(token)


@contextmanager
def bounded_agent_requests():
    token = _agent_policy.set(True)
    try:
        yield
    finally:
        _agent_policy.reset(token)


class ProviderError(RuntimeError):
    pass


class ModelClient:
    def __init__(self, settings):
        self.settings = settings

    def _post(self, url, payload, *, timeout=None, attempts=None):
        if not self.settings.api_key or self.settings.api_key.startswith('请'):
            raise ProviderError('请在 ai-service/.env 填写 RAG_API_KEY，核对 RAG_BASE_URL 所属地域后重启 AI 服务。')
        operation = urlsplit(url).path.rsplit('/',1)[-1]
        if _agent_policy.get():
            timeout = min(20, self.settings.timeout)
            attempts = 1
        attempts = max(1,min(3,int(attempts if attempts is not None else getattr(self.settings,'max_attempts',2))))
        for attempt in range(1,attempts+1):
            observer = _agent_usage.get()
            if observer is not None:
                observer(operation)
            started=time.perf_counter()
            audit={'callId':uuid.uuid4().hex,'at':datetime.now(timezone.utc).isoformat(),
                   'operation':operation,'model':payload.get('model'),'attempt':attempt,
                   'mode':self.settings.mode,'endpointHost':urlsplit(url).hostname,'usage':None}
            retry=False; delay=1.0
            try:
                request = Request(url,json.dumps(payload,ensure_ascii=False).encode(),headers={
                    'Content-Type':'application/json','Authorization':f'Bearer {self.settings.api_key}'})
                opener=urlopen
                if getattr(self.settings,'model_proxy','')=='direct':
                    from urllib.request import build_opener,ProxyHandler
                    opener=build_opener(ProxyHandler({})).open
                with opener(request,timeout=timeout if timeout is not None else self.settings.timeout) as response:
                    result=json.load(response)
                    audit['httpStatus']=response.status
                    if not isinstance(result,dict):
                        raise ValueError('Provider envelope must be a JSON object')
                    usage=result.get('usage',{})
                    audit['usage']={key:value for key,value in usage.items() if isinstance(value,(int,float)) and not isinstance(value,bool)} if isinstance(usage,dict) else None
                audit['outcome']='success'
                return result
            except HTTPError as exc:
                audit.update(httpStatus=exc.code,outcome='http_error')
                guidance={401:'密钥无效或地域不匹配',403:'模型未授权',429:'调用限流或额度不足',400:'检查模型名、参数和接口地域'}
                message=f'模型服务 {operation} HTTP {exc.code}：{guidance.get(exc.code,"服务暂不可用")}。'
                retry=exc.code in (429,500,502,503,504)
                if exc.headers and exc.headers.get('Retry-After'):
                    try: delay=max(1,float(exc.headers['Retry-After']))
                    except ValueError: retry=False
                    if delay>10: retry=False
            except (URLError,TimeoutError,socket.timeout):
                audit.update(httpStatus=None,outcome='connection_or_timeout')
                message=f'模型服务 {operation} 连接失败或超时，请检查网络、接口地址和 RAG_TIMEOUT_SECONDS。'
                retry=True
            except (ValueError,UnicodeError):
                audit.update(httpStatus=None,outcome='invalid_json')
                message=f'模型服务 {operation} 返回了无效 JSON 对象。'
            finally:
                audit['elapsedMs']=round((time.perf_counter()-started)*1000,2)
                append_json(self.settings.storage_dir/'provider-calls.json',audit,10000)
            if not retry or attempt==attempts:
                raise ProviderError(message) from None
            time.sleep(delay)

    def embed(self, texts):
        if self.settings.mode == 'local':
            from app.services.local_models import LocalModels
            return LocalModels(self.settings).embed(texts)
        vectors = []
        for start in range(0, len(texts), 10):
            batch = texts[start:start + 10]
            result = self._post(self.settings.base_url + '/embeddings', {
                'model': self.settings.embedding_model, 'input': batch, 'encoding_format': 'float'})
            try:
                rows = sorted(result['data'], key=lambda item: item['index'])
                if [row['index'] for row in rows] != list(range(len(batch))):
                    raise ValueError()
                for row in rows:
                    vector = [float(x) for x in row['embedding']]
                    norm = math.sqrt(sum(x * x for x in vector))
                    if not vector or not math.isfinite(norm) or norm == 0:
                        raise ValueError()
                    vectors.append([x / norm for x in vector])
            except (KeyError, TypeError, ValueError):
                raise ProviderError('Embedding 响应缺失、数量错误或向量无效。') from None
        if vectors and len({len(x) for x in vectors}) != 1:
            raise ProviderError('Embedding 向量维度不一致。')
        return vectors

    def generate(self, system, user):
        result = self._post(self.settings.base_url + '/chat/completions', {
            'model': self.settings.llm_model, 'messages': [
                {'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
            'temperature': 0, 'max_tokens': 1000, 'enable_thinking': False})
        try:
            answer = result['choices'][0]['message']['content']
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError()
            return answer.strip()
        except (KeyError, IndexError, TypeError, ValueError):
            raise ProviderError('模型返回空答案或不兼容的生成响应。') from None

    def chat_tools(self, messages, *, tools, tool_choice='auto'):
        """A bounded real Function Calling request; no hidden retries in an Agent."""
        payload = {
            'model': self.settings.llm_model, 'messages': messages,
            'tools': tools, 'tool_choice': tool_choice,
            'temperature': 0, 'max_tokens': 1000, 'enable_thinking': False,
        }
        # A review must either gather evidence or finish, never do both against
        # the same pre-tool context. Keep other callers' parallel policy intact.
        if any(t.get('function', {}).get('name') == 'finish_clause_review' for t in tools):
            payload['parallel_tool_calls'] = False
        result = self._post(self.settings.base_url + '/chat/completions', payload,
                            timeout=min(20, self.settings.timeout), attempts=1)
        try:
            message = result['choices'][0]['message']
            if not isinstance(message, dict) or message.get('role') != 'assistant':
                raise ValueError()
            calls = message.get('tool_calls', [])
            if not isinstance(calls, list) or len(calls) > 4:
                raise ValueError()
            if not calls and not isinstance(message.get('content'), str):
                raise ValueError()
            return {k: message[k] for k in ('role', 'content', 'tool_calls') if k in message}
        except (KeyError, IndexError, TypeError, ValueError):
            raise ProviderError('模型返回了不兼容的工具调用响应。') from None

    def rerank(self, question, documents):
        if self.settings.mode == 'local':
            from app.services.local_models import LocalModels
            return LocalModels(self.settings).rerank(question, documents)
        result = self._post(self.settings.rerank_url, {
            'model': self.settings.rerank_model, 'input': {'query': question, 'documents': documents},
            'parameters': {'top_n': len(documents), 'return_documents': False}})
        try:
            scores = [(int(row['index']), float(row['relevance_score'])) for row in result['output']['results']]
            if sorted(i for i, _ in scores) != list(range(len(documents))) or any(not math.isfinite(s) for _, s in scores):
                raise ValueError()
            return sorted(scores, key=lambda x: x[1], reverse=True)
        except (KeyError, TypeError, ValueError):
            raise ProviderError('重排服务返回无效索引或分数。') from None


def validate_answer(answer, reference_count):
    """Checks citation existence only, NOT entailment or truthfulness."""
    stripped=answer.strip()
    ids=[int(x) for x in re.findall(r'\[(\d+)\]',answer)]
    if stripped==REFUSAL or (not ids and len(stripped)<100 and any(x in stripped for x in ('无法回答','没有足够依据','依据不足'))):
        return REFUSAL,False
    if REFUSAL in stripped and stripped!=REFUSAL:
        return '模型输出同时包含回答和拒答，已拦截。请核对原文。',False
    if not ids or any(i<1 or i>reference_count for i in ids):
        return '生成答案缺少有效引用，已拦截。请检查资料或重新提问。',False
    return answer,True
