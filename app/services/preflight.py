from urllib.parse import urlsplit

def configuration_check(settings):
    issues=[]
    if settings.mode!='live': issues.append('RAG_MODE is not live; local extraction is not model generation')
    key=settings.api_key.strip()
    if len(key)<12 or any(x in key.lower() for x in ('placeholder','your_key','your-api','请','填写')): issues.append('RAG_API_KEY missing or placeholder')
    for name,value in [('RAG_BASE_URL',settings.base_url),('RAG_RERANK_URL',settings.rerank_url)]:
        p=urlsplit(value)
        if p.scheme!='https' or not p.hostname or p.username or p.password or p.query: issues.append(name+' must be a credential-free HTTPS endpoint')
    if not settings.embedding_model.strip() or not settings.llm_model.strip(): issues.append('Model names are required')
    if not 0<settings.timeout<=300: issues.append('Timeout must be in (0,300]')
    return {'configurationReady':not issues,'credentialPresent':bool(key),'mode':settings.mode,'issues':issues,
        'supplierVerified':False,'networkCalls':0,'note':'Configuration presence is not proof of authorization or model quality.'}
