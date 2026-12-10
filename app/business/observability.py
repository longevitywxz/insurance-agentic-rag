"""Safe thread diagnostics: ownership first, narrow fields only."""
from fastapi import APIRouter, Depends
import json
from .security import current_user
from .insurance_chat import owned, public_agent

router = APIRouter(prefix='/api/insurance', tags=['observability'])


@router.get('/threads/{ident}/trace')
def trace(ident: str, user=Depends(current_user)):
    row = owned(ident, user)
    payload = json.loads(row['payload_json'])
    messages = payload.get('messages', [])
    run = payload.get('run') or {}
    return {'threadId': ident, 'revision': row.get('revision'),
            'state': run.get('state'), 'runId': run.get('runId'),
            'agent': public_agent(run.get('agent')),
            'evidenceCount': len(run.get('evidence') or []),
            'messages': [{key: item[key] for key in ('requestId','role','status','createdAt') if key in item}
                         for item in messages],
            'note': 'Only operational identifiers are exported; no raw prompts or provider response. Use the authenticated thread view for evidence.'}
