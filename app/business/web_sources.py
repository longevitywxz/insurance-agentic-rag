"""Owner-controlled refreshes. Failed fetch never impersonates fresh evidence."""
import time
from fastapi import APIRouter,Depends,HTTPException
from pydantic import BaseModel,Field,ConfigDict
from sqlalchemy import select,update
from app.business.database import Session,web_sources,documents
from app.business.lifecycle import owned_kb,kb_operation,retain_source,change,apply_index,delete_index
from app.business.security import current_user
from app.services.public_web import checked_url,fetch_source

router=APIRouter(prefix='/api/kb')
class SourceInput(BaseModel):
    model_config=ConfigDict(extra='forbid')
    url:str=Field(max_length=2000)
    ttlSeconds:int=Field(default=86400,ge=300,le=604800)

def source_rows(kb_id):
    with Session() as db:return [dict(r) for r in db.execute(select(web_sources).where(web_sources.c.kb_id==kb_id,web_sources.c.enabled.is_(True))).mappings()]

def display(row):
    return {**row,'fresh':row['status']=='READY' and time.time()-row['last_success']<row['ttl_seconds']}

@router.get('/{kb_id}/web-sources')
def listing(kb_id:int,user=Depends(current_user)):
    owned_kb(kb_id,user)
    return {'sources':[display(r) for r in source_rows(kb_id)],'refreshPolicy':'on-demand, no background crawl',
            'examples':['https://support.apple.com/zh-cn/105099','https://support.apple.com/zh-cn/111750']}

@router.post('/{kb_id}/web-sources')
def add(kb_id:int,body:SourceInput,user=Depends(current_user)):
    owned_kb(kb_id,user);url=checked_url(body.url)
    with kb_operation(kb_id):
        rows=source_rows(kb_id)
        for r in rows:
            if r['url']==url:return display(r)
        if len(rows)>=3:raise HTTPException(409,'At most 3 enabled sources per knowledge base')
        with Session.begin() as db:
            ident=db.execute(web_sources.insert().values(kb_id=kb_id,url=url,ttl_seconds=body.ttlSeconds)).inserted_primary_key[0]
    return next(display(r) for r in source_rows(kb_id) if r['id']==ident)

def _update(ident,**values):
    with Session.begin() as db:db.execute(update(web_sources).where(web_sources.c.id==ident).values(**values))

def refresh_one(kb_id,ident,user,rag,force=False):
    kb=owned_kb(kb_id,user)
    with kb_operation(kb_id):
        row=next((r for r in source_rows(kb_id) if r['id']==ident),None)
        if not row:raise HTTPException(404,'Source not found')
        if not force and display(row)['fresh']:return {**display(row),'result':'cached'}
        if time.time()-row['last_checked']<30:raise HTTPException(429,'Source refresh cooling down; retry after 30 seconds')
        _update(ident,last_checked=time.time())
        try:
            snapshot=fetch_source(row['url'],row['etag'],row['last_modified'])
            doc=None
            if row['document_id']:
                with Session() as db:doc=db.execute(select(documents).where(documents.c.id==row['document_id'])).mappings().first()
            unchanged=(snapshot.not_modified or snapshot.sha256==row['sha256'])
            if snapshot.not_modified and (not doc or not row['sha256']):raise ValueError('304 without retained document')
            if not doc:
                with Session.begin() as db:
                    doc_id=db.execute(documents.insert().values(knowledge_base_id=kb_id,created_by_id=user['id'],filename='web-source.txt',file_type='txt',file_path='pending-source')).inserted_primary_key[0]
                _update(ident,document_id=doc_id)
            else:doc_id=doc['id']
            if not unchanged:
                content=('来源URL：'+snapshot.url+'\n资料标题：'+snapshot.title+'\n正文版本SHA256：'+snapshot.sha256+'\n'+snapshot.text).encode()
                path=retain_source(doc_id,content)
                change(doc_id,file_path=path,filename=snapshot.title[:290]+'.txt',file_type='txt')
                _update(ident,title=snapshot.title,sha256=snapshot.sha256,etag=snapshot.etag,last_modified=snapshot.last_modified)
            if not unchanged or not doc or doc['status'] not in ('READY','INDEXED'):
                with Session() as db:current=dict(db.execute(select(documents).where(documents.c.id==doc_id)).mappings().one())
                apply_index(current,kb,rag)
            _update(ident,status='READY',error=None,last_success=time.time())
            result='unchanged' if unchanged else 'updated'
        except Exception as exc:
            detail=str(exc) if isinstance(exc,ValueError) else 'source fetch/index failed; old snapshot may remain'
            _update(ident,status='FAILED',error=type(exc).__name__+': '+detail[:240])
            raise HTTPException(502,'Source refresh failed; old data is not marked fresh. Check source/robots/network/index and retry.') from None
    return {**display(next(r for r in source_rows(kb_id) if r['id']==ident)),'result':result}

@router.post('/{kb_id}/web-sources/{ident}/refresh')
def refresh(kb_id:int,ident:int,user=Depends(current_user)):
    from app.business.routes import rag
    return refresh_one(kb_id,ident,user,rag,force=True)

def ensure_fresh(kb_id,user,rag):
    rows=source_rows(kb_id)
    if not rows:raise HTTPException(409,'No configured web sources; add a source first')
    return [refresh_one(kb_id,r['id'],user,rag) for r in rows]

@router.delete('/{kb_id}/web-sources/{ident}')
def remove(kb_id:int,ident:int,user=Depends(current_user)):
    from app.business.routes import rag
    owned_kb(kb_id,user)
    with kb_operation(kb_id):
        row=next((r for r in source_rows(kb_id) if r['id']==ident),None)
        if not row:raise HTTPException(404,'Source not found')
        if row['document_id']:
            with Session() as db:doc=db.execute(select(documents).where(documents.c.id==row['document_id'])).mappings().first()
            if doc:delete_index(dict(doc),rag)
        _update(ident,enabled=False,status='REMOVED')
    return {'removed':True}

@router.post('/{kb_id}/ops/sync-milvus')
def sync(kb_id:int,user=Depends(current_user)):
    from app.business.routes import rag
    owned_kb(kb_id,user)
    with kb_operation(kb_id):return rag.index_store.sync_vectors(str(kb_id))
