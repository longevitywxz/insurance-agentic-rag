import json
from fastapi import APIRouter, File, Form, UploadFile, HTTPException
from app.models.schemas import EvaluationRequest
from app.services.evaluation import sample_dataset

from app.models.schemas import (
    AgentRequest,
    AgentResponse,
    ChatRequest,
    ChatResponse,
    ChunkListResponse,
    EvaluationResponse,
    FeedbackRequest,
    FeedbackResponse,
    IndexResponse,
    ModelStatusResponse,
    PromptPreviewResponse,
    QueryExplainResponse,
    QueryLogListResponse,
    TextIndexRequest,
    UrlIndexRequest,
)
from app.services.agent_engine import AgentEngine
from app.services.rag_engine import RagEngine

router = APIRouter()
rag_engine = RagEngine()
agent_engine = AgentEngine(rag_engine)


@router.post("/documents/index", response_model=IndexResponse)
def index_document(
    kb_id: int = Form(...),
    doc_id: int = Form(...),
    chunk_size: int = Form(800),
    chunk_overlap: int = Form(120),
    file: UploadFile = File(...),
) -> IndexResponse:
    data = file.file.read()
    chunk_count = rag_engine.index_document(kb_id, doc_id, file.filename or "document.txt",
                                            data, chunk_size, chunk_overlap)
    return IndexResponse(chunkCount=chunk_count)


@router.post("/documents/index-url", response_model=IndexResponse)
def index_url(request: UrlIndexRequest) -> IndexResponse:
    chunk_count = rag_engine.index_url(
        request.kbId,
        request.docId,
        request.url,
        request.chunkSize,
        request.chunkOverlap,
    )
    return IndexResponse(chunkCount=chunk_count)


@router.post("/documents/index-text", response_model=IndexResponse)
def index_text(request: TextIndexRequest) -> IndexResponse:
    chunk_count = rag_engine.index_text(
        request.kbId,
        request.docId,
        request.filename,
        request.content,
        request.chunkSize,
        request.chunkOverlap,
    )
    return IndexResponse(chunkCount=chunk_count)


@router.post("/chat/completions", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    answer, references, query_id = rag_engine.answer(
        request.kbId,
        request.question,
        request.searchMode,
        request.topK,
        request.rerankTopN,
        request.scoreThreshold,
    )
    return ChatResponse(queryId=query_id, answer=answer, references=references)


@router.post("/chat/explain", response_model=QueryExplainResponse)
def explain(request: ChatRequest) -> QueryExplainResponse:
    return rag_engine.explain(
        request.kbId,
        request.question,
        request.searchMode,
        request.topK,
        request.rerankTopN,
        request.scoreThreshold,
    )


@router.post("/agent/run", response_model=AgentResponse)
def run_agent(request: AgentRequest) -> AgentResponse:
    return agent_engine.run(request.kbId, request.input, request.tools)


@router.get("/kb/{kb_id}/chunks", response_model=ChunkListResponse)
def chunks(kb_id: int, doc_id: int | None = None) -> ChunkListResponse:
    return ChunkListResponse(chunks=rag_engine.chunks(kb_id, doc_id))


@router.delete("/kb/{kb_id}/documents/{doc_id}")
def delete_document(kb_id: int, doc_id: int) -> dict[str, int]:
    return {"deleted": rag_engine.delete_document(kb_id, doc_id)}


@router.post("/kb/{kb_id}/reset")
def reset_kb(kb_id: int) -> dict[str, bool]:
    rag_engine.reset_kb(kb_id)
    return {"reset": True}


@router.get("/kb/{kb_id}/query-logs", response_model=QueryLogListResponse)
def query_logs(kb_id: int) -> QueryLogListResponse:
    return QueryLogListResponse(logs=rag_engine.query_logs(kb_id))


@router.get("/kb/{kb_id}/query/{query_id}/prompt", response_model=PromptPreviewResponse)
def prompt_preview(kb_id: int, query_id: str) -> PromptPreviewResponse:
    return rag_engine.prompt_preview(kb_id, query_id)


@router.post("/kb/{kb_id}/query/{query_id}/feedback", response_model=FeedbackResponse)
def feedback(kb_id: int, query_id: str, request: FeedbackRequest) -> FeedbackResponse:
    return rag_engine.save_feedback(kb_id, query_id, request)


@router.post('/kb/{kb_id}/evaluate')
def evaluate(kb_id: int, request: EvaluationRequest | None = None):
    request = request or EvaluationRequest()
    return rag_engine.evaluate(kb_id, request.cases, request.generate, request.topK, request.datasetRole, request.resume)


@router.get('/kb/{kb_id}/evaluation')
def last_evaluation(kb_id: int):
    path = rag_engine.settings.storage_dir / f'kb_{kb_id}_evaluation.json'
    if not path.exists():
        raise HTTPException(404, '尚未运行评测。')
    return json.loads(path.read_text(encoding='utf-8'))


@router.get('/evaluation/sample')
def evaluation_sample():
    return sample_dataset()


@router.post('/kb/{kb_id}/reindex')
def reindex(kb_id: int):
    return {'chunkCount': rag_engine.index_store.reindex(kb_id)}


@router.get("/model/status", response_model=ModelStatusResponse)
def model_status() -> ModelStatusResponse:
    return rag_engine.model_status()


@router.post('/kb/{kb_id}/documents/{doc_id}/reindex')
def reindex_document(kb_id:int,doc_id:int):
    store=rag_engine.index_store
    with store.lock:
        chunks=store.list_chunks(str(kb_id),str(doc_id))
        if not chunks: raise ValueError('No retained chunks; upload original source again')
        count=store.index_chunks(str(kb_id),str(doc_id),chunks[0].filename,[(c.content,c.page_no) for c in chunks])
        return {'chunkCount':count}

@router.get('/kb/{kb_id}/evaluation/{run_id}/support')
def support_review(kb_id:int,run_id:str):
    from app.services.review_support import read_review
    return read_review(rag_engine.settings.storage_dir,kb_id,run_id)

@router.post('/kb/{kb_id}/evaluation/{run_id}/support')
def support_review_save(kb_id:int,run_id:str,payload:dict):
    from app.services.review_support import save_review
    return save_review(rag_engine.settings.storage_dir,kb_id,run_id,payload)

@router.get('/model/preflight')
def model_preflight():
    from app.services.preflight import configuration_check
    return configuration_check(rag_engine.settings)

@router.get('/evaluation/acceptance')
def acceptance_dataset():
    from pathlib import Path
    return json.loads((Path(__file__).resolve().parents[1]/'data'/'rag-acceptance-20261122.json').read_text(encoding='utf-8'))
