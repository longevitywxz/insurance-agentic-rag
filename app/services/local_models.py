"""Optional local BGE/FAISS adapters migrated from the retrieval experiment project."""
from functools import lru_cache
from pathlib import Path
from threading import RLock

from app.services.providers import ProviderError

_lock = RLock()


@lru_cache(maxsize=2)
def _encoder(name, rerank=False):
    try:
        from sentence_transformers import SentenceTransformer, CrossEncoder
        with _lock:
            cls = CrossEncoder if rerank else SentenceTransformer
            return cls(name, device='cpu', local_files_only=True)
    except (ImportError, OSError, ValueError) as exc:
        raise ProviderError('本地模型或依赖不可用。安装 requirements-local.txt，并配置已下载的模型目录；不会自动下载或回退。') from exc


class LocalModels:
    def __init__(self, settings):
        self.settings = settings

    def embed(self, texts):
        if not texts:
            return []
        model = _encoder(self.settings.local_embedding_model)
        with _lock:
            return model.encode(texts, normalize_embeddings=True, batch_size=16,
                                show_progress_bar=False).tolist()

    def rerank(self, question, documents):
        if not documents:
            return []
        model = _encoder(self.settings.local_rerank_model, True)
        with _lock:
            scores = model.predict([(question, doc) for doc in documents])
        return sorted(enumerate(float(s) for s in scores), key=lambda row: row[1], reverse=True)


def vector_scores(query, vectors, backend='json'):
    if not vectors:
        return []
    if any(len(v) != len(query) for v in vectors):
        raise ProviderError('向量维度不一致，请重建索引。')
    if backend == 'json':
        return [sum(a * b for a, b in zip(query, v)) for v in vectors]
    if backend != 'faiss':
        raise ValueError('RAG_VECTOR_BACKEND must be json or faiss')
    try:
        import faiss
        import numpy as np
    except ImportError as exc:
        raise ProviderError('FAISS本地依赖未安装，请安装 requirements-local.txt 或选择 RAG_VECTOR_BACKEND=json。') from exc
    matrix = np.asarray(vectors, dtype='float32')
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    scores, ids = index.search(np.asarray([query], dtype='float32'), len(vectors))
    ordered = [0.] * len(vectors)
    for i, score in zip(ids[0], scores[0]):
        ordered[int(i)] = float(score)
    return ordered
