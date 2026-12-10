from __future__ import annotations

import json
import hashlib
import math
import os
import time
import uuid
from copy import deepcopy
from threading import RLock
from collections import Counter, defaultdict, OrderedDict
from dataclasses import asdict, dataclass

from app.core.config import get_settings
from app.services.embedding import cosine
from app.services.text_processing import tokenize
from app.services.providers import ModelClient, ProviderError


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    kb_id: str
    filename: str
    chunk_index: int
    content: str
    page_no: int | None
    section: str | None
    embedding: list[float]


@dataclass
class SearchHit:
    chunk: Chunk
    vector_score: float
    keyword_score: float
    score: float
    fusion_score: float = 0.0


class LocalIndexStore:
    """JSON-backed index used for deterministic local development."""

    def __init__(self, settings=None) -> None:
        self.settings = settings or get_settings()
        self.storage_dir = self.settings.storage_dir
        self.client = ModelClient(self.settings)
        self.lock = RLock()
        # Cache only query-independent BM25 corpus statistics. Keys include the
        # exact filtered corpus content/namespace, never answers or mutable Chunk
        # instances. This remains a single-process optimization, not shared state.
        self._bm25_cache = OrderedDict()
        self._bm25_lock = RLock()
        self._bm25_max_entries = max(0, min(16, int(os.getenv('RAG_BM25_CACHE_ENTRIES', '8'))))
        self._bm25_max_terms = 200_000
        self._bm25_max_chars = 2_000_000
        self._bm25_terms = 0
        self._bm25_chars = 0
        self._bm25_hits = self._bm25_misses = 0
        self._snapshot_cache = OrderedDict()
        self._snapshot_lock = RLock()
        self._snapshot_max_entries = max(0,min(16,int(os.getenv('RAG_INDEX_CACHE_ENTRIES','4'))))
        self._snapshot_max_bytes = 8 * 1024 * 1024
        self._snapshot_max_values = 250_000
        self._snapshot_bytes = 0
        self._snapshot_values = 0
        self._snapshot_hits = self._snapshot_misses = 0
        self.milvus = None
        if self.settings.vector_backend == 'milvus':
            from app.services.milvus_store import MilvusSnapshots
            self.milvus = MilvusSnapshots(self.settings)

    def index_chunks(self, kb_id: str, doc_id: str, filename: str, contents: list[tuple[str, int | None]]) -> int:
        if not contents:
            raise ValueError('文件未提取到可索引的文字；扫描 PDF 需要先 OCR。')
        # Fetch all vectors before mutating the index: a failed provider leaves old data intact.
        vectors = self.client.embed([content for content, _ in contents]) if self.settings.mode != 'offline' else [[] for _ in contents]
        with self.lock:
            existing = [chunk for chunk in self._load(kb_id, require_compatible=True) if chunk.doc_id != doc_id]
            new_chunks = self._make_chunks(kb_id, doc_id, filename, contents, vectors)
            self._save(kb_id, existing + new_chunks)
        return len(new_chunks)

    def _make_chunks(self, kb_id, doc_id, filename, contents, vectors):
        new_chunks = []
        for index, (content, page_no) in enumerate(contents):
            chunk = Chunk(
                chunk_id=f"{doc_id}_{index}",
                doc_id=doc_id,
                kb_id=kb_id,
                filename=filename,
                chunk_index=index,
                content=content,
                page_no=page_no,
                section=self._guess_section(content),
                embedding=vectors[index],
            )
            new_chunks.append(chunk)
        return new_chunks

    def list_chunks(self, kb_id: str, doc_id: str | None = None) -> list[Chunk]:
        chunks = self._load(kb_id)
        if doc_id is None:
            return chunks
        return [chunk for chunk in chunks if chunk.doc_id == doc_id]

    def delete_document(self, kb_id: str, doc_id: str) -> int:
        with self.lock:
            chunks = self._load(kb_id)
            remaining = [chunk for chunk in chunks if chunk.doc_id != doc_id]
            self._save(kb_id, remaining, fingerprint=self._fingerprint(kb_id))
            return len(chunks) - len(remaining)

    def reindex(self, kb_id):
        with self.lock:
            chunks = self._load(str(kb_id))
            vectors = self.client.embed([c.content for c in chunks]) if self.settings.mode != 'offline' else [[] for _ in chunks]
            for chunk, vector in zip(chunks, vectors):
                chunk.embedding = vector
            self._save(str(kb_id), chunks)
            return len(chunks)

    def search(self, kb_id: str, question: str, mode: str, top_k: int, rerank_top_n: int) -> list[SearchHit]:
        return self.explain_search(kb_id, question, mode, top_k, rerank_top_n)["selected"]

    def explain_search(self, kb_id: str, question: str, mode: str, top_k: int, rerank_top_n: int, doc_ids=None, query_vector=None) -> dict[str, list[SearchHit]]:
        mode = mode.lower()
        if mode not in ('vector', 'keyword', 'hybrid'):
            raise ValueError('检索模式必须是 vector、keyword 或 hybrid。')
        if self.settings.mode == 'offline' and mode != 'keyword':
            raise ProviderError('离线模式仅支持 keyword/BM25，请选择关键词检索；真实向量检索需要 RAG_MODE=live。')
        chunks = self._load(kb_id, require_compatible=mode != 'keyword')
        all_chunks = chunks
        if doc_ids is not None:
            chunks = [c for c in chunks if c.doc_id in {str(i) for i in doc_ids}]
        timings = dict(vectorSearchLatencyMs=0, bm25SearchLatencyMs=0, fusionLatencyMs=0, rerankLatencyMs=0)
        if not chunks:
            return {"vector": [], "keyword": [], "fusion": [], "rerank": [], "selected": [], 'timings': timings}
        started = time.perf_counter()
        query_vector = (query_vector if query_vector is not None else self.client.embed([question])[0]) if mode != 'keyword' else None
        if query_vector is not None and any(len(c.embedding) != len(query_vector) for c in chunks):
            raise ProviderError('索引向量维度不匹配，请重建索引。')
        if query_vector and self.milvus:
            vector_scores = self.milvus.search(kb_id, all_chunks, self._fingerprint(kb_id),
                query_vector, doc_ids, top_k)
        elif query_vector:
            from app.services.local_models import vector_scores as score_vectors
            scores = score_vectors(query_vector, [c.embedding for c in chunks], self.settings.vector_backend)
            vector_scores = {c.chunk_id: score for c, score in zip(chunks, scores)}
        else:
            vector_scores = {}
        timings['vectorSearchLatencyMs'] = round((time.perf_counter() - started) * 1000) if query_vector else 0
        started = time.perf_counter()
        keyword_scores = self._bm25(chunks, question) if mode != 'vector' else {}
        timings['bm25SearchLatencyMs'] = round((time.perf_counter() - started) * 1000) if mode != 'vector' else 0
        started = time.perf_counter()
        hits = []
        for chunk in chunks:
            vector_score = vector_scores.get(chunk.chunk_id, 0.0)
            keyword_score = keyword_scores.get(chunk.chunk_id, 0.0)
            fusion_score = self._combine(mode, vector_score, keyword_score)
            hits.append(SearchHit(chunk, vector_score, keyword_score, fusion_score, fusion_score))
        vector_results = sorted([h for h in hits if h.chunk.chunk_id in vector_scores], key=lambda hit: hit.vector_score, reverse=True)[:top_k] if query_vector else []
        keyword_results = sorted([h for h in hits if h.keyword_score > 0], key=lambda hit: hit.keyword_score, reverse=True)[:top_k]
        if mode == 'hybrid':
            # RRF merges the union, avoiding incomparable cosine/BM25 score scales.
            ranks = defaultdict(float)
            for ranking in (vector_results, keyword_results):
                for rank, hit in enumerate(ranking, 1):
                    ranks[hit.chunk.chunk_id] += 1 / (60 + rank)
            candidates = [h for h in hits if h.chunk.chunk_id in ranks]
            for hit in candidates:
                hit.score = hit.fusion_score = ranks[hit.chunk.chunk_id]
            candidates.sort(key=lambda hit: hit.score, reverse=True)
        else:
            candidates = vector_results if mode == 'vector' else keyword_results
        candidates = candidates[:top_k]
        timings['fusionLatencyMs'] = round((time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        reranked = self._rerank(question, candidates) if rerank_top_n > 0 and self.settings.rerank_enabled else candidates
        timings['rerankLatencyMs'] = round((time.perf_counter() - started) * 1000)
        return {
            "vector": vector_results,
            "keyword": keyword_results,
            "fusion": candidates,
            "rerank": reranked,
            "selected": reranked[:rerank_top_n] if rerank_top_n > 0 else reranked[:top_k],
            'timings': timings,
        }

    def _fingerprint(self, kb_id):
        snapshot = self._snapshot(kb_id)
        return snapshot[0] if snapshot is not None else self.settings.fingerprint

    def _snapshot(self, kb_id):
        """Read bytes on every call, cache parsing by exact content hash.

        Atomic replacement, same-size edits and even restored timestamps cannot
        reuse a stale parsed version. Cached prototypes are never returned by
        list/load, and limits count raw bytes (not an exact Python RSS budget).
        """
        path = self.storage_dir / f'kb_{kb_id}.json'
        if not path.exists():
            return None
        raw = path.read_bytes()
        key = (str(path.resolve()),hashlib.sha256(raw).digest())
        with self._snapshot_lock:
            found = self._snapshot_cache.get(key) if self._snapshot_max_entries else None
            if found is not None:
                self._snapshot_cache.move_to_end(key);self._snapshot_hits+=1
                return found
            self._snapshot_misses+=1
        data = json.loads(raw.decode('utf-8'))
        fingerprint = data.get('embeddingFingerprint','legacy-hash') if isinstance(data,dict) else 'legacy-hash'
        prototypes = tuple(Chunk(**item) for item in (data['chunks'] if isinstance(data,dict) else data))
        vector_values=sum(len(c.embedding) for c in prototypes if isinstance(c.embedding,list))
        snapshot = (fingerprint,prototypes,len(raw),vector_values)
        if (self._snapshot_max_entries and len(raw)<=self._snapshot_max_bytes
                and vector_values<=self._snapshot_max_values
                and all(all(type(v) is str for v in (c.chunk_id,c.doc_id,c.kb_id,c.filename,c.content))
                        and type(c.chunk_index) is int
                        and (c.page_no is None or type(c.page_no) is int)
                        and (c.section is None or type(c.section) is str)
                        and isinstance(c.embedding,list)
                        and all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in c.embedding)
                        for c in prototypes)):
            with self._snapshot_lock:
                previous = self._snapshot_cache.pop(key,None)
                if previous is not None:
                    self._snapshot_bytes-=previous[2];self._snapshot_values-=previous[3]
                self._snapshot_cache[key]=snapshot;self._snapshot_bytes+=len(raw);self._snapshot_values+=vector_values
                while (len(self._snapshot_cache)>self._snapshot_max_entries or self._snapshot_bytes>self._snapshot_max_bytes
                       or self._snapshot_values>self._snapshot_max_values):
                    _,discarded=self._snapshot_cache.popitem(last=False)
                    self._snapshot_bytes-=discarded[2];self._snapshot_values-=discarded[3]
        return snapshot

    def _load(self, kb_id: str, require_compatible=False) -> list[Chunk]:
        snapshot = self._snapshot(kb_id)
        if snapshot is None:
            return []
        if require_compatible and snapshot[0] != self.settings.fingerprint:
            raise ProviderError('索引模型与当前配置不同，请点击“重建向量索引”，旧内容不会删除。')
        # Chunks are mutable (reindex replaces embedding, tests/admin code may
        # edit fields). Copies and distinct vector lists protect the prototypes.
        return [Chunk(**{**vars(item),'embedding':list(item.embedding) if isinstance(item.embedding,list) else deepcopy(item.embedding)}) for item in snapshot[1]]

    def _save(self, kb_id: str, chunks: list[Chunk], fingerprint=None) -> None:
        path = self.storage_dir / f"kb_{kb_id}.json"
        data = {'version': 2, 'embeddingFingerprint': fingerprint or self.settings.fingerprint,
                'chunks': [asdict(chunk) for chunk in chunks]}
        if self.milvus and chunks and self.settings.mode != 'offline':
            data['milvusSnapshot'] = self.milvus.publish(kb_id, chunks, data['embeddingFingerprint'])
        temporary = path.with_suffix(f'.{uuid.uuid4().hex}.tmp')
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(temporary, path)

    def sync_vectors(self, kb_id):
        if not self.milvus:
            raise ValueError('Select RAG_VECTOR_BACKEND=milvus first')
        if self.settings.mode == 'offline':
            raise ValueError('Offline corpus has no embeddings; use live/local and rebuild')
        with self.lock:
            chunks = self._load(str(kb_id), require_compatible=True)
            self._save(str(kb_id), chunks)
        return {'chunks':len(chunks), 'backend':'milvus', 'reembedded':False,
                'snapshot':self.milvus.name(kb_id,chunks,self.settings.fingerprint) if chunks else None}

    def _bm25(self, chunks: list[Chunk], question: str) -> dict[str, float]:
        query_terms = tokenize(question)
        if not query_terms:
            return {}
        # doc_ids has already filtered chunks. Using full-KB df/avg_len here would
        # change relevance scores and can mix product/version scopes.
        key = tuple((c.kb_id, c.doc_id, c.chunk_id, c.content) for c in chunks)
        with self._bm25_lock:
            stats = self._bm25_cache.get(key) if self._bm25_max_entries else None
            if stats is not None:
                self._bm25_cache.move_to_end(key)
                self._bm25_hits += 1
            else:
                self._bm25_misses += 1
        if stats is None:
            docs = {}
            df = defaultdict(int)
            for chunk in chunks:
                tokens = tokenize(chunk.content)
                counts = Counter(tokens)
                docs[chunk.chunk_id] = (counts, len(tokens))
            total_len = sum(length for _, length in docs.values())
            for counts, _ in docs.values():
                for term in counts:
                    df[term] += 1
            doc_count = len(docs)
            term_count = sum(len(counts) for counts, _ in docs.values()) + len(df)
            char_count = sum(len(c.content) for c in chunks)
            stats = (docs, dict(df), doc_count, total_len / max(doc_count, 1), term_count, char_count)
            # Bound retained term entries as well as snapshot count. Large inputs
            # still work uncached. A replacement may race another reader building
            # the same corpus; both computed immutable-by-convention statistics.
            if (self._bm25_max_entries and term_count <= self._bm25_max_terms
                    and char_count <= self._bm25_max_chars):
                with self._bm25_lock:
                    old = self._bm25_cache.pop(key, None)
                    if old is not None:
                        self._bm25_terms -= old[4]
                        self._bm25_chars -= old[5]
                    self._bm25_cache[key] = stats
                    self._bm25_terms += term_count
                    self._bm25_chars += char_count
                    while (len(self._bm25_cache) > self._bm25_max_entries
                           or self._bm25_terms > self._bm25_max_terms
                           or self._bm25_chars > self._bm25_max_chars):
                        _, discarded = self._bm25_cache.popitem(last=False)
                        self._bm25_terms -= discarded[4]
                        self._bm25_chars -= discarded[5]
        docs, df, doc_count, avg_len, _, _ = stats

        scores: dict[str, float] = {}
        k1 = 1.5
        b = 0.75
        for chunk_id, (counts, length) in docs.items():
            score = 0.0
            for term in query_terms:
                if counts[term] == 0:
                    continue
                idf = math.log(1 + (doc_count - df[term] + 0.5) / (df[term] + 0.5))
                numerator = counts[term] * (k1 + 1)
                denominator = counts[term] + k1 * (1 - b + b * length / max(avg_len, 1))
                score += idf * numerator / denominator
            scores[chunk_id] = score
        max_score = max(scores.values(), default=0.0) or 1.0
        return {chunk_id: score / max_score for chunk_id, score in scores.items()}

    def cache_info(self):
        """Local diagnostic counts, no cached content or customer input exposed."""
        with self._bm25_lock:
            data = dict(entries=len(self._bm25_cache), termEntries=self._bm25_terms,
                        maxEntries=self._bm25_max_entries, maxTermEntries=self._bm25_max_terms,
                        sourceChars=self._bm25_chars,maxSourceChars=self._bm25_max_chars,
                        hits=self._bm25_hits, misses=self._bm25_misses)
        with self._snapshot_lock:
            data.update(snapshotEntries=len(self._snapshot_cache),snapshotRawBytes=self._snapshot_bytes,
                        maxSnapshotEntries=self._snapshot_max_entries,maxSnapshotRawBytes=self._snapshot_max_bytes,
                        snapshotVectorValues=self._snapshot_values,maxSnapshotVectorValues=self._snapshot_max_values,
                        snapshotHits=self._snapshot_hits,snapshotMisses=self._snapshot_misses)
        return data

    def _combine(self, mode: str, vector_score: float, keyword_score: float) -> float:
        mode = mode.lower()
        if mode == "vector":
            return vector_score
        if mode == "keyword":
            return keyword_score
        return 0.55 * vector_score + 0.45 * keyword_score

    def _rerank(self, question: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits:
            return []
        results = self.client.rerank(question, [h.chunk.content for h in hits])
        return [SearchHit(hits[i].chunk, hits[i].vector_score, hits[i].keyword_score, score,
                          hits[i].fusion_score) for i, score in results]

    def _guess_section(self, content: str) -> str | None:
        for line in content.splitlines():
            stripped = line.strip()
            if stripped and len(stripped) <= 80:
                return stripped
        return None
