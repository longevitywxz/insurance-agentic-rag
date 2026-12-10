"""Immutable vector snapshots. Publish local manifest only after complete remote write.

JSON remains the retained corpus/BM25 source. No silent local-vector fallback.
Old snapshots are retained for in-flight readers and explicit maintenance.
"""
import hashlib
import json
from dataclasses import asdict

from app.services.providers import ProviderError


class MilvusSnapshots:
    def __init__(self, settings):
        self.settings = settings
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from pymilvus import MilvusClient
            self._client = MilvusClient(uri=self.settings.milvus_uri,
                token=self.settings.milvus_token, timeout=self.settings.milvus_timeout)
        return self._client

    def name(self, kb_id, chunks, fingerprint):
        digest = hashlib.sha256(json.dumps([self.settings.milvus_namespace,
            str(self.settings.storage_dir.resolve()), str(kb_id), fingerprint,
            [asdict(c) for c in chunks]], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return 'p1_' + digest[:48]

    def publish(self, kb_id, chunks, fingerprint):
        if not chunks:
            return None
        from pymilvus import DataType, MilvusClient
        name = self.name(kb_id, chunks, fingerprint)
        try:
            client = self.client
            dim = len(chunks[0].embedding)
            if dim < 2 or any(len(c.embedding) != dim for c in chunks):
                raise ValueError('Invalid snapshot vector dimensions')
            if not client.has_collection(name, timeout=self.settings.milvus_timeout):
                schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
                schema.add_field('id', DataType.VARCHAR, is_primary=True, max_length=256)
                schema.add_field('doc_id', DataType.VARCHAR, max_length=128)
                schema.add_field('vector', DataType.FLOAT_VECTOR, dim=dim)
                indexes = client.prepare_index_params()
                indexes.add_index(field_name='vector', index_type='FLAT', metric_type='COSINE')
                client.create_collection(name, schema=schema, index_params=indexes,
                    consistency_level='Strong', timeout=self.settings.milvus_timeout)
            # Idempotent retry fills a possibly interrupted snapshot before local publish.
            for start in range(0, len(chunks), 200):
                client.upsert(name, data=[dict(id=c.chunk_id, doc_id=c.doc_id,
                    vector=c.embedding) for c in chunks[start:start+200]],
                    timeout=self.settings.milvus_timeout)
            client.flush(name, timeout=self.settings.milvus_timeout)
            return name
        except Exception as exc:
            raise ProviderError('Milvus snapshot publish failed; old corpus retained. '
                                'Check service and retry sync/rebuild. ('+type(exc).__name__+')') from None

    def search(self, kb_id, all_chunks, fingerprint, vector, doc_ids, top_k):
        name = self.name(kb_id, all_chunks, fingerprint)
        try:
            if not self.client.has_collection(name, timeout=self.settings.milvus_timeout):
                raise ValueError('Snapshot not synchronized')
            # Scope selected in trusted business layer, before ANN; never raw user expression.
            expr = '' if doc_ids is None else 'doc_id in '+json.dumps([str(d) for d in doc_ids])
            rows = self.client.search(name, data=[vector], anns_field='vector',
                filter=expr, limit=top_k, search_params={'metric_type':'COSINE','params':{}},
                consistency_level='Strong', timeout=self.settings.milvus_timeout)[0]
            return {r['id']:float(r['distance']) for r in rows}
        except Exception as exc:
            self._client = None
            raise ProviderError('Milvus search unavailable or snapshot missing; no fallback. '
                                'Restore service or synchronize vectors. ('+type(exc).__name__+')') from None
