from functools import lru_cache
from pathlib import Path
import os

from dotenv import load_dotenv

SERVICE_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(SERVICE_ROOT / '.env', override=False)


class Settings:
    def __init__(self):
        self.storage_dir = Path(os.getenv('RAG_STORAGE_DIR', str(SERVICE_ROOT / 'storage' / 'v2')))
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.mode = os.getenv('RAG_MODE', 'live').lower()
        if self.mode not in ('live', 'offline', 'local'):
            raise ValueError('RAG_MODE must be live, offline or local')
        self.local_embedding_model = os.getenv('RAG_LOCAL_EMBEDDING_MODEL', 'BAAI/bge-m3')
        self.local_rerank_model = os.getenv('RAG_LOCAL_RERANK_MODEL', 'BAAI/bge-reranker-v2-m3')
        self.vector_backend = os.getenv('RAG_VECTOR_BACKEND', 'json')
        if self.vector_backend not in ('json', 'faiss', 'milvus'):
            raise ValueError('RAG_VECTOR_BACKEND must be json, faiss or milvus')
        self.milvus_uri = os.getenv('RAG_MILVUS_URI', 'http://127.0.0.1:19530')
        self.milvus_token = os.getenv('RAG_MILVUS_TOKEN', '')
        self.milvus_namespace = os.getenv('RAG_MILVUS_NAMESPACE', 'project_one')
        self.milvus_timeout = float(os.getenv('RAG_MILVUS_TIMEOUT_SECONDS', '10'))
        self.api_key = os.getenv('RAG_API_KEY') or os.getenv('DASHSCOPE_API_KEY', '')
        self.base_url = os.getenv('RAG_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1').rstrip('/')
        self.embedding_model = os.getenv('RAG_EMBEDDING_MODEL', 'text-embedding-v3')
        self.llm_model = os.getenv('RAG_LLM_MODEL', 'qwen-plus')
        self.rerank_model = os.getenv('RAG_RERANK_MODEL', 'gte-rerank-v2')
        self.rerank_url = os.getenv('RAG_RERANK_URL', 'https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank')
        self.rerank_enabled = os.getenv('RAG_RERANK_ENABLED', 'true').lower() == 'true' and self.mode != 'offline'
        self.insurance_parent_child_enabled = True
        self.insurance_coordination_mode = os.getenv('INSURANCE_COORDINATION_MODE', 'collaborative').strip().lower()
        if self.insurance_coordination_mode not in ('single', 'collaborative'):
            raise ValueError('INSURANCE_COORDINATION_MODE must be single or collaborative')
        self.insurance_rerank_enabled = os.getenv('INSURANCE_RERANK_ENABLED', 'true').lower() == 'true' and self.mode != 'offline'
        self.timeout = float(os.getenv('RAG_TIMEOUT_SECONDS', '60'))
        self.model_proxy = os.getenv('RAG_MODEL_PROXY','')
        self.max_attempts=max(1,min(3,int(os.getenv('RAG_MAX_ATTEMPTS','2'))))
        self.context_chars = int(os.getenv('RAG_CONTEXT_CHARS', '10000'))
        self.answer_protocol = os.getenv('RAG_ANSWER_PROTOCOL', 'legacy')
        if self.answer_protocol not in ('legacy','structured'):
            raise ValueError('RAG_ANSWER_PROTOCOL must be legacy or structured')
        self.chunk_strategy = os.getenv('RAG_CHUNK_STRATEGY', 'paragraph')
        if self.chunk_strategy not in ('paragraph', 'fixed', 'recursive', 'sentence'):
            raise ValueError('RAG_CHUNK_STRATEGY must be paragraph, fixed, recursive or sentence')
        self.embedding_provider = 'qwen-compatible' if self.mode == 'live' else 'disabled-offline'
        self.llm_provider = 'qwen-compatible' if self.mode == 'live' else 'extractive-offline'
        self.vector_store = 'versioned-local-json'
        self.external_llm_enabled = self.mode == 'live'
        if self.mode == 'local':
            self.embedding_provider = 'sentence-transformers-local'
            self.embedding_model = self.local_embedding_model
            self.rerank_model = self.local_rerank_model
            self.llm_provider = 'extractive-local-no-llm'
            self.llm_model = 'disabled'
        self.vector_store = 'versioned-json+' + self.vector_backend

    @property
    def fingerprint(self):
        if self.mode == 'local':
            return f'local-normalized|{self.local_embedding_model}'
        return f'{self.base_url}|{self.embedding_model}' if self.mode == 'live' else 'offline-no-vectors'


@lru_cache
def get_settings():
    return Settings()
