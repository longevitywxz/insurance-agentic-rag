"""SQLAlchemy schema and short transactions; works with PostgreSQL and SQLite."""

import os
from datetime import datetime
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    event,
)
from sqlalchemy.orm import sessionmaker
from app.core.config import SERVICE_ROOT

metadata = MetaData()
web_sources = Table('web_source', metadata,
    Column('id',Integer,primary_key=True),Column('kb_id',ForeignKey('knowledge_base.id',ondelete='CASCADE'),nullable=False),
    Column('url',Text,nullable=False),Column('document_id',Integer),Column('title',Text),
    Column('status',String(32),nullable=False,default='NEW'),Column('sha256',String(64)),
    Column('etag',Text),Column('last_modified',Text),
    Column('last_checked',Float,nullable=False,default=0),
    Column('last_success',Float,nullable=False,default=0),
    Column('ttl_seconds',Integer,nullable=False,default=86400),Column('error',Text),
    Column('enabled',Boolean,nullable=False,default=True))
users = Table(
    "app_user",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("username", String(64), unique=True, nullable=False),
    Column("email", String(128), unique=True, nullable=False),
    Column("password_hash", String(255), nullable=False),
    Column("role", String(32), nullable=False, default="USER"),
    Column("enabled", Boolean, nullable=False, default=True),
    Column("created_at", DateTime, default=datetime.now, nullable=False),
    Column("updated_at", DateTime, default=datetime.now, nullable=False),
)
kbs = Table(
    "knowledge_base",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("owner_id", ForeignKey("app_user.id"), nullable=False),
    Column("name", String(128), nullable=False),
    Column("description", Text),
    Column("embedding_model", String(128), default="service-config", nullable=False),
    Column("llm_model", String(128), default="service-config", nullable=False),
    Column("rerank_model", String(128), default="service-config", nullable=False),
    Column("search_mode", String(32), default="HYBRID", nullable=False),
    Column("chunk_size", Integer, default=800, nullable=False),
    Column("chunk_overlap", Integer, default=120, nullable=False),
    Column("topk", Integer, default=12, nullable=False),
    Column("rerank_topn", Integer, default=5, nullable=False),
    Column("score_threshold", Float, default=0, nullable=False),
    Column("temperature", Float, default=0.2, nullable=False),
    Column("created_at", DateTime, default=datetime.now, nullable=False),
)
documents = Table(
    "document",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("knowledge_base_id", ForeignKey("knowledge_base.id"), nullable=False),
    Column("created_by_id", ForeignKey("app_user.id"), nullable=False),
    Column("filename", String(512), nullable=False),
    Column("file_type", String(32), nullable=False),
    Column("file_path", Text, nullable=False),
    Column("status", String(32), default="UPLOADED", nullable=False),
    Column("chunk_count", Integer, default=0, nullable=False),
    Column("failure_stage", String(64)),
    Column("failure_reason", Text),
    Column("created_at", DateTime, default=datetime.now, nullable=False),
)
sessions = Table(
    "chat_session",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("knowledge_base_id", ForeignKey("knowledge_base.id"), nullable=False),
    Column("user_id", ForeignKey("app_user.id"), nullable=False),
    Column("title", String(160), nullable=False),
    Column("created_at", DateTime, default=datetime.now, nullable=False),
)
messages = Table(
    "chat_message",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("session_id", ForeignKey("chat_session.id"), nullable=False),
    Column("role", String(32), nullable=False),
    Column("content", Text, nullable=False),
    Column("references_json", Text),
    Column("created_at", DateTime, default=datetime.now, nullable=False),
)
revisions = Table(
    "document_revision",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("document_id", ForeignKey("document.id"), nullable=False),
    Column("file_path", Text, unique=True, nullable=False),
    Column("sha256", String(64), nullable=False),
    Column("created_at", DateTime, default=datetime.now, nullable=False),
)
leases = Table(
    "kb_operation",
    metadata,
    Column("kb_id", ForeignKey("knowledge_base.id"), primary_key=True),
    Column("token", String(64)),
    Column("expires_at", Float, nullable=False, default=0),
    Column("recovery_required", Boolean, nullable=False, default=False),
)
migrations = Table(
    "migration_record",
    metadata,
    Column("source_hash", String(64), primary_key=True),
    Column("applied_at", DateTime, default=datetime.now),
)


policies = Table('policy_metadata', metadata,
    Column('document_id', ForeignKey('document.id'), primary_key=True),
    Column('policy_key', String(128), nullable=False), Column('version', String(128), nullable=False),
    Column('valid_from', String(10)), Column('valid_until', String(10)),
    Column('identities_json', Text, nullable=False), Column('source', Text, nullable=False),
    Column('supersedes_json', Text, nullable=False), Column('revision', Integer, nullable=False, default=1),
    Column('updated_at', DateTime, nullable=False, default=datetime.now))

policy_domains=Table('policy_domain',metadata,
    Column('document_id',ForeignKey('document.id'),primary_key=True),
    Column('domain',String(64),nullable=False),Column('details_json',Text,nullable=False))

product_runs=Table('product_service_run',metadata,
    Column('id',String(64),primary_key=True),Column('user_id',ForeignKey('app_user.id'),nullable=False),
    Column('payload_json',Text,nullable=False),Column('revision',Integer,nullable=False,default=1),Column('created_at',DateTime,default=datetime.now))
product_handoffs=Table('product_service_handoff',metadata,
    Column('id',String(64),primary_key=True),Column('run_id',ForeignKey('product_service_run.id'),unique=True,nullable=False),
    Column('user_id',ForeignKey('app_user.id'),nullable=False),Column('snapshot_json',Text,nullable=False),Column('expires_at',Float,nullable=False))

collaboration_tasks=Table('product_collaboration_task',metadata,
    Column('id',String(64),primary_key=True),Column('user_id',ForeignKey('app_user.id'),nullable=False),
    Column('request_key',String(100),nullable=False),Column('payload_json',Text,nullable=False),
    Column('revision',Integer,nullable=False,default=1),Column('lease_until',Float,nullable=False,default=0))
from sqlalchemy import UniqueConstraint
collaboration_tasks.append_constraint(UniqueConstraint('user_id','request_key'))

insurance_runs=Table('insurance_run',metadata,
    Column('id',String(64),primary_key=True),Column('user_id',ForeignKey('app_user.id'),nullable=False),
    Column('payload_json',Text,nullable=False),Column('revision',Integer,nullable=False,default=1))
insurance_handoffs=Table('insurance_handoff',metadata,
    Column('id',String(64),primary_key=True),Column('run_id',ForeignKey('insurance_run.id'),unique=True,nullable=False),
    Column('user_id',ForeignKey('app_user.id'),nullable=False),Column('snapshot_json',Text,nullable=False),Column('expires_at',Float,nullable=False))

insurance_threads=Table('insurance_chat_thread',metadata,
    Column('id',String(64),primary_key=True),Column('user_id',ForeignKey('app_user.id'),nullable=False),
    Column('title',String(100),nullable=False),Column('payload_json',Text,nullable=False),
    Column('revision',Integer,nullable=False,default=1),Column('busy',Boolean,nullable=False,default=False),
    Column('created_at',Float,nullable=False),Column('updated_at',Float,nullable=False))

insurance_ingest=Table('insurance_ingest_state',metadata,
    Column('user_id',ForeignKey('app_user.id'),primary_key=True),Column('source_id',String(128),primary_key=True),
    Column('status',String(32),nullable=False),Column('target_hash',String(64)),Column('active_hash',String(64)),
    Column('error',Text),Column('updated_at',Float,nullable=False))

def make_engine(url=None):
    (SERVICE_ROOT / "data").mkdir(exist_ok=True)
    url = url or os.getenv(
        "DATABASE_URL", "sqlite:///" + (SERVICE_ROOT / "data/business.db").as_posix()
    )
    engine = create_engine(
        url,
        connect_args={"check_same_thread": False, "timeout": 30}
        if url.startswith("sqlite")
        else {},
        hide_parameters=True,
        pool_pre_ping=True,
    )
    if url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def configure(connection, _):
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA journal_mode=WAL")

    return engine


engine = make_engine()
Session = sessionmaker(engine, expire_on_commit=False)


def initialize():
    metadata.create_all(engine)
