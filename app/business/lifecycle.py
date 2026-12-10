"""Durable intent before external index mutation; retry/reconcile after interruption."""

import hashlib, threading, time, uuid, os
from contextlib import contextmanager
from pathlib import Path
from sqlalchemy import select, update, or_, text
from fastapi import HTTPException
from app.business.database import Session, kbs, documents, revisions, leases
from app.core.config import SERVICE_ROOT
from app.business import database as dbm


class BusinessError(Exception):
    def __init__(self, code, message, status=409):
        self.code, self.message, self.status = code, message, status


def owned_kb(kb_id, user):
    with Session() as db:
        kb = db.execute(select(kbs).where(kbs.c.id == kb_id)).mappings().first()
    if kb is None:
        raise HTTPException(404, "Knowledge base not found")
    if kb["owner_id"] != user["id"]:
        raise HTTPException(403, "Knowledge base access denied")
    return dict(kb)


def owned_doc(kb_id, doc_id, user):
    owned_kb(kb_id, user)
    with Session() as db:
        doc = (
            db.execute(
                select(documents).where(
                    documents.c.id == doc_id, documents.c.knowledge_base_id == kb_id
                )
            )
            .mappings()
            .first()
        )
    if doc is None:
        raise HTTPException(404, "Document not found in this knowledge base")
    return dict(doc)


@contextmanager
def operation_guard(kb_id):
    """Advisory session lock prevents expired-lease takeover while a worker still runs.

    PostgreSQL lock is released on connection/process death. SQLite fallback uses
    an OS file lock next to its database, so it also works across local processes.
    """
    # JSON indexes are local files: supported deployment is one host/shared project
    # directory. An OS lock remains held even if the DB advisory connection fails.
    with local_guard(kb_id):
        with database_guard(kb_id):
            yield


@contextmanager
def database_guard(kb_id):
    if dbm.engine.dialect.name == "postgresql":
        connection = dbm.engine.connect()
        try:
            if not connection.execute(
                text("SELECT pg_try_advisory_lock(125801,:kb)"), {"kb": kb_id}
            ).scalar_one():
                raise BusinessError("KB_BUSY", "Knowledge base operation in progress")
            connection.commit()
            try:
                yield
            finally:
                connection.execute(
                    text("SELECT pg_advisory_unlock(125801,:kb)"), {"kb": kb_id}
                )
                connection.commit()
        finally:
            connection.close()
    else:
        yield


@contextmanager
def local_guard(kb_id):
    folder = (
        Path(dbm.engine.url.database).resolve().parent
        if dbm.engine.dialect.name == "sqlite"
        else SERVICE_ROOT / "data"
    ) / "operation-locks"
    folder.mkdir(exist_ok=True)
    file = (folder / f"{kb_id}.lock").open("a+b")
    file.seek(0)
    if os.fstat(file.fileno()).st_size == 0:
        file.write(b"0")
        file.flush()
    file.seek(0)
    try:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise BusinessError(
                "KB_BUSY", "Knowledge base operation in progress"
            ) from None
        try:
            yield
        finally:
            if os.name == "nt":
                msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(file, fcntl.LOCK_UN)
    finally:
        file.close()


@contextmanager
def kb_operation(kb_id):
    with operation_guard(kb_id):
        # Acquiring the authoritative lock proves no old worker still owns this KB.
        # A stale lease left by a dead process can now be cleared immediately.
        with Session.begin() as db:
            db.execute(
                update(leases)
                .where(leases.c.kb_id == kb_id)
                .values(token=None, expires_at=0)
            )
        with lease_operation(kb_id):
            yield


def renew_lease(kb_id, token):
    with Session.begin() as db:
        return (
            db.execute(
                update(leases)
                .where(leases.c.kb_id == kb_id, leases.c.token == token)
                .values(expires_at=time.time() + 120)
            ).rowcount
            == 1
        )


@contextmanager
def lease_operation(kb_id, heartbeat_seconds=25):
    """Cross-process atomic CAS. Heartbeat renews; crash lease expires within120s.

    Pending intent survives lease expiry and still blocks QA. No network call inside a DB transaction.
    """
    token = uuid.uuid4().hex
    with Session.begin() as db:
        result = db.execute(
            update(leases)
            .where(
                leases.c.kb_id == kb_id,
                or_(leases.c.token.is_(None), leases.c.expires_at < time.time()),
            )
            .values(token=token, expires_at=time.time() + 120)
        )
        if result.rowcount != 1:
            raise BusinessError(
                "KB_BUSY", "Knowledge base operation in progress; retry later"
            )
    stopped = threading.Event()
    lost = threading.Event()

    def renew():
        while not stopped.wait(heartbeat_seconds):
            try:
                if not renew_lease(kb_id, token):
                    lost.set()
                    return
            except Exception:
                lost.set()
                return

    heartbeat = threading.Thread(target=renew, daemon=True)
    heartbeat.start()
    try:
        yield
        if lost.is_set():
            with Session.begin() as db:
                db.execute(
                    update(leases)
                    .where(leases.c.kb_id == kb_id)
                    .values(recovery_required=True)
                )
            raise BusinessError(
                "LEASE_LOST",
                "Operation lease lost; QA blocked until explicit document retry/rebuild",
            )
    finally:
        stopped.set()
        heartbeat.join(timeout=2)
        with Session.begin() as db:
            db.execute(
                update(leases)
                .where(leases.c.kb_id == kb_id, leases.c.token == token)
                .values(token=None, expires_at=0)
            )


def change(doc_id, **values):
    with Session.begin() as db:
        db.execute(update(documents).where(documents.c.id == doc_id).values(**values))


def reconcile(kb_id, rag):
    counts = {}
    for chunk in rag.chunks(kb_id):
        counts[chunk.docId] = counts.get(chunk.docId, 0) + 1
    with Session() as db:
        docs = (
            db.execute(select(documents).where(documents.c.knowledge_base_id == kb_id))
            .mappings()
            .all()
        )
        recovery = db.execute(
            select(leases.c.recovery_required).where(leases.c.kb_id == kb_id)
        ).scalar_one()
    rows = []
    for doc in docs:
        actual = counts.pop(str(doc["id"]), 0)
        clean = (
            doc["status"] in ["READY", "INDEXED"]
            and actual == doc["chunk_count"]
            and actual > 0
        ) or (doc["status"] == "DELETED" and actual == 0)
        rows.append(
            {
                "documentId": doc["id"],
                "status": doc["status"],
                "expectedChunks": doc["chunk_count"],
                "indexedChunks": actual,
                "consistent": clean,
            }
        )
    return {
        "queryAllowed": all(row["consistent"] for row in rows)
        and not counts
        and not recovery,
        "recoveryRequired": recovery,
        "documents": rows,
        "orphanDocumentIds": list(counts),
    }


def require_consistent(kb_id, rag):
    if not reconcile(kb_id, rag)["queryAllowed"]:
        raise BusinessError(
            "DOCUMENT_RECONCILIATION_REQUIRED",
            "资料变更未完成或索引不一致，请在资料页重试/对账后问答。",
        )


def retain_source(doc_id, data):
    if not data:
        raise HTTPException(422, "File is empty")
    directory = source_root() / str(doc_id)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (uuid.uuid4().hex + ".bin")
    path.write_bytes(data)
    with Session.begin() as db:
        db.execute(
            revisions.insert().values(
                document_id=doc_id,
                file_path=str(path),
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
    return str(path)


def source_root():
    return Path(
        os.getenv("RAG_SOURCE_DIR", str(SERVICE_ROOT / "data/documents"))
    ).resolve()


def apply_index(doc, kb, rag):
    change(
        doc["id"],
        status="UPDATE_PENDING",
        failure_stage="INDEX_UPDATE",
        failure_reason=None,
    )
    try:
        path = doc["file_path"]
        if doc["file_type"] == "url":
            count = rag.index_url(
                kb["id"], doc["id"], path, kb["chunk_size"], kb["chunk_overlap"]
            )
        elif "://" in path:
            chunks = rag.index_store.list_chunks(str(kb["id"]), str(doc["id"]))
            if not chunks:
                raise ValueError("No retained chunks; upload source")
            count = rag.index_store.index_chunks(
                str(kb["id"]),
                str(doc["id"]),
                chunks[0].filename,
                [(c.content, c.page_no) for c in chunks],
            )
        else:
            source = Path(path).resolve()
            root = source_root()
            if not source.is_relative_to(root):
                raise ValueError("Source outside managed directory")
            count = rag.index_document(
                kb["id"],
                doc["id"],
                doc["filename"],
                source.read_bytes(),
                kb["chunk_size"],
                kb["chunk_overlap"],
            )
        if count < 1:
            raise ValueError("No chunks")
        change(
            doc["id"],
            status="READY",
            chunk_count=count,
            failure_stage=None,
            failure_reason=None,
        )
        with Session.begin() as db:
            db.execute(
                update(leases)
                .where(leases.c.kb_id == kb["id"])
                .values(recovery_required=False)
            )
    except Exception:
        change(
            doc["id"],
            status="UPDATE_FAILED",
            failure_stage="INDEX_UPDATE",
            failure_reason="Index update incomplete. Retained source is available; retry/reconcile. Legacy URI rebuild only re-embeds retained chunks.",
        )
        raise BusinessError(
            "DOCUMENT_UPDATE_FAILED",
            "索引更新失败，失败记录和原件已保留，可重试。",
            502,
        ) from None


def delete_index(doc, rag):
    if doc["status"] == "DELETED":
        return
    change(
        doc["id"],
        status="DELETE_PENDING",
        failure_stage="INDEX_DELETE",
        failure_reason=None,
    )
    try:
        rag.delete_document(doc["knowledge_base_id"], doc["id"])
        change(
            doc["id"],
            status="DELETED",
            chunk_count=0,
            failure_stage=None,
            failure_reason=None,
        )
        with Session.begin() as db:
            db.execute(
                update(leases)
                .where(leases.c.kb_id == doc["knowledge_base_id"])
                .values(recovery_required=False)
            )
    except Exception:
        change(
            doc["id"],
            status="DELETE_FAILED",
            failure_stage="INDEX_DELETE",
            failure_reason="Index deletion incomplete; retry/reconcile. Source revisions retained.",
        )
        raise BusinessError(
            "DOCUMENT_DELETE_FAILED", "删除未完成，保留记录，可重试。", 502
        ) from None
