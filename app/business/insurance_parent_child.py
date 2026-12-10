"""Immutable SQL parents and separately indexed, overlapping insurance children.

The caller supplies the account namespace and the allowed source, never a model
argument. The original chapter index is retained for old reports. A new child
snapshot is published only after all parents and embeddings have been saved.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from threading import RLock
from weakref import WeakSet

from sqlalchemy import Column, String, Table, Text, and_, select
from sqlalchemy.exc import SQLAlchemyError

from app.business import database
from app.services.index_store import Chunk, SearchHit
from app.services.providers import ProviderError

# The teaching chapters are only 50-137 characters. Using the course's 500/50
# PDF default here would create a 1:1 index and never exercise parent expansion.
CHILD_SIZE = 80
CHILD_OVERLAP = 15
STRATEGY = "chapter-parent-child-80-15-v1"
COURSE_STRATEGY = "course-heading-parent-child-500-50-v1"
MARKER = "父子索引："
_schema_lock = RLock()
_prepared_engines = WeakSet()
parents = Table(
    "insurance_parent_chunk",
    database.metadata,
    Column("namespace", String(160), primary_key=True),
    Column("parent_key", String(64), primary_key=True),
    Column("source_id", String(128), nullable=False, index=True),
    Column("version", String(128), nullable=False),
    Column("document_hash", String(64), nullable=False),
    Column("revision", String(128), nullable=False),
    Column("parent_id", String(256), nullable=False),
    Column("content_hash", String(64), nullable=False),
    Column("chunk_json", Text, nullable=False),
)


def child_namespace(namespace):
    return str(namespace) + "_pc_v1"


def _sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def child_windows(text, size=CHILD_SIZE, overlap=CHILD_OVERLAP):
    """Split only the original body; offsets refer to exact source characters."""
    if size < 32 or overlap < 0 or overlap >= size:
        raise ValueError("Invalid child size/overlap")
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        yield start, end, text[start:end]
        if end == len(text):
            break
        start = end - overlap


def build_document(namespace, doc, parent_contents, child_spans=None):
    """Build deterministic rows and child texts without a DB/model operation."""
    rows, children = [], []
    strategy = doc.get("chunkStrategy", STRATEGY)
    if strategy not in (STRATEGY, COURSE_STRATEGY):
        raise ValueError("Unknown insurance parent-child strategy")
    for index, (content, page_no) in enumerate(parent_contents):
        header, body = content.split("\n## ", 1)
        heading, body = body.split("\n", 1)
        ident = f"{doc['sourceId']}_{index}"
        chunk = Chunk(
            ident,
            doc["sourceId"],
            namespace,
            doc["sourceId"] + " " + doc["version"],
            index,
            content,
            page_no,
            heading,
            [],
        )
        content_hash = _sha(content)
        binding = {
            "sourceId": doc["sourceId"],
            "version": doc["version"],
            "documentHash": doc["sha256"],
            "revision": doc["revision"],
            "parentId": ident,
            "contentHash": content_hash,
            "strategy": strategy,
        }
        parent_key = _sha(_canonical(binding))
        rows.append(
            {
                "namespace": namespace,
                "parent_key": parent_key,
                "source_id": doc["sourceId"],
                "version": doc["version"],
                "document_hash": doc["sha256"],
                "revision": doc["revision"],
                "parent_id": ident,
                "content_hash": content_hash,
                "chunk_json": _canonical(asdict(chunk)),
            }
        )
        spans = child_spans[index] if child_spans is not None else child_windows(body)
        for start, end, text in spans:
            if not 0 <= start < end <= len(body) or body[start:end] != text:
                raise ValueError("Child span is not an exact parent substring")
            ref = {**binding, "parentKey": parent_key, "start": start, "end": end}
            children.append(
                (
                    header
                    + "\n"
                    + MARKER
                    + _canonical(ref)
                    + "\n## "
                    + heading
                    + "\n"
                    + text,
                    page_no,
                )
            )
    return rows, children


class ParentRepository:
    """Short SQL transactions; no embedding/reranking while a connection is held."""

    def __init__(self, engine=None):
        self.engine = engine if engine is not None else database.engine

    def ensure_schema(self):
        try:
            with _schema_lock:
                if self.engine not in _prepared_engines:
                    parents.create(self.engine, checkfirst=True)
                    _prepared_engines.add(self.engine)
        except SQLAlchemyError:
            raise ProviderError(
                "Insurance parent storage is unavailable; restore the database and retry."
            ) from None

    def publish(self, rows):
        self.ensure_schema()
        if not rows:
            return
        dialect = self.engine.dialect.name
        if dialect == "postgresql":
            from sqlalchemy.dialects.postgresql import insert
        elif dialect == "sqlite":
            from sqlalchemy.dialects.sqlite import insert
        else:
            raise ValueError("Parent repository requires PostgreSQL or SQLite")
        # Immutable keys: retry is safe and cannot replace an in-flight parent.
        try:
            with self.engine.begin() as db:
                db.execute(
                    insert(parents)
                    .values(rows)
                    .on_conflict_do_nothing(index_elements=["namespace", "parent_key"])
                )
        except SQLAlchemyError:
            raise ProviderError(
                "Insurance parents could not be saved; the published child index was not replaced."
            ) from None

    def fetch(self, namespace, source_id, refs):
        self.ensure_schema()
        keys = list({ref["parentKey"] for ref in refs})
        if not keys:
            return {}
        try:
            with self.engine.connect() as db:
                rows = (
                    db.execute(
                        select(parents).where(
                            and_(
                                parents.c.namespace == str(namespace),
                                parents.c.source_id == str(source_id),
                                parents.c.parent_key.in_(keys),
                            )
                        )
                    )
                    .mappings()
                    .all()
                )
        except SQLAlchemyError:
            raise ProviderError(
                "Insurance parent lookup is unavailable; no unverified child answer was returned."
            ) from None
        return {row["parent_key"]: dict(row) for row in rows}


def install_parent_child(
    store, namespace, doc, parent_contents, repository=None, child_spans=None
):
    target_ns = child_namespace(namespace)
    rows, children = build_document(target_ns, doc, parent_contents, child_spans)
    repo = repository or ParentRepository()
    repo.publish(rows)
    before = store.list_chunks(target_ns, doc["sourceId"])
    if [chunk.content for chunk in before] != [
        content for content, _ in children
    ] or store._fingerprint(target_ns) != store.settings.fingerprint:
        store.index_chunks(
            target_ns, doc["sourceId"], doc["sourceId"] + " " + doc["version"], children
        )
    course = doc.get("chunkStrategy") == COURSE_STRATEGY
    return {
        "parentChildNamespace": target_ns,
        "parentCount": len(rows),
        "childCount": len(children),
        "childSize": 500 if course else CHILD_SIZE,
        "childOverlap": 50 if course else CHILD_OVERLAP,
        "chunkStrategy": COURSE_STRATEGY if course else STRATEGY,
    }


def _reference(chunk, source_id):
    if str(chunk.doc_id) != str(source_id):
        raise ProviderError(
            "Insurance child scope mismatch; no cross-source expansion."
        )
    lines = chunk.content.splitlines()
    if len(lines) < 5 or not lines[2].startswith(MARKER):
        raise ProviderError(
            "Insurance child index is missing metadata; reimport this account's teaching corpus."
        )
    try:
        ref = json.loads(lines[2][len(MARKER) :])
        if (
            ref["sourceId"] != str(source_id)
            or ref["strategy"] not in (STRATEGY, COURSE_STRATEGY)
            or len(ref["parentKey"]) != 64
            or len(ref["documentHash"]) != 64
            or type(ref["start"]) is not int
            or type(ref["end"]) is not int
            or not 0 <= ref["start"] < ref["end"]
        ):
            raise ValueError()
        return ref
    except (ValueError, TypeError, KeyError):
        raise ProviderError(
            "Invalid insurance child-to-parent binding; reimport the source."
        ) from None


def expand_parents(hits, namespace, source_id, repository=None):
    """Validate bindings and deduplicate full chapters in child relevance order."""
    refs = [_reference(hit.chunk, source_id) for hit in hits]
    rows = (repository or ParentRepository()).fetch(namespace, source_id, refs)
    expanded, seen, trace = [], set(), []
    for hit, ref in zip(hits, refs):
        row = rows.get(ref["parentKey"])
        if not row or any(
            row[field] != ref[key]
            for field, key in (
                ("source_id", "sourceId"),
                ("version", "version"),
                ("document_hash", "documentHash"),
                ("revision", "revision"),
                ("parent_id", "parentId"),
                ("content_hash", "contentHash"),
            )
        ):
            raise ProviderError(
                "Insurance parent missing or version binding mismatch; reimport the exact source."
            )
        try:
            parent = Chunk(**json.loads(row["chunk_json"]))
            original = parent.content.split("\n## ", 1)[1].split("\n", 1)[1]
            child_body = hit.chunk.content.split("\n## ", 1)[1].split("\n", 1)[1]
            if (
                parent.kb_id != str(namespace)
                or parent.doc_id != str(source_id)
                or parent.chunk_id != ref["parentId"]
                or _sha(parent.content) != ref["contentHash"]
                or ref["end"] > len(original)
                or original[ref["start"] : ref["end"]] != child_body
            ):
                raise ValueError()
        except (ValueError, TypeError, KeyError, IndexError):
            raise ProviderError(
                "Insurance parent content integrity check failed."
            ) from None
        trace.append(
            {
                "childId": hit.chunk.chunk_id,
                "parentId": parent.chunk_id,
                "parentKey": ref["parentKey"],
                "sourceId": source_id,
                "version": ref["version"],
                "start": ref["start"],
                "end": ref["end"],
            }
        )
        if ref["parentKey"] in seen:
            continue
        seen.add(ref["parentKey"])
        expanded.append(
            SearchHit(
                parent, hit.vector_score, hit.keyword_score, hit.score, hit.fusion_score
            )
        )
    return expanded, trace
