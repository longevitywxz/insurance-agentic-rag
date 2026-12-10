"""Authenticated PDF ingestion through the independently implemented public parser.

An upload creates its own immutable account-scoped version. It never replaces a
teaching v1/v2, and the extracted document is evidence rather than verified law
or an underwriting decision. No cloud parser or generative repair is implied.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy import Column, Integer, String, Table, Text, select, update

from app.business import database
from app.business.insurance_parent_child import COURSE_STRATEGY, install_parent_child
from app.business.security import current_user
from app.services.pdf_layout import VERSION as PDF_LAYOUT_VERSION

router = APIRouter()
MAX_BYTES = 8 * 1024 * 1024
MAX_PAGES = 100
MAX_TEXT = 100_000
PARSER_FINGERPRINT = hashlib.sha256((PDF_LAYOUT_VERSION + "|public-pdf-v1-500-50").encode()).hexdigest()[:12]
_schema_lock = RLock()
pdf_versions = Table(
    "insurance_pdf_version",
    database.metadata,
    Column("user_id", Integer, primary_key=True),
    Column("product_id", String(128), primary_key=True),
    Column("version", String(128), primary_key=True),
    Column("source_id", String(128), nullable=False),
    Column("document_hash", String(64), nullable=False),
    Column("status", String(32), nullable=False),
    Column("payload_json", Text, nullable=False),
)


def _table():
    with _schema_lock:
        pdf_versions.create(database.engine, checkfirst=True)


def _base_product(pid):
    from app.business.insurance import product

    p = product(pid)
    if not p:
        raise HTTPException(422, "Unknown insurance product")
    return p


def _row(pid, version, user):
    if not user:
        return None
    _table()
    with database.Session() as db:
        return (
            db.execute(
                select(pdf_versions).where(
                    pdf_versions.c.user_id == user["id"],
                    pdf_versions.c.product_id == pid,
                    pdf_versions.c.version == version,
                )
            )
            .mappings()
            .first()
        )


def lookup_version(pid, version, user):
    row = _row(pid, version, user)
    if not row or row["status"] != "READY":
        return None
    return json.loads(row["payload_json"])["versionSpec"]


def list_versions(user):
    _table()
    with database.Session() as db:
        rows = (
            db.execute(select(pdf_versions).where(pdf_versions.c.user_id == user["id"]))
            .mappings()
            .all()
        )
    return [
        json.loads(row["payload_json"])["public"] | {"status": row["status"]}
        for row in rows
    ]


def _save(pid, version, user, source, digest, status, payload):
    _table()
    where = (
        pdf_versions.c.user_id == user["id"],
        pdf_versions.c.product_id == pid,
        pdf_versions.c.version == version,
    )
    with database.Session.begin() as db:
        old = db.execute(select(pdf_versions).where(*where)).mappings().first()
        if old and old["document_hash"] != digest:
            raise HTTPException(
                409, "Uploaded version hash prefix collision; existing source retained"
            )
        values = {
            "source_id": source,
            "document_hash": digest,
            "status": status,
            "payload_json": json.dumps(payload, ensure_ascii=False),
        }
        if old:
            db.execute(update(pdf_versions).where(*where).values(**values))
        else:
            db.execute(
                pdf_versions.insert().values(
                    user_id=user["id"], product_id=pid, version=version, **values
                )
            )


def _course_extract(path):
    """Use both original course parser and splitter, with all model init disabled."""
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    from app.services.pdf_pipeline import PublicPDFPipeline

    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise HTTPException(422, "Encrypted PDF is not supported")
        if not 1 <= len(reader.pages) <= MAX_PAGES:
            raise HTTPException(422, "PDF must contain between 1 and 100 pages")
        # This parser path is the course's local pypdf branch, not a MinerU substitute.
        pipeline = PublicPDFPipeline()
        markdown = pipeline._parse_and_optimize(str(path.resolve()))
    except (PyPdfError, OSError):
        raise HTTPException(
            422, "PDF could not be parsed; upload an unencrypted text PDF"
        ) from None
    except ValueError:
        raise HTTPException(
            422, "PDF has no usable text; scanned documents need OCR before import"
        ) from None
    if not markdown.strip() or len(markdown) > MAX_TEXT:
        raise HTTPException(
            422,
            "PDF has no text or exceeds 100,000 extracted characters; scanned PDF needs OCR",
        )
    product = SimpleNamespace(id=0, clause_name=path.name)
    course_parents, course_children = pipeline._chunk(markdown, product)
    if not course_parents or not course_children:
        raise HTTPException(422, "PDF produced no indexable insurance sections")
    layout = getattr(pipeline, "_pdf_layout", None)
    if layout is not None:
        (path.parent / ("layout-" + PARSER_FINGERPRINT + ".json")).write_text(
            json.dumps(layout, ensure_ascii=False, indent=2), encoding="utf-8")
    return markdown, course_parents, course_children


def _transform(pid, version, digest, source, filename, course_parents, course_children):
    """Retain the actual 500/50 course children and map their exact parent spans."""
    by_id = {str(parent.id): index for index, parent in enumerate(course_parents)}
    spans = [[] for _ in course_parents]
    for child in course_children:
        index = by_id[str(child.metadata["parent_id"])]
        parent = course_parents[index]
        prefix = "\n".join(parent.section_path) + "\n"
        if not child.page_content.startswith(prefix):
            raise ValueError("Course child section path mismatch")
        text = child.page_content[len(prefix) :]
        start = parent.content.find(text)
        if not text or start < 0:
            raise ValueError("Course child is not a contiguous parent excerpt")
        spans[index].append((start, start + len(text), text))
    if any(not group for group in spans):
        raise ValueError("Course parent has no retrievable child")
    revision = PDF_LAYOUT_VERSION
    target = []
    for index, parent in enumerate(course_parents):
        heading = " / ".join(parent.section_path) or f"PDF section {index + 1}"
        # Page headings come from the course's local PDF extraction. Do not invent
        # Markdown line numbers for a binary PDF.
        page = re.search(r"PDF page (\d+)", heading)
        page_no = int(page[1]) if page else None
        target.append(
            (
                (
                    f"来源：{source} / 版本：{version} / 章节：{source}:pdf-{index + 1}\n"
                    f"原文：{filename} / 提取章节：{heading} / 修订：{revision} / SHA256：{digest}\n"
                    f"## {heading}\n{parent.content}"
                ),
                page_no,
            )
        )
    return (
        {
            "productId": pid,
            "sourceId": source,
            "version": version,
            "sha256": digest,
            "revision": revision,
            "chunkStrategy": COURSE_STRATEGY,
            "extractorFingerprint": PARSER_FINGERPRINT,
        },
        target,
        spans,
    )


def _safe_pdf_filename(filename):
    name = Path(filename.replace("\\", "/")).name[:180]
    return re.sub(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]", " ", name)


def import_pdf(pid, filename, raw, user, store):
    base = _base_product(pid)
    if not filename.lower().endswith(".pdf") or not raw.startswith(b"%PDF-"):
        raise HTTPException(422, "Upload a text PDF file")
    if not raw or len(raw) > MAX_BYTES:
        raise HTTPException(413, "PDF exceeds 8 MiB")
    filename = _safe_pdf_filename(filename)
    digest = hashlib.sha256(raw).hexdigest()
    # Identical PDF bytes under a changed parser are a new immutable extraction,
    # never permission to reuse the old index or overwrite its extracted text.
    version = "uploaded-" + digest[:8] + "-" + PARSER_FINGERPRINT
    source = "pdf-" + hashlib.sha256((pid + ":" + digest + ":" + PARSER_FINGERPRINT).encode()).hexdigest()[:48]
    old = _row(pid, version, user)
    if old and old["document_hash"] != digest:
        raise HTTPException(409, "Uploaded version hash prefix collision")
    if old and old["status"] == "READY":
        # Check actual account index existence rather than pretending a removed
        # index is still ready. An explicit repeat import can repair it.
        from app.business.insurance_parent_child import child_namespace

        existing = store.list_chunks(child_namespace("insurance_" + str(user["id"])), source)
        if existing:
            from app.business.insurance_corpus import location
            from app.services.providers import ProviderError

            public = json.loads(old["payload_json"])["public"]
            if _safe_pdf_filename(public["filename"]) != public["filename"]:
                raise HTTPException(409, "旧上传记录的来源文件名无效，已阻止复用；请保留原PDF并通过维护流程重建该版本索引。")
            try:
                if any(location(chunk.content)["documentHash"] != digest for chunk in existing):
                    raise ProviderError("Source hash does not match uploaded PDF")
            except (ProviderError, KeyError):
                raise HTTPException(409, "旧上传记录的来源元数据无效，已阻止复用；请保留原PDF并通过维护流程重建该版本索引。") from None
            return public | {
                "status": "READY",
                "reused": True,
            }
    directory = store.settings.storage_dir / "insurance-pdf" / str(user["id"]) / digest / PARSER_FINGERPRINT
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "source.pdf"
    if not path.exists():
        temporary = directory / ("source-" + str(time.time_ns()) + ".tmp")
        temporary.write_bytes(raw)
        os.replace(temporary, path)
    payload = {
        "public": {
            "productId": pid,
            "version": version,
            "sourceId": source,
            "filename": filename,
            "documentHash": digest,
            "parser": "course-pypdf-layout",
            "parserVersion": PDF_LAYOUT_VERSION,
            "extractorFingerprint": PARSER_FINGERPRINT,
            "sourceVerified": False,
            "notice": "用户上传资料，尚未经保险机构或人工核实。",
        }
    }
    _save(pid, version, user, source, digest, "PENDING", payload)
    try:
        markdown, course_parents, course_children = _course_extract(path)
        (directory / "extracted.md").write_text(markdown, encoding="utf-8")
        doc, target, spans = _transform(
            pid, version, digest, source, filename, course_parents, course_children
        )
        namespace = "insurance_" + str(user["id"])
        # Keep chapter compatibility and publish immutable SQL parents before the
        # course child vector snapshot. Existing teaching sources are untouched.
        if not store.list_chunks(namespace, source):
            store.index_chunks(namespace, source, filename, target)
        info = install_parent_child(store, namespace, doc, target, child_spans=spans)
        payload["public"].update(info)
        payload["versionSpec"] = {
            "version": version,
            "sourceId": source,
            "text": "用户上传PDF，仅解释来源，不认定真实保险责任。",
            "claimTypes": list(
                dict.fromkeys(t for v in base["versions"] for t in v["claimTypes"])
            ),
            "requiredMaterials": [],
            "requiresManualMaterialDefinition": True,
            "sourceVerified": False,
        }
        payload["manifest"] = doc
        payload["extractedHash"] = hashlib.sha256(markdown.encode()).hexdigest()
        _save(pid, version, user, source, digest, "READY", payload)
    except BaseException:
        _save(pid, version, user, source, digest, "FAILED", payload)
        raise
    return payload["public"] | {"status": "READY", "reused": False}


@router.post("/api/insurance/knowledge/pdf/import")
def upload_pdf(
    productId: str,
    file: Annotated[UploadFile, File()],
    user: Annotated[dict, Depends(current_user)],
):
    from app.business.routes import rag

    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(415, "Expected application/pdf")
    raw = file.file.read(MAX_BYTES + 1)
    return import_pdf(productId, file.filename or "", raw, user, rag.index_store)


@router.get("/api/insurance/knowledge/pdf/versions")
def uploaded_versions(user: Annotated[dict, Depends(current_user)]):
    return {"versions": list_versions(user)}
