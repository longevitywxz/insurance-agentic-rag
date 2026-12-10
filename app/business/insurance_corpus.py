"""Versioned teaching chapters; published index remains readable if an update fails."""

import hashlib, json, re, time
from pathlib import Path
from sqlalchemy import select, update
from app.business.database import Session, insurance_ingest

ROOT = Path(__file__).resolve().parents[2] / "data/insurance"


def corpus():
    manifest = json.loads((ROOT / "detailed/manifest.json").read_text(encoding="utf-8"))
    for doc in manifest["documents"]:
        file = (ROOT / doc["file"]).resolve()
        if ROOT.resolve() not in file.parents:
            raise ValueError("Corpus path outside teaching data")
        lines = file.read_text(encoding="utf-8").splitlines()
        for sec in doc["sections"]:
            actual = "\n".join(lines[sec["startLine"] - 1 : sec["endLine"]])
            if actual != "## " + sec["heading"] + "\n" + sec["text"]:
                raise ValueError("Chapter source location/content mismatch")
        doc["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
        doc["revision"] = manifest["revision"]
    return manifest["documents"]


def contents(doc):
    return [
        (
            f"来源：{doc['sourceId']} / 版本：{doc['version']} / 章节：{s['chapterId']}\n原文：{doc['file']}:L{s['startLine']}-L{s['endLine']} / 修订：{doc['revision']} / SHA256：{doc['sha256']}\n## {s['heading']}\n{s['text']}",
            None,
        )
        for s in doc["sections"]
    ]


def state(user_id, source_id, **values):
    with Session.begin() as db:
        old = (
            db.execute(
                select(insurance_ingest).where(
                    insurance_ingest.c.user_id == user_id,
                    insurance_ingest.c.source_id == source_id,
                )
            )
            .mappings()
            .first()
        )
        if old:
            db.execute(
                update(insurance_ingest)
                .where(
                    insurance_ingest.c.user_id == user_id,
                    insurance_ingest.c.source_id == source_id,
                )
                .values(**values, updated_at=time.time())
            )
        else:
            db.execute(
                insurance_ingest.insert().values(
                    user_id=user_id,
                    source_id=source_id,
                    updated_at=time.time(),
                    **values,
                )
            )


def statuses(user_id):
    with Session() as db:
        return [
            dict(r)
            for r in db.execute(
                select(insurance_ingest).where(insurance_ingest.c.user_id == user_id)
            ).mappings()
        ]


def install_document(store, ns, user_id, doc):
    target = contents(doc)
    state(
        user_id,
        doc["sourceId"],
        status="PENDING",
        target_hash=doc["sha256"],
        error=None,
    )
    try:
        before = store.list_chunks(ns, doc["sourceId"])
        if [c.content for c in before] != [t[0] for t in target]:
            store.index_chunks(
                ns, doc["sourceId"], doc["sourceId"] + " " + doc["version"], target
            )
        # Retain the published chapter index used by historical reports. New
        # consultation retrieval uses a separate child index plus SQL parents.
        from app.business.insurance_parent_child import install_parent_child

        hierarchy = install_parent_child(store, ns, doc, target)
        state(
            user_id,
            doc["sourceId"],
            status="READY",
            active_hash=doc["sha256"],
            error=None,
        )
    except Exception as exc:
        state(
            user_id,
            doc["sourceId"],
            status="FAILED",
            error=type(exc).__name__
            + "; prior published corpus retained, retry import explicitly",
        )
        raise
    return {
        "productId": doc["productId"],
        "version": doc["version"],
        "sourceId": doc["sourceId"],
        "sha256": doc["sha256"],
        "chapterCount": len(doc["sections"]),
        **hierarchy,
    }


def clean_excerpt(text):
    if text.startswith("来源：") and "\n## " in text:
        return "## " + text.split("\n## ", 1)[1]
    return text


def location(text):
    lines = text.splitlines()
    if not text.startswith("来源："):
        return {
            "chapterId": "legacy-summary",
            "sourceLocation": "legacy contract summary",
        }
    from app.services.providers import ProviderError

    # File names/headings are untrusted display data and may contain metadata
    # words. Only the canonical trailing fields define provenance. Never emit
    # missing or forged metadata for an older malformed stored source.
    header = lines[1] if len(lines) > 1 else ""
    prefix, hash_separator, digest = header.rpartition(" / SHA256：")
    source_location, revision_separator, revision = prefix.rpartition(" / 修订：")
    if (not header.startswith("原文：") or not hash_separator or not revision_separator
            or not re.fullmatch(r"[0-9a-fA-F]{64}", digest)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", revision)):
        raise ProviderError("来源元数据不完整或校验值无效，已阻止输出引用；请保留原始资料并重建该上传版本索引。")
    return {
        "chapterId": lines[0].split("章节：", 1)[-1],
        "sourceLocation": source_location,
        "documentRevision": revision,
        "documentHash": digest,
    }
