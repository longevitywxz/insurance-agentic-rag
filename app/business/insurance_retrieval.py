"""Source-bound retrieval with exact parent validation and PDF clause packing.

Teaching chapters keep the existing materials safeguard. Uploaded long PDFs use
numbered rules and original clause fragments under the same context budget.
"""

import hashlib
import math
import re
import time
from dataclasses import replace

from app.business.insurance_corpus import location
from app.business.insurance_question import question_plan

MATERIALS_QUERY = "申请材料清单"
_LIST_REQUEST = re.compile(
    r"(?:列出|列一下|列明|列举|罗列|列|给出|提供|给我|说明|介绍|告诉我).{0,12}(?:申请材料|所需材料|材料清单|资料清单)|"
    r"(?:材料|资料)(?:清单|列表|目录).{0,12}(?:有哪些|是哪些|是什么|包括什么|包括哪些|列明|列出)|"
    r"(?:材料|资料)(?:有哪些|是哪些|包括什么|包括哪些|要哪些|需要哪些)|"
    r"(?:需要|要|需|该|应|必须|准备|提交)(?:提交|准备|交)?(?:什么|哪些|哪几类|哪几份)(?:申请|理赔|报销)?(?:材料|资料)"
)
_NEGATED_LIST = re.compile(r"(?:不要(?!漏)|不用|无需|不必).{0,8}(?:列|材料|资料|清单)")
_EXTRA_FOCUS = re.compile(r"只想知道|仅想知道|只想了解|仅想了解|只了解|仅了解")


def material_list_focus(question):
    focused = question_plan(question)["focusedQuestion"]
    markers = list(_EXTRA_FOCUS.finditer(focused))
    if markers and focused[markers[-1].end():].strip():
        focused = focused[markers[-1].end():].strip()
    parts = [part for part in re.split(r"[，,。；;？！?!]", focused) if not _NEGATED_LIST.search(part)]
    return focused if any(_LIST_REQUEST.search(part) or re.fullmatch(r"\s*(?:申请|理赔|报销)?(?:材料|资料)(?:清单|列表|目录)\s*", part) for part in parts) else None


def protected_chapters(question):
    plan = question_plan(question)
    text = plan["focusedQuestion"]
    protected = set(plan["requiredFacets"])
    protected.add("materials")
    if re.search(r"等待|\d+\s*(?:日|天)|除外|免责|细目|边界", text):
        protected.add("boundary")
    if re.search(r"版本|沿用|套用|借用|新版|旧版|v\d|跨产品|之前|原先", text, re.IGNORECASE):
        protected.add("changes")
    if re.search(r"产品名称|产品身份|哪个产品|何种产品|是否存在.{0,6}版本|有哪些版本", text):
        protected.add("identity")
    return protected


def chapter_role(hit):
    return location(hit.chunk.content).get("chapterId", "").rsplit(":", 1)[-1]


def _retrieve_legacy(store, namespace, question, mode, top_k, source_id):
    result = store.explain_search(namespace, question, mode, top_k, 0, doc_ids=[source_id])
    return _material_rescue(store, namespace, question, mode, top_k, source_id, result)


def _material_rescue(store, namespace, question, mode, top_k, source_id, result):
    selected = result["selected"]
    if not material_list_focus(question) or any(chapter_role(hit) == "materials" for hit in selected):
        return result

    # Explicit keyword mode never requests an embedding, including in live mode.
    supplement = store.explain_search(namespace, MATERIALS_QUERY, "keyword", top_k, 0, doc_ids=[source_id])
    candidate = next((hit for hit in supplement["selected"]
                      if str(hit.chunk.doc_id) == str(source_id) and chapter_role(hit) == "materials"), None)
    protected = protected_chapters(question)
    info = {"kind": "explicit_material_list_keyword_rescue", "query": MATERIALS_QUERY,
            "sourceId": source_id, "newEmbeddingCalls": 0, "inserted": False}
    if candidate is None:
        return {**result, "materialCoverage": {**info, "reason": "same_source_materials_chapter_not_found"}}
    if any(hit.chunk.chunk_id == candidate.chunk.chunk_id for hit in selected):
        return result
    updated = list(selected)
    replaced = None
    if len(updated) >= top_k:
        index = next((i for i in range(len(updated) - 1, -1, -1)
                      if chapter_role(updated[i]) not in protected), None)
        if index is None:
            return {**result, "materialCoverage": {**info, "reason": "all_primary_chapters_explicitly_requested"}}
        replaced = updated[index].chunk.chunk_id
        updated.pop(index)
    updated.append(candidate)
    return {**result, "selected": updated[:top_k], "materialCoverage": {
        **info, "inserted": True, "insertedChunk": candidate.chunk.chunk_id,
        "replacedChunk": replaced, "protectedRoles": sorted(protected),
    }}


def retrieve_insurance(store, namespace, question, mode, top_k, source_id, *,
                       parent_child=None, rerank_enabled=None, query_vector=None,
                       parent_repository=None, evidence_question=None):
    """Search child vectors/BM25, expand exact SQL parents, rerank full chapters.

    The business layer chooses namespace/source_id. No model-provided filter is
    passed through. Legacy evaluation fixtures can explicitly select the old
    chapter-only strategy; a production LocalIndexStore defaults to hierarchy.
    """
    from app.business.insurance_parent_child import child_namespace, expand_parents
    from app.services.providers import ProviderError

    settings = getattr(store, "settings", None)
    if parent_child is None:
        parent_child = bool(getattr(settings, "insurance_parent_child_enabled", settings is not None))
    if not parent_child:
        return _retrieve_legacy(store, namespace, question, mode, top_k, source_id)
    if not 1 <= top_k <= 12:
        raise ValueError("Insurance parent top_k must be between 1 and 12")
    ns = child_namespace(namespace)
    bound_children = store.list_chunks(ns, source_id)
    if not bound_children:
        raise ProviderError("Insurance child index is not installed; explicitly reimport this account's teaching corpus.")
    candidate_k = min(36, max(12, top_k * 3))
    use_rerank = (bool(getattr(settings, "insurance_rerank_enabled", getattr(settings, "rerank_enabled", False)))
                  if rerank_enabled is None else bool(rerank_enabled))
    use_rerank = use_rerank and getattr(settings, "mode", "offline") != "offline"

    def search(query, search_mode, vector=None):
        kwargs = {"doc_ids": [str(source_id)]}
        if vector is not None and search_mode != "keyword":
            kwargs["query_vector"] = vector
        raw = store.explain_search(ns, query, search_mode, candidate_k, 0, **kwargs)
        expanded, mapping = expand_parents(raw["selected"], ns, str(source_id), parent_repository)
        return raw, expanded, mapping

    raw, expanded, mapping = search(question, mode, query_vector)
    timings = dict(raw.get("timings", {}))
    started = time.perf_counter()
    if use_rerank and expanded:
        order = store.client.rerank(question, [hit.chunk.content for hit in expanded])
        # Provider adapters validate this too; guard custom/local test adapters.
        if (len(order) != len(expanded)
                or any(type(index) is not int or not isinstance(score, (int, float))
                       or not math.isfinite(score) for index, score in order)
                or sorted(index for index, _ in order) != list(range(len(expanded)))):
            raise ProviderError("Insurance reranker returned invalid parent indexes.")
        ranked = [replace(expanded[index], score=score) for index, score in order]
    else:
        ranked = expanded
    timings["rerankLatencyMs"] = round((time.perf_counter() - started) * 1000, 2) if use_rerank else 0
    result = {**raw, "selected": ranked[:top_k], "parentCandidates": expanded,
              "rerank": ranked if use_rerank else [], "timings": timings,
              "parentChild": {"namespace": ns, "candidateTopK": candidate_k,
                              "childHits": len(raw["selected"]), "parentHits": len(expanded),
                              "bindings": mapping},
              "reranker": {"enabled": use_rerank, "called": bool(use_rerank and expanded),
                           "model": getattr(settings, "rerank_model", None) if use_rerank else None,
                           "inputParentIds": [h.chunk.chunk_id for h in expanded],
                           "rankedParentIds": [h.chunk.chunk_id for h in ranked]}}

    packed = _pack_uploaded_pdf(store, ns, source_id, question, top_k,
                                bound_children, expanded, parent_repository,
                                catalog_question=evidence_question)
    if packed is not None:
        result["selected"] = packed["selected"]
        result["structuredEvidence"] = packed["structuredEvidence"]
        result["sectionEvidence"] = packed["trace"]
        timings["sectionPackingLatencyMs"] = packed["trace"]["latencyMs"]
        return result

    class ParentSearch:
        def explain_search(self, _namespace, query, search_mode, _top_k, _rerank, **_kwargs):
            supplement_raw, supplement, supplement_mapping = search(query, search_mode)
            result["parentChild"]["materialSupplementBindings"] = supplement_mapping
            return {**supplement_raw, "selected": supplement}

    # A material-list request may need a low-ranked but mandatory same-version
    # chapter. Keep that explicit old quality safeguard after neural reranking.
    return _material_rescue(ParentSearch(), ns, question, mode, top_k, source_id, result)


def _pack_uploaded_pdf(store, namespace, source_id, question, top_k,
                       children, initial_parents, parent_repository, *, catalog_question=None):
    """Read only verified immutable parents of the already bound PDF source.

    No extra embedding/rerank call is made. The ordinary semantic candidate
    search remains observable, while deterministic clause coverage prevents a
    long parent or a missed child from erasing an explicitly requested rule.
    """
    from app.business.insurance_parent_child import expand_parents
    from app.business.insurance_evidence_structure import pack_structured_evidence
    from app.services.answer_contract import render_evidence_catalog
    from app.services.index_store import SearchHit
    from app.services.providers import ProviderError

    if not initial_parents or not all(":pdf-" in location(h.chunk.content)["chapterId"]
                                      for h in initial_parents):
        return None
    started = time.perf_counter()
    # Validate every child using the exact same namespace/source/version/hash
    # binding as ordinary parent expansion; a broader retrieval is never used.
    verified, bindings = expand_parents(
        [SearchHit(c, 0.0, 0.0, 0.0) for c in children],
        namespace, str(source_id), parent_repository)
    verified.sort(key=lambda hit: hit.chunk.chunk_index)
    if not all(":pdf-" in location(h.chunk.content)["chapterId"] for h in verified):
        raise ProviderError("Insurance PDF source contains an incompatible parent binding.")
    identities = {(str(h.chunk.doc_id), h.chunk.kb_id,
                   location(h.chunk.content)["documentHash"],
                   location(h.chunk.content)["documentRevision"]) for h in verified}
    if len(identities) != 1:
        raise ProviderError("Insurance PDF evidence crosses a document version or account boundary.")
    parts, by_id = [], {}
    for hit in verified:
        chunk = hit.chunk
        body = chunk.content.split("\n## ", 1)[1].split("\n", 1)[1]
        part = {"part_id": chunk.chunk_id, "doc_id": str(chunk.doc_id),
                "page": chunk.page_no, "text": body,
                "tenant_id": chunk.kb_id,
                "version": location(chunk.content)["documentRevision"],
                "source_id": str(source_id),
                "section_path": chunk.section or "",
                "region": "footnote" if "footnote" in (chunk.section or "").lower()
                else "body"}
        parts.append(part)
        by_id[chunk.chunk_id] = hit

    # Charge the actual source/unit catalogue, including its display headings,
    # against the same 3000-character model-input budget as the CPU adapter.
    budget, selected, evidence, packed, catalog_chars = 3000, [], [], None, 0
    while budget >= 256:
        packed = pack_structured_evidence(parts, question, budget=budget, max_sources=top_k)
        selected, evidence = [], []
        for reference in packed["references"]:
            _validate_structured_spans(reference, parts)
            spans = reference["spans"]
            original = by_id[spans[0]["part_id"]]
            chunk = original.chunk
            prefix, body = chunk.content.split("\n## ", 1)
            heading = body.split("\n", 1)[0]
            digest = hashlib.sha256(repr(spans).encode("utf-8")).hexdigest()[:16]
            chunk_id = f"{chunk.chunk_id}:evidence:{digest}"
            # The old SearchHit shape remains available to callers. Consumers
            # of these logical references must use the body and audited spans
            # below, rather than treating a multi-page rule as one raw interval.
            content = prefix + "\n## " + heading + "\n" + reference["text"]
            derived = replace(chunk, chunk_id=chunk_id, content=content)
            selected.append(replace(original, chunk=derived))
            pages = [s["page"] for s in spans if type(s.get("page")) is int]
            evidence.append({"quote": reference["text"],
                             "evidenceStructure": reference["structure"],
                             "provenance": spans, "sourceId": str(source_id),
                             "docId": str(chunk.doc_id), "chunkId": chunk_id,
                             "filename": chunk.filename, "page": min(pages) if pages else None,
                             "pageEnd": max(pages) if pages else None,
                             "version": location(chunk.content)["documentRevision"],
                             "score": original.score})
        catalog_chars = len(render_evidence_catalog(evidence, question=catalog_question or question))
        if catalog_chars <= 3000:
            break
        budget -= max(1, catalog_chars - 3000)
    if catalog_chars > 3000:
        raise ProviderError("Insurance source catalogue exceeds the fixed evidence budget.")
    trace = {**packed["trace"], "modelCatalogCharacters": catalog_chars,
             "modelCatalogBudget": 3000, "verifiedParents": len(verified),
             "verifiedChildren": len(children), "newModelCalls": 0,
             "latencyMs": round((time.perf_counter() - started) * 1000, 2),
             "bindings": [{"parentId": s["part_id"], "sourceId": s["doc_id"],
                           "page": s["page"], "start": s["part_start"],
                           "end": s["part_end"], "outputStart": s["outputStart"],
                           "outputEnd": s["outputEnd"], "reference": i}
                          for i, ref in enumerate(packed["references"], 1) for s in ref["spans"]]}
    return {"selected": selected, "structuredEvidence": evidence, "trace": trace}


def _validate_structured_spans(reference, parts):
    """Check every composite byte range against a verified immutable parent.

    Whitespace may separate excerpts; every non-whitespace character must come
    from an exact parent range. Neither a heading nor a model supplied label is
    allowed to become an insurance fact during reference assembly.
    """
    from app.services.providers import ProviderError

    text, spans = reference["text"], reference["spans"]
    lookup = {p["part_id"]: p for p in parts}
    if not spans or len(lookup) != len(parts):
        raise ProviderError("Insurance structured evidence has no unambiguous raw parents.")
    cursor = 0
    for span in spans:
        parent = lookup.get(span.get("part_id"))
        a, b, x, y = (span.get(k) for k in ("part_start", "part_end", "outputStart", "outputEnd"))
        if (parent is None or any(type(v) is not int for v in (a, b, x, y))
                or not 0 <= a < b <= len(parent["text"])
                or not cursor <= x < y <= len(text)
                or text[cursor:x].strip()
                or parent["text"][a:b] != text[x:y]
                or str(span.get("doc_id")) != str(parent["doc_id"])
                or span.get("page") != parent.get("page")):
            raise ProviderError("Insurance structured evidence does not match its immutable parent spans.")
        cursor = y
    if text[cursor:].strip():
        raise ProviderError("Insurance structured evidence contains unbound trailing text.")
    if reference["structure"].get("contentSha256") != hashlib.sha256(text.encode("utf-8")).hexdigest():
        raise ProviderError("Insurance structured evidence metadata does not match its body.")
