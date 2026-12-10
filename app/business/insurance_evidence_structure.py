"""Build immutable, source-bound logical evidence before model selection.

PDF pages and ingestion parents are storage boundaries, not legal rule units.
The module preserves every source slice and joins only adjacent body parents of
one bound document.  Headings, list ownership and workflow metadata are derived
from the supplied source; no evaluation cases, answer keys or model are used.
"""
from __future__ import annotations

import hashlib
import re

VERSION = "insurance-evidence-structure-v1"
_ANNEX = re.compile(r"(?m)^[ \t]*附[ \t]*[录件][ \t]*([0-9一二三四五六七八九十]+)[：:]?[ \t]*$")
_CHINESE = re.compile(r"(?m)^[ \t]*([一二三四五六七八九十]+)[、．][ \t]*([^\n]{2,100})$")
_ITEM = re.compile(r"(?m)^[ \t]*(\d{1,2})[.．、](?!\d)[ \t]*")
# MarkdownHeaderTextSplitter represents an original blank-line boundary as a
# Markdown hard break (two spaces + newline). Both layouts retain provenance;
# neither is allowed to turn list/table boundaries into ordinary wrapped lines.
_PARAGRAPH = re.compile(r"\n[ \t]*\n+|[ \t]{2,}\n")
_SUPPLEMENT = re.compile(r"(?:以上|上述|有关|所需).{0,20}(?:证明|资料|材料).{0,16}(?:不完整|不齐全|缺少)|(?:证明|资料|材料)不完整")


def _plain(text):
    return re.sub(r"\s+", "", text)


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _closed(text):
    raw = text.rstrip()
    if raw.endswith(("。", "！", "？", "!", "?")):
        return True
    # English text is also supported by the public PDF API. A decimal amount or
    # dotted numeric heading is not a sentence just because it contains a dot.
    return raw.endswith(".") and bool(re.search(r"[A-Za-z]{2,}", raw))


def _navigation(text):
    # These are explicit source labels for a guide/catalogue/document identity,
    # not inferred relevance labels. They can inherit a TOC's last heading when
    # a PDF begins its actual body on the following page.
    return bool(re.search(r"阅读指引|条款目录|险种(?:简称|代码)[：:]", _plain(text)[:400]))


def _trim(text, start, end):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _validate(parts):
    if len({str(p["part_id"]) for p in parts}) != len(parts):
        raise ValueError("Duplicate source part identifiers")
    # A missing optional binding is tolerated for legacy callers, but an
    # explicitly supplied binding must agree across all of the supplied parts.
    for key in ("doc_id", "tenant_id", "tenantId", "owner_id", "ownerId",
                "version", "versionNo", "version_no", "source_id", "sourceId"):
        values = {str(p[key]) for p in parts if p.get(key) is not None}
        if len(values) > 1:
            raise ValueError("Evidence structure requires one bound " + key)
        if values and any(p.get(key) is None for p in parts):
            raise ValueError("Incomplete evidence source binding: " + key)
    for p in parts:
        if not isinstance(p.get("text"), str):
            raise ValueError("Source text must be a string")


def _streams(parts):
    """Keep footnotes separate and refuse to bridge physical page gaps."""
    streams = []
    current = None
    for part in parts:
        region = part.get("region", "body")
        previous = current["parts"][-1] if current else None
        adjacent = previous is not None and region == "body" and previous.get("region", "body") == "body"
        if adjacent and previous.get("page") is not None and part.get("page") is not None:
            try:
                adjacent = int(part["page"]) - int(previous["page"]) in (0, 1)
            except (TypeError, ValueError):
                adjacent = previous["page"] == part["page"]
        if not adjacent:
            current = {"text": "", "pieces": [], "parts": [], "region": region}
            streams.append(current)
        if current["text"]:
            current["text"] += "\n"  # layout separator, never a factual token
        offset = len(current["text"])
        current["pieces"].append({"part": part, "start": offset, "end": offset + len(part["text"])})
        current["text"] += part["text"]
        current["parts"].append(part)
    return streams


def _heading_end(text, match_end):
    """A wrapped PDF table heading ends at its following blank line."""
    hard_break = re.search(r"[ \t]{2,}$", text[:match_end])
    if hard_break and match_end < len(text) and text[match_end] == "\n":
        return hard_break.start()
    boundary = _PARAGRAPH.search(text, match_end)
    if boundary and boundary.start() - match_end <= 240:
        return boundary.start()
    return match_end


def _sections(stream):
    # Reuse the established decimal/amount/TOC discrimination unchanged.
    from .insurance_sections import _headings
    text = stream["text"]
    headings = []
    for match, _ in _headings(text):
        end = _heading_end(text, match.end())
        title = _plain(text[match.start(2):end])
        if re.match(r"条(?:所|规|约|中|的)", title) or re.search(r"\d+\.\d+", title):
            continue
        # The old router limits display titles to 28 chars.  Structural paths
        # retain wrapped full titles, otherwise sibling material lists collide.
        headings.append({"start": match.start(), "end": end, "number": match.group(1),
                         "title": title, "kind": "decimal"})
    for match in _ANNEX.finditer(text):
        title_start = match.end()
        while title_start < len(text) and text[title_start].isspace():
            title_start += 1
        boundary = _PARAGRAPH.search(text, title_start)
        end = boundary.start() if boundary and boundary.start() - title_start < 200 else match.end()
        title = _plain(text[title_start:end]) or "附录" + match.group(1)
        headings.append({"start": match.start(), "end": end, "number": "附录" + match.group(1),
                         "title": title, "kind": "annex"})
    for match in _CHINESE.finditer(text):
        headings.append({"start": match.start(), "end": match.end(), "number": match.group(1),
                         "title": _plain(match.group(2)), "kind": "chinese"})
    headings.sort(key=lambda h: h["start"])
    # Nested matches within wrapped titles cannot begin another section.
    clean = []
    for heading in headings:
        if not clean or heading["start"] >= clean[-1]["end"]:
            clean.append(heading)
    sections, stack = [], []
    if not clean or clean[0]["start"]:
        sections.append({"start": 0, "end": clean[0]["start"] if clean else len(text),
                         "bodyStart": 0, "path": [], "title": "未编号原文"})
    for i, heading in enumerate(clean):
        if heading["kind"] == "annex":
            stack = []
        elif heading["kind"] == "chinese":
            stack = [p for p in stack if p["kind"] == "annex"]
        else:
            number = heading["number"]
            stack = [p for p in stack if p["kind"] == "decimal" and number.startswith(p["number"] + ".")]
        stack.append({k: heading[k] for k in ("number", "title", "kind")})
        sections.append({"start": heading["start"], "bodyStart": heading["end"],
                         "end": clean[i + 1]["start"] if i + 1 < len(clean) else len(text),
                         "path": [dict(p) for p in stack], "title": heading["title"]})
    return sections


def _workflow(path):
    """An application and a medical-eligibility annex are different flows."""
    kinds = (("treatment_qualification", r"就医资格|治疗资格|审核评估|就医安排|用药.*流程|使用流程"),
             ("claim_application", r"保险金申请|申请所需.*(?:资料|材料)|申领.*资料"),
             ("waiting_period", r"等待期"), ("premium_waiver", r"豁免"),
             ("reinstatement", r"效力.*恢复|恢复.*效力|复效"),
             ("notice", r"保险事故通知"))
    # Eligibility headings take precedence, even if their annex names mention
    # applying for a benefit.  Otherwise the first matching parent owns notices
    # shared across several sibling material sub-sections.
    for kind, pattern in kinds:
        matches = [i for i, node in enumerate(path) if re.search(pattern, node["title"])]
        if matches:
            index = matches[-1] if kind == "treatment_qualification" else matches[0]
            owner = path[:index + 1]
            return {"kind": kind, "title": path[index]["title"], "clausePath": owner,
                    "id": "flow-" + _sha(repr(owner))[:16]}
    return {"kind": "other", "title": path[-1]["title"] if path else "未编号原文",
            "clausePath": path, "id": "flow-" + _sha(repr(path))[:16]}


def _spans(stream, start, end):
    spans = []
    for piece in stream["pieces"]:
        left, right = max(start, piece["start"]), min(end, piece["end"])
        if left >= right:
            continue
        part = piece["part"]
        a, b = left - piece["start"], right - piece["start"]
        span = {"part_id": part["part_id"], "doc_id": part["doc_id"], "page": part.get("page"),
                "part_start": a, "part_end": b, "outputStart": left - start, "outputEnd": right - start}
        if part.get("start") is not None:
            span.update(start=part["start"] + a, end=part["start"] + b)
        spans.append(span)
    return spans


def source_supported_roles(text, workflow):
    """Describe a complete inline supplementation rule in its owning workflow.

    A material list can retain its final notice in the same paragraph. This
    source-level annotation is made before question selection and records exact
    offsets and a hash, rather than treating any occurrence of 'incomplete' as
    another role. A later scope check must prove the full notice is displayed.
    """
    if workflow.get("kind") not in {"claim_application", "premium_waiver", "treatment_qualification"} or not workflow.get("id"):
        return []
    supports = []
    for match in re.finditer(r"[^。！？]+[。！？]", text):
        a, b = _trim(text, *match.span())
        raw = text[a:b]
        plain = _plain(raw)
        if (_SUPPLEMENT.search(plain) and
                re.search(r"(?:我们|本公司).{0,20}(?:通知|要求).{0,16}(?:申请人|受益人|被保险人).{0,12}(?:补充|补齐|补正|补交)", plain)):
            supports.append({"role": "supplement_notice", "workflowId": workflow["id"],
                             "sourceSpans": [{"sourceStart": a, "sourceEnd": b}],
                             "contentSha256": _sha(raw)})
    return supports


def _reference(stream, section, start, end, role="rule", list_parent=None, items=None, **metadata):
    text = stream["text"]
    start, end = _trim(text, start, end)
    if start >= end:
        return None
    content = text[start:end]
    spans = _spans(stream, start, end)
    path = section["path"]
    binding = {key: stream["parts"][0][key] for key in
               ("doc_id", "tenant_id", "tenantId", "owner_id", "ownerId", "version", "versionNo",
                "version_no", "source_id", "sourceId") if stream["parts"][0].get(key) is not None}
    workflow = _workflow(path)
    workflow["id"] = "flow-" + _sha(repr(binding) + workflow["id"])[:20]
    structure = {"version": VERSION, "contentSha256": _sha(content), "clausePath": path,
                 "workflow": workflow, "role": role, "listParent": list_parent, "binding": binding,
                 "items": items or [], "spans": spans, "complete": True, **metadata}
    identifier = "unit-" + _sha(str(spans[0]["doc_id"]) + repr(spans) + content)[:20]
    structure["id"] = identifier
    if role == "material_list":
        structure["supportedRoles"] = source_supported_roles(content, workflow)
    return {"id": identifier, "text": content, "structure": structure, "spans": spans,
            "doc_id": spans[0]["doc_id"], "part_id": spans[0]["part_id"], "page": spans[0]["page"],
            "clausePath": path, "workflow": structure["workflow"], "role": role, "listParent": list_parent}


def _kind(text):
    plain = _plain(text)
    if "保险合同" in plain and len(plain) < 30:
        return "contract"
    if "身份证" in plain and len(plain) < 60:
        return "identity"
    if re.search(r"救护车.*收据|特别.*收据", plain):
        return "special_receipt"
    if "其他证明" in plain or "其他资料" in plain:
        return "other_proof"
    if re.search(r"医院|医疗|病历|诊断|处方|发票|费用|检验|治疗|检测", plain):
        return "medical"
    return "other"


def _blocks(text, start, end):
    cursor = start
    for match in _PARAGRAPH.finditer(text, start, end):
        a, b = _trim(text, cursor, match.start())
        if a < b:
            yield a, b
        cursor = match.end()
    a, b = _trim(text, cursor, end)
    if a < b:
        yield a, b


def _list_label(text, floor, first):
    blocks = list(_blocks(text, floor, first))
    if blocks:
        start, end = blocks[-1]
        plain = _plain(text[start:end])
        if len(plain) < 160 and re.search(r"申请所需.*(?:资料|材料)|证明和资料$|证明和材料$", plain):
            return start, plain
    return first, None


def _list_ranges(stream, section):
    text, start, end = stream["text"], section["bodyStart"], section["end"]
    markers = list(_ITEM.finditer(text, start, end))
    groups, group = [], []
    for marker in markers:
        number = int(marker.group(1))
        if group and (number == 1 or number != int(group[-1].group(1)) + 1):
            groups.append(group)
            group = []
        group.append(marker)
    if group:
        groups.append(group)
    result = []
    for gi, group in enumerate(groups):
        if len(group) < 2 or int(group[0].group(1)) != 1:
            continue
        floor = section["bodyStart"] if not result else result[-1]["end"]
        label_start, label = _list_label(text, floor, group[0].start())
        context = _plain(section["title"] + text[max(floor, group[0].start() - 300):group[0].start()])
        if not re.search(r"(?:证明|资料|材料)|申请所需", context):
            continue
        next_start = groups[gi + 1][0].start() if gi + 1 < len(groups) else end
        # A list item may contain nested numbered lines and multiple paragraphs.
        # The final item's first complete paragraph ends the list; following
        # shared notices/next table labels are not silently absorbed into it.
        last_start = group[-1].start()
        last_end = next_start
        for a, b in _blocks(text, last_start, next_start):
            if a > last_start and _SUPPLEMENT.search(_plain(text[a:b])):
                last_end = a
                break
            if text[a:b].rstrip().endswith(("。", "；", ";")):
                last_end = b
                break
        _, last_end = _trim(text, last_start, last_end)
        title = label or section["title"]
        ref_start = label_start if label else section["start"]
        # Section intro followed by a table label is not needed twice.
        result.append({"start": ref_start, "end": last_end, "title": title,
                       "markers": group, "label": label})
    return result


def _rules(stream, section, start, end):
    """Keep paragraph conditions and consequences together, across pages."""
    text = stream["text"]
    pending = None
    for a, b in _blocks(text, start, end):
        if pending is None:
            pending = a
        # A blank line from PDF layout does not end an unfinished sentence.
        if _closed(text[a:b]):
            for left, right in _independent_rules(text, pending, b):
                yield left, right, (pending, b)
            pending = None
    if pending is not None:
        a, b = _trim(text, pending, end)
        if a < b:
            yield a, b, (a, b)


def _independent_rules(text, start, end):
    """A new explicit subject can start a unit; anaphoric tails cannot.

    This does not cut on semicolons, list items, commas, page breaks, or a
    consequence starting with '但/否则/该/我们'. Such dependent content stays
    with the condition which precedes it. The complete original clauses are
    all present before ranking; this is not answer repair after selection.
    """
    cursor = start
    pattern = (r"[。！？](?=\s*(?:被保险人|保险期间内|本合同保障期间内|您、被保险人|在申请))"
               r"|[.!?](?=\s+(?:A|An|The|This|That|We|You|Verify|No)\b)")
    for match in re.finditer(pattern, text[start:end]):
        boundary = start + match.end()
        yield cursor, boundary
        cursor = boundary
    if cursor < end:
        yield cursor, end


def _conditional_subject(text):
    """Repeated explicit conditional subjects signal parallel source branches.

    This is only structural metadata within one original paragraph. It does not
    infer whether a condition is true or compare any insurance answer values.
    """
    match = re.search(r"(?:^|[\n。！？])\s*(?:若|如果)?"
                      r"(被保险人|投保人|受益人|申请人|本公司|我们|您)"
                      r"(?=因|若|如|在|未|已|无|有)", text)
    return match.group(1) if match else None


def build_evidence_structure(parts):
    """Return all complete logical references from one verified source scope.

    Input parts: part_id/doc_id/text/page and optional region/start/binding keys.
    Part order is immutable reading order. Same-page SQL parents may join; page
    gaps, footnote regions and explicit source/version/tenant mixtures may not.
    Each output span is an exact substring of its input part. Inserted whitespace
    has no source span and is never treated as source factual content.
    """
    _validate(parts)
    references, incomplete = [], 0
    for stream in _streams(parts):
        if stream["region"] != "body":
            # Definitions retain independent raw footnote provenance.
            for section in _sections(stream):
                if stream["text"][section["start"]:section["end"]].strip():
                    ref = _reference(stream, section, section["start"], section["end"], "definition")
                    if ref:
                        references.append(ref)
            continue
        for section in _sections(stream):
            # If the first available page is in the middle of a document and
            # no heading/boundary is supplied, its initial tail is not a proven
            # complete rule. A later local heading still opens a valid clause.
            if not section["path"] and stream["parts"][0].get("page", 1) not in (None, 0, 1):
                if not stream["parts"][0].get("starts_at_boundary", False):
                    incomplete += 1
                    continue
            lists = _list_ranges(stream, section)
            occupied = []
            for group in lists:
                parent = "list-" + _sha(str(parts[0]["doc_id"]) + repr(section["path"]) + group["title"])[:20]
                a, b = _trim(stream["text"], group["start"], group["end"])
                items = []
                for i, marker in enumerate(group["markers"]):
                    x = marker.start()
                    y = group["markers"][i + 1].start() if i + 1 < len(group["markers"]) else b
                    x, y = _trim(stream["text"], x, y)
                    raw = stream["text"][x:y]
                    kind = _kind(raw)
                    self_contained = bool(re.search(r"申请.{1,40}(?:需|应).{0,8}提供", _plain(raw)))
                    items.append({"start": x - a, "end": y - a, "kind": kind,
                                  "selfContained": self_contained, "number": marker.group(1),
                                  "spans": _spans(stream, x, y)})
                    if self_contained:
                        ref = _reference(stream, section, x, y, "material_item", parent,
                                         itemKind=kind, listTitle=group["title"], selfContained=True)
                        if ref:
                            references.append(ref)
                ref = _reference(stream, section, a, b, "material_list", parent, items,
                                 listTitle=group["title"])
                if ref:
                    references.append(ref)
                occupied.append((a, b))
            cursor = section["bodyStart"]
            free = []
            for a, b in sorted(occupied):
                if cursor < a:
                    free.append((cursor, a))
                cursor = max(cursor, b)
            if cursor < section["end"]:
                free.append((cursor, section["end"]))
            for a, b in free:
                for x, y, paragraph in _rules(stream, section, a, b):
                    raw = stream["text"][x:y]
                    plain = _plain(raw)
                    role = "supplement_notice" if _SUPPLEMENT.search(plain) else "rule"
                    # Layout labels without a complete sentence are dependencies,
                    # not independently selectable factual rules.
                    if not _closed(raw) or _navigation(raw):
                        incomplete += 1
                        continue
                    scope_section = section
                    if role == "supplement_notice":
                        flow = _workflow(section["path"])
                        scope_section = {**section, "path": flow["clausePath"]}
                    ref = _reference(stream, scope_section, x, y, role)
                    if ref:
                        subject = _conditional_subject(raw)
                        if role == "rule" and subject:
                            paragraph_spans = _spans(stream, *paragraph)
                            ref["structure"]["_parallelCandidate"] = "parallel-" + _sha(
                                repr(paragraph_spans) + repr(section["path"]) + subject)[:20]
                        references.append(ref)
    # Exact duplicates can occur when a parent already contains a child slice;
    # preserve one stable logical candidate rather than repeat its answer text.
    unique = {}
    for ref in references:
        unique.setdefault(ref["structure"]["id"], ref)
    parallel = {}
    for ref in unique.values():
        candidate = ref["structure"].pop("_parallelCandidate", None)
        if candidate:
            parallel.setdefault(candidate, []).append(ref)
    for group, members in parallel.items():
        if len(members) >= 2:
            ids = [r["id"] for r in members]
            for ref in members:
                ref["structure"].update(parallelGroup=group, parallelUnitIds=ids)
    return {"references": list(unique.values()), "trace": {"version": VERSION,
            "logical_references": len(unique), "incomplete_fragments_excluded": incomplete,
            "scope": "one_bound_source", "source_parts": len(parts)}}


def pack_structured_evidence(parts, question, *, budget=3000, max_sources=12):
    """Rank complete evidence; never cut a sentence/list to meet token budget."""
    from .insurance_sections import _bm25, question_topics
    if not isinstance(question, str) or not question.strip() or budget < 256 or not 1 <= max_sources <= 32:
        raise ValueError("Invalid structured evidence packing request")
    built = build_evidence_structure(parts)
    refs = built["references"]
    scores = _bm25([r["text"] + " " + r["structure"].get("listTitle", "") + " " +
                    " ".join(p["title"] for p in r["clausePath"]) for r in refs], question)
    topics = question_topics(question)
    query = _plain(question)
    for i, ref in enumerate(refs):
        title = " ".join(p["title"] for p in ref["clausePath"]) + ref["structure"].get("listTitle", "")
        for _, pattern in topics:
            if re.search(pattern, title):
                scores[i] += 5
        # Exact business phrase overlap separates sibling lists. No answer facts
        # or case identities enter ranking.
        compact = _plain(ref["structure"].get("listTitle", ""))
        grams = {compact[j:j + 3] for j in range(max(0, len(compact) - 2))}
        scores[i] += sum(g in query for g in grams) * 1.5
    order = sorted(range(len(refs)), key=lambda i: (-scores[i], i))
    # Once a material list is the retrieval anchor, its explicitly source-bound
    # shared supplementation instruction is a dependency. Put it ahead of
    # similarly worded instructions in another annex, before budget selection.
    anchors = [i for i in order if refs[i]["role"] == "material_list"]
    priority = []
    if anchors and re.search(r"材料|资料|凭证|收据|证明|病历", question):
        anchor = anchors[0]
        flow = refs[anchor]["workflow"]["id"]
        dependencies = [i for i in order if refs[i]["role"] == "supplement_notice"
                        and refs[i]["workflow"]["id"] == flow]
        priority = [anchor] + dependencies
    # A multi-part question needs coverage before spare-budget BM25 filling.
    # Long material lists otherwise crowd out a separately requested accident
    # notification clause. Topic families describe intents, never answer values.
    for name, pattern in topics:
        candidates = [i for i in order if re.search(pattern, " ".join(p["title"] for p in refs[i]["clausePath"]))]
        if name == "materials":
            candidates = [i for i in candidates if refs[i]["role"] in ("material_list", "material_item")]
        if candidates:
            # Accident notification is one source chapter: its short deadline
            # and its longer conditional liability/exception paragraph both
            # belong in context. Ranking just one atom favors the longer one.
            if name == "notice":
                flow = refs[candidates[0]]["workflow"]["id"]
                candidates = [i for i in candidates if refs[i]["workflow"]["id"] == flow]
            else:
                candidates = candidates[:1]
            priority.extend(i for i in candidates if i not in priority)
    # Whole-query term frequency can hide a short answer to the last part of a
    # compound question. Allocate one complete candidate per literal subquestion
    # before filling remaining slots. No expansion, answer extraction or gold
    # facts are involved; this is the same scorer on the user's own text.
    subquestions = [s.strip() for s in re.split(r"[？?]", question) if len(s.strip()) >= 6]
    if len(subquestions) > 1:
        texts = [r["text"] + " " + r["structure"].get("listTitle", "") + " " +
                 " ".join(p["title"] for p in r["clausePath"]) for r in refs]
        for subquestion in subquestions:
            values = _bm25(texts, subquestion)
            if values:
                best = max(range(len(refs)), key=lambda i: values[i])
                if values[best] > 0 and best not in priority:
                    priority.append(best)
    order = priority + [i for i in order if i not in priority]
    grouped = {}
    for i, ref in enumerate(refs):
        if ref["structure"].get("parallelGroup"):
            grouped.setdefault(ref["structure"]["parallelGroup"], []).append(i)
    comparison = bool(re.search(r"分别|各自|对比|比较|区别|两种|两者|相比", question))
    comparison_group = None
    if comparison:
        # An already-ranked branch has a source-declared parallel dependency.
        # Reserve that complete group before unrelated spare-budget filling;
        # retaining only the first branch would defeat an explicit comparison.
        for i in order[:max_sources]:
            group = refs[i]["structure"].get("parallelGroup")
            if group in grouped:
                comparison_group = group
                members = grouped[group]
                order = members + [j for j in order if j not in members]
                break
    selected, used = [], 0
    considered = set()
    selected_parallel = []
    for i in order:
        if i in considered:
            continue
        ref = refs[i]
        group = ref["structure"].get("parallelGroup")
        block = grouped[group] if group is not None and group == comparison_group else [i]
        considered.update(block)
        cost = sum(len(refs[j]["text"]) for j in block)
        if scores[i] <= 0 or len(selected) >= max_sources:
            break
        if used + cost <= budget and len(selected) + len(block) <= max_sources:
            selected.extend(refs[j] for j in block)
            used += cost
            if len(block) > 1:
                selected_parallel.append(group)
    trace = {**built["trace"], "characters": used, "budget": budget, "sources": len(selected),
             "topics": [n for n, _ in topics], "ranking": "complete_source_units_bm25_title",
             "parallel_groups_selected": selected_parallel}
    return {"references": selected, "segments": selected, "trace": trace}
