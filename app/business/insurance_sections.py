"""Source-bound section routing and evidence packing for long insurance clauses.

This module has no model, database, gold-label, or network dependency. Domain
synonyms describe user intents, never product values or expected answers. Every
returned fragment is a contiguous substring of exactly one supplied source part.
"""
from __future__ import annotations

from collections import Counter
import math
import re

VERSION = "insurance-section-evidence-v1"
_HEADING = re.compile(
    r"(?m)^[ \t]*(\d+(?:\.\d+){1,3})(?![\d.])[ \t]*"
    r"(?:\r?\n[ \t]*){0,3}([^\r\n]{2,160})")
_QUANTITY_TITLE = re.compile(
    r"^(?:[万亿]?元|美元|欧元|港元|人民币|[%％]|"
    r"(?:倍|天|日|周|月|年|岁|次|份)(?=[\s，。；:：,]|$))")
_TOKENS = re.compile(r"[\u3400-\u9fff]|[a-zA-Z0-9]+")

# User language -> actual section-title families. No answer, period or product ID.
_TOPICS = (
    ("waiting", r"等待|等.{0,4}(?:天|日)|不用重新等|刚生效|生效.{0,12}(?:天|日).{0,12}(?:病|确诊)|(?:前|内)\d+(?:天|日).{0,8}确诊", r"等待期"),
    ("renewal", r"续保|重新(?:买|投保)|到期|期满|届满|保证期", r"保险期间|续保"),
    ("continuation", r"责任延续|(?:住院|出院).{0,20}(?:到期|届满)|(?:到期|届满).{0,20}(?:住院|出院)", r"责任延续"),
    ("materials", r"材料|资料|凭证|收据|原始|病历|出院小结|申请.{0,8}(?:要交|提交|准备)", r"保险金.{0,3}申请|申请.{0,3}(?:资料|材料)|申领"),
    ("payment_time", r"核定|复杂.{0,12}(?:多久|时间)|(?:给付|理赔|审批|审核).{0,8}(?:多久|时间)|到账", r"保险金.{0,3}给付|给付保险金"),
    ("notice", r"通知|报案|报备", r"保险事故通知|事故.{0,3}通知"),
    ("cooling", r"犹豫|反悔|刚签收|冷静期", r"犹豫期"),
    ("surrender", r"退保|解除|退掉|全退|退出|退回差额", r"解除合同|合同.{0,3}解除"),
    ("age", r"年龄|周岁|出生|宝宝|婴儿|\d+岁", r"投保范围|投保年龄|投保对象"),
    ("attached", r"主险|单独投保|同时投保", r"合同生效|合同.{0,3}生效|合同成立与"),
    ("premium", r"交费|缴费|续交|欠交|催告|交清", r"保险费.{0,3}支|宽限期"),
    ("change", r"变更|口头|批注|书面.{0,3}协议", r"合同内容变|合同变更"),
    ("reinstatement", r"复效|恢复.{0,5}效力|重新.{0,5}生效|停效|停着|效力中止", r"效力中止|恢复|复效"),
    ("beneficiary", r"受益|份额|身故.{0,8}先后", r"受益人"),
    ("pharmacy", r"院外.{0,5}药|购药|外配处方|囤药", r"住院期间及|院外|药品"),
    ("medical_eligibility", r"就医资格|任意医院|任意用药|医院等级|就诊部门|(?:住院|医疗).{0,8}责任.{0,8}延续|(?:住院|医疗).{0,8}延续", r"医学治疗|一般医疗|住院医疗"),
    ("optional", r"只想买|单独投保|可选部分|基本部分", r"保险责任"),
    ("reimbursement", r"医保|补偿|免赔|起付|报销比例|给付比例|给付系数|赔付比例", r"保险金计算|给付比例|给付系数|免赔额|补偿原则|医疗保险金|保险责任"),
)


def _tokens(value):
    lower = value.lower()
    return re.findall(r"[a-z0-9_#+.-]+", lower) + re.findall(r"[\u4e00-\u9fff]", lower)


def _title(tail):
    return re.split(r"\s{2,}", tail.strip(), maxsplit=1)[0][:28]


def _headings(text, start=0, end=None):
    """Recognize PDF heading layouts without rewriting source offsets.

    A PDF can place the title next to its number or on the next nonblank line.
    Quantity expressions and multi-column/dotted contents remain non-headings.
    Use the same validated boundaries when ending a glossary definition.
    """
    for match in _HEADING.finditer(text, start, len(text) if end is None else end):
        tail = match.group(2)
        if "…" in tail or re.search(r"\.{3,}|\d+\.\d+", tail):
            continue
        title = _title(tail)
        if _QUANTITY_TITLE.match(title):
            continue
        if len(re.findall(r"[\u3400-\u9fff]", title)) < 2:
            continue
        yield match, title


def build_sections(parts):
    """Accept ordered {part_id,doc_id,page,text,start?} dictionaries.

    ``start`` locates that part in an immutable whole document when available.
    Offsets within each part are always retained, including across page breaks.
    """
    sections, current = [], None
    for part in parts:
        text = part["text"]
        matches = []
        for match, title in _headings(text):
            matches.append((match.start(), match.group(1), title))
        starts = [(0, None, None)] if not matches or matches[0][0] > 0 else []
        starts.extend(matches)
        for i, (start, number, title) in enumerate(starts):
            end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
            if end <= start:
                continue
            if number is not None:
                current = {"id": len(sections), "number": number, "title": title, "pieces": []}
                sections.append(current)
            if current is None:
                current = {"id": len(sections), "number": None, "title": "未编号原文", "pieces": []}
                sections.append(current)
            current["pieces"].append({"part": part, "start": start, "end": end})
    # PDF footnotes often define a marked term (e.g. a facility) outside the
    # numbered clause. Keep each definition as another original source range.
    definition = re.compile(r"(?m)^[ \t]*(\d{1,3})(?!\d)[ \t]*([\u4e00-\u9fff][^。；:\n]{0,31}?)(?:指|[：:])")
    for part in parts:
        matches = list(definition.finditer(part["text"]))
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(part["text"])
            next_clause = next(_headings(part["text"], match.end(), end), None)
            if next_clause:
                end = next_clause[0].start()
            sections.append({"id": len(sections), "number": "definition:" + part["part_id"] + ":" + match.group(1),
                             "title": match.group(2).strip(),
                             "pieces": [{"part": part, "start": match.start(), "end": end}]})
    for section in sections:
        section["text"] = "\n".join(p["part"]["text"][p["start"]:p["end"]] for p in section["pieces"])
    return sections


def question_topics(question):
    topics = [(name, headings) for name, pattern, headings in _TOPICS if re.search(pattern, question)]
    if re.search(r"犹豫期(?:后|外)|过了犹豫期|超过犹豫期", question):
        topics = [(name, pattern) for name, pattern in topics if name != "cooling"]
    if any(name == "cooling" for name, _ in topics) and not re.search(r"犹豫期(?:后|外)|过了|超过|全退|单独", question):
        topics = [(name, pattern) for name, pattern in topics if name != "surrender"]
    return topics[:6]


def _bm25(texts, query):
    counts = [Counter(_tokens(t)) for t in texts]
    df = Counter(term for c in counts for term in c)
    lengths = [sum(c.values()) for c in counts]
    avg = sum(lengths) / max(1, len(lengths))
    terms = _tokens(query)
    result = []
    for counts_one, length in zip(counts, lengths):
        score = 0.0
        for term in terms:
            tf = counts_one[term]
            if tf:
                idf = math.log(1 + (len(texts) - df[term] + .5) / (df[term] + .5))
                score += idf * tf * 2.5 / (tf + 1.5 * (.25 + .75 * length / max(avg, 1)))
        result.append(score)
    return result


def _atoms(piece):
    """Split only at existing punctuation, retaining original layout and offsets."""
    text = piece["part"]["text"]
    start, limit = piece["start"], piece["end"]
    for match in re.finditer(r"[^。！？；]+[。！？；]?", text[start:limit]):
        a, b = start + match.start(), start + match.end()
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            yield {"part": piece["part"], "start": a, "end": b}


def _merge_ranges(ranges):
    grouped = {}
    for item in ranges:
        grouped.setdefault(item["part"]["part_id"], []).append(item)
    merged = []
    for items in grouped.values():
        for item in sorted(items, key=lambda x: x["start"]):
            if merged and merged[-1]["part"]["part_id"] == item["part"]["part_id"] and item["start"] <= merged[-1]["end"] + 40:
                # Fill a small gap with actual original text, never concatenate it away.
                merged[-1] = {**merged[-1], "end": max(merged[-1]["end"], item["end"])}
            else:
                merged.append(dict(item))
    return merged


def _child_windows(pieces, size=500, overlap=50):
    result = []
    for piece in pieces:
        part = piece["part"]
        begin, end = piece["start"], piece["end"]
        # Page-aware 1800-character parent boundaries mirror ingestion kernels.
        parent_start = begin
        while parent_start < end:
            limit = min(parent_start + 1800, end)
            if limit < end:
                boundary = part["text"].rfind("\n", parent_start + 900, limit)
                if boundary > parent_start:
                    limit = boundary + 1
            start = parent_start
            while start < limit:
                stop = min(start + size, limit)
                if part["text"][start:stop].strip():
                    result.append({"part": part, "start": start, "end": stop})
                if stop == limit:
                    break
                start = stop - overlap
            parent_start = limit
    return result


def segment_label(part):
    return f"\n[来源:{part['doc_id']};页:{part.get('page')};段:{part['part_id']}]\n"


def _cost(ranges):
    return sum(x["end"] - x["start"] + len(segment_label(x["part"])) for x in ranges)


def pack_evidence(question, parts, *, budget=3000, max_sources=5):
    """Select original rule/condition spans, with section-topic coverage first.

    Input must already be filtered to one owner/product/version/source. This
    function additionally refuses mixed document IDs; it never broadens scope.
    """
    if not isinstance(question, str) or not question.strip() or budget < 256 or not 1 <= max_sources <= 12:
        raise ValueError("Invalid insurance evidence packing request")
    if len({p["doc_id"] for p in parts}) > 1:
        raise ValueError("Evidence packing requires one bound document")
    if len({p["part_id"] for p in parts}) != len(parts):
        raise ValueError("Duplicate source part identifiers")
    if not parts:
        return {"segments": [], "trace": {"version": VERSION, "topics": [], "characters": 0}}
    sections = build_sections(parts)
    scores = _bm25([s["text"] for s in sections], question)
    topics = question_topics(question)
    # Earlier duplicate numbered items usually belong to the overview/reading
    # guide. The later detailed clause is authoritative for section routing.
    by_number = {}
    for i, section in enumerate(sections):
        if section["number"]:
            by_number.setdefault(section["number"], []).append(i)
    latest = {number: ([i for i in indices if len(sections[i]["text"]) >= 150] or indices)[-1]
              for number, indices in by_number.items()}
    groups, picked_sections = [], set()
    for name, pattern in topics:
        eligible = [i for i, s in enumerate(sections) if re.search(pattern, s["title"])
                    and latest.get(s["number"], i) == i]
        if not eligible and name == "waiting":
            eligible = [i for i, s in enumerate(sections) if "等待期" in s["text"]
                        and s["number"] and latest.get(s["number"]) == i]
        if not eligible:
            continue
        best = max(eligible, key=lambda i: scores[i])
        if best not in picked_sections:
            groups.append((name, sections[best]))
            picked_sections.add(best)
    # Literal clause-title overlap handles product-specific benefit names
    # without storing product IDs or expected facts. Body-only rank remains the
    # fallback when the user uses no identifiable section terminology.
    query_plain = "".join(re.findall(r"[\u4e00-\u9fff]", question))
    lexical_titles = []
    for i, section in enumerate(sections):
        if section["number"] and latest.get(section["number"]) != i:
            continue
        title_plain = "".join(re.findall(r"[\u4e00-\u9fff]", section["title"].split(" ")[0]))
        bigrams = {title_plain[j:j+2] for j in range(len(title_plain)-1)}
        overlap = sum(term in query_plain for term in bigrams)
        if overlap >= 2:
            lexical_titles.append((overlap, scores[i], i))
    for _, _, i in sorted(lexical_titles, reverse=True)[:1]:
        if i not in picked_sections:
            groups.append(("literal_title", sections[i]))
            picked_sections.add(i)
    # Resolve an explicitly named glossary term as a separate evidence need;
    # definitions live in page footnotes and can be absent from benefit chunks.
    definitions = [i for i, section in enumerate(sections)
                   if str(section["number"]).startswith("definition:")
                   and section["title"] in question and 2 <= len(section["title"]) <= 20]
    if definitions:
        i = max(definitions, key=lambda i: scores[i])
        if i not in picked_sections:
            groups.insert(0, ("named_definition", sections[i]))
            picked_sections.add(i)
    # Preserve complete short clauses, including condition lists, before using
    # child-level BM25 as the general-query fallback. No answer text is created.
    selected, selected_sections = [], []
    for position, (name, section) in enumerate(groups):
        pieces = section["pieces"]
        remaining = len(groups) - position - 1
        ceiling = budget - min(400 * remaining, budget // 2)
        proposal = _merge_ranges([*selected, *pieces])
        if len(proposal) <= max_sources and _cost(proposal) <= ceiling:
            selected = proposal
            selected_sections.append(section["id"])
            continue
        # A very long chapter is anchored at its best 500-character child;
        # adjacent context is retained as one continuous original span.
        options = _child_windows(pieces)
        values = _bm25([p["part"]["text"][p["start"]:p["end"]] for p in options], question)
        for i in sorted(range(len(options)), key=lambda i: -values[i]):
            proposal = _merge_ranges([*selected, options[i]])
            if len(proposal) <= max_sources and _cost(proposal) <= ceiling:
                selected = proposal
                selected_sections.append(section["id"])
                break
    # The fallback uses the same 500/50 child shape as the existing strong BM25
    # baseline. It is deliberately not sentence-round-robin or query expansion.
    candidates = _child_windows([{"part": p, "start": 0, "end": len(p["text"])} for p in parts])
    values = _bm25([p["part"]["text"][p["start"]:p["end"]] for p in candidates], question)
    for i in sorted(range(len(candidates)), key=lambda i: -values[i]):
        if values[i] <= 0:
            break
        proposal = _merge_ranges([*selected, candidates[i]])
        if len(proposal) <= max_sources and _cost(proposal) <= budget:
            selected = proposal
    segments = []
    for item in selected:
        part = item["part"]
        a, b = item["start"], item["end"]
        segments.append({"part_id": part["part_id"], "doc_id": part["doc_id"], "page": part.get("page"),
                         "part_start": a, "part_end": b,
                         "start": part.get("start", 0) + a, "end": part.get("start", 0) + b,
                         "text": part["text"][a:b]})
    return {"segments": segments, "trace": {"version": VERSION, "topics": [n for n, _ in topics],
             "section_count": len(sections), "selected_sections": [{"number": sections[i]["number"], "title": sections[i]["title"]} for i in selected_sections],
             "characters": _cost(selected), "budget": budget, "sources": len(segments), "scope": "one_bound_source"}}


def build_evidence_structure(parts):
    """Build complete, provenance-preserving logical insurance evidence."""
    from .insurance_evidence_structure import build_evidence_structure as build
    return build(parts)


def pack_structured_evidence(parts, question, *, budget=3000, max_sources=12):
    """Production/CPU entry point; legacy pack_evidence remains reproducible."""
    from .insurance_evidence_structure import pack_structured_evidence as pack
    return pack(parts, question, budget=budget, max_sources=max_sources)
