"""Deterministic text-PDF reading order with an auditable glyph provenance map.

No OCR, language model, spelling repair or policy-specific substitutions. Existing
indexes must not be reused when this extractor fingerprint changes.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import math
import re

from pypdf import __version__ as PYPDF_VERSION

ALGORITHM_VERSION = "pypdf-clipped-cells-footnotes-v2"
# Visitor geometry changes between library versions. An algorithm-only tag
# incorrectly allowed distinct extraction results to share an immutable index.
VERSION = ALGORITHM_VERSION + "-pypdf-" + PYPDF_VERSION


def _point(x, y, matrix, height):
    return (matrix[0] * x + matrix[2] * y + matrix[4],
            height - (matrix[1] * x + matrix[3] * y + matrix[5]))


def _compact(text):
    return "".join(text.split())


def extract_page(page, page_no):
    """Read clipped table cells in full, retaining footnotes as a separate region.

    Every non-whitespace emitted character is from a visitor_text fragment. Cell
    geometry only changes reading order; it cannot alter numbers or negation.
    Rotation/skew falls back to pypdf text, rather than guessing its geometry.
    """
    width, height = float(page.mediabox.width), float(page.mediabox.height)
    spans, rectangles, lines, path_point = [], [], [], None
    pending_rectangle = None
    skew = False

    def visit(text, cm, tm, font, size):
        nonlocal skew
        if not text.strip():
            return
        x, y = _point(tm[4], tm[5], cm, height)
        effective = abs(float(size)) * math.hypot(tm[0], tm[1]) * math.hypot(cm[0], cm[1])
        if abs(cm[1]) > 1e-5 or abs(cm[2]) > 1e-5 or abs(tm[1]) > 1e-5 or abs(tm[2]) > 1e-5:
            skew = True
        spans.append({"id": len(spans), "text": text, "x": round(x, 4),
                      "y": round(y, 4), "font_size": round(effective, 4)})

    def operand(op, args, cm, tm):
        nonlocal path_point, pending_rectangle
        if op == b"re" and len(args) == 4:
            x, y, w, h = map(float, args)
            a = _point(x, y, cm, height)
            b = _point(x+w, y+h, cm, height)
            rectangle = (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
            pending_rectangle = rectangle
        elif op in (b"W", b"W*"):
            # Highlight fill rectangles are not text cells. Only a rectangular
            # clipping path supplies actual cell boundaries.
            if pending_rectangle is not None:
                rectangle = pending_rectangle
                if 20 <= rectangle[2]-rectangle[0] <= width*.92 and 10 <= rectangle[3]-rectangle[1] <= height*.9:
                    rectangles.append(rectangle)
            pending_rectangle = None
        elif op in (b"f", b"f*", b"S", b"s", b"B", b"B*"):
            pending_rectangle = None
        elif op == b"m" and len(args) == 2:
            path_point = _point(float(args[0]), float(args[1]), cm, height)
        elif op == b"l" and path_point is not None and len(args) == 2:
            end = _point(float(args[0]), float(args[1]), cm, height)
            if abs(end[1]-path_point[1]) < 1:
                lines.append((min(end[0], path_point[0]), end[1], max(end[0], path_point[0])))
            path_point = end

    plain = page.extract_text(visitor_text=visit, visitor_operand_before=operand) or ""
    missing_position = any(abs(s["x"]) < 1e-7 and abs(s["y"]-height) < 1e-7 for s in spans)
    if skew or missing_position or not spans:
        return {"page": page_no, "body": plain.strip(), "footnotes": "", "spans": spans,
                "blocks": [], "diagnostics": {"fallback": "unreliable_or_rotated_position", "text_preserved": True}}

    # Weight by characters: a handful of large headings cannot become the body font.
    font_counts = Counter()
    for span in spans:
        if .1*width <= span["x"] <= .92*width and span["y"] < .6*height:
            font_counts[round(span["font_size"], 1)] += len(_compact(span["text"]))
    dominant = font_counts.most_common(1)[0][0] if font_counts else 0
    note_y = None
    for x0, y, x1 in sorted(lines, key=lambda v: v[1]):
        if x0 <= .2*width and .12*width <= x1-x0 <= .4*width and .6*height <= y <= .96*height:
            below = [s for s in spans if s["y"] >= y]
            count = sum(len(_compact(s["text"])) for s in below)
            small = sum(len(_compact(s["text"])) for s in below if s["font_size"] < .94*dominant)
            if count >= 12 and small/count >= .6:
                note_y = y
                break
    body = [s for s in spans if note_y is None or s["y"] < note_y]
    notes = [s for s in spans if note_y is not None and s["y"] >= note_y]

    cells = defaultdict(list)
    free = []
    for span in body:
        fits = [rect for rect in set(rectangles)
                if rect[0]-.3 <= span["x"] <= rect[2]+.3 and rect[1]-.3 <= span["y"] <= rect[3]+.3]
        if fits:
            rectangle = min(fits, key=lambda a:(a[2]-a[0])*(a[3]-a[1]))
            cells[rectangle].append(span)
        else:
            free.append(span)

    def lines_for(items):
        rows = []
        def baseline(span):
            return span["y"] + (.45*dominant if span["font_size"] < .75*dominant else 0)
        for span in sorted(items, key=lambda s:(baseline(s),s["x"],s["id"])):
            target = next((row for row in reversed(rows) if abs(baseline(row[0])-baseline(span)) <= 3), None)
            if target is None:
                rows.append([span])
            else:
                target.append(span)
        return [sorted(row,key=lambda s:(s["x"],s["id"])) for row in rows]

    # Rows are physical clipped cells. Their left labels are complete before the
    # right body, never inserted between body lines (e.g. a wrapped title's “费”).
    row_groups = defaultdict(list)
    for rect, items in cells.items():
        key = (round(rect[1],1),round(rect[3],1))
        row_groups[key].append((rect,items))
    ordered = []
    for key, group in row_groups.items():
        ordered.append((key[0], 0, sorted(group,key=lambda pair:pair[0][0])))
    for line in lines_for(free):
        ordered.append((line[0]["y"],1,[(None,line)]))
    ordered.sort(key=lambda item:(item[0],item[1]))

    blocks = []
    def emit(items, region, cell=None):
        text_parts = []; mapping = []; cursor=0
        for row_index,row in enumerate(lines_for(items)):
            if row_index:
                text_parts.append("\n");cursor+=1
            for span in row:
                value=span["text"].strip("\r\n")
                text_parts.append(value)
                mapping.append({"span_id":span["id"],"start":cursor,"end":cursor+len(value)})
                cursor+=len(value)
        raw="".join(text_parts)
        text=raw.strip()
        # Trim offsets consistently, without trimming any non-layout characters.
        leading=len(raw)-len(raw.lstrip())
        trailing_end=len(raw.rstrip())
        for m in mapping:
            original_start,original_end=m["start"],m["end"]
            a,b=max(original_start,leading),min(original_end,trailing_end)
            m["source_fragment_start"]=max(0,a-original_start)
            m["source_fragment_end"]=max(0,b-original_start)
            m["start"]=max(0,a-leading);m["end"]=max(0,b-leading)
        if text:
            blocks.append({"region":region,"page":page_no,"text":text,
                           "cell":list(cell) if cell else None,"mapping":mapping})

    for _,_,group in ordered:
        # A numeric index and its adjacent narrow title are one heading line.
        # A multiline side label stays a separate block, preserving its scope.
        if len(group)>1:
            narrow=[(rect,items) for rect,items in group if rect[2]-rect[0]<.2*width]
            wide=[(rect,items) for rect,items in group if rect[2]-rect[0]>=.2*width]
            if narrow and wide:
                label_items=[s for _,items in narrow for s in items]
                emit(label_items,"body_label")
                for rect,items in wide:emit(items,"body",rect)
                continue
        for rect,items in group:emit(items,"body",rect)
    if notes:
        emit(notes,"footnote")
    body_text="\n\n".join(b["text"] for b in blocks if b["region"]!="footnote")
    note_text="\n\n".join(b["text"] for b in blocks if b["region"]=="footnote")
    # Guard against lost or duplicated characters caused by geometry grouping.
    visitor_chars=Counter(_compact("".join(s["text"] for s in spans)))
    emitted_chars=Counter(_compact(body_text+note_text))
    if emitted_chars != visitor_chars:
        raise ValueError("PDF positioned text was lost or duplicated")
    return {"page":page_no,"body":body_text,"footnotes":note_text,"spans":spans,"blocks":blocks,
            "diagnostics":{"fallback":None,"footnote_separator_y":note_y,"dominant_font_size":dominant,
                           "cell_blocks":len(cells),"character_multiset_preserved":True,
                           "plain_character_multiset_equal":Counter(_compact(plain))==visitor_chars}}


def extract_pdf(reader):
    pages=[extract_page(page,i+1) for i,page in enumerate(reader.pages)]
    # Notes are retained with their page, but cannot split a sentence continued
    # on the next page. The caller must index notes as separate source sections.
    sections=[f"# PDF page {p['page']}\n{p['body']}" for p in pages if p["body"]]
    sections.extend(f"# PDF page {p['page']} footnotes\n{p['footnotes']}" for p in pages if p["footnotes"])
    text="\n\n".join(sections)
    return {"extractor":VERSION,"algorithm":ALGORITHM_VERSION,"pypdf_version":PYPDF_VERSION,
            "pages":pages,"markdown":text,
            "text_sha256":hashlib.sha256(text.encode("utf-8")).hexdigest()}
