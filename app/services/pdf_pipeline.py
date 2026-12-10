"""Public PDF adapter built from the positioned extractor and exact windows.

No course pipeline, ORM model or third-party product source is imported.
"""
import hashlib
import re
from types import SimpleNamespace
from pypdf import PdfReader
from .pdf_layout import extract_pdf


class PublicPDFPipeline:
    def _parse_and_optimize(self, path):
        self._pdf_layout = extract_pdf(PdfReader(path))
        # The extractor returns positioned plain text with page headings.
        return self._pdf_layout['markdown']

    def _chunk(self, markdown, product):
        parents, children = [], []
        sections = re.split(r'(?m)(?=^# PDF page )', markdown)
        for section in sections:
            if not section.strip():
                continue
            first, _, body = section.partition('\n')
            body = body.strip()
            if not body:
                continue
            heading = first.lstrip('# ').strip()
            ident = hashlib.sha256((heading+'\n'+body).encode()).hexdigest()
            parent = SimpleNamespace(id=ident, section_path=[heading], content=body)
            parents.append(parent)
            start = 0
            while start < len(body):
                end = min(start+500, len(body))
                children.append(SimpleNamespace(page_content=heading+'\n'+body[start:end],
                                                metadata={'parent_id':ident}))
                if end == len(body):
                    break
                start = end-50
        return parents, children
