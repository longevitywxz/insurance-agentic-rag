from __future__ import annotations

import re
from urllib.request import Request, urlopen
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pypdf import PdfReader


@dataclass
class ParsedPage:
    page_no: int | None
    text: str


class DocumentParser:
    """Extracts text from common document formats used by knowledge bases."""

    def parse(self, filename: str, data: bytes) -> list[ParsedPage]:
        suffix = Path(filename).suffix.lower()
        if suffix == ".pdf":
            return self._parse_pdf(data)
        if suffix == ".docx":
            return self._parse_docx(data)
        if suffix not in ('.txt', '.md'):
            raise ValueError('仅支持 PDF、DOCX、Markdown 和 UTF-8 TXT。')
        return [ParsedPage(page_no=None, text=data.decode('utf-8-sig'))]

    def _parse_pdf(self, data: bytes) -> list[ParsedPage]:
        temp_path = None
        try:
            import tempfile

            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(data)
                temp_path = tmp.name
            reader = PdfReader(temp_path)
            return [
                ParsedPage(page_no=index + 1, text=page.extract_text() or "")
                for index, page in enumerate(reader.pages)
            ]
        finally:
            if temp_path:
                Path(temp_path).unlink(missing_ok=True)

    def _parse_docx(self, data: bytes) -> list[ParsedPage]:
        import tempfile

        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
                tmp.write(data)
                temp_path = tmp.name
            doc = DocxDocument(temp_path)
            text = "\n".join(paragraph.text for paragraph in doc.paragraphs)
            return [ParsedPage(page_no=None, text=text)]
        finally:
            if temp_path:
                Path(temp_path).unlink(missing_ok=True)


class TextCleaner:
    def clean(self, text: str) -> str:
        text = text.replace("\u0000", " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


def validate_public_url(url):
    """Reject local-file/credential URLs and private DNS targets before any fetch."""
    import ipaddress,socket
    from urllib.parse import urlsplit
    parsed=urlsplit(url)
    if parsed.scheme not in ('http','https') or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('URL import requires a public HTTP(S) URL without credentials')
    try:addresses=socket.getaddrinfo(parsed.hostname,parsed.port or (443 if parsed.scheme=='https' else 80),type=socket.SOCK_STREAM)
    except (OSError,ValueError):raise ValueError('URL host could not be resolved') from None
    if not addresses or any(not ipaddress.ip_address(row[4][0]).is_global for row in addresses):
        raise ValueError('Local/private/reserved network URL import is forbidden')

class WebPageFetcher:
    """Fetches public HTML pages and extracts readable text for RAG indexing."""

    def fetch(self, url: str) -> tuple[str, str]:
        from urllib.request import HTTPRedirectHandler,build_opener
        validate_public_url(url)
        class PublicRedirect(HTTPRedirectHandler):
            def redirect_request(self,req,fp,code,msg,headers,newurl):
                validate_public_url(newurl)
                return super().redirect_request(req,fp,code,msg,headers,newurl)
        request = Request(url, headers={"User-Agent": "RAGKnowledgeBaseDemo/0.1"})
        with build_opener(PublicRedirect()).open(request, timeout=15) as response:
            content_type = response.headers.get("Content-Type", "")
            raw = response.read(2_000_000)
        if "text/html" not in content_type and not url.lower().endswith((".html", "/")):
            text = raw.decode("utf-8", errors="ignore")
            return self._title_from_url(url), text
        soup = BeautifulSoup(raw, "html.parser")
        for node in soup(["script", "style", "nav", "footer", "aside", "noscript"]):
            node.decompose()
        title = soup.title.get_text(" ", strip=True) if soup.title else self._title_from_url(url)
        main = soup.find("main") or soup.find("article") or soup.body or soup
        headings = [h.get_text(" ", strip=True) for h in main.find_all(["h1", "h2", "h3"])]
        paragraphs = [p.get_text(" ", strip=True) for p in main.find_all(["p", "li"])]
        text = "\n\n".join([title, *headings, *paragraphs])
        return title, text

    def _title_from_url(self, url: str) -> str:
        return url.rstrip("/").split("/")[-1] or url


class TextChunker:
    """Chunk by paragraph first, then fall back to fixed-size windows."""

    def split(self, text: str, chunk_size: int, chunk_overlap: int, strategy: str = 'paragraph') -> list[str]:
        if chunk_size < 1 or not 0 <= chunk_overlap < chunk_size:
            raise ValueError('分块重叠必须小于分块长度，且不能为负数。')
        if strategy == 'fixed':
            return [p for p in self._window(text, chunk_size, chunk_overlap) if p.strip()]
        if strategy not in ('paragraph', 'recursive', 'sentence'):
            raise ValueError('未知分块策略。')
        pattern = r'(?<=[。！？；!?;])' if strategy == 'sentence' else r'\n\s*\n'
        paragraphs = [p.strip() for p in re.split(pattern, text) if p.strip()]
        chunks: list[str] = []
        current = ""

        for paragraph in paragraphs:
            if len(paragraph) > chunk_size:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(self._window(paragraph, chunk_size, chunk_overlap))
                continue
            candidate = paragraph if not current else current + "\n\n" + paragraph
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                chunks.append(current)
                current = paragraph

        if current:
            chunks.append(current)
        return [chunk for chunk in chunks if chunk.strip()]

    def _window(self, text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
        step = max(1, chunk_size - chunk_overlap)
        return [text[i : i + chunk_size] for i in range(0, len(text), step)]


def tokenize(text: str) -> list[str]:
    lower = text.lower()
    latin = re.findall(r"[a-z0-9_#+.-]+", lower)
    cjk = re.findall(r"[\u4e00-\u9fff]", lower)
    return latin + cjk
