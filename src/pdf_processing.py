from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

from src.models import DocumentChunk


PAGE_BREAK = "\f"


def extract_pdf_pages(pdf_path: Path) -> list[str]:
    if shutil.which("pdftotext"):
        completed = subprocess.run(
            ["pdftotext", "-layout", str(pdf_path), "-"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
        )
        return completed.stdout.split(PAGE_BREAK)

    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "PDF extraction requires either the pdftotext command or the pypdf package."
        ) from exc

    reader = PdfReader(str(pdf_path))
    return [(page.extract_text() or "") for page in reader.pages]


def clean_text(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_pages(
    source: str,
    pages: list[str],
    max_words: int = 850,
    overlap_words: int = 120,
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    buffer: list[tuple[int, str]] = []
    word_count = 0
    chunk_index = 0

    for page_number, raw_page in enumerate(pages, start=1):
        page_text = clean_text(raw_page)
        if not page_text:
            continue

        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", page_text) if part.strip()]
        for paragraph in paragraphs:
            paragraph_words = paragraph.split()
            if word_count and word_count + len(paragraph_words) > max_words:
                chunks.append(_make_chunk(source, chunk_index, buffer))
                chunk_index += 1
                buffer = _overlap_buffer(buffer, overlap_words)
                word_count = sum(len(text.split()) for _, text in buffer)

            buffer.append((page_number, paragraph))
            word_count += len(paragraph_words)

    if buffer:
        chunks.append(_make_chunk(source, chunk_index, buffer))

    return chunks


def _make_chunk(source: str, chunk_index: int, buffer: list[tuple[int, str]]) -> DocumentChunk:
    pages = [page for page, _ in buffer]
    text = "\n\n".join(text for _, text in buffer)
    stem = Path(source).stem
    return DocumentChunk(
        chunk_id=f"{stem}:{chunk_index:04d}",
        source=source,
        page_start=min(pages),
        page_end=max(pages),
        text=text,
    )


def _overlap_buffer(buffer: list[tuple[int, str]], overlap_words: int) -> list[tuple[int, str]]:
    if overlap_words <= 0:
        return []

    selected: list[tuple[int, str]] = []
    total = 0
    for page, text in reversed(buffer):
        selected.append((page, text))
        total += len(text.split())
        if total >= overlap_words:
            break
    return list(reversed(selected))


def build_chunks(data_dir: Path) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for pdf_path in sorted(data_dir.glob("*.pdf")):
        pages = extract_pdf_pages(pdf_path)
        chunks.extend(chunk_pages(source=pdf_path.name, pages=pages))
    return chunks


def save_chunks(chunks: list[DocumentChunk], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[DocumentChunk]:
    with path.open("r", encoding="utf-8") as handle:
        return [DocumentChunk.from_dict(json.loads(line)) for line in handle if line.strip()]
