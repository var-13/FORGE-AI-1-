"""Document discovery and format-specific text extraction with metadata preservation."""

from __future__ import annotations

import csv
from pathlib import Path

from docx import Document as DocxDocument
from pydantic import BaseModel, Field
from pypdf import PdfReader

from forgeai.core.exceptions import DocumentIngestionError

SUPPORTED_EXTENSIONS = {".pdf", ".csv", ".txt", ".md", ".docx"}


class ExtractedSegment(BaseModel):
    """Single extracted page, CSV row group, or text segment before chunking."""

    source_file: str
    file_type: str
    page_or_row: str
    text: str
    metadata: dict[str, str] = Field(default_factory=dict)


def discover_documents(docs_dir: Path) -> list[Path]:
    """Discover all supported documents in a folder deterministically."""
    if not docs_dir.exists() or not docs_dir.is_dir():
        raise DocumentIngestionError(f"Documents directory does not exist: {docs_dir}")

    files = sorted(
        p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise DocumentIngestionError(
            f"No supported documents ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) found in {docs_dir}"
        )
    return files


def _load_pdf(path: Path, rel_name: str) -> list[ExtractedSegment]:
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise DocumentIngestionError(f"Failed to read PDF '{rel_name}': {exc}") from exc

    segments: list[ExtractedSegment] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            segments.append(
                ExtractedSegment(
                    source_file=rel_name,
                    file_type="pdf",
                    page_or_row=f"page {idx}",
                    text=text,
                    metadata={"page": str(idx)},
                )
            )
    return segments


def _load_csv(path: Path, rel_name: str) -> list[ExtractedSegment]:
    segments: list[ExtractedSegment] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row_idx, row in enumerate(reader, start=1):
                pairs = [f"{k}: {v}" for k, v in row.items() if k and v is not None and str(v).strip()]
                if pairs:
                    segments.append(
                        ExtractedSegment(
                            source_file=rel_name,
                            file_type="csv",
                            page_or_row=f"row {row_idx}",
                            text=" | ".join(pairs),
                            metadata={"row": str(row_idx)},
                        )
                    )
    except Exception as exc:
        raise DocumentIngestionError(f"Failed to read CSV '{rel_name}': {exc}") from exc
    return segments


def _load_text(path: Path, rel_name: str) -> list[ExtractedSegment]:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").strip()
    except Exception as exc:
        raise DocumentIngestionError(f"Failed to read text file '{rel_name}': {exc}") from exc
    if not content:
        return []
    return [
        ExtractedSegment(
            source_file=rel_name,
            file_type=path.suffix.lstrip(".").lower(),
            page_or_row="full_text",
            text=content,
            metadata={},
        )
    ]


def _load_docx(path: Path, rel_name: str) -> list[ExtractedSegment]:
    try:
        doc = DocxDocument(str(path))
    except Exception as exc:
        raise DocumentIngestionError(f"Failed to read DOCX '{rel_name}': {exc}") from exc

    lines: list[str] = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
            if cells:
                lines.append(" | ".join(cells))

    text = "\n".join(lines).strip()
    if not text:
        return []
    return [
        ExtractedSegment(
            source_file=rel_name,
            file_type="docx",
            page_or_row="document",
            text=text,
            metadata={},
        )
    ]


def load_documents(docs_dir: Path) -> tuple[list[str], list[ExtractedSegment]]:
    """Load and parse all supported documents from docs_dir."""
    files = discover_documents(docs_dir)
    all_segments: list[ExtractedSegment] = []
    source_names: list[str] = []

    for path in files:
        rel_name = path.relative_to(docs_dir).as_posix()
        source_names.append(rel_name)
        ext = path.suffix.lower()
        if ext == ".pdf":
            all_segments.extend(_load_pdf(path, rel_name))
        elif ext == ".csv":
            all_segments.extend(_load_csv(path, rel_name))
        elif ext in {".txt", ".md"}:
            all_segments.extend(_load_text(path, rel_name))
        elif ext == ".docx":
            all_segments.extend(_load_docx(path, rel_name))

    if not all_segments:
        raise DocumentIngestionError(f"Documents in {docs_dir} yielded no extractable text.")
    return source_names, all_segments
