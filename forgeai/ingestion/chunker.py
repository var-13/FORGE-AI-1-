"""Configurable text chunking preserving source file and page/row metadata."""

from __future__ import annotations

from forgeai.core.schemas import DocumentChunk
from forgeai.ingestion.loader import ExtractedSegment


def chunk_segments(
    segments: list[ExtractedSegment],
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Split extracted segments into overlapping chunks with provenance metadata."""
    chunks: list[DocumentChunk] = []
    effective_overlap = min(chunk_overlap, max(0, chunk_size // 2))
    counter = 0

    for seg in segments:
        text = " ".join(seg.text.split()) if seg.file_type != "csv" else seg.text.strip()
        if not text:
            continue

        # Keep individual CSV rows intact unless unusually long
        if seg.file_type == "csv" and len(text) <= chunk_size:
            counter += 1
            chunks.append(
                DocumentChunk(
                    chunk_id=f"chunk_{counter:04d}",
                    source_file=seg.source_file,
                    file_type=seg.file_type,
                    page_or_row=seg.page_or_row,
                    text=text,
                    metadata=dict(seg.metadata),
                )
            )
            continue

        start = 0
        part_idx = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            if end < len(text):
                # Prefer breaking on sentence or word boundary near end
                boundary = max(text.rfind(". ", start, end), text.rfind(" ", start, end))
                if boundary > start + (chunk_size // 2):
                    end = boundary + 1

            piece = text[start:end].strip()
            if piece:
                counter += 1
                part_idx += 1
                meta = dict(seg.metadata)
                meta["part"] = str(part_idx)
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"chunk_{counter:04d}",
                        source_file=seg.source_file,
                        file_type=seg.file_type,
                        page_or_row=seg.page_or_row,
                        text=piece,
                        metadata=meta,
                    )
                )

            if end >= len(text):
                break
            start = max(start + 1, end - effective_overlap)

    return chunks
