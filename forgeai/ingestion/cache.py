"""Thread-safe caching for document extraction, chunking, and hybrid retrieval indexes."""

from __future__ import annotations

from pathlib import Path
from threading import Lock

from forgeai.core.schemas import DocumentChunk, RetrievalConfig
from forgeai.ingestion.chunker import chunk_segments
from forgeai.ingestion.loader import ExtractedSegment, discover_documents, load_documents
from forgeai.ingestion.retrieval import HybridRetriever

_LOCK = Lock()
_DOC_CACHE: dict[tuple[str, tuple[tuple[str, int, int], ...]], tuple[list[str], list[ExtractedSegment]]] = {}
_CHUNK_CACHE: dict[tuple[str, tuple[tuple[str, int, int], ...], int, int], list[DocumentChunk]] = {}
_RETRIEVER_CACHE: dict[tuple[str, tuple[tuple[str, int, int], ...], int, int, float], HybridRetriever] = {}


def _docs_fingerprint(docs_dir: Path) -> tuple[str, tuple[tuple[str, int, int], ...]]:
    resolved = str(docs_dir.resolve())
    files = discover_documents(docs_dir)
    fp = tuple((f.relative_to(docs_dir).as_posix(), f.stat().st_mtime_ns, f.stat().st_size) for f in files)
    return resolved, fp


def get_cached_documents(docs_dir: Path) -> tuple[list[str], list[ExtractedSegment]]:
    """Return cached (source_names, segments), invalidating automatically if files change."""
    resolved, fp = _docs_fingerprint(docs_dir)
    key = (resolved, fp)
    with _LOCK:
        cached = _DOC_CACHE.get(key)
    if cached is not None:
        return cached
    loaded = load_documents(docs_dir)
    with _LOCK:
        _DOC_CACHE[key] = loaded
    return loaded


def get_cached_chunks(
    docs_dir: Path,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Return cached DocumentChunks for a given chunk_size and chunk_overlap."""
    resolved, fp = _docs_fingerprint(docs_dir)
    key = (resolved, fp, chunk_size, chunk_overlap)
    with _LOCK:
        cached = _CHUNK_CACHE.get(key)
    if cached is not None:
        return cached
    _, segments = get_cached_documents(docs_dir)
    chunks = chunk_segments(segments, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    with _LOCK:
        _CHUNK_CACHE[key] = chunks
    return chunks


def get_cached_retriever(
    docs_dir: Path,
    config: RetrievalConfig | None = None,
) -> tuple[list[DocumentChunk], HybridRetriever]:
    """Return cached (chunks, HybridRetriever) for the given RetrievalConfig."""
    cfg = config or RetrievalConfig()
    resolved, fp = _docs_fingerprint(docs_dir)
    key = (resolved, fp, cfg.chunk_size, cfg.chunk_overlap, cfg.lexical_weight)
    chunks = get_cached_chunks(docs_dir, chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)
    with _LOCK:
        cached = _RETRIEVER_CACHE.get(key)
    if cached is not None:
        return chunks, cached
    retriever = HybridRetriever(chunks, cfg)
    with _LOCK:
        _RETRIEVER_CACHE[key] = retriever
    return chunks, retriever
