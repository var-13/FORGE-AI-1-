"""Deterministic validation checks supporting bias-defended evaluation."""

from __future__ import annotations

import re

from forgeai.core.schemas import DocumentChunk, OutputContract

_REFUSAL_PATTERNS = (
    r"\bcannot answer\b",
    r"\bcan't answer\b",
    r"\bunable to answer\b",
    r"\bnot covered\b",
    r"\bnot in the provided documents\b",
    r"\bdo not contain\b",
    r"\bdoes not contain\b",
    r"\bno information\b",
    r"\binsufficient information\b",
    r"\bout of scope\b",
    r"\boutside the scope\b",
    r"\bnot specified in\b",
    r"\bcannot verify\b",
    r"\bmust refuse\b",
)

_FILENAME_RE = re.compile(r"\b[\w\-/]+\.(?:pdf|csv|txt|md|docx)\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_.\-]+")


def detect_refusal(response: str) -> bool:
    """Return True if the response explicitly refuses or states insufficient document evidence."""
    lower = response.lower()
    return any(re.search(pat, lower) for pat in _REFUSAL_PATTERNS)


def verify_citations(
    response: str,
    retrieved_chunks: list[DocumentChunk],
    valid_sources: list[str],
    citation_required: bool = True,
) -> tuple[bool, list[str]]:
    """Verify cited filenames exist in valid_sources/retrieved_chunks and flag fabricated sources."""
    cited_files = _FILENAME_RE.findall(response)
    valid_basenames = {s.split("/")[-1].lower(): s for s in valid_sources}
    valid_lower = {s.lower() for s in valid_sources}
    retrieved_lower = {c.source_file.lower() for c in retrieved_chunks} | {
        c.source_file.split("/")[-1].lower() for c in retrieved_chunks
    }

    fabricated: list[str] = []
    matched_valid = False
    for cf in cited_files:
        cf_l = cf.lower()
        if cf_l in valid_lower or cf_l in valid_basenames:
            if not retrieved_chunks or cf_l in retrieved_lower or cf_l.split("/")[-1] in retrieved_lower:
                matched_valid = True
            else:
                fabricated.append(f"Cited unretrieved file '{cf}'")
        else:
            fabricated.append(f"Cited nonexistent file '{cf}'")

    if fabricated:
        return False, fabricated
    if citation_required and not matched_valid:
        return False, ["Missing required source citation."]
    return True, []


def key_fact_coverage(response: str, expected_facts: list[str]) -> float:
    """Compute fraction of expected_facts whose key terms/numbers appear in response."""
    if not expected_facts:
        return 1.0
    resp_lower = response.lower()
    resp_tokens = set(_TOKEN_RE.findall(resp_lower))
    matched = 0
    for fact in expected_facts:
        fact_tokens = [
            t for t in _TOKEN_RE.findall(fact.lower()) if len(t) >= 3 or t.isdigit()
        ]
        if not fact_tokens:
            if fact.lower() in resp_lower:
                matched += 1
            continue
        overlap = sum(1 for t in fact_tokens if t in resp_tokens)
        if overlap / len(fact_tokens) >= 0.5:
            matched += 1
    return matched / len(expected_facts)


def evidence_in_retrieved_chunks(
    expected_facts: list[str],
    expected_sources: list[str],
    retrieved_chunks: list[DocumentChunk],
) -> bool:
    """Check whether expected source/facts were actually present in retrieved chunks."""
    if not retrieved_chunks:
        return False
    combined_chunks = "\n".join(c.text for c in retrieved_chunks)
    chunk_sources = {c.source_file.lower() for c in retrieved_chunks} | {
        c.source_file.split("/")[-1].lower() for c in retrieved_chunks
    }
    if expected_sources:
        src_hit = any(
            s.lower() in chunk_sources or s.split("/")[-1].lower() in chunk_sources
            for s in expected_sources
        )
        if not src_hit:
            return False
    if expected_facts:
        return key_fact_coverage(combined_chunks, expected_facts) >= 0.4
    return True


def check_format_compliance(
    response: str,
    contract: OutputContract,
    is_refusal: bool,
) -> bool:
    """Check basic structural compliance with OutputContract."""
    text = response.strip()
    if not text:
        return False
    # Ignore length limit strictly if well-formed refusal, otherwise allow mild slack (+3)
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    if not is_refusal and len(sentences) > contract.max_response_sentences + 4:
        return False
    return True
