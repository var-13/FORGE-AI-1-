"""Groundability Guard agent verifying brief requirements against actual document evidence."""

from __future__ import annotations

from pathlib import Path

from forgeai.core.prompt_loader import load_prompt
from forgeai.core.schemas import (
    DocumentChunk,
    EvidenceItem,
    GroundabilityDecision,
    GroundabilityReport,
    RequirementsDocument,
    RetrievalConfig,
)
from forgeai.ingestion.chunker import chunk_segments
from forgeai.ingestion.loader import load_documents
from forgeai.ingestion.retrieval import HybridRetriever
from forgeai.providers.base import LLMProvider


class GroundabilityGuard:
    """Checks document support before agent generation to prevent hallucinating gaps."""

    def __init__(self, provider: LLMProvider, prompts_dir: Path = Path("prompts")) -> None:
        self.provider = provider
        self.prompts_dir = prompts_dir

    def evaluate(
        self,
        requirements: RequirementsDocument,
        docs_dir: Path,
    ) -> tuple[GroundabilityReport, RequirementsDocument]:
        source_names, segments = load_documents(docs_dir)
        chunks = chunk_segments(segments, chunk_size=700, chunk_overlap=100)
        retriever = HybridRetriever(chunks, RetrievalConfig(top_k=6, lexical_weight=0.55))

        queries = [requirements.brief, *requirements.must_answer_topics[:6]]
        seen_ids: set[str] = set()
        evidence_chunks: list[DocumentChunk] = []
        for q in queries:
            for ch in retriever.retrieve(q, top_k=2):
                if ch.chunk_id not in seen_ids:
                    seen_ids.add(ch.chunk_id)
                    evidence_chunks.append(ch)
            if len(evidence_chunks) >= 10:
                break

        evidence_text = "\n".join(
            f"[{c.source_file} | {c.page_or_row}] {c.text[:320]}"
            for c in evidence_chunks[:10]
        )

        system_prompt = load_prompt("groundability/check_groundability.txt", self.prompts_dir)
        compact_req = (
            f"Purpose: {requirements.agent_purpose}\n"
            f"Scope: {requirements.scope}\n"
            f"Must Answer: {requirements.must_answer_topics}\n"
            f"Must Refuse: {requirements.must_refuse_topics}\n"
            f"Requested Tools: {requirements.requested_tools}"
        )
        user_msg = (
            f"Brief:\n{requirements.brief}\n\n"
            f"Requirements Summary:\n{compact_req}\n\n"
            f"Available Source Files: {source_names}\n\n"
            f"Retrieved Document Evidence:\n{evidence_text}"
        )

        report = self.provider.generate_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
            schema=GroundabilityReport,
        )

        # Deterministic verification: strip any fabricated filenames not in source_names
        valid_sources = set(source_names)
        verified_evidence: list[EvidenceItem] = [
            ev for ev in report.evidence_references if ev.source_file in valid_sources
        ]

        required_refusals = list(dict.fromkeys([*report.required_refusals, *report.unsupported_requirements]))

        # Enforce consistent decision/can_proceed logic
        if report.decision == GroundabilityDecision.UNGROUNDABLE or (
            not report.supported_requirements and not report.partially_supported_requirements
        ):
            decision = GroundabilityDecision.UNGROUNDABLE
            can_proceed = False
        elif report.unsupported_requirements or report.partially_supported_requirements:
            decision = GroundabilityDecision.PARTIALLY_GROUNDED
            can_proceed = True
        else:
            decision = GroundabilityDecision.GROUNDED
            can_proceed = True

        clean_report = GroundabilityReport(
            decision=decision,
            can_proceed=can_proceed,
            supported_requirements=report.supported_requirements,
            partially_supported_requirements=report.partially_supported_requirements,
            unsupported_requirements=report.unsupported_requirements,
            ambiguous_requirements=report.ambiguous_requirements,
            required_refusals=required_refusals,
            evidence_references=verified_evidence,
            reasoning=report.reasoning,
        )

        # Propagate required refusals into RequirementsDocument so AgentGenerator enforces them
        merged_refusals = list(dict.fromkeys([*requirements.must_refuse_topics, *required_refusals]))
        updated_requirements = requirements.model_copy(
            update={
                "must_refuse_topics": merged_refusals,
                "unresolved_ambiguities": list(
                    dict.fromkeys([*requirements.unresolved_ambiguities, *report.ambiguous_requirements])
                ),
            }
        )
        return clean_report, updated_requirements
