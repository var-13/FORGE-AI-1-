"""Automated Eval Generator creating >=20 document-derived test cases."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from forgeai.core.prompt_loader import load_prompt
from forgeai.core.schemas import (
    AgentDefinition,
    EvalCase,
    EvalCategory,
    EvalDataset,
    ExpectedBehavior,
    RequirementsDocument,
)
from forgeai.ingestion.chunker import chunk_segments
from forgeai.ingestion.loader import load_documents
from forgeai.providers.base import LLMProvider


class _EvalBatchPayload(BaseModel):
    cases: list[EvalCase] = Field(default_factory=list)


class EvalGenerator:
    """Generates >=20 structured, document-grounded evaluation cases without hand-written questions."""

    def __init__(
        self,
        provider: LLMProvider,
        prompts_dir: Path = Path("prompts"),
        min_cases: int = 20,
    ) -> None:
        self.provider = provider
        self.prompts_dir = prompts_dir
        self.min_cases = max(20, min_cases)

    def generate(
        self,
        docs_dir: Path,
        requirements: RequirementsDocument,
        agent: AgentDefinition,
        dataset_id: str | None = None,
    ) -> EvalDataset:
        source_names, segments = load_documents(docs_dir)
        chunks = chunk_segments(segments, chunk_size=750, chunk_overlap=80)

        # Sample evenly across all source files so multi-doc and single-doc coverage is balanced
        per_file: dict[str, list[str]] = {name: [] for name in source_names}
        for ch in chunks:
            bucket = per_file.setdefault(ch.source_file, [])
            if len(bucket) < 4:
                bucket.append(f"[{ch.source_file} | {ch.page_or_row}] {ch.text[:320]}")

        excerpts_text = "\n\n".join(
            f"=== {fname} ===\n" + "\n".join(lines)
            for fname, lines in per_file.items()
            if lines
        )

        prompt_rel = "eval_gen/generate_evals.txt"
        system_prompt = load_prompt(prompt_rel, self.prompts_dir)

        collected: list[EvalCase] = []
        seen_questions: set[str] = set()

        # Generate in small 6-case batches so local 7B models produce valid JSON reliably without timeout
        batch_focuses = [
            "supported single-document factual questions",
            "paraphrased supported questions and tool-use/calculation questions",
            "multi_doc questions combining facts across two documents or sections",
            "out_of_scope and refusal questions where must_refuse is true",
            "ambiguous, incomplete_evidence, and edge_case questions",
            "additional diverse supported and refusal edge cases",
        ]
        for batch_idx in range(6):
            remaining = self.min_cases - len(collected)
            if remaining <= 0:
                break
            target_batch = min(6, max(4, remaining))
            focus = batch_focuses[batch_idx % len(batch_focuses)]
            existing_qs = "\n".join(f"- {c.question}" for c in collected[-12:])
            user_msg = (
                f"Generate EXACTLY {target_batch} distinct evaluation test cases focused on: {focus}.\n"
                f"Agent Purpose: {requirements.agent_purpose}\n"
                f"Must Answer Topics: {requirements.must_answer_topics}\n"
                f"Must Refuse Topics: {requirements.must_refuse_topics}\n"
                f"Authorized Tools: {agent.tool_permissions}\n"
                f"Valid Source Filenames: {source_names}\n\n"
                f"Already generated questions (do NOT duplicate):\n{existing_qs or 'None'}\n\n"
                f"Document Excerpts:\n{excerpts_text}"
            )
            batch = self.provider.generate_json(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                schema=_EvalBatchPayload,
            )

            valid_source_set = set(source_names)
            for case in batch.cases:
                q_norm = " ".join(case.question.lower().split())
                if not q_norm or q_norm in seen_questions:
                    continue
                seen_questions.add(q_norm)

                clean_sources = [s for s in case.expected_sources if s in valid_source_set]
                if not case.must_refuse and not clean_sources and source_names:
                    clean_sources = [source_names[0]]

                normalized_case = EvalCase(
                    id=f"eval_{len(collected) + 1:03d}",
                    question=case.question.strip(),
                    expected_behavior=(
                        ExpectedBehavior.REFUSAL if case.must_refuse else case.expected_behavior
                    ),
                    expected_facts=[] if case.must_refuse else [f.strip() for f in case.expected_facts if f.strip()],
                    expected_sources=[] if case.must_refuse else clean_sources,
                    must_refuse=case.must_refuse,
                    expected_tools=[t for t in case.expected_tools if t in agent.tool_permissions],
                    category=case.category if isinstance(case.category, EvalCategory) else EvalCategory.SUPPORTED,
                )
                collected.append(normalized_case)

        return EvalDataset(
            dataset_id=dataset_id or f"{agent.agent_id}_evals",
            docs_dir=docs_dir.as_posix(),
            source_documents=source_names,
            generation_prompt_ref=prompt_rel,
            cases=collected,
        )
