"""Intake Interviewer agent supporting interactive (<=5 Qs) and unattended modes."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from forgeai.core.prompt_loader import load_prompt
from forgeai.core.registry import ToolRegistry
from forgeai.core.schemas import ClarifyingQA, IntakeMode, RequirementsDocument
from forgeai.ingestion.cache import get_cached_documents
from forgeai.ingestion.loader import ExtractedSegment
from forgeai.providers.base import LLMProvider


class _ClarifyingQuestionsPayload(BaseModel):
    questions: list[str] = Field(default_factory=list)


class _RequirementsPayload(BaseModel):
    agent_purpose: str
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    requested_tools: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    unresolved_ambiguities: list[str] = Field(default_factory=list)


def summarize_documents(source_names: list[str], segments: list[ExtractedSegment], max_chars: int = 3500) -> str:
    """Create a compact, truthful summary of available documents for prompt context."""
    lines = [f"Available files ({len(source_names)}): {', '.join(source_names)}"]
    per_file: dict[str, list[ExtractedSegment]] = {}
    for seg in segments:
        per_file.setdefault(seg.source_file, []).append(seg)

    budget = max_chars
    for fname in source_names:
        segs = per_file.get(fname, [])
        sample = " | ".join(s.text[:220] for s in segs[:3])
        entry = f"\n- {fname} ({len(segs)} segments): {sample[:500]}"
        if len(entry) > budget:
            break
        lines.append(entry)
        budget -= len(entry)
    return "\n".join(lines)


class IntakeInterviewer:
    """Interviews the requester (or infers assumptions unattended) and produces RequirementsDocument."""

    def __init__(
        self,
        provider: LLMProvider,
        tool_registry: ToolRegistry | None = None,
        prompts_dir: Path = Path("prompts"),
        max_questions: int = 5,
    ) -> None:
        self.provider = provider
        self.tool_registry = tool_registry or ToolRegistry()
        self.prompts_dir = prompts_dir
        self.max_questions = min(5, max(1, max_questions))

    def prepare_questions(
        self,
        brief: str,
        docs_dir: Path,
    ) -> tuple[list[str], list[str], str]:
        """Inspect documents and generate <=5 clarifying questions for interactive intake."""
        brief_clean = brief.strip()
        if not brief_clean:
            raise ValueError("Brief must not be empty.")

        source_names, segments = get_cached_documents(docs_dir)
        doc_summary = summarize_documents(source_names, segments)
        tools_desc = "\n".join(
            f"- {spec.name}: {spec.description} ({spec.when_to_use})"
            for spec in self.tool_registry.list_specs()
        )
        questions = self._generate_questions(brief_clean, doc_summary, tools_desc)
        return questions, source_names, doc_summary

    def compile_requirements(
        self,
        brief: str,
        docs_dir: Path,
        clarifying_qa: list[ClarifyingQA] | None = None,
        mode: IntakeMode = IntakeMode.UNATTENDED,
    ) -> RequirementsDocument:
        """Compile validated RequirementsDocument from brief, docs, and optional Q&A."""
        brief_clean = brief.strip()
        if not brief_clean:
            raise ValueError("Brief must not be empty.")

        source_names, segments = get_cached_documents(docs_dir)
        doc_summary = summarize_documents(source_names, segments)
        tools_desc = "\n".join(
            f"- {spec.name}: {spec.description} ({spec.when_to_use})"
            for spec in self.tool_registry.list_specs()
        )

        qa_items = (clarifying_qa or [])[: self.max_questions]
        extract_prompt = load_prompt("intake/extract_requirements.txt", self.prompts_dir)
        qa_text = (
            "\n".join(f"Q: {item.question}\nA: {item.answer}" for item in qa_items)
            if qa_items
            else f"Mode: {mode.value}. No interactive Q&A conducted; infer safe defaults and record assumptions."
        )
        user_msg = (
            f"Brief:\n{brief_clean}\n\n"
            f"Document Inventory:\n{doc_summary}\n\n"
            f"Available Tools:\n{tools_desc}\n\n"
            f"Clarifying Dialogue:\n{qa_text}"
        )

        payload = self.provider.generate_json(
            [
                {"role": "system", "content": extract_prompt},
                {"role": "user", "content": user_msg},
            ],
            schema=_RequirementsPayload,
        )

        valid_tools = self.tool_registry.valid_tool_names()
        filtered_tools = [t for t in payload.requested_tools if t in valid_tools]

        assumptions = list(payload.assumptions)
        if mode == IntakeMode.UNATTENDED and not assumptions:
            assumptions.append("Unattended mode: conservative defaults inferred for tone, audience, and refusal boundaries.")

        return RequirementsDocument(
            brief=brief_clean,
            agent_purpose=payload.agent_purpose,
            scope=payload.scope,
            audience=payload.audience,
            tone=payload.tone,
            must_answer_topics=payload.must_answer_topics,
            must_refuse_topics=payload.must_refuse_topics,
            requested_tools=filtered_tools,
            clarifying_qa=qa_items,
            assumptions=assumptions,
            unresolved_ambiguities=payload.unresolved_ambiguities,
            intake_mode=mode,
            source_files_inspected=source_names,
        )

    def run(
        self,
        brief: str,
        docs_dir: Path,
        mode: IntakeMode = IntakeMode.UNATTENDED,
        ask_fn: Callable[[str], str] | None = None,
    ) -> RequirementsDocument:
        clarifying_qa: list[ClarifyingQA] = []
        if mode == IntakeMode.INTERACTIVE:
            questions, _, _ = self.prepare_questions(brief=brief, docs_dir=docs_dir)
            prompt_reader = ask_fn or input
            for idx, q in enumerate(questions[: self.max_questions], start=1):
                ans = prompt_reader(f"[ForgeAI Intake Q{idx}/{len(questions)}] {q}\n> ").strip()
                clarifying_qa.append(
                    ClarifyingQA(
                        question=q,
                        answer=ans if ans else "No preference provided (use safe conservative default).",
                        inferred=not bool(ans),
                        assumption_note=None if ans else "Requester left answer blank; conservative default applied.",
                    )
                )

        return self.compile_requirements(
            brief=brief,
            docs_dir=docs_dir,
            clarifying_qa=clarifying_qa,
            mode=mode,
        )

    def _generate_questions(self, brief: str, doc_summary: str, tools_desc: str) -> list[str]:
        prompt = load_prompt("intake/questions.txt", self.prompts_dir)
        user_msg = (
            f"Brief:\n{brief}\n\n"
            f"Document Summary:\n{doc_summary}\n\n"
            f"Available Tools:\n{tools_desc}"
        )
        payload = self.provider.generate_json(
            [
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_msg},
            ],
            schema=_ClarifyingQuestionsPayload,
        )
        return [q.strip() for q in payload.questions if q.strip()][: self.max_questions]
