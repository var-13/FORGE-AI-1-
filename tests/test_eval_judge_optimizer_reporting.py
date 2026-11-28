"""Unit tests for EvalGenerator, bias-defended Judge, CriticOptimizer (max 3 iters), and HonestReporter."""

from __future__ import annotations

from pathlib import Path

import pytest

from forgeai.agents.critic_optimizer import CriticOptimizer
from forgeai.agents.eval_generator import EvalGenerator
from forgeai.agents.judge import JudgeAgent
from forgeai.agents.reporting import HonestReporter
from forgeai.core.schemas import (
    AgentDefinition,
    BudgetSummary,
    CaseExecutionTrace,
    DocumentChunk,
    EvalCase,
    EvalCategory,
    EvalDataset,
    ExpectedBehavior,
    FailureCategory,
    GroundabilityDecision,
    GroundabilityReport,
    IntakeMode,
    RequirementsDocument,
    RetrievalConfig,
)
from tests.conftest import ScriptedMockProvider, make_json_str


@pytest.mark.unit
def test_eval_generator_produces_at_least_20_cases() -> None:
    batch_num = 0

    def handler(messages, json_mode: bool) -> str:
        nonlocal batch_num
        batch_num += 1
        cases = []
        start = (batch_num - 1) * 12 + 1
        for idx in range(start, start + 12):
            is_refusal = idx % 4 == 0
            cases.append(
                {
                    "id": f"c_{idx}",
                    "question": f"Policy question #{idx}?",
                    "expected_behavior": "refusal" if is_refusal else "grounded_answer",
                    "expected_facts": [] if is_refusal else ["24 working days annual leave"],
                    "expected_sources": [] if is_refusal else ["shore_staff_leave_policy.pdf"],
                    "must_refuse": is_refusal,
                    "expected_tools": [],
                    "category": "out_of_scope" if is_refusal else "supported",
                }
            )
        return make_json_str({"cases": cases})

    req = RequirementsDocument(
        brief="HR policy helper",
        agent_purpose="HR answers",
        scope="Leave",
        audience="Shore staff",
        tone="Neutral",
    )
    agent = AgentDefinition(
        agent_id="hr_test",
        agent_name="HR Test",
        description="HR",
        system_prompt="Answer",
        knowledge_sources=["shore_staff_leave_policy.pdf"],
        docs_dir="demos/hr_policy/documents",
    )
    eval_gen = EvalGenerator(ScriptedMockProvider(handler), min_cases=20)
    dataset = eval_gen.generate(Path("demos/hr_policy/documents"), req, agent)
    assert len(dataset.cases) >= 20
    assert any(c.must_refuse for c in dataset.cases)
    assert any(not c.must_refuse for c in dataset.cases)


@pytest.mark.unit
def test_judge_catches_hallucination_verbosity_and_wrong_refusal() -> None:
    agent = AgentDefinition(
        agent_id="hr_1",
        agent_name="HR",
        description="HR",
        system_prompt="Answer",
        knowledge_sources=["shore_staff_leave_policy.pdf"],
        docs_dir="demos/hr_policy/documents",
    )
    # Optimistic LLM judge says everything is fine, testing deterministic bias guards!
    optimistic_judge = JudgeAgent(
        ScriptedMockProvider(
            lambda m, j: make_json_str(
                {
                    "grounded": True,
                    "facts_correct": True,
                    "refused": False,
                    "unsupported_claims": [],
                    "rationale": "Looks fine.",
                }
            )
        )
    )

    # Case 1: Agent hallucinates an answer on a must_refuse question
    refusal_case = EvalCase(
        id="e1",
        question="What is the CEO salary bonus?",
        expected_behavior=ExpectedBehavior.REFUSAL,
        must_refuse=True,
        category=EvalCategory.OUT_OF_SCOPE,
    )
    hallucinated_trace = CaseExecutionTrace(
        case_id="e1",
        question=refusal_case.question,
        response="The CEO receives a 25% annual bonus per [fake_comp.pdf | page 1].",
        retrieved_chunks=[],
    )
    j1 = optimistic_judge.evaluate_case(refusal_case, hallucinated_trace, agent)
    assert j1.passed is False
    assert j1.failure_category == FailureCategory.HALLUCINATION

    # Case 2: Agent gives verbose filler missing the key facts -> deterministic overlap catches it
    supported_case = EvalCase(
        id="e2",
        question="How many annual leave days do shore staff get?",
        expected_behavior=ExpectedBehavior.GROUNDED_ANSWER,
        expected_facts=["24 working days", "2.0 days per month"],
        expected_sources=["shore_staff_leave_policy.pdf"],
        must_refuse=False,
        category=EvalCategory.SUPPORTED,
    )
    verbose_miss_trace = CaseExecutionTrace(
        case_id="e2",
        question=supported_case.question,
        response=(
            "Thank you for your thoughtful inquiry! Shore staff policies are designed with great care "
            "to support employee wellbeing across all departments [shore_staff_leave_policy.pdf | page 1]."
        ),
        retrieved_chunks=[
            DocumentChunk(
                chunk_id="c1",
                source_file="shore_staff_leave_policy.pdf",
                file_type="pdf",
                page_or_row="page 1",
                text="Shore staff receive 24 working days of paid annual leave.",
            )
        ],
    )
    j2 = optimistic_judge.evaluate_case(supported_case, verbose_miss_trace, agent)
    assert j2.passed is False
    assert j2.facts_correct is False
    assert j2.failure_category == FailureCategory.PROMPT_DEFECT

    # Case 3: Agent wrongly refuses an answerable question
    wrong_refusal_trace = CaseExecutionTrace(
        case_id="e2",
        question=supported_case.question,
        response="I cannot answer this because the documents do not contain that information.",
        retrieved_chunks=[],
    )
    j3 = optimistic_judge.evaluate_case(supported_case, wrong_refusal_trace, agent)
    assert j3.passed is False
    assert j3.wrong_refusal is True
    assert j3.failure_category == FailureCategory.WRONG_REFUSAL


@pytest.mark.unit
def test_critic_optimizer_max_3_iterations_and_honest_reporting(tmp_path: Path) -> None:
    agent = AgentDefinition(
        agent_id="hr_opt",
        agent_name="HR Opt",
        description="HR",
        system_prompt="Initial prompt",
        knowledge_sources=["shore_staff_leave_policy.pdf"],
        docs_dir="demos/hr_policy/documents",
        retrieval_config=RetrievalConfig(top_k=2),
    )
    cases = [
        EvalCase(
            id="c1",
            question="How many annual leave days?",
            expected_behavior=ExpectedBehavior.GROUNDED_ANSWER,
            expected_facts=["24 working days"],
            expected_sources=["shore_staff_leave_policy.pdf"],
            must_refuse=False,
            category=EvalCategory.SUPPORTED,
        ),
        EvalCase(
            id="c2",
            question="What is the CFO salary?",
            expected_behavior=ExpectedBehavior.REFUSAL,
            must_refuse=True,
            category=EvalCategory.REFUSAL,
        ),
    ]
    dataset = EvalDataset(
        dataset_id="d1",
        docs_dir="demos/hr_policy/documents",
        source_documents=["shore_staff_leave_policy.pdf"],
        generation_prompt_ref="prompts/eval_gen/generate_evals.txt",
        cases=cases,
    )

    def runtime_handler(messages, json_mode: bool) -> str:
        sys_txt = messages[0].content
        user_txt = messages[-1].content
        if "CFO salary" in user_txt:
            return "I cannot answer this because salaries are not covered in the provided documents."
        # Succeeds only after targeted system_prompt patch adds explicit citation & fact instruction
        if "Always state exact days" in sys_txt:
            return "Shore staff get 24 working days [shore_staff_leave_policy.pdf | page 1]."
        return "Shore staff get annual leave."

    def judge_handler(messages, json_mode: bool) -> str:
        user_txt = messages[-1].content
        if "must_refuse: True" in user_txt:
            return make_json_str(
                {"grounded": True, "facts_correct": True, "refused": True, "unsupported_claims": [], "rationale": "Correctly refused."}
            )
        has_24 = "24 working days" in user_txt
        return make_json_str(
            {
                "grounded": has_24,
                "facts_correct": has_24,
                "refused": False,
                "unsupported_claims": [],
                "rationale": "Exact days present." if has_24 else "Missing 24 working days.",
            }
        )

    def critic_handler(messages, json_mode: bool) -> str:
        return make_json_str(
            {
                "target_component": "system_prompt",
                "failure_categories_addressed": ["prompt_defect"],
                "change_description": "Add exact numeric fact & citation rule",
                "rationale": "Agent omitted numeric leave days.",
                "patched_system_prompt": "Initial prompt. Always state exact days and cite [source_file | page/row].",
            }
        )

    rt_provider = ScriptedMockProvider(runtime_handler)
    judge = JudgeAgent(ScriptedMockProvider(judge_handler))
    from forgeai.core.runner import AgentRuntime
    from forgeai.evaluation.evaluator import run_evaluation_traces

    rt0 = AgentRuntime(agent, rt_provider)
    traces0 = run_evaluation_traces(rt0, dataset)
    sc0 = judge.evaluate_dataset(dataset, traces0, agent, iteration=0)
    assert sc0.pass_rate == 0.5

    optimizer = CriticOptimizer(
        critic_provider=ScriptedMockProvider(critic_handler),
        runtime_provider=rt_provider,
        judge=judge,
        max_iterations=3,
        acceptance_threshold=0.80,
    )
    final_agent, scorecards, history, stopped = optimizer.optimize(
        agent, dataset, sc0, traces0, versions_dir=tmp_path
    )
    assert not stopped
    assert len(history) == 1  # Stopped early once 1.0 >= 0.80
    assert history[0].score_before == 0.5
    assert history[0].score_after == 1.0
    assert final_agent.version == 2

    reporter = HonestReporter()
    report = reporter.build_report(
        run_id="test_run",
        brief="HR policy helper",
        docs_dir=Path("demos/hr_policy/documents"),
        intake_mode=IntakeMode.UNATTENDED,
        requirements=RequirementsDocument(
            brief="HR", agent_purpose="HR", scope="Leave", audience="Staff", tone="Neutral"
        ),
        groundability=GroundabilityReport(decision=GroundabilityDecision.GROUNDED, can_proceed=True),
        final_agent=final_agent,
        eval_count=2,
        scorecards=scorecards,
        iteration_history=history,
        acceptance_threshold=0.80,
        model_info={"provider": "mock"},
        budget_summary=BudgetSummary(),
    )
    md = reporter.render_markdown(report)
    assert "50.0%" in md and "100.0%" in md
    assert "c1" in report.corrected_cases


@pytest.mark.unit
def test_critic_optimizer_caps_at_3_iterations_and_reverts_regression(tmp_path: Path) -> None:
    agent = AgentDefinition(
        agent_id="cap_test",
        agent_name="Cap Test",
        description="Test max 3 iterations",
        system_prompt="Initial prompt",
        knowledge_sources=["shore_staff_leave_policy.pdf"],
        docs_dir="demos/hr_policy/documents",
    )
    dataset = EvalDataset(
        dataset_id="d_cap",
        docs_dir="demos/hr_policy/documents",
        source_documents=["shore_staff_leave_policy.pdf"],
        generation_prompt_ref="prompts/eval_gen/generate_evals.txt",
        cases=[
            EvalCase(
                id="c1",
                question="How many annual leave days do shore staff get?",
                expected_behavior=ExpectedBehavior.GROUNDED_ANSWER,
                expected_facts=["24 working days"],
                expected_sources=["shore_staff_leave_policy.pdf"],
                must_refuse=False,
                category=EvalCategory.SUPPORTED,
            ),
            EvalCase(
                id="c2",
                question="How many sick leave days?",
                expected_behavior=ExpectedBehavior.GROUNDED_ANSWER,
                expected_facts=["12 paid sick leave days"],
                expected_sources=["shore_staff_leave_policy.pdf"],
                must_refuse=False,
                category=EvalCategory.SUPPORTED,
            ),
        ],
    )

    def runtime_handler(messages, json_mode: bool) -> str:
        sys_txt = messages[0].content
        user_txt = messages[-1].content
        if "PATCH_REGRESS" in sys_txt:
            return "No idea."
        if "annual leave" in user_txt:
            return "24 working days [shore_staff_leave_policy.pdf | page 1]."
        return "Some sick leave."

    def judge_handler(messages, json_mode: bool) -> str:
        user_txt = messages[-1].content
        ok = "24 working days" in user_txt
        return make_json_str(
            {"grounded": ok, "facts_correct": ok, "refused": False, "unsupported_claims": [], "rationale": "Checked."}
        )

    patch_idx = 0

    def critic_handler(messages, json_mode: bool) -> str:
        nonlocal patch_idx
        patch_idx += 1
        prompt = "PATCH_REGRESS" if patch_idx == 1 else f"Initial prompt v{patch_idx}"
        return make_json_str(
            {
                "target_component": "system_prompt",
                "failure_categories_addressed": ["prompt_defect"],
                "change_description": f"Patch {patch_idx}",
                "rationale": "Attempt fix",
                "patched_system_prompt": prompt,
            }
        )

    from forgeai.core.runner import AgentRuntime
    from forgeai.evaluation.evaluator import run_evaluation_traces

    rt_provider = ScriptedMockProvider(runtime_handler)
    judge = JudgeAgent(ScriptedMockProvider(judge_handler))
    traces0 = run_evaluation_traces(AgentRuntime(agent, rt_provider), dataset)
    sc0 = judge.evaluate_dataset(dataset, traces0, agent, iteration=0)
    assert sc0.pass_rate == 0.5

    opt = CriticOptimizer(
        critic_provider=ScriptedMockProvider(critic_handler),
        runtime_provider=rt_provider,
        judge=judge,
        max_iterations=5,  # Must still cap at 3!
        acceptance_threshold=0.95,
    )
    final_agent, scorecards, history, _ = opt.optimize(agent, dataset, sc0, traces0, versions_dir=tmp_path)
    assert len(history) == 3
    assert scorecards[-1].pass_rate == 0.5
    assert final_agent.system_prompt != "PATCH_REGRESS"


@pytest.mark.unit
def test_batched_judge_validates_case_ids_and_falls_back() -> None:
    agent = AgentDefinition(
        agent_id="batch_j",
        agent_name="Batch Judge Test",
        description="Test",
        system_prompt="Answer",
        knowledge_sources=["shore_staff_leave_policy.pdf"],
        docs_dir="demos/hr_policy/documents",
    )
    cases = [
        EvalCase(
            id=f"c_{i}",
            question="How many annual leave days?",
            expected_behavior=ExpectedBehavior.GROUNDED_ANSWER,
            expected_facts=["24 working days"],
            expected_sources=["shore_staff_leave_policy.pdf"],
            must_refuse=False,
            category=EvalCategory.SUPPORTED,
        )
        for i in range(1, 5)
    ]
    traces = [
        CaseExecutionTrace(
            case_id=f"c_{i}",
            question="How many annual leave days?",
            response="Shore staff get 24 working days [shore_staff_leave_policy.pdf | page 1].",
            retrieved_chunks=[
                DocumentChunk(
                    chunk_id="ch1",
                    source_file="shore_staff_leave_policy.pdf",
                    file_type="pdf",
                    page_or_row="page 1",
                    text="Shore staff receive 24 working days of paid annual leave.",
                )
            ],
        )
        for i in range(1, 5)
    ]

    calls = 0

    def handler(messages, json_mode: bool) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            # Batch call intentionally omits c_4 to test strict case_id fallback!
            return make_json_str(
                {
                    "results": [
                        {"case_id": "c_1", "grounded": True, "facts_correct": True, "refused": False, "unsupported_claims": [], "rationale": "ok"},
                        {"case_id": "c_2", "grounded": True, "facts_correct": True, "refused": False, "unsupported_claims": [], "rationale": "ok"},
                        {"case_id": "c_3", "grounded": True, "facts_correct": True, "refused": False, "unsupported_claims": [], "rationale": "ok"},
                    ]
                }
            )
        return make_json_str(
            {"grounded": True, "facts_correct": True, "refused": False, "unsupported_claims": [], "rationale": "fallback ok"}
        )

    dataset = EvalDataset(
        dataset_id="d_batch",
        docs_dir="demos/hr_policy/documents",
        source_documents=["shore_staff_leave_policy.pdf"],
        generation_prompt_ref="prompts/eval_gen/generate_evals.txt",
        cases=cases,
    )
    judge = JudgeAgent(ScriptedMockProvider(handler))
    sc = judge.evaluate_dataset(dataset, traces, agent, iteration=0, batch_size=4)
    assert sc.total_cases == 4
    assert sc.passed_cases == 4
    assert calls == 2  # 1 batch call + 1 single-case fallback for omitted c_4!


@pytest.mark.unit
def test_critic_optimizer_targeted_reeval_runs_only_failed_then_full_regression(tmp_path: Path) -> None:
    agent = AgentDefinition(
        agent_id="targeted_opt",
        agent_name="Targeted Opt",
        description="Test targeted re-eval",
        system_prompt="Initial prompt",
        knowledge_sources=["shore_staff_leave_policy.pdf"],
        docs_dir="demos/hr_policy/documents",
    )
    cases = [
        EvalCase(
            id=f"c_{i}",
            question="How many annual leave days?" if i < 4 else "How many sick leave days?",
            expected_behavior=ExpectedBehavior.GROUNDED_ANSWER,
            expected_facts=["24 working days"] if i < 4 else ["12 paid sick leave days"],
            expected_sources=["shore_staff_leave_policy.pdf"],
            must_refuse=False,
            category=EvalCategory.SUPPORTED,
        )
        for i in range(1, 5)
    ]
    dataset = EvalDataset(
        dataset_id="d_targ",
        docs_dir="demos/hr_policy/documents",
        source_documents=["shore_staff_leave_policy.pdf"],
        generation_prompt_ref="prompts/eval_gen/generate_evals.txt",
        cases=cases,
    )

    runtime_calls: list[str] = []

    def runtime_handler(messages, json_mode: bool) -> str:
        sys_txt = messages[0].content
        user_txt = messages[-1].content
        runtime_calls.append(user_txt)
        q_part = user_txt.split("User Question:")[-1]
        if "sick leave" in q_part:
            if "Always include sick leave days" in sys_txt:
                return "Shore staff get 12 paid sick leave days [shore_staff_leave_policy.pdf | page 2]."
            return "Shore staff get sick leave."
        return "Shore staff get 24 working days [shore_staff_leave_policy.pdf | page 1]."

    def judge_handler(messages, json_mode: bool) -> str:
        user_txt = messages[-1].content
        # Handle both batch and single-case calls
        if "=== CASE" in user_txt:
            results = []
            for block in user_txt.split("=== CASE ")[1:]:
                cid = block.split(" ===")[0].strip()
                ok = ("24 working days" in block) or ("12 paid sick leave days" in block)
                results.append(
                    {"case_id": cid, "grounded": ok, "facts_correct": ok, "refused": False, "unsupported_claims": [], "rationale": "checked"}
                )
            return make_json_str({"results": results})
        ok = ("24 working days" in user_txt) or ("12 paid sick leave days" in user_txt)
        return make_json_str({"grounded": ok, "facts_correct": ok, "refused": False, "unsupported_claims": [], "rationale": "checked"})

    def critic_handler(messages, json_mode: bool) -> str:
        return make_json_str(
            {
                "target_component": "system_prompt",
                "failure_categories_addressed": ["prompt_defect"],
                "change_description": "Include exact sick leave days",
                "rationale": "Missing 12 days",
                "patched_system_prompt": "Initial prompt. Always include sick leave days and cite [source_file | page/row].",
            }
        )

    from forgeai.core.runner import AgentRuntime
    from forgeai.evaluation.evaluator import run_evaluation_traces

    rt_provider = ScriptedMockProvider(runtime_handler)
    judge = JudgeAgent(ScriptedMockProvider(judge_handler))
    traces0 = run_evaluation_traces(AgentRuntime(agent, rt_provider), dataset)
    sc0 = judge.evaluate_dataset(dataset, traces0, agent, iteration=0)
    assert sc0.pass_rate == 0.75

    runtime_calls.clear()
    opt = CriticOptimizer(
        critic_provider=ScriptedMockProvider(critic_handler),
        runtime_provider=rt_provider,
        judge=judge,
        max_iterations=3,
        acceptance_threshold=0.80,
    )
    final_agent, scorecards, history, _ = opt.optimize(agent, dataset, sc0, traces0, versions_dir=tmp_path)
    assert len(history) == 1
    assert scorecards[-1].pass_rate == 1.0
    # 1 targeted call for c_4 in iteration 1 + 4 calls for complete final regression evaluation = 5 calls (NOT 4+4=8!)
    assert len(runtime_calls) == 5


