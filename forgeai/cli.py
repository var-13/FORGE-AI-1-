"""ForgeAI command-line interface."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from forgeai.agents.eval_generator import EvalGenerator
from forgeai.agents.judge import JudgeAgent
from forgeai.config import load_config
from forgeai.core.exceptions import (
    AgentValidationError,
    DocumentIngestionError,
    ForgeAIError,
    ModelUnavailableError,
    UngroundableBriefError,
)
from forgeai.core.orchestrator import PipelineOrchestrator
from forgeai.core.registry import AgentRegistry, ToolRegistry
from forgeai.core.runner import AgentRuntime, run_chat_cli
from forgeai.core.schemas import EvalDataset, IntakeMode, RequirementsDocument
from forgeai.evaluation.evaluator import run_evaluation_traces
from forgeai.providers.factory import create_provider, ensure_provider_ready

app = typer.Typer(
    name="forgeai",
    help="ForgeAI - The Agent That Builds Agents: Autonomous agent synthesis, evaluation, and optimization.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def doctor(
    config: Path | None = typer.Option(None, "--config", help="Optional path to YAML config file."),
) -> None:
    """Check environment, dependencies, prompt templates, and LLM provider readiness."""
    cfg = load_config(config)
    gen_provider = create_provider(cfg, role="generator")
    judge_provider = create_provider(cfg, role="judge")

    gen_health = gen_provider.check_health()
    judge_health = judge_provider.check_health()

    table = Table(title="ForgeAI Environment & Model Doctor")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Details")

    gen_ok = gen_health.available and gen_health.model_found
    judge_ok = judge_health.available and judge_health.model_found

    table.add_row(
        f"Generator ({gen_health.provider})",
        "[green]READY[/green]" if gen_ok else "[red]UNAVAILABLE[/red]",
        f"{gen_health.message}\nEndpoint: {gen_health.endpoint} | Model: {gen_health.model}"
        + (f"\nHint: {gen_health.setup_hint}" if gen_health.setup_hint else ""),
    )
    table.add_row(
        f"Judge ({judge_health.provider})",
        "[green]READY[/green]" if judge_ok else "[red]UNAVAILABLE[/red]",
        f"{judge_health.message}\nEndpoint: {judge_health.endpoint} | Model: {judge_health.model}"
        + (f"\nHint: {judge_health.setup_hint}" if judge_health.setup_hint else ""),
    )

    prompts_ok = cfg.paths.prompts_dir.exists()
    table.add_row(
        "Committed Prompts",
        "[green]OK[/green]" if prompts_ok else "[red]MISSING[/red]",
        str(cfg.paths.prompts_dir.resolve()),
    )

    tools = [s.name for s in ToolRegistry().list_specs()]
    table.add_row("Tool Registry", "[green]OK[/green]", ", ".join(tools))
    console.print(table)

    if not (gen_ok and judge_ok and prompts_ok):
        raise typer.Exit(code=1)


@app.command()
def run(
    brief: Path = typer.Option(..., "--brief", exists=True, file_okay=True, dir_okay=False, help="Path to brief text file."),
    docs: Path = typer.Option(..., "--docs", exists=True, file_okay=False, dir_okay=True, help="Path to source documents folder."),
    interactive: bool = typer.Option(False, "--interactive", help="Ask up to 5 clarifying questions via CLI."),
    unattended: bool = typer.Option(False, "--unattended", help="Run non-interactively and infer documented defaults."),
    run_id: str | None = typer.Option(None, "--run-id", help="Optional custom identifier for output artifacts."),
    config: Path | None = typer.Option(None, "--config", help="Optional path to YAML config file."),
) -> None:
    """Run the full ForgeAI factory pipeline from brief + documents to tested agent and honest report."""
    if interactive and unattended:
        console.print("[red]Error: Specify either --interactive or --unattended, not both.[/red]")
        raise typer.Exit(code=2)

    mode = IntakeMode.INTERACTIVE if interactive else IntakeMode.UNATTENDED
    cfg = load_config(config)

    try:
        orchestrator = PipelineOrchestrator(cfg)
        with console.status("[bold cyan]Running ForgeAI pipeline...[/bold cyan]") if mode == IntakeMode.UNATTENDED else _noop_ctx():
            report, artifacts = orchestrator.run(
                brief_path=brief,
                docs_dir=docs,
                mode=mode,
                run_id=run_id,
            )
    except ModelUnavailableError as exc:
        console.print(Panel(f"[red]{exc}[/red]", title="Model Unavailable"))
        raise typer.Exit(code=2)
    except UngroundableBriefError as exc:
        console.print(Panel(f"[yellow]{exc}[/yellow]", title="Groundability Guard Halted Run"))
        raise typer.Exit(code=3)
    except (DocumentIngestionError, ForgeAIError) as exc:
        console.print(f"[red]ForgeAI Error: {exc}[/red]")
        raise typer.Exit(code=1)

    status = "[green]PASS[/green]" if report.passed_acceptance else "[yellow]BELOW THRESHOLD[/yellow]"
    console.print(
        Panel.fit(
            f"Run ID: [bold]{report.run_id}[/bold]\n"
            f"Agent: [cyan]{report.agent_definition.agent_name}[/cyan] (v{report.agent_definition.version})\n"
            f"Tools Attached: {report.agent_definition.tool_permissions or ['none']}\n"
            f"Eval Cases: {report.eval_count} | Final Pass Rate: {report.final_scorecard.pass_rate * 100:.1f}% ({status})\n"
            f"Agent File: {artifacts['agent']}\n"
            f"Report File: {artifacts['report_md']}",
            title="ForgeAI Build Complete",
        )
    )


@app.command()
def evaluate(
    agent: Path = typer.Option(..., "--agent", exists=True, help="Path to generated agent JSON file."),
    dataset: Path | None = typer.Option(None, "--dataset", help="Optional path to EvalDataset JSON."),
    config: Path | None = typer.Option(None, "--config", help="Optional path to YAML config file."),
) -> None:
    """Evaluate an existing generated AgentDefinition JSON against an EvalDataset."""
    cfg = load_config(config)
    tool_registry = ToolRegistry()
    agent_registry = AgentRegistry(tool_registry)

    try:
        definition = agent_registry.load_from_file(agent)
        gen_provider = create_provider(cfg, role="generator")
        judge_provider = create_provider(cfg, role="judge")
        ensure_provider_ready(gen_provider)
        ensure_provider_ready(judge_provider)

        if dataset is not None:
            eval_data = EvalDataset.model_validate(json.loads(dataset.read_text(encoding="utf-8")))
        else:
            eval_gen = EvalGenerator(gen_provider, prompts_dir=cfg.paths.prompts_dir, min_cases=cfg.pipeline.min_eval_cases)
            dummy_req = RequirementsDocument(
                brief=definition.description,
                agent_purpose=definition.description,
                scope=definition.description,
                audience="End users",
                tone="Professional",
                must_refuse_topics=definition.refusal_policy,
            )
            eval_data = eval_gen.generate(Path(definition.docs_dir), dummy_req, definition)

        runtime = AgentRuntime(definition=definition, provider=gen_provider, tool_registry=tool_registry)
        traces = run_evaluation_traces(runtime, eval_data)
        judge = JudgeAgent(provider=judge_provider, prompts_dir=cfg.paths.prompts_dir)
        scorecard = judge.evaluate_dataset(eval_data, traces, definition, iteration=0)
    except (AgentValidationError, ModelUnavailableError, ForgeAIError) as exc:
        console.print(f"[red]Evaluation failed: {exc}[/red]")
        raise typer.Exit(code=2)

    console.print(
        Panel.fit(
            f"Agent: {definition.agent_name} (v{definition.version})\n"
            f"Pass Rate: {scorecard.pass_rate * 100:.1f}% ({scorecard.passed_cases}/{scorecard.total_cases})\n"
            f"Groundedness: {scorecard.groundedness_rate * 100:.1f}% | "
            f"Factual Acc: {scorecard.factual_accuracy * 100:.1f}% | "
            f"Refusal Acc: {scorecard.refusal_accuracy * 100:.1f}%\n"
            f"Failures: {scorecard.failure_counts}",
            title="Evaluation Scorecard",
        )
    )


@app.command()
def chat(
    agent: Path = typer.Option(..., "--agent", exists=True, help="Path to generated agent JSON file."),
    docs: Path | None = typer.Option(None, "--docs", help="Optional override path to documents folder."),
    config: Path | None = typer.Option(None, "--config", help="Optional path to YAML config file."),
) -> None:
    """Launch the generic interactive CLI chat runner for any generated agent definition."""
    cfg = load_config(config)
    tool_registry = ToolRegistry()
    agent_registry = AgentRegistry(tool_registry)

    try:
        definition = agent_registry.load_from_file(agent)
        provider = create_provider(cfg, role="generator")
        ensure_provider_ready(provider)
        runtime = AgentRuntime(
            definition=definition,
            provider=provider,
            tool_registry=tool_registry,
            docs_dir_override=docs,
        )
    except (AgentValidationError, ModelUnavailableError, DocumentIngestionError, ForgeAIError) as exc:
        console.print(f"[red]Cannot start chat runner: {exc}[/red]")
        raise typer.Exit(code=2)

    run_chat_cli(runtime, console=console)


@app.command()
def report(
    latest: bool = typer.Option(False, "--latest", help="Display the most recently generated Markdown report."),
    run_id: str | None = typer.Option(None, "--run-id", help="Display report for a specific run ID."),
    config: Path | None = typer.Option(None, "--config", help="Optional path to YAML config file."),
) -> None:
    """View a generated ForgeAI quality report."""
    cfg = load_config(config)
    reports_dir = cfg.paths.reports_dir
    if not reports_dir.exists():
        console.print("[yellow]No reports directory found yet.[/yellow]")
        raise typer.Exit(code=1)

    target: Path | None = None
    if run_id:
        candidate = reports_dir / f"{run_id}_report.md"
        if candidate.exists():
            target = candidate
    elif latest:
        candidates = sorted(reports_dir.glob("*_report.md"), key=lambda p: p.stat().st_mtime, reverse=True)
        if candidates:
            target = candidates[0]
    else:
        console.print("[red]Specify --latest or --run-id <id>.[/red]")
        raise typer.Exit(code=2)

    if target is None:
        console.print("[yellow]Matching report not found.[/yellow]")
        raise typer.Exit(code=1)

    console.print(target.read_text(encoding="utf-8"))


class _noop_ctx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: object) -> None:
        return None
