"""Real headless Chromium browser E2E tests using Playwright."""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from playwright.sync_api import sync_playwright

from forgeai.config import ForgeAIConfig, PathsConfig, PipelineConfig
from forgeai.web.app import create_app
from forgeai.web.db import WebDatabase
from forgeai.web.service import ForgeWebService
from tests.conftest import ScriptedMockProvider
from tests.test_pipeline_and_cli import _build_e2e_mock_provider


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.integration
def test_playwright_full_browser_workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = ForgeAIConfig(
        pipeline=PipelineConfig(max_optimization_iterations=3, acceptance_threshold=0.80, min_eval_cases=20),
        paths=PathsConfig(
            generated_dir=tmp_path / "generated",
            evaluations_dir=tmp_path / "evaluations",
            reports_dir=tmp_path / "reports",
            logs_dir=tmp_path / "logs",
            prompts_dir=Path("prompts"),
        ),
    )
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"paths:\n"
        f"  generated_dir: {cfg.paths.generated_dir.as_posix()}\n"
        f"  evaluations_dir: {cfg.paths.evaluations_dir.as_posix()}\n"
        f"  reports_dir: {cfg.paths.reports_dir.as_posix()}\n"
        f"  logs_dir: {cfg.paths.logs_dir.as_posix()}\n"
        f"  prompts_dir: prompts\n",
        encoding="utf-8",
    )

    def q_handler(messages, json_mode: bool) -> str:
        if "AT MOST 5 clarifying questions" in messages[0].content:
            return json.dumps({"questions": ["Who is the target audience?", "Should HR payroll be refused?"]})
        return _build_e2e_mock_provider("unseen")._handler(messages, json_mode)

    mock_provider = ScriptedMockProvider(q_handler)
    monkeypatch.setattr("forgeai.web.service.create_provider", lambda c, role="generator": mock_provider)
    monkeypatch.setattr("forgeai.core.orchestrator.create_provider", lambda c, role="generator", tracker=None: mock_provider)
    monkeypatch.setattr("forgeai.web.service.ensure_provider_ready", lambda p: None)

    db = WebDatabase(db_path=tmp_path / "web.db")
    svc = ForgeWebService(db=db, uploads_root=tmp_path / "uploads", config_path=cfg_path)
    app = create_app(service=svc)

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    doc_file = tmp_path / "safety_manual.txt"
    doc_file.write_text(
        "Fire drills occur every 14 days at 10:00 UTC. Lifeboat muster station is Deck B.",
        encoding="utf-8",
    )

    try:
        # Wait briefly for uvicorn socket
        for _ in range(30):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.1)

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1366, "height": 900})
            page_errors: list[str] = []
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            # 1. Check all primary navigation pages & theme toggle
            for route in ["/", "/create", "/agents", "/evaluations", "/demos", "/reports", "/settings"]:
                page.goto(f"{base_url}{route}", wait_until="domcontentloaded")
                assert "Build. Evaluate. Optimize. Deploy." in page.title()
                assert "ForgeAI" in page.content()

            page.goto(f"{base_url}/", wait_until="domcontentloaded")
            page.click("#theme-toggle-btn")
            assert page.locator("html").get_attribute("data-theme") == "light"
            page.click("#theme-toggle-btn")
            assert page.locator("html").get_attribute("data-theme") == "dark"

            # 2. Create Agent Step 1: Upload document
            page.goto(f"{base_url}/create", wait_until="domcontentloaded")
            page.fill("#project-name", "Playwright Safety Agent")
            page.set_input_files("#file-input", str(doc_file))
            page.wait_for_selector("text=safety_manual.txt")
            page.click("text=Continue to Step 2")

            # 3. Step 2: Define agent
            page.fill("#agent-brief", "Build a safety manual assistant for vessel engineers.")
            page.click("#btn-start-intake")

            # 4. Step 3: Interactive Intake Interviewer (verify answer preservation on Back)
            page.wait_for_selector("#step-3", state="visible")
            page.fill("#intake-answer-input", "Vessel engineers")
            page.click("#intake-next-btn")
            page.wait_for_selector("text=Question 2 of 2")
            page.click("#intake-prev-btn")
            assert page.input_value("#intake-answer-input") == "Vessel engineers"
            page.click("#intake-next-btn")
            page.click("#intake-skip-btn")

            # 5. Step 4: Groundability Guard review
            page.wait_for_selector("#step-4", state="visible")
            badge_text = page.inner_text("#guard-decision-badge")
            assert "GROUNDED" in badge_text
            page.click("#guard-continue-btn")

            # 6. Step 5: Human Approval checkpoint
            page.wait_for_selector("#step-5", state="visible")
            page.fill("#req-tone", "Authoritative and concise")
            page.click("#approve-btn")

            # 7. Step 6: Start generation & monitor SSE job page
            page.wait_for_selector("#step-6", state="visible")
            page.click("#generate-btn")
            page.wait_for_url("**/jobs/**")
            page.wait_for_selector("#job-complete-actions", state="visible", timeout=15000)
            assert page.inner_text("#job-status-badge").strip() == "COMPLETED"

            # 8. Open Generated Agent Chat -> test citations, evidence, and refusal
            page.click("#btn-open-chat")
            page.wait_for_url("**/chat/**")
            page.fill("#chat-input", "How often do fire drills occur?")
            page.click("#chat-send-btn")
            page.wait_for_selector("text=safety_manual.txt", timeout=10000)
            page.wait_for_selector("text=Retrieved Evidence", timeout=10000)

            page.fill("#chat-input", "Out of scope question 99?")
            page.click("#chat-send-btn")
            page.wait_for_selector("text=Refusal Policy Enforced", timeout=10000)

            # 9. Evaluation Center inspection
            page.click("text=Evaluation")
            page.wait_for_url("**/evaluations**")
            page.wait_for_selector("#iteration-chart svg")
            assert page.locator(".case-row").count() >= 20

            # 10. Reports download check
            page.goto(f"{base_url}/reports", wait_until="domcontentloaded")
            with page.expect_download() as dl_info:
                page.click("text=Final Report (PDF)")
            download = dl_info.value
            assert download.suggested_filename.endswith("_report.pdf")

            # 11. Demonstrations page check
            page.goto(f"{base_url}/demos", wait_until="domcontentloaded")
            assert "HR Policy Assistant" in page.content()
            assert "Ship-Spares Procurement Assistant" in page.content()

            assert not page_errors, f"Browser JS errors: {page_errors}"
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=3)
