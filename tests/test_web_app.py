"""Automated API and end-to-end web workflow tests for ForgeAI FastAPI app."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from forgeai.config import ForgeAIConfig, PathsConfig, PipelineConfig
from forgeai.web.app import create_app
from forgeai.web.db import WebDatabase
from forgeai.web.service import ForgeWebService
from tests.test_pipeline_and_cli import _build_e2e_mock_provider


def _make_test_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, domain: str = "unseen") -> tuple[TestClient, ForgeWebService]:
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

    mock_provider = _build_e2e_mock_provider(domain)
    monkeypatch.setattr("forgeai.web.service.create_provider", lambda c, role="generator": mock_provider)
    monkeypatch.setattr("forgeai.core.orchestrator.create_provider", lambda c, role="generator", tracker=None: mock_provider)
    monkeypatch.setattr("forgeai.web.service.ensure_provider_ready", lambda p: None)

    db = WebDatabase(db_path=tmp_path / "web.db")
    svc = ForgeWebService(db=db, uploads_root=tmp_path / "uploads", config_path=cfg_path)
    app = create_app(service=svc)
    return TestClient(app), svc


@pytest.mark.integration
def test_all_primary_web_pages_render(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _make_test_client(tmp_path, monkeypatch)
    for route in ["/", "/create", "/agents", "/evaluations", "/demos", "/reports", "/settings", "/chat"]:
        resp = client.get(route)
        assert resp.status_code == 200, f"Route {route} failed with {resp.status_code}"
        assert "ForgeAI" in resp.text


@pytest.mark.unit
def test_web_upload_security_and_api_key_masking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _make_test_client(tmp_path, monkeypatch)

    # Create project
    proj = client.post("/api/projects", json={"name": "Security Test"}).json()
    pid = proj["id"]

    # Reject dangerous file extension
    bad_ext = client.post(
        f"/api/projects/{pid}/files",
        files=[("files", ("payload.py", b"import os", "text/plain"))],
    )
    assert bad_ext.status_code == 400

    # Reject empty file
    empty_file = client.post(
        f"/api/projects/{pid}/files",
        files=[("files", ("empty.txt", b"", "text/plain"))],
    )
    assert empty_file.status_code == 400

    # Save valid file then verify traversal filename gets sanitized safely
    ok = client.post(
        f"/api/projects/{pid}/files",
        files=[("files", ("../../manual.txt", b"Fire drill every 14 days.", "text/plain"))],
    )
    assert ok.status_code == 200
    assert ok.json()["files"][0]["name"] == "manual.txt"

    # Settings must never leak raw API key
    save_res = client.post(
        "/api/settings",
        json={"provider": "openai_compatible", "openai_api_key": "sk-secret-token-1234567890", "max_optimization_iterations": 5},
    )
    assert save_res.status_code == 200
    body = save_res.json()
    assert body["has_api_key"] is True
    assert "sk-secret-token-1234567890" not in json.dumps(body)
    assert body["max_optimization_iterations"] == 3  # Capped at 3


@pytest.mark.integration
def test_full_interactive_web_workflow_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, svc = _make_test_client(tmp_path, monkeypatch, domain="unseen")

    # 1. Create project & upload document
    proj = client.post("/api/projects", json={"name": "Safety Manual Bot"}).json()
    pid = proj["id"]
    up = client.post(
        f"/api/projects/{pid}/files",
        files=[("files", ("safety_manual.txt", b"Fire drills occur every 14 days at 10:00 UTC. Muster station is Deck B.", "text/plain"))],
    )
    assert up.status_code == 200

    # 2. Intake questions
    def q_handler(messages, json_mode: bool) -> str:
        if "AT MOST 5 clarifying questions" in messages[0].content:
            return json.dumps({"questions": ["Who is the target audience?", "Should payroll be refused?"]})
        return _build_e2e_mock_provider("unseen")._handler(messages, json_mode)

    from tests.conftest import ScriptedMockProvider

    custom_mock = ScriptedMockProvider(q_handler)
    monkeypatch.setattr("forgeai.web.service.create_provider", lambda c, role="generator": custom_mock)
    monkeypatch.setattr("forgeai.core.orchestrator.create_provider", lambda c, role="generator", tracker=None: custom_mock)

    q_res = client.post(
        f"/api/projects/{pid}/intake/questions",
        json={"brief": "Build a safety manual assistant for vessel engineers."},
    )
    assert q_res.status_code == 200
    questions = q_res.json()["questions"]
    assert len(questions) == 2

    # 3. Submit intake answers -> Groundability Guard
    sub_res = client.post(
        f"/api/projects/{pid}/intake/submit",
        json={
            "answers": [
                {"question": questions[0], "answer": "Vessel engineers", "skipped": False},
                {"question": questions[1], "answer": "", "skipped": True},
            ]
        },
    )
    assert sub_res.status_code == 200
    sub_data = sub_res.json()
    assert sub_data["groundability"]["can_proceed"] is True

    # Must block generation before human approval in interactive mode
    blocked_gen = client.post(f"/api/projects/{pid}/generate", json={"mode": "interactive"})
    assert blocked_gen.status_code == 400

    # 4. Human approval checkpoint (with edited requirement)
    edited_req = dict(sub_data["requirements"])
    edited_req["tone"] = "Concise and authoritative"
    app_res = client.post(
        f"/api/projects/{pid}/requirements/approve",
        json={"requirements": edited_req},
    )
    assert app_res.status_code == 200

    # 5. Start generation job & wait for background completion
    gen_res = client.post(f"/api/projects/{pid}/generate", json={"mode": "interactive"})
    assert gen_res.status_code == 200
    job_id = gen_res.json()["job"]["id"]

    job_data = None
    for _ in range(40):
        poll = client.get(f"/api/jobs/{job_id}").json()
        if poll["job"]["status"] in {"completed", "failed"}:
            job_data = poll
            break
        time.sleep(0.1)
    assert job_data is not None
    assert job_data["job"]["status"] == "completed", job_data
    agent_id = job_data["project"]["agent_id"]
    assert agent_id

    # Verify SSE endpoint emits final completed payload
    sse_res = client.get(f"/api/jobs/{job_id}/events")
    assert sse_res.status_code == 200
    assert "completed" in sse_res.text

    # 6. Check Evaluation Center bundle (including actual trace answers!)
    eval_res = client.get(f"/api/agents/{agent_id}/evaluation")
    assert eval_res.status_code == 200
    eval_bundle = eval_res.json()
    assert len(eval_bundle["detailed_cases"]) >= 20
    assert eval_bundle["detailed_cases"][0]["actual_answer"]

    # 7. Chat with generated agent (regular + streaming + refusal)
    chat_res = client.post(
        f"/api/agents/{agent_id}/chat",
        json={"message": "How often do fire drills occur?"},
    )
    assert chat_res.status_code == 200
    chat_data = chat_res.json()
    conv_id = chat_data["conversation_id"]
    assert "safety_manual.txt" in chat_data["assistant_message"]["content"]
    assert chat_data["assistant_message"]["evidence"]

    stream_res = client.post(
        f"/api/agents/{agent_id}/chat/stream",
        json={"message": "Out of scope question 99?", "conversation_id": conv_id},
    )
    assert stream_res.status_code == 200
    assert "cannot answer" in stream_res.text.lower()

    # 8. Download reports (JSON, Markdown, PDF)
    for kind, expected_ct in [
        ("final_report_md", "text/markdown"),
        ("final_report_json", "application/json"),
        ("final_report_pdf", "application/pdf"),
        ("requirements", "application/json"),
        ("groundability", "application/json"),
        ("agent_definition", "application/json"),
        ("eval_dataset", "application/json"),
        ("scorecards", "application/json"),
    ]:
        dl = client.get(f"/api/reports/{agent_id}/download/{kind}")
        assert dl.status_code == 200, f"Download {kind} failed"
        assert expected_ct in dl.headers["content-type"]

    # 9. Delete agent cleanly
    del_res = client.delete(f"/api/agents/{agent_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True
