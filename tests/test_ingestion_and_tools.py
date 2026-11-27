"""Unit tests for document ingestion, hybrid retrieval, and controlled tool registry."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from docx import Document as DocxDocument

from forgeai.core.exceptions import DocumentIngestionError, ToolExecutionError
from forgeai.core.registry import ToolRegistry
from forgeai.core.schemas import AgentDefinition, RetrievalConfig
from forgeai.ingestion.chunker import chunk_segments
from forgeai.ingestion.loader import load_documents
from forgeai.ingestion.retrieval import HybridRetriever
from forgeai.tools.base import ToolContext


@pytest.mark.unit
def test_pdf_and_csv_ingestion_preserves_metadata() -> None:
    hr_sources, hr_segments = load_documents(Path("demos/hr_policy/documents"))
    assert "shore_staff_leave_policy.pdf" in hr_sources
    assert "shore_staff_attendance_policy.pdf" in hr_sources
    assert any(seg.page_or_row == "page 1" for seg in hr_segments)
    assert any(seg.page_or_row == "page 2" for seg in hr_segments)

    proc_sources, proc_segments = load_documents(Path("demos/ship_spares/documents"))
    assert "spares_catalogue.csv" in proc_sources
    assert any(seg.file_type == "csv" and seg.page_or_row == "row 1" for seg in proc_segments)


@pytest.mark.unit
def test_docx_and_txt_ingestion_and_missing_dir(tmp_path: Path) -> None:
    docx_path = tmp_path / "memo.docx"
    doc = DocxDocument()
    doc.add_paragraph("Emergency generator inspection runs every 14 days.")
    doc.save(str(docx_path))
    (tmp_path / "notes.txt").write_text("Fuel tank capacity is 1200 liters.", encoding="utf-8")

    sources, segments = load_documents(tmp_path)
    assert sources == ["memo.docx", "notes.txt"]
    assert len(segments) == 2

    with pytest.raises(DocumentIngestionError):
        load_documents(tmp_path / "does_not_exist")


@pytest.mark.unit
def test_hybrid_retrieval_finds_relevant_chunks() -> None:
    _, segments = load_documents(Path("demos/hr_policy/documents"))
    chunks = chunk_segments(segments, chunk_size=500, chunk_overlap=80)
    retriever = HybridRetriever(chunks, RetrievalConfig(top_k=3, lexical_weight=0.55))

    results = retriever.retrieve("How many annual leave days can shore staff carry over before March 31?")
    assert results
    assert any("24 working days" in c.text or "March 31" in c.text for c in results)


@pytest.mark.unit
def test_csv_lookup_and_path_traversal_blocked() -> None:
    registry = ToolRegistry()
    ctx = ToolContext(
        docs_dir=Path("demos/ship_spares/documents"),
        allowed_sources=["spares_catalogue.csv"],
    )
    out = registry.get("csv_lookup").execute({"query": "SP-ME-101"}, ctx)
    parsed = json.loads(out)
    assert len(parsed["matches"]) == 1
    assert parsed["matches"][0]["data"]["part_name"] == "Main Engine Fuel Injector Nozzle"

    with pytest.raises(ToolExecutionError):
        registry.get("csv_lookup").execute({"query": "x", "file_name": "../../etc/passwd"}, ctx)


@pytest.mark.unit
def test_calculator_safe_eval_and_security() -> None:
    registry = ToolRegistry()
    ctx = ToolContext()
    res = json.loads(registry.get("calculator").execute({"expression": "(1450 * 4) * 0.9"}, ctx))
    assert res["result"] == 5220

    with pytest.raises(ToolExecutionError):
        registry.get("calculator").execute({"expression": "__import__('os').system('echo pwned')"}, ctx)

    with pytest.raises(ToolExecutionError):
        registry.get("calculator").execute({"expression": "10 / 0"}, ctx)


@pytest.mark.unit
def test_current_date_and_weather_api_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = ToolRegistry()
    ctx = ToolContext()
    date_out = json.loads(registry.get("current_date").execute({}, ctx))
    assert "utc_date" in date_out and "local_date" in date_out

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def get(self, url: str, params: dict | None = None):
            if "geocoding" in url:
                return _FakeResp({"results": [{"name": "Rotterdam", "country": "NL", "latitude": 51.92, "longitude": 4.48}]})
            return _FakeResp({"current": {"temperature_2m": 11.2, "wind_speed_10m": 18.5, "weather_code": 3}})

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    weather = json.loads(registry.get("public_weather_api").execute({"location": "Rotterdam"}, ctx))
    assert weather["temperature_c"] == 11.2
    assert weather["source"] == "open-meteo.com"


@pytest.mark.unit
def test_tool_permission_enforcement() -> None:
    registry = ToolRegistry()
    hr_agent = AgentDefinition(
        agent_id="hr_1",
        agent_name="HR Assistant",
        description="HR policy helper",
        system_prompt="Answer HR questions.",
        knowledge_sources=["shore_staff_leave_policy.pdf"],
        docs_dir="demos/hr_policy/documents",
        tool_permissions=["calculator"],
    )
    with pytest.raises(ToolExecutionError, match="Permission denied"):
        registry.execute_for_agent(hr_agent, "public_weather_api", {"location": "London"}, ToolContext())
