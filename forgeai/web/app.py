"""FastAPI web application exposing ForgeAI dashboard, workflows, SSE progress, chat, and reports."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from forgeai.core.exceptions import ForgeAIError, ModelUnavailableError, UngroundableBriefError
from forgeai.web.security import UploadValidationError
from forgeai.web.service import ForgeWebService

_WEB_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(_WEB_DIR / "templates"))


class _CreateProjectRequest(BaseModel):
    name: str = "Untitled Agent Project"
    brief: str = ""
    mode: str = "interactive"


class _IntakeQuestionsRequest(BaseModel):
    brief: str
    config_overrides: dict[str, Any] = Field(default_factory=dict)


class _IntakeSubmitRequest(BaseModel):
    answers: list[dict[str, Any]] = Field(default_factory=list)


class _ApproveRequirementsRequest(BaseModel):
    requirements: dict[str, Any]


class _GenerateRequest(BaseModel):
    mode: str = "interactive"


class _ChatRequest(BaseModel):
    message: str
    conversation_id: str | None = None


class _NewConversationRequest(BaseModel):
    title: str = "New Conversation"


def create_app(service: ForgeWebService | None = None) -> FastAPI:
    app = FastAPI(title="ForgeAI", version="0.1.0")
    svc = service or ForgeWebService()
    app.state.service = svc

    static_dir = _WEB_DIR / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    def _ctx(request: Request, active_nav: str, **extra: Any) -> dict[str, Any]:
        return {
            "request": request,
            "active_nav": active_nav,
            "settings": svc.get_public_settings(),
            **extra,
        }

    # --- HTML Pages ---
    @app.get("/", response_class=HTMLResponse)
    def page_dashboard(request: Request) -> HTMLResponse:
        summary = svc.get_dashboard_summary()
        demos = svc.get_demos_overview()
        return templates.TemplateResponse(
            request,
            "dashboard.html",
            _ctx(request, "dashboard", summary=summary, demos=demos),
        )

    @app.get("/create", response_class=HTMLResponse)
    def page_create(request: Request, project_id: str | None = None) -> HTMLResponse:
        proj = svc.db.get_project(project_id) if project_id else None
        files = svc.list_project_files(project_id) if proj else []
        return templates.TemplateResponse(
            request,
            "create.html",
            _ctx(request, "create", project=proj, files=files),
        )

    @app.get("/jobs/{job_id}", response_class=HTMLResponse)
    def page_job(request: Request, job_id: str) -> HTMLResponse:
        job = svc.db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        project = svc.db.get_project(job["project_id"])
        return templates.TemplateResponse(
            request,
            "job.html",
            _ctx(request, "create", job=job, project=project),
        )

    @app.get("/agents", response_class=HTMLResponse)
    def page_agents(request: Request) -> HTMLResponse:
        agents = svc.list_agents()
        return templates.TemplateResponse(
            request,
            "agents.html",
            _ctx(request, "agents", agents=agents),
        )

    @app.get("/evaluations", response_class=HTMLResponse)
    def page_evaluations(request: Request, agent_id: str | None = None) -> HTMLResponse:
        agents = svc.list_agents()
        selected_id = agent_id or (agents[0]["agent_id"] if agents else None)
        bundle = svc.get_evaluation_bundle(selected_id) if selected_id else None
        return templates.TemplateResponse(
            request,
            "evaluations.html",
            _ctx(request, "evaluations", agents=agents, selected_id=selected_id, bundle=bundle),
        )

    @app.get("/demos", response_class=HTMLResponse)
    def page_demos(request: Request) -> HTMLResponse:
        demos = svc.get_demos_overview()
        return templates.TemplateResponse(
            request,
            "demos.html",
            _ctx(request, "demos", demos=demos),
        )

    @app.get("/reports", response_class=HTMLResponse)
    def page_reports(request: Request, agent_id: str | None = None) -> HTMLResponse:
        agents = svc.list_agents()
        selected_id = agent_id or (agents[0]["agent_id"] if agents else None)
        selected_agent = svc.db.get_agent(selected_id) if selected_id else None
        md_preview = ""
        if selected_agent and selected_agent.get("report_md_path"):
            p = Path(selected_agent["report_md_path"])
            if p.exists():
                md_preview = p.read_text(encoding="utf-8")
        return templates.TemplateResponse(
            request,
            "reports.html",
            _ctx(
                request,
                "reports",
                agents=agents,
                selected_id=selected_id,
                selected_agent=selected_agent,
                md_preview=md_preview,
            ),
        )

    @app.get("/settings", response_class=HTMLResponse)
    def page_settings(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "settings.html",
            _ctx(request, "settings"),
        )

    @app.get("/chat", response_class=HTMLResponse)
    def page_chat_index(request: Request) -> HTMLResponse:
        agents = svc.list_agents()
        first = agents[0] if agents else None
        convs = svc.db.list_conversations(first["agent_id"]) if first else []
        return templates.TemplateResponse(
            request,
            "chat.html",
            _ctx(request, "agents", agents=agents, active_agent=first, conversations=convs),
        )

    @app.get("/chat/{agent_id}", response_class=HTMLResponse)
    def page_chat_agent(request: Request, agent_id: str) -> HTMLResponse:
        agents = svc.list_agents()
        active = svc.db.get_agent(agent_id)
        if not active:
            raise HTTPException(status_code=404, detail="Agent not found.")
        convs = svc.db.list_conversations(agent_id)
        return templates.TemplateResponse(
            request,
            "chat.html",
            _ctx(request, "agents", agents=agents, active_agent=active, conversations=convs),
        )

    # --- API Endpoints ---
    @app.get("/api/health")
    def api_health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        return svc.get_system_status()

    @app.get("/api/dashboard")
    def api_dashboard() -> dict[str, Any]:
        return svc.get_dashboard_summary()

    @app.post("/api/projects")
    def api_create_project(body: _CreateProjectRequest) -> dict[str, Any]:
        return svc.create_project(name=body.name, brief=body.brief, mode=body.mode)

    @app.get("/api/projects/{project_id}")
    def api_get_project(project_id: str) -> dict[str, Any]:
        proj = svc.db.get_project(project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found.")
        return {"project": proj, "files": svc.list_project_files(project_id)}

    @app.post("/api/projects/{project_id}/files")
    async def api_upload_files(project_id: str, files: list[UploadFile] = File(...)) -> dict[str, Any]:
        uploaded = []
        try:
            for uf in files:
                content = await uf.read()
                info = svc.save_uploaded_file(project_id, uf.filename or "", content)
                uploaded.append(info)
        except (UploadValidationError, ForgeAIError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"uploaded": uploaded, "files": svc.list_project_files(project_id)}

    @app.delete("/api/projects/{project_id}/files/{filename}")
    def api_delete_file(project_id: str, filename: str) -> dict[str, Any]:
        try:
            files = svc.remove_uploaded_file(project_id, filename)
        except (UploadValidationError, ForgeAIError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"files": files}

    @app.post("/api/projects/{project_id}/intake/questions")
    def api_intake_questions(project_id: str, body: _IntakeQuestionsRequest) -> dict[str, Any]:
        try:
            return svc.generate_intake_questions(
                project_id=project_id,
                brief=body.brief,
                config_overrides=body.config_overrides,
            )
        except ModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (UploadValidationError, ForgeAIError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/intake/submit")
    def api_intake_submit(project_id: str, body: _IntakeSubmitRequest) -> dict[str, Any]:
        try:
            return svc.run_groundability_from_intake(project_id=project_id, answers=body.answers)
        except ModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ForgeAIError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/requirements/approve")
    def api_approve_requirements(project_id: str, body: _ApproveRequirementsRequest) -> dict[str, Any]:
        try:
            return svc.approve_project_requirements(
                project_id=project_id,
                edited_requirements=body.requirements,
            )
        except UngroundableBriefError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/generate")
    def api_generate_agent(project_id: str, body: _GenerateRequest) -> dict[str, Any]:
        try:
            job = svc.start_generation_job(project_id=project_id, mode=body.mode)
            return {"job": job}
        except ModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (UngroundableBriefError, ForgeAIError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/jobs/{job_id}")
    def api_get_job(job_id: str) -> dict[str, Any]:
        job = svc.db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        project = svc.db.get_project(job["project_id"])
        return {"job": job, "project": project}

    @app.get("/api/jobs/{job_id}/events")
    async def api_job_events(job_id: str) -> StreamingResponse:
        if not svc.db.get_job(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")

        async def event_stream():
            last_fingerprint = ""
            while True:
                job = svc.db.get_job(job_id)
                if not job:
                    break
                project = svc.db.get_project(job["project_id"])
                payload = {"job": job, "agent_id": project.get("agent_id") if project else None}
                encoded = json.dumps(payload)
                if encoded != last_fingerprint:
                    last_fingerprint = encoded
                    yield f"data: {encoded}\n\n"
                if job["status"] in {"completed", "failed", "halted"}:
                    break
                await asyncio.sleep(0.75)

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.get("/api/agents")
    def api_list_agents() -> dict[str, Any]:
        return {"agents": svc.list_agents()}

    @app.get("/api/agents/{agent_id}")
    def api_get_agent(agent_id: str) -> dict[str, Any]:
        try:
            return svc.get_agent_details(agent_id)
        except ForgeAIError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/agents/{agent_id}")
    def api_delete_agent(agent_id: str) -> dict[str, bool]:
        deleted = svc.delete_agent(agent_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Agent not found.")
        return {"deleted": True}

    @app.get("/api/agents/{agent_id}/evaluation")
    def api_agent_evaluation(agent_id: str) -> dict[str, Any]:
        try:
            return svc.get_evaluation_bundle(agent_id)
        except ForgeAIError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/agents/{agent_id}/conversations")
    def api_list_conversations(agent_id: str) -> dict[str, Any]:
        return {"conversations": svc.db.list_conversations(agent_id)}

    @app.post("/api/agents/{agent_id}/conversations")
    def api_create_conversation(agent_id: str, body: _NewConversationRequest) -> dict[str, Any]:
        if not svc.db.get_agent(agent_id):
            raise HTTPException(status_code=404, detail="Agent not found.")
        import uuid

        conv = svc.db.create_conversation(f"conv_{uuid.uuid4().hex[:10]}", agent_id, body.title)
        return {"conversation": conv}

    @app.get("/api/conversations/{conv_id}/messages")
    def api_list_messages(conv_id: str) -> dict[str, Any]:
        conv = svc.db.get_conversation(conv_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return {"conversation": conv, "messages": svc.db.list_messages(conv_id)}

    @app.post("/api/conversations/{conv_id}/clear")
    def api_clear_conversation(conv_id: str) -> dict[str, bool]:
        if not svc.db.get_conversation(conv_id):
            raise HTTPException(status_code=404, detail="Conversation not found.")
        svc.db.clear_conversation(conv_id)
        return {"cleared": True}

    @app.post("/api/agents/{agent_id}/chat")
    def api_chat(agent_id: str, body: _ChatRequest) -> dict[str, Any]:
        try:
            return svc.send_chat_message(
                agent_id=agent_id,
                message=body.message,
                conversation_id=body.conversation_id,
            )
        except ModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ForgeAIError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/agents/{agent_id}/chat/stream")
    async def api_chat_stream(agent_id: str, body: _ChatRequest) -> StreamingResponse:
        try:
            result = await asyncio.to_thread(
                svc.send_chat_message,
                agent_id,
                body.message,
                body.conversation_id,
            )
        except ModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ForgeAIError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        async def stream():
            text = result["assistant_message"]["content"]
            words = text.split(" ")
            chunk_size = 4
            for i in range(0, len(words), chunk_size):
                piece = " ".join(words[i : i + chunk_size])
                if i + chunk_size < len(words):
                    piece += " "
                yield f"data: {json.dumps({'type': 'token', 'content': piece})}\n\n"
                await asyncio.sleep(0.015)
            yield f"data: {json.dumps({'type': 'done', 'payload': result})}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.post("/api/demos/{demo_key}/run")
    def api_run_demo(demo_key: str) -> dict[str, Any]:
        try:
            job = svc.start_demo_job(demo_key)
            return {"job": job}
        except ModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ForgeAIError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/reports/{agent_id}/preview/{artifact_kind}")
    def api_preview_report(agent_id: str, artifact_kind: str) -> dict[str, Any]:
        try:
            filename, media_type, content = svc.get_report_artifact_content(agent_id, artifact_kind)
        except ForgeAIError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if media_type == "application/pdf":
            return {"filename": filename, "content": "PDF binary ready for download."}
        return {"filename": filename, "media_type": media_type, "content": content.decode("utf-8")}

    @app.get("/api/reports/{agent_id}/download/{artifact_kind}")
    def api_download_report(agent_id: str, artifact_kind: str) -> Response:
        try:
            filename, media_type, content = svc.get_report_artifact_content(agent_id, artifact_kind)
        except ForgeAIError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(
            content=content,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/settings")
    def api_get_settings() -> dict[str, Any]:
        return svc.get_public_settings()

    @app.post("/api/settings")
    def api_save_settings(payload: dict[str, Any]) -> dict[str, Any]:
        return svc.update_settings(payload)

    return app


app = create_app()
