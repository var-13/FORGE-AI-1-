"""SQLite persistence layer for ForgeAI web projects, jobs, agents, chats, and settings."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

PIPELINE_STAGE_DEFS = [
    ("ingestion", "Document Ingestion"),
    ("requirements", "Requirements Extraction"),
    ("groundability", "Groundability Verification"),
    ("agent_gen", "Agent Generation"),
    ("eval_gen", "Evaluation Generation"),
    ("initial_judge", "Initial Judge Evaluation"),
    ("critic_opt", "Critic–Optimizer"),
    ("final_eval", "Final Evaluation"),
    ("reporting", "Report Generation"),
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_stages() -> list[dict[str, str]]:
    return [
        {"key": key, "label": label, "status": "pending", "message": ""}
        for key, label in PIPELINE_STAGE_DEFS
    ]


class WebDatabase:
    """Thread-safe SQLite repository for ForgeAI web state."""

    def __init__(self, db_path: Path = Path("logs/forgeai_web.db")) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    brief TEXT NOT NULL DEFAULT '',
                    docs_dir TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'interactive',
                    status TEXT NOT NULL DEFAULT 'draft',
                    config_overrides_json TEXT NOT NULL DEFAULT '{}',
                    intake_questions_json TEXT NOT NULL DEFAULT '[]',
                    intake_answers_json TEXT NOT NULL DEFAULT '[]',
                    requirements_json TEXT,
                    groundability_json TEXT,
                    approved INTEGER NOT NULL DEFAULT 0,
                    agent_id TEXT,
                    latest_job_id TEXT,
                    error_message TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    job_type TEXT NOT NULL DEFAULT 'build',
                    status TEXT NOT NULL DEFAULT 'pending',
                    current_stage TEXT NOT NULL DEFAULT 'ingestion',
                    stages_json TEXT NOT NULL,
                    logs_json TEXT NOT NULL DEFAULT '[]',
                    error TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agents (
                    agent_id TEXT PRIMARY KEY,
                    project_id TEXT,
                    run_id TEXT NOT NULL,
                    agent_name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    version INTEGER NOT NULL DEFAULT 1,
                    knowledge_sources_json TEXT NOT NULL DEFAULT '[]',
                    tool_permissions_json TEXT NOT NULL DEFAULT '[]',
                    definition_path TEXT NOT NULL,
                    eval_dataset_path TEXT DEFAULT '',
                    scorecards_path TEXT DEFAULT '',
                    traces_path TEXT DEFAULT '',
                    history_path TEXT DEFAULT '',
                    report_json_path TEXT DEFAULT '',
                    report_md_path TEXT DEFAULT '',
                    latest_score REAL,
                    eval_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'ready',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    evidence_json TEXT NOT NULL DEFAULT '[]',
                    tool_calls_json TEXT NOT NULL DEFAULT '[]',
                    refused INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    # --- Settings ---
    def get_settings(self) -> dict[str, str]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
            return {r["key"]: r["value"] for r in rows}

    def save_settings(self, updates: dict[str, str]) -> None:
        with self._lock, self._connect() as conn:
            for k, v in updates.items():
                conn.execute(
                    "INSERT INTO settings(key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (k, str(v)),
                )

    # --- Projects ---
    def create_project(
        self,
        project_id: str,
        name: str,
        docs_dir: str,
        brief: str = "",
        mode: str = "interactive",
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO projects(id, name, brief, docs_dir, mode, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 'draft', ?, ?)
                """,
                (project_id, name, brief, docs_dir, mode, now, now),
            )
        return self.get_project(project_id)  # type: ignore[return-value]

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            return self._decode_project(row) if row else None

    def list_projects(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM projects ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._decode_project(r) for r in rows]

    def update_project(self, project_id: str, **fields: Any) -> dict[str, Any] | None:
        if not fields:
            return self.get_project(project_id)
        json_cols = {
            "config_overrides": "config_overrides_json",
            "intake_questions": "intake_questions_json",
            "intake_answers": "intake_answers_json",
            "requirements": "requirements_json",
            "groundability": "groundability_json",
        }
        cols: list[str] = []
        vals: list[Any] = []
        for k, v in fields.items():
            if k in json_cols:
                cols.append(f"{json_cols[k]} = ?")
                vals.append(json.dumps(v) if v is not None else None)
            elif k == "approved":
                cols.append("approved = ?")
                vals.append(1 if v else 0)
            else:
                cols.append(f"{k} = ?")
                vals.append(v)
        cols.append("updated_at = ?")
        vals.append(_utc_now())
        vals.append(project_id)
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE projects SET {', '.join(cols)} WHERE id = ?", vals)
        return self.get_project(project_id)

    @staticmethod
    def _decode_project(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["config_overrides"] = json.loads(d.pop("config_overrides_json") or "{}")
        d["intake_questions"] = json.loads(d.pop("intake_questions_json") or "[]")
        d["intake_answers"] = json.loads(d.pop("intake_answers_json") or "[]")
        req_raw = d.pop("requirements_json")
        d["requirements"] = json.loads(req_raw) if req_raw else None
        guard_raw = d.pop("groundability_json")
        d["groundability"] = json.loads(guard_raw) if guard_raw else None
        d["approved"] = bool(d["approved"])
        return d

    # --- Jobs ---
    def create_job(self, job_id: str, project_id: str, job_type: str = "build") -> dict[str, Any]:
        now = _utc_now()
        stages = default_stages()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs(id, project_id, job_type, status, current_stage, stages_json, logs_json, created_at, updated_at)
                VALUES (?, ?, ?, 'pending', 'ingestion', ?, '[]', ?, ?)
                """,
                (job_id, project_id, job_type, json.dumps(stages), now, now),
            )
        return self.get_job(job_id)  # type: ignore[return-value]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return self._decode_job(row) if row else None

    def update_job_stage(
        self,
        job_id: str,
        stage_key: str,
        stage_status: str,
        message: str,
        job_status: str | None = None,
        error: str | None = None,
    ) -> dict[str, Any] | None:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            stages = json.loads(row["stages_json"])
            for st in stages:
                if st["key"] == stage_key:
                    st["status"] = stage_status
                    st["message"] = message
                    break
            logs = json.loads(row["logs_json"])
            logs.append({"timestamp": now, "stage": stage_key, "status": stage_status, "message": message})
            new_status = job_status or row["status"]
            new_error = error if error is not None else row["error"]
            conn.execute(
                """
                UPDATE jobs SET status = ?, current_stage = ?, stages_json = ?, logs_json = ?, error = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_status, stage_key, json.dumps(stages), json.dumps(logs[-200:]), new_error, now, job_id),
            )
        return self.get_job(job_id)

    @staticmethod
    def _decode_job(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["stages"] = json.loads(d.pop("stages_json"))
        d["logs"] = json.loads(d.pop("logs_json"))
        return d

    # --- Agents ---
    def upsert_agent(self, record: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agents(
                    agent_id, project_id, run_id, agent_name, description, version,
                    knowledge_sources_json, tool_permissions_json, definition_path,
                    eval_dataset_path, scorecards_path, traces_path, history_path,
                    report_json_path, report_md_path, latest_score, eval_count, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(agent_id) DO UPDATE SET
                    project_id=COALESCE(excluded.project_id, agents.project_id),
                    run_id=excluded.run_id,
                    agent_name=excluded.agent_name,
                    description=excluded.description,
                    version=excluded.version,
                    knowledge_sources_json=excluded.knowledge_sources_json,
                    tool_permissions_json=excluded.tool_permissions_json,
                    definition_path=excluded.definition_path,
                    eval_dataset_path=excluded.eval_dataset_path,
                    scorecards_path=excluded.scorecards_path,
                    traces_path=excluded.traces_path,
                    history_path=excluded.history_path,
                    report_json_path=excluded.report_json_path,
                    report_md_path=excluded.report_md_path,
                    latest_score=excluded.latest_score,
                    eval_count=excluded.eval_count,
                    status=excluded.status
                """,
                (
                    record["agent_id"],
                    record.get("project_id"),
                    record["run_id"],
                    record["agent_name"],
                    record.get("description", ""),
                    int(record.get("version", 1)),
                    json.dumps(record.get("knowledge_sources", [])),
                    json.dumps(record.get("tool_permissions", [])),
                    record["definition_path"],
                    record.get("eval_dataset_path", ""),
                    record.get("scorecards_path", ""),
                    record.get("traces_path", ""),
                    record.get("history_path", ""),
                    record.get("report_json_path", ""),
                    record.get("report_md_path", ""),
                    record.get("latest_score"),
                    int(record.get("eval_count", 0)),
                    record.get("status", "ready"),
                    record.get("created_at") or _utc_now(),
                ),
            )

    def list_agents(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM agents ORDER BY created_at DESC").fetchall()
            return [self._decode_agent(r) for r in rows]

    def get_agent(self, agent_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM agents WHERE agent_id = ?", (agent_id,)).fetchone()
            return self._decode_agent(row) if row else None

    def delete_agent(self, agent_id: str) -> bool:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM conversations WHERE agent_id = ?", (agent_id,))
            cur = conn.execute("DELETE FROM agents WHERE agent_id = ?", (agent_id,))
            return cur.rowcount > 0

    @staticmethod
    def _decode_agent(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["knowledge_sources"] = json.loads(d.pop("knowledge_sources_json") or "[]")
        d["tool_permissions"] = json.loads(d.pop("tool_permissions_json") or "[]")
        return d

    # --- Conversations & Messages ---
    def create_conversation(self, conv_id: str, agent_id: str, title: str = "New Conversation") -> dict[str, Any]:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO conversations(id, agent_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (conv_id, agent_id, title, now, now),
            )
        return self.get_conversation(conv_id)  # type: ignore[return-value]

    def get_conversation(self, conv_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
            return dict(row) if row else None

    def list_conversations(self, agent_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM conversations WHERE agent_id = ? ORDER BY updated_at DESC",
                (agent_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_message(
        self,
        msg_id: str,
        conversation_id: str,
        role: str,
        content: str,
        citations: list[str] | None = None,
        evidence: list[dict[str, Any]] | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        refused: bool = False,
        latency_ms: float = 0.0,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages(
                    id, conversation_id, role, content, citations_json, evidence_json,
                    tool_calls_json, refused, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    conversation_id,
                    role,
                    content,
                    json.dumps(citations or []),
                    json.dumps(evidence or []),
                    json.dumps(tool_calls or []),
                    1 if refused else 0,
                    float(latency_ms),
                    now,
                ),
            )
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
        return {
            "id": msg_id,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "citations": citations or [],
            "evidence": evidence or [],
            "tool_calls": tool_calls or [],
            "refused": refused,
            "latency_ms": latency_ms,
            "created_at": now,
        }

    def list_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
                (conversation_id,),
            ).fetchall()
            results = []
            for r in rows:
                d = dict(r)
                d["citations"] = json.loads(d.pop("citations_json") or "[]")
                d["evidence"] = json.loads(d.pop("evidence_json") or "[]")
                d["tool_calls"] = json.loads(d.pop("tool_calls_json") or "[]")
                d["refused"] = bool(d["refused"])
                results.append(d)
            return results

    def clear_conversation(self, conversation_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
