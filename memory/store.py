"""SQLite store for learned Tier 2 tasks and cached spoken phrases."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import config

MAX_TASK_FAILURES = 3
HIGH_MATCH_THRESHOLD = 0.90
UNCERTAIN_MATCH_THRESHOLD = 0.78


@dataclass
class LearnedTask:
    id: int
    intent: str
    params: list[str]
    steps: list[dict[str, Any]]
    embedding: list[float] = field(default_factory=list)
    used: int = 0
    failed: int = 0
    enabled: bool = True
    created_at: str = ""
    updated_at: str = ""


@dataclass(frozen=True)
class MatchCandidate:
    task: LearnedTask
    score: float
    confidence: str   # "high" | "uncertain"


@dataclass(frozen=True)
class CachedPhrase:
    phrase_norm: str
    intent: str
    params: dict[str, str]
    task_id: int | None


def normalize_phrase_key(text: str) -> str:
    cleaned = text.strip().lower()
    cleaned = re.sub(r"[.,!?;:\"'`]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TaskStore:
    """Persistent SQLite storage for learned tasks and exact phrase cache."""

    def __init__(self, db_path: Path | str = config.DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    intent TEXT NOT NULL,
                    params_json TEXT NOT NULL DEFAULT '[]',
                    steps_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL DEFAULT '[]',
                    used INTEGER NOT NULL DEFAULT 0,
                    failed INTEGER NOT NULL DEFAULT 0,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS revisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id INTEGER NOT NULL,
                    steps_json TEXT NOT NULL
                );
                CREATE TRIGGER IF NOT EXISTS snapshot_task BEFORE UPDATE OF steps_json ON tasks
                WHEN OLD.steps_json != NEW.steps_json
                BEGIN
                    INSERT INTO revisions(task_id, steps_json) VALUES (OLD.id, OLD.steps_json);
                END;
                CREATE TABLE IF NOT EXISTS phrases (
                    phrase_norm TEXT PRIMARY KEY,
                    intent TEXT NOT NULL,
                    params_json TEXT NOT NULL DEFAULT '{}',
                    task_id INTEGER,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def _row_to_task(self, row: sqlite3.Row) -> LearnedTask:
        return LearnedTask(
            id=int(row["id"]),
            intent=str(row["intent"]),
            params=json.loads(row["params_json"]),
            steps=json.loads(row["steps_json"]),
            embedding=json.loads(row["embedding_json"]),
            used=int(row["used"]),
            failed=int(row["failed"]),
            enabled=bool(row["enabled"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def save_task(
        self,
        intent: str,
        steps: list[dict[str, Any]],
        params: list[str] | None = None,
        embedding: Sequence[float] | None = None,
    ) -> int:
        now = _now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for row in conn.execute("SELECT * FROM tasks WHERE intent = ? AND enabled = 1", (intent.strip(),)):
                existing = self._row_to_task(row)
                if existing.steps == steps and existing.params == (params or []):
                    return existing.id
            cur = conn.execute(
                """
                INSERT INTO tasks (intent, params_json, steps_json, embedding_json, used, failed, enabled, created_at, updated_at)
                VALUES (?, ?, ?, ?, 0, 0, 1, ?, ?)
                """,
                (
                    intent.strip(),
                    json.dumps(params or []),
                    json.dumps(steps),
                    json.dumps(list(embedding or [])),
                    now,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_task(self, task_id: int) -> LearnedTask | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return self._row_to_task(row) if row else None

    def list_tasks(self, enabled_only: bool = False) -> list[LearnedTask]:
        sql = "SELECT * FROM tasks"
        if enabled_only:
            sql += " WHERE enabled = 1"
        sql += " ORDER BY used DESC, id DESC"
        with self._connect() as conn:
            rows = conn.execute(sql).fetchall()
        return [self._row_to_task(r) for r in rows]

    def set_enabled(self, task_id: int, enabled: bool) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE tasks SET enabled=?, updated_at=? WHERE id=?",
                         (int(enabled), _now_iso(), task_id))

    def versions(self, task_id: int) -> list[list[dict]]:
        with self._connect() as conn:
            return [json.loads(row[0]) for row in conn.execute(
                "SELECT steps_json FROM revisions WHERE task_id=? ORDER BY id DESC", (task_id,))]

    def restore_version(self, task_id: int, version: int) -> None:
        """Restore a previous step sequence. The trigger also snapshots the current one."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT steps_json FROM revisions WHERE task_id=? ORDER BY id DESC LIMIT 1 OFFSET ?",
                               (task_id, version)).fetchone()
            if version < 0 or row is None:
                raise ValueError("Unknown revision")
            conn.execute("UPDATE tasks SET steps_json=?, failed=0, updated_at=? WHERE id=?",
                         (row[0], _now_iso(), task_id))

    def consolidate(self) -> int:
        """Disable exact duplicates, retaining their history and task IDs."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            seen = {}
            count = 0
            for row in conn.execute("SELECT * FROM tasks WHERE enabled=1 ORDER BY used DESC,id DESC").fetchall():
                task = self._row_to_task(row)
                key = (task.intent.strip().casefold(), tuple(sorted(task.params)),
                       json.dumps(task.steps, sort_keys=True))
                if key in seen:
                    conn.execute("UPDATE phrases SET task_id=? WHERE task_id=?", (seen[key], task.id))
                    conn.execute("UPDATE tasks SET enabled=0 WHERE id=?", (task.id,))
                    count += 1
                else:
                    seen[key] = task.id
            return count

    def delete_task(self, task_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM revisions WHERE task_id = ?", (task_id,))
            conn.execute("DELETE FROM phrases WHERE task_id = ?", (task_id,))
            conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))

    def cache_phrase(
        self,
        phrase: str,
        intent: str,
        params: dict[str, str] | None = None,
        task_id: int | None = None,
    ) -> None:
        key = normalize_phrase_key(phrase)
        if not key:
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO phrases (phrase_norm, intent, params_json, task_id, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(phrase_norm) DO UPDATE SET
                    intent=excluded.intent,
                    params_json=excluded.params_json,
                    task_id=COALESCE(excluded.task_id, phrases.task_id),
                    updated_at=excluded.updated_at
                """,
                (key, intent.strip(), json.dumps(params or {}), task_id, _now_iso()),
            )

    def get_cached_phrase(self, phrase: str) -> CachedPhrase | None:
        key = normalize_phrase_key(phrase)
        if not key:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM phrases WHERE phrase_norm = ?", (key,)).fetchone()
        if not row:
            return None
        return CachedPhrase(
            phrase_norm=str(row["phrase_norm"]),
            intent=str(row["intent"]),
            params=json.loads(row["params_json"]),
            task_id=int(row["task_id"]) if row["task_id"] is not None else None,
        )

    def find_similar_task(
        self,
        embedding: Sequence[float],
        high_threshold: float = HIGH_MATCH_THRESHOLD,
        uncertain_threshold: float = UNCERTAIN_MATCH_THRESHOLD,
    ) -> MatchCandidate | None:
        best: tuple[float, LearnedTask] | None = None
        for task in self.list_tasks(enabled_only=True):
            score = cosine_similarity(embedding, task.embedding)
            if best is None or score > best[0]:
                best = (score, task)
        if best is None:
            return None
        score, task = best
        if score >= high_threshold:
            return MatchCandidate(task=task, score=score, confidence="high")
        if score >= uncertain_threshold:
            return MatchCandidate(task=task, score=score, confidence="uncertain")
        return None

    def record_success(self, task_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE tasks SET used = used + 1, updated_at = ? WHERE id = ?",
                (_now_iso(), task_id),
            )

    def record_failure(self, task_id: int, max_failures: int = MAX_TASK_FAILURES) -> bool:
        """Increment failure count. Returns True if the task was auto-disabled."""
        with self._connect() as conn:
            row = conn.execute("SELECT failed FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if not row:
                return False
            new_failed = int(row["failed"]) + 1
            still_enabled = 0 if new_failed >= max_failures else 1
            conn.execute(
                "UPDATE tasks SET failed = ?, enabled = ?, updated_at = ? WHERE id = ?",
                (new_failed, still_enabled, _now_iso(), task_id),
            )
            return still_enabled == 0

    def update_step_target(self, task_id: int, step_index: int, new_target: dict[str, Any]) -> bool:
        """Self-repair: update one saved step's target metadata in SQLite."""
        task = self.get_task(task_id)
        if task is None or not (0 <= step_index < len(task.steps)):
            return False
        steps = list(task.steps)
        step = dict(steps[step_index])
        step["target"] = dict(new_target)
        steps[step_index] = step
        with self._connect() as conn:
            conn.execute(
                "UPDATE tasks SET steps_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(steps), _now_iso(), task_id),
            )
        return True
