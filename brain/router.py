"""3-tier VoicePilot router: cheapest path that works.

  Tier 1: Instant command (0 AI, offline, exact/fuzzy phrase match)
  Tier 2: Learned task replay (SQLite + multilingual embedding, 0 AI when screen matches)
  Tier 3: Universal free AI screen agent (saves successful safe tasks for next time!)
"""

from __future__ import annotations

import queue
from dataclasses import dataclass
from typing import Callable

from actions.stop import StoppedError, reset_stop
from brain.agent import AgentResult, run_agent
from brain.instant import execute_instant, match_instant
from brain.normalizer import NormalizedIntent, embed_text, generalize_task, normalize_request
from memory.replay import replay_task
from memory.store import TaskStore


@dataclass
class RouteOutcome:
    tier: str        # "T1" | "T2" | "T3"
    status: str      # "done" | "ask_user" | "stopped" | "blocked" | "error" | "max_steps"
    message: str
    ai_calls: int = 0
    saved_task_id: int | None = None


def route_request(
    text: str,
    store: TaskStore,
    provider: str | None = None,
    model: str | None = None,
    dry_run: bool = False,
    confirm: Callable[[str], bool] | None = None,
    on_status: Callable[[str, str], None] | None = None,
    on_tier: Callable[[str], None] | None = None,
    correction_queue: queue.Queue[str] | None = None,
    ask_save_task: bool = True,
    use_tier2: bool = True,
) -> RouteOutcome:
    """Route a spoken English/Hinglish request through Tier 1 -> Tier 2 -> Tier 3."""
    emit_status = on_status or (lambda state, msg: print(f"[{state.upper()}] {msg}"))
    emit_tier = on_tier or (lambda tier: None)

    # --- Tier 1: Instant offline command ---
    match = match_instant(text)
    if match is not None:
        emit_tier("T1")
        emit_status("working", match.description)
        if dry_run:
            return RouteOutcome("T1", "done", f"[Dry run] {match.description}", ai_calls=0)
        if match.name != "stop":
            reset_stop()
        try:
            executed = execute_instant(match, confirm=confirm)
            if executed:
                return RouteOutcome("T1", "done", f"Done: {match.description}", ai_calls=0)
            return RouteOutcome("T1", "stopped", f"Cancelled: {match.description}", ai_calls=0)
        except StoppedError as exc:
            return RouteOutcome("T1", "stopped", str(exc), ai_calls=0)

    # --- Tier 2: Learned task replay ---
    normalized: NormalizedIntent | None = None
    if use_tier2 and not dry_run:
        enabled_tasks = store.list_tasks(enabled_only=True)
        if enabled_tasks:
            emit_tier("T2")
            emit_status("working", "Checking learned tasks...")
            normalized = normalize_request(text, store, provider=provider)
            norm_calls = 1 if normalized.used_ai else 0

            # Exact cached phrase -> task_id shortcut (fastest path!)
            candidate_task = None
            cached = store.get_cached_phrase(text)
            if cached and cached.task_id is not None:
                found = store.get_task(cached.task_id)
                if found and found.enabled:
                    candidate_task = found

            need_confirm = False
            if candidate_task is None:
                vec = embed_text(normalized.intent)
                hit = store.find_similar_task(vec)
                if hit is not None:
                    candidate_task = hit.task
                    need_confirm = hit.confidence == "uncertain"

            if candidate_task is not None:
                # Never replay a task with NO placeholders when the user asked for a different specific value
                # (e.g. saved hardcoded 'open profile' must NOT fire for 'open profile named Google' or 'open it'!)
                if not candidate_task.params and normalized.params:
                    candidate_task = None
                elif len(normalized.intent.split()) < 2:
                    candidate_task = None

            if candidate_task is not None:
                approved = True
                if need_confirm:
                    approved = bool(
                        confirm
                        and confirm(f"Replay learned task: '{candidate_task.intent}'?")
                    )
                if approved:
                    reset_stop()
                    emit_status("working", f"Replaying '{candidate_task.intent}'...")
                    rep = replay_task(
                        candidate_task,
                        params=normalized.params,
                        store=store,
                        confirm=confirm,
                        on_status=lambda line: emit_status("working", line),
                        provider=provider,
                    )
                    if rep.success:
                        store.cache_phrase(text, normalized.intent, normalized.params, task_id=candidate_task.id)
                        return RouteOutcome(
                            "T2",
                            "done",
                            rep.message,
                            ai_calls=norm_calls + rep.ai_repairs,
                        )
                    if rep.blocked:
                        return RouteOutcome("T2", "blocked", rep.message, ai_calls=norm_calls + rep.ai_repairs)
                    if rep.stopped:
                        return RouteOutcome("T2", "stopped", rep.message, ai_calls=norm_calls + rep.ai_repairs)
                    emit_status("working", f"Replay failed, falling back to AI agent: {rep.message}")

    # --- Tier 3: Universal free AI screen agent ---
    reset_stop()
    emit_tier("T3")
    emit_status("working", "Observing screen...")

    def _status_cb(line: str) -> None:
        print(line)
        clean = line.strip()
        if clean.startswith("[AGENT] Step "):
            emit_status("working", clean.replace("[AGENT] ", ""))
        elif clean.startswith("[TOOL] "):
            emit_status("working", clean.replace("[TOOL] ", "")[:90])
        elif clean.startswith("[LLM] "):
            emit_status("working", clean.replace("[LLM] ", ""))

    result: AgentResult = run_agent(
        request=text,
        provider=provider,
        model=model,
        dry_run=dry_run,
        on_status=_status_cb,
        confirm=confirm,
        correction_queue=correction_queue,
    )

    saved_id: int | None = None
    if result.status == "done" and not dry_run and not result.had_risky_step and result.history_actions:
        if normalized is None:
            normalized = normalize_request(text, store, provider=provider)
        generalized = generalize_task(
            result.history_actions,
            params=normalized.params,
            had_risky_step=result.had_risky_step,
        )
        if generalized is not None:
            steps, param_names = generalized
            should_save = True
            if ask_save_task and confirm is not None:
                should_save = confirm(f"Save task for instant replay? ('{normalized.intent}')")
            if should_save:
                vec = embed_text(normalized.intent)
                saved_id = store.save_task(
                    intent=normalized.intent,
                    steps=steps,
                    params=param_names,
                    embedding=vec,
                )
                store.cache_phrase(text, normalized.intent, normalized.params, task_id=saved_id)
                print(f"[MEMORY] Saved task #{saved_id}: {normalized.intent!r} ({len(steps)} steps, params={param_names})")

    return RouteOutcome(
        tier="T3",
        status=result.status,
        message=result.message,
        ai_calls=result.steps,
        saved_task_id=saved_id,
    )
