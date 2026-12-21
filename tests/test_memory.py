"""Unit tests for Phase 4 Tier 2 learning, SQLite storage, matching, and self-repair."""

from pathlib import Path
from unittest.mock import patch

from brain.normalizer import generalize_task
from memory.replay import fill_params, find_matching_element, replay_task
from memory.store import TaskStore, cosine_similarity
from screen.capture import UIElement


def test_store_save_match_and_auto_disable(tmp_path: Path) -> None:
    store = TaskStore(db_path=tmp_path / "test.db")
    tid = store.save_task(
        intent="play something on youtube",
        params=["query"],
        steps=[{"do": "open_url", "value": "https://www.youtube.com/results?search_query={query}"}],
        embedding=[1.0, 0.0, 0.0],
    )
    assert tid > 0
    assert len(store.list_tasks()) == 1

    # High similarity hit (>= 0.90)
    hit = store.find_similar_task([0.98, 0.1, 0.0])
    assert hit is not None
    assert hit.confidence == "high"
    assert hit.task.id == tid

    # Uncertain hit (0.78 .. 0.90)
    mid = store.find_similar_task([0.85, 0.52, 0.0])
    assert mid is not None
    assert mid.confidence == "uncertain"

    # Too vague / unrelated (< 0.78) -> no match
    assert store.find_similar_task([0.70, 0.71, 0.0]) is None
    assert store.find_similar_task([0.0, 1.0, 0.0]) is None

    # Phrase cache
    store.cache_phrase("YouTube pe lofi chalao", "play something on youtube", {"query": "lofi"}, task_id=tid)
    cached = store.get_cached_phrase("youtube pe lofi chalao!")
    assert cached is not None
    assert cached.task_id == tid
    assert cached.params == {"query": "lofi"}

    # Success counter
    store.record_success(tid)
    assert store.get_task(tid).used == 1

    # Auto-disable after 3 failures
    assert store.record_failure(tid) is False
    assert store.record_failure(tid) is False
    assert store.record_failure(tid) is True
    assert store.get_task(tid).enabled is False
    assert store.list_tasks(enabled_only=True) == []


def test_update_step_target_for_self_repair(tmp_path: Path) -> None:
    store = TaskStore(db_path=tmp_path / "repair.db")
    tid = store.save_task(
        intent="open search",
        steps=[{"do": "click", "target": {"name": "Old Search", "type": "Edit", "window": "App"}}],
    )
    ok = store.update_step_target(tid, 0, {"name": "New Search Box", "type": "Edit", "window": "App"})
    assert ok is True
    assert store.versions(tid)[0][0]["target"]["name"] == "Old Search"
    task = store.get_task(tid)
    assert task.steps[0]["target"]["name"] == "New Search Box"


def test_generalize_task_strips_coords_and_parameterizes() -> None:
    trace = [
        {"tool": "open_url", "args": {"url": "https://www.youtube.com"}, "result": "Opened URL."},
        {
            "tool": "click_element",
            "args": {"id": 5},
            "target": {"name": "Search", "type": "Edit", "window": "YouTube"},
            "result": "Clicked [5].",
        },
        {"tool": "type_text", "args": {"text": "lofi music", "press_enter": True}, "result": "Typed."},
        {"tool": "click", "args": {"x": 200, "y": 300}, "result": "Clicked raw pixel."},
        {"tool": "done", "args": {"summary": "Done."}, "result": "Done."},
    ]
    assert generalize_task(trace, params={"query": "lofi music"}) is None
    trace.pop(3)
    out = generalize_task(trace, params={"query": "lofi music"}, had_risky_step=False)
    assert out is not None
    steps, param_names = out
    assert param_names == ["query"]
    assert len(steps) == 3
    assert steps[1] == {"do": "click", "target": {"name": "Search", "type": "Edit", "window": "YouTube"}}
    assert steps[2] == {"do": "type", "value": "{query}", "press_enter": True}


def test_generalize_task_preserves_consecutive_clicks() -> None:
    trace = [
        {"tool": "click_element", "args": {"id": 1}, "target": {"name": "Yugal", "type": "Text", "window": "Chrome"}, "result": "Clicked."},
        {"tool": "click_element", "args": {"id": 2}, "target": {"name": "Yugal", "type": "Text", "window": "Chrome"}, "result": "Clicked."},
        {"tool": "click_element", "args": {"id": 3}, "target": {"name": "Yugal", "type": "Text", "window": "Chrome"}, "result": "Clicked."},
    ]
    steps, _params = generalize_task(trace, had_risky_step=False)
    assert len(steps) == 3


def test_generalize_task_refuses_risky_or_password_tasks() -> None:
    safe_trace = [{"tool": "open_app", "args": {"name": "Calculator"}, "result": "Launched."}]
    assert generalize_task(safe_trace, had_risky_step=True) is None

    pw_trace = [
        {
            "tool": "click_element",
            "args": {"id": 2},
            "target": {"name": "Password field", "type": "Edit", "window": "Login"},
            "result": "Clicked.",
        }
    ]
    assert generalize_task(pw_trace, had_risky_step=False) is None


def test_find_matching_element_survives_window_move() -> None:
    # Target moved from (100, 100) to (900, 500) — still matches by name & type!
    live = [
        UIElement(id=1, name="Home", control_type="Button", bbox_orig=(50, 50, 120, 90)),
        UIElement(id=2, name="Search", control_type="Edit", bbox_orig=(900, 500, 1300, 540), window_title="YouTube"),
    ]
    found = find_matching_element({"name": "Search", "type": "Edit", "window": "YouTube"}, live)
    assert found is not None
    assert found.id == 2
    assert found.center_orig == (1100, 520)


def test_replay_executes_parameterized_steps_without_ai(tmp_path: Path) -> None:
    store = TaskStore(db_path=tmp_path / "replay.db")
    tid = store.save_task(
        intent="search youtube",
        params=["query"],
        steps=[
            {"do": "open_url", "value": "https://www.youtube.com/results?search_query={query}"},
            {"do": "wait", "seconds": 0.1},
        ],
    )
    task = store.get_task(tid)
    assert fill_params("hi {query}", {"query": "Arijit Singh"}) == "hi Arijit Singh"

    with patch("memory.replay.settle"), patch("actions.executor.open_url") as mock_url, patch("actions.executor.wait"):
        res = replay_task(task, params={"query": "Arijit Singh"}, store=store, allow_ai_repair=False)
        assert res.success is True
        assert res.ai_repairs == 0
        mock_url.assert_called_once_with(
            "https://www.youtube.com/results?search_query=Arijit Singh",
            prefer_chrome=True,
        )
    assert store.get_task(tid).used == 1


def test_cosine_similarity_bounds() -> None:
    assert abs(cosine_similarity([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-6
    assert abs(cosine_similarity([1.0, 0.0], [0.0, 1.0])) < 1e-6
    assert cosine_similarity([], [1.0]) == 0.0
