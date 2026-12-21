import asyncio
from unittest.mock import Mock, patch
import av
import numpy as np
import pytest
import config
from brain.session import Conversation, Lifecycle, Metrics
from brain.agent import verify_goal, repeats_attempt, _execute_tool
from brain.llm import ToolCall
from memory.store import TaskStore
from screen.guard import require_identity, BlockedWindowError
from voice.tts import Speaker


def test_lifecycle():
    flow = Lifecycle()
    with pytest.raises(ValueError):
        flow.move("executing")
    for phase in ("planning", "confirming", "executing", "paused", "verifying"):
        flow.move(phase)
    assert flow.state == "paused"
    flow.resume()
    assert flow.state == "verifying"
    flow.move("done")
    assert flow.elapsed >= 0
    assert "RAM" in Metrics().sample()


def test_conversation_expiry():
    memory = Conversation()
    with patch("brain.session.time.monotonic", return_value=0):
        for i in range(8):
            memory.remember(3, str(i), "ok")
        assert len(memory.recent(3)) == 4
        assert not memory.recent(4)
    with patch("brain.session.time.monotonic", return_value=121):
        assert not memory.recent(3)


def test_identity_rejects_same_title():
    with patch("screen.guard.require_window"), patch("screen.guard.process_path", return_value="different"):
        with pytest.raises(BlockedWindowError):
            require_identity({"process": "expected", "window": "App"})


def test_version_restore_and_duplicate_cleanup(tmp_path):
    store = TaskStore(tmp_path / "test.db")
    steps = [{"do": "click", "target": {"name": "A"}}]
    one = store.save_task("same", steps)
    store.update_step_target(one, 0, {"name": "B"})
    store.restore_version(one, 0)
    assert store.get_task(one).steps == steps
    assert store.versions(one)[0][0]["target"]["name"] == "B"
    store.set_enabled(one, False)
    two = store.save_task("same", steps)
    store.set_enabled(one, True)
    store.cache_phrase("example", "same", {}, one)
    assert store.consolidate() == 1
    assert store.get_cached_phrase("example").task_id == two
    assert store.consolidate() == 0


def test_review_unclassified_action():
    with patch("actions.executor.type_text") as writer:
        assert _execute_tool(ToolCall("type_text", {"text": "test"}), Mock(), {}, lambda _: False)[1] == "stopped"
        writer.assert_not_called()


def test_no_repeat():
    assert repeats_attempt(ToolCall("type_text", {"text": "abc"}), [{"do": "type"}], {})
    assert repeats_attempt(ToolCall("click"), [{"do": "click"}], {})
    assert not repeats_attempt(ToolCall("done"), [{"do": "click"}], {})


def test_read_only_verifier():
    with patch("brain.agent._observe", return_value=(Mock(), [], b"jpeg", "visible")), patch(
        "brain.agent.require_window"
    ), patch("brain.agent.ask_agent") as ask:
        ask.return_value.tool_calls = [ToolCall("click")]
        assert not verify_goal("goal", None, None)
        ask.return_value.tool_calls = [ToolCall("done", {"summary": "Expected title visible"})]
        assert verify_goal("goal", None, None)


def test_live_decoder_and_cache():
    codec = av.CodecContext.create("libmp3lame", "w")
    codec.sample_rate = 24000
    codec.layout = "mono"
    codec.format = "s16p"
    frame = av.AudioFrame.from_ndarray(np.zeros((1, 12000), dtype=np.int16), format="s16p", layout="mono")
    frame.sample_rate = 24000
    raw = b"".join(bytes(p) for p in codec.encode(frame) + codec.encode(None))
    speaker = Speaker()
    with patch("edge_tts.Communicate") as comm, patch("sounddevice.RawOutputStream") as output:
        async def chunks():
            yield {"type": "audio", "data": raw[:len(raw)//2]}
            assert output.return_value.write.called
            yield {"type": "audio", "data": raw[len(raw)//2:]}
        comm.return_value.stream = chunks
        asyncio.run(speaker._stream("test", 0))
        asyncio.run(speaker._stream("test", 0))
        assert comm.call_count == 1
        assert output.return_value.close.call_count == 2


def test_preferences(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    config.save_settings({"voice": "test", "window": True, "ignored": 42})
    assert config.load_settings() == {"voice": "test", "window": True}


def test_agent_loop_with_independent_verification():
    from brain import agent
    from brain.llm import LLMResponse
    from PIL import Image
    def response(call):
        return LLMResponse("", [call], 1, 1, "mock", "mock", 0)
    replies = [response(ToolCall("type_text", {"text":"ok"})),
               response(ToolCall("done", {"summary":"typed"})),
               response(ToolCall("ask_user", {"question":"unclear"}))]
    cap = Mock(window_title="editor", hwnd=1, image=Image.new("RGB", (50,50)))
    with patch.object(agent, "_observe", return_value=(cap, [], b"jpeg", "editor")), patch.object(
        agent, "ask_agent", side_effect=replies
    ), patch.object(agent, "require_window"), patch.object(agent, "process_path", return_value="editor.exe"), patch.object(
        agent, "settle"
    ), patch("actions.executor.type_text") as writer:
        result = agent.run_agent("type ok", confirm=lambda _: True)
        assert result.status == "blocked"
        writer.assert_called_once_with("ok")


def test_replay_failed_verification_does_not_mark_success():
    from memory.replay import replay_task
    task = Mock(params=[], steps=[{"do": "open_app", "value": "test"}])
    store = Mock()
    with patch("memory.replay.settle"), patch("actions.executor.open_app", return_value=True):
        result = replay_task(task, {}, store, confirm=Mock(side_effect=[True, False]), review=True)
        assert result.blocked
        store.record_success.assert_not_called()


def test_concurrent_update_cancels_confirmation():
    from main import VoicePilotApp
    app = VoicePilotApp(Mock(), Mock(), speaker=Mock())
    app.lifecycle.move("planning")
    app._running = True
    app.cancel_prompt = Mock()
    def answer(reason):
        app.handle_text("change that")
        return True
    app._confirm = answer
    assert not app._confirm_with_voice("test")
    app.cancel_prompt.assert_called_once()
    assert app._corrections.get_nowait() == "change that"
