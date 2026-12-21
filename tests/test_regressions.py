from unittest.mock import Mock, patch
import pytest
import config
from actions.stop import begin_request, generation, request_stop, reset_stop, is_stopped
from brain import router
from brain.instant import match_instant
from brain.agent import _create_run_log_dir
from memory.store import TaskStore
from memory.replay import find_matching_element, replay_task
from screen.capture import UIElement


@pytest.fixture(autouse=True)
def clean():
    reset_stop()
    yield
    reset_stop()


def test_old_recording_cannot_restart():
    ticket = generation()
    request_stop()
    assert not begin_request(ticket)
    assert is_stopped()
    assert begin_request(generation())


@pytest.mark.parametrize("stop", [True, False])
def test_cancel_replay_never_starts_ai(stop):
    store = Mock()
    store.get_cached_phrase.return_value = None
    store.find_similar_task.return_value.task.params = []
    store.find_similar_task.return_value.task.steps = []
    def reject(reason):
        if stop:
            request_stop()
        return False
    with patch.object(router, "match_instant", return_value=None), patch.object(
        router, "normalize_request", return_value=Mock(intent="sample task", params={})
    ), patch.object(router, "embed_text"), patch.object(router, "run_agent") as agent:
        assert router.route_request("example", store, confirm=reject).status == "stopped"
        agent.assert_not_called()
        assert is_stopped() == stop


def test_no_save_skips_learning():
    with patch.object(router, "run_agent", return_value=Mock(status="done", history_actions=[{}])), patch.object(
        router, "normalize_request"
    ) as normalize:
        store = Mock()
        router.route_request("example", store, ask_save_task=False, use_tier2=False)
        normalize.assert_not_called()
        store.save_task.assert_not_called()


def test_window_and_ambiguity():
    target = dict(name="OK", type="Button", window="A")
    el = UIElement(1, "OK", "Button", (1, 2, 3, 4), window_title="B")
    assert find_matching_element(target, [el]) is None
    assert find_matching_element(dict(target, window="B"), [el, el]) is None


def test_preflight_and_duplicate(tmp_path):
    store = TaskStore(tmp_path / "local.db")
    args = ("search web", [{"do": "open_url", "value": "https://example.org/{q}"}], ["q"])
    tid = store.save_task(*args)
    assert tid == store.save_task(*args)
    with patch("actions.executor.open_url") as launch:
        assert replay_task(store.get_task(tid), {}, store).blocked
        launch.assert_not_called()
    store.set_enabled(tid, False)
    assert store.list_tasks(enabled_only=True) == []


def test_private_mode(monkeypatch):
    monkeypatch.setattr(config, "PRIVATE_MODE", True)
    with patch.object(router, "run_agent") as agent:
        assert router.route_request("tell me something", Mock()).status == "blocked"
        assert router.route_request("open example.org", Mock()).status == "blocked"
        agent.assert_not_called()


def test_domain():
    assert match_instant("open example.org.").args["name"] == "example.org"


def test_no_disk_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    assert not _create_run_log_dir("private").exists()


def test_auto_listen_stale_ticket():
    from voice.recorder import PushToTalkRecorder
    recorder = PushToTalkRecorder(Mock())
    ticket = generation()
    request_stop()
    with patch.object(recorder, "_start_recording") as start:
        recorder.listen_once(ticket)
        start.assert_not_called()


def test_stop_during_stt():
    from main import VoicePilotApp
    app = VoicePilotApp(Mock(), Mock(), speaker=Mock())
    def transcribe(audio):
        request_stop()
        return "open example.org", 0.5
    app.stt.transcribe.side_effect = transcribe
    with patch.object(app, "handle_text") as dispatch:
        app.handle_audio(None)
        dispatch.assert_not_called()


def test_ocr_cache():
    from screen import ocr
    from PIL import Image
    cap = Mock(image=Image.new("RGB", (3, 4)))
    with patch.object(ocr, "_last_result", (None, None)), patch.object(ocr, "_get_engine") as engine:
        engine.return_value.return_value = ([],)
        ocr.get_ocr_elements(cap)
        ocr.get_ocr_elements(cap)
        assert engine.return_value.call_count == 1
        cap.image.putpixel((1, 1), (1, 2, 3))
        ocr.get_ocr_elements(cap)
        assert engine.return_value.call_count == 2


def test_drag_stop_releases_at_current_position():
    from actions import executor
    from actions.stop import StoppedError
    def send(flags, *coords):
        if flags & executor._MOUSEEVENTF_LEFTDOWN:
            request_stop()
    with patch.object(executor, "enable_dpi_awareness"), patch.object(
        executor.pyautogui, "position", return_value=(50, 50)
    ), patch.object(executor, "_send_mouse_event", side_effect=send) as mouse:
        with pytest.raises(StoppedError):
            executor.drag(10, 10, 100, 100)
        assert mouse.call_args.args == (executor._MOUSEEVENTF_LEFTUP,)


def test_retry_cancel():
    from actions.stop import StoppedError
    from brain import llm
    def unavailable(*args):
        request_stop()
        raise RuntimeError("429")
    with patch.object(llm, "_available_providers", return_value=["gemini"]), patch.object(
        llm, "_call_gemini", side_effect=unavailable
    ) as call:
        with pytest.raises(StoppedError):
            llm.ask_agent("test", [])
        assert call.call_count == 1


def test_target_freshness_and_negative_origin():
    from PIL import Image
    from screen.capture import ScreenCapture, BlockedWindowError
    from screen.guard import require_target
    cap = ScreenCapture(Image.new("RGB", (100, 100)), 200, 200, 100, 100, -200, 0, "A")
    with patch("screen.guard.get_active_window_title", return_value="A"), patch(
        "screen.guard.capture_screen", return_value=cap
    ) as capture:
        require_target(cap, -100, 100)
        with pytest.raises(BlockedWindowError):
            require_target(cap, 0, 100)
        from dataclasses import replace
        capture.return_value = replace(cap, image=Image.new("RGB", (100, 100), "white"))
        with pytest.raises(BlockedWindowError):
            require_target(cap, -100, 100)


def test_wake_detector_dispatches_only_wake():
    from voice.wake import WakeListener
    app = Mock(_running=False)
    recorder = Mock()
    wake = WakeListener("hello think", recorder, app)
    wake.process = Mock(stdout=["ready", "unrelated", "wake"])
    wake.process.wait.return_value = 0
    wake._watch()
    recorder.listen_once.assert_called_once_with(generation())


def test_private_tts_never_uses_cloud(monkeypatch):
    from voice.tts import Speaker
    monkeypatch.setattr(config, "PRIVATE_MODE", True)
    speaker = Speaker()
    with patch.object(speaker, "_speak_sapi_offline") as local:
        speaker._run_utterance("hello", 1)
        local.assert_called_once_with("hello", 1)


def test_declining_partial_recovery_stops():
    store = Mock()
    task = store.get_task.return_value
    task.enabled = True
    task.steps = [{"do": "open_app", "value": "app"}]
    task.params = []
    with patch.object(router, "normalize_request", return_value=Mock(intent="open profile", params={})), patch.object(
        router, "replay_task", return_value=Mock(success=False, stopped=False, blocked=False, steps_run=1)
    ), patch.object(router, "run_agent") as agent:
        outcome = router.route_request("find profile", store, confirm=lambda _: False)
        assert outcome.status == "stopped"
        agent.assert_not_called()


def test_stale_legacy_task_never_launches():
    task = Mock(params=[], steps=[{"do": "open_app", "value": "app"}, {"do": "type", "value": "hello"}])
    with patch("actions.executor.open_app") as launch:
        assert replay_task(task, {}, Mock()).blocked
        launch.assert_not_called()


def test_private_stt(monkeypatch):
    from voice.stt import WhisperTranscriber
    monkeypatch.setattr(config, "PRIVATE_MODE", True)
    monkeypatch.setattr(config, "GROQ_API_KEY", "fake")
    assert not WhisperTranscriber()._use_groq()
