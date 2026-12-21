"""Unit tests for the minimal, zero-hardcoding Tier 1 fast path."""

import pytest

from brain.instant import match_instant


@pytest.fixture(autouse=True)
def app_catalog(monkeypatch):
    installed = {"chrome", "notepad", "calculator", "settings"}
    monkeypatch.setattr("actions.executor.is_known_launch_target", installed.__contains__)


@pytest.mark.parametrize("phrase", ["stop", "ruko", "bas", "ruk jao", "cancel"])
def test_emergency_stop_matches_instantly(phrase: str) -> None:
    match = match_instant(phrase)
    assert match is not None
    assert match.name == "stop"


@pytest.mark.parametrize(
    ("phrase", "expected_app"),
    [
        ("Chrome kholo", "chrome"),
        ("open Chrome", "chrome"),
        ("notepad kholo", "notepad"),
        ("open calculator", "calculator"),
        ("open settings", "settings"),
    ],
)
def test_verified_installed_apps_launch_via_tier1(phrase: str, expected_app: str) -> None:
    match = match_instant(phrase)
    assert match is not None
    assert match.name == "open_app"
    assert match.args["name"] == expected_app


@pytest.mark.parametrize(
    "phrase",
    [
        "Open Chrome and search for shoes",
        "Chrome kholo aur YouTube pe lofi music chalao",
        "Open camera and click a photo",
        "open my connected wifi",
        "open orange chrome profile",
        "my connected wifi kholo",
        "close this tab",
        "scroll down",
        "open display settings",
    ],
)
def test_everything_else_goes_to_tier2_or_tier3(phrase: str) -> None:
    assert match_instant(phrase) is None, f"{phrase!r} should go dynamically to Tier 2/3, not hardcoded Tier 1"
