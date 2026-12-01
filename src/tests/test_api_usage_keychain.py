"""macOS Keychain fallback for the OAuth token."""

import json
import subprocess
from pathlib import Path

from claude_monitor.output import api_usage


def _fake_run(stdout: str):
    def run(cmd, **kwargs):
        assert cmd[:2] == ["security", "find-generic-password"]
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    return run


def test_keychain_used_on_macos_when_file_missing(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.setattr(api_usage.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(api_usage.sys, "platform", "darwin")
    payload = json.dumps({"claudeAiOauth": {"accessToken": "kc-token"}})
    monkeypatch.setattr(api_usage.subprocess, "run", _fake_run(payload))
    assert api_usage.read_oauth_token() == "kc-token"


def test_file_wins_over_keychain(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.setattr(api_usage.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(api_usage.sys, "platform", "darwin")
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / ".credentials.json").write_text(
        json.dumps({"claudeAiOauth": {"accessToken": "file-token"}})
    )
    monkeypatch.setattr(api_usage.subprocess, "run", _fake_run("{}"))
    assert api_usage.read_oauth_token() == "file-token"


def test_keychain_not_used_off_macos(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.setattr(api_usage.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(api_usage.sys, "platform", "linux")

    def boom(*a, **k):
        raise AssertionError("security must not run off macOS")

    monkeypatch.setattr(api_usage.subprocess, "run", boom)
    assert api_usage.read_oauth_token() is None


def test_keychain_failure_returns_none(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.setattr(api_usage.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(api_usage.sys, "platform", "darwin")

    def fail(cmd, **kwargs):
        raise subprocess.CalledProcessError(44, cmd)

    monkeypatch.setattr(api_usage.subprocess, "run", fail)
    assert api_usage.read_oauth_token() is None
