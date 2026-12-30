"""Tests for headless worker pool MCP stripping, agy acp command building, and S4 config."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts.agy_acp_exec import detect_quota_in_text, normalize_model_id, parse_reset_seconds
from scripts.audit_worker_pool import (
    DEFAULT_CONFIG,
    build_provider_cmd,
    discover_agy_gemini_dirs,
    ensure_headless_codex_home,
    quota_reset_seconds,
)


@pytest.fixture(autouse=True)
def isolated_state(tmp_path: Path, monkeypatch) -> None:
    """ensure_headless_codex_home() writes files a running worker pool reads."""
    monkeypatch.setattr(
        "scripts.audit_worker_pool.CODEX_HEADLESS_HOME", tmp_path / "worker_pool" / "codex_home"
    )


def test_normalize_model_id() -> None:
    assert normalize_model_id("gemini-4-neon", "medium") == "gemini-4-neon-medium"
    assert normalize_model_id("gemini-4-neon-high", "low") == "gemini-4-neon-high"
    assert normalize_model_id("gemini-4-neon", "unknown") == "gemini-4-neon-medium"


def test_codex_headless_home_has_no_mcps_or_plugins() -> None:
    home = ensure_headless_codex_home()
    cfg = (home / "config.toml").read_text(encoding="utf-8")
    assert "[mcp_servers" not in cfg
    assert "[plugins" not in cfg
    assert 'model_provider = "openai-http"' in cfg


def test_build_provider_cmd_strips_mcps_and_routes_agy_acp() -> None:
    claude_cmd, claude_env = build_provider_cmd(
        "claude",
        {"bin": "/bin/claude", "model": "claude-sonnet-5-5", "effort": "medium"},
        "hello",
    )
    assert "--strict-mcp-config" in claude_cmd
    assert '{"mcpServers":{}}' in claude_cmd
    assert claude_env is not None and claude_env["FORCE_PROMPT_CACHING_5M"] == "1"

    codex_cmd, codex_env = build_provider_cmd(
        "codex",
        {"bin": "/bin/codex", "model": "gpt-6.3-astra", "effort": "medium"},
        "hello",
    )
    assert codex_cmd[1] == "exec"
    assert codex_env is not None
    assert codex_env["CODEX_HOME"].endswith("worker_pool/codex_home")

    agy_cmd, agy_env = build_provider_cmd(
        "agy",
        {
            "bin": "/usr/bin/agy",
            "model": "gemini-4-neon",
            "effort": "medium",
            "gemini_dirs": ["/tmp/gdir1", "/tmp/gdir2"],
        },
        "hello",
        timeout_sec=300,
    )
    assert agy_cmd[1].endswith("scripts/agy_acp_exec.py")
    assert "--gemini-dir" in agy_cmd
    assert agy_cmd[agy_cmd.index("--gemini-dir") + 1] in ("/tmp/gdir1", "/tmp/gdir2")
    assert agy_env is None


def test_default_config_includes_s4_and_s5_stages() -> None:
    assert "s4_target" in DEFAULT_CONFIG
    assert "s4_providers" in DEFAULT_CONFIG
    assert DEFAULT_CONFIG["s5_target"] == 2
    assert "codex" in DEFAULT_CONFIG["s5_providers"]
    assert "agy" in DEFAULT_CONFIG["s5_providers"]
    assert DEFAULT_CONFIG["s1_prestigious_only"] is False


def test_agy_quota_banner_and_reset_parsing() -> None:
    banner = "⚠ Individual quota reached. Please upgrade your subscription to increase your limits. Resets in 23m20s."
    is_q, reset_s = detect_quota_in_text(banner)
    assert is_q is True
    assert reset_s == 23 * 60 + 20
    assert parse_reset_seconds("Resets in 1h5m3s.") == 3903
    assert parse_reset_seconds("Resets in 3s.") == 3
    assert detect_quota_in_text("Normal forensic audit summary: 429 nm peak")[0] is False


def test_discover_agy_dirs_excludes_main_t3_account(tmp_path: Path, monkeypatch) -> None:
    d_main = tmp_path / "main_dir"
    (d_main / "antigravity-acp").mkdir(parents=True)
    (d_main / "profile.json").write_text('{"email": "mbuffett1@gmail.com"}', encoding="utf-8")

    d_sec = tmp_path / "sec_dir"
    (d_sec / "antigravity-acp").mkdir(parents=True)
    (d_sec / "profile.json").write_text('{"email": "me@mbuffett.com"}', encoding="utf-8")

    monkeypatch.setattr("scripts.audit_worker_pool.T3_AGY_ROOT", tmp_path)
    dirs = discover_agy_gemini_dirs()
    assert dirs == [str(d_sec)]


def test_quota_reset_parses_codex_and_claude_messages() -> None:
    now = datetime(2026, 12, 20, 2, 35, tzinfo=timezone.utc)
    assert quota_reset_seconds(
        "You've hit your weekly limit · resets Dec 24, 10am (UTC) · out of usage credits", now
    ) == timedelta(days=4, hours=7, minutes=25).total_seconds()
    assert quota_reset_seconds("limit · resets 1:30am (UTC)", now) == timedelta(hours=22, minutes=55).total_seconds()

    local = datetime(2026, 12, 25, 4, 33).astimezone()
    message = "You’ve hit your usage limit. Visit https://x.test or try again at Dec 27th, 2026 4:33 AM."
    assert quota_reset_seconds(message, local) == timedelta(days=2).total_seconds()
    assert quota_reset_seconds(message, local + timedelta(days=3)) is None
    assert quota_reset_seconds("rate limit exceeded", now) is None
