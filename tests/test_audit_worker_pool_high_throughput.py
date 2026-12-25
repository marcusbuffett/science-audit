"""Tests for headless worker pool MCP stripping, agy acp command building, and S4 config."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.agy_acp_exec import normalize_model_id
from scripts.audit_worker_pool import (
    DEFAULT_CONFIG,
    build_provider_cmd,
    ensure_headless_codex_home,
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
    assert claude_env is None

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
