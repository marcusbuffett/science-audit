#!/usr/bin/env python3
"""Single-turn headless runner for Antigravity (`agy acp`) over stdio JSON-RPC.

Launches `/usr/bin/agy acp` with an authenticated `--gemini-dir` and
`--app-data-dir antigravity-acp`, selects the requested model, executes one
prompt non-interactively with zero MCP servers, and emits a final structured
JSON status line compatible with `scripts/audit_worker_pool.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

DEFAULT_AGY_BIN = "/usr/bin/agy"
DEFAULT_T3_AGY_ROOT = Path.home() / ".t3" / "userdata" / "providers" / "antigravity"
DEFAULT_EXCLUDE_EMAILS = ("mbuffett1@gmail.com",)

QUOTA_TEXT_PATTERNS = (
    "individual quota reached",
    "quota reached",
    "please upgrade your subscription to increase your limits",
    "usage limit reached",
    "quota exceeded",
    "rate limit exceeded",
)


def parse_reset_seconds(text: str) -> int | None:
    """Parse 'Resets in 1h23m45s' / 'Resets in 14m45s' / 'Resets in 3s' into seconds."""
    m = re.search(r"resets?\s+in\s+(?:(\d+)\s*h)?\s*(?:(\d+)\s*m)?\s*(?:(\d+)\s*s)?", text, re.IGNORECASE)
    if not m:
        return None
    h, mins, s = (int(x) if x else 0 for x in m.groups())
    total = h * 3600 + mins * 60 + s
    return total if total > 0 else None


def detect_quota_in_text(text: str) -> tuple[bool, int | None]:
    low = (text or "").lower()
    if any(p in low for p in QUOTA_TEXT_PATTERNS):
        return True, parse_reset_seconds(text)
    return False, None


def dir_emails(gdir: Path) -> set[str]:
    emails: set[str] = set()
    for p in list(gdir.glob("*")) + list((gdir / "antigravity-acp").glob("*")):
        if p.is_file() and p.stat().st_size < 500_000:
            try:
                txt = p.read_text(errors="ignore")
            except OSError:
                continue
            for m in re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", txt):
                emails.add(m.lower())
    return emails


def discover_gemini_dirs(exclude_emails: tuple[str, ...] = DEFAULT_EXCLUDE_EMAILS) -> list[str]:
    if not DEFAULT_T3_AGY_ROOT.is_dir():
        return []
    excl = {e.lower() for e in exclude_emails if e}
    dirs: list[str] = []
    for child in sorted(DEFAULT_T3_AGY_ROOT.iterdir()):
        if child.is_dir() and (child / "antigravity-acp").is_dir():
            if excl and (dir_emails(child) & excl):
                continue
            dirs.append(str(child))
    return dirs


def normalize_model_id(model: str, effort: str) -> str:
    m = (model or "gemini-4-neon").strip()
    eff = (effort or "medium").strip().lower()
    if any(m.endswith(f"-{lvl}") for lvl in ("low", "medium", "high", "xhigh", "max")):
        return m
    if eff in ("low", "medium", "high", "xhigh", "max"):
        return f"{m}-{eff}"
    return f"{m}-medium"


def main() -> int:
    ap = argparse.ArgumentParser(description="Single-turn headless agy acp runner")
    ap.add_argument("--bin", dest="agy_bin", default=DEFAULT_AGY_BIN)
    ap.add_argument("--gemini-dir", default="")
    ap.add_argument("--app-data-dir", default="antigravity-acp")
    ap.add_argument("--model", default="gemini-4-neon")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--cwd", default=os.getcwd())
    ap.add_argument("--timeout", type=int, default=1080)
    ap.add_argument("--prompt-file", default="")
    ap.add_argument("prompt", nargs="?", default="")
    args = ap.parse_args()

    gemini_dir = args.gemini_dir.strip()
    if not gemini_dir:
        found = discover_gemini_dirs()
        if not found:
            print(json.dumps({"is_error": True, "error": "no authenticated agy gemini-dir found"}))
            return 2
        gemini_dir = found[0]

    prompt = args.prompt
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    elif not prompt:
        prompt = sys.stdin.read()
    if not prompt.strip():
        print(json.dumps({"is_error": True, "error": "empty prompt"}))
        return 2

    model_id = normalize_model_id(args.model, args.effort)
    cmd = [
        args.agy_bin,
        "acp",
        "--gemini-dir",
        gemini_dir,
        "--app-data-dir",
        args.app_data_dir,
        "--dangerously-skip-permissions",
    ]

    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=args.cwd,
        bufsize=1,
    )

    stderr_lines: list[str] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            if len(stderr_lines) < 200:
                stderr_lines.append(line.rstrip("\n"))

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    def _terminate_child(*_args: Any) -> None:
        if proc.poll() is None:
            proc.terminate()

    signal.signal(signal.SIGTERM, _terminate_child)
    signal.signal(signal.SIGINT, _terminate_child)

    def send(obj: dict[str, Any]) -> None:
        assert proc.stdin is not None
        proc.stdin.write(json.dumps(obj) + "\n")
        proc.stdin.flush()

    def handle_server_request(msg: dict[str, Any]) -> None:
        method = msg.get("method", "")
        req_id = msg.get("id")
        if req_id is None:
            return
        if method == "session/request_permission":
            options = (msg.get("params") or {}).get("options") or []
            choice_id = None
            for pref in ("allow_always", "allow_once", "allow"):
                for opt in options:
                    if opt.get("kind") == pref or opt.get("optionId") == pref:
                        choice_id = opt.get("optionId")
                        break
                if choice_id:
                    break
            if choice_id is None and options:
                choice_id = options[0].get("optionId")
            send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"outcome": {"outcome": "selected", "optionId": choice_id or "allow_once"}},
                }
            )
        else:
            send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"unsupported: {method}"}})

    collected_text: list[str] = []

    def recv_id(expect_id: int) -> dict[str, Any]:
        assert proc.stdout is not None
        while True:
            if (time.monotonic() - t0) > args.timeout:
                raise TimeoutError(f"agy acp timed out after {args.timeout}s")
            line = proc.stdout.readline()
            if not line:
                rc = proc.poll()
                tail = " | ".join(stderr_lines[-8:])
                raise RuntimeError(f"agy acp EOF (rc={rc}): {tail}")
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "method" in msg and "id" in msg:
                handle_server_request(msg)
                continue
            if msg.get("method") == "session/update":
                upd = (msg.get("params") or {}).get("update") or {}
                if upd.get("sessionUpdate") == "agent_message_chunk":
                    content = upd.get("content") or {}
                    txt = content.get("text")
                    if txt:
                        collected_text.append(txt)
                continue
            if msg.get("id") == expect_id:
                return msg

    exit_code = 0
    summary: dict[str, Any]
    try:
        send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": 1, "clientCapabilities": {}},
            }
        )
        init_resp = recv_id(1)
        if "error" in init_resp:
            raise RuntimeError(f"initialize error: {init_resp['error']}")

        send(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/new",
                "params": {"cwd": args.cwd, "mcpServers": []},
            }
        )
        sess_resp = recv_id(2)
        if "error" in sess_resp:
            raise RuntimeError(f"session/new error: {sess_resp['error']}")
        sid = (sess_resp.get("result") or {}).get("sessionId")
        if not sid:
            raise RuntimeError(f"missing sessionId: {sess_resp}")

        # Select requested model if advertised by server.
        avail = [
            m.get("modelId")
            for m in ((sess_resp.get("result") or {}).get("models") or {}).get("availableModels") or []
        ]
        chosen_model = model_id if (not avail or model_id in avail) else avail[0]
        send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/set_model",
                "params": {"sessionId": sid, "modelId": chosen_model},
            }
        )
        recv_id(3)

        send(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "session/prompt",
                "params": {"sessionId": sid, "prompt": [{"type": "text", "text": prompt}]},
            }
        )
        prompt_resp = recv_id(4)
        if "error" in prompt_resp:
            err = prompt_resp["error"]
            err_msg = json.dumps(err)
            api_status = None
            if "429" in err_msg or "quota" in err_msg.lower() or "rate" in err_msg.lower():
                api_status = 429
            summary = {
                "is_error": True,
                "api_error_status": api_status,
                "error": err_msg,
                "model": chosen_model,
                "duration_sec": round(time.monotonic() - t0, 2),
            }
            exit_code = 1
        else:
            res = prompt_resp.get("result") or {}
            text_out = "".join(collected_text).strip()
            if text_out:
                print(text_out, flush=True)
            is_quota, reset_sec = detect_quota_in_text(text_out)
            if is_quota:
                summary = {
                    "is_error": True,
                    "api_error_status": 429,
                    "error": text_out[-400:],
                    "reset_seconds": reset_sec,
                    "model": chosen_model,
                    "stop_reason": res.get("stopReason"),
                    "usage": res.get("usage"),
                    "duration_sec": round(time.monotonic() - t0, 2),
                }
                exit_code = 1
            else:
                summary = {
                    "is_error": False,
                    "api_error_status": None,
                    "model": chosen_model,
                    "stop_reason": res.get("stopReason"),
                    "usage": res.get("usage"),
                    "duration_sec": round(time.monotonic() - t0, 2),
                }
    except Exception as exc:
        msg = str(exc)
        api_status = 429 if ("429" in msg or "quota" in msg.lower() or "rate limit" in msg.lower()) else None
        summary = {
            "is_error": True,
            "api_error_status": api_status,
            "error": msg,
            "duration_sec": round(time.monotonic() - t0, 2),
        }
        exit_code = 1
    finally:
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=4)
            except Exception:
                proc.kill()
        stderr_thread.join(timeout=1.0)

    print(json.dumps(summary), flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
