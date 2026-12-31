#!/usr/bin/env python3
"""Multi-provider headless warm worker pool supervisor for Audit Science.

Maintains warm pools of single-hit Stage-1 auditors and single-finding Stage-2
cross-model verifiers with:
  - Zero T3 sidebar pollution & zero parent-thread wakeups
  - Native support for Claude (`claude -p`), Codex (`codex exec`, e.g. gpt-6.3-astra),
    and Antigravity (`agy -p`, e.g. gemini-4-neon)
  - Live hot-scaling (`scale --s1 N --s2 M`) with no restart needed
  - Per-provider circuit breaker / quota backoff (e.g., Codex usage-limit or 429s)
  - Hardware RAM guardrail (`/proc/meminfo` MemAvailable) so scaling to 50–100+
    workers never OOMs the host
  - Strict cross-model separation & validated DB writes via `scripts/audit_queue_cli.py`
  - Automatic `/tmp/pool_*` scratch directory cleanup and stale lease recovery

Usage:
  audit_worker_pool.py run --s1 2 --s2 2 [--max-tasks 0]
  audit_worker_pool.py scale --s1 10 --s2 5
  audit_worker_pool.py status
  audit_worker_pool.py stop
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
VENV_PY = Path.home() / ".local" / "share" / "science-audit-scanner" / "venv" / "bin" / "python"
PYTHON_BIN = str(VENV_PY if VENV_PY.exists() else Path(sys.executable))
QUEUE_CLI = str(REPO_ROOT / "scripts" / "audit_queue_cli.py")
AGY_ACP_EXEC = str(REPO_ROOT / "scripts" / "agy_acp_exec.py")

STATE_DIR = REPO_ROOT / "data_tmp" / "worker_pool"
CONFIG_PATH = STATE_DIR / "config.json"
STATE_PATH = STATE_DIR / "state.json"
PID_PATH = STATE_DIR / "daemon.pid"
LOG_PATH = STATE_DIR / "events.jsonl"
WORKER_LOG_DIR = STATE_DIR / "logs"
CODEX_HEADLESS_HOME = STATE_DIR / "codex_home"
T3_AGY_ROOT = Path.home() / ".t3" / "userdata" / "providers" / "antigravity"

_AGY_DIR_RR = 0


DEFAULT_AGY_EXCLUDE_EMAILS = ("mbuffett1@gmail.com",)


def _agy_dir_emails(gdir: Path) -> set[str]:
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


def discover_agy_gemini_dirs(exclude_emails: tuple[str, ...] = DEFAULT_AGY_EXCLUDE_EMAILS) -> list[str]:
    if not T3_AGY_ROOT.is_dir():
        return []
    excl = {e.lower() for e in exclude_emails if e}
    dirs: list[str] = []
    for p in sorted(T3_AGY_ROOT.iterdir()):
        if p.is_dir() and (p / "antigravity-acp").is_dir():
            if excl and (_agy_dir_emails(p) & excl):
                continue
            dirs.append(str(p))
    return dirs


def release_failed_worker_lease(stage: str, worker_id: str) -> None:
    """Immediately release any DB lease left behind by a failed/rate-limited worker."""
    if stage not in ("s1", "s5"):
        return
    try:
        sys.path.insert(0, str(REPO_ROOT))
        from scripts.audit_db import connect

        with connect() as conn, conn.cursor() as cur:
            if stage == "s1":
                cur.execute(
                    """
                    UPDATE scanner_hits
                    SET status = 'new', claimed_by = NULL, claimed_at = NULL
                    WHERE status = 'under_review' AND claimed_by = %s
                    """,
                    (worker_id,),
                )
            elif stage == "s5":
                cur.execute(
                    """
                    UPDATE grade_s_candidates
                    SET impact_signals = impact_signals - 'discovery_lease'
                    WHERE impact_signals->'discovery_lease'->>'worker' = %s
                      AND impact_signals ? 'discovery_lease'
                      AND NOT COALESCE((impact_signals->>'discovery_done')::boolean, FALSE)
                    """,
                    (worker_id,),
                )
            conn.commit()
    except Exception:
        pass


def ensure_headless_codex_home() -> Path:
    """Create a minimal CODEX_HOME with auth.json symlinked and zero MCP servers/plugins."""
    CODEX_HEADLESS_HOME.mkdir(parents=True, exist_ok=True)
    src_auth = Path.home() / ".codex" / "auth.json"
    dst_auth = CODEX_HEADLESS_HOME / "auth.json"
    if src_auth.exists() and not dst_auth.exists():
        dst_auth.symlink_to(src_auth)
    cfg_path = CODEX_HEADLESS_HOME / "config.toml"
    cfg_text = (
        'approval_policy = "never"\n'
        'sandbox_mode = "danger-full-access"\n'
        'model = "gpt-6.3-astra"\n'
        'model_reasoning_effort = "medium"\n'
        'model_provider = "openai-http"\n\n'
        "[model_providers.openai-http]\n"
        'name = "OpenAI"\n'
        "requires_openai_auth = true\n"
        "supports_websockets = false\n\n"
        "[features]\n"
        "js_repl = false\n"
    )
    if not cfg_path.exists() or cfg_path.read_text(encoding="utf-8") != cfg_text:
        cfg_path.write_text(cfg_text, encoding="utf-8")
    return CODEX_HEADLESS_HOME

# Default provider registry (ordered by preference per stage).
DEFAULT_PROVIDERS: dict[str, dict[str, Any]] = {
    "claude": {
        "bin": shutil.which("claude") or str(Path.home() / ".bun" / "bin" / "claude"),
        "model": "claude-sonnet-5-5",
        "effort": "medium",
        "family": "anthropic",
        "enabled": True,
        "max_concurrency": 40,
    },
    "codex": {
        "bin": shutil.which("codex") or str(Path.home() / ".bun" / "bin" / "codex"),
        "model": "gpt-6.3-astra",
        "effort": "medium",
        "family": "openai",
        "enabled": True,
        "max_concurrency": 40,
    },
    "agy": {
        "bin": shutil.which("agy") or "/usr/bin/agy",
        "model": "gemini-4-neon",
        "effort": "medium",
        "family": "google",
        "enabled": True,
        "max_concurrency": 40,
    },
}

S1_LANES: tuple[str, ...] = ("high_impact", "open_data_precision")
DEFAULT_S1_LANE_WEIGHTS: dict[str, float] = {
    "high_impact": 0.55,
    "open_data_precision": 0.45,
}


def allocate_s1_lane_slots(
    batch_size: int,
    lane_weights: dict[str, Any] | None = None,
    active_by_lane: dict[str, int] | None = None,
) -> dict[str, int]:
    """Allocate `batch_size` S1 slots proportionally across configured lanes,
    accounting for currently active S1 slots so steady-state replenishment
    preserves the target weight mix without starving any lane.
    """
    if batch_size <= 0:
        return {lane: 0 for lane in S1_LANES}
    raw = lane_weights if isinstance(lane_weights, dict) else DEFAULT_S1_LANE_WEIGHTS
    pos_weights: dict[str, float] = {}
    for lane in S1_LANES:
        try:
            w = float(raw.get(lane, 0.0))
        except (TypeError, ValueError):
            w = 0.0
        if w > 0.0:
            pos_weights[lane] = w
    if not pos_weights:
        pos_weights = dict(DEFAULT_S1_LANE_WEIGHTS)
    total_w = sum(pos_weights.values())
    norm_weights = {lane: w / total_w for lane, w in pos_weights.items()}

    active = {lane: max(0, int((active_by_lane or {}).get(lane, 0))) for lane in norm_weights}
    alloc = {lane: 0 for lane in S1_LANES}
    total_after = sum(active.values()) + batch_size
    lane_order = list(norm_weights.keys())

    for _ in range(batch_size):
        best_lane = max(
            lane_order,
            key=lambda lane: (
                total_after * norm_weights[lane] - (active[lane] + alloc[lane]),
                norm_weights[lane],
                -S1_LANES.index(lane),
            ),
        )
        alloc[best_lane] += 1
    return alloc


DEFAULT_CONFIG: dict[str, Any] = {
    "s1_target": 2,
    "s2_target": 2,
    "s4_target": 0,
    "s5_target": 2,
    "s1_providers": ["codex", "agy", "claude"],
    "s2_providers": ["claude", "codex", "agy"],
    "s4_providers": ["codex", "agy"],
    "s5_providers": ["codex", "agy"],
    "s1_timeout_sec": 1080,  # 18 min per single-hit audit
    "s2_timeout_sec": 1200,  # 20 min per single-finding CMV
    "s4_timeout_sec": 600,   # 10 min per single-finding explainer backfill
    "s5_timeout_sec": 1500,  # 25 min per open-ended Discovery Flywheel audit
    "min_free_ram_gb": 5.0,
    "poll_interval_sec": 2.0,
    "s1_lanes_enabled": True,
    "s1_lane_weights": dict(DEFAULT_S1_LANE_WEIGHTS),
    "s1_prestigious_only": False,
    "s1_min_cites": 0,
    "s1_min_expected_impact": 0.0,
    "s1_rules": [],
    "s1_codex_model": "",
    "s1_codex_effort": "",
    "s1_fallback_rules": [],
    "s1_fallback_prestigious_only": False,
    "s1_prescreen_enabled": False,
    "s1_prescreen_image_only": True,
    "s1_prescreen_providers": ["codex"],
    "s1_prescreen_model": "gpt-6.1-terra",
    "s1_prescreen_effort": "low",
    "s1_prescreen_threshold": 0.90,
    "s1_prescreen_skip_rules": [
        "batch_v14/misidentified_cell_line_claim",
        "batch_v14/mouse_wrong_gene_primer_or_shrna",
        "batch_v3/wrong_gene_primers",
        "batch_v3/wrong_gene_knockdown",
        "batch_v8/volatile_rand_formula",
    ],
    "providers": DEFAULT_PROVIDERS,
}

IMAGE_PRESCREEN_RULES = frozenset(
    {
        "batch_v21/asift_stretched_reuse",
        "batch_v21/blurred_or_noisy_reuse",
        "batch_v21/partial_edit_and_liquify_tampering",
        "batch_v21/perspective_and_specimen_rephoto",
        "batch_v21/single_band_blot_reuse",
        "batch_v21/small_patch_cross_panel_clone",
        "batch_v21/stain_lut_invariant_reuse",
        "batch_v12/mirror_affine_overlap",
        "batch_v12/scale_bar_conflict",
        "batch_v13/blot_rank_ecc_reuse",
        "batch_v3/sift_overlap",
        "batch_v3/sub_band_clone",
        "batch_v16/supp_pdf_sift_overlap",
        "batch_v17/cross_paper_image_reuse",
    }
)

RATE_LIMIT_PATTERNS = (
    "individual quota reached",
    "quota reached",
    "usage limit",
    "rate limit",
    "429",
    "too many requests",
    "quota exceeded",
    "overloaded",
    "capacity",
)
MAX_QUOTA_COOLDOWN_SEC = 18000.0
QUOTA_POLL_INTERVAL_SEC = 180.0
AI_QUOTA_BIN = shutil.which("ai-quota") or str(Path.home() / ".local" / "bin" / "ai-quota")
QUEUE_CLI_TIMEOUT_SEC = 30
IDLE_CLAIM_BACKOFF_MAX_SEC = 60.0
AUTH_ERROR_PATTERNS = (
    "authentication failed",
    "authentication interrupted",
    "not logged in",
    "unauthorized",
    "invalid api key",
)


def quota_reset_seconds(text: str, now: datetime) -> float | None:
    m = re.search(
        r"(?:try again at|resets(?: at)?)\s+"
        r"(?:(?P<mon>[A-Z][a-z]{2})[a-z]*\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?,?\s+(?:(?P<year>\d{4}),?\s+)?(?:at\s+)?)?"
        r"(?P<hour>\d{1,2})(?::(?P<min>\d{2}))?\s*(?P<ap>[ap]m)\b(?P<utc>\s*\(UTC\))?",
        text,
        re.IGNORECASE,
    )
    if not m:
        return None
    base = now.astimezone(timezone.utc) if m["utc"] else now.astimezone()
    try:
        reset = base.replace(
            hour=int(m["hour"]) % 12 + (12 if m["ap"].lower() == "pm" else 0),
            minute=int(m["min"] or 0),
            second=0,
            microsecond=0,
        )
        if m["mon"]:
            month = datetime.strptime(m["mon"].title(), "%b").month
            reset = reset.replace(year=int(m["year"] or base.year), month=month, day=int(m["day"]))
            if not m["year"] and reset < base - timedelta(days=180):
                reset = reset.replace(year=base.year + 1)
        elif reset <= base:
            reset += timedelta(days=1)
    except ValueError:
        return None
    seconds = (reset - base).total_seconds()
    return seconds if seconds > 0 else None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def available_ram_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    except OSError:
        pass
    return 16.0


def load_config() -> dict[str, Any]:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    WORKER_LOG_DIR.mkdir(parents=True, exist_ok=True)
    if not CONFIG_PATH.exists():
        CONFIG_PATH.write_text(json.dumps(DEFAULT_CONFIG, indent=2) + "\n")
        return json.loads(json.dumps(DEFAULT_CONFIG))
    cfg = json.loads(CONFIG_PATH.read_text())
    merged = json.loads(json.dumps(DEFAULT_CONFIG))
    merged.update({k: v for k, v in cfg.items() if k != "providers"})
    if isinstance(cfg.get("providers"), dict):
        for pname, pcfg in cfg["providers"].items():
            if pname in merged["providers"]:
                merged["providers"][pname].update(pcfg)
            else:
                merged["providers"][pname] = pcfg
    return merged


def append_event(event: dict[str, Any]) -> None:
    event = {"ts": utc_now(), **event}
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, default=str) + "\n")


def run_queue_cli(cli_args: list[str], timeout: int = QUEUE_CLI_TIMEOUT_SEC) -> tuple[int, dict[str, Any]]:
    env = {**os.environ, "PGOPTIONS": f"-c statement_timeout={max(1, timeout - 5) * 1000}"}
    try:
        proc = subprocess.run(
            [PYTHON_BIN, QUEUE_CLI, *cli_args],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return 124, {"error": f"queue CLI timed out after {timeout}s"}
    out = (proc.stdout or "").strip()
    try:
        data = json.loads(out) if out else {}
    except json.JSONDecodeError:
        data = {"raw_stdout": out[-500:], "raw_stderr": (proc.stderr or "")[-500:]}
    return proc.returncode, data


# ---------------------------------------------------------------------------
# Prompt builders (single-hit S1 & single-finding S2)
# ---------------------------------------------------------------------------


def build_s1_prompt(worker_id: str, model: str, hit: dict[str, Any], scratch_dir: Path) -> str:
    hit_id = hit["id"]
    payload_path = scratch_dir / "promote_payload.json"
    hit_file = scratch_dir / "claimed_hit.json"
    hit_file.write_text(json.dumps(hit, indent=2, default=str), encoding="utf-8")
    compact_meta = {
        "id": hit_id,
        "paper_id": hit.get("paper_id"),
        "scanner_name": hit.get("scanner_name"),
        "score": hit.get("score"),
        "summary": str(hit.get("summary") or "")[:300],
        "journal": hit.get("journal"),
        "citations": hit.get("citations"),
        "is_prestigious_venue": hit.get("is_prestigious_venue"),
    }
    sibling_note = ""
    if hit.get("scanner_name") == "batch_v15/sibling_escalation":
        sibling_note = (
            "\n- Sibling escalation: paper already has finding(s) in `claimed_hit.json`. Verify this anomaly is on a distinct figure/sheet/workbook (else dismiss `already_covered_by_existing_finding`), and set `\"allow_second_finding_on_paper\": true` if promoting.\n"
        )
    if hit.get("is_breaking_flagship"):
        pub_d = hit.get("breaking_published_date") or "recent"
        sibling_note += (
            f"\n- Breaking flagship release (published {pub_d}): fast-tracked from the 48h flagship watcher. Staged primary Source Data/figures/PDF are available via `fetch_paper_source.py`.\n"
        )
    return f"""You are **{worker_id}** (Stage-1 Forensic Auditor, model `{model}`).
Audit ONE claimed `scanner_hit` (`id={hit_id}`) from primary sources and resolve it via `{QUEUE_CLI}` (`promote-s1` OR `dismiss-s1`). No raw SQL. No repo edits. Never print `.env.local` secrets.

### Claimed Hit & Scratch
- Full hit JSON: `{hit_file}`
- Summary: `{json.dumps(compact_meta, default=str)}`
- Scratch dir (all downloads/temps): `{scratch_dir}`
- Python: `{PYTHON_BIN}`{sibling_note}

### Protocol
1. **Fetch primary sources first** (handles GCS staged bundles, PMC S3, Europe PMC without 503 blocks):
   ```bash
   {PYTHON_BIN} {REPO_ROOT}/scripts/fetch_paper_source.py --paper-id {hit.get('paper_id')} --out {scratch_dir}/sources
   ```
   (For cross-paper hits, fetch both papers. Never dismiss solely for HTTP 503 without running this first.)
2. **Verify from primary data:**
   - Workbooks: inspect BOTH `openpyxl(..., data_only=False)` (formulas) and `data_only=True`. Fast-dismiss benign formulas, labeled mean/SD/CI/total/normalized columns, unit/baseline shifts, quantization (`1/60`, `1/256`), `45°` angles, disclosed shared controls, or trivial 1–2 cell `=RAND()` slips.
   - Images: verify panels are real experimental data (dismiss illustrative demos, ML perturbation/augmentation mockups, schematics, channel merges, zoom insets). When genuine, keep `panel_a_url` and `panel_b_url` strictly unaltered (never pre-flip/rotate/scale/recolor `panel_b_url`).
   - **NEVER publish patient-privacy / PHI leaks:** Do NOT promote findings whose core claim is unredacted patient identifiers (medical/hospital record numbers, dates of birth, names, HIPAA/PII exposure in supplementary files). Publishing pointers to exposed patient data harms patients — dismiss immediately with `--reason-code out_of_scope_patient_privacy_phi`.
   - Check Methods/captions for disclosure, sibling sheets/figures, and actual figure impact.
3. **Retention bar:**
   - Prestigious venue (`is_prestigious_venue: true`): promote `critical` or `high` at any citation count.
   - Standard venue: `< 50` live OpenAlex citations → `critical` ONLY; `>= 50` citations → `critical` or `high`.
4. **If false positive / benign / below bar:** dismiss immediately (no need to call `contract`):
   ```bash
   {PYTHON_BIN} {QUEUE_CLI} dismiss-s1 --worker {worker_id} --hit-id {hit_id} --reason-code <snake_case> --note "<concise verified reason>"
   ```
5. **Only if genuine & meets bar:**
   - Run mandatory live PubPeer (`POST https://pubpeer.com/v3/publications?devkey=PubPeerChrome` with `[paper_doi, "10.1038/s41419-019-1320-z"]`, positive control >= 15 comments) + 4-source notice check (Crossref, OpenAlex citations, Europe PMC, publisher HTML). Dismiss if already on PubPeer.
   - Run `{PYTHON_BIN} {QUEUE_CLI} contract` once for the exact schema, copy rules, and `explainer_spec` builders (if no template fits, omit `explainer_spec` and set top-level `"explainer_template_gap": {{"reason": "...", "suggested_template": "..."}}`).
   - Write `{payload_path}` and commit via:
     ```bash
     {PYTHON_BIN} {QUEUE_CLI} promote-s1 --worker {worker_id} --model {model} --hit-id {hit_id} --payload {payload_path}
     ```
     Fix any validation errors and re-run until `"ok": true`.

End with a single-line JSON: `{{"hit_id": {hit_id}, "action": "promoted|dismissed", "finding_id": null_or_int, "note": "..."}}`.
"""


def build_s2_prompt(worker_id: str, model: str, finding: dict[str, Any], scratch_dir: Path) -> str:
    fid = finding["id"]
    payload_path = scratch_dir / "s2_payload.json"
    # Truncate gigantic scripts/outputs only if >25k chars; keep full finding data in a file in scratch_dir
    finding_file = scratch_dir / "claimed_finding.json"
    finding_file.write_text(json.dumps(finding, indent=2, default=str), encoding="utf-8")
    return f"""You are **{worker_id}** (Independent Adversarial Stage-2 Verifier, model `{model}`) operating inside `{REPO_ROOT}`.
Your job is to independently and adversarially verify ONE single Stage-1 finding (`finding_id={fid}`, staged by `{finding.get('stage1_model')}` / `{finding.get('stage1_family')}`) in a completely fresh session from primary sources and commit your verdict via `{QUEUE_CLI} commit-s2`. Do NOT write raw SQL.

### Scratch & Claimed Finding
- Full claimed finding JSON (read this first!): `{finding_file}`
- Scratch directory (use ONLY this for downloads/temp files): `{scratch_dir}`
- Python interpreter: `{PYTHON_BIN}`
- Summary header: `finding_id={fid}` | `paper_id={finding.get('paper_id')}` | `{finding.get('journal_canonical')} ({finding.get('year')}, {finding.get('citations')}c, prestigious={finding.get('is_prestigious_venue')})` | Stage-1 severity: `{finding.get('effective_severity')}` | Category: `{finding.get('category_canonical')}` | Title: {finding.get('title')}

### Retention-Bar Rules
- **Prestigious venues** (`is_prestigious_venue: true` — Nature*, Cell*, Science*, eLife, PLOS Biology, EMBO*, NAR, Genome Biol, PLOS Genet/Pathog, JCI, PNAS): retain **`critical` AND `high`** at ANY citation count.
- **Standard venues (`< 50` live OpenAlex citations):** retain **`critical` ONLY** (`>= 50c` retains `critical` + `high`). If a `< 50c` standard-venue finding only merits `high` or `medium` after adversarial scrutiny, **dismiss** it cleanly!

### Mandatory Adversarial Verification Protocol
1. **Fresh Primary-Source Re-Verification (TRY TO BREAK THE FINDING!):**
   - Run `{PYTHON_BIN} {REPO_ROOT}/scripts/fetch_paper_source.py --paper-id {finding.get('paper_id')} --out {scratch_dir}/sources` FIRST (pulls staged GCS publisher bundles and PMC Open Access S3 XML/PDF/MOESM `.xlsx` without Springer 503 bot-blocks; for cross-paper findings, also fetch the partner paper). Download any remaining needed figures/PDFs into `{scratch_dir}`.
   - For workbooks: inspect BOTH `openpyxl(..., data_only=False)` AND `data_only=True`. Re-derive all mathematical identities, ratios, midpoints, offsets, p-values, and null probabilities independently. Verify published figures plot these exact data and rule out benign normalization/formula/imputation/rounding explanations.
   - For primers/reagents: re-fetch verbatim Table sequences from JATS XML/PDF and verify against live RefSeq/Ensembl/GRCm39 & human transcripts; check whether orthogonal assays (WB/ELISA/IHC) carry the paper's conclusions.
   - For cell lines: re-fetch full PMC article XML/PDF, verify ALL cell lines used across every figure & Methods, confirm zero disclosure, and verify live Cellosaurus accessions (`CVCL_*`).
   - For image reuse/editing: do NOT stop at proving pixels were copied or edited — check what role the figure plays in the paper! Verify the panels represent **actual experimental observations or study data** rather than illustrative class examples, ML/vision demo or perturbation mockups, augmentation illustrations, or conceptual schematics. If an edited photo is only illustrating a class or testing a recognition model with no established impact on the underlying dataset or reported outcomes, do NOT inflate it to `critical` — **dismiss** it (or downgrade to `low`/`medium`).
   - **Patient-privacy / PHI guardrail:** NEVER confirm a finding whose core claim is unredacted patient identifiers (medical/hospital record numbers, dates of birth, names, HIPAA/PII exposure). Publicly pointing to exposed PHI harms patients — **dismiss** it cleanly.
   - Run the stored `verification_script` (or replace it with a clean runnable one if broken/inaccurate).
2. **Live PubPeer & 4-Source Notice Gate:**
   - Query `POST https://pubpeer.com/v3/publications?devkey=PubPeerChrome` with paper DOI + any preprint DOI + positive control `10.1038/s41419-019-1320-z` (`>= 15` comments).
   - Check Crossref (forward & reverse `updates:`), OpenAlex (live citations), Europe PMC, and live publisher HTML for retractions, corrections, or EoCs.
3. **Copy & Explainer Spec Audit:**
   - Check `AGENTS.md` neutrality (zero accusations of fraud/fabrication/intent; zero internal detector jargon). Fix any inaccurate numbers, unverified claims, or broken `explainer_spec` via `finding_updates` in your commit payload.
   - For live Excel `=RAND()`/`=RANDBETWEEN()` findings: downgrade isolated 1–2 cell formulas with negligible summary/figure impact to `medium`, and require `kind: "volatile_formula"` (`build_volatile_formula_spec`) for any confirmed `critical`/`high` live-`RAND()` finding.
   - For analysis-code / split-leakage findings: require `kind: "code_proof"` (`build_code_value_shift_spec` or `build_code_split_leak_spec`, plain English, no raw code in the animation) plus static `reader_brief.code_diff` (`file`, `commit`, `lines`, `explanation`, `metrics`) on the detail page.
   - For image reuse findings: verify `reader_brief.image_compare` uses **unaltered** published crops in their **exact original orientation and tone** (never pre-flipped/pre-rotated/recolored) and that `commit-s2` succeeds with a verified `image_compare.align` transform so the explainer animates every step (flip, rotate, scale, crop, color) in order.
   - Check whether `reader_brief.explainer_spec` genuinely fits the finding; if Stage 1 shoehorned it into an inappropriate template (e.g. `averages` for a cell line or reagent) and no existing template fits, remove `explainer_spec` in `finding_updates` and set top-level `"explainer_template_gap": {{"reason": "...", "suggested_template": "..."}}`.
4. **Commit Atomically via `{QUEUE_CLI} commit-s2`:**
   Write JSON to `{payload_path}`:
   ```json
   {{
     "verdict": "confirmed | dismissed",
     "final_severity": "critical | high | medium | low | inconsequential",
     "conclusion_impact": "changes_or_invalidates_outcome | undermines_key_figure | methodological_concern | minor_reporting_error | unknown",
     "rationale": "Concise factual Stage-2 independent verification measurements, adversarial checks, and any corrections made.",
     "counter_checks_json": {{"pubpeer_comments": 0, "pubpeer_pos_control": 17, "reproduced": true}},
     "finding_updates": {{}},
     "paper_updates": {{}}
   }}
   ```
   (Only include keys in `finding_updates` / `paper_updates` that you actually need to fix or refresh. If you must rebuild an `explainer_spec`, `{PYTHON_BIN} {QUEUE_CLI} contract` prints the builder signatures and allowed values; do not read their source.)
   Then run:
   ```bash
   {PYTHON_BIN} {QUEUE_CLI} commit-s2 --worker {worker_id} --model {model} --finding-id {fid} --payload {payload_path}
   ```
   If `commit-s2` reports any validation error (copy lint, Python/Bun `explainer_spec`, etc.), fix `{payload_path}` and re-run until `"ok": true`!

End your turn with a single-line JSON summary: `{{"finding_id": {fid}, "verdict": "confirmed|dismissed", "severity": "...", "review_id": int_or_null}}`.
"""


def build_s4_prompt(worker_id: str, model: str, finding: dict[str, Any], scratch_dir: Path) -> str:
    fid = finding["id"]
    finding_file = scratch_dir / "finding.json"
    finding_file.write_text(json.dumps(finding, indent=2, default=str), encoding="utf-8")
    payload_path = scratch_dir / "explainer_payload.json"
    paper = finding.get("paper") or {}
    return f"""You are **{worker_id}** (Stage-4 Explainer Builder, model `{model}`) operating inside `{REPO_ROOT}`.
Your job is to build, primary-source verify, validate, and commit ONE `reader_brief.explainer_spec` for confirmed finding `id={fid}` via `{QUEUE_CLI} commit-explainer`. Do NOT write raw SQL. Do NOT modify repo files.

### Context
- Full finding JSON (read this first!): `{finding_file}`
- Scratch directory (temp files only): `{scratch_dir}`
- Python interpreter: `{PYTHON_BIN}`
- Summary: `finding_id={fid}` | `paper_id={finding.get('paper_id')}` | `{paper.get('journal_canonical')} ({paper.get('year')}, {paper.get('citations')}c)` | `severity={finding.get('effective_severity')}` | `issue_type={finding.get('issue_type')}` | `title={finding.get('title')}`

### Protocol
1. Read `{finding_file}`, run `{PYTHON_BIN} {QUEUE_CLI} contract` for the builder signatures (do not read the source), and choose the exact builder matching `issue_type`:
   - `synthetic_or_prng_data` with PRNG seed/generator → `build_streams_spec` (verify the 4 replay values match JS `toFixed` display!).
   - Live Excel `=RAND()` / `=RANDBETWEEN()` → `build_volatile_formula_spec` (`kind: "volatile_formula"`).
   - Analysis-code bugs (R/Python script errors, wrong formula, stale constants, filter/unit bugs) → `build_code_value_shift_spec` (`kind: "code_proof"`, `variant: "value_shift"`, plain English, no raw code in animation). Train/test split leakage → `build_code_split_leak_spec` (`kind: "code_proof"`, `variant: "split_leak"`). Also populate static `reader_brief.code_diff` when exact source lines are verified.
   - Exact midpoint / replicate-equals-mean → `build_averages_spec("midpoint", ...)`.
   - Integer/constant offset or fractional-tail carryover → `build_offsets_spec(...)` (never use shift of `0`!).
   - Cloned/scaled/shifted curves/traces/series → `build_series_*_spec(...)`.
   - `wrong_target_reagent` (wrong-target primers, siRNAs, probes) → `build_reagent_target_spec` (`kind: "reagent_target"`).
   - Impossible bounds, ceilings, floors, mass/patient conservation errors, or reported-vs-limit contradictions → `build_bound_limit_spec` (`kind: "bound_check"`, `variant: "limit"`). Reversed group advantages or unequal benchmark inputs → `build_paired_bars_spec` (`kind: "bound_check"`, `variant: "paired_bars"`).
   - Swapped figure/table values or labels → `build_table_swap_spec` (`kind: "table_check"`, `variant: "swap"`). Copied/corrupted tables, wrong-winner rankings, or discrete logic/count mismatches → `build_table_breakdown_spec` (`kind: "table_check"`, `variant: "breakdown"`).
   - Genuine derived spreadsheet formulas (e.g., `Rep 2 = 0.9 * Rep 1 + c`) → `build_averages_spec("derived", ...)` ONLY when rows actually come from a derived formula across a partition of cells (never put complementary splits summing to `total` into `partition`).
   - `unexplained_image_duplication` (only when `image_compare.panel_a_url` and `panel_b_url` already exist) → `build_paired_crops_spec(...)`.
2. Verify every number/label against the finding's `verification_output`, `evidence_json`, or primary source. Follow `AGENTS.md` neutral factual prose (zero accusations of fraud/fabrication/intent; zero internal scanner jargon).
3. Write `{{"explainer_spec": <spec>}}` to `{payload_path}` and commit via:
   ```bash
   {PYTHON_BIN} {QUEUE_CLI} commit-explainer --worker {worker_id} --model {model} --finding-id {fid} --payload {payload_path}
   ```
   (`commit-explainer` validates with Python `validate_explainer_spec`, Bun `parseExplainerSpec`, and `lint_copy`. If it prints errors, fix `{payload_path}` and re-run until `"ok": true`!)
4. Only if a valid, primary-source-grounded explainer genuinely cannot be constructed from the finding or primary source, release via:
   ```bash
   {PYTHON_BIN} {QUEUE_CLI} skip-explainer --worker {worker_id} --finding-id {fid} --reason "<concise reason>"
   ```

End your turn with a single-line JSON summary: `{{"finding_id": {fid}, "action": "committed|skipped", "kind": "..."}}`.
"""


def build_s5_prompt(worker_id: str, model: str, paper: dict[str, Any], scratch_dir: Path) -> str:
    pmcid = paper["pmcid"]
    paper_file = scratch_dir / "paper.json"
    paper_file.write_text(json.dumps(paper, indent=2, default=str), encoding="utf-8")
    disc_payload = scratch_dir / "discovery_payload.json"
    promote_payload = scratch_dir / "promote_payload.json"
    return f"""You are **{worker_id}** (Stage-5 Open-Ended Forensic Discovery Agent, model `{model}`) operating inside `{REPO_ROOT}`.
This high-impact paper **ALREADY PASSED all existing deterministic scanners cleanly (`scanned_clean`)**. Your mission is the **Discovery Flywheel**: audit its actual primary sources from first principles to find **novel, decisive anomalies or domain-law impossibilities that our current scanners missed**, AND distill any newly discovered failure mode into a concrete generalizable detector proposal in `detector_ideas`.

### Target Paper
- Metadata JSON: `{paper_file}`
- Scratch dir (ALL downloads/temp files go here; never modify repo files): `{scratch_dir}`
- Python interpreter: `{PYTHON_BIN}`
- Paper: `{pmcid}` | DOI `{paper.get('doi')}` | PMID `{paper.get('pmid')}` | `{paper.get('journal')} ({paper.get('year')}, {paper.get('citations')}c, prestigious={paper.get('is_prestigious_venue')}, has_source_data={paper.get('has_source_data')})`
- Title: `{paper.get('title')}`

### Discovery Protocol
1. **Fetch real primary sources into `{scratch_dir}`:**
   - FIRST run `{PYTHON_BIN} {REPO_ROOT}/scripts/fetch_paper_source.py --paper-id {pmcid} --out {scratch_dir}/sources --include-figures` to retrieve the staged GCS bundle (`staged_gcs_prefix`) and available PMC files.
   - Check `source_urls` in the metadata for repository files. If no primary source is reachable, go straight to step 4 and commit `unfetchable`, recording what failed. Metadata alone is insufficient. Use `clean` only after inspecting primary evidence.
   - Download PMC JATS XML / publisher HTML, ALL available Source Data `.xlsx`/`.csv`/`.zip` files, PDF figures, and check for any linked GitHub/Zenodo/Figshare code or data repos.
2. **Hunt from first principles for things existing scanners MISS:**
   - **Domain / Instrument-Physics Impossibilities:** chemical/spectroscopic constants (XPS spin-orbit doublets, XRD peaks, conservation/efficiency bounds), clinical baseline balance (Carlisle/Bolland), Kaplan-Meier step-size quantization, qPCR/Ct arithmetic, thermodynamic/unit/biological impossibilities, drawn-in-Illustrator Bezier spectra.
   - **Cross-Modal Contradictions:** text statistics vs tables vs Source Data `.xlsx` vs plotted vector figure values vs linked code/scripts vs ClinicalTrials.gov registry or preprint.
   - **Subtle Data / File / Statistical Forensics:** hidden workbook sheets/pivot caches/formulas, anomalous noise floors or rounding/precision patterns, impossible sample-size conservation or undocumented exclusions, subtle cross-experiment data recycling, or code bugs (data leakage, seed shopping, hardcoded overrides) that invalidate a headline figure.
3. **If you uncover a GENUINE `critical` or `high` anomaly:**
   - Run the mandatory live PubPeer gate (`POST https://pubpeer.com/v3/publications?devkey=PubPeerChrome` with `10.1038/s41419-019-1320-z` positive control >= 15) and 4-source notice check (Crossref, OpenAlex, Europe PMC, publisher HTML).
   - Write a complete validated payload to `{promote_payload}` (with runnable `verification_script`, `reader_brief`, and `explainer_spec` built via `scripts/explainer_spec_builder.py`; for code/script/split-leakage bugs, use `build_code_value_shift_spec` or `build_code_split_leak_spec` and include static `reader_brief.code_diff`) and commit it to Stage-2 cross-model review via:
     ```bash
     {PYTHON_BIN} {QUEUE_CLI} promote-s1 --worker {worker_id} --model {model} --payload {promote_payload}
     ```
     (Note: omit `--hit-id` since this is a zero-prior-hit discovery!)
4. **ALWAYS finish by committing your Discovery Flywheel report via `commit-discovery`:**
   Write JSON to `{disc_payload}`:
   ```json
   {{
     "outcome": "finding_promoted | suspicious_pattern | clean | unfetchable",
     "finding_id": null,
     "summary": "Concise factual summary of what primary sources you inspected and what you found.",
     "checks_performed": ["source_data_audit", "text_vs_table_math", "domain_physics", "..."],
     "detector_ideas": [
       {{
         "name": "short_snake_case_detector_name",
         "domain": "spectroscopy | clinical | molecular_biology | source_data | vector_pdf | code",
         "description": "Concrete, falsifiable invariant that a fast corpus-wide scanner can check.",
         "algorithm": "Exact mathematical/structural test and thresholds.",
         "fp_notes": "Main benign false-positive traps and how to guard against them."
       }}
     ]
   }}
   ```
   (Leave `detector_ideas` empty `[]` if you didn't uncover a genuinely novel, generalizable scanner idea — quality over noise!)
   Then run:
   ```bash
   {PYTHON_BIN} {QUEUE_CLI} commit-discovery --worker {worker_id} --model {model} --pmcid {pmcid} --payload {disc_payload}
   ```

End your turn with a single-line JSON summary: `{{"pmcid": "{pmcid}", "outcome": "...", "finding_id": null_or_int, "ideas": int}}`.
"""


# ---------------------------------------------------------------------------
# Provider command construction & slot management
# ---------------------------------------------------------------------------


def build_provider_cmd(
    provider: str,
    pcfg: dict[str, Any],
    prompt: str,
    *,
    timeout_sec: int = 1080,
    workdir: Path | None = None,
) -> tuple[list[str], dict[str, str] | None]:
    global _AGY_DIR_RR
    binary = pcfg["bin"]
    model = pcfg["model"]
    effort = pcfg.get("effort", "medium")
    if provider == "claude":
        return (
            [
                binary,
                "-p",
                "--model",
                model,
                "--effort",
                effort,
                "--permission-mode",
                "bypassPermissions",
                "--strict-mcp-config",
                "--mcp-config",
                '{"mcpServers":{}}',
                "--output-format",
                "json",
                prompt,
            ],
            None,
        )
    if provider == "codex":
        codex_home = ensure_headless_codex_home()
        env = os.environ.copy()
        env["CODEX_HOME"] = str(codex_home)
        cmd = [
            binary,
            "exec",
            "-m",
            model,
            "-c",
            f"model_reasoning_effort={effort}",
            "--ephemeral",
            "--dangerously-bypass-approvals-and-sandbox",
            "--skip-git-repo-check",
        ]
        if workdir is not None:
            cmd.extend(["-C", str(workdir)])
        cmd.append(prompt)
        return (cmd, env)
    if provider == "agy":
        gdirs = pcfg.get("gemini_dirs") or discover_agy_gemini_dirs()
        cmd = [
            PYTHON_BIN,
            AGY_ACP_EXEC,
            "--bin",
            binary,
            "--model",
            model,
            "--effort",
            effort,
            "--cwd",
            str(workdir or REPO_ROOT),
            "--timeout",
            str(timeout_sec),
        ]
        if gdirs:
            gdir = gdirs[_AGY_DIR_RR % len(gdirs)]
            _AGY_DIR_RR += 1
            cmd.extend(["--gemini-dir", gdir])
        cmd.append(prompt)
        return cmd, None
    raise ValueError(f"unsupported provider: {provider}")


@dataclass
class ActiveSlot:
    slot_id: str
    stage: str  # "s1" or "s2"
    provider: str
    model: str
    item_id: int  # hit_id for s1, finding_id for s2
    proc: subprocess.Popen[str]
    scratch_dir: Path
    log_file: Path
    log_fh: Any
    started_at: float
    timeout_sec: int
    lane: str = ""


@dataclass
class ProviderHealth:
    cooldown_until: float = 0.0
    probing: bool = False
    consecutive_errors: int = 0
    last_error: str = ""
    completed: int = 0
    failed: int = 0
    quota_cap_paused: bool = False
    quota_used_pct: float | None = None
    quota_remaining_pct: float | None = None
    quota_reset_at: str | None = None
    quota_surplus_ratio: float = 1.0
    quota_hours_to_reset: float | None = None
    quota_pace_mode: str = "normal"
    dynamic_max_concurrency: int | None = None


class WorkerPoolSupervisor:
    def __init__(self, max_tasks: int = 0) -> None:
        self.max_tasks = max_tasks
        self.running = True
        self.slots: dict[str, ActiveSlot] = {}
        self.health: dict[str, ProviderHealth] = {}
        self.seq = 0
        self.total_completed = 0
        self.total_failed = 0
        self.started_at = time.time()
        self._rr_idx: dict[str, int] = {"s1": 0, "s2": 0, "s4": 0, "s5": 0}
        self._queue_calls = 0
        self._idle_delay: dict[str, float] = {}
        self._idle_until: dict[str, float] = {}
        self._last_quota_poll = 0.0

    def _refresh_quota_caps(self, cfg: dict[str, Any], force: bool = False) -> None:
        now = time.time()
        interval = float(cfg.get("quota_poll_interval_sec", QUOTA_POLL_INTERVAL_SEC))
        if not force and (now - self._last_quota_poll) < interval:
            return
        self._last_quota_poll = now
        if not Path(AI_QUOTA_BIN).exists():
            return
        try:
            proc = subprocess.run(
                [AI_QUOTA_BIN, "--json"],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if proc.returncode != 0 or not (proc.stdout or "").strip():
                return
            payload = json.loads(proc.stdout)
        except Exception:
            return

        provs_cfg = cfg.get("providers") or {}
        agy_emails: set[str] = set()
        for gdir in (provs_cfg.get("agy") or {}).get("gemini_dirs") or discover_agy_gemini_dirs():
            agy_emails |= _agy_dir_emails(Path(gdir))

        matched: dict[str, list[dict[str, Any]]] = {}
        for entry in payload.get("providers") or []:
            label = str(entry.get("provider") or "")
            low = label.lower()
            buckets = entry.get("buckets") or []
            if low.startswith("codex"):
                matched["codex"] = buckets
            elif low.startswith("claude"):
                matched["claude"] = buckets
            elif "antigravity" in low:
                if agy_emails and any(em in low for em in agy_emails):
                    matched["agy"] = [b for b in buckets if str(b.get("name") or "").lower().startswith("gemini")]

        now_utc = datetime.now(timezone.utc)
        for pname, buckets in matched.items():
            pcfg = provs_cfg.get(pname) or {}
            h = self._get_health(pname)
            if not buckets:
                continue
            worst = min(buckets, key=lambda b: float(b.get("remaining_pct", 100.0)))
            rem = float(worst.get("remaining_pct", 100.0))
            used = round(max(0.0, 100.0 - rem), 1)
            reset_iso = worst.get("reset_at")
            h.quota_remaining_pct = round(rem, 1)
            h.quota_used_pct = used
            h.quota_reset_at = reset_iso

            max_used = float(pcfg.get("max_used_pct", 100.0))
            min_rem = max(0.0, 100.0 - max_used)
            base_max = max(1, int(pcfg.get("max_concurrency", 20)))

            weekly_buckets = [b for b in buckets if str(b.get("window") or "").lower() == "weekly"]
            pace_bucket = min(weekly_buckets, key=lambda b: float(b.get("remaining_pct", 100.0))) if weekly_buckets else worst
            pace_rem = float(pace_bucket.get("remaining_pct", 100.0))
            pace_reset_iso = pace_bucket.get("reset_at")
            pace_flag = str(pace_bucket.get("flag") or "").upper()
            usable_rem = max(0.0, pace_rem - min_rem)
            usable_frac = usable_rem / max(1.0, max_used)
            hours_left: float | None = None
            surplus_ratio = 1.0
            if pace_reset_iso:
                try:
                    p_rdt = datetime.fromisoformat(str(pace_reset_iso).replace("Z", "+00:00"))
                    hours_left = max(0.25, (p_rdt - now_utc).total_seconds() / 3600.0)
                    window_hours = 168.0 if str(pace_bucket.get("window") or "").lower() == "weekly" else 5.0
                    time_left_frac = min(1.0, hours_left / window_hours)
                    surplus_ratio = round(usable_frac / max(0.02, time_left_frac), 3)
                except Exception:
                    hours_left = None
                    surplus_ratio = 1.0

            near_reset_sprint = (
                usable_rem >= 3.0
                and (
                    pace_flag == "EXPIRING_UNUSED"
                    or (hours_left is not None and hours_left <= 18.0)
                )
            )
            if rem <= min_rem + 1e-6:
                h.quota_hours_to_reset = round(hours_left, 2) if hours_left is not None else None
                h.quota_surplus_ratio = 0.0
                h.quota_pace_mode = "paused"
                h.dynamic_max_concurrency = 0
                was_paused = h.quota_cap_paused
                h.quota_cap_paused = True
                h.last_error = f"quota_cap_{used:.1f}%_limit_{max_used:.0f}%"
                if reset_iso:
                    try:
                        rdt = datetime.fromisoformat(str(reset_iso).replace("Z", "+00:00"))
                        reset_delay = (rdt - now_utc).total_seconds() + 30.0
                        if reset_delay > 0:
                            h.cooldown_until = max(h.cooldown_until, now + min(MAX_QUOTA_COOLDOWN_SEC, reset_delay))
                    except Exception:
                        pass
                if not was_paused:
                    append_event(
                        {
                            "event": "quota_cap_pause",
                            "provider": pname,
                            "used_pct": used,
                            "remaining_pct": round(rem, 1),
                            "max_used_pct": max_used,
                            "reset_at": reset_iso,
                        }
                    )
            else:
                if near_reset_sprint:
                    surplus_ratio = max(surplus_ratio, 1.5)
                    h.quota_pace_mode = "sprint_reset"
                    h.dynamic_max_concurrency = base_max
                elif surplus_ratio >= 1.35:
                    h.quota_pace_mode = "sprint_surplus"
                    h.dynamic_max_concurrency = base_max
                elif surplus_ratio >= 1.10:
                    h.quota_pace_mode = "surplus"
                    h.dynamic_max_concurrency = max(2, round(base_max * 0.80))
                elif surplus_ratio >= 0.90:
                    h.quota_pace_mode = "on_pace"
                    h.dynamic_max_concurrency = max(2, round(base_max * 0.55))
                elif surplus_ratio >= 0.70:
                    h.quota_pace_mode = "conserve"
                    h.dynamic_max_concurrency = max(2, round(base_max * 0.30))
                else:
                    h.quota_pace_mode = "deep_conserve"
                    h.dynamic_max_concurrency = max(2, round(base_max * 0.15))
                h.quota_hours_to_reset = round(hours_left, 2) if hours_left is not None else None
                h.quota_surplus_ratio = round(surplus_ratio, 3)

                if h.quota_cap_paused:
                    h.quota_cap_paused = False
                    h.cooldown_until = 0.0
                    h.probing = False
                    h.last_error = ""
                    append_event(
                        {
                            "event": "quota_cap_resume",
                            "provider": pname,
                            "used_pct": used,
                            "remaining_pct": round(rem, 1),
                        }
                    )
                elif h.cooldown_until > now and h.last_error.startswith("rate_limit_backoff") and rem > min_rem + 2.0:
                    h.cooldown_until = 0.0
                    h.probing = False
                    h.last_error = ""

    def _claim(self, cli_args: list[str]) -> tuple[int, dict[str, Any]]:
        self._queue_calls += 1
        return run_queue_cli(cli_args)

    def _wake_stage(self, stage: str) -> None:
        self._idle_delay.pop(stage, None)
        self._idle_until.pop(stage, None)

    def _fill_stage(self, stage: str, cfg: dict[str, Any], min_ram: float) -> None:
        spawn = getattr(self, f"_spawn_{stage}")
        while (
            time.time() >= self._idle_until.get(stage, 0.0)
            and self._active_by_stage(stage) < int(cfg.get(f"{stage}_target", 0))
            and available_ram_gb() >= min_ram
            and (self.max_tasks == 0 or (self.total_completed + self.total_failed + len(self.slots)) < self.max_tasks)
        ):
            calls_before = self._queue_calls
            try:
                if stage == "s1":
                    remaining = int(cfg.get("s1_target", 0)) - self._active_by_stage("s1")
                    if self.max_tasks > 0:
                        remaining = min(remaining, self.max_tasks - (self.total_completed + self.total_failed + len(self.slots)))
                    spawned = self._spawn_s1_batch(cfg, max(1, min(remaining, 10))) > 0
                else:
                    spawned = spawn(cfg)
            except Exception:
                append_event({"event": "spawn_error", "stage": stage, "error": traceback.format_exc()[-1500:]})
                traceback.print_exc()
                for provider in cfg.get("providers") or {}:
                    release_failed_worker_lease(stage, f"pool-{stage}-{provider}-{self.seq}")
                spawned = False
            if spawned:
                self._wake_stage(stage)
                continue
            if self._queue_calls > calls_before:
                delay = min(IDLE_CLAIM_BACKOFF_MAX_SEC, self._idle_delay.get(stage, 2.5) * 2)
                self._idle_delay[stage] = delay
                self._idle_until[stage] = time.time() + delay
            break

    def _get_health(self, provider: str) -> ProviderHealth:
        if provider not in self.health:
            self.health[provider] = ProviderHealth()
        return self.health[provider]

    def _active_by_provider(self, provider: str) -> int:
        return sum(1 for s in self.slots.values() if s.provider == provider)

    def _active_by_stage(self, stage: str) -> int:
        return sum(1 for s in self.slots.values() if s.stage == stage)

    def _active_s1_by_lane(self) -> dict[str, int]:
        counts = {lane: 0 for lane in S1_LANES}
        for s in self.slots.values():
            if s.stage == "s1" and s.lane:
                counts[s.lane] = counts.get(s.lane, 0) + 1
        return counts

    def _pick_provider(
        self,
        stage: str,
        cfg: dict[str, Any],
        extra_active: dict[str, int] | None = None,
        exclude: set[str] | None = None,
    ) -> tuple[str, dict[str, Any]] | None:
        raw_plist: list[str] = cfg.get(f"{stage}_providers") or []
        plist = list(dict.fromkeys(raw_plist))
        if not plist:
            return None
        now = time.time()
        n = len(plist)
        start = self._rr_idx[stage] % n
        best: tuple[float, int, str, dict[str, Any]] | None = None
        for offset in range(n):
            idx = (start + offset) % n
            pname = plist[idx]
            if exclude and pname in exclude:
                continue
            pcfg = (cfg.get("providers") or {}).get(pname)
            if not pcfg or not pcfg.get("enabled", True):
                continue
            if not Path(pcfg["bin"]).exists():
                continue
            h = self._get_health(pname)
            if h.quota_cap_paused or h.cooldown_until > now:
                continue
            base_max = int(pcfg.get("max_concurrency", 20))
            max_active = 1 if h.probing else (h.dynamic_max_concurrency if h.dynamic_max_concurrency is not None else base_max)
            active_now = self._active_by_provider(pname) + (extra_active.get(pname, 0) if extra_active else 0)
            if active_now >= max_active:
                continue
            score = h.quota_surplus_ratio / (1.0 + (active_now / max(1, max_active)))
            cand = (score, -offset, pname, pcfg)
            if best is None or cand[:2] > best[:2]:
                best = cand
        if best is None:
            return None
        _, neg_offset, pname, pcfg = best
        self._rr_idx[stage] = (start + (-neg_offset) + 1) % n
        return pname, pcfg

    def _launch_s1_hit(
        self,
        cfg: dict[str, Any],
        worker_id: str,
        provider: str,
        pcfg: dict[str, Any],
        hit: dict[str, Any],
        lane: str = "",
    ) -> None:
        lane_val = lane or str(hit.get("lane") or "all")
        scratch = Path(f"/tmp/{worker_id}")
        scratch.mkdir(parents=True, exist_ok=True)
        s1_pcfg = dict(pcfg)
        if provider == "codex":
            if cfg.get("s1_codex_model"):
                s1_pcfg["model"] = str(cfg["s1_codex_model"])
            if cfg.get("s1_codex_effort"):
                s1_pcfg["effort"] = str(cfg["s1_codex_effort"])
        elif provider == "agy":
            if cfg.get("s1_agy_model"):
                s1_pcfg["model"] = str(cfg["s1_agy_model"])
            if cfg.get("s1_agy_effort"):
                s1_pcfg["effort"] = str(cfg["s1_agy_effort"])
        prompt = build_s1_prompt(worker_id, s1_pcfg["model"], hit, scratch)
        timeout_sec = int(cfg.get("s1_timeout_sec", 1080))
        cmd, env = build_provider_cmd(
            provider,
            s1_pcfg,
            prompt,
            timeout_sec=timeout_sec,
            workdir=scratch if provider in ("codex", "agy") else None,
        )
        skip_rules = set(cfg.get("s1_prescreen_skip_rules") or [])
        prescreen_providers = set(cfg.get("s1_prescreen_providers") or ["codex"])
        prescreen_image_only = bool(cfg.get("s1_prescreen_image_only", True))
        prescreen_only_rules = set(cfg.get("s1_prescreen_only_rules") or [])
        rule_name = str(hit.get("scanner_name") or "")
        rule_eligible_for_prescreen = (
            (rule_name in prescreen_only_rules)
            if prescreen_only_rules
            else ((rule_name in IMAGE_PRESCREEN_RULES) if prescreen_image_only else (rule_name not in skip_rules))
        )
        codex_h = self._get_health("codex")
        codex_ok_for_prescreen = (not codex_h.quota_cap_paused) and (codex_h.cooldown_until <= time.time())
        if (
            cfg.get("s1_prescreen_enabled")
            and provider in prescreen_providers
            and codex_ok_for_prescreen
            and not hit.get("is_breaking_flagship")
            and rule_eligible_for_prescreen
            and str(hit.get("paper_id") or "").startswith("PMC")
        ):
            then_file = scratch / "then_cmd.json"
            then_file.write_text(json.dumps({"cmd": cmd, "env": env}), encoding="utf-8")
            prescreen_script = str(REPO_ROOT / "scripts" / "prescreen_hits.py")
            cmd = [
                PYTHON_BIN,
                prescreen_script,
                "gate",
                "--hit-id",
                str(hit["id"]),
                "--worker",
                worker_id,
                "--model",
                str(cfg.get("s1_prescreen_model") or "gpt-6.2-sol"),
                "--effort",
                str(cfg.get("s1_prescreen_effort") or "low"),
                "--threshold",
                str(float(cfg.get("s1_prescreen_threshold") or 0.90)),
                "--then-cmd-file",
                str(then_file),
            ]
            env = None
        log_file = WORKER_LOG_DIR / f"{worker_id}.log"
        log_fh = log_file.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(REPO_ROOT),
            env=env,
        )
        self.slots[worker_id] = ActiveSlot(
            slot_id=worker_id,
            stage="s1",
            provider=provider,
            model=s1_pcfg["model"],
            item_id=int(hit["id"]),
            proc=proc,
            scratch_dir=scratch,
            log_file=log_file,
            log_fh=log_fh,
            started_at=time.time(),
            timeout_sec=timeout_sec,
            lane=lane_val,
        )
        append_event(
            {
                "event": "spawn",
                "stage": "s1",
                "lane": lane_val,
                "worker_id": worker_id,
                "provider": provider,
                "model": s1_pcfg["model"],
                "hit_id": hit["id"],
                "paper_id": hit["paper_id"],
                "rule": hit["scanner_name"],
            }
        )

    def _build_lane_claim_args(self, cfg: dict[str, Any], lane: str, wids: list[str]) -> list[str]:
        cli_args = [
            "claim-s1",
            "--worker",
            wids[0],
            "--workers",
            ",".join(wids),
            "--limit",
            str(len(wids)),
            "--lane",
            lane,
        ]
        if cfg.get("s1_prestigious_only"):
            cli_args.append("--prestigious-only")
        if int(cfg.get("s1_min_cites") or 0) > 0:
            cli_args.extend(["--min-cites", str(int(cfg["s1_min_cites"]))])
        if float(cfg.get("s1_min_expected_impact") or 0.0) > 0.0:
            cli_args.extend(["--min-expected-impact", str(float(cfg["s1_min_expected_impact"]))])
        return cli_args

    def _spawn_s1_batch(self, cfg: dict[str, Any], batch_size: int) -> int:
        assignments: list[tuple[str, str, dict[str, Any]]] = []
        extra_active: dict[str, int] = {}
        for _ in range(max(1, batch_size)):
            picked = self._pick_provider("s1", cfg, extra_active=extra_active)
            if not picked:
                break
            provider, pcfg = picked
            extra_active[provider] = extra_active.get(provider, 0) + 1
            self.seq += 1
            assignments.append((f"pool-s1-{provider}-{self.seq}", provider, pcfg))
        if not assignments:
            return 0
        by_worker = {wid: (prov, pcfg) for wid, prov, pcfg in assignments}
        wids = [wid for wid, _, _ in assignments]

        claimed_with_lane: list[tuple[str, dict[str, Any]]] = []
        if cfg.get("s1_lanes_enabled", True):
            lane_weights = cfg.get("s1_lane_weights") or DEFAULT_S1_LANE_WEIGHTS
            lane_alloc = allocate_s1_lane_slots(len(wids), lane_weights, self._active_s1_by_lane())
            used_wids: set[str] = set()
            exhausted_lanes: set[str] = set()
            cursor = 0
            for lane in S1_LANES:
                count = lane_alloc.get(lane, 0)
                if count <= 0:
                    continue
                lane_wids = wids[cursor : cursor + count]
                cursor += count
                rc, data = self._claim(self._build_lane_claim_args(cfg, lane, lane_wids))
                got = (data.get("claimed") or []) if rc == 0 else []
                for hit in got:
                    claimed_with_lane.append((lane, hit))
                    if hit.get("claimed_by"):
                        used_wids.add(str(hit["claimed_by"]))
                if len(got) < len(lane_wids):
                    exhausted_lanes.add(lane)

            rem_wids = [w for w in wids if w not in used_wids]
            if rem_wids:
                spillover_order = sorted(
                    (lane for lane in S1_LANES if lane not in exhausted_lanes),
                    key=lambda lane: (-float((lane_weights or {}).get(lane, 0.0)), S1_LANES.index(lane)),
                )
                for lane in spillover_order:
                    if not rem_wids:
                        break
                    rc, data = self._claim(self._build_lane_claim_args(cfg, lane, rem_wids))
                    got = (data.get("claimed") or []) if rc == 0 else []
                    for hit in got:
                        claimed_with_lane.append((lane, hit))
                        if hit.get("claimed_by"):
                            used_wids.add(str(hit["claimed_by"]))
                    if len(got) < len(rem_wids):
                        exhausted_lanes.add(lane)
                    rem_wids = [w for w in wids if w not in used_wids]
        else:
            cli_args = ["claim-s1", "--worker", wids[0], "--workers", ",".join(wids), "--limit", str(len(wids))]
            if cfg.get("s1_rules"):
                s1_rules = cfg["s1_rules"]
                if isinstance(s1_rules, list):
                    s1_rules = ",".join(str(r).strip() for r in s1_rules if str(r).strip())
                if s1_rules:
                    cli_args.extend(["--rules", str(s1_rules)])
            if cfg.get("s1_prestigious_only"):
                cli_args.append("--prestigious-only")
            if int(cfg.get("s1_min_cites") or 0) > 0:
                cli_args.extend(["--min-cites", str(int(cfg["s1_min_cites"]))])
            if float(cfg.get("s1_min_expected_impact") or 0.0) > 0.0:
                cli_args.extend(["--min-expected-impact", str(float(cfg["s1_min_expected_impact"]))])
            rc, data = self._claim(cli_args)
            claimed = (data.get("claimed") or []) if rc == 0 else []
            if len(claimed) < len(wids) and cfg.get("s1_fallback_rules"):
                used_wids = {str(h.get("claimed_by") or "") for h in claimed}
                rem_wids = [w for w in wids if w not in used_wids]
                fb_rules = cfg["s1_fallback_rules"]
                if isinstance(fb_rules, list):
                    fb_rules = ",".join(str(r).strip() for r in fb_rules if str(r).strip())
                if fb_rules and rem_wids:
                    fb_args = [
                        "claim-s1",
                        "--worker",
                        rem_wids[0],
                        "--workers",
                        ",".join(rem_wids),
                        "--limit",
                        str(len(rem_wids)),
                        "--rules",
                        str(fb_rules),
                    ]
                    if cfg.get("s1_fallback_prestigious_only", True) or cfg.get("s1_prestigious_only"):
                        fb_args.append("--prestigious-only")
                    if int(cfg.get("s1_min_cites") or 0) > 0:
                        fb_args.extend(["--min-cites", str(int(cfg["s1_min_cites"]))])
                    if float(cfg.get("s1_min_expected_impact") or 0.0) > 0.0:
                        fb_args.extend(["--min-expected-impact", str(float(cfg["s1_min_expected_impact"]))])
                    rc, data = self._claim(fb_args)
                    if rc == 0:
                        claimed.extend(data.get("claimed") or [])
            claimed_with_lane = [("all", hit) for hit in claimed]

        spawned = 0
        for idx, (hit_lane, hit) in enumerate(claimed_with_lane):
            wid = str(hit.get("claimed_by") or wids[idx])
            provider, pcfg = by_worker.get(wid, assignments[min(idx, len(assignments) - 1)][1:])
            self._launch_s1_hit(cfg, wid, provider, pcfg, hit, lane=hit_lane)
            spawned += 1
        return spawned

    def _spawn_s1(self, cfg: dict[str, Any]) -> bool:
        return self._spawn_s1_batch(cfg, 1) > 0

    def _spawn_s2(self, cfg: dict[str, Any]) -> bool:
        plist: list[str] = cfg.get("s2_providers") or []
        if not plist:
            return False
        tried: set[str] = set()
        for _ in range(len(dict.fromkeys(plist))):
            picked = self._pick_provider("s2", cfg, exclude=tried)
            if not picked:
                return False
            provider, pcfg = picked
            tried.add(provider)
            self.seq += 1
            worker_id = f"pool-s2-{provider}-{self.seq}"
            rc, data = self._claim(["claim-s2", "--worker", worker_id, "--model", pcfg["model"]])
            finding = data.get("claimed") if rc == 0 else None
            if not finding:
                continue
            scratch = Path(f"/tmp/{worker_id}")
            scratch.mkdir(parents=True, exist_ok=True)
            prompt = build_s2_prompt(worker_id, pcfg["model"], finding, scratch)
            timeout_sec = int(cfg.get("s2_timeout_sec", 1200))
            s2_pcfg = dict(pcfg)
            if provider == "codex" and cfg.get("s2_codex_effort"):
                s2_pcfg["effort"] = str(cfg["s2_codex_effort"])
            elif provider == "agy" and cfg.get("s2_agy_effort"):
                s2_pcfg["effort"] = str(cfg["s2_agy_effort"])
            cmd, env = build_provider_cmd(provider, s2_pcfg, prompt, timeout_sec=timeout_sec)
            log_file = WORKER_LOG_DIR / f"{worker_id}.log"
            log_fh = log_file.open("w", encoding="utf-8")
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=str(REPO_ROOT),
                env=env,
            )
            self.slots[worker_id] = ActiveSlot(
                slot_id=worker_id,
                stage="s2",
                provider=provider,
                model=pcfg["model"],
                item_id=int(finding["id"]),
                proc=proc,
                scratch_dir=scratch,
                log_file=log_file,
                log_fh=log_fh,
                started_at=time.time(),
                timeout_sec=timeout_sec,
            )
            append_event(
                {
                    "event": "spawn",
                    "stage": "s2",
                    "worker_id": worker_id,
                    "provider": provider,
                    "model": pcfg["model"],
                    "finding_id": finding["id"],
                    "paper_id": finding.get("paper_id"),
                    "stage1_model": finding.get("stage1_model"),
                }
            )
            return True
        return False

    def _spawn_s4(self, cfg: dict[str, Any]) -> bool:
        picked = self._pick_provider("s4", cfg)
        if not picked:
            return False
        provider, pcfg = picked
        self.seq += 1
        worker_id = f"pool-s4-{provider}-{self.seq}"
        rc, data = self._claim(["claim-explainer", "--worker", worker_id])
        finding = data.get("claimed") if rc == 0 else None
        if not finding:
            return False
        scratch = Path(f"/tmp/{worker_id}")
        scratch.mkdir(parents=True, exist_ok=True)
        prompt = build_s4_prompt(worker_id, pcfg["model"], finding, scratch)
        timeout_sec = int(cfg.get("s4_timeout_sec", 600))
        cmd, env = build_provider_cmd(provider, pcfg, prompt, timeout_sec=timeout_sec)
        log_file = WORKER_LOG_DIR / f"{worker_id}.log"
        log_fh = log_file.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(REPO_ROOT),
            env=env,
        )
        self.slots[worker_id] = ActiveSlot(
            slot_id=worker_id,
            stage="s4",
            provider=provider,
            model=pcfg["model"],
            item_id=int(finding["id"]),
            proc=proc,
            scratch_dir=scratch,
            log_file=log_file,
            log_fh=log_fh,
            started_at=time.time(),
            timeout_sec=timeout_sec,
        )
        append_event(
            {
                "event": "spawn",
                "stage": "s4",
                "worker_id": worker_id,
                "provider": provider,
                "model": pcfg["model"],
                "finding_id": finding["id"],
                "paper_id": finding.get("paper_id"),
                "issue_type": finding.get("issue_type"),
            }
        )
        return True

    def _spawn_s5(self, cfg: dict[str, Any]) -> bool:
        picked = self._pick_provider("s5", cfg)
        if not picked:
            return False
        provider, pcfg = picked
        self.seq += 1
        worker_id = f"pool-s5-{provider}-{self.seq}"
        rc, data = self._claim(["claim-discovery", "--worker", worker_id])
        paper = data.get("claimed") if rc == 0 else None
        if not paper:
            return False
        scratch = Path(f"/tmp/{worker_id}")
        scratch.mkdir(parents=True, exist_ok=True)
        prompt = build_s5_prompt(worker_id, pcfg["model"], paper, scratch)
        timeout_sec = int(cfg.get("s5_timeout_sec", 1500))
        cmd, env = build_provider_cmd(provider, pcfg, prompt, timeout_sec=timeout_sec)
        log_file = WORKER_LOG_DIR / f"{worker_id}.log"
        log_fh = log_file.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(REPO_ROOT),
            env=env,
        )
        self.slots[worker_id] = ActiveSlot(
            slot_id=worker_id,
            stage="s5",
            provider=provider,
            model=pcfg["model"],
            item_id=0,
            proc=proc,
            scratch_dir=scratch,
            log_file=log_file,
            log_fh=log_fh,
            started_at=time.time(),
            timeout_sec=timeout_sec,
        )
        append_event(
            {
                "event": "spawn",
                "stage": "s5",
                "worker_id": worker_id,
                "provider": provider,
                "model": pcfg["model"],
                "pmcid": paper.get("pmcid"),
                "journal": paper.get("journal"),
                "citations": paper.get("citations"),
            }
        )
        return True

    def _reap_finished(self) -> None:
        now = time.time()
        done_ids: list[str] = []
        for sid, slot in list(self.slots.items()):
            rc = slot.proc.poll()
            timed_out = False
            if rc is None and (now - slot.started_at) > slot.timeout_sec:
                timed_out = True
                slot.proc.kill()
                try:
                    slot.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                rc = -9
            if rc is None:
                continue
            done_ids.append(sid)
            slot.log_fh.close()
            dur = round(now - slot.started_at, 1)
            tail = ""
            parsed_json: dict[str, Any] | None = None
            try:
                raw = slot.log_file.read_text(errors="ignore")
                tail = raw[-1600:]
                for line in reversed(raw.splitlines()):
                    line = line.strip()
                    if line.startswith("{") and line.endswith("}"):
                        try:
                            parsed_json = json.loads(line)
                            break
                        except json.JSONDecodeError:
                            pass
            except OSError:
                pass
            h = self._get_health(slot.provider)

            # Trust structured CLI JSON status when rc==0, EXCEPT when output contains an explicit quota banner
            # (agy acp emits '⚠ Individual quota reached...' as an assistant text chunk with rc==0).
            tail_low = tail.lower()
            has_quota_banner = (
                "individual quota reached" in tail_low
                or "please upgrade your subscription to increase your limits" in tail_low
            )
            json_ok = (
                rc == 0
                and not has_quota_banner
                and isinstance(parsed_json, dict)
                and parsed_json.get("is_error") is False
                and parsed_json.get("api_error_status") is None
            )
            err_text = ""
            if not json_ok:
                if isinstance(parsed_json, dict) and (parsed_json.get("error") or parsed_json.get("is_error")):
                    err_text = json.dumps(parsed_json).lower()
                else:
                    err_text = tail_low
            is_auth_err = (not json_ok) and any(p in err_text for p in AUTH_ERROR_PATTERNS)
            strict_rate_patterns = (
                "individual quota reached",
                "quota reached",
                "usage limit",
                "rate limit",
                "too many requests",
                "quota exceeded",
            )
            is_rate_err = (not json_ok) and (
                has_quota_banner
                or (isinstance(parsed_json, dict) and parsed_json.get("api_error_status") in (429, 529))
                or any(p in err_text for p in strict_rate_patterns)
                or (rc != 0 and any(p in err_text for p in RATE_LIMIT_PATTERNS))
            )

            if (json_ok or rc == 0) and not is_auth_err and not is_rate_err:
                h.consecutive_errors = 0
                h.completed += 1
                if slot.started_at >= h.cooldown_until:
                    h.probing = False
                for downstream in {"s1": ("s2",), "s5": ("s2",), "s2": ("s4",)}.get(slot.stage, ()):
                    self._wake_stage(downstream)
                self.total_completed += 1
                status = "ok"
            else:
                h.consecutive_errors += 1
                h.failed += 1
                self.total_failed += 1
                release_failed_worker_lease(slot.stage, slot.slot_id)
                if is_auth_err:
                    h.cooldown_until = now + 3600.0  # 1h cooldown until user authenticates CLI
                    h.last_error = "auth_required"
                    status = "auth_error"
                elif is_rate_err:
                    backoff = min(300.0, 20.0 * (2 ** min(h.consecutive_errors - 1, 4)))
                    reset_sec = parsed_json.get("reset_seconds") if isinstance(parsed_json, dict) else None
                    if not isinstance(reset_sec, (int, float)):
                        reset_sec = quota_reset_seconds(tail, datetime.now(timezone.utc))
                    if reset_sec and reset_sec > 0:
                        backoff = min(MAX_QUOTA_COOLDOWN_SEC, max(backoff, float(reset_sec) + 30.0))
                    h.cooldown_until = max(h.cooldown_until, now + backoff)
                    h.probing = True
                    h.last_error = f"rate_limit_backoff_{int(backoff)}s"
                    status = "rate_limited"
                elif timed_out:
                    h.last_error = "timeout"
                    status = "timeout"
                else:
                    backoff = min(300.0, 15.0 * h.consecutive_errors)
                    h.cooldown_until = now + backoff
                    h.last_error = f"rc={rc}"
                    status = f"error_rc_{rc}"

            # Clean up worker scratch directory
            shutil.rmtree(slot.scratch_dir, ignore_errors=True)
            finish_event: dict[str, Any] = {
                "event": "finish",
                "stage": slot.stage,
                "worker_id": slot.slot_id,
                "provider": slot.provider,
                "model": slot.model,
                "item_id": slot.item_id,
                "status": status,
                "rc": rc,
                "duration_sec": dur,
            }
            if slot.lane:
                finish_event["lane"] = slot.lane
            append_event(finish_event)

        for sid in done_ids:
            self.slots.pop(sid, None)

    def _write_state(self, cfg: dict[str, Any]) -> None:
        now = time.time()
        state = {
            "pid": os.getpid(),
            "updated_at": utc_now(),
            "uptime_sec": round(now - self.started_at, 1),
            "free_ram_gb": round(available_ram_gb(), 2),
            "targets": {
                "s1": cfg["s1_target"],
                "s2": cfg["s2_target"],
                "s4": cfg.get("s4_target", 0),
                "s5": cfg.get("s5_target", 0),
            },
            "active_counts": {
                "s1": self._active_by_stage("s1"),
                "s2": self._active_by_stage("s2"),
                "s4": self._active_by_stage("s4"),
                "s5": self._active_by_stage("s5"),
                "total": len(self.slots),
            },
            "active_s1_by_lane": self._active_s1_by_lane(),
            "totals": {"completed": self.total_completed, "failed": self.total_failed},
            "providers": {
                pname: {
                    "completed": h.completed,
                    "failed": h.failed,
                    "consecutive_errors": h.consecutive_errors,
                    "cooldown_remaining_sec": max(0, round(h.cooldown_until - now, 1)),
                    "last_error": h.last_error,
                    "active": self._active_by_provider(pname),
                    "quota_cap_paused": h.quota_cap_paused,
                    "quota_used_pct": h.quota_used_pct,
                    "quota_remaining_pct": h.quota_remaining_pct,
                    "quota_reset_at": h.quota_reset_at,
                    "quota_hours_to_reset": h.quota_hours_to_reset,
                    "quota_surplus_ratio": h.quota_surplus_ratio,
                    "quota_pace_mode": h.quota_pace_mode,
                    "dynamic_max_concurrency": h.dynamic_max_concurrency,
                }
                for pname, h in self.health.items()
            },
            "active_slots": [
                {
                    "slot_id": s.slot_id,
                    "stage": s.stage,
                    "lane": s.lane or None,
                    "provider": s.provider,
                    "model": s.model,
                    "item_id": s.item_id,
                    "elapsed_sec": round(now - s.started_at, 1),
                }
                for s in self.slots.values()
            ],
        }
        tmp = STATE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2) + "\n")
        tmp.replace(STATE_PATH)

    def run(self) -> int:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        WORKER_LOG_DIR.mkdir(parents=True, exist_ok=True)
        PID_PATH.write_text(str(os.getpid()))

        def _handle_stop(_signum, _frame):
            self.running = False

        signal.signal(signal.SIGTERM, _handle_stop)
        signal.signal(signal.SIGINT, _handle_stop)

        append_event({"event": "daemon_start", "pid": os.getpid(), "max_tasks": self.max_tasks})
        try:
            while self.running:
                cfg = load_config()
                self._refresh_quota_caps(cfg)
                self._reap_finished()

                if self.max_tasks > 0 and (self.total_completed + self.total_failed) >= self.max_tasks:
                    if not self.slots:
                        break
                else:
                    ram = available_ram_gb()
                    min_ram = float(cfg.get("min_free_ram_gb", 4.0))
                    if ram >= min_ram:
                        # Prioritize Stage-2 CMV confirmations first so findings go live promptly.
                        for stage in ("s2", "s4", "s5", "s1"):
                            self._fill_stage(stage, cfg, min_ram)

                self._write_state(cfg)
                time.sleep(float(cfg.get("poll_interval_sec", 3.0)))
        finally:
            # Graceful drain/terminate on stop
            for slot in list(self.slots.values()):
                if slot.proc.poll() is None:
                    slot.proc.terminate()
            time.sleep(1.0)
            for slot in list(self.slots.values()):
                if slot.proc.poll() is None:
                    slot.proc.kill()
                release_failed_worker_lease(slot.stage, slot.slot_id)
                try:
                    slot.log_fh.close()
                except Exception:
                    pass
                shutil.rmtree(slot.scratch_dir, ignore_errors=True)
            self.slots.clear()
            if PID_PATH.exists():
                PID_PATH.unlink(missing_ok=True)
            append_event(
                {
                    "event": "daemon_stop",
                    "completed": self.total_completed,
                    "failed": self.total_failed,
                }
            )
        return 0


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config()
    if args.s1 is not None:
        cfg["s1_target"] = args.s1
    if args.s2 is not None:
        cfg["s2_target"] = args.s2
    if args.s4 is not None:
        cfg["s4_target"] = args.s4
    if args.s5 is not None:
        cfg["s5_target"] = args.s5
    if args.s1_providers:
        cfg["s1_providers"] = [p.strip() for p in args.s1_providers.split(",") if p.strip()]
    if args.s2_providers:
        cfg["s2_providers"] = [p.strip() for p in args.s2_providers.split(",") if p.strip()]
    if args.s4_providers:
        cfg["s4_providers"] = [p.strip() for p in args.s4_providers.split(",") if p.strip()]
    if args.s5_providers:
        cfg["s5_providers"] = [p.strip() for p in args.s5_providers.split(",") if p.strip()]
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n")
    sup = WorkerPoolSupervisor(max_tasks=args.max_tasks)
    return sup.run()


def cmd_scale(args: argparse.Namespace) -> int:
    cfg = load_config()
    if args.s1 is not None:
        cfg["s1_target"] = args.s1
    if args.s2 is not None:
        cfg["s2_target"] = args.s2
    if args.s4 is not None:
        cfg["s4_target"] = args.s4
    if args.s5 is not None:
        cfg["s5_target"] = args.s5
    if args.s1_providers:
        cfg["s1_providers"] = [p.strip() for p in args.s1_providers.split(",") if p.strip()]
    if args.s2_providers:
        cfg["s2_providers"] = [p.strip() for p in args.s2_providers.split(",") if p.strip()]
    if args.s4_providers:
        cfg["s4_providers"] = [p.strip() for p in args.s4_providers.split(",") if p.strip()]
    if args.s5_providers:
        cfg["s5_providers"] = [p.strip() for p in args.s5_providers.split(",") if p.strip()]
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n")
    print(
        json.dumps(
            {
                "ok": True,
                "s1_target": cfg["s1_target"],
                "s2_target": cfg["s2_target"],
                "s4_target": cfg.get("s4_target", 0),
                "s5_target": cfg.get("s5_target", 0),
                "s1_providers": cfg["s1_providers"],
                "s2_providers": cfg["s2_providers"],
                "s4_providers": cfg.get("s4_providers", []),
                "s5_providers": cfg.get("s5_providers", []),
            }
        )
    )
    return 0


def cmd_status(_args: argparse.Namespace) -> int:
    pid = int(PID_PATH.read_text().strip()) if PID_PATH.exists() else None
    alive = False
    if pid:
        try:
            os.kill(pid, 0)
            alive = True
        except OSError:
            alive = False
    state = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}
    rc, db_status = run_queue_cli(["status"])
    print(
        json.dumps(
            {
                "daemon_alive": alive,
                "pid": pid,
                "pool_state": state,
                "db_status": db_status if rc == 0 else {},
            },
            indent=2,
            default=str,
        )
    )
    return 0


def cmd_stop(_args: argparse.Namespace) -> int:
    if not PID_PATH.exists():
        print(json.dumps({"ok": True, "note": "no daemon pid file"}))
        return 0
    pid = int(PID_PATH.read_text().strip())
    try:
        os.kill(pid, signal.SIGTERM)
        print(json.dumps({"ok": True, "sent_sigterm": pid}))
    except OSError as exc:
        PID_PATH.unlink(missing_ok=True)
        print(json.dumps({"ok": True, "note": f"stale pid {pid} cleaned ({exc})"}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Multi-provider headless worker pool for Audit Science")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--s1", type=int, default=None)
    r.add_argument("--s2", type=int, default=None)
    r.add_argument("--s4", type=int, default=None)
    r.add_argument("--s5", type=int, default=None)
    r.add_argument("--s1-providers", default="")
    r.add_argument("--s2-providers", default="")
    r.add_argument("--s4-providers", default="")
    r.add_argument("--s5-providers", default="")
    r.add_argument("--max-tasks", type=int, default=0, help="0 = run continuously")
    r.set_defaults(func=cmd_run)

    sc = sub.add_parser("scale")
    sc.add_argument("--s1", type=int, default=None)
    sc.add_argument("--s2", type=int, default=None)
    sc.add_argument("--s4", type=int, default=None)
    sc.add_argument("--s5", type=int, default=None)
    sc.add_argument("--s1-providers", default="")
    sc.add_argument("--s2-providers", default="")
    sc.add_argument("--s4-providers", default="")
    sc.add_argument("--s5-providers", default="")
    sc.set_defaults(func=cmd_scale)

    st = sub.add_parser("status")
    st.set_defaults(func=cmd_status)

    sp = sub.add_parser("stop")
    sp.set_defaults(func=cmd_stop)
    return p


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
