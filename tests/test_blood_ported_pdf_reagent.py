from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BLOOD_DIR = REPO_ROOT / "blood_scanner"


def _ensure_blood_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    env_bin = os.environ.get("BLOOD_SCANNER_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    existing = BLOOD_DIR / "blood_scanner"
    if existing.is_file():
        return existing
    blood_cli = (
        shutil.which("blood")
        or str(Path.home() / ".blood" / "toolchains" / "v0.0.26" / "blood")
        or str(Path.home() / ".blood" / "bin" / "blood")
    )
    if not Path(blood_cli).is_file():
        pytest.skip("blood compiler not installed")
    out_dir = tmp_path_factory.mktemp("blood_bin")
    out_bin = out_dir / "blood_scanner"
    subprocess.run(
        [blood_cli, "build", "--release", "-o", str(out_bin)],
        cwd=str(BLOOD_DIR),
        check=True,
        capture_output=True,
        text=True,
    )
    return out_bin


@pytest.fixture(scope="module")
def blood_bin(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _ensure_blood_binary(tmp_path_factory)


def _build_pdf(pages: list[str]) -> bytes:
    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    n = len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
    offsets.append(len(buf))
    buf.extend(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    offsets.append(len(buf))
    buf.extend(f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {n} >>\nendobj\n".encode())
    for i, content in enumerate(pages):
        p_id = 3 + 2 * i
        c_id = p_id + 1
        c_bytes = content.encode("latin-1")
        offsets.append(len(buf))
        buf.extend(
            f"{p_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {c_id} 0 R >>\nendobj\n".encode()
        )
        offsets.append(len(buf))
        buf.extend(f"{c_id} 0 obj\n<< /Length {len(c_bytes)} >>\nstream\n".encode())
        buf.extend(c_bytes)
        buf.extend(b"\nendstream\nendobj\n")
    total_objs = len(offsets) + 1
    xref = len(buf)
    buf.extend(f"xref\n0 {total_objs}\n0000000000 65535 f \n".encode())
    for off in offsets:
        buf.extend(f"{off:010d} 00000 n \n".encode())
    buf.extend(
        f"trailer\n<< /Size {total_objs} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(buf)


def _scan_paper(
    blood_bin: Path,
    paper_dir: Path,
    *,
    mode: str = "all",
    gencode: Path | None = None,
    gencode_mouse: Path | None = None,
) -> list[dict]:
    cmd = [str(blood_bin), "scan-paper", str(paper_dir), "--mode", mode]
    if gencode is not None:
        cmd.extend(["--gencode", str(gencode)])
    if gencode_mouse is not None:
        cmd.extend(["--gencode-mouse", str(gencode_mouse)])
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    payload = json.loads(proc.stdout)
    return payload.get("hits", [])


def _polyline(pts: list[tuple[float, float]]) -> str:
    parts = [f"{pts[0][0]:.4f} {pts[0][1]:.4f} m"]
    for x, y in pts[1:]:
        parts.append(f"{x:.4f} {y:.4f} l")
    parts.append("S")
    return " ".join(parts) + " "


def _empirical_trace(
    x0: float = 5.0, y0: float = 10.0, sx: float = 1.0, sy: float = 1.0, jitter: float = 0.0
) -> list[tuple[float, float]]:
    ys = [
        10.0, 22.0, 18.0, 35.0, 28.0, 45.0, 20.0, 52.0, 38.0, 60.0, 42.0,
        66.0, 48.0, 70.0, 50.0, 64.0, 40.0, 58.0, 45.0, 68.0, 55.0, 72.0,
    ]
    pts: list[tuple[float, float]] = []
    for i, y in enumerate(ys):
        j = jitter if (i % 3 == 1 and 0 < i < len(ys) - 1) else 0.0
        pts.append((x0 + i * 5.0 * sx, y0 + (y - 10.0) * sy + j))
    return pts


def _km_axes(
    x0: float = 100.0,
    y0: float = 300.0,
    w: float = 240.0,
    h: float = 200.0,
    t_ticks: list[int] | None = None,
) -> str:
    if t_ticks is None:
        t_ticks = [0, 6, 12, 18, 24]
    frame = f"{x0:.1f} {y0:.1f} {w:.1f} {h:.1f} re S "
    y_parts = ["BT /F1 9 Tf"]
    for frac in [0.0, 0.25, 0.50, 0.75, 1.0]:
        yp = y0 + frac * h
        y_parts.append(f"1 0 0 1 {x0 - 24.0:.1f} {yp:.1f} Tm ({frac:.2f}) Tj")
    y_parts.append("ET ")
    x_parts = ["BT /F1 9 Tf"]
    t_max = float(t_ticks[-1])
    for t in t_ticks:
        xp = x0 + (t / t_max) * w
        x_parts.append(f"1 0 0 1 {xp:.1f} {y0 - 16.0:.1f} Tm ({t}) Tj")
    x_parts.append("ET ")
    return frame + " ".join(y_parts) + " ".join(x_parts)


def _km_step_curve(
    steps: list[tuple[float, float]],
    *,
    x0: float = 100.0,
    y0: float = 300.0,
    w: float = 240.0,
    h: float = 200.0,
    t_max: float = 24.0,
) -> str:
    """Build orthogonal KM step polyline from [(t, S), ...] starting at (0, 1.0)."""
    pts: list[tuple[float, float]] = [(x0, y0 + steps[0][1] * h)]
    cur_s = steps[0][1]
    for t, s in steps[1:]:
        xp = x0 + (t / t_max) * w
        pts.append((xp, y0 + cur_s * h))
        if abs(s - cur_s) > 1e-6:
            pts.append((xp, y0 + s * h))
            cur_s = s
    return _polyline(pts)


def _risk_table_pdf(
    rows: list[tuple[str, list[str]]],
    *,
    x0: float = 100.0,
    y_hdr: float = 250.0,
    w: float = 240.0,
    n_cols: int = 5,
    header: str = "Number at risk",
) -> str:
    parts = ["BT /F1 9 Tf"]
    parts.append(f"1 0 0 1 {x0 - 45.0:.1f} {y_hdr:.1f} Tm ({header}) Tj")
    for r_idx, (label, vals) in enumerate(rows):
        yr = y_hdr - 18.0 * (r_idx + 1)
        parts.append(f"1 0 0 1 {x0 - 45.0:.1f} {yr:.1f} Tm ({label}) Tj")
        denom = max(1, n_cols - 1)
        for c_idx, val in enumerate(vals):
            xc = x0 + (c_idx / denom) * w
            parts.append(f"1 0 0 1 {xc:.1f} {yr:.1f} Tm ({val}) Tj")
    parts.append("ET ")
    return " ".join(parts)


def _rc(seq: str) -> str:
    tr = str.maketrans("ACGTUacgtu", "TGCAAtgcaa")
    return seq.translate(tr)[::-1]


# =============================================================================
# 1. trace_clone (batch_v3/trace_clone) — TP + FP tests
# =============================================================================


def test_trace_clone_affine_scaled_no_duplicate(blood_bin: Path, tmp_path: Path) -> None:
    pdir = tmp_path / "PMC_TC_AFFINE"
    pdir.mkdir()
    frame = "0 0 120 80 re S "
    tr = _polyline(_empirical_trace())
    content = f"q 1 0 0 1 30 400 cm {frame}{tr} Q q 1.45 0 0 1.35 220 400 cm {frame}{tr} Q"
    (pdir / "paper.pdf").write_bytes(_build_pdf([content]))

    hits = _scan_paper(blood_bin, pdir, mode="pdf")
    tc_hits = [h for h in hits if h["rule"] == "trace_clone"]
    dup_hits = [h for h in hits if h["rule"] == "pdf_duplicate_trace"]
    assert len(tc_hits) == 1, f"expected 1 trace_clone hit, got {hits}"
    assert tc_hits[0]["scanner_name"] == "batch_v3/trace_clone"
    assert len(dup_hits) == 0, "must not double-emit pdf_duplicate_trace on affine-scaled pair"
    detail = json.loads(tc_hits[0]["detail_json"])
    assert detail["match_kind"] == "affine_scaled"


def test_trace_clone_tolerance_band(blood_bin: Path, tmp_path: Path) -> None:
    pdir = tmp_path / "PMC_TC_TOL"
    pdir.mkdir()
    frame = "0 0 120 80 re S "
    tr1 = _polyline(_empirical_trace(jitter=0.0))
    # 0.04pt jitter over 62pt span -> normalized residual ~0.00065 (inside (0.0001, 0.002])
    tr2 = _polyline(_empirical_trace(jitter=0.04))
    content = f"q 1 0 0 1 30 400 cm {frame}{tr1} Q q 1 0 0 1 220 400 cm {frame}{tr2} Q"
    (pdir / "paper.pdf").write_bytes(_build_pdf([content]))

    hits = _scan_paper(blood_bin, pdir, mode="pdf")
    tc_hits = [h for h in hits if h["rule"] == "trace_clone"]
    assert len(tc_hits) == 1, f"expected trace_clone in (0.0001, 0.002] residual band, got {hits}"
    assert tc_hits[0]["scanner_name"] == "batch_v3/trace_clone"


def test_trace_clone_partial_splice(blood_bin: Path, tmp_path: Path) -> None:
    pdir = tmp_path / "PMC_TC_SPLICE"
    pdir.mkdir()
    core = _empirical_trace(x0=20.0, y0=12.0)  # 22 empirical vertices
    # Curve A: 4 unique prefix points + 22 core points + 2 unique suffix points (28 pts)
    curve_a = [(5.0, 15.0), (9.0, 30.0), (13.0, 12.0), (16.0, 26.0)] + core + [(130.0, 40.0), (136.0, 22.0)]
    # Curve B: 6 different prefix points + affine-scaled/shifted 22 core points + 5 different suffix points (33 pts)
    scaled_core = [(35.0 + (x - 20.0) * 1.15, 18.0 + (y - 12.0) * 0.85) for x, y in core]
    curve_b = (
        [(5.0, 62.0), (10.0, 48.0), (15.0, 65.0), (20.0, 38.0), (25.0, 52.0), (30.0, 20.0)]
        + scaled_core
        + [(162.0, 55.0), (168.0, 25.0), (174.0, 68.0), (180.0, 30.0), (186.0, 74.0)]
    )
    page1 = f"0 0 160 100 re S {_polyline(curve_a)}"
    page2 = f"20 200 200 100 re S q 1 0 0 1 20 200 cm {_polyline(curve_b)} Q"
    (pdir / "paper.pdf").write_bytes(_build_pdf([page1, page2]))

    hits = _scan_paper(blood_bin, pdir, mode="pdf")
    tc_hits = [h for h in hits if h["rule"] == "trace_clone"]
    assert len(tc_hits) == 1, f"expected partial_splice trace_clone, got {hits}"
    detail = json.loads(tc_hits[0]["detail_json"])
    assert detail["match_kind"] == "partial_splice"
    assert detail["matched_len"] >= 18


def test_trace_clone_staircase_km_clone(blood_bin: Path, tmp_path: Path) -> None:
    pdir = tmp_path / "PMC_TC_STAIR"
    pdir.mkdir()
    steps = [
        (0.0, 1.0), (2.0, 0.92), (4.0, 0.83), (6.0, 0.78), (9.0, 0.67),
        (11.0, 0.61), (14.0, 0.51), (17.0, 0.44), (20.0, 0.35), (22.0, 0.28), (24.0, 0.20),
    ]
    c1 = _km_step_curve(steps, x0=40.0, y0=420.0, w=180.0, h=140.0)
    c2 = _km_step_curve(steps, x0=300.0, y0=420.0, w=180.0, h=140.0)
    content = (
        "BT /F1 10 Tf 1 0 0 1 40 600 Tm (Kaplan-Meier overall survival across cohorts) Tj ET "
        f"40 420 180 140 re S {c1} 300 420 180 140 re S {c2}"
    )
    (pdir / "paper.pdf").write_bytes(_build_pdf([content]))

    hits = _scan_paper(blood_bin, pdir, mode="pdf")
    tc_hits = [h for h in hits if h["rule"] == "trace_clone"]
    assert len(tc_hits) == 1, f"expected staircase_clone trace_clone, got {hits}"
    assert json.loads(tc_hits[0]["detail_json"])["match_kind"] == "staircase_clone"


def test_trace_clone_compact_spectrum_trace(blood_bin: Path, tmp_path: Path) -> None:
    pdir = tmp_path / "PMC_TC_COMPACT"
    pdir.mkdir()
    # Compact height bh = 14pt (< 25pt threshold of pdf_duplicate_trace)
    pts = _empirical_trace(x0=5.0, y0=6.0, sx=1.0, sy=0.22)
    tr = _polyline(pts)
    frame = "0 0 120 40 re S "
    content = f"q 1 0 0 1 30 400 cm {frame}{tr} Q q 1 0 0 1 220 400 cm {frame}{tr} Q"
    (pdir / "paper.pdf").write_bytes(_build_pdf([content]))

    hits = _scan_paper(blood_bin, pdir, mode="pdf")
    tc_hits = [h for h in hits if h["rule"] == "trace_clone"]
    assert len(tc_hits) == 1, f"expected compact-height trace_clone, got {hits}"


def test_trace_clone_fp_guards(blood_bin: Path, tmp_path: Path) -> None:
    # 1. Smooth parabola / analytical power curve inside frames -> 0 hits
    p1 = tmp_path / "FP_SMOOTH"
    p1.mkdir()
    parabola = _polyline([(5.0 + i * 4.5, 5.0 + (i * i) * 0.12) for i in range(24)])
    frame = "0 0 120 80 re S "
    (p1 / "paper.pdf").write_bytes(
        _build_pdf([f"q 1 0 0 1 30 400 cm {frame}{parabola} Q q 1.3 0 0 1.2 220 400 cm {frame}{parabola} Q"])
    )
    assert _scan_paper(blood_bin, p1, mode="pdf") == []

    # 2. Frameless schematic trace & Bezier curve -> 0 hits
    p2 = tmp_path / "FP_FRAMELESS_BEZIER"
    p2.mkdir()
    tr = _polyline(_empirical_trace())
    bezier = "5 10 m " + " ".join(
        f"{5 + i * 4} {15 + (i % 2) * 35} {7 + i * 4} {55 - (i % 2) * 35} {9 + i * 4} {20 + (i % 3) * 15} c"
        for i in range(10)
    ) + " S"
    (p2 / "paper.pdf").write_bytes(
        _build_pdf([
            f"q 1 0 0 1 30 400 cm {tr} Q q 1.4 0 0 1.3 220 400 cm {tr} Q "
            f"q 1 0 0 1 30 200 cm {frame}{bezier} Q q 1.4 0 0 1.3 220 200 cm {frame}{bezier} Q"
        ])
    )
    assert _scan_paper(blood_bin, p2, mode="pdf") == []

    # 3. Caption-disclosed shared reference curve -> 0 hits
    p3 = tmp_path / "FP_SHARED_REF"
    p3.mkdir()
    ref_txt = "BT /F1 10 Tf 1 0 0 1 30 600 Tm (Panel B plots the same data as in panel A as a reference curve) Tj ET "
    (p3 / "paper.pdf").write_bytes(
        _build_pdf([f"{ref_txt} q 1 0 0 1 30 400 cm {frame}{tr} Q q 1.4 0 0 1.3 220 400 cm {frame}{tr} Q"])
    )
    assert _scan_paper(blood_bin, p3, mode="pdf") == []

    # 4. Duplicate identical page text across main + supplement PDF -> 0 hits
    p4 = tmp_path / "FP_DUP_PAGE"
    p4.mkdir()
    long_txt = (
        "BT /F1 10 Tf 1 0 0 1 30 650 Tm "
        "(Supplementary Figure S3 characterization of compound 4c across identical replicate experimental panels in the combined manuscript PDF) Tj ET "
    )
    pg_a = f"{long_txt} q 1 0 0 1 30 400 cm {frame}{tr} Q"
    pg_b = f"{long_txt} q 1.3 0 0 1.2 150 380 cm {frame}{tr} Q"
    (p4 / "paper.pdf").write_bytes(_build_pdf([pg_a, pg_b]))
    assert _scan_paper(blood_bin, p4, mode="pdf") == []

    # 5. Miniature workflow thumbnail preview (<15% area) -> 0 hits
    p5 = tmp_path / "FP_THUMBNAIL"
    p5.mkdir()
    wf_txt = "BT /F1 10 Tf 1 0 0 1 30 650 Tm (Figure 1. Overall study design and analytic pipeline overview) Tj ET "
    (p5 / "paper.pdf").write_bytes(
        _build_pdf([
            f"{wf_txt} q 0.35 0 0 0.35 30 500 cm {frame}{tr} Q",
            f"q 1.5 0 0 1.5 100 300 cm {frame}{tr} Q",
        ])
    )
    assert _scan_paper(blood_bin, p5, mode="pdf") == []


# =============================================================================
# 2. cross_modal_km_closure (batch_v11/cross_modal_km_closure) — TP + FP tests
# =============================================================================


def test_km_closure_risk_set_monotonicity(blood_bin: Path, tmp_path: Path) -> None:
    pdir = tmp_path / "PMC_KM_MONO"
    pdir.mkdir()
    steps = [(0, 1.0), (3, 0.85), (6, 0.72), (10, 0.56), (14, 0.44), (18, 0.36), (24, 0.25)]
    content = (
        "BT /F1 10 Tf 1 0 0 1 100 540 Tm (Kaplan-Meier overall survival, months) Tj ET "
        + _km_axes()
        + _km_step_curve(steps)
        + _risk_table_pdf([("Crizotinib", ["58", "48", "66", "22", "12"])])
    )
    (pdir / "paper.pdf").write_bytes(_build_pdf([content]))

    hits = _scan_paper(blood_bin, pdir, mode="pdf")
    km = [h for h in hits if h["rule"] == "cross_modal_km_closure"]
    assert len(km) == 1, f"expected cross_modal_km_closure monotonicity hit, got {hits}"
    assert km[0]["scanner_name"] == "batch_v11/cross_modal_km_closure"
    assert json.loads(km[0]["detail_json"])["check"] == "km_risk_set_monotonicity"


def test_km_closure_step_exceeds_risk_drop(blood_bin: Path, tmp_path: Path) -> None:
    pdir = tmp_path / "PMC_KM_STEP_DROP"
    pdir.mkdir()
    # S drops from 1.00 to 0.72 over [0, 6] (consistent with 100->70), then drops 0.72 -> 0.50 over [6, 12]
    # while risk table drops only 70 -> 69 (impossible: requires >= 19 events!)
    steps = [(0, 1.0), (2, 0.90), (4, 0.80), (6, 0.72), (8, 0.62), (10, 0.55), (12, 0.50), (18, 0.42), (24, 0.35)]
    content = (
        "BT /F1 10 Tf 1 0 0 1 100 540 Tm (Kaplan-Meier overall survival, months) Tj ET "
        + _km_axes()
        + _km_step_curve(steps)
        + _risk_table_pdf([("Treatment", ["100", "70", "69", "40", "25"])])
    )
    (pdir / "paper.pdf").write_bytes(_build_pdf([content]))

    hits = _scan_paper(blood_bin, pdir, mode="pdf")
    km = [h for h in hits if h["rule"] == "cross_modal_km_closure"]
    assert len(km) == 1, f"expected km_step_exceeds_risk_drop, got {hits}"
    assert json.loads(km[0]["detail_json"])["check"] == "km_step_exceeds_risk_drop"


def test_km_closure_median_survival_mismatch(blood_bin: Path, tmp_path: Path) -> None:
    pdir = tmp_path / "PMC_KM_MEDIAN"
    pdir.mkdir()
    # Curve clearly crosses 0.50 at t = 12 months
    steps = [(0, 1.0), (3, 0.86), (6, 0.72), (9, 0.60), (12, 0.48), (16, 0.36), (20, 0.28), (24, 0.20)]
    content = (
        "BT /F1 10 Tf 1 0 0 1 100 540 Tm "
        "(Kaplan-Meier overall survival curve. Median overall survival was 22.5 months.) Tj "
        "1 0 0 1 190 264 Tm (Time (months)) Tj ET "
        + _km_axes()
        + _km_step_curve(steps)
    )
    (pdir / "paper.pdf").write_bytes(_build_pdf([content]))

    hits = _scan_paper(blood_bin, pdir, mode="pdf")
    km = [h for h in hits if h["rule"] == "cross_modal_km_closure"]
    assert len(km) == 1, f"expected km_median_survival_mismatch, got {hits}"
    assert json.loads(km[0]["detail_json"])["check"] == "km_median_survival_mismatch"


def test_km_closure_directed_hr_inversion(blood_bin: Path, tmp_path: Path) -> None:
    pdir = tmp_path / "PMC_KM_HR_INV"
    pdir.mkdir()
    # Drug A stays high (0.85..0.75); Placebo drops steeply (0.85..0.20)
    # Yet printed HR (Drug A vs Placebo) = 2.40 (95% CI 1.60-3.60) -> inverted!
    steps_a = [(0, 1.0), (4, 0.94), (8, 0.88), (12, 0.84), (16, 0.80), (20, 0.76), (24, 0.74)]
    steps_b = [(0, 1.0), (4, 0.76), (8, 0.56), (12, 0.42), (16, 0.32), (20, 0.24), (24, 0.18)]
    labels_pdf = (
        "BT /F1 9 Tf "
        "1 0 0 1 346 448 Tm (Drug A) Tj "
        "1 0 0 1 346 336 Tm (Placebo) Tj "
        "1 0 0 1 100 540 Tm (Kaplan-Meier overall survival: HR (Drug A vs Placebo) = 2.40, 95% CI 1.60-3.60) Tj ET "
    )
    content = _km_axes() + _km_step_curve(steps_a) + _km_step_curve(steps_b) + labels_pdf
    (pdir / "paper.pdf").write_bytes(_build_pdf([content]))

    hits = _scan_paper(blood_bin, pdir, mode="pdf")
    km = [h for h in hits if h["rule"] == "cross_modal_km_closure"]
    assert len(km) == 1, f"expected km_hr_direction_inversion, got {hits}"
    assert json.loads(km[0]["detail_json"])["check"] == "km_hr_direction_inversion"


def test_km_closure_guyot_logrank_contradiction(blood_bin: Path, tmp_path: Path) -> None:
    pdir = tmp_path / "PMC_KM_GUYOT"
    pdir.mkdir()
    # Two nearly identical curves with identical risk counts, yet paper claims log-rank p < 0.001!
    steps_a = [(0, 1.0), (3, 0.90), (6, 0.80), (9, 0.70), (12, 0.60), (18, 0.50), (24, 0.40)]
    steps_b = [(0, 1.0), (3, 0.89), (6, 0.79), (9, 0.69), (12, 0.59), (18, 0.49), (24, 0.39)]
    content = (
        "BT /F1 10 Tf 1 0 0 1 100 540 Tm (Kaplan-Meier overall survival, log-rank p < 0.001) Tj ET "
        + _km_axes()
        + _km_step_curve(steps_a)
        + _km_step_curve(steps_b)
        + _risk_table_pdf([
            ("Arm A", ["60", "48", "36", "30", "24"]),
            ("Arm B", ["60", "47", "35", "29", "23"]),
        ])
    )
    (pdir / "paper.pdf").write_bytes(_build_pdf([content]))

    hits = _scan_paper(blood_bin, pdir, mode="pdf")
    km = [h for h in hits if h["rule"] == "cross_modal_km_closure"]
    assert len(km) == 1, f"expected km_guyot_logrank_contradiction, got {hits}"
    assert json.loads(km[0]["detail_json"])["check"] == "km_guyot_logrank_contradiction"


def test_km_closure_fp_guards(blood_bin: Path, tmp_path: Path) -> None:
    steps = [(0, 1.0), (3, 0.86), (6, 0.72), (9, 0.60), (12, 0.48), (16, 0.36), (20, 0.28), (24, 0.20)]

    # 1. Clean concordant KM plot + risk table + matching median (12.8 within tolerance of 12.0) -> 0 hits
    p1 = tmp_path / "FP_KM_CLEAN"
    p1.mkdir()
    content1 = (
        "BT /F1 10 Tf 1 0 0 1 100 540 Tm "
        "(Kaplan-Meier overall survival. Median overall survival was 12.8 months.) Tj "
        "1 0 0 1 190 264 Tm (Time (months)) Tj ET "
        + _km_axes()
        + _km_step_curve(steps)
        + _risk_table_pdf([("Drug", ["100", "70", "46", "30", "18"])])
    )
    (p1 / "paper.pdf").write_bytes(_build_pdf([content1]))
    assert _scan_paper(blood_bin, p1, mode="pdf") == []

    # 2. Delayed/staggered entry -> 0 hits even when risk set rises
    p2 = tmp_path / "FP_KM_DELAYED"
    p2.mkdir()
    content2 = (
        "BT /F1 10 Tf 1 0 0 1 100 540 Tm "
        "(Kaplan-Meier overall survival with staggered entry and left-truncation) Tj ET "
        + _km_axes()
        + _km_step_curve(steps)
        + _risk_table_pdf([("Cohort", ["58", "48", "66", "22", "12"])])
    )
    (p2 / "paper.pdf").write_bytes(_build_pdf([content2]))
    assert _scan_paper(blood_bin, p2, mode="pdf") == []

    # 3. Split-digit, space-thousands, and interleaved two-arm extraction artifacts -> 0 hits
    for idx, (lbl, vals) in enumerate([
        ("SplitDigit", ["38", "14", "1", "0", "1", "0"]),
        ("SpaceThousands", ["10", "189", "9702", "9235", "8793"]),
        ("Interleaved", ["313", "316", "272", "309", "253", "303"]),
    ]):
        pd = tmp_path / f"FP_KM_ART_{idx}"
        pd.mkdir()
        c = (
            "BT /F1 10 Tf 1 0 0 1 100 540 Tm (Kaplan-Meier overall survival, months) Tj ET "
            + _km_axes(t_ticks=[0, 4, 8, 12, 16, 20] if len(vals) == 6 else [0, 6, 12, 18, 24])
            + _km_step_curve(steps, t_max=20.0 if len(vals) == 6 else 24.0)
            + _risk_table_pdf([(lbl, vals)], n_cols=len(vals))
        )
        (pd / "paper.pdf").write_bytes(_build_pdf([c]))
        km = [h for h in _scan_paper(blood_bin, pd, mode="pdf") if h["rule"] == "cross_modal_km_closure"]
        assert km == [], f"{lbl} extraction artifact should not fire, got {km}"

    # 4. Non-KM electrophysiology waveform -> 0 hits
    p4 = tmp_path / "FP_KM_NONKM"
    p4.mkdir()
    content4 = (
        "BT /F1 10 Tf 1 0 0 1 100 540 Tm (Electrophysiology voltage waveform trace) Tj ET "
        + _km_axes()
        + _km_step_curve(steps)
        + _risk_table_pdf([("Channel", ["58", "48", "66", "22", "12"])])
    )
    (p4 / "paper.pdf").write_bytes(_build_pdf([content4]))
    assert _scan_paper(blood_bin, p4, mode="pdf") == []


# =============================================================================
# 3. gene_targeting_control (batch_v3/gene_targeting_control) — TP + FP tests
# =============================================================================


def _write_fastas(tmp_path: Path) -> tuple[Path, Path]:
    seq_map4k4 = "ACTGGACTTAACGTACGAT"       # 19 nt
    seq_pak4 = "GCTAGCATGCATGCTAGCATGCA"     # 23 nt
    seq_pop7 = "TCGATGCTAGCAATGCTAGC"        # 20 nt
    seq_ambig = "CATGCATGCATTAGCGATCG"       # 20 nt (in 2 genes)
    seq_pseudo = "GTACGTACGTACGTTAGCTA"      # 20 nt (pseudogene only)
    seq_actb_m = "AGGTCGGTGTGAACGGATTTG"     # 21 nt (mouse Actb)

    human_fa = tmp_path / "gencode_human.fa"
    human_fa.write_text(
        f">ENST1|ENSG1|x|x|MAP4K4-201|MAP4K4|200|protein_coding|\nAAA{seq_map4k4}GGG\n"
        f">ENST2|ENSG2|x|x|PAK4-201|PAK4|200|protein_coding|\nCCC{seq_pak4}TTT\n"
        f">ENST3|ENSG3|x|x|POP7-201|POP7|200|protein_coding|\nGGG{seq_pop7}AAA\n"
        f">ENST4|ENSG4|x|x|DUAL1-201|DUAL1|200|protein_coding|\nAA{seq_ambig}TT\n"
        f">ENST5|ENSG5|x|x|DUAL2-201|DUAL2|200|protein_coding|\nCC{seq_ambig}GG\n"
        f">ENST6|ENSG6|x|x|PSEUDO1-201|PSEUDO1|200|processed_pseudogene|\nTT{seq_pseudo}AA\n"
        f">ENST7|ENSG7|x|x|COMMHIT-201|COMMHIT|200|protein_coding|\n"
        "AATTCTCCGAACGTGTCACGTTTCCTAAGGTTAAGTCGCCCTCGCAACAAGATGAAGAGCACCAATAGCGACTAAACACATCAA\n"
    )
    mouse_fa = tmp_path / "gencode_mouse.fa"
    mouse_fa.write_text(
        f">ENSMUST1|ENSMUSG1|x|x|Actb-201|Actb|200|protein_coding|\nAA{seq_actb_m}TT\n"
    )
    return human_fa, mouse_fa


def test_gene_targeting_control_tps(blood_bin: Path, tmp_path: Path) -> None:
    human_fa, mouse_fa = _write_fastas(tmp_path)
    seq_map4k4 = "ACTGGACTTAACGTACGAT"
    seq_pak4_1mm = "GCTAGCATGCAGGCTAGCATGCA"  # 1 mismatch vs PAK4 (23 nt)
    seq_pop7 = "TCGATGCTAGCAATGCTAGC"
    hairpin_map4k4 = f"CCGG{seq_map4k4}CTCGAG{_rc(seq_map4k4)}TTTTTG"
    seq_actb_m = "AGGTCGGTGTGAACGGATTTG"

    # TP 1: Table si-NC matching MAP4K4 (with TT overhang)
    d1 = tmp_path / "PMC_GTC_TABLE"
    d1.mkdir()
    (d1 / "paper.xml").write_text(
        f'<article article-type="research-article"><body><sec><title>Methods</title>'
        f'<table-wrap><label>Table 1</label><caption><p>siRNA sequences</p></caption>'
        f'<table><thead><tr><th>Name</th><th>Sequence</th></tr></thead>'
        f'<tbody><tr><td>si-NC</td><td>5\'-{seq_map4k4}TT-3\'</td></tr></tbody></table>'
        f'</table-wrap></sec></body></article>'
    )
    h1 = [h for h in _scan_paper(blood_bin, d1, mode="xml", gencode=human_fa) if h["rule"] == "gene_targeting_control"]
    assert len(h1) == 1
    assert h1[0]["scanner_name"] == "batch_v3/gene_targeting_control"
    det1 = json.loads(h1[0]["detail_json"])
    assert det1["matched_gene"] == "MAP4K4" and det1["mismatches"] == 0

    # TP 2: shNT hairpin stem + prose Ctrl crRNA
    d2 = tmp_path / "PMC_GTC_HAIRPIN_CRRNA"
    d2.mkdir()
    (d2 / "paper.xml").write_text(
        f'<article article-type="research-article"><body><sec><title>Methods</title>'
        f'<p>Non-targeting shNT: {hairpin_map4k4}; Ctrl crRNA: 5\'-{seq_pop7}-3\'.</p>'
        f'</sec></body></article>'
    )
    h2 = [h for h in _scan_paper(blood_bin, d2, mode="xml", gencode=human_fa) if h["rule"] == "gene_targeting_control"]
    assert len(h2) == 1  # grouped lead with match_count == 2
    det2 = json.loads(h2[0]["detail_json"])
    assert det2.get("match_count") == 2

    # TP 3: 23-nt negative control with 1 mismatch to PAK4
    d3 = tmp_path / "PMC_GTC_1MM"
    d3.mkdir()
    (d3 / "paper.xml").write_text(
        f'<article article-type="research-article"><body><sec><title>Methods</title>'
        f'<p>Scrambled sgRNA: {seq_pak4_1mm}.</p></sec></body></article>'
    )
    h3 = [h for h in _scan_paper(blood_bin, d3, mode="xml", gencode=human_fa) if h["rule"] == "gene_targeting_control"]
    assert len(h3) == 1
    det3 = json.loads(h3[0]["detail_json"])
    assert det3["matched_gene"] == "PAK4" and det3["mismatches"] == 1

    # TP 4: Mouse study shCtrl matching mouse Actb
    d4 = tmp_path / "PMC_GTC_MOUSE"
    d4.mkdir()
    (d4 / "paper.xml").write_text(
        f'<article article-type="research-article"><body><sec><title>Methods</title>'
        f'<p>C57BL/6 mice were transduced with mouse shCtrl: {seq_actb_m}.</p></sec></body></article>'
    )
    h4 = [
        h
        for h in _scan_paper(blood_bin, d4, mode="xml", gencode=human_fa, gencode_mouse=mouse_fa)
        if h["rule"] == "gene_targeting_control"
    ]
    assert len(h4) == 1
    assert json.loads(h4[0]["detail_json"])["matched_gene"] == "ACTB"


def test_gene_targeting_control_fps(blood_bin: Path, tmp_path: Path) -> None:
    human_fa, mouse_fa = _write_fastas(tmp_path)
    seq_map4k4 = "ACTGGACTTAACGTACGAT"
    seq_ambig = "CATGCATGCATTAGCGATCG"
    seq_pseudo = "GTACGTACGTACGTTAGCTA"

    cases = [
        # Commercial standard scrambles (Qiagen/GenePharma, Addgene pLKO.1, Sigma SHC002, Dharmacon #1)
        (
            "FP_COMMERCIAL",
            "<p>Negative control siRNA: UUCUCCGAACGUGUCACGUTT; "
            "scrambled shRNA: CCTAAGGTTAAGTCGCCCTCG; "
            "shNT: CAACAAGATGAAGAGCACCAA; "
            "non-targeting siRNA: UAGCGACUAAACACAUCAA.</p>",
        ),
        # PCR / genotyping / SNP table with 'nc transcript variant' (DB FP #254924 / #254836 / #256016)
        (
            "FP_PCR_SNP",
            f"<table-wrap><label>Table 4</label><caption><p>PCR primers for IL6 polymorphisms</p></caption>"
            f"<table><thead><tr><th>SNP</th><th>Forward</th><th>Reverse</th></tr></thead>"
            f"<tbody><tr><td>rs1800796 nc transcript variant</td><td>{seq_map4k4}</td><td>AGCAAAGGCTATGGCACGT</td></tr></tbody>"
            f"</table></table-wrap>",
        ),
        # ChIP PCR negative control primer (DB FP #272787)
        (
            "FP_CHIP",
            f"<table-wrap><label>Table 1</label><caption><p>ChIP-qPCR primers</p></caption>"
            f"<table><thead><tr><th>Locus</th><th>Forward</th><th>Reverse</th></tr></thead>"
            f"<tbody><tr><td>Negative control 2</td><td>{seq_map4k4}</td><td>AGCAAAGGCTATGGCACGT</td></tr></tbody>"
            f"</table></table-wrap>",
        ),
        # Pseudogene-only match, multi-gene ambiguous match, short 16-nt oligo, unattached prose bleed
        (
            "FP_PSEUDO_AMBIG_BLEED",
            f"<p>si-NC: {seq_pseudo}; shCtrl: {seq_ambig}; siNT: ACGTACGTACCTGCTA; "
            f"Values were normalized to negative control and verified by PCR primer {seq_map4k4}.</p>",
        ),
    ]
    for name, body in cases:
        d = tmp_path / name
        d.mkdir()
        (d / "paper.xml").write_text(
            f'<article article-type="research-article"><body><sec><title>Methods</title>{body}</sec></body></article>'
        )
        hits = [
            h
            for h in _scan_paper(blood_bin, d, mode="xml", gencode=human_fa, gencode_mouse=mouse_fa)
            if h["rule"] == "gene_targeting_control"
        ]
        assert hits == [], f"{name} should not fire gene_targeting_control, got {hits}"
