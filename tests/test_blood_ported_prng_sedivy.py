from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import time
from pathlib import Path

import openpyxl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BLOOD_DIR = REPO_ROOT / "blood_scanner"


# ---------------------------------------------------------------------------
# Pure-Python reference PRNG generators (zero numpy/scipy test dependency)
# ---------------------------------------------------------------------------


class _MT19937:
    def __init__(self, state: list[int]) -> None:
        self.mt = list(state)
        self.idx = 624

    @classmethod
    def from_genrand(cls, seed: int) -> "_MT19937":
        mt = [0] * 624
        mt[0] = seed & 0xFFFFFFFF
        for i in range(1, 624):
            prev = mt[i - 1]
            mt[i] = (1812433253 * (prev ^ (prev >> 30)) + i) & 0xFFFFFFFF
        return cls(mt)

    @classmethod
    def from_r_seed(cls, seed: int) -> "_MT19937":
        s = seed & 0xFFFFFFFF
        for _ in range(51):
            s = (69069 * s + 1) & 0xFFFFFFFF
        mt = []
        for _ in range(624):
            s = (69069 * s + 1) & 0xFFFFFFFF
            mt.append(s)
        return cls(mt)

    def _twist(self) -> None:
        for kk in range(227):
            y = (self.mt[kk] & 0x80000000) | (self.mt[kk + 1] & 0x7FFFFFFF)
            self.mt[kk] = self.mt[kk + 397] ^ (y >> 1) ^ (0x9908B0DF if (y & 1) else 0)
        for kk in range(227, 623):
            y = (self.mt[kk] & 0x80000000) | (self.mt[kk + 1] & 0x7FFFFFFF)
            self.mt[kk] = self.mt[kk - 227] ^ (y >> 1) ^ (0x9908B0DF if (y & 1) else 0)
        y = (self.mt[623] & 0x80000000) | (self.mt[0] & 0x7FFFFFFF)
        self.mt[623] = self.mt[396] ^ (y >> 1) ^ (0x9908B0DF if (y & 1) else 0)
        self.idx = 0

    def next_u32(self) -> int:
        if self.idx >= 624:
            self._twist()
        y = self.mt[self.idx]
        self.idx += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y & 0xFFFFFFFF

    def next_f64_53(self) -> float:
        a = self.next_u32() >> 5
        b = self.next_u32() >> 6
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0)


def _matlab_zig() -> tuple[list[float], list[float]]:
    x = [0.0] * 257
    x[255] = 3.654152885361009
    x[256] = 3.91075795952492
    for i in range(254, 0, -1):
        a = x[i + 1]
        x[i] = math.sqrt(-2.0 * math.log(0.004928673233974655 / a + math.exp(-0.5 * a * a)))
    d = [math.exp(-0.5 * v * v) for v in x]
    return x, d


def _gen_matlab_normal(seed: int, n: int) -> list[float]:
    mt = _MT19937.from_genrand(seed or 5489)
    x, d = _matlab_zig()
    out: list[float] = []
    while len(out) < n:
        a, b = mt.next_u32(), mt.next_u32()
        i = (b >> 24) + 1
        v = (((a >> 3) * (1 << 24) + (b & 0xFFFFFF)) * (2.0**-52) - 1.0) * x[i]
        if abs(v) >= x[i - 1]:
            if i == 256:
                while True:
                    t = -math.log(mt.next_f64_53()) / x[255]
                    if -2.0 * math.log(mt.next_f64_53()) >= t * t:
                        v = math.copysign(x[255] + t, v)
                        break
            elif d[i] + mt.next_f64_53() * (d[i - 1] - d[i]) >= math.exp(-0.5 * v * v):
                continue
        out.append(v)
    return out


def _gen_matlab_uniform(seed: int, n: int) -> list[float]:
    mt = _MT19937.from_genrand(seed or 5489)
    return [mt.next_f64_53() for _ in range(n)]


def _gen_numpy_mt_normal(seed: int, n: int) -> list[float]:
    mt = _MT19937.from_genrand(seed)
    out: list[float] = []
    spare: float | None = None
    while len(out) < n:
        if spare is not None:
            out.append(spare)
            spare = None
            continue
        while True:
            x1 = 2.0 * mt.next_f64_53() - 1.0
            x2 = 2.0 * mt.next_f64_53() - 1.0
            r2 = x1 * x1 + x2 * x2
            if 0.0 < r2 < 1.0:
                f = math.sqrt(-2.0 * math.log(r2) / r2)
                spare = f * x1
                out.append(f * x2)
                break
    return out


class _PCG64:
    MULT = (2549297995355413924 << 64) | 4865540595714422341
    MASK128 = (1 << 128) - 1

    def __init__(self, seed: int) -> None:
        hc = 0x43B0D7E5

        def hmix(v: int) -> int:
            nonlocal hc
            v = (v ^ hc) & 0xFFFFFFFF
            hc = (hc * 0x931E8875) & 0xFFFFFFFF
            v = (v * hc) & 0xFFFFFFFF
            return (v ^ (v >> 16)) & 0xFFFFFFFF

        pool = [hmix(seed & 0xFFFFFFFF if i == 0 else 0) for i in range(4)]
        for i_src in range(4):
            for i_dst in range(4):
                if i_src != i_dst:
                    r = (0xCA01F9DD * pool[i_dst] - 0x4973F715 * hmix(pool[i_src])) & 0xFFFFFFFF
                    pool[i_dst] = (r ^ (r >> 16)) & 0xFFFFFFFF

        hc_b = 0x8B51F9DD
        words = []
        for i in range(8):
            dv = (pool[i % 4] ^ hc_b) & 0xFFFFFFFF
            hc_b = (hc_b * 0x58F38DED) & 0xFFFFFFFF
            dv = (dv * hc_b) & 0xFFFFFFFF
            words.append((dv ^ (dv >> 16)) & 0xFFFFFFFF)

        s0 = words[0] | (words[1] << 32)
        s1 = words[2] | (words[3] << 32)
        i0 = words[4] | (words[5] << 32)
        i1 = words[6] | (words[7] << 32)
        initstate = (s0 << 64) | s1
        initseq = (i0 << 64) | i1
        self.inc = ((initseq << 1) | 1) & self.MASK128
        st = self.inc
        st = (st + initstate) & self.MASK128
        st = (st * self.MULT + self.inc) & self.MASK128
        self.state = st

    def next_u64(self) -> int:
        self.state = (self.state * self.MULT + self.inc) & self.MASK128
        hi = (self.state >> 64) & 0xFFFFFFFFFFFFFFFF
        lo = self.state & 0xFFFFFFFFFFFFFFFF
        rot = hi >> 58
        x = hi ^ lo
        return ((x >> rot) | (x << ((64 - rot) & 63))) & 0xFFFFFFFFFFFFFFFF

    def next_f64(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / 9007199254740992.0)

    def next_normal(self, widths: list[float]) -> float:
        while True:
            r = self.next_u64()
            i = r & 255
            bits = (r >> 9) & 0xFFFFFFFFFFFFF
            x = bits * widths[i] * (1.0 / 4503599627370496.0)
            if i == 0:
                if x >= widths[255]:
                    while True:
                        tail = -math.log1p(-self.next_f64()) / widths[255]
                        if -2.0 * math.log1p(-self.next_f64()) > tail * tail:
                            v = widths[255] + tail
                            return -v if (bits & 256) else v
            else:
                left = 0.0 if i == 1 else widths[i - 1]
                if x >= left:
                    low = math.exp(-0.5 * widths[i] * widths[i])
                    if low + self.next_f64() * (math.exp(-0.5 * left * left) - low) >= math.exp(-0.5 * x * x):
                        continue
            return -x if (r & 256) else x


def _pcg_widths() -> list[float]:
    w = [0.0] * 256
    area = 0.004928673233974655
    w[255] = 3.654152885361009
    w[0] = area / math.exp(-0.5 * w[255] * w[255])
    for j in range(254, 0, -1):
        prev = w[j + 1]
        w[j] = math.sqrt(-2.0 * math.log(area / prev + math.exp(-0.5 * prev * prev)))
    return w


def _gen_pcg64_normal(seed: int, n: int) -> list[float]:
    g = _PCG64(seed)
    w = _pcg_widths()
    return [g.next_normal(w) for _ in range(n)]


def _gen_pcg64_uniform(seed: int, n: int) -> list[float]:
    g = _PCG64(seed)
    return [g.next_f64() for _ in range(n)]


def _qnorm_as241(p: float) -> float:
    q = p - 0.5
    if abs(q) <= 0.425:
        r = 0.180625 - q * q
        return (
            q
            * (((((((2.5090809287301226727e3 * r + 3.3430575583588128105e4) * r + 6.7265770927008700853e4) * r + 4.5921953931549871457e4) * r + 1.3731693765509461125e4) * r + 1.9715909503065514427e3) * r + 1.3314166789178437745e2) * r + 3.3871328727963666080e0)
            / (((((((5.2264952788528545610e3 * r + 2.8729085735721942674e4) * r + 3.9307895800092710610e4) * r + 2.1213794301586595867e4) * r + 5.3941960214247511077e3) * r + 6.8718700749205790830e2) * r + 4.2313330701600911252e1) * r + 1.0)
        )
    r0 = math.sqrt(-math.log(p if q < 0.0 else 1.0 - p))
    if r0 <= 5.0:
        r = r0 - 1.6
        val = (
            (((((((7.74545014278341407640e-4 * r + 2.27238449892691845833e-2) * r + 2.41780725177450611770e-1) * r + 1.27045825245236838258e0) * r + 3.64784832476320460504e0) * r + 5.76949722146069140550e0) * r + 4.63033784615654529590e0) * r + 1.42343711074968357734e0)
            / (((((((1.05075007164441684324e-9 * r + 5.47593808499534494600e-4) * r + 1.51986665636164571966e-2) * r + 1.48103976427480074590e-1) * r + 6.89767334985100004550e-1) * r + 1.67638483018380384940e0) * r + 2.05319162663775882187e0) * r + 1.0)
        )
    else:
        r = r0 - 5.0
        val = (
            (((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r + 1.24266094738807843860e-3) * r + 2.65321895265761230930e-2) * r + 2.96560571828504891230e-1) * r + 1.78482653991729133580e0) * r + 5.46378491116411436990e0) * r + 6.65790464350110377720e0)
            / (((((((2.04426310338993978564e-15 * r + 1.42151175831644588870e-7) * r + 1.84631831751005468180e-5) * r + 7.86869131145613259100e-4) * r + 1.48753612908506148525e-2) * r + 1.36929880922735805310e-1) * r + 5.99832206555887937690e-1) * r + 1.0)
        )
    return -val if q < 0.0 else val


def _gen_r_normal(seed: int, n: int) -> list[float]:
    mt = _MT19937.from_r_seed(seed)

    def u() -> float:
        v = mt.next_u32() * (1.0 / 4294967296.0)
        return 0.5 / 4294967295.0 if v == 0.0 else v

    out: list[float] = []
    for _ in range(n):
        u1, u2 = u(), u()
        p = (math.floor(134217728.0 * u1) + u2) * (1.0 / 134217728.0)
        out.append(_qnorm_as241(p))
    return out


def _benign_series(n: int, seed: int = 987654321, scale: float = 25.0, bias: float = 5.0) -> list[float]:
    """Deterministic non-standard LCG stream (not any MATLAB/NumPy/R/Python PRNG)."""
    st = seed & 0x7FFFFFFF
    out: list[float] = []
    for _ in range(n):
        st = (st * 48271) % 2147483647
        out.append(bias + (st / 2147483647.0) * scale)
    return out


# ---------------------------------------------------------------------------
# Binary & Workbook Helpers
# ---------------------------------------------------------------------------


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
    env = dict(os.environ, BLOOD_CPU="native")
    subprocess.run(
        [blood_cli, "build", "--release", "-o", str(out_bin)],
        cwd=str(BLOOD_DIR),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return out_bin


@pytest.fixture(scope="module")
def blood_bin(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _ensure_blood_binary(tmp_path_factory)


def _write_xlsx(path: Path, sheets: dict[str, list[list[object]]]) -> Path:
    wb = openpyxl.Workbook()
    first = True
    for name, rows in sheets.items():
        ws = wb.active if first else wb.create_sheet(title=name)
        ws.title = name
        first = False
        for row in rows:
            ws.append(row)
    wb.save(path)
    return path


def _scan_workbooks(blood_bin: Path, *paths: Path) -> list[dict]:
    proc = subprocess.run(
        [str(blood_bin), "scan-workbooks", *(str(p) for p in paths)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout).get("hits", [])


def _scan_paper(blood_bin: Path, paper_dir: Path) -> list[dict]:
    proc = subprocess.run(
        [str(blood_bin), "scan-paper", str(paper_dir), "--mode", "workbook"],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout).get("hits", [])


# ===========================================================================
# 1. prng_deep_stream (batch_v16/prng_deep_stream) — TPs & FPs
# ===========================================================================


def test_prng_deep_stream_matlab_ziggurat_deep_offset_affine_and_scan_paper(
    blood_bin: Path, tmp_path: Path
) -> None:
    stream = _gen_matlab_normal(0, 5030)
    col_vals = [12.5 + 3.2 * stream[5000 + i] for i in range(20)]
    paper_dir = tmp_path / "PMC9990001"
    paper_dir.mkdir()
    wb_path = _write_xlsx(
        paper_dir / "source_data.xlsx",
        {"Fig 2a": [["Treated"]] + [[v] for v in col_vals]},
    )

    wb_hits = [h for h in _scan_workbooks(blood_bin, wb_path) if h["rule"] == "prng_deep_stream"]
    assert len(wb_hits) == 1
    assert wb_hits[0]["scanner_name"] == "batch_v16/prng_deep_stream"
    detail = json.loads(wb_hits[0]["detail_json"])
    assert detail["generator"] == "matlab_normal"
    assert detail["seed"] == 0
    assert detail["stream_offset"] == 5000
    assert abs(detail["loc"] - 12.5) < 1e-9
    assert abs(detail["scale"] - 3.2) < 1e-9

    # Also verify scan-paper passes through review.group_and_filter_hits with canonical scanner_name
    paper_hits = [h for h in _scan_paper(blood_bin, paper_dir) if h["rule"] == "prng_deep_stream"]
    assert len(paper_hits) == 1
    assert paper_hits[0]["scanner_name"] == "batch_v16/prng_deep_stream"


def test_prng_deep_stream_multi_generator_deep_offsets_and_short_6dp(
    blood_bin: Path, tmp_path: Path
) -> None:
    mu = _gen_matlab_uniform(0, 2340)
    nmt = _gen_numpy_mt_normal(42, 1900)
    pcg = _gen_pcg64_normal(200, 1250)
    rn = _gen_r_normal(42, 1130)
    py_rng = random.Random(123)
    pyg = [py_rng.gauss(0.0, 1.0) for _ in range(840)]
    pcg_u = _gen_pcg64_uniform(42, 370)

    # Single-cell manual outlier edit inside a 24-point MATLAB normal stream
    mn_edit = _gen_matlab_normal(0, 440)
    edited_col = [5.0 + 1.5 * mn_edit[400 + i] for i in range(24)]
    edited_col[11] += 10.0

    rows_long: list[list[object]] = [[
        "MatlabUnifOffset",
        "NumpyMt42",
        "NumpyPcg200",
        "RNorm42",
        "PyGauss123",
        "MatlabEdited",
    ]]
    for i in range(24):
        rows_long.append([
            0.35 + 0.02 * mu[2300 + i],
            105.0 + 14.5 * nmt[1860 + i],
            3.1 + 0.45 * pcg[1200 + i],
            4.2 + 0.8 * rn[1095 + i],
            50.0 + 7.5 * pyg[800 + i],
            edited_col[i],
        ])

    # Short 8-draw export rounded to 6 decimal places
    rows_short: list[list[object]] = [["Short6dp"]] + [
        [round(10.0 + 2.5 * pcg_u[350 + i], 6)] for i in range(8)
    ]

    wb_path = _write_xlsx(
        tmp_path / "multi_prng.xlsx",
        {"Panel A": rows_long, "Panel B": rows_short},
    )
    hits = [h for h in _scan_workbooks(blood_bin, wb_path) if h["rule"] == "prng_deep_stream"]
    by_hdr = {json.loads(h["detail_json"])["header"]: json.loads(h["detail_json"]) for h in hits}

    assert by_hdr["MatlabUnifOffset"]["generator"] == "matlab_uniform"
    assert by_hdr["MatlabUnifOffset"]["stream_offset"] == 2300
    assert by_hdr["NumpyMt42"]["generator"] == "numpy_mt_normal"
    assert by_hdr["NumpyMt42"]["seed"] == 42
    assert by_hdr["NumpyMt42"]["stream_offset"] == 1860
    assert by_hdr["NumpyPcg200"]["generator"] == "numpy_pcg64_normal"
    assert by_hdr["NumpyPcg200"]["seed"] == 200
    assert by_hdr["NumpyPcg200"]["stream_offset"] == 1200
    assert by_hdr["RNorm42"]["generator"] == "r_normal"
    assert by_hdr["RNorm42"]["seed"] == 42
    assert by_hdr["RNorm42"]["stream_offset"] == 1095
    assert by_hdr["PyGauss123"]["generator"] == "python_gauss"
    assert by_hdr["PyGauss123"]["seed"] == 123
    assert by_hdr["PyGauss123"]["stream_offset"] == 800
    assert by_hdr["MatlabEdited"]["generator"] == "matlab_normal"
    assert by_hdr["MatlabEdited"]["outliers"] == 1
    assert by_hdr["Short6dp"]["generator"] == "numpy_pcg64_uniform"
    assert by_hdr["Short6dp"]["seed"] == 42
    assert by_hdr["Short6dp"]["stream_offset"] == 350


def test_prng_deep_stream_fp_guards(blood_bin: Path, tmp_path: Path) -> None:
    mn = _gen_matlab_normal(0, 120)
    rows: list[list[object]] = [[
        "Rounded2dp",
        "Time (s)",
        "Mean",
        "MonotonicSorted",
        "BenignLCG",
    ]]
    sorted_mn = sorted(mn[20:40])
    benign = _benign_series(20, seed=1357911)
    for i in range(20):
        rows.append([
            round(10.0 + 2.0 * mn[i], 2),  # 2dp rounded -> must NOT fire
            10.0 + 2.0 * mn[i],            # axis header -> must NOT fire
            10.0 + 2.0 * mn[i],            # summary header -> must NOT fire
            sorted_mn[i],                  # monotonic -> must NOT fire
            benign[i],                     # non-PRNG continuous floats -> must NOT fire
        ])

    sim_rows: list[list[object]] = [["Treated"]] + [[10.0 + 2.0 * mn[50 + i]] for i in range(20)]
    wb_path = _write_xlsx(
        tmp_path / "prng_fp.xlsx",
        {"Fig 1": rows, "Monte Carlo Simulation": sim_rows},
    )
    hits = [h for h in _scan_workbooks(blood_bin, wb_path) if h["rule"] == "prng_deep_stream"]
    assert hits == []

    # Disclosed via JATS XML supplementary caption must also suppress prng_deep_stream
    paper_dir = tmp_path / "PMC9990002"
    paper_dir.mkdir()
    _write_xlsx(
        paper_dir / "sim_data.xlsx",
        {"Fig 1": [["Treated"]] + [[10.0 + 2.0 * mn[50 + i]] for i in range(20)]},
    )
    (paper_dir / "PMC9990002.nxml").write_text(
        "<article><supplementary-material><caption>Monte Carlo simulation dataset</caption></supplementary-material></article>",
        encoding="utf-8",
    )
    paper_hits = [h for h in _scan_paper(blood_bin, paper_dir) if h["rule"] == "prng_deep_stream"]
    assert paper_hits == []


# ===========================================================================
# 2. noisy_rescaled_copy (batch_v16/noisy_rescaled_copy) — TPs & FPs
# ===========================================================================


def test_noisy_rescaled_copy_tp_partial_shifted_and_jitter(
    blood_bin: Path, tmp_path: Path
) -> None:
    base_a = _benign_series(22, seed=112233, scale=40.0, bias=3.14159)
    # 1. Exact Sedivy partial-edit copy (17/22 exact k=3.59320154, 5 rows edited)
    copy_a = [v * 3.59320154 for v in base_a]
    for idx in (4, 8, 12, 16, 19):
        copy_a[idx] *= 1.38

    # 2. Shifted + rescaled partial-edit copy (16/20 exact y = 4.75 + 2.31719*x, 4 edited)
    base_b = _benign_series(20, seed=445566, scale=30.0, bias=2.71828)
    copy_b = [4.75 + 2.31719 * v for v in base_b]
    for idx in (3, 9, 14, 18):
        copy_b[idx] += 9.5

    # 3. Rough non-monotonic column + tiny additive white-noise rescaled copy
    base_c = _benign_series(28, seed=778899, scale=50.0, bias=10.0)
    rng = random.Random(9001)
    copy_c = [1.85 + 2.7182818 * v + rng.uniform(-0.04, 0.04) for v in base_c]

    wb_path = _write_xlsx(
        tmp_path / "sedivy_tp.xlsx",
        {
            "Fig 7": [["b-CTN", "p65"]] + [[a, b] for a, b in zip(base_a, copy_a)],
            "Fig 8": [["CtrlA", "DrugB"]] + [[a, b] for a, b in zip(base_b, copy_b)],
            "Fig 9": [["Vehicle", "CompoundA"]] + [[a, b] for a, b in zip(base_c, copy_c)],
        },
    )
    hits = [h for h in _scan_workbooks(blood_bin, wb_path) if h["rule"] == "noisy_rescaled_copy"]
    assert all(h["scanner_name"] == "batch_v16/noisy_rescaled_copy" for h in hits)
    modes = {json.loads(h["detail_json"])["sheet_a"]: json.loads(h["detail_json"])["mode"] for h in hits}
    assert modes.get("Fig 7") == "partial_rescaled"
    assert modes.get("Fig 8") == "partial_affine_rescaled"
    assert modes.get("Fig 9") == "additive_noise_rescaled"


def test_noisy_rescaled_copy_fp_guards(blood_bin: Path, tmp_path: Path) -> None:
    x = _benign_series(24, seed=246810, scale=40.0, bias=5.25)
    # Unit conversions / sqrt(n) SD->SEM / small integer ratios with 3 edited rows
    unit_1000 = [v * 1000.0 for v in x]
    unit_inch = [v * 2.54 for v in x]
    sem_sqrt6 = [v / math.sqrt(6.0) for v in x]
    ratio_2_3 = [v * (2.0 / 3.0) for v in x]
    for arr in (unit_1000, unit_inch, sem_sqrt6, ratio_2_3):
        arr[2] *= 1.35
        arr[11] *= 0.72
        arr[19] *= 1.40

    # Disclosed normalized/p-value/summary headers with arbitrary k
    norm_col = [v * 3.59320154 for v in x]
    norm_col[5] *= 1.4
    norm_col[13] *= 0.65

    # Legitimate biological correlation (R^2 ~ 0.94, realistic scatter)
    rng = random.Random(12345)
    bio_corr = [2.71828 * v + rng.gauss(0.0, 5.5) for v in x]

    # Smooth monotonic curve with slight quadratic curvature (high R^2 ~ 0.9999, smooth residuals)
    smooth_x = [1.0 + 0.5 * i + 0.00123 * i for i in range(24)]
    smooth_y = [2.71828 * v + 0.0008 * v * v for v in smooth_x]

    rows: list[list[object]] = [[
        "SampleA",
        "UnitConv_mL",
        "UnitConv_cm",
        "SEM_col",
        "TwoThirds",
        "Normalized_pct",
        "p.adjust",
        "qvalue",
        "BioReplicate",
    ]]
    for i in range(24):
        rows.append([
            x[i],
            unit_1000[i],
            unit_inch[i],
            sem_sqrt6[i],
            ratio_2_3[i],
            norm_col[i],
            x[i] * 0.001,
            norm_col[i] * 0.001,
            bio_corr[i],
        ])

    wb_path = _write_xlsx(
        tmp_path / "sedivy_fp.xlsx",
        {
            "Data": rows,
            "Curve": [["CurveA", "CurveB"]] + [[a, b] for a, b in zip(smooth_x, smooth_y)],
        },
    )
    hits = [h for h in _scan_workbooks(blood_bin, wb_path) if h["rule"] == "noisy_rescaled_copy"]
    assert hits == []


# ===========================================================================
# 3. chained_short_group_prng (batch_v8/chained_short_group_prng) — TPs & FPs
# ===========================================================================


def test_chained_short_group_prng_contiguous_4x4_and_row_major(
    blood_bin: Path, tmp_path: Path
) -> None:
    # 1. 4 consecutive 4-replicate groups from MATLAB normal(0) at offset 40 (16 total draws)
    mn = _gen_matlab_normal(0, 80)
    params = [(10.0, 1.5), (14.2, 2.1), (18.7, 1.8), (22.4, 2.5)]
    rows_seq: list[list[object]] = [["Ctrl", "Low", "Mid", "High"]]
    for r in range(4):
        rows_seq.append([
            params[g][0] + params[g][1] * mn[40 + g * 4 + r]
            for g in range(4)
        ])

    wb_seq = _write_xlsx(tmp_path / "chain_seq.xlsx", {"Fig 3b": rows_seq})
    hits_seq = [h for h in _scan_workbooks(blood_bin, wb_seq) if h["rule"] == "chained_short_group_prng"]
    assert len(hits_seq) == 1
    assert hits_seq[0]["scanner_name"] == "batch_v8/chained_short_group_prng"
    det = json.loads(hits_seq[0]["detail_json"])
    assert det["generator"] == "matlab_normal"
    assert det["seed"] == 0
    assert det["layout"] == "sequential"
    assert det["group_count"] == 4
    assert det["total_draws"] == 16

    # 2. 4 consecutive 5-replicate groups from NumPy MT normal(42) rounded to 4dp
    nmt = _gen_numpy_mt_normal(42, 60)
    rows_4dp: list[list[object]] = [["G1", "G2", "G3", "G4"]]
    for r in range(5):
        rows_4dp.append([
            round(5.0 + 3.0 * g + 0.8 * nmt[14 + g * 5 + r], 4)
            for g in range(4)
        ])
    wb_4dp = _write_xlsx(tmp_path / "chain_4dp.xlsx", {"Fig 4": rows_4dp})
    hits_4dp = [h for h in _scan_workbooks(blood_bin, wb_4dp) if h["rule"] == "chained_short_group_prng"]
    assert len(hits_4dp) == 1
    assert json.loads(hits_4dp[0]["detail_json"])["generator"] == "numpy_mt_normal"
    assert json.loads(hits_4dp[0]["detail_json"])["seed"] == 42

    # 3. Row-major 6x4 matrix generated by PCG64 normal(7)
    pcg = _gen_pcg64_normal(7, 30)
    rows_rm: list[list[object]] = [["A", "B", "C", "D"]]
    for r in range(6):
        rows_rm.append([2.0 + 0.5 * g + 0.4 * pcg[r * 4 + g] for g in range(4)])
    wb_rm = _write_xlsx(tmp_path / "chain_rowmajor.xlsx", {"Fig 5": rows_rm})
    hits_rm = [h for h in _scan_workbooks(blood_bin, wb_rm) if h["rule"] == "chained_short_group_prng"]
    assert len(hits_rm) == 1
    assert json.loads(hits_rm[0]["detail_json"])["layout"] == "row_major"
    assert json.loads(hits_rm[0]["detail_json"])["seed"] == 7


def test_chained_short_group_prng_fp_guards(blood_bin: Path, tmp_path: Path) -> None:
    mn = _gen_matlab_normal(0, 60)

    # 1. Only 2 groups -> must NOT fire (requires >= 3 groups)
    rows_two: list[list[object]] = [["G1", "G2"]]
    for r in range(6):
        rows_two.append([10.0 + mn[r], 15.0 + mn[6 + r]])
    wb_two = _write_xlsx(tmp_path / "chain_two.xlsx", {"Fig 1": rows_two})
    assert not any(h["rule"] == "chained_short_group_prng" for h in _scan_workbooks(blood_bin, wb_two))

    # 2. Coarse 2-decimal and integer short groups -> must NOT fire
    rows_coarse: list[list[object]] = [["G1", "G2", "G3", "G4"]]
    for r in range(5):
        rows_coarse.append([round(10.0 + 3.0 * mn[g * 5 + r], 2) for g in range(4)])
    rows_int: list[list[object]] = [["W1", "W2", "W3", "W4"]]
    for v in (6, 10, 14, 18, 24):
        rows_int.append([v, v, v, v])
    wb_coarse = _write_xlsx(tmp_path / "chain_coarse.xlsx", {"Coarse": rows_coarse, "Weeks": rows_int})
    assert not any(h["rule"] == "chained_short_group_prng" for h in _scan_workbooks(blood_bin, wb_coarse))


# ===========================================================================
# 4. Performance & Zero-FP Stress Check on Benign Multi-Column Workbook
# ===========================================================================


def test_spot_vm_speed_and_zero_fp_on_benign_workbook(
    blood_bin: Path, tmp_path: Path
) -> None:
    # 40 continuous 6dp non-PRNG columns (30 rows each) across 4 sheets
    sheets: dict[str, list[list[object]]] = {}
    for s_idx in range(4):
        cols = [
            _benign_series(30, seed=500000 + s_idx * 100 + c_idx * 17, scale=15.0 + c_idx, bias=2.0 + s_idx)
            for c_idx in range(10)
        ]
        rows: list[list[object]] = [[f"Cond_{s_idx}_{c}" for c in range(10)]]
        for r in range(30):
            rows.append([round(cols[c][r], 6) for c in range(10)])
        sheets[f"Sheet{s_idx + 1}"] = rows
    wb_path = _write_xlsx(tmp_path / "benign_40cols.xlsx", sheets)

    t0 = time.monotonic()
    hits = _scan_workbooks(blood_bin, wb_path)
    elapsed = time.monotonic() - t0
    ported_rules = {"prng_deep_stream", "noisy_rescaled_copy", "chained_short_group_prng"}
    assert not any(h["rule"] in ported_rules for h in hits)
    assert elapsed < 3.0, f"Benign 40-col workbook took {elapsed:.2f}s (expected < 3.0s)"
