"""Deterministic shadow checks and independently shuffled controls."""

import math
import zipfile
from itertools import zip_longest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
import pytest
from openpyxl import Workbook

from batch_scanner import worker
from batch_scanner.detectors import source_data_forensics_v9 as v
from scripts.rank_offset_queue import ranked, tier


def scan(*columns, names=(), sheet="Panel", transpose=False):
    paper = v.Paper()
    paper.begin("book")
    m = np.array(columns)
    if transpose:
        m = m.T
    data = {(j, 0): dict(enumerate(col, 1)) for j, col in enumerate(m, 1)}
    labels = {(j, 0): label for j, label in enumerate(names, 1)}
    ids = dict(enumerate(names, 1)) if transpose else {}
    with patch.object(v.v8.Paper, "sheet"):
        paper.sheet(
            "book",
            sheet,
            data,
            {} if transpose else labels,
            {},
            ids=ids,
            master=False,
            seeded=set(),
            xlsx=True,
        )
    return {h["rule"]: h for h in paper.results()}


def segment(x, index=1, sheet="P", start=1, ids=()):
    return v.Segment(sheet, "column", index, start, "", x, v.v8._precision(x), ids)


@pytest.mark.parametrize("transpose", [False, True])
def test_residue(transpose):
    x = np.random.default_rng(1).random(16)
    y = x + np.arange(len(x)) % 4
    assert scan(x, y, transpose=transpose)["fractional_carryover"]["matched"] == 16
    assert not scan(x[:7], y[:7], transpose=transpose)
    assert not scan(x, x + 1, transpose=transpose)


def test_modes_and_corroboration():
    x = np.random.default_rng(2).random(40).round(4)
    y = x + np.resize([0.11, 0.32, 0.52], 40)
    assert scan(x, y)["offset_modes"]["float64_replay"] == 40
    assert not scan(x, x + np.resize([0.091, 0.0911], 40))
    assert not scan(x, x + np.resize([0.1, 0.2, 0.3, 0.4], 40))


def test_clipped_all_rows():
    x = np.random.default_rng(3).uniform(0, 10, 50)
    y = np.maximum(0, x - 3)
    assert scan(y, x)["zero_clipped_offset"]["positive"] == sum(y > 0)
    y[np.argmin(x)] = 0.01
    assert not scan(x, y)


@pytest.mark.parametrize("key", ["ids", "vector", "none"])
def test_pool(key):
    rng = np.random.default_rng(4)
    segments = []
    for start, size in ((1, 5), (25, 19)):
        x = rng.random(size)
        sibling = rng.random(size)
        ids = tuple(f"s{j + start}" for j in range(size)) if key == "ids" else ()
        for name, delta in (("A", 0), ("B", 0.3)):
            segments.append(segment(x + delta, sheet=name, start=start, ids=ids))
            if key == "vector":
                segments.append(segment(sibling, 2, name, start))
    p = v.Paper()
    v.pooled(segments, p.emit)
    assert bool(p.results()) == (key != "none")
    if key != "none":
        assert p.results()[0]["n"] == 24


def test_windows():
    x = np.random.default_rng(5).random(54)
    a, b, c = [x[k : k + 50] - x[k] for k in (0, 2, 4)]
    assert scan(a, b, c)["rezeroed_windows"]["lags"] == [2, 4]
    assert not scan(a, b, c, sheet="rolling windows")
    assert not scan(a * 1e-11, b[::-1] * 1e-11, c * 1e-11)
    assert not scan(a * 1e-11, c * 1e-11, b * 1e-12)
    c[-3] += 0.1
    assert not scan(a, b, c)


@pytest.mark.parametrize("width", [3, 4, 5])
@pytest.mark.parametrize("transpose", [False, True])
def test_means(width, transpose):
    rng = np.random.default_rng(6)
    x = rng.random((width - 1, 10))
    y = x.mean(0)
    names = [f"Rep {i + 1}" for i in range(width)]
    assert (
        scan(*x, y, names=names, transpose=transpose)["replicate_equals_mean"]["width"]
        == width
    )
    assert not scan(*x, y, names=[*names[:-1], "pooled mean"], transpose=transpose)
    x[:, 6] = y[6]
    assert not scan(*x, y, names=names, transpose=transpose)


def test_tile_dilution_and_axis():
    x = np.tile([1.0, 3.0, 2.0, 6.0], 6)
    y = np.tile([0.1, 0.2], 12)
    assert (
        scan(x, y, names=["Signal", "SEM"])["short_period_tile"]["error_periods"][0][1][
            0
        ]
        == 2
    )
    assert not scan(np.tile([8.0, 4.0, 2.0, 1.0], 8))
    assert not scan(x, names=["Time"])
    assert not scan(x, names=["schedule"])


def test_grid_keyboard():
    rng = np.random.default_rng(7)
    x = (rng.integers(100, 500, 40) * 100 + np.arange(40) * 3) / 1000
    assert "arithmetic_grid" in scan(x)
    assert not scan(np.sort(x))
    assert not scan(x, names=["axis"])
    steps = np.concatenate([np.arange(6) * 0.003 + t for t in (0.1, 0.5, 0.2, 0.7)])
    y = rng.random(24)
    y[:3] = [0.112345, 0.223456, 0.334567]
    assert "keyboard_step_runs" in scan(steps, y)
    assert not scan(steps, y[::-1].round(3))


def test_permutations():
    rng = np.random.default_rng(8)
    x = rng.random(40)
    for _ in range(25):
        columns = [
            rng.permutation(c)
            for c in (
                x,
                x + np.arange(40) % 3,
                np.maximum(0, x - 0.3),
                np.tile([1.0, 3.0, 2.0, 6.0], 10),
            )
        ]
        assert not scan(*columns, names=["Rep 1", "Rep 2", "Rep 3", "Rep 4"])


def test_prng_replay_floor_and_peaks():
    z = np.random.default_rng(9).normal(size=80)
    y = np.maximum(-0.8, (z + 0.1).round(2))
    fit = v.replay(y, z, 0.01, -0.8)
    assert fit and fit["scale"] == pytest.approx(1, abs=0.01)
    y[np.argmax(y)] = -0.8
    assert not v.replay(y, z, 0.01, -0.8)
    assert [p["offset"] for p in v.peaks(segment(np.r_[z[:40], z[:40]]), z)] == [0, 40]


def test_extensions():
    z = np.random.RandomState(42).normal(size=72)
    y = z[60:].copy()
    y[[1, 5]] += 1
    p = v.Paper()
    legacy = [
        {
            "rule": "seeded_stream_affine",
            "method": "numpy RandomState normal",
            "seed": 42,
        }
    ]
    v.enrich([segment(z[:30]), segment(z[30:60], 2), segment(y, 3)], legacy, [], p.emit)
    hits = {h["match_mode"]: h for h in p.results()}
    assert hits["continuation"]["draw_offset"] == 30
    assert hits["two_deletions"]["outlier_rows"] == [2, 6]
    assert hits["two_deletions"]["T_local"] == 72 * math.comb(12, 2)
    assert (
        worker.scanner_name(hits["two_deletions"])
        == "batch_v8/chained_short_group_prng"
    )
    assert worker.scanner_name(hits["peak"]) == "batch_v6/seeded_stream_affine"
    p = v.Paper()
    v.enrich([segment(y)], legacy, [], p.emit)
    assert not p.results()


def test_ols_join_and_holdout():
    rng = np.random.default_rng(10)
    x, z = rng.normal(size=(2, 60))
    ids = tuple(map(str, range(60)))
    p = segment(x[::-1], ids=ids[::-1])
    target = segment(3 * x + 0.2 * z + 1, sheet="B", ids=ids)
    assert v.ols(target, [p], z)["held_out"] == 20
    target.x[-1] += 0.05
    assert not v.ols(target, [p], z)
    assert not v.ols(target, [p] * 6, z)


def test_worker_xml_and_formulas(tmp_path, monkeypatch):
    monkeypatch.setenv("BATCH_SCAN_MODE", "v9_rescan")
    assert worker.rescan_mode() and worker.fast_mode()
    xml = tmp_path / "article.xml"
    xml.write_text("<p>" + " ".join(f"seed={j}" for j in range(20)) + "</p>")
    assert v.seed_hints([xml]) == list(range(16))
    xml.write_text("<p>Random seed was set to 56789</p>")
    wb = Workbook()
    s = wb.active
    s.append(["Rep 1", "Rep 2", "Rep 3", "signal"])
    a, b = np.random.default_rng(11).random((2, 30))
    for i, (x, y, z) in enumerate(
        zip_longest(a, b, np.random.default_rng(56789).normal(size=30)), 2
    ):
        s.append([x, y, f"=AVERAGE(A{i}:B{i})", z])
    path = tmp_path / "measurements.xlsx"
    wb.save(path)
    hits = {worker.scanner_name(h): h for h in worker.scan(tmp_path)}
    assert "batch_v9/replicate_equals_mean" in hits
    lead = hits["batch_v6/seeded_stream_affine"]
    assert any(
        h["seed"] == 56789 and h["seed_disclosed"]
        for h in [lead, *lead.get("other_examples", [])]
    )
    assert not v.scan_paper([path], disclosed={path.name}, only=True, xml=[xml])


def test_reserved():
    hits = [{"rule": str(i)} for i in range(300)] + [{"rule": r} for r in v.V9_RULES]
    result = worker.reserved_leads(hits, {})
    assert len(result) == 256
    assert v.V9_RULES <= {h["rule"] for h in result}


def test_ranking():
    hit = {
        "kind": "decimal_tail",
        "a": ["A", "B", "cells"],
        "b": ["C", "D", "size"],
        "delta": 1,
        "q": 1e-5,
        "n": 30,
        "block_count": 2,
        "rows_a": [1, 30],
        "rows_b": [2, 31],
    }
    assert tier(hit) == 11
    assert tier(dict(hit, n=1001, block_count=13)) == 8
    for edit in (
        {"kind": "exact"},
        {"delta": 1e5},
        {"delta": 0.00001},
        {"b": ["C", "D", "delta Ct"]},
    ):
        assert tier({**hit, **edit}) == 0
    rows = [
        {
            "id": 1,
            "paper_id": "P",
            "evidence_json": dict(hit, kind="exact", other_examples=[hit]),
        }
    ]
    assert next(iter(ranked(rows, 8)))[:3] == (11, 1, "P")


def test_multiple_seed_peaks_and_exception():
    method = "Python random.uniform"
    a = v.sdf._prng_stream(method, 42, 60)
    b = v.sdf._prng_stream(method, 99, 60)
    b[0] -= 0.03
    p = v.Paper()
    v.enrich(
        [segment(np.r_[a, b])],
        [
            {
                "rule": "seeded_stream_affine",
                "method": method,
                "seed": 42,
                "column": ["P", "A", ""],
            }
        ],
        [],
        p.emit,
    )
    hits = {h["seed"]: h for h in p.results()}
    assert hits[42]["n"] == hits[99]["n"] == 60
    assert hits[99]["offset"] == 60
    assert hits[99]["outlier_rows"] == [61]


def test_sheet_bounds_and_cap():
    rng = np.random.default_rng(12)
    p = v.Paper()
    values = rng.random((65, 100))
    data = {(j, 0): dict(enumerate(x, 1)) for j, x in enumerate(values, 1)}
    data[1, 0].update(dict(enumerate(values[0], 4001)))
    with patch.object(v.v8.Paper, "sheet"):
        p.sheet(
            "book", "P", data, {}, {}, ids={}, master=False, seeded=set(), xlsx=True
        )
    assert p.remaining == 820
    assert len(p.segments) == 64 and all(len(s.x) == 100 for s in p.segments)
    assert p.drops["segments"]
    for rule in v.V9_RULES:
        for _ in range(300):
            p.emit(rule, None)
    assert len(p.results()) <= 256
    assert {h["rule"] for h in p.results()} == v.V9_RULES


def workbook(path, sheets):
    book = Workbook()
    book.remove(book.active)
    for title, rows in sheets.items():
        sheet = book.create_sheet(title)
        for row in rows:
            sheet.append(list(row))
    book.save(path)
    return path


def findings(paths, rule, **kwargs):
    return [h for h in v.scan_paper(paths, only=True, **kwargs) if h["rule"] == rule]


TAIL = "cross_sheet_fractional_tail"
JOIN = "cross_sheet_x_joined_offset"
FORMULA = "shared_formula_offset"


@pytest.mark.parametrize("shift", [-1, 1])
@pytest.mark.parametrize("transpose", [False, True])
def test_species_shifted_prefix(tmp_path, shift, transpose):
    x = [1.1234, 4.3345, 2.4567, 3.7289, 2.5478]
    y = [2.1234, 6.3345, 5.4567, 7.7289, 7.5478]

    def rows(seq):
        return [seq] if transpose else zip(seq)

    paths = [
        workbook(
            tmp_path / "mouse.xlsx",
            {"Mouse": rows([9.9] * (shift < 0) + x + [4.001, 5.812])},
        ),
        workbook(tmp_path / "rat.xlsx", {"Rat": rows([6.7] * (shift > 0) + y)}),
    ]
    (hit,) = findings(paths, TAIL)
    assert hit["n"] == 5 and hit["starts"][0] - hit["starts"][1] == shift
    assert hit["b_asset"] == "mouse.xlsx"


def test_seahorse_replicates_and_shuffle(tmp_path):
    rng = np.random.default_rng(4730)
    x = rng.uniform(10, 90, (12, 4)).round(5)
    y = x + rng.integers(1, 8, x.shape)

    def rows(values):
        return [
            ["Time", "A1", "A2", "A3", "A4"],
            *[[i, *row] for i, row in enumerate(values)],
        ]

    path = workbook(tmp_path / "block.xlsx", {"Control": rows(x), "Drug": rows(y)})
    hits = findings([path], TAIL)
    assert [(h["n"], h["replicates"]) for h in hits] == [(12, 4)]
    for col in y.T:
        rng.shuffle(col)
    workbook(path, {"Control": rows(x), "Drug": rows(y)})
    assert not [
        h
        for h in v.scan(path)
        if h["rule"] in {TAIL, JOIN, FORMULA, "fractional_carryover"}
    ]


@pytest.mark.parametrize(
    "case",
    ["mass defect", "exact mass", "m/z", "Haralick", "cents", "background", "near"],
)
def test_tail_precision_controls(tmp_path, case):
    x = np.random.default_rng(4721).random(20).round(5)
    if case == "Haralick":
        x += 2**43
    if case == "cents":
        x = x.round(2)
    if case == "background":
        x[6:] = np.arange(14) + 0.123
    y = x + np.resize([2, 1, 3], len(x))
    if case in {"mass defect", "exact mass", "m/z"}:
        x += 100
        y = x - x.round()
    if case == "near":
        y += 1e-10
    path = workbook(
        tmp_path / "negative.xlsx", {"A": [[case], *zip(x)], "B": [["signal"], *zip(y)]}
    )
    assert not findings([path], TAIL)
    assert "fractional_carryover" not in scan(x, y, names=[case, "signal"])


def test_shared_formula_children(tmp_path):
    book = Workbook()
    sheet = book.active
    sheet["F49"], sheet["G49"] = "Rep 1", "Rep 2"
    for r in range(50, 56):
        sheet[f"F{r}"] = math.sin(r)
        sheet[f"G{r}"] = f"=F{r}-0.01"
    path = tmp_path / "MOESM4.xlsx"
    book.save(path)
    with zipfile.ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    name = "xl/worksheets/sheet1.xml"
    root = ElementTree.fromstring(files[name])
    for i, formula in enumerate(root.findall(".//{*}f")):
        formula.attrib.update(t="shared", si="0")
        if i:
            formula.text = None
        else:
            formula.set("ref", "G50:G55")
    files[name] = ElementTree.tostring(root)
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    (hit,) = findings([path], FORMULA)
    assert hit["b"][2:5] == [7, 50, 55]
    assert hit["offsets"] == [(-0.01, 6)]


def test_regular_formula_controls(tmp_path):
    rows = [["Rep 1", "Rep 2", "Average", "Mean", "Normalized", "Rep 6"]]
    for r in range(2, 10):
        rows.append(
            [
                math.sin(r),
                f"=A{r}+" + ("5" if r < 6 else "2"),
                *[f"=A{r}+5"] * 3,
                f"=-0.2899*A{r}+14.856",
            ]
        )
    path = workbook(tmp_path / "ordinary.xlsx", {"P": rows})
    (hit,) = findings([path], FORMULA)
    assert hit["offsets"] == [(5, 4), (2, 4)]


@pytest.mark.parametrize(
    "note", ["", "stacked spectra", "vertically shifted", "offset for clarity"]
)
def test_join_wavelengths(tmp_path, note):
    def rows(label, start, delta):
        return [
            [note],
            ["Wavelength (nm)", label],
            *[[i, math.sin(i / 5) + delta] for i in range(start + 104, start - 1, -1)],
        ]

    path = workbook(
        tmp_path / "spectra.xlsx",
        {"A": rows("Control", 0, 0), "B": rows("Drug", 4, -2.5)},
    )
    hits = findings([path], JOIN)
    if note:
        assert not hits
    else:
        (hit,) = hits
        assert hit["n"] == 101 and abs(hit["delta"]) == pytest.approx(2.5)


def test_join_partial_and_axis_controls(tmp_path):
    def rows(label, delta):
        return [
            ["Time (sec)", label, "coordinate"],
            *[
                [i, math.cos(i) + (delta if i < 328 else 0), i + delta]
                for i in range(380)
            ],
        ]

    path = workbook(
        tmp_path / "cer.xlsx", {"A": rows("Control", 0), "B": rows("Drug", -1)}
    )
    (hit,) = findings([path], JOIN)
    assert hit["n"] == 328


def test_join_long_temperature_trace_and_caption(tmp_path):
    x = np.arange(5321)
    y = np.sin(x / 11)
    path = workbook(
        tmp_path / "temperature.xlsx",
        {
            "A": [["Temperature", "Control"], *zip(x, y)],
            "B": [["Temperature", "Drug"], *zip(x[::-1], y[::-1] - 7.1)],
        },
    )
    (hit,) = findings([path], JOIN)
    assert hit["n"] == 5321 and abs(hit["delta"]) == pytest.approx(7.1)
    caption = tmp_path / "article.nxml"
    caption.write_text("<caption><p>Curves vertically shifted</p></caption>")
    assert not findings([path], JOIN, xml=[caption])


def test_per_column_background_does_not_match_rows(tmp_path):
    def rows(offset):
        return [[r + offset + j / 1000 for j in range(1, 7)] for r in range(1, 10)]

    path = workbook(tmp_path / "background.xlsx", {"First": rows(0), "Second": rows(2)})
    assert not findings([path], TAIL)


def test_join_separate_blocks(tmp_path):
    rows = [["Time", "Control", "Time", "Drug", "Time", "Control"]]
    for i in range(25):
        y = math.sin(i)
        rows.append([i, y, i + 2, math.sin(i + 2) + 1.5, i, y])
    path = workbook(tmp_path / "blocks.xlsx", {"A": rows})
    hits = findings([path], JOIN)
    assert len(hits) == 2 and all(h["n"] == 23 for h in hits)


LAYOUT = "seeded_stream_layout"


def _noise(k=3):
    return np.random.default_rng(2**40 + k)  # a seed outside the bank


def _layout(paths):
    (hit,) = findings(paths, LAYOUT)
    return hit, {
        p["cells"]: (p["draws"], p["mode"], p["reuses_draws"]) for p in hit["segments"]
    }


def test_layout_follows_stream_past_gaps_and_shuffled_columns(tmp_path):
    z = v.sdf._prng_stream("R normal", 123, 1000)
    NOISE = _noise()
    blocks = [0, 1, 2, None, 4, 7, 6, 5, 8, None]
    columns = [
        (
            NOISE.normal(5, 1, 100).round(3)
            if b is None
            else (0.18 + 0.03 * z[100 * b : 100 * b + 100]).round(3)
        )
        for b in blocks
    ]
    path = workbook(
        tmp_path / "book.xlsx",
        {"Fig 9c": [[f"Group {j}" for j in range(10)], *zip(*columns)]},
    )
    hit, parts = _layout([path])
    assert (hit["method"], hit["seed"], hit["seed_disclosed"]) == (
        "R normal",
        123,
        False,
    )
    letters = "ABCDEFGHIJ"
    assert {cell: draws for cell, (draws, _, _) in parts.items()} == {
        f"{letters[j]}2:{letters[j]}101": [100 * b, 100 * b + 99]
        for j, b in enumerate(blocks)
        if b is not None
    }
    assert [parts[c][1] for c in ("A2:A101", "B2:B101", "E2:E101", "F2:F101")] == [
        "peak",
        "continuation",
        "located",
        "located",
    ]
    assert hit["distinct_draws"] == hit["n_cells"] == 800


def test_layout_reads_shuffled_row_major_groups_and_reused_draws(tmp_path):
    z = np.random.RandomState(42).standard_normal(240)
    NOISE = _noise()
    order = [0, 3, 1, None, 5, 2, 4]
    sheet = []
    for loc, scale in [(7.2, 0.4), (3.3, 0.25)]:
        sheet.append(["", *(f"Test {k}" for k in range(1, 41))])
        for g in order:
            draws = NOISE.normal(0, 1, 40) if g is None else z[40 * g : 40 * g + 40]
            sheet.append([f"Genotype {g}", *(loc + scale * draws).round(4)])
        sheet.append([])
    # An earlier sheet with many ordinary rows must not use up the row budget.
    noise = [[f"r{i}", *NOISE.normal(0, 1, 30).round(3)] for i in range(150)]
    path = workbook(tmp_path / "grains.xlsx", {"Other": noise, "Supp 17": sheet})
    hit, parts = _layout([path])
    assert (hit["method"], hit["seed"]) == ("numpy RandomState normal", 42)
    expected = {}
    for top in (2, 11):
        for k, g in enumerate(order):
            if g is not None:
                expected[f"B{top + k}:AO{top + k}"] = [40 * g, 40 * g + 39]
    assert {cell: draws for cell, (draws, _, _) in parts.items()} == expected
    assert parts["B3:AO3"][1] == "located"
    assert sum(reused for _, _, reused in parts.values()) == 6
    assert (hit["n_cells"], hit["distinct_draws"]) == (480, 240)


def test_layout_keeps_deletions_and_finds_runs_beside_an_anchor():
    z = np.random.RandomState(42).normal(size=400)
    y = z[60:72].copy()
    y[[1, 5]] += 1
    p = v.Paper()
    legacy = [
        {
            "rule": "seeded_stream_affine",
            "method": "numpy RandomState normal",
            "seed": 42,
        }
    ]
    v.enrich(
        [
            segment(z[:30]),
            segment(z[30:60], 2),
            segment(y, 3),
            segment(np.r_[z[300:340], z[72:112]], 4),
        ],
        legacy,
        [],
        p.emit,
    )
    (hit,) = [h for h in p.results() if h["rule"] == LAYOUT]
    parts = {p["cells"]: p for p in hit["segments"]}
    assert parts["C1:C12"]["draws"] == [60, 71] and parts["C1:C12"]["outlier_rows"] == [
        2,
        6,
    ]
    assert parts["D1:D40"]["draws"] == [300, 339] and parts["D41:D80"]["draws"] == [
        72,
        111,
    ]
    assert not any(p["reuses_draws"] for p in hit["segments"])


def test_layout_controls_with_a_real_anchor(tmp_path):
    z = v.sdf._prng_stream("R normal", 123, 200)
    NOISE = _noise()
    anchor = (0.18 + 0.03 * z[:100]).round(3)
    columns = [
        anchor,
        anchor * 1000,  # a unit conversion repeats the same draws
        ((anchor + 10) / 2).round(4),  # an average with a constant column
        np.r_[(3 * z[100:116]).round(), np.arange(500, 84500, 1000)],  # wide tail
        *NOISE.normal(5, 1, (3, 100)).round(3),
    ]
    rows = [["a", "b", "c", "d", "e", "f", "g"], *zip(*columns)]
    jitter = [["Jitter", *(0.5 + 0.1 * z[100:160]).round(4)]]
    path = workbook(tmp_path / "controls.xlsx", {"S": rows, "T": jitter})
    assert not findings([path], LAYOUT)
    other = np.random.RandomState(2**31 - 5).standard_normal((30, 60)).round(4)
    noise = workbook(
        tmp_path / "noise.xlsx",
        {
            "N": [list(r) for r in NOISE.normal(0, 1, (60, 40)).round(3)],
            "O": other.tolist(),
        },
    )
    assert not findings([noise], LAYOUT)


@pytest.mark.parametrize("digits", [1, 3, 6])
def test_layout_long_runs_and_bounds(tmp_path, digits):
    z = np.random.RandomState(7).standard_normal(9000)
    # A long run found mid-stream is one part at any precision; a run crossing
    # draw 8192 is verified whole; a short run's significance cannot come
    # from unrelated values beside it.
    anchor = z[:100].round(3)
    long = z[200:3200].round(digits)
    late = (2 + z[8100:8400]).round(3)
    tail = np.r_[(3 * z[3300:3316]).round(), np.arange(500, 84500, 1000)]
    path = workbook(
        tmp_path / "long.xlsx",
        {"L": [["a", "b", "c", "d"], *zip_longest(anchor, long, late, tail)]},
    )
    hit, parts = _layout([path])
    assert parts == {
        "A2:A101": ([0, 99], "peak", False),
        "B2:B3001": ([200, 3199], "located", False),
        "C2:C301": ([8100, 8399], "located", False),
    }


def test_legacy_stream_names_are_mapped(tmp_path):
    # Raw draws make the legacy seeded_stream hit name the stream "numpy
    # normal", which sdf._prng_stream() does not accept.
    z = np.random.RandomState(42).standard_normal(200)
    raw = workbook(
        tmp_path / "raw.xlsx", {"S": [["Group A", "Group B"], *zip(z[:100], z[100:])]}
    )
    hits = findings([raw], "seeded_stream_affine")
    assert {(h["method"], h["seed"]) for h in hits} == {("numpy normal", 42)}
    assert "continuation" in {h["match_mode"] for h in hits}


def test_layout_skips_jitter_and_fixes_legacy_stream_names(tmp_path):
    z = np.random.RandomState(42).standard_normal(200)
    # Raw draws make the legacy seeded_stream hit name the stream "numpy normal".
    raw = workbook(
        tmp_path / "raw.xlsx", {"S": [["Group A", "Group B"], *zip(z[:100], z[100:])]}
    )
    hit, parts = _layout([raw])
    assert (hit["method"], hit["seed"]) == ("numpy normal", 42)
    assert parts == {
        "A2:A101": ([0, 99], "peak", False),
        "B2:B101": ([100, 199], "continuation", False),
    }
    jitter = workbook(
        tmp_path / "jitter.xlsx",
        {
            "S": [
                ["Jitter WT", "Jitter KO"],
                *zip((0.1 * z[:100]).round(4), (0.1 * z[100:]).round(4)),
            ]
        },
    )
    assert not findings([jitter], LAYOUT)


def _enrich(columns, legacy, hints=()):
    p = v.Paper()
    v.enrich(
        [segment(np.asarray(x, float), j) for j, x in enumerate(columns, 1)],
        legacy,
        list(hints),
        p.emit,
    )
    return [h for h in p.results() if h["rule"] == LAYOUT]


NUMPY42 = [
    {"rule": "seeded_stream_affine", "method": "numpy RandomState normal", "seed": 42}
]


def test_layout_scores_parts_on_their_own_cells():
    z = np.random.RandomState(42).standard_normal(400)
    # Deleted cells must not lend a short continuation their spread.
    y = (113 * z[70:83]).round()
    y[[5, 7]] = [-1000, 1000]
    assert not _enrich([z[:70], y], NUMPY42)
    # Coarse unrelated values beside an exact anchor must not hide it.
    (hit,) = _enrich(
        [np.r_[z[:16], np.arange(500, 320500, 1000)], z[16:116].round(3)], NUMPY42
    )
    assert {p["cells"]: p["draws"] for p in hit["segments"]} == {
        "A1:A16": [0, 15],
        "B1:B100": [16, 115],
    }


def test_layout_keeps_legacy_stream_labels():
    u = np.random.RandomState(5489).random_sample(80)
    legacy = [
        {
            "rule": "seeded_stream",
            "method": "MATLAB uniform",
            "seed": 0,
            "column": ["P", "A", ""],
        }
    ]
    (hit,) = _enrich([u[:40], u[40:]], legacy, hints=[0])
    assert (hit["method"], hit["seed"], hit["seed_disclosed"]) == (
        "MATLAB uniform",
        0,
        True,
    )


@pytest.mark.parametrize(
    "legacy, hints, expected",
    [
        ([], [], 0),
        ([dict(NUMPY42[0], match_mode="jittered_stream")], [], 0),
        ([dict(NUMPY42[0], match_mode="exact_or_rounded")], [], 0),
        ([], [42], 1),  # a stated seed is not picked from the bank
    ],
)
def test_row_peaks_pay_for_the_bank(legacy, hints, expected):
    z = np.random.RandomState(42).standard_normal(40)
    rows = [
        v.Segment("P", "row", r, 1, "", x, 0.01)
        for r, x in enumerate((0.15 * z).round(2).reshape(2, 20), 1)
    ]
    p = v.Paper()
    v.enrich(rows, legacy, hints, p.emit)
    assert len([h for h in p.results() if h["rule"] == LAYOUT]) == expected


def test_matlab_rng0_rows_count_as_disclosed():
    u = np.random.RandomState(5489).random_sample(120).round(4)
    rows = [
        v.Segment("P", "row", r, 1, "", x, 1e-4)
        for r, x in enumerate(u.reshape(3, 40), 1)
    ]
    p = v.Paper()
    v.enrich(rows, [], [0], p.emit)
    (hit,) = [h for h in p.results() if h["rule"] == LAYOUT]
    assert (hit["seed"], hit["seed_disclosed"]) == (5489, True)


def test_layout_verifies_large_magnitudes_strictly():
    z = np.random.RandomState(42).standard_normal(400)
    # replay()'s slack grows with |y|: near 1e14 any small integers would fit.
    labels = ["Jitter", "WT", "KO"]
    noise = [1e14 + np.random.RandomState(k).randint(-7, 8, 30) for k in (10, 21)]
    p = v.Paper()
    segments = [
        v.Segment(
            "P",
            "column",
            j,
            1,
            label,
            np.asarray(x, float),
            v.v8._precision(np.asarray(x, float)),
        )
        for j, (label, x) in enumerate(zip(labels, [z[:30], *noise]), 1)
    ]
    v.enrich(segments, NUMPY42, [], p.emit)
    assert not [h for h in p.results() if h["rule"] == LAYOUT]
    # A finer rounding step must not be credited on a fit that misses it.
    y = 1e13 + (3 * z[30:46]).round(1)
    y[3] += 1
    assert not _enrich([z[:30], y], NUMPY42, hints=[42])
    # Deleted cells must not carry a continuation past its own threshold.
    y = (320 * z[70:83]).round()
    y[[5, 7]] = [-1000, 1000]
    assert not _enrich([z[:70], y], NUMPY42)


def test_layout_rejects_a_coarse_step_from_elsewhere_in_the_trace():
    z = np.random.RandomState(42).standard_normal(400)
    # Integers elsewhere in the trace must not excuse a 4 dp cell that is off.
    y = (200 * z[100:116]).round(4)
    y[3] += 0.4
    assert not _enrich([z[:30], np.r_[y, np.arange(320)]], NUMPY42)


def test_row_hits_are_verified_strictly():
    z = np.random.RandomState(42).standard_normal(40)
    rows = [
        z[:30],
        *(1e14 + np.random.RandomState(k).randint(-7, 8, 30) for k in (10, 21)),
    ]
    p = v.Paper()
    segments = [
        v.Segment(
            "P",
            "row",
            r,
            1,
            "",
            np.asarray(x, float),
            v.v8._precision(np.asarray(x, float)),
        )
        for r, x in enumerate(rows, 1)
    ]
    v.enrich(segments, [], [], p.emit)
    assert {h["a"][2] for h in p.results() if "a" in h} <= {1}


def test_layout_edge_evidence():
    z = np.random.RandomState(42).standard_normal(100)
    d = z[30:60]

    def rows(*xs):
        p = v.Paper()
        segments = [
            v.Segment(
                "P",
                "row",
                r,
                1,
                "",
                np.asarray(x, float),
                v.v8._precision(np.asarray(x, float)),
            )
            for r, x in enumerate(xs, 1)
        ]
        v.enrich(segments, [], [], p.emit)
        return p.results()

    # One cell with two decimals cannot share the integers' rounding.
    y = (2.22 * d).round()
    y[0] = -1.25
    assert not [h for h in rows(z[:30], y) if h.get("a", [0, 0, 0])[2] == 2]
    # A deleted outlier must not help a row peak past the bank penalty.
    y = (2.22 * z[:41]).round()
    y[3] += 4
    assert not [h for h in rows(z[:30], y) if h.get("a", [0, 0, 0])[2] == 2]
    # A copy shifted by one cell plus a stray value adds no real draws.
    a = (6 + 10 * z[:30]).round()
    assert not [h for h in rows(a, np.r_[a[1:], 0.0]) if h["rule"] == LAYOUT]


def test_layout_holds_parts_to_their_finest_rounding():
    z = np.random.RandomState(42).standard_normal(200)
    d = z[30:60]
    # Genuine: a continuation with two deleted outliers still adds its draws.
    y = z[70:83].copy()
    y[[5, 7]] = [-1000, 1000]
    (hit,) = _enrich([z[:70], y], NUMPY42)
    assert hit["distinct_draws"] == 81
    # Genuine: clipped at zero, and mostly zeros at two decimals.
    assert _enrich([np.maximum(0, (12 + 10 * z[:30]).round()), d], NUMPY42)
    assert _enrich([z[:30], (0.01 * z[30:90]).round(2)], NUMPY42)
    # Unrelated: tenths of noise on a large offset are not integers.
    noise = 0.1 * np.random.RandomState(2).choice([-1, 1], 30)
    assert not _enrich([z[:30], 1e13 + (2.22 * d).round() + noise], NUMPY42)
    # Unrelated: zeros, ones and halves on a large offset.
    r = np.random.RandomState(2)
    junk = np.r_[np.zeros(15), np.ones(15), 0.5 + 0.001 * r.randint(-5, 6, 30)]
    assert not _enrich([z[:30], 6e12 + r.permutation(junk)], NUMPY42)
    # Constant padding adds no draws.
    y = 1e12 + np.r_[(0.05 * z[16:100]).round(2), np.zeros(16)]
    assert not [
        h for h in _enrich([z[:16], y, z[:100]], NUMPY42) if h["distinct_draws"] > 100
    ]
    # Genuine: fifteen significant digits on an offset.
    assert _enrich([z[:30], 50000 + (0.1 * d).round(10)], NUMPY42)
    # Unrelated: four values at the limit of double precision.
    u = np.random.RandomState(589).permutation(
        np.repeat([1, 9, 0, 11], [299, 299, 1, 1])
    )
    assert not _enrich([z[:30], 60000 + 1e-10 * u], NUMPY42)
    assert not _enrich([z[:30], 1e-11 * u], NUMPY42)
    assert not _enrich([z[:30], 6e13 + (2.22 * d).round() + noise], NUMPY42)
