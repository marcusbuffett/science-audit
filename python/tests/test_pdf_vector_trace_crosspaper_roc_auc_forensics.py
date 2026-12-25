"""End-to-end positive, negative and historical PDF geometry controls."""

import itertools
import json
from pathlib import Path

import numpy as np
import pymupdf as pdf
import pytest

from tools.scanners import pdf_vector_trace_crosspaper_roc_auc_forensics_scanner as scan


def render(draw):
    with pdf.open() as doc:
        page = doc.new_page(width=600, height=600)
        draw(page)
        data = doc.tobytes()
    with pdf.open(stream=data, filetype="pdf") as doc:
        page = doc[0]
        q = [
            (x["rect"], x.get("fill") is not None, x.get("color"), x["items"])
            for x in page.get_cdrawings()
        ]
        return scan.measure(page, q)


RED = (1, 0, 0)
BLUE = (0, 0, 1)
Y = np.array(
    [0, 19, 6, 15, 3, 28, 14, 26, 4, 32, 18, 6, 30, 3, 25, 20, 10, 35, 11, 22],
    dtype=float,
)


def curve(page, y, x0=60, y0=120, scale=1, color=RED, cubic=False):
    p = [(x0 + i * 10 * scale, y0 - scale * v) for i, v in enumerate(y)]
    if not cubic:
        page.draw_polyline(p, color=color)
    else:
        shape = page.new_shape()
        for (x, z), (u, v) in itertools.pairwise(p):
            shape.draw_bezier((x, z), (x + 2 * scale, z), (u - 2 * scale, v), (u, v))
        shape.finish(color=color, closePath=False)
        shape.commit()


@pytest.mark.parametrize(
    "start,end,scale,cubic",
    [
        (0, 20, 1, False),
        (0, 20, 1.5, True),
        (4, 19, 1.3, False),
        (6, 16, 0.9, False),
        (2, 14, 1.25, True),
        (0, 18, 1.4, False),
    ],
)
def test_positive_trace(start, end, scale, cubic):
    def draw(p):
        curve(p, Y, cubic=cubic)
        curve(p, Y[start:end], 100, 360, scale, BLUE, cubic)

    entries, _ = render(draw)
    [(_i, _j, m)] = scan.within(entries)
    assert m["n"] == end - start and m["offsets"] == [start, 0]
    assert m["residual"] < 1e-5 and m["r_diff"] > 0.99999


@pytest.mark.parametrize(
    "kind",
    [
        "line",
        "parabola",
        "gaussian",
        "sigmoid",
        "distinct",
        "short",
        "uniform",
        "different_steps",
    ],
)
def test_negative_trace(kind):
    x = np.linspace(-4, 4, len(Y))
    y = {
        "line": x * 10,
        "parabola": x * x,
        "gaussian": 40 * np.exp(-x * x),
        "sigmoid": 40 / (1 + np.exp(-x)),
        "short": Y[:9],
        "distinct": Y,
        "uniform": x * 0,
        "different_steps": Y,
    }[kind]

    def draw(p):
        curve(p, y)
        curve(
            p,
            np.roll(y, 2) * np.linspace(0.85, 1, len(y))
            if kind in ("distinct", "different_steps")
            else y,
            y0=320,
        )

    entries, _ = render(draw)
    assert not list(scan.within(entries))


def panel(kind, n, scale, color, change=False):
    def draw(p):
        def xy(x, y):
            return 50 + x * scale, 350 - y * scale

        p.draw_rect(pdf.Rect(xy(0, 185), xy(250, 0)), color=(0, 0, 0))
        if kind == "trace":
            curve(p, Y[:n], 70, 300, scale, color)
        if kind == "dots":
            for i in range(n):
                y = 20 + ((17.657 * i + 4.3 * i * i) % 136)
                p.draw_circle(
                    xy(12 + 12 * i, y + (8 if i == 3 and change else 0)),
                    2 * scale,
                    color=color,
                    fill=color,
                )
        if kind == "bars":
            for i in range(n):
                x = 18 + i * 28
                y = Y[i] * 3 + 20
                e = 3 + ((i * 3) % 7) + (5 if i == 2 and change else 0)
                p.draw_rect(
                    pdf.Rect(xy(x - 7, y), xy(x + 7, 0)), fill=color, color=color
                )
                p.draw_line(xy(x, y), xy(x, y + e), color=color)
                p.draw_line(xy(x - 4, y + e), xy(x + 4, y + e), color=color)

    return render(draw)[0]


def compare(kind, n, dup=None, change=False):
    a, b = (
        {"pmc": "PMC1", "doi": "10.1/a", "title": "Study A"},
        {"pmc": "PMC2", "doi": "10.1/b", "title": "Study B"},
    )
    if dup:
        b[dup] = a[dup]
    return list(
        scan.cross(
            (paper, s, (i, j))
            for i, paper in enumerate((a, b))
            for j, s in enumerate(
                panel(kind, n, 1 + 0.25 * i, [RED, BLUE][i], change and i)
            )
        )
    )


@pytest.mark.parametrize(
    "kind,n",
    [
        ("dots", 10),
        ("dots", 17),
        ("trace", 12),
        ("trace", 19),
        ("bars", 5),
        ("bars", 8),
    ],
)
def test_positive_cross(kind, n):
    assert any(z["n"] == n and z["residual"] < 1e-5 for _, _, z in compare(kind, n))


@pytest.mark.parametrize(
    "kind,n,dup,change",
    [
        ("dots", 10, "doi", False),
        ("bars", 6, "pmc", False),
        ("trace", 13, "title", False),
        ("trace", 11, None, False),
        ("dots", 9, None, False),
        ("bars", 4, None, False),
        ("dots", 14, None, True),
        ("bars", 7, None, True),
    ],
)
def test_negative_cross(kind, n, dup, change):
    assert not compare(kind, n, dup, change)


def plot(
    spec=False, percent=False, printed=0.8, mode="roc", label="AUC", descending=False
):
    def draw(p):
        p.draw_rect((100, 100, 300, 300))

        def text(x, y, s):
            p.insert_text((x, y), s, fontsize=9)

        for i in range(3):
            tick = (100 if percent else 1) * i / 2
            text(95 + 100 * (2 - i if descending else i), 313, f"{tick:g}")
            text(77, 303 - 100 * i, f"{tick:g}")
        xl = "Specificity" if spec else "1 - Specificity"
        yl = "Sensitivity"
        points = [(0, 0), (0.2, 0.8), (1, 1)]
        if mode == "decrease":
            points = [(0, 0), (0.2, 0.8), (0.35, 0.7), (1, 1)]
        if mode in ("km", "failure", "incidence", "goodkm"):
            xl = "Time (months)"
            yl = {"failure": "Failure", "incidence": "Cumulative incidence"}.get(
                mode, "Survival"
            )
            h = 0.6 if mode == "goodkm" else 0.8
            points = [
                (0, 1),
                (0.2, 1),
                (0.2, 0.7),
                (0.5, 0.7),
                (0.5, h),
                (0.9, h),
                (0.9, 0.3),
                (1, 0.3),
            ]
        if mode == "pr":
            xl, yl = "Recall", "Precision"
        if mode == "partial":
            points = points[1:]
        if mode == "unlabelled":
            yl = "Rate"
        text(162, 330, xl)
        p.insert_text((65, 230), yl, fontsize=9, rotate=90)
        p.draw_polyline(
            [
                (100 + 200 * (1 - x if spec ^ descending else x), 300 - 200 * y)
                for x, y in points
            ],
            color=RED,
        )
        if mode == "multiple":
            p.draw_polyline([(100, 300), (200, 160), (300, 100)], color=BLUE)
        text(195, 260, f"{label} = {printed:.3f}")

    return render(draw)[1]


@pytest.mark.parametrize(
    "spec,percent,descending,printed,label",
    [
        (False, False, False, 0.72, "AUC"),
        (True, True, False, 0.71, "AUROC"),
        (True, False, True, 0.91, "C-index"),
        (False, True, False, 0.93, "AUC"),
    ],
)
def test_positive_auc(spec, percent, descending, printed, label):
    [r] = plot(spec, percent, printed, label=label, descending=descending)
    assert (
        r["flags"] == ["AUC gap"]
        and r["auc"] == pytest.approx(0.8)
        and r["delta"] == pytest.approx(abs(0.8 - printed))
    )


@pytest.mark.parametrize(
    "mode,flag", [("decrease", "ROC decrease"), ("km", "KM increase")]
)
def test_positive_step(mode, flag):
    [r] = plot(mode=mode)
    assert r["flags"] == [flag] and abs(r["dy"]) == pytest.approx(0.1)


@pytest.mark.parametrize(
    "mode,spec,printed",
    [
        ("roc", True, 0.8),
        ("roc", False, 0.8),
        ("roc", False, 0.751),
        ("pr", False, 0.65),
        ("incidence", False, 0.7),
        ("failure", False, 0.7),
        ("goodkm", False, 0.7),
        ("partial", False, 0.65),
        ("multiple", False, 0.7),
        ("unlabelled", False, 0.7),
    ],
)
def test_negative_plot(mode, spec, printed):
    rows = plot(spec, printed=printed, mode=mode)
    if mode == "roc":
        assert len(rows) == 1 and rows[0]["printed"] == printed
    assert not any(x["flags"] for x in rows)


@pytest.mark.parametrize(
    "pmc,kind,n",
    [
        pytest.param(
            "PMC6318225",
            "trace",
            211,
            marks=pytest.mark.corpus(
                "data/papers/PMC6318225/mmc1.pdf",
            ),
        ),
        pytest.param(
            "PMC4403443",
            "bars",
            4,
            marks=pytest.mark.corpus(
                "data/sweeps/pdf_vector_chart_xobject_w35/PMC4403443.json",
                "data/sweeps/pdf_vector_chart_xobject_w35/fresh/PMC4403443/PMC4403443.pdf",
            ),
        ),
        pytest.param(
            "PMC6661302",
            "dots",
            24,
            marks=pytest.mark.corpus(
                "data/sweeps/pdf_vector_chart_xobject_w35/PMC6661302.json",
                "data/sweeps/oncology_visual_w42/PMC6661302.pdf",
            ),
        ),
    ],
)
def test_history(pmc, kind, n):
    j = (
        json.loads(
            (
                Path("data/sweeps/pdf_vector_chart_xobject_w35") / (pmc + ".json")
            ).read_text()
        )
        if kind != "trace"
        else {"pdf": "data/papers/PMC6318225/mmc1.pdf", "pages": [10]}
    )
    entries = []
    with pdf.open(j["pdf"]) as doc:
        for num in j["pages"]:
            p = doc[num - 1]
            rows, _ = scan.measure(p, scan.w35.compact(p), bar_min=4)
            entries.extend(s for s in rows if s["kind"] == kind and len(s["p"]) == n)
    assert any(scan.match(a, b) for i, a in enumerate(entries) for b in entries[:i])


@pytest.mark.parametrize("wrong", [True, False])
def test_padded_frame_and_multicolor_legend(wrong):
    def draw(page):
        page.draw_rect((90, 90, 310, 310))
        for i in range(3):
            x, y = 100 + i * 100, 300 - i * 100
            page.draw_line((x, 310), (x, 314))
            page.draw_line((86, y), (90, y))
            page.insert_text((x - 5, 323), str(i / 2), fontsize=9)
            page.insert_text((67, y + 3), str(i / 2), fontsize=9)
        page.insert_text((150, 338), "1 - Specificity", fontsize=9)
        page.insert_text((55, 228), "Sensitivity", rotate=90, fontsize=9)
        # Swatches in reverse painting order.
        page.draw_polyline([(100, 300), (140, 140), (300, 100)], color=RED)
        page.draw_polyline([(100, 300), (180, 140), (300, 100)], color=BLUE)
        for y, color, printed in [
            (247, BLUE, 0.70),
            (267, RED, 0.69 if wrong else 0.80),
        ]:
            page.draw_line((165, y), (185, y), color=color)
            page.insert_text((190, y + 3), f"AUC = {printed:.2f}", fontsize=9)

    red, blue = render(draw)[1]
    assert red["box"] == (100, 100, 300, 300)
    assert red["auc"] == pytest.approx(0.8) and blue["auc"] == pytest.approx(0.7)
    assert red["printed"] == (0.69 if wrong else 0.8) and blue["printed"] == 0.7
    assert bool(red["flags"]) == wrong and not blue["flags"]


def test_negative_cubic_controls_disagree():
    def draw(page):
        curve(page, Y, cubic=True)
        curve(page, Y, y0=350)

    entries, _ = render(draw)
    assert len(entries) == 2 and not list(scan.within(entries))


def test_negative_disconnected_path():
    def draw(page):
        shape = page.new_shape()
        for x in range(30):
            shape.draw_line(
                (60 + 8 * x, 100 + Y[x % 20]), (64 + 8 * x, 105 + Y[x % 20])
            )
        shape.finish(closePath=False)
        shape.commit()

    assert not render(draw)[0]


def test_negative_confidence_level():
    assert scan.claims("Stacked model, AUC (95% Cl)") == []
    assert scan.claims("AUROC (95% CI) = unknown") == []
    assert scan.claims("AUC 95% confidence interval") == []
    assert scan.claims("AUC = 89.4% (95% CI)") == [pytest.approx(0.894)]


def test_negative_same_sha():
    es = panel("dots", 17, 1, RED)
    assert es and not list(
        scan.cross(({"pmc": pm, "sha": "abc"}, es[0], pm) for pm in ("PMC1", "PMC2"))
    )
