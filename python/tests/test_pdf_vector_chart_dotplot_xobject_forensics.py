"""All fixture pages are serialized PDF content, reopened before extraction."""

import random
from pathlib import Path

import pymupdf as pdf
import pytest

from tools.scanners import pdf_vector_chart_dotplot_xobject_forensics_scanner as s

YS = [
    17.127,
    37.165,
    21.335,
    55.711,
    78.342,
    36.164,
    68.541,
    50.714,
    46.343,
    24.348,
    87.594,
    65.947,
]


def chart(page, x, kind, j=0, scale=1, variant=""):
    d = 165
    page.draw_line((x, 45), (x, d))
    page.draw_line((x, d), (x + 160, d))
    color = (0.2, 0.2, 0.8) if j else (0.9, 0, 0)
    if kind == "axes":
        return
    if kind == "bars":
        for i, (val, e) in enumerate(zip([40, 62, 47, 82, 65], [4, 10, 7, 5, 12])):
            if variant == "noerror":
                e = 0
            if j and i == 1 and variant == "error":
                e = 5
            if j and i == 1 and variant == "height":
                val = 70
            a = x + 20 + 29 * i
            t = d - val * scale
            page.draw_rect((a - 9, t, a + 9, d), fill=color)
            if e:
                page.draw_line((a, t - e * scale), (a, t + e * scale))
                page.draw_line((a - 4, t - e * scale), (a + 4, t - e * scale))
                page.draw_line((a - 4, t + e * scale), (a + 4, t + e * scale))
        return
    if kind == "line":
        ys = [15, 32, 19, 52, 45, 71, 40, 64]
        if variant == "linear":
            ys = list(range(15, 55, 5))
        if variant == "short":
            ys = ys[:5]
        if variant == "different" and j:
            ys[2] += 3
        page.draw_polyline(
            [(x + 8 + 18 * i, d - y * scale) for i, y in enumerate(ys)], color=color
        )
        return
    if kind in ("location", "bracket"):
        for i in range(3):
            page.insert_text((x - 18, d + 2 - 60 * i), str(i * 5), fontsize=7)
        if variant == "log":
            page.insert_text((x + 10, 41), "log10")
        for i in range(2):
            a = x + 40 + 80 * i
            t = (
                d
                - (87 if kind == "location" and not i and variant != "correct" else 44)
                * scale
            )
            page.draw_rect((a - 24, t, a + 24, d), fill=(0.7, 0.7, 0.7))
            for k, y in enumerate([32, 36, 49, 59]):
                if variant == "clipped" and not k:
                    y = 1
                if variant == "overlap" and k == 1:
                    y = 32
                ox = 0 if variant == "overlap" else k * 9 - 14
                page.draw_circle((a + ox, d - y * scale), 2, fill=color)
        if kind == "bracket":
            page.draw_polyline(
                [(x + 40, 69), (x + 40, 65), (x + 120, 65), (x + 120, 69)]
            )
            page.insert_text(
                (x + (50 if variant == "offset" else 75), 62), "***", fontsize=8
            )
        return
    ys = YS
    if variant == "few":
        ys = ys[:7]
    if variant == "eight":
        ys = ys[:8]
    if variant == "integer":
        ys = [8, 12, 23, 31, 35, 42, 50, 71]
    if variant == "grid":
        ys = [10, 25, 40, 55] * 3
    if variant == "legend":
        ys = [45] * 12
    if variant == "independent":
        ys = random.Random(j + 2).sample(range(101, 900), 12)
        ys = [z / 10 for z in ys]
    for i, y in enumerate(ys):
        u = x + 12 + (i * 11 if variant != "grid" else i // 4 * 40)
        if variant == "jitter" and j:
            u += i % 3 * 2
        page.draw_circle((u, d - y * scale), 2, fill=color)


def run(kind, scale=1, variant="", cross=False, form=False):
    doc = pdf.open()
    page = doc.new_page(width=520, height=230)
    if form:
        source = pdf.open()
        chart(source.new_page(width=220, height=200), 30, kind, variant=variant)
    for j in range(1 if kind in ("location", "bracket") else 2):
        if j and cross:
            page = doc.new_page(width=520, height=230)
        x = 30 + (0 if cross else 255 * j)
        title = "GeneA" if not j or variant == "same" else "GeneB"
        if variant in ("inset", "logo", "overview", "watermark", "schematic"):
            title = variant + " " + title
        page.insert_text((x, 34), title)
        if form:
            page.show_pdf_page(pdf.Rect(x - 30, 0, x + 190, 200), source, 0)
        else:
            chart(
                page,
                x,
                kind,
                j,
                scale if j or kind in ("location", "bracket") else 1,
                variant,
            )
    with pdf.open(stream=doc.tobytes(), filetype="pdf") as reopened:
        charts = [z for page in reopened for z in s.panels(page, s.compact(page))]
        return s.matches(reopened, charts)


@pytest.mark.parametrize(
    "kind,scale,variant,cross,form,expected",
    [
        ("dots", 1, "", False, True, "V1"),
        ("line", 1, "", True, True, "V1"),
        ("dots", 1, "", True, True, "V1"),
        ("line", 1, "", False, True, "V1"),
        ("dots", 1, "", False, False, "V2"),
        ("dots", 0.73, "", True, False, "V2"),
        ("dots", 0.84, "jitter", False, False, "V2"),
        ("dots", 1.22, "eight", True, False, "V2"),
        ("bars", 1, "", False, False, "V3"),
        ("bars", 0.74, "", True, False, "V3"),
        ("line", 1, "", False, False, "V3"),
        ("line", 1.28, "", True, False, "V3"),
        ("location", 1, "", False, False, "V4"),
        ("location", 0.8, "", False, False, "V4"),
        ("bracket", 1, "", False, False, "V4"),
        ("bracket", 0.9, "", False, False, "V4"),
    ],
)
def test_positive(kind, scale, variant, cross, form, expected):
    hits = run(kind, scale, variant, cross, form)
    assert len(hits) == 1
    h = hits[0]
    assert h["module"] == expected and h["kind"] == kind
    if form:
        assert len(h["xref"]) == 1
    if kind == "bracket":
        assert min(h["mwu"], h["welch"]) > 0.25
    if kind == "location":
        assert h["mean"] == pytest.approx(44 * scale, abs=0.001)
    if kind == "bars":
        assert min(h["r_bar"], h["r_error"]) > 0.9999
    if variant == "jitter":
        assert h["mode"] == "y"


@pytest.mark.parametrize(
    "kind,variant",
    [
        ("dots", "independent"),
        ("dots", "integer"),
        ("dots", "grid"),
        ("dots", "legend"),
        ("dots", "few"),
        ("dots", "same"),
        ("dots", "inset"),
        ("dots", "overview"),
        ("dots", "logo"),
        ("dots", "watermark"),
        ("dots", "schematic"),
        ("axes", ""),
        ("bars", "error"),
        ("bars", "height"),
        ("bars", "noerror"),
        ("line", "different"),
        ("line", "linear"),
        ("line", "short"),
        ("location", "log"),
        ("location", "correct"),
        ("location", "clipped"),
        ("location", "overlap"),
        ("bracket", "offset"),
    ],
)
def test_negative(kind, variant):
    assert (
        run(
            kind,
            variant=variant,
            form=variant
            in ("logo", "overview", "inset", "watermark", "schematic", "legend")
            or kind == "axes",
        )
        == []
    )


def historical(name, page):
    with pdf.open(next(Path("data/papers").glob(name))) as doc:
        p = doc[page - 1]
        return s.matches(doc, s.panels(p, s.compact(p)))


@pytest.mark.corpus("data/papers/PMC6318225/mmc1.pdf")
def test_historical_form():
    h = historical("PMC6318225/mmc1.pdf", 10)
    assert sorted(v["n"] for v in h if v.get("xref") == [1208]) == [169, 211]
    assert (
        "Standard risk" in h[0]["left"]["label"]
        and "High risk" in h[0]["right"]["label"]
    )


@pytest.mark.corpus("data/papers/PMC8222224/*MOESM1_*.pdf")
def test_historical_dots():
    h = next(v for v in historical("PMC8222224/*MOESM1_*.pdf", 12) if v["n"] == 208)
    assert h["dxy"] < 0.00003
    assert "YAP1" in h["left"]["label"] and "MYC" in h["right"]["label"]


def test_condition_columns():
    doc = pdf.open()
    p = doc.new_page()
    p.draw_rect((30, 45, 210, 165))
    for x, label in [(70, "VEH"), (165, "Drug")]:
        p.insert_text((x - 10, 178), label)
        for i, y in enumerate(YS):
            p.draw_circle((x + i * 0.75, 165 - y), 1.5, fill=(1, 0, 0))
    with pdf.open(stream=doc.tobytes(), filetype="pdf") as d:
        hits = s.matches(d, s.panels(d[0], s.compact(d[0])))
        assert len(hits) == 1 and hits[0]["n"] == 12 and hits[0]["dxy"] < 0.002


@pytest.mark.corpus("data/papers/PMC9044631/PMC9044631.2.pdf")
def test_historical_dense_roi():
    # Only the panel letter is selectable. Use a manually verified region, separate
    # from the blind sweep which correctly records this page as over the path cap.
    with pdf.open("data/papers/PMC9044631/PMC9044631.2.pdf") as doc:
        page = doc[12]
        q = [
            (p["rect"], p.get("fill") is not None, p["type"] != "f", p["items"])
            for p in page.get_cdrawings()
            if p["rect"][1] > 550
        ]
        frames, dots, *_ = s.geometry(q)
        markers = max(dots.values(), key=len)
        clouds = [
            sorted((x, y) for x, y in markers.values() if s.inside(box, x, y))
            for box in sorted(frames)
        ]
        assert list(map(len, clouds)) == [63] * 5
        for cloud in clouds[1:]:
            assert s.agree("dots", clouds[0], cloud)["dxy"] < 0.002
