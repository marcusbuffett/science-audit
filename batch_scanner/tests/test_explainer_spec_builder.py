import copy
import json
import math
import sqlite3

import pytest

from scripts import explainer_queue as queue
from scripts import explainer_spec_builder as b


def clone(spec):
    return copy.deepcopy(spec)


SAMPLES = b.sample_specs()


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_every_sample_is_valid_and_json_safe(name):
    spec = SAMPLES[name]
    assert b.validate_explainer_spec(spec) == []
    # Round-trips through JSON (Postgres jsonb) without NaN or Infinity.
    assert json.loads(json.dumps(spec, allow_nan=False)) == spec


def test_samples_cover_every_kind_and_variant():
    kinds = {s["kind"] for s in SAMPLES.values()}
    assert kinds == set(b.KINDS)
    assert {s["variant"] for s in SAMPLES.values() if s["kind"] == "averages"} == set(b.AVERAGES_VARIANTS)
    assert {s["variant"] for s in SAMPLES.values() if s["kind"] == "series"} == set(b.SERIES_VARIANTS)


# ---- offsets ---------------------------------------------------------------

def test_offsets_computes_shift_and_tail():
    spec = b.build_offsets_spec(
        "Title", "Source", "A", "B", "µm²",
        [("508.792", "458.792"), ("437.664", "437.664"), ("17.761623", "18.761623")], "3 of 3", "detail")
    assert [(r["shift"], r["tail"]) for r in spec["rows"]] == [("−50", ".792"), ("0", ".664"), ("+1", ".761623")]
    assert "matched" not in spec


def test_offsets_rejects_bad_rows_and_counts():
    ok = dict(title="T", source="S", col_a="A", col_b="B", shift_label="x", result="r", detail="d")
    with pytest.raises(ValueError, match="at most|must have 1–4"):
        b.build_offsets_spec(rows=[("1.1", "2.1")] * 5, **ok)
    with pytest.raises(ValueError, match="suffix"):
        b.build_offsets_spec(rows=[{"a": "1.5", "b": "2.5", "shift": "+1", "tail": "9"}], **ok)
    with pytest.raises(ValueError, match="must not exceed"):
        b.build_offsets_spec(rows=[("1.1", "2.1")], matched=3, total=2, **ok)
    with pytest.raises(ValueError, match="cannot compute shift"):
        b.build_offsets_spec(rows=[("abc", "2.1")], **ok)
    with pytest.raises(ValueError, match="do not fit"):
        b.build_offsets_spec(rows=[("1234567.123456789", "1234568.123456789")], **ok)


# ---- averages --------------------------------------------------------------

def test_partition_colors_and_slots():
    partition = b.build_partition("Rows", 4, [("A", 2), ("B", 1), ("C", 1)], slots=[0, 1, 2, 0])
    assert [s["color"] for s in partition["segments"]] == ["teal", "tealMid", "tealLight"]
    bad = clone(SAMPLES["averages_midpoint"])
    bad["partition"]["segments"][0]["color"] = "#ff0000"
    assert any("color" in e for e in b.validate_explainer_spec(bad))
    bad = clone(SAMPLES["averages_midpoint"])
    bad["partition"]["slots"][0] = 1
    assert any("slots" in e for e in b.validate_explainer_spec(bad))
    bad = clone(SAMPLES["averages_midpoint"])
    bad["partition"]["total"] = 241
    assert any("total" in e for e in b.validate_explainer_spec(bad))
    bad = clone(SAMPLES["averages_midpoint"])
    bad["partition"]["segments"][0]["label"] = "x" * 80
    assert any("legend too wide" in e for e in b.validate_explainer_spec(bad))


def test_averages_variant_requirements():
    with pytest.raises(ValueError, match="variant"):
        b.build_averages_spec("nope", "T", "S", "R", SAMPLES["averages_midpoint"]["partition"])
    with pytest.raises(ValueError, match="inputs"):
        b.build_averages_spec("midpoint", "T", "S", "R", SAMPLES["averages_midpoint"]["partition"],
                              inputs=["1"], cells=["A", "B", "C"], value="2")
    with pytest.raises(ValueError, match="not all be equal"):
        b.build_averages_spec("imputed", "T", "S", "R", SAMPLES["averages_midpoint"]["partition"],
                              measured=[("A1", 2.0), ("B1", 2.0)], copies=["C1"])
    with pytest.raises(ValueError, match="rows"):
        b.build_averages_spec("derived", "T", "S", "R", SAMPLES["averages_midpoint"]["partition"],
                              rows=[("a", "b", "c")])
    spec = clone(SAMPLES["averages_midpoint"])
    spec["formula"] = "harmonic"
    assert any("formula" in e for e in b.validate_explainer_spec(spec))


# ---- streams ---------------------------------------------------------------

def test_streams_validation():
    good = SAMPLES["streams"]
    for edit, text in [
        (lambda s: s.update(draws=[1, 2, 3]), "draws"),
        (lambda s: s["draws"].__setitem__(0, math.inf), "finite"),
        (lambda s: s.update(blocks=[[5, 3]]), "matched <= examined"),
        (lambda s: s.update(decimals=13), "decimals"),
        (lambda s: s.update(scale=0), "zero"),
        (lambda s: s.update(blocks=[]), "blocks"),
        (lambda s: s.update(result=""), "empty"),
        (lambda s: s.update(decimals=12, offset=123456789.0, scale=0.123456789012345), "9px"),
    ]:
        spec = clone(good)
        edit(spec)
        assert any(text in e for e in b.validate_explainer_spec(spec)), text


# ---- paired crops ----------------------------------------------------------

def test_paired_crops():
    assert b.build_paired_crops_spec("A", "B") == {"kind": "paired_crops", "labelA": "A", "labelB": "B"}
    assert b.build_paired_crops_spec("A", "B", True)["alignedFade"] is True
    with pytest.raises(ValueError, match="labelA"):
        b.build_paired_crops_spec("", "B")
    with pytest.raises(ValueError, match="too wide"):
        b.build_paired_crops_spec("x" * 40, "B")
    bad = {"kind": "paired_crops", "labelA": "A", "labelB": "B", "alignedFade": "yes"}
    assert any("alignedFade" in e for e in b.validate_explainer_spec(bad))


# ---- series: normalisation -------------------------------------------------

def points_of(spec, *path):
    node = spec["data"]
    for key in path:
        node = node[key]
    return node


def test_recordings_normalise_into_the_plot_box():
    spec = b.build_series_recordings_spec("T", "R", [("a", "b")], [[5, 9, 1, 3]])
    pts = points_of(spec, "plots")[0]["points"]
    assert pts[0][0] == 0 and pts[-1][0] == 130
    assert min(p[1] for p in pts) == 0 and max(p[1] for p in pts) == 1
    assert pts[2][1] == 1 and pts[1][1] == 0  # lowest value at the bottom (y = 1), highest at the top
    with pytest.raises(ValueError, match="same length"):
        b.build_series_recordings_spec("T", "R", [("a", "b")], [[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="finite"):
        b.build_series_recordings_spec("T", "R", [("a", "b")], [[1, math.nan, 3]])
    with pytest.raises(ValueError, match="at least 2"):
        b.build_series_recordings_spec("T", "R", [("a", "b")], [[1]])
    with pytest.raises(ValueError, match="must have 1–4"):
        b.build_series_recordings_spec("T", "R", [("a", "b")] * 5, [[1, 2, 3]] * 5)


def test_long_series_are_simplified_within_the_point_cap():
    values = [math.sin(i / 20) * 50 + (i % 7) for i in range(5000)]
    spec = b.build_series_recordings_spec("T", "R", [("a", "b")], [values], max_points=150)
    pts = points_of(spec, "plots")[0]["points"]
    assert 2 < len(pts) <= 150
    assert pts[0][0] == 0 and pts[-1][0] == 130
    assert b.validate_explainer_spec(spec) == []


def test_overlay_matches_the_trace_geometry():
    spec = b.build_series_overlay_spec("T", "a", "b", "0 s", "9 s", "R", [1, 3, 2, 5], times=[0, 1, 3, 9],
                                       shift=10, unit="°C")
    data = spec["data"]
    assert data["points"][0] == [20.0, 100.0] and data["points"][-1] == [340.0, 0.0]
    assert data["shift"] == 10 and data["shiftLabel"] == "10 °C" and data["span"] == 4
    plain = b.build_series_overlay_spec("T", "a", "b", "l", "r", "R", [1, 2, 3])
    assert "shift" not in plain["data"]
    assert [p[0] for p in plain["data"]["points"]] == [20.0, 180.0, 340.0]
    with pytest.raises(ValueError, match="constant"):
        b.build_series_overlay_spec("T", "a", "b", "l", "r", "R", [2, 2, 2])
    with pytest.raises(ValueError, match="must not decrease"):
        b.build_series_overlay_spec("T", "a", "b", "l", "r", "R", [1, 2, 3], times=[0, 2, 1])
    with pytest.raises(ValueError, match="non-zero"):
        b.build_series_overlay_spec("T", "a", "b", "l", "r", "R", [1, 2, 3], times=[5, 5, 5])


def scaled_spec(**plot):
    base = {"label": "P", "a": [2.0, 4.0, 6.0], "b": [1.0, 2.0, 3.0], "scale": 2.0}
    return b.build_series_scaled_spec("T", "A", "B", "B × 2", "op", "R", "tol", [{**base, **plot}])


def test_scaled_scales_about_the_zero_line_and_stays_in_bounds():
    spec = scaled_spec()
    plot = spec["data"]["plots"][0]
    a_line, b_line = plot["lines"]
    assert all(b.SCALED_Y[0] <= y <= b.SCALED_Y[1] for _, y in a_line + b_line)
    assert a_line[0][0] == 0 and a_line[-1][0] == 148
    zero = plot["zeroY"]
    scaled_b = [zero + plot["scale"] * (y - zero) for _, y in b_line]
    assert [round(y, 1) for y in scaled_b] == [round(y, 1) for _, y in a_line]


def test_scaled_rejects_mismatched_or_degenerate_data():
    with pytest.raises(ValueError, match="differs from a"):
        scaled_spec(scale=3.0)
    with pytest.raises(ValueError, match="positive"):
        scaled_spec(scale=-1.0)
    with pytest.raises(ValueError, match="constant"):
        scaled_spec(a=[1.0, 1.0], b=[1.0, 1.0], scale=1.0)
    spec = clone(scaled_spec())
    spec["data"]["plots"][0]["lines"][1][0][1] = 90
    assert any("leaves the plot" in e or "outside" in e for e in b.validate_explainer_spec(spec))


def curve_spec(**plot):
    base = {"caption": "Cap", "a_y": [10.0, 30.0, 20.0], "b_y": [5.0, 15.0, 10.0], "scale_y": 0.5}
    return b.build_series_curve_check_spec("T", ["A", "B"], "op", "ex", "R", "D", [{**base, **plot}])


def test_curve_check_transform_lands_the_first_curve_on_the_second():
    spec = curve_spec()
    plot = spec["data"]["plots"][0]
    a_line, b_line = plot["lines"]
    sy, rise = plot.get("scaleY", 1), plot.get("rise", 0)
    moved = [sy * y + rise for _, y in a_line]
    assert [round(y, 2) for y in moved] == [round(y, 2) for _, y in b_line]
    assert all(b.CURVE_Y[0] <= y <= b.CURVE_Y[1] for _, y in a_line + b_line)
    assert all(0 <= x <= b.CURVE_WIDTH_ONE for x, _ in a_line + b_line)


def test_curve_check_offset_shift_and_release():
    spec = curve_spec(a_y=[1, 2, 3, 4], b_y=[11, 12, 13, 14], scale_y=1, offset_y=10,
                      a_x=[0, 1, 2, 3], b_x=[5, 6, 7, 8], shift_x=5, release=(1, 3))
    plot = spec["data"]["plots"][0]
    assert plot["shiftX"] > 0 and plot["rise"] > 0 and "scaleY" not in plot
    assert len(plot["release"]) == 2
    two = b.build_series_curve_check_spec(
        "T", ["A", "B"], "op", "ex", "R", "D",
        [{"caption": "one", "a_y": [1, 2, 3], "b_y": [1, 2, 3]}, {"caption": "two", "a_y": [3, 2, 1], "b_y": [3, 2, 1]}])
    assert all(x <= b.CURVE_WIDTH_TWO for p in two["data"]["plots"] for line in p["lines"] for x, _ in line)


def test_curve_check_rejects_a_false_relation():
    with pytest.raises(ValueError, match="differs from"):
        curve_spec(scale_y=0.4)
    with pytest.raises(ValueError, match="release"):
        curve_spec(release=(1, 2))
    with pytest.raises(ValueError, match="positive"):
        curve_spec(scale_y=-0.5)


# ---- volatile_formula ------------------------------------------------------

def test_volatile_formula_validation():
    good = SAMPLES["volatile_formula"]
    assert b.validate_explainer_spec(good) == []
    for edit, text in [
        (lambda s: s.update(formula="RANDBETWEEN(1,10)"), "start with '='"),
        (lambda s: s.update(affected=2000), "exceed total"),
        (lambda s: s.update(rows=[]), "2–3"),
        (lambda s: s["rows"][0].update(recalcs=["1.0", "2.0"]), "3"),
        (lambda s: s["rows"][0].update(recalcs=["0.87750", "0.87750", "0.87750"]), "differ from saved"),
        (lambda s: s.update(result=""), "empty"),
    ]:
        spec = clone(good)
        edit(spec)
        assert any(text in e for e in b.validate_explainer_spec(spec)), text


# ---- validator edge cases --------------------------------------------------

@pytest.mark.parametrize("spec", [None, 3, "offsets", [], {}, {"kind": "mystery"}, {"kind": "series"},
                                  {"kind": "series", "variant": "scaled"}, {"kind": "averages"}])
def test_validator_rejects_non_specs_without_raising(spec):
    assert b.validate_explainer_spec(spec)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, "1", None, True])
def test_validator_rejects_non_finite_numbers(bad):
    spec = clone(SAMPLES["series_recordings"])
    spec["data"]["plots"][0]["points"][1][1] = bad
    assert any("finite" in e for e in b.validate_explainer_spec(spec))


def test_validator_enforces_plot_bounds_and_text_widths():
    spec = clone(SAMPLES["series_overlay"])
    spec["data"]["points"][0][0] = 5
    assert any("outside" in e for e in b.validate_explainer_spec(spec))
    spec = clone(SAMPLES["series_curve_check"])
    spec["data"]["plots"][0]["lines"][0][0][1] = 90
    assert any("outside" in e for e in b.validate_explainer_spec(spec))
    spec = clone(SAMPLES["series_curve_check"])
    spec["data"]["plots"][0]["scaleY"] = 50
    assert any("transformed point leaves the plot" in e for e in b.validate_explainer_spec(spec))
    spec = clone(SAMPLES["series_recordings"])
    spec["data"]["title"] = "x" * 80
    assert any("too wide" in e for e in b.validate_explainer_spec(spec))
    spec = clone(SAMPLES["series_recordings"])
    spec["data"]["title"] = "   "
    assert any("must not be empty" in e for e in b.validate_explainer_spec(spec))
    spec = clone(SAMPLES["series_recordings"])
    spec["data"]["plots"][0]["points"][2][0] = -1
    assert b.validate_explainer_spec(spec)
    spec = clone(SAMPLES["series_recordings"])
    spec["data"]["plots"][0]["points"] = [[0, 0], [100, 0.5], [50, 1]]
    assert any("must not decrease" in e for e in b.validate_explainer_spec(spec))


def test_assert_valid_lists_every_problem():
    with pytest.raises(ValueError) as caught:
        b.assert_valid_explainer_spec({"kind": "offsets", "title": "", "rows": []})
    message = str(caught.value)
    assert "spec.title" in message and "spec.rows" in message and "spec.colA" in message


# ---- queue integration -----------------------------------------------------

def test_findings_with_a_valid_spec_leave_the_unexplained_queue():
    def finding(i, kind):
        return {"id": i, "pmcid": f"PMC{i}", "journal": "J", "year": 2025, "citations": 1, "severity": "critical",
                "impact": "undermines_key_figure", "issue_type": "unexplained_image_duplication",
                "title": "t", "has_visual_proof": True, "panel_a_url": "a", "panel_b_url": "b",
                "explainer_kind": kind}

    rows = [finding(1, None), finding(2, "paired_crops"), finding(3, "series"), finding(4, "bogus")]
    grouped = queue.buckets(rows, set())
    assert [r["id"] for r in grouped["PairedCrops"]] == [4, 1]


def test_published_query_projects_the_spec_kind():
    with sqlite3.connect(":memory:") as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
        CREATE TABLE papers (pmcid, journal_canonical, journal_raw, year, citations,
            impact_grade, is_retracted, has_expression_of_concern, has_correction);
        CREATE TABLE findings (id, paper_id, effective_verdict, cross_model_verified,
            effective_severity, conclusion_impact, title, issue_type, lay_title, summary,
            lay_summary, category_raw, has_visual_proof, evidence_json);
        """)
        for i, brief in enumerate([{}, {"explainer_spec": SAMPLES["offsets"]}]):
            db.execute("INSERT INTO papers VALUES (?, 'J', NULL, 2025, 1, 'A', 0, 0, 0)", (i,))
            db.execute("""INSERT INTO findings (id,paper_id,effective_verdict,cross_model_verified,
                        effective_severity,evidence_json) VALUES (?,?,'confirmed',1,'critical',?)""",
                       (i, i, json.dumps({"reader_brief": brief})))
        rows = db.execute(queue.PUBLISHED.replace("%s", "?"), ("critical",)).fetchall()
        assert {r["id"]: r["explainer_kind"] for r in rows} == {0: None, 1: "offsets"}
