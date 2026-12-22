import json
import sqlite3

import pytest

from scripts import explainer_queue as queue


def test_project_catalogs():
    ids = queue.registered_ids()
    assert {2233, 3944, 1043, 3454, 3462, 3261, 774, 4049, 3855, 3777, 3968, 4724} <= ids
    assert not ids.intersection({360, 240, 10896730})


def test_catalogs_only_read_named_exported_maps(tmp_path):
    for index, name in enumerate(("ListScene", "Averages", "Series", "Streams", "PairedCrops", "Offsets")):
        key = "bespoke" if index == 0 else name[0].lower() + name[1:]
        entry = "['PMC88', Survival]" if index == 0 else ("'DOI_10.1038_s41560-020-0666-x'" if index == 1 else "'PMC88'")
        (tmp_path / f"{name}.tsx").write_text(f"""
const examples = {{ 99: 'PMC200' }}
// export const {key}Catalog = {{ 90: 'PMC20' }}
export const {key}Catalog: Record<number, string> = {{
  // 555: 'PMC100',
  /* 123: 'PMC45', */
  {index + 1}: {entry},
}}
export const extra = {{ 88: 'PMC1234' }}
""")
    assert queue.registered_ids(tmp_path) == set(range(1, 7))
    path = tmp_path / "Offsets.tsx"
    path.write_text("export const offsetsCatalog = { 1: 'PMC2' }")
    with pytest.raises(ValueError, match="Duplicate"):
        queue.registered_ids(tmp_path)
    path.write_text("export const offsetsCatalog = { 777: computed }")
    with pytest.raises(ValueError, match="Malformed"):
        queue.registered_ids(tmp_path)
    path.write_text("const offsetsCatalog = { 777: 'PMC8' }")
    with pytest.raises(ValueError, match="Missing"):
        queue.registered_ids(tmp_path)


def finding(i, **kwargs):
    return {
        "id": i, "pmcid": f"PMC{i}", "journal": "Journal", "year": 2025,
        "citations": 3, "severity": "critical", "impact": "undermines_key_figure",
        "issue_type": "vector_or_data_duplication", "title": "A formula error",
        **kwargs,
    }


@pytest.mark.parametrize(("proof", "a", "b", "expected"), [
    (True, "a", "b", "PairedCrops"),
    (False, "a", "b", "PairedCrops_needs_crops"),
    (True, None, "b", "PairedCrops_needs_crops"),
    (True, "a", " ", "PairedCrops_needs_crops"),
])
def test_crop_readiness(proof, a, b, expected):
    row = finding(1, issue_type="unexplained_image_duplication", title="repeated rows",
                  has_visual_proof=proof, panel_a_url=a, panel_b_url=b)
    assert queue.classify(row) == expected


@pytest.mark.parametrize("generator", ["seed", "MT19937", "MATLAB", "NumPy", "Python",
                                        "R", "PRNG", "LCG", "random sequence"])
def test_streams_require_issue_and_generator(generator):
    row = finding(2, title=f"{generator} and a midpoint")
    assert queue.classify(row) == "Averages"
    row["issue_type"] = "synthetic_or_prng_data"
    assert queue.classify(row) == "Streams"
    row["title"] = "A random spreadsheet formula"
    assert queue.classify(row) == "Bespoke"


@pytest.mark.parametrize(("text", "expected"), [
    ("Midpoints of shifted curves", "Averages"),
    ("A column contains the average", "Averages"),
    ("Mean of other replicates", "Averages"),
    ("Halfway between readings", "Averages"),
    ("Whole-number shifts in repeated rows", "Offsets"),
    ("round-integer differences", "Offsets"),
    ("fixed integer offset", "Offsets"),
    ("Equal decimal tails", "Offsets"),
    ("Cloned traces", "Series"),
    ("Repeated curves", "Series"),
    ("Shifted spectra", "Series"),
    ("Scaled cycles", "Series"),
    ("Profiles are identical", "Series"),
    ("Repeated rows and columns", "Series"),
    ("Two curves have a fixed shift of 0.012", "Series"),
    ("Live RAND() formulas supply 4,348 peptide counts", "VolatileFormula"),
    ("Body surface area uses RANDBETWEEN across 2005", "VolatileFormula"),
    ("Counting different rows", "Bespoke"),
    ("A p-value changed", "Bespoke"),
])
def test_routes(text, expected):
    assert queue.classify(finding(1, title=text)) == expected


def test_fractional_detector_wins_over_incidental_average_curve():
    row = finding(1, title="Glycolysis traces share readings", category_raw="batch_v9/fractional_carryover",
                  summary="The figure shows the average curves")
    assert queue.classify(row) == "Offsets"


def test_priority_registration_and_template_filter():
    rows = [
        finding(1, severity="high", citations=4000),
        finding(2, impact="changes_or_invalidates_outcome"),
        finding(3, citations=300),
        finding(4, citations=300),
        finding(5, citations=600),
        finding(6, title="Decimal tails"),
    ]
    grouped = queue.buckets(rows, {5}, "Bespoke")
    assert list(grouped) == ["Bespoke"]
    assert [r["id"] for r in grouped["Bespoke"]] == [2, 4, 3, 1]


@pytest.mark.parametrize(("route", "size"), [
    ("PairedCrops", 5), ("PairedCrops_needs_crops", 3), ("Streams", 3),
    ("Averages", 4), ("Offsets", 4), ("Series", 3), ("VolatileFormula", 4), ("Bespoke", 1),
])
def test_batch_sizes_and_payload(route, size):
    rows = [finding(i, summary="private routing field") for i in range(2 * size, 0, -1)]
    batches = queue.batches({route: rows})
    assert len(batches) == 2
    for b in batches:
        assert b["recommended_batch_size"] == len(b["findings"]) == size
        assert b["template"] == route
        assert b["spawn_mode"] == ("bespoke_single" if size == 1 else "template_batch")
        assert set(b["findings"][0]) == set(finding(1))
        assert b["target_file"].endswith(".tsx")
    assert [r["id"] for b in batches for r in b["findings"]] == list(range(size * 2, 0, -1))


def test_parallel_wave_never_assigns_a_file_twice_or_underfills():
    groups = {
        "PairedCrops": [finding(i) for i in range(100, 90, -1)],
        "PairedCrops_needs_crops": [finding(i) for i in range(80, 77, -1)],
        "Offsets": [finding(51), finding(50)],
        "Bespoke": [finding(31), finding(30)],
        "Streams": [finding(3), finding(2), finding(1)],
    }
    wave = queue.batches(groups, 4)
    assert [b["findings"][0]["id"] for b in wave] == [100, 31, 30, 3]
    assert len({b["target_file"] for b in wave}) == 4
    assert queue.batches(groups, 2) == wave[:2]


def test_publication_filters_run_in_the_query():
    # Exercise the actual WHERE clause, replacing only the driver placeholder.
    with sqlite3.connect(":memory:") as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
        CREATE TABLE papers (pmcid, journal_canonical, journal_raw, year, citations,
            impact_grade, is_retracted, has_expression_of_concern, has_correction);
        CREATE TABLE findings (id, paper_id, effective_verdict, cross_model_verified,
            effective_severity, conclusion_impact, title, issue_type, lay_title, summary,
            lay_summary, category_raw, has_visual_proof, evidence_json);
        """)
        for i, status in enumerate(["confirmed", "high", "retracted", "concern", "unverified",
                                    "under_review", "medium", "ungraded", "separate_issue",
                                    "same_issue", "unknown"]):
            db.execute("INSERT INTO papers VALUES (?, 'Test', NULL, 2025, 1, ?, ?, ?, ?)",
                       (i, None if status == "ungraded" else "A", status == "retracted",
                        status == "concern", i >= 8))
            brief = {"correction_status": status} if status != "unknown" else {}
            db.execute("""INSERT INTO findings (id,paper_id,effective_verdict,cross_model_verified,
                        effective_severity,evidence_json) VALUES (?,?,?,?,?,?)""",
                       (i, i, status if status == "under_review" else "confirmed", status != "unverified",
                        status if status in ("high", "medium") else "critical",
                        json.dumps({"reader_brief": brief})))
        sql = queue.PUBLISHED.replace("%s", "?")
        assert {r["id"] for r in db.execute(sql, ("critical",))} == {0, 8}
        assert {r["id"] for r in db.execute(sql, ("high",))} == {0, 1, 8}
