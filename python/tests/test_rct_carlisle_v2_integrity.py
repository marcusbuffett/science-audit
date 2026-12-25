import unittest
from itertools import combinations

import numpy as np
import pytest
from scipy.stats import f, ttest_ind_from_stats

from tools.scanners import rct_carlisle_v2_integrity_scanner as sc


def table(rows, n=60):
    return {
        "rows": [["Characteristic", f"A (n={n})", f"B (n={n})"], *rows],
        "head": 1,
        "caption": "Baseline",
        "foot": "",
        "label": "Table 1",
        "index": [1, 1],
    }


def positive(mode):
    return table(
        [
            [
                f"Measure {i}",
                f"{i + 20}.000 ± {i + 4}.000",
                f"{i + (20.001 if mode == 'similar' else 50 if mode == 'imbalanced' else 21):.3f} ± {i + (4 if mode == 'sd' else 5)}.000",
            ]
            for i in range(9)
        ]
    )


def genuine(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(30, 120))
    labels = [
        "Height",
        "Weight",
        "BMI",
        "SBP",
        "DBP",
        "MAP",
        "TC",
        "LDL",
        "HDL",
        "Age",
        "AST",
        "Hb",
        "Cr",
        "Bilirubin",
        "HbA1c",
    ]
    ids = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 4, 5, 6, 7, 8]
    base = rng.multivariate_normal(np.zeros(9), np.eye(9), size=(2, n))
    vals = (
        50
        + np.array(ids) * 12
        + 6 * base[:, :, ids]
        + rng.normal(size=(2, n, len(ids)))
    )
    rows = []
    for i, label in enumerate(labels):
        digits = int(rng.integers(0, 2))
        rows.append(
            [
                label,
                *[
                    f"{a.mean():.{digits}f} ± {a.std(ddof=1):.{digits}f}"
                    for a in vals[:, :, i]
                ],
            ]
        )
    for i in range(4):
        k = rng.binomial(n, 0.2 + 0.1 * i, 2)
        rows.append([f"History {i}", *[f"{v} ({100 * v / n:.1f}%)" for v in k]])
    return table(rows, n)


class TestScreens(unittest.TestCase):
    def test_positive(self):
        for mode in ["similar", "imbalanced", "sd"]:
            r = sc.baseline(positive(mode))
            self.assertTrue(r["CS2" if mode == "sd" else "CS1"]["flag"])
            if mode == "similar":
                self.assertGreater(r["CS1"]["cdf"], 0.99995)
            if mode == "imbalanced":
                self.assertLess(r["CS1"]["cdf"], 0.00005)
        self.assertEqual(sc.baseline(positive("sd")), sc.baseline(positive("sd")))

    def test_continuous(self):
        r = sc.continuous([sc.pair("62 ± 8")] * 2, [100, 100], np.random.default_rng(1))
        self.assertTrue(0.6 < r["p"] < 0.9)
        self.assertTrue(0.5 < r["p_F"] < 0.9)
        r = sc.continuous(
            [sc.pair("62.0000 ± 8.0000"), sc.pair("60.0000 ± 9.0000")],
            [45, 61],
            np.random.default_rng(4),
        )
        self.assertAlmostEqual(
            r["p"], ttest_ind_from_stats(62, 8, 45, 60, 9, 61).pvalue, 5
        )
        self.assertAlmostEqual(r["p_F"], 2 * f.cdf((8 / 9) ** 2, 44, 60), 5)

    def test_categories(self):
        for n in ([5, 7], [6, 6]):
            scores = [
                abs(sum(i < n[0] for i in subset) * sum(n) - 4 * n[0])
                for subset in combinations(range(sum(n)), 4)
            ]
            for x in range(5):
                obs = abs(sum(n) * x - 4 * n[0])
                self.assertAlmostEqual(
                    sc.binary([x, 4 - x], n, None),
                    sum((v > obs) + 0.5 * (v == obs) for v in scores) / len(scores),
                )
        self.assertGreater(
            sc.binary([4, 4, 4], [10] * 3, np.random.default_rng(0)), 0.9
        )
        t = table(
            [[f"Marker {i}", f"{i} ({i}.0%)", f"{i} ({i}.0%)"] for i in range(20, 32)],
            100,
        )
        self.assertTrue(sc.baseline(t)["CS1"]["flag"])
        self.assertTrue(sc.duplicates(t))

    def test_guards(self):
        for s in (
            "stratified randomization on age",
            "minimisation",
            "age-matched treatment",
            "randomization stratified by BMI",
        ):
            excluded, guards = sc.design(
                "Randomized trial", "Patients randomly assigned to two arms.", s
            )
            self.assertTrue(guards)
            self.assertEqual(
                sc.screen(
                    {"excluded": excluded, "guards": guards, "tables": [positive("sd")]}
                ),
                [],
            )
        for s in (
            "single-arm",
            "case-control",
            "propensity-score matched",
            "crossover",
            "observational",
            "cluster randomized",
            "nonrandomized",
        ):
            self.assertTrue(
                sc.design(
                    s + " study", "Patients randomly assigned to two groups.", ""
                )[0]
            )
        self.assertFalse(
            any(
                sc.design(
                    "Parallel trial", "Patients randomly assigned to two groups.", ""
                )
            )
        )

    def test_checks(self):
        r = sc.baseline(
            table(
                [
                    ["Age", "1 ± 55", "2 ± 1"],
                    ["Malaria", "99 (50%)", "5 (2%)"],
                    ["Length", "1 ± -3", "1 ± 2"],
                ]
            )
        )
        self.assertEqual(len(r["checks"]), 3)

    def test_blocks(self):
        row = [f"{i}.12 ± 2.77" for i in range(1, 5)]
        t = table([[str(i), v, v] for i, v in enumerate(row)])
        self.assertTrue(sc.duplicates(t))
        t["rows"] = [["var", "a", "b", "c", "d"], ["first", *row], ["second", *row]]
        self.assertTrue(sc.duplicates(t))
        t["rows"][2][2] = "0.00 ± 0.00"
        self.assertFalse(sc.duplicates(t))
        for values in (
            ["0 (0.0%)", "60 (100.0%)"] * 4,
            ["6 (10.0%)", "54 (90.0%)", "15 (25.0%)", "45 (75.0%)"],
        ):
            self.assertFalse(
                sc.duplicates(table([[str(i), v, v] for i, v in enumerate(values)]))
            )
        for group in [
            "BMI weight height BSA",
            "SBP DBP PP MAP",
            "TC LDL non-HDL HDL",
            "Hb Hct RBC",
            "Cr eGFR",
            "AST ALT",
            "bilirubin DBil",
            "HbA1c glucose",
        ]:
            self.assertEqual(len({sc.cluster(v) for v in group.split()}), 1)

    def test_partition_and_header_guards(self):
        t = table(
            [
                ["Race n (%)", "12 (20.0%)", "12 (20.0%)", "1"],
                ["Other", "18 (30.0%)", "18 (30.0%)", ""],
                ["Third", "30 (50.0%)", "30 (50.0%)", ""],
            ]
        )
        t["rows"][0].append("P")
        self.assertEqual(len(sc.baseline(t)["rows"]), 1)
        t = positive("similar")
        t["rows"][0].extend(["p", "Diagnosis (n=10)", "Other (n=110)"])
        self.assertIsNone(sc.baseline(t))
        self.assertTrue(
            sc.design(
                "Randomized trial",
                "Patients randomly assigned to two arms.",
                "Block randomization with 8 strata",
            )[1]
        )
        self.assertIsNone(sc.classify([sc.pair("1.2 (0.1)")], "Mean SEM"))
        self.assertIsNone(sc.classify([sc.pair("24.2 (8)")], "% (n) or mean (SD)"))

    def test_multigroup(self):
        t = positive("similar")
        t["rows"][0].append("C (n=60)")
        for r in t["rows"][1:]:
            r.append(r[1])
        result = sc.baseline(t)
        self.assertTrue(result["CS1"]["flag"])
        self.assertNotIn("CS2", result)
        self.assertNotIn("CS1", sc.baseline(table(t["rows"][1:6])))


@pytest.mark.parametrize("start", range(0, 200, 25))
def test_null_200(start):
    flagged = []
    for seed in range(start, start + 25):
        t = genuine(seed)
        r = sc.baseline(t)
        assert r["CS2"]["k"] == 9
        assert r["CS1"]["k"] >= 10
        if r["CS1"]["flag"] or r["CS2"]["flag"] or sc.duplicates(t):
            flagged.append(seed)
    assert flagged == []


if __name__ == "__main__":
    unittest.main()
