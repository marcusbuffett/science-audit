"""Run with .venv/bin/python -m unittest discover -s tests -p test_meta_arm_dispersion_scanner.py"""

import math
import unittest

import pandas as pd
from tools.scanners import meta_arm_dispersion_scanner as m

COLS = m.Columns(
    study="study",
    arm="arm",
    scale="scale",
    n="pre_n",
    mean="pre_mean",
    sd="pre_sd",
    post_mean="mean",
    post_sd="sd",
    effect="smd",
    effect_n="n",
    change="mean_diff",
)
FIELDS = ["study", "arm", "scale", "pre_n", "n", "pre_mean", "pre_sd", "mean", "sd", "mean_diff", "smd"]

# Rows copied from the authors' OSF file for Noetel et al., BMJ 2024;384:e075847 (osf.io/nzw6u).
NOETEL = [
    ("Abedi 2015", "Walking / Jogging", "BDI", 48, 48, 21.9, 5.79, 13.7, 5.0, -8.2, -1.393),
    ("Bhandari 2022", "Waitlist", "BDI", 21, 21, 21.47, 8.8, 24.79, 8.2, 3.32, 0.3622),
    ("Blumenthal 1999", "Exercise + SSRI", "BDI", 55, 44, 22.87, 9.4186, 11.01, 5.6383, -11.86, -1.2366),
    ("Callaghan 2011", "Walking / Jogging", "BDI", 19, 19, 26.5, 10.7, 18.1, 13.0, -8.4, -0.7499),
    ("Chalder 2012", "PA counselling", "BDI", 182, 115, 31.21, 9.0, 14.29, 11.34, -16.92, -1.8675),
    ("Cody 2023", "Educational", "BDI", 107, 83, 20.77, 9.21, 14.61, 10.39, -6.16, -0.6626),
    ("Cohen-Kahn 1995", "Strength", "BDI", 16, 16, 14.19, 12.89, 14.06, 13.76, -0.13, -0.0095),
    ("Irandoust 2019", "Walking / Jogging", "BDI", 34, 34, 17.86, 1.9825, 12.0, 2.5656, -5.86, -2.886),
    ("Sims 2005", "Strength", "CES-D", 23, 23, 15.43, 7.49, 13.78, 8.02, -1.65, -0.2123),
    ("Sims 2005", "Usual care", "CES-D", 22, 21, 23.27, 8.86, 20.62, 11.79, -2.65, -0.2871),
    ("Sims 2009", "Strength", "CES-D", 23, 23, 15.43, 7.49, 13.78, 8.02, -1.65, -0.2123),
    ("Sims 2009", "Usual care", "CES-D", 22, 21, 23.27, 8.86, 20.62, 11.79, -2.65, -0.2871),
    ("Wadden 2014", "Educational", "BDI", 452, 369, 13.22, 0.41, 9.12, 1.27, -4.1, -9.9796),
    ("Wadden 2014", "Mixed aerobic exercises", "BDI", 480, 392, 14.04, 0.42, 9.32, 1.24, -4.72, -11.2165),
    ("Singh 1996", "Strength", "BDI", 17, 17, 21.3, 1.8, 9.8, 2.4, -11.5, -6.064),
    ("Singh 1997", "Strength", "BDI", 17, 17, 21.3, 1.8, 9.8, 2.4, -11.5, -6.064),
    ("Joyce 2021", "Yoga", "PHQ-8", 127, 127, 7.7, 6.0, None, None, -5.05, -4.7187),
]


def frame(rows):
    return pd.DataFrame(rows, columns=FIELDS)


def clean(seed_rows=6, scale="BDI"):
    rows = []
    for k in range(seed_rows):
        n, pre, sd = 30 + 5 * k, 22.0 + k, 7.0 + 0.4 * k
        post = pre - 6
        rows.append(
            (f"Study {k}", "Exercise", scale, n, n, pre, sd, post, sd, post - pre, (post - pre) / sd * m.hedges_j(n))
        )
    return rows


class DispersionTest(unittest.TestCase):
    def test_clean_rows_are_not_flagged(self):
        self.assertEqual(m.scan(frame(clean()), COLS), [])

    def test_standard_error_typed_as_sd(self):
        n, sd = 40, 8.0
        row = ("SE study", "Exercise", "BDI", n, n, 22.0, sd / math.sqrt(n), 16.0, 1.3, -6.0, None)
        flags = m.dispersion_flags(frame(clean() + [row]), COLS)
        self.assertEqual([f["study"] for f in flags], ["SE study"])
        self.assertAlmostEqual(flags[0]["implied_sd_if_se"], sd, places=2)

    def test_ci_half_width_typed_as_sd(self):
        n, sd = 400, 8.0
        row = ("CI study", "Exercise", "BDI", n, n, 14.0, 1.96 * sd / math.sqrt(n), 10.0, 0.9, -4.0, None)
        flags = m.dispersion_flags(frame(clean() + [row]), COLS)
        self.assertEqual([f["study"] for f in flags], ["CI study"])
        self.assertAlmostEqual(flags[0]["implied_sd_if_ci95"], sd, places=2)
        self.assertLess(flags[0]["ratio_over_sqrt_n"], 0.72)

    def test_sparse_scale_uses_coefficient_of_variation(self):
        rows = [
            ("Sparse", "Yoga", "QIDS-C", 45, 45, 12.8, 0.67, 9.8, 2.68, -3.0, None),
            ("Sparse wide", "Yoga", "QIDS-C", 45, 45, 12.8, 2.9, 9.8, 3.0, -3.0, None),
        ]
        flags = m.dispersion_flags(frame(clean() + rows), COLS)
        self.assertEqual([(f["study"], f["basis"]) for f in flags], [("Sparse", "coefficient_of_variation")])


class DuplicateAndFormulaTest(unittest.TestCase):
    def test_same_numbers_under_two_labels(self):
        row = clean(1)[0]
        flags = m.duplicate_flags(frame([row, ("Study 0 abstract",) + row[1:]]), COLS)
        self.assertEqual(flags[0]["studies"], ["Study 0", "Study 0 abstract"])

    def test_effect_divided_by_standard_error(self):
        se = (7.14 - 2.97) / 3.92  # Joyce 2021 Table 2, 95% CI of the 52-week change
        stored = -5.05 / se * m.hedges_j(127)
        df = frame([("Joyce", "Yoga", "PHQ-8", 127, 127, 7.7, 6.0, None, None, -5.05, float(stored))])
        flag = m.formula_flags(df, COLS)[0]
        self.assertAlmostEqual(flag["implied_divisor"], se, places=3)
        self.assertAlmostEqual(flag["expected"], -0.8367, places=3)


class NoetelExcerptTest(unittest.TestCase):
    def test_known_errors_are_flagged(self):
        flags = m.scan(frame(NOETEL), COLS)
        dispersion = {f["study"] for f in flags if f["kind"] == "dispersion"}
        # Irandoust 2019 is a documented benign hit: BDI-II inclusion window 14-19 and SDs reported as SD.
        self.assertEqual(dispersion, {"Wadden 2014", "Singh 1996", "Singh 1997", "Irandoust 2019"})
        duplicates = [f["studies"] for f in flags if f["kind"] == "duplicate"]
        self.assertIn(["Sims 2005", "Sims 2009"], duplicates)
        self.assertIn(["Singh 1996", "Singh 1997"], duplicates)
        formula = {f["study"]: f for f in flags if f["kind"] == "formula"}
        self.assertEqual(set(formula), {"Joyce 2021"})
        self.assertAlmostEqual(formula["Joyce 2021"]["implied_divisor"], 1.0638, places=3)

    def test_wadden_bars_match_a_95_percent_interval(self):
        flags = [f for f in m.dispersion_flags(frame(NOETEL), COLS) if f["study"] == "Wadden 2014"]
        # Look AHEAD Table 1 reports a baseline BDI SD of 4.7 to 5.2. The CI reading gives 4.45 and 4.69.
        self.assertTrue(all(4.4 < f["implied_sd_if_ci95"] < 4.8 for f in flags))


if __name__ == "__main__":
    unittest.main()
