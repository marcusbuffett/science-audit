"""Tests for impact-first OA refill ordering and NIH iCite citation backfill prioritization."""

from __future__ import annotations

from scripts.backfill_pending_citations import TIER_BANDS, clean_pmid, compute_priority
from scripts.ensure_spot_scanners import REFILL_ORDER
from scripts.ingest_full_oa_journals import TIERS


def test_refill_order_is_impact_first() -> None:
    # Higher-impact publishers (Wiley/Elsevier/OUP, BMC, remaining OA) come before Frontiers/MDPI/Hindawi.
    assert REFILL_ORDER.index("wiley_elsevier_oup_oa") < REFILL_ORDER.index("frontiers_all")
    assert REFILL_ORDER.index("bmc_all") < REFILL_ORDER.index("mdpi_all")
    assert REFILL_ORDER.index("remaining_pmc_oa") < REFILL_ORDER.index("hindawi_dove_spandidos")

    # Tier base priorities strictly follow REFILL_ORDER.
    bases = [TIERS[name][1] for name in REFILL_ORDER]
    assert bases == sorted(bases, reverse=True)
    assert len(set(bases)) == len(bases)


def test_tier_bands_match_ingest_tiers_and_do_not_overlap() -> None:
    for tier_name, (_, base, span, _) in TIERS.items():
        assert TIER_BANDS[tier_name] == (base, span)

    # Active pipeline tiers (excluding legacy megajournals_oa) must have non-overlapping bands.
    active = [name for name in TIERS if name != "megajournals_oa"]
    intervals = sorted((TIER_BANDS[n][0], TIER_BANDS[n][0] + TIER_BANDS[n][1], n) for n in active)
    for (lo1, hi1, n1), (lo2, hi2, n2) in zip(intervals, intervals[1:]):
        assert hi1 <= lo2, f"Tier bands overlap: {n1}=[{lo1},{hi1}] vs {n2}=[{lo2},{hi2}]"


def test_compute_priority_orders_highest_citations_first_within_tier() -> None:
    p_zero_2026 = compute_priority(cohort="sci_rep", existing_priority=71.87, citations=0, rcr=0.0, year=2026)
    p_one_2018 = compute_priority(cohort="sci_rep", existing_priority=69.0, citations=1, rcr=0.3, year=2018)
    p_fifty = compute_priority(cohort="sci_rep", existing_priority=69.0, citations=50, rcr=2.0, year=2019)
    p_five_hundred = compute_priority(cohort="sci_rep", existing_priority=67.0, citations=500, rcr=10.0, year=2016)
    p_two_thousand = compute_priority(cohort="sci_rep", existing_priority=66.5, citations=2000, rcr=25.0, year=2015)

    assert 64.0 <= p_zero_2026 < p_one_2018 < p_fifty < p_five_hundred < p_two_thousand <= 72.0


def test_compute_priority_preserves_manual_boosts_and_unknown_cohorts() -> None:
    assert compute_priority(cohort="flagship_oa", existing_priority=9999.0, citations=5, rcr=1.0, year=2024) == 9999.0
    assert compute_priority(cohort="nihms_broad", existing_priority=780.5, citations=10, rcr=1.0, year=2022) == 780.5
    assert compute_priority(cohort="diagnostic", existing_priority=70.46, citations=13, rcr=1.0, year=2020) == 70.46


def test_clean_pmid() -> None:
    assert clean_pmid("12345678") == "12345678"
    assert clean_pmid("  PMID: 9876543  ") == "9876543"
    assert clean_pmid("") is None
    assert clean_pmid(None) is None
    assert clean_pmid("not-a-pmid") is None
