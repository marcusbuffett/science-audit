#!/usr/bin/env python3
"""Industrial, gate-enforcing DB pull/write CLI for Audit Science workers.

Used by autonomous Stage-1 (auditor) and Stage-2 (cross-model verifier) workers so
they never hand-write SQL, never collide on claims, never violate AGENTS.md copy
or explainer_spec gates, and never self-confirm within the same model family.

Subcommands:
  claim-s1        Atomically claim 1..N high-EV scanner_hits (SKIP LOCKED, lease reaper)
  dismiss-s1      Mark a claimed scanner_hit dismissed with structured reason & note
  promote-s1      Validate all gates (copy lint, Python+Bun explainer_spec, sha256,
                  PubPeer/notice fields, dedup) and stage a Stage-1 finding atomically
  claim-s2        Atomically claim 1 under_review finding from a DIFFERENT model family
  commit-s2       Enforce cross-model separation, re-validate updated specs/copy/hash,
                  and commit Stage-2 verdict (confirmed|dismissed) atomically
  status          Print live queue, lease, throughput, and cross-model inventory
  archive-zero-tp Dismiss backlog hits belonging to empirically 0.0% TP rules
  retire-rule     Dry-run or apply retirement dismissal for a single rule's new hits
  rule-repair-queue Show quarantined rules paired with rule-repair ticket state
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from functools import cache
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from scripts import explainer_spec_builder
from scripts.audit_db import connect, require_env
from scripts.explainer_spec_builder import validate_explainer_spec
from scripts.image_compare_align import validate_image_compare_align

# ---------------------------------------------------------------------------
# Policy constants
# ---------------------------------------------------------------------------

CIRCUIT_BREAKER_EXEMPT_RULES: tuple[str, ...] = ()
# Rules whose noisy FP bugs were recently fixed: evaluate auto-quarantine only on hits created after the fix.
CIRCUIT_BREAKER_RESET_AFTER: dict[str, str] = {
    "batch_v17/code_leakage_or_bug": "2026-12-27T23:45:00Z",
    "batch_v18/social_science_replication_forensics": "2026-12-27T23:45:00Z",
    "batch_v3/sift_overlap": "2026-12-30T15:36:00Z",
    "batch_v7/fraction_pct_mismatch": "2026-12-30T15:36:00Z",
    "batch_v3/duplicate_column": "2026-12-30T15:36:00Z",
    "batch_v12/mirror_affine_overlap": "2026-12-30T15:36:00Z",
    "batch_v13/blot_rank_ecc_reuse": "2026-12-30T15:36:00Z",
    "batch_v21/partial_edit_and_liquify_tampering": "2026-12-30T15:36:00Z",
    # Repaired rules with clean / bounded queues reset for fresh evaluation:
    "batch_v9/cross_sheet_fractional_tail": "2027-01-01T14:20:00Z",
    "batch_v6/partial_column_scale": "2027-01-01T14:20:00Z",
    "batch_v6/partial_column_affine": "2027-01-01T14:20:00Z",
    "batch_v6/partial_column_shift": "2027-01-01T14:20:00Z",
    "batch_v7/workbook_formula_override": "2027-01-01T14:20:00Z",
    "batch_v21/stain_lut_invariant_reuse": "2027-01-01T14:20:00Z",
    "batch_v21/small_patch_cross_panel_clone": "2027-01-01T14:20:00Z",
    "batch_v16/km_impossible_step_lattice": "2027-01-01T14:20:00Z",
    "batch_v11/rct_bolland_categorical_and_variance_balance": "2027-01-01T14:20:00Z",
    "batch_v17/cross_paper_image_reuse": "2027-01-01T14:20:00Z",
    "batch_v16/cross_paper_column_affine": "2027-01-01T14:20:00Z",
    # Newly ported native Blood detectors reset for fresh evaluation:
    "batch_v10/any_position_midpoint_and_sd_mean": "2027-01-01T14:55:00Z",
    "batch_v15/row_window_duplicate": "2027-01-01T14:55:00Z",
    "batch_v11/cross_modal_km_closure": "2027-01-01T14:55:00Z",
    "batch_v10/rank1_synthetic_replicates": "2027-01-01T14:55:00Z",
}

ZERO_TP_RULES: tuple[str, ...] = (
    "batch_v10/symmetric_triplicate_progression",
    "batch_v14/pdf_whitebox_occluded_text",
    "batch_v11/cross_modal_consort_table_closure",
    "batch_v14/pdf_clipped_xobject_overhang",
    "batch_v10/prism_duplicate_fit_stats",
    "batch_v9/offset_modes",
    "batch_v14/pdf_incremental_save_revision",
    "batch_v9/keyed_offset_pool",
    "batch_v10/formula_breakpoint_splice",
    "batch_v9/keyboard_step_runs",
    "batch_v14/omics_cloned_expression_samples",
    "batch_v9/arithmetic_grid",
    "batch_v16/qpcr_ddct_algebra_and_jensen_violation",
    "batch_v16/pharma_hill_ic50_and_synergy_violation",
    "batch_v16/genetics_hwe_and_pk_nca_table_closure",
    "batch_v16/xps_spin_orbit_splitting_and_xrd_bragg_physics",
    "batch_v16/electrochem_faradaic_thermodynamic_and_bet_physics",
    "batch_v18/vector_pdf_occluded_na_polygon_overlay",
    "batch_v18/bh_rank_inversion",
)

RETIRED_RULES: tuple[str, ...] = (
    "batch_v1/trace_clone",
    "batch_v3/panel_reuse",
    "batch_v15/row_stratified_keyboard_mashing",
    "batch_v15/piecewise_linear_spectral_patch",
    "batch_v14/xlsx_very_hidden_sheet",
    "batch_v16/cross_paper_workbook_genealogy",
    "batch_v16/supp_pdf_phash_overlap",
    "batch_v16/cross_paper_tail_dx_reuse",
    "batch_v16/cross_paper_curve_reuse",
    "batch_v16/km_vector_step_quantization_and_risk_lattice",
    "batch_v18/complementary_proportion_sd_consistency",
    "batch_v15/grim_lattice_fracture",
    "batch_v11/vector_dot_phantom_pvalue",
    "batch_v12/scale_bar_conflict",
    "batch_v21/blurred_or_noisy_reuse",
    "batch_v3/identical_difference_vectors",
    "batch_v3/precision_cliff_splice",
    "batch_v3/duplicate_replicate_block",
    "batch_v10/keyboard_decimal_tail_run",
    "batch_v10/partial_column_duplicate",
    "batch_v9/zero_clipped_offset",
    "batch_v15/cross_sheet_affine_spectral_clone_graph",
    "batch_v15/lag_shifted_scaled_cycle_clone",
    "batch_v3/multiplicative_offset",
    "batch_v3/additive_offset",
    "batch_v10/replicate_block_embedded_mean",
    "batch_v9/shared_formula_offset",
    "batch_v15/cross_column_tail_family",
    "batch_v10/piecewise_scaled_curve",
)

EXCLUDED_STATIC_RULES: tuple[str, ...] = tuple(dict.fromkeys((*ZERO_TP_RULES, *RETIRED_RULES)))

CROSS_PAPER_RULES: tuple[str, ...] = (
    "batch_v17/cross_paper_image_reuse",
    "batch_v16/cross_paper_column_affine",
    "batch_v16/cross_paper_curve_reuse",
    "batch_v16/cross_paper_tail_dx_reuse",
    "batch_v16/cross_paper_workbook_genealogy",
)

HIGH_PRECISION_OPEN_DATA_RULES: tuple[str, ...] = (
    "batch_v6/seeded_stream_affine",
    "batch_v16/prng_deep_stream",
    "batch_v8/volatile_rand_formula",
    "batch_v10/fractional_tail_null_scored",
    "batch_v15/digit_edit_replicate_clone",
    "batch_v14/misidentified_cell_line_claim",
    "batch_v3/wrong_gene_primers",
    "batch_v14/mouse_wrong_gene_primer_or_shrna",
    "batch_v5/duplicate_reagent_sequence",
    "batch_v3/identical_fwd_rev_primer",
    "batch_v15/sibling_escalation",
    "batch_v5/affine_replicate_formula",
    "batch_v3/raw_replicate_formula",
    "batch_v7/cross_sheet_column_scale",
    "batch_v18/complementary_proportion_sd_consistency",
    "batch_v10/within_column_shifted_tails",
    "batch_v10/any_position_midpoint_and_sd_mean",
    "batch_v3/exact_midpoint",
    "batch_v3/trace_clone",
    "batch_v3/identical_difference_vectors",
    "batch_v3/precision_cliff_splice",
    "batch_v3/duplicate_replicate_block",
    "batch_v3/fractional_tail_clone",
    "batch_v3/multiset_permutation_clone",
    "batch_v3/microdata_duplicate_rows",
    "batch_v9/replicate_equals_mean",
    "batch_v4/regression_exp_beta",
    "batch_v4/regression_ratio_ci",
    "batch_v5/repeated_stat_collision",
    "batch_v3/prevalence",
    "batch_v16/km_vector_step_quantization_and_risk_lattice",
    "batch_v16/km_impossible_step_lattice",
    "batch_v11/cross_modal_km_closure",
    "batch_v14/ipd_verbatim_patient_clones",
    "batch_v14/xlsx_hidden_row_pvalue_flip",
    "batch_v14/omics_sex_gene_contradiction",
)

LOW_IMPACT_REPORTING_RULES: tuple[str, ...] = (
    "batch_v7/fraction_pct_mismatch",
    "batch_v4/statcheck_p",
    "batch_v7/arm_sum_mismatch",
    "batch_v7/pooled_outside_subgroups",
    "batch_v3/effect_outside_ci",
    "batch_v4/f1_exceeds_harmonic_bound",
    "batch_v3/accuracy_outside_sens_spec",
    "batch_v7/youden_mismatch",
)

SOFT_QUARANTINE_MIN_CONFIRMED = 10
VALID_S1_LANES: tuple[str, ...] = ("all", "high_impact", "open_data_precision")

IMAGE_PRIORITY_RULES: tuple[str, ...] = (
    "batch_v21/asift_stretched_reuse",
    "batch_v21/blurred_or_noisy_reuse",
    "batch_v21/perspective_and_specimen_rephoto",
    "batch_v21/stain_lut_invariant_reuse",
    "batch_v21/partial_edit_and_liquify_tampering",
    "batch_v21/single_band_blot_reuse",
    "batch_v21/small_patch_cross_panel_clone",
    "batch_v12/dapi_channel_mismatch",
    "batch_v12/mirror_affine_overlap",
    "batch_v12/scale_bar_conflict",
    "batch_v12/sift_overlap",
    "batch_v13/intra_panel_clone_stamp",
    "batch_v13/blot_rank_ecc_reuse",
    "batch_v17/cross_paper_image_reuse",
)

# High-EV rules prioritized first by claim-s1.
GOLD_RULES: tuple[str, ...] = (
    *IMAGE_PRIORITY_RULES,
    *CROSS_PAPER_RULES[1:],
    "batch_v20/cross_sheet_repeated_timepoint_consistency",
    "batch_v20/hematology_subset_conservation",
    "batch_v20/sd_from_mean_only_and_proportional_clusters",
    "batch_v20/longitudinal_fixed_shift_rows",
    "batch_v20/paired_signed_rank_dual_floor",
    "batch_v20/cochran_q_as_i_squared_percent",
    "batch_v20/bh_label_bonferroni_fingerprint",
    "batch_v20/adjusted_column_raw_test_fingerprint",
    "batch_v20/gsea_hit_strip_concordance",
    "batch_v20/geo_distinct_donor_matrix_barcode_identity",
    "batch_v20/geo_fpkm_cyclic_factor_recycling",
    "batch_v19/lagged_piecewise_gain_cycling_noise",
    "batch_v19/heatmap_single_sample_zscore_recovery",
    "batch_v19/multi_endpoint_ordered_fraction_fingerprint",
    "batch_v19/interior_cohort_and_dose_mosaic_reuse",
    "batch_v18/social_science_replication_forensics",
    "batch_v18/f1_single_component_ceiling",
    "batch_v18/complementary_proportion_sd_consistency",
    "batch_v18/growth_rate_doubling_time_closure",
    "batch_v18/monotonic_axis_tail_splice",
    "batch_v18/piecewise_xrd_intensity_ratio_runs",
    "batch_v16/prng_deep_stream",
    "batch_v16/noisy_rescaled_copy",
    "batch_v16/supp_pdf_sift_overlap",
    "batch_v17/code_leakage_or_bug",
    "batch_v17/geo_sra_genomics_anomaly",
    "batch_v17/ctgov_primary_outcome_switch",
    "batch_v17/km_reconstructed_hr_mismatch",
    "batch_v17/fcs_raw_forensics",
    "batch_v17/pdb_crystallography_anomaly",
    "batch_v16/km_vector_step_quantization_and_risk_lattice",
    "batch_v16/spec_bezier_handdrawn_spectrum",
    "batch_v16/ctgov_false_prospective_registration",
    "batch_v16/ctgov_posted_result_flip",
    "batch_v11/rct_bolland_categorical_and_variance_balance",
    "batch_v11/fig_vs_sd_phantom_significance",
    "batch_v11/fig_vs_sd_sd_sem_or_bar_mismatch",
    "batch_v11/vector_dot_phantom_pvalue",
    "batch_v14/preprint_authorship_swap",
    "batch_v14/preprint_silent_n_or_p_flip",
    "batch_v14/ipd_verbatim_patient_clones",
    "batch_v14/xlsx_hidden_row_pvalue_flip",
    "batch_v14/omics_sex_gene_contradiction",
    "batch_v14/llm_prompt_leakage",
    "batch_v14/ethics_timeline_impossibility",
    "batch_v15/sibling_escalation",
    "batch_v15/lag_shifted_scaled_cycle_clone",
    "batch_v15/digit_edit_replicate_clone",
    "batch_v15/blank_referencing_formula_replicate",
    "batch_v15/small_block_cross_sheet_label_conflict",
    "batch_v15/y_clone_x_rescaled_parametric_curve",
    "batch_v15/piecewise_linear_spectral_patch",
    "batch_v15/row_window_duplicate",
    "batch_v15/cross_column_tail_family",
    "batch_v15/cross_sheet_affine_spectral_clone_graph",
    "batch_v15/grim_lattice_fracture",
    "batch_v14/mouse_wrong_gene_primer_or_shrna",
    "batch_v14/misidentified_cell_line_claim",
    "batch_v10/partial_column_duplicate",
    "batch_v10/replicate_block_embedded_mean",
    "batch_v9/cross_sheet_x_joined_offset",
    "batch_v9/fractional_carryover",
    "batch_v10/fractional_tail_null_scored",
    "batch_v10/cross_panel_sd_scaling",
    "batch_v10/opposing_group_offset_formula",
    "batch_v10/digit_alphabet_precision_anomaly",
    "batch_v8/volatile_rand_formula",
    "batch_v6/seeded_stream_affine",
    "batch_v3/wrong_gene_primers",
    "batch_v3/wrong_gene_knockdown",
    "batch_v5/duplicate_reagent_sequence",
    "batch_v3/pdf_duplicate_xobject_image",
    "batch_v3/pdf_duplicate_trace",
    "batch_v16/km_impossible_step_lattice",
    "batch_v7/cross_sheet_column_scale",
    "batch_v3/raw_replicate_formula",
    "batch_v3/exact_midpoint",
    "batch_v5/affine_replicate_formula",
)

MID_RULES: tuple[str, ...] = (
    "batch_v10/any_position_midpoint_and_sd_mean",
    "batch_v10/paired_curve_xshift_or_isotherm_grid",
    "batch_v10/piecewise_scaled_curve",
    "batch_v10/block_reorder_or_lag_shift",
    "batch_v10/within_column_shifted_tails",
    "batch_v9/cross_sheet_fractional_tail",
    "batch_v9/zero_clipped_offset",
    "batch_v9/shared_formula_offset",
    "batch_v9/replicate_equals_mean",
    "batch_v10/rank1_synthetic_replicates",
    "batch_v10/keyboard_decimal_tail_run",
    "batch_v11/cross_modal_km_closure",
    "batch_v8/offset_clone_splice",
    "batch_v3/sift_overlap",
    "batch_v3/panel_reuse",
    "batch_v3/fluorescence",
    "batch_v3/pdf_duplicate_dot_cloud",
    "batch_v3/identical_difference_vectors",
    "batch_v3/precision_cliff_splice",
    "batch_v3/duplicate_replicate_block",
    "batch_v3/fractional_tail_clone",
    "batch_v3/multiset_permutation_clone",
    "batch_v3/microdata_duplicate_rows",
    "batch_v3/identical_fwd_rev_primer",
    "batch_v3/duplicate_column",
    "batch_v3/trace_clone",
    "batch_v3/multiplicative_offset",
    "batch_v7/youden_mismatch",
    "batch_v5/repeated_stat_collision",
    "batch_v3/prevalence",
    "batch_v4/regression_exp_beta",
    "batch_v7/arm_sum_mismatch",
    "batch_v7/fraction_pct_mismatch",
    "batch_v4/f1_exceeds_harmonic_bound",
    "batch_v3/effect_outside_ci",
    "batch_v4/regression_ratio_ci",
    "batch_v3/accuracy_outside_sens_spec",
    "batch_v4/statcheck_p",
    "batch_v7/pooled_outside_subgroups",
)

OFFSET_CLONE_RULE = "batch_v8/offset_clone_splice"

ALL_ACTIVE_RULES: tuple[str, ...] = tuple(
    r
    for r in dict.fromkeys(
        (*GOLD_RULES, *MID_RULES, *CROSS_PAPER_RULES, *HIGH_PRECISION_OPEN_DATA_RULES)
    )
    if r not in EXCLUDED_STATIC_RULES
)

LOW_YIELD_RULES: tuple[str, ...] = (
    "batch_v10/rank1_synthetic_replicates",
    "batch_v15/grim_lattice_fracture",
    "batch_v15/piecewise_linear_spectral_patch",
    "batch_v10/keyboard_decimal_tail_run",
    "batch_v9/zero_clipped_offset",
)

PRESTIGIOUS_JOURNALS: tuple[str, ...] = (
    "Nature",
    "Nature Medicine",
    "Nature Biotechnology",
    "Nature Genetics",
    "Nature Neuroscience",
    "Nature Immunology",
    "Nature Cell Biology",
    "Nature Chemical Biology",
    "Nature Methods",
    "Nature Metabolism",
    "Nature Cancer",
    "Nature Aging",
    "Nature Microbiology",
    "Nature Biomedical Engineering",
    "Nature Chemistry",
    "Nature Materials",
    "Nature Nanotechnology",
    "Nature Synthesis",
    "Nature Cardiovascular Research",
    "Nature Structural & Molecular Biology",
    "Nature Communications",
    "Nature Plants",
    "Nature Catalysis",
    "Nature Water",
    "Nature Energy",
    "Nature Electronics",
    "Nature Physics",
    "Nature Ecology & Evolution",
    "Nature Sustainability",
    "Nature Machine Intelligence",
    "Nature Computational Science",
    "Nat Med",
    "Nat Biotechnol",
    "Nat Genet",
    "Nat Neurosci",
    "Nat Immunol",
    "Nat Cell Biol",
    "Nat Chem Biol",
    "Nat Methods",
    "Nat Metab",
    "Nat Cancer",
    "Nat Aging",
    "Nat Microbiol",
    "Nat Biomed Eng",
    "Nat Chem",
    "Nat Mater",
    "Nat Nanotechnol",
    "Nat Synth",
    "Nat Cardiovasc Res",
    "Nat Struct Mol Biol",
    "Nat Commun",
    "Nat Plants",
    "Nat Catal",
    "Nat Water",
    "Nat Energy",
    "Nat Electron",
    "Nat Phys",
    "Nat Ecol Evol",
    "Nat Sustain",
    "Nat Mach Intell",
    "Nat Comput Sci",
    "Commun Biol",
    "Cell",
    "Cell Reports",
    "Cell Rep",
    "Cell Metabolism",
    "Cell Metab",
    "Cell Stem Cell",
    "Cell Death & Disease",
    "Cell Death Dis",
    "Cancer Cell",
    "Immunity",
    "Neuron",
    "Science",
    "Science Translational Medicine",
    "Sci Transl Med",
    "Science Immunology",
    "Sci Immunol",
    "Science Advances",
    "Sci Adv",
    "New England Journal of Medicine",
    "The New England Journal of Medicine",
    "N Engl J Med",
    "NEJM",
    "The Lancet",
    "Lancet",
    "The Lancet Oncology",
    "Lancet Oncol",
    "The Lancet Neurology",
    "Lancet Neurol",
    "The Lancet Infectious Diseases",
    "Lancet Infect Dis",
    "JAMA",
    "eLife",
    "PLOS Biology",
    "PLoS Biol",
    "EMBO J",
    "EMBO Mol Med",
    "EMBO Rep",
    "Molecular Cell",
    "Mol Cell",
    "Nucleic Acids Res",
    "Genome Biol",
    "PLoS Genet",
    "PLoS Pathog",
    "Journal of Clinical Investigation",
    "J Clin Invest",
    "PNAS",
    "Proc Natl Acad Sci U S A",
    "Proceedings of the National Academy of Sciences",
    "Proceedings of the National Academy of Sciences of the United States of America",
    "Nature Human Behaviour",
    "Nat Hum Behav",
    "Psychological Science",
    "Psychol Sci",
    "Journal of Personality and Social Psychology",
    "J Pers Soc Psychol",
    "American Economic Review",
    "The Quarterly Journal of Economics",
    "Quarterly Journal of Economics",
    "Journal of Political Economy",
    "Econometrica",
    "Review of Economic Studies",
    "The Review of Economic Studies",
    "American Political Science Review",
    "American Journal of Political Science",
    "Journal of Politics",
    "The Journal of Politics",
    "Management Science",
    "Organization Science",
    "Organizational Behavior and Human Decision Processes",
    "Journal of Experimental Social Psychology",
)


def journal_key(journal: str | None) -> str:
    return (journal or "").lower().replace(".", "").replace(" ", "")


PRESTIGIOUS_KEYS = sorted({journal_key(j) for j in PRESTIGIOUS_JOURNALS})


def prestigious_sql(column: str) -> str:
    return f"translate(lower({column}), '. ', '') = ANY(%s)"


FETCHABLE_SOURCE_SQL = r"""(
    g.pmcid LIKE 'PMC%%'
    OR (g.impact_signals ? 'openalex_pdf_gcs_uri')
    OR (g.impact_signals ? 'staged_gcs_prefix'
        AND COALESCE((g.impact_signals->>'staged_files')::int, 0) > 0)
    OR COALESCE(g.source_urls::text, '') ~* 'zenodo\.org|osf\.io|figshare\.com|github\.com|dryad|storage\.googleapis\.com'
)"""

BREAKING_FLAGSHIP_HIT_SQL = """(
    COALESCE((sh.source_metadata->>'breaking_flagship')::boolean, FALSE)
    OR COALESCE((sh.evidence_json->>'breaking_flagship')::boolean, FALSE)
)"""

BIG_PHARMA_HIT_SQL = "(COALESCE(g.impact_signals ? 'big_pharma', FALSE))"

HIGH_IMPACT_PAPER_SQL = f"""(
    COALESCE(g.citations, p.citations, 0) >= 100
    OR COALESCE(g.predicted_grade = 'S', FALSE)
    OR {BREAKING_FLAGSHIP_HIT_SQL}
    OR COALESCE(g.impact_signals ? 'openalex_pdf_gcs_uri', FALSE)
    OR COALESCE(g.impact_signals ? 'blast_radius', FALSE)
    OR {BIG_PHARMA_HIT_SQL}
)"""

SOFT_QUARANTINE_BYPASS_SQL = f"""(
    COALESCE(g.citations, p.citations, 0) >= 100
    OR {BREAKING_FLAGSHIP_HIT_SQL}
    OR COALESCE(g.impact_signals ? 'openalex_pdf_gcs_uri', FALSE)
    OR COALESCE(g.impact_signals ? 'blast_radius', FALSE)
)"""

EXCLUDED_TABULAR_JOURNAL_SUBSTRINGS: tuple[str, ...] = (
    "Physics",
    "Geoscience",
    "Climate",
    "Astronomy",
    "Earth",
    "Machine Intelligence",
    "Sustainability",
    "Human Behaviour",
    "Cities",
)

VALID_SEVERITIES = {"critical", "high", "medium", "low", "inconsequential"}
VALID_IMPACTS = {
    "changes_or_invalidates_outcome",
    "undermines_key_figure",
    "methodological_concern",
    "minor_reporting_error",
    "unknown",
}
VALID_VENUE_TIERS = {"flagship", "leading_specialty", "standard", "preprint_or_other"}
VALID_ISSUE_TYPES = {
    "unexplained_image_duplication",
    "cross_paper_image_reuse",
    "vector_or_data_duplication",
    "synthetic_or_prng_data",
    "impossible_statistics",
    "miscalculation_or_reporting",
    "wrong_target_reagent",
    "retracted_source_dependency",
    "legacy_cell_line",
    "other",
}
CANONICAL_CATEGORIES = {issue: issue for issue in VALID_ISSUE_TYPES}
CATEGORY_ALIASES = {
    "data_duplication": "vector_or_data_duplication",
    "source_data_duplication": "vector_or_data_duplication",
    "image_duplication": "unexplained_image_duplication",
    "image_reuse": "unexplained_image_duplication",
    "statistical_errors": "miscalculation_or_reporting",
    "statistical_error": "miscalculation_or_reporting",
    "statistical_inconsistency": "miscalculation_or_reporting",
    "arithmetic_inconsistency": "miscalculation_or_reporting",
    "statistics": "miscalculation_or_reporting",
    "miscalculation_or_reporting_error": "miscalculation_or_reporting",
    "reagent_mismatch": "wrong_target_reagent",
    "cell_line_misidentification": "legacy_cell_line",
    "retracted_source": "retracted_source_dependency",
}
VALID_DISCOVERY_OUTCOMES = {"finding_promoted", "suspicious_pattern", "clean", "unfetchable"}
VALID_S2_VERDICTS = {"confirmed", "dismissed"}
PROMOTE_REQUIRED_FIELDS: tuple[str, ...] = (
    "paper_id",
    "title",
    "summary",
    "lay_title",
    "lay_summary",
    "lay_what_happened",
    "lay_why_it_matters",
    "category_canonical",
    "issue_type",
    "initial_severity",
    "conclusion_impact",
    "verification_script",
    "verification_output",
    "rationale",
)
READER_BRIEF_REQUIRED_FIELDS = ("paper_overview", "what_we_found", "scope_verdict", "scope_explanation")


def normalize_category(raw: Any) -> str:
    key = re.sub(r"[\s-]+", "_", raw.strip().lower()) if isinstance(raw, str) else ""
    category = CATEGORY_ALIASES.get(key, key)
    if category not in CANONICAL_CATEGORIES:
        raise ValueError(f"Invalid category_canonical {raw!r}. Choose from {', '.join(sorted(CANONICAL_CATEGORIES))}")
    return category


def normalize_authors(raw: Any) -> str:
    if isinstance(raw, list):
        return json.dumps([str(x).strip() for x in raw if str(x).strip()])
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return "[]"
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return json.dumps([str(x).strip() for x in parsed if str(x).strip()])
            except json.JSONDecodeError:
                pass
        return json.dumps([p.strip() for p in re.split(r"\s*[,;]\s*", s) if p.strip()])
    return "[]"


def normalize_venue_tier(raw: Any, journal: str = "") -> str:
    s = (str(raw or "")).strip().lower()
    if s in VALID_VENUE_TIERS:
        return s
    j = (journal or "").strip()
    if j in ("Nature", "Science", "Cell", "New England Journal of Medicine", "The Lancet", "JAMA"):
        return "flagship"
    if journal_key(j) in PRESTIGIOUS_KEYS:
        return "leading_specialty"
    return "standard"

# AGENTS.md copy lint: never accuse authors of fraud/fabrication/intent; never leak internal scanner jargon.
ACCUSATORY_RE = re.compile(
    r"\b(?:fraud\w*|fabricat\w*|falsif\w*|faked|forged|doctored|deliberately|"
    r"intentionally|dishonest\w*|malicious\w*|misconduct|cheating|deceiv\w*|plagiari\w*)\b",
    re.IGNORECASE,
)
PHI_EXPOSURE_RE = re.compile(
    r"\b(?:unredacted|medical record numbers?|hospital record numbers?|mrns?|dates? of birth|"
    r"patient names?|patients['’]?\s+full\s+names?|hipaa|personally identifiable|"
    r"protected health information|patient identifiers?|"
    r"re-?identif\w*\s+patients?|exposes?\s+(?:patient|participant|full\s+names?))\b",
    re.IGNORECASE,
)
JARGON_RE = re.compile(
    r"\b(?:batch_v\d+|scanner_hits|sibling_escalation|fractional_tail_null_scored|cross_panel_sd_scaling|"
    r"any_position_midpoint_and_sd_mean|replicate_equals_mean|within_column_shifted_tails|"
    r"partial_column_duplicate|replicate_block_embedded_mean|mouse_wrong_gene_primer_or_shrna|"
    r"misidentified_cell_line_claim|rank1_synthetic_replicates|rank1_affine_replicates|"
    r"paired_curve_xshift_or_isotherm_grid|piecewise_scaled_curve|low_rank_replicate_matrix)\b",
    re.IGNORECASE,
)


def model_family(model_name: str | None) -> str:
    s = (model_name or "").strip().lower()
    if any(k in s for k in ("claude", "anthropic", "sonnet", "opus", "haiku", "fable")):
        return "anthropic"
    if any(k in s for k in ("gemini", "google", "antigravity", "neon", "carbon", "helium")):
        return "google"
    if any(k in s for k in ("gpt", "codex", "openai", "astra", "sol", "terra", "luna", "o1", "o3", "o4")):
        return "openai"
    return s or "unknown"


def check_nih_funding(
    pmid: str | None = None,
    doi: str | None = None,
    pmcid: str | None = None,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Query NIH RePORTER API v2 and Europe PMC grantsList to detect NIH funding.

    Returns {"is_nih_funded": bool, "grants": list[str], "sources": list[str], "errors": list[str]}.
    """
    grants: set[str] = set()
    sources: list[str] = []
    errors: list[str] = []

    clean_pmid: int | None = None
    if pmid is not None:
        m = re.search(r"\d+", str(pmid))
        if m:
            clean_pmid = int(m.group(0))

    # 1. Official NIH RePORTER Publications API v2
    if clean_pmid is not None:
        try:
            body = json.dumps({"criteria": {"pmids": [clean_pmid]}, "limit": 50}).encode("utf-8")
            req = urllib.request.Request(
                "https://api.reporter.nih.gov/v2/publications/search",
                data=body,
                headers={"Content-Type": "application/json", "User-Agent": "audit-science/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            found_any = False
            for r in data.get("results") or []:
                proj = (r.get("coreproject") or "").strip()
                if proj:
                    grants.add(proj)
                    found_any = True
            if found_any:
                sources.append("nih_reporter")
        except Exception as exc:
            errors.append(f"nih_reporter:{exc}")

    # 2. Europe PMC core grantsList fallback (covers brand-new papers before weekly ExPORTER sync, or DOI/PMCID-only papers)
    epmc_q = None
    if not grants:
        if clean_pmid is not None:
            epmc_q = f"EXT_ID:{clean_pmid} AND SRC:MED"
        elif pmcid and str(pmcid).upper().startswith("PMC"):
            epmc_q = f"PMCID:{str(pmcid).upper()}"
        elif doi:
            epmc_q = f'DOI:"{doi}"'

    if epmc_q:
        try:
            url = (
                "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
                + urllib.parse.urlencode({"query": epmc_q, "resultType": "core", "format": "json", "pageSize": 1})
            )
            req = urllib.request.Request(url, headers={"User-Agent": "audit-science/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            results = (data.get("resultList") or {}).get("result") or []
            if results:
                gl = ((results[0].get("grantsList") or {}).get("grant")) or []
                found_epmc = False
                for g in gl:
                    agency = (g.get("agency") or "").upper()
                    gid = (g.get("grantId") or "").strip()
                    if any(tok in agency for tok in ("NIH", "NATIONAL INSTITUTE", "NCI ", "NHLBI", "NIDDK", "NIAID", "NINDS", "NIGMS", "NIMH", "NIDA", "NIEHS", "NICHD", "NHGRI", "NCATS", "NEI ", "NIAMS", "NIDCR", "NIAAA", "NIBIB", "NLM ", "HHS")):
                        grants.add(gid or agency)
                        found_epmc = True
                    elif re.match(r"^(?:[RFKUPTDMGSC]\d{2}|Z01|ZIA|HHSN|75N9)\w*", gid, re.IGNORECASE) and ("HHS" in agency or "PH" in agency or "US" in agency or not agency):
                        grants.add(gid)
                        found_epmc = True
                if found_epmc:
                    sources.append("europepmc")
        except Exception as exc:
            errors.append(f"europepmc:{exc}")

    sorted_grants = sorted(grants)
    return {
        "is_nih_funded": bool(sorted_grants),
        "grants": sorted_grants,
        "sources": sources,
        "errors": errors,
    }


def _iter_strings(obj: Any, path: str = ""):
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _iter_strings(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _iter_strings(v, f"{path}[{i}]")


def lint_copy(payload: dict[str, Any]) -> list[str]:
    """Enforce AGENTS.md neutral factual prose and zero internal scanner jargon."""
    errors: list[str] = []
    public_fields = {
        k: payload.get(k)
        for k in (
            "title",
            "summary",
            "lay_title",
            "lay_summary",
            "lay_what_happened",
            "lay_why_it_matters",
        )
        if payload.get(k) is not None
    }
    ev = payload.get("evidence_json") or {}
    if isinstance(ev, dict):
        if "reader_brief" in ev:
            public_fields["reader_brief"] = ev["reader_brief"]
        if "explainer_spec" in ev:
            public_fields["explainer_spec"] = ev["explainer_spec"]

    for path, text in _iter_strings(public_fields):
        m = ACCUSATORY_RE.search(text)
        if m:
            errors.append(f"accusatory term {m.group(0)!r} in {path}")
        j = JARGON_RE.search(text)
        if j:
            errors.append(f"internal scanner jargon {j.group(0)!r} in {path}")
        if path in ("title", "lay_title", "summary", "lay_summary"):
            phi = PHI_EXPOSURE_RE.search(text)
            if phi:
                errors.append(
                    f"patient-privacy/PHI disclosure {phi.group(0)!r} in {path}: "
                    "never publish findings pointing to exposed patient identifiers/PHI; dismiss with out_of_scope_patient_privacy_phi"
                )
    return errors


PRE_TRANSFORMED_IMAGE_RE = re.compile(
    r"(?:flipped|rotated|mirrored|inverted|transposed|turned|reflected)\s+(?:[^.]{0,40}\s+)?for\s+(?:comparison|alignment|display|overlay)"
    r"|\b(?:pre-flipped|pre-rotated|pre-mirrored|already\s+(?:flipped|rotated|mirrored))\b",
    re.IGNORECASE,
)


class CropError(Exception):
    pass


@cache
def proof_bucket():
    from google.cloud import storage
    from google.oauth2.credentials import Credentials

    name = (os.environ.get("GCS_PUBLIC_BUCKET") or "mbuffett-science-audit-public").removeprefix("gs://").rstrip("/")
    project = os.environ.get("GCP_PROJECT") or "mbuffett-personal"
    token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
    return storage.Client(project=project, credentials=Credentials(token)).bucket(name)


def upload_crop(data: bytes, ext: str) -> str:
    key = f"proofs/crops/{hashlib.sha256(data).hexdigest()[:24]}.{ext}"
    try:
        bucket = proof_bucket()
        obj = bucket.blob(key)
        obj.cache_control = "public, max-age=31536000, immutable"
        obj.upload_from_string(data, content_type=f"image/{ext}", timeout=45)
        url = f"https://storage.googleapis.com/{bucket.name}/{key}"
        with urllib.request.urlopen(url, timeout=20) as response:
            cache_control = response.headers.get("Cache-Control", "")
            if response.status != 200 or response.read() != data or "immutable" not in cache_control:
                raise ValueError("public bytes or cache headers do not match")
        return url
    except Exception as exc:
        raise CropError(f"GCS upload or verification failed for {key}: {exc}") from exc


def publish_inline_crops(ic: Any, *, dry_run: bool = False) -> int:
    if not isinstance(ic, dict):
        return 0
    crops = {}
    for field in ("panel_a_url", "panel_b_url"):
        url = ic.get(field)
        if not isinstance(url, str) or not url.startswith("data:image/"):
            continue
        from PIL import Image

        try:
            header, encoded = url.split(",", 1)
            if not header.endswith(";base64"):
                raise ValueError("expected base64")
            data = base64.b64decode(encoded, validate=True)
            with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as image:
                image.load()
                ext = image.format.lower()
        except (ValueError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
            raise CropError(f"image_compare.{field} must contain a valid base64 PNG, JPEG or WebP") from exc
        crops[field] = (data, ext)
    if not dry_run and os.getenv("AUDIT_SKIP_GCS_UPLOAD") != "1":
        ic.update({field: upload_crop(*crop) for field, crop in crops.items()})
    return len(crops)


def cmd_migrate_inline_images(args: argparse.Namespace) -> int:
    if args.apply and os.getenv("AUDIT_SKIP_GCS_UPLOAD") == "1":
        raise CropError("Unset AUDIT_SKIP_GCS_UPLOAD before applying the migration")
    query = """
        SELECT f.id, f.evidence_json #> '{reader_brief,image_compare}' AS ic,
               f.is_embargoed OR p.is_embargoed AS embargoed
        FROM findings f JOIN papers p ON p.pmcid = f.paper_id
        WHERE f.effective_verdict = 'confirmed'
          AND (f.evidence_json #>> '{reader_brief,image_compare,panel_a_url}' LIKE 'data:image/%'
            OR f.evidence_json #>> '{reader_brief,image_compare,panel_b_url}' LIKE 'data:image/%')
        ORDER BY f.id
    """
    panels = embargoed = 0
    migrated = {}
    with connect() as conn:
        rows = conn.execute(query + (" FOR UPDATE OF f, p" if args.apply else "")).fetchall()
        for row in rows:
            if row["embargoed"]:
                embargoed += 1
                continue
            ic = row["ic"]
            try:
                panels += publish_inline_crops(ic, dry_run=not args.apply)
            except CropError as exc:
                raise CropError(f"Finding {row['id']}: {exc}") from exc
            if args.apply:
                conn.execute(
                    """UPDATE findings SET updated_at = now(),
                       evidence_json = jsonb_set(evidence_json, '{reader_brief,image_compare}', %s::jsonb)
                       WHERE id = %s""",
                    (json.dumps(ic), row["id"]),
                )
                migrated[row["id"]] = ic
    if migrated:
        with connect() as conn:
            saved = conn.execute(
                "SELECT id, evidence_json #> '{reader_brief,image_compare}' AS ic FROM findings WHERE id = ANY(%s)",
                (list(migrated),),
            )
            if {r["id"]: r["ic"] for r in saved} != migrated:
                raise CropError("Migration committed but image comparison readback differed")
    print(json.dumps({
        "ok": True,
        "dry_run": not args.apply,
        "findings": len(rows) - embargoed,
        "panels": panels,
        "skipped_embargoed": embargoed,
        "updated": len(migrated),
    }))
    return 0


def ensure_image_compare_align(
    rb: Any,
    *,
    require_align: bool = False,
) -> tuple[bool, list[str]]:
    if not isinstance(rb, dict):
        return False, []
    ic = rb.get("image_compare")
    if ic is None:
        return False, []
    if not isinstance(ic, dict):
        return False, ["reader_brief.image_compare must be a dict"]
    errs: list[str] = []
    for field in ("caption", "panel_a_note", "panel_b_note"):
        val = ic.get(field)
        if isinstance(val, str) and PRE_TRANSFORMED_IMAGE_RE.search(val):
            errs.append(
                f"reader_brief.image_compare.{field} indicates a pre-transformed crop ({val!r}); "
                "store panel_a_url and panel_b_url in their exact original published orientation so the "
                "explainer animates every flip/rotation/scale/color step in order"
            )
    url_a = ic.get("panel_a_url")
    url_b = ic.get("panel_b_url")
    if not (isinstance(url_a, str) and url_a.strip() and isinstance(url_b, str) and url_b.strip()):
        errs.append("reader_brief.image_compare requires non-empty panel_a_url and panel_b_url")
        return False, errs

    mutated = False
    existing_align = ic.get("align")
    if existing_align is not None:
        align_errs = validate_image_compare_align(existing_align)
        if align_errs:
            errs.extend(align_errs)
            return False, errs
        photo_keys = ("shared_channels", "color_match", "blur_match", "shading_match", "local_warp", "diff_boxes", "edit_mask")
        if not errs and not any(k in existing_align for k in photo_keys):
            try:
                import cv2
                from scripts.backfill_image_compare_align import attach_color_match, load_image
                from scripts.image_compare_color import overlap_metrics

                img_a = load_image(url_a)
                img_b = load_image(url_b)
                if (
                    img_a is not None
                    and img_b is not None
                    and img_a.shape[:2] == (existing_align["a_h"], existing_align["a_w"])
                    and img_b.shape[:2] == (existing_align["b_h"], existing_align["b_w"])
                ):
                    cand = {"ok": True, "align": dict(existing_align)}
                    attach_color_match(cand, img_a, img_b)
                    metrics = overlap_metrics(img_a, img_b, existing_align, cand["align"])
                    if metrics is not None:
                        (old_f, old_t), (new_f, new_t) = metrics
                        if new_t <= old_t + 0.001 and new_f <= old_f + 0.003 and cand["align"] != existing_align:
                            ic["align"] = cand["align"]
                            mutated = True
            except Exception:
                pass
        return mutated, errs

    if errs:
        return False, errs

    import cv2

    from scripts.backfill_image_compare_align import compute_image_compare_align

    try:
        res = compute_image_compare_align(url_a, url_b)
    except (ValueError, cv2.error):
        return False, ["Cannot decode or align image_compare crops"]
    if res.get("ok") and res.get("align"):
        ic["align"] = res["align"]
        ic["overlay_aligned"] = True
        mutated = True
    else:
        ic["overlay_aligned"] = False
        mutated = True
        if require_align:
            errs.append(
                "reader_brief.image_compare could not be geometrically aligned "
                f"(zncc={res.get('zncc')}, inliers={res.get('inliers')}, skip={res.get('skip')}); "
                "image reuse findings require clean unaltered published crops that align into the "
                "step-by-step transformation explainer"
            )
    return mutated, errs


def validate_reader_brief(rb: Any) -> list[str]:
    if not isinstance(rb, dict):
        return ["evidence_json.reader_brief must be a dict"]
    errs: list[str] = []
    for req in READER_BRIEF_REQUIRED_FIELDS:
        if not isinstance(rb.get(req), str) or not rb[req].strip():
            errs.append(f"reader_brief.{req} is required and must be non-empty")
    for legacy in ("what_happened", "why_it_matters"):
        if legacy in rb:
            errs.append(f"reader_brief contains forbidden legacy key {legacy!r}")
    vis = rb.get("visual")
    if vis is not None:
        if not isinstance(vis, dict):
            errs.append("reader_brief.visual must be a dict")
        elif vis.get("type") == "table" and "table" not in vis:
            errs.append("reader_brief.visual uses forbidden flat type='table'; wrap under visual.table")
    return errs


def validate_explainer_fit(issue_type: str, spec: dict[str, Any] | None) -> list[str]:
    if not isinstance(spec, dict):
        return []
    kind = str(spec.get("kind") or "").strip()
    it = (issue_type or "").strip()
    if it == "wrong_target_reagent" and kind == "averages":
        return [
            "wrong_target_reagent cannot use kind='averages'; use build_reagent_target_spec "
            "or omit explainer_spec and set explainer_template_gap"
        ]
    if it in ("legacy_cell_line", "cell_line_misidentification") and kind == "averages":
        return [
            f"{it} cannot use kind='averages'; use build_table_breakdown_spec / build_reagent_target_spec "
            "or omit explainer_spec and set explainer_template_gap"
        ]
    if it in ("unexplained_image_duplication", "image_duplication") and kind not in ("paired_crops", ""):
        return [
            f"{it} cannot use kind={kind!r}; use build_paired_crops_spec "
            "or omit explainer_spec and set explainer_template_gap"
        ]
    return []


def _parse_template_gap(raw: Any, *, worker: str, model: str) -> tuple[dict[str, Any] | None, list[str]]:
    if raw is None:
        return None, []
    if isinstance(raw, str):
        reason = raw.strip()
        if not reason:
            return None, []
        return {
            "reason": reason,
            "suggested_template": "",
            "flagged_by": worker,
            "model": model,
            "flagged_at": datetime.now(timezone.utc).isoformat(),
        }, []
    if not isinstance(raw, dict):
        return None, ["explainer_template_gap must be an object with 'reason' (and optional 'suggested_template')"]
    reason = str(raw.get("reason") or "").strip()
    if not reason:
        return None, ["explainer_template_gap.reason is required"]
    return {
        "reason": reason,
        "suggested_template": str(raw.get("suggested_template") or "").strip(),
        "flagged_by": worker,
        "model": model,
        "flagged_at": datetime.now(timezone.utc).isoformat(),
    }, []


TEMPLATE_GAPS_LOG = REPO_ROOT / "data_tmp" / "worker_pool" / "explainer_template_gaps.jsonl"


def _log_template_gap(finding_id: int, paper_id: str, issue_type: str, title: str, gap: dict[str, Any]) -> None:
    try:
        TEMPLATE_GAPS_LOG.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "finding_id": finding_id,
            "paper_id": paper_id,
            "issue_type": issue_type,
            "title": title[:180],
            **gap,
        }
        with TEMPLATE_GAPS_LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
    except OSError:
        pass


def validate_explainer_bun(spec: dict[str, Any]) -> list[str]:
    """Validate explainer_spec against the real frontend TypeScript parser via Bun (no temp files)."""
    bun_bin = shutil.which("bun") or str(Path.home() / ".bun" / "bin" / "bun")
    if not Path(bun_bin).exists():
        return ["bun binary not found to validate explainer_spec"]
    code = (
        "import { parseExplainerSpec } from './src/components/featured/DynamicExplainer.tsx';"
        "const raw = await new Response(Bun.stdin.stream()).text();"
        "const spec = JSON.parse(raw);"
        "const parsed = parseExplainerSpec(spec);"
        "if (!parsed) { console.error('parseExplainerSpec returned null'); process.exit(2); }"
        "console.log(parsed.kind);"
    )
    proc = subprocess.run(
        [bun_bin, "-e", code],
        input=json.dumps(spec),
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT / "web"),
        timeout=20,
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        return [f"Bun parseExplainerSpec failed (rc={proc.returncode}): {msg}"]
    return []


def compute_script_sha256(script: str) -> str:
    return hashlib.sha256(script.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


def _rule_reviews(conn) -> dict[str, dict[str, Any]]:
    reset_names = list(CIRCUIT_BREAKER_RESET_AFTER.keys())
    reset_ts = [CIRCUIT_BREAKER_RESET_AFTER[k] for k in reset_names]
    rows = conn.execute(
        """
        WITH resets AS (
            SELECT unnest(%s::text[]) AS scanner_name,
                   unnest(%s::timestamptz[]) AS reset_after
        ),
        reviewed AS (
            SELECT sh.scanner_name, sh.status,
                   CASE WHEN sh.created_at >= NOW() - INTERVAL '14 days' THEN TRUE
                        ELSE COALESCE(
                            CASE WHEN sh.status = 'dismissed'
                                 THEN (sh.source_metadata->>'dismissed_at')::timestamptz
                                 ELSE f.promoted_at END,
                            sh.claimed_at, sh.created_at
                        ) >= NOW() - INTERVAL '14 days'
                   END AS recent,
                   COALESCE(
                       CASE WHEN sh.status = 'dismissed'
                            THEN (sh.source_metadata->>'dismissed_at')::timestamptz
                            ELSE f.promoted_at END,
                       sh.claimed_at, sh.created_at
                   ) >= NOW() - INTERVAL '48 hours' AS recent_48h
            FROM scanner_hits sh
            LEFT JOIN resets r ON r.scanner_name = sh.scanner_name
            LEFT JOIN (
                SELECT source_hit_id, MIN(created_at) AS promoted_at
                FROM findings WHERE source_hit_id IS NOT NULL GROUP BY source_hit_id
            ) f ON f.source_hit_id = sh.id
            WHERE sh.status IN ('promoted', 'dismissed')
              AND NOT (
                  sh.status = 'dismissed'
                  AND (
                      COALESCE(sh.source_metadata->>'dismiss_reason', '') LIKE 'prescreen%%'
                      OR COALESCE(sh.source_metadata->>'dismiss_reason', '') IN ('rule_retired', 'zero_tp_rule_archived')
                  )
              )
              AND (
                  r.reset_after IS NULL
                  OR COALESCE(
                      CASE WHEN sh.status = 'dismissed'
                           THEN (sh.source_metadata->>'dismissed_at')::timestamptz
                           ELSE f.promoted_at END,
                      sh.claimed_at, sh.created_at
                  ) >= r.reset_after
              )
        )
        SELECT scanner_name, COUNT(*) AS reviewed,
               COUNT(*) FILTER (WHERE status = 'promoted') AS promoted,
               COUNT(*) FILTER (WHERE recent) AS reviewed_14d,
               COUNT(*) FILTER (WHERE recent AND status = 'promoted') AS promoted_14d,
               COUNT(*) FILTER (WHERE recent_48h) AS reviewed_48h,
               COUNT(*) FILTER (WHERE recent_48h AND status = 'promoted') AS promoted_48h
        FROM reviewed GROUP BY scanner_name ORDER BY scanner_name
        """,
        (reset_names, reset_ts),
    )
    reviews = {}
    for row in rows:
        name = row["scanner_name"]
        recent = row["reviewed_14d"]
        promoted = row["promoted_14d"]
        recent_48h = row["reviewed_48h"]
        promoted_48h = row["promoted_48h"]
        reason = None
        if name not in CIRCUIT_BREAKER_EXEMPT_RULES:
            if row["reviewed"] >= 60 and not row["promoted"]:
                reason = "No promotions in 60+ full-agent reviews overall"
            elif recent >= 60 and not promoted:
                reason = "No promotions in 60+ full-agent reviews over 14d"
            elif recent >= 80 and promoted * 100 < recent * 4:
                reason = "Below 4% in 80+ full-agent reviews over 14d"
            elif recent_48h >= 100 and promoted_48h * 100 < recent_48h * 2:
                reason = "Below 2% in 100+ full-agent reviews over 48h"
        reviews[name] = {**row, "reason": reason}
    return reviews


def _confirmed_counts_by_rule(conn) -> dict[str, int]:
    return {
        r["scanner_name"]: int(r["n"])
        for r in conn.execute(
            """
            SELECT sh.scanner_name, COUNT(*) AS n
            FROM findings f
            JOIN scanner_hits sh ON sh.id = f.source_hit_id
            WHERE f.effective_verdict = 'confirmed'
            GROUP BY 1
            """
        )
    }


def _quarantine_tiers(conn) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    reviews = _rule_reviews(conn)
    confirmed = _confirmed_counts_by_rule(conn)
    hard: dict[str, dict[str, Any]] = {}
    soft: dict[str, dict[str, Any]] = {}
    for name, row in reviews.items():
        if not row["reason"] or name in EXCLUDED_STATIC_RULES:
            continue
        conf_n = confirmed.get(name, 0)
        entry = {**row, "confirmed": conf_n}
        if conf_n >= SOFT_QUARANTINE_MIN_CONFIRMED:
            entry["quarantine_tier"] = "soft"
            soft[name] = entry
        else:
            entry["quarantine_tier"] = "hard"
            hard[name] = entry
    return hard, soft


def _auto_quarantined_rules(conn) -> dict[str, dict[str, Any]]:
    hard, soft = _quarantine_tiers(conn)
    return {**hard, **soft}


def _yield_text(promoted: int, reviewed: int) -> str:
    return f"{promoted}/{reviewed} ({promoted / reviewed:.2%})" if reviewed else "0/0 (—)"


def cmd_rule_health(args: argparse.Namespace) -> int:
    with connect() as conn:
        reviews = _rule_reviews(conn)
        pending = {
            r["scanner_name"]: r["n"]
            for r in conn.execute(
                "SELECT scanner_name, COUNT(*) AS n FROM scanner_hits WHERE status = 'new' GROUP BY 1"
            )
        }
        confirmed = _confirmed_counts_by_rule(conn)

    rows = []
    for name in sorted(reviews.keys() | pending.keys()):
        row = reviews.get(name, {
            "scanner_name": name, "reviewed": 0, "promoted": 0,
            "reviewed_14d": 0, "promoted_14d": 0, "reason": None,
        })
        if not row["reviewed_14d"] and name not in pending:
            continue
        conf_n = confirmed.get(name, 0)
        if name in RETIRED_RULES:
            tier = "RETIRED"
            row["reason"] = "Retired rule"
        elif name in ZERO_TP_RULES:
            tier = "ZERO_TP"
            row["reason"] = "Static exclusion"
        elif row["reason"]:
            tier = "SOFT_QUARANTINED" if conf_n >= SOFT_QUARANTINE_MIN_CONFIRMED else "HARD_QUARANTINED"
        elif name in GOLD_RULES:
            tier = "GOLD"
        elif name in MID_RULES:
            tier = "MID"
        else:
            tier = "OTHER"
        rows.append({
            **row, "tier": tier, "confirmed": conf_n, "pending": pending.get(name, 0),
            "promotion_pct": round(100 * row["promoted"] / row["reviewed"], 2) if row["reviewed"] else None,
            "promotion_pct_14d": round(100 * row["promoted_14d"] / row["reviewed_14d"], 2)
            if row["reviewed_14d"] else None,
        })

    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    width = max([len("Rule"), *(len(r["scanner_name"]) for r in rows)])
    print(f"{'Rule':<{width}}  {'Tier':16}  {'14d promoted/reviewed':>22}  {'All promoted/reviewed':>22}  Confirmed  Pending  Reason")
    for row in rows:
        recent = _yield_text(row["promoted_14d"], row["reviewed_14d"])
        overall = _yield_text(row["promoted"], row["reviewed"])
        print(
            f"{row['scanner_name']:<{width}}  {row['tier']:16}  {recent:>22}  {overall:>22}  "
            f"{row['confirmed']:9}  {row['pending']:7}  {row['reason'] or ''}"
        )
    return 0


def cmd_claim_s1(args: argparse.Namespace) -> int:
    limit = max(1, min(int(args.limit), 10))
    lease_min = max(5, int(args.lease_minutes))
    rules_filter = [r.strip() for r in (args.rules or "").split(",") if r.strip()]
    private_scope = (getattr(args, "private_scope", "") or "").strip()
    lane = (getattr(args, "lane", "all") or "all").strip()
    if lane not in VALID_S1_LANES:
        raise ValueError(f"Invalid --lane {lane!r}; expected one of {VALID_S1_LANES}")

    with connect() as conn:
        with conn.cursor() as cur:
            # 1) Reap expired worker leases back to 'new' so stalled workers never orphan hits.
            cur.execute(
                """
                UPDATE scanner_hits
                SET status = 'new', claimed_by = NULL, claimed_at = NULL
                WHERE status = 'under_review'
                  AND claimed_by LIKE 'pool-s1-%%'
                  AND claimed_at < NOW() - (%s * INTERVAL '1 minute')
                """,
                (lease_min,),
            )

            # 2) Build prioritized, lock-free claim query (1 hit per distinct paper).
            prestigious = prestigious_sql("COALESCE(NULLIF(g.journal, ''), p.journal_canonical, '')")
            manual_rule = getattr(args, "rule", None)
            if manual_rule:
                hard_excluded: list[str] = []
                soft_excluded: list[str] = []
            else:
                hard_q, soft_q = _quarantine_tiers(conn)
                hard_excluded = sorted(set(EXCLUDED_STATIC_RULES) | set(hard_q))
                soft_excluded = sorted(set(soft_q) - set(hard_excluded))

            where_clauses = [
                f"({FETCHABLE_SOURCE_SQL} OR sh.scanner_name = 'batch_v18/social_science_replication_forensics' OR COALESCE(sh.evidence_json::text, '') ~* 'osf:|zenodo:|github:|osf\\.io|zenodo\\.org|github\\.com')",
                "sh.status = 'new'",
                "NOT (sh.scanner_name = ANY(%s))",
                "(sh.scanner_name = 'batch_v15/sibling_escalation' OR (sh.scanner_name = 'batch_v19/heatmap_single_sample_zscore_recovery' AND NOT EXISTS (SELECT 1 FROM findings f2 JOIN scanner_hits sh0 ON sh0.id = f2.source_hit_id WHERE f2.paper_id = sh.paper_id AND sh0.scanner_name = sh.scanner_name)) OR NOT EXISTS (SELECT 1 FROM findings f WHERE f.paper_id = sh.paper_id))",
                # Prevent two concurrent S1 workers from claiming sibling hits on the same paper simultaneously
                "NOT EXISTS (SELECT 1 FROM scanner_hits sh2 WHERE sh2.paper_id = sh.paper_id AND sh2.status = 'under_review' AND sh2.claimed_by LIKE 'pool-s1-%%')",
                # Avoid coarse integer-grid replicate_equals_mean hits
                "NOT (sh.scanner_name = 'batch_v9/replicate_equals_mean' AND COALESCE((sh.evidence_json->>'q')::float, 1.0) > 0.01)",
                # Cell-line & wrong-gene-primer hits on standard venues <50c almost never meet the critical-only bar
                f"(sh.scanner_name NOT IN ('batch_v14/misidentified_cell_line_claim', 'batch_v14/mouse_wrong_gene_primer_or_shrna') OR COALESCE(g.citations, p.citations, 0) >= 50 OR {prestigious})",
            ]
            params: list[Any] = [hard_excluded, PRESTIGIOUS_KEYS]

            # Impact-tiered quarantine: soft-quarantined proven rules stay blocked on low-impact papers
            # but remain allowed on high-impact papers.
            if soft_excluded:
                where_clauses.append(
                    f"(NOT (sh.scanner_name = ANY(%s)) OR {SOFT_QUARANTINE_BYPASS_SQL})"
                )
                params.append(soft_excluded)

            # Cut low-impact minor reporting noise below 100 citations unless breaking flagship.
            if not manual_rule and not private_scope:
                where_clauses.append(
                    f"(NOT (sh.scanner_name = ANY(%s)) OR COALESCE(g.citations, p.citations, 0) >= 100 OR {BREAKING_FLAGSHIP_HIT_SQL})"
                )
                params.append(list(LOW_IMPACT_REPORTING_RULES))

            # Exclude tabular Physics/Geo/Climate/Astronomy/ML/Sustainability noise
            excl_sql = " AND ".join(
                "COALESCE(NULLIF(g.journal, ''), p.journal_canonical, '') NOT ILIKE %s"
                for _ in EXCLUDED_TABULAR_JOURNAL_SUBSTRINGS
            )
            where_clauses.append(
                f"(NOT (sh.scanner_name LIKE 'batch_v9/%%' OR sh.scanner_name LIKE 'batch_v10/%%') OR ({excl_sql}))"
            )
            params.extend(f"%{sub}%" for sub in EXCLUDED_TABULAR_JOURNAL_SUBSTRINGS)

            if private_scope:
                where_clauses.append("sh.is_private = TRUE")
                where_clauses.append("sh.private_scope = %s")
                params.append(private_scope)
            else:
                where_clauses.append("NOT sh.is_private")

            active_pool = sorted(
                (set(ALL_ACTIVE_RULES) | set(soft_excluded)) - set(hard_excluded)
            )
            if manual_rule:
                where_clauses.append("sh.scanner_name = ANY(%s)")
                params.append([manual_rule])
            elif not private_scope and lane == "high_impact":
                where_clauses.append(
                    f"({HIGH_IMPACT_PAPER_SQL} OR sh.scanner_name = ANY(%s))"
                )
                params.append(list(CROSS_PAPER_RULES))
                if rules_filter:
                    where_clauses.append(
                        f"(sh.scanner_name = ANY(%s) OR {BREAKING_FLAGSHIP_HIT_SQL} OR sh.scanner_name = ANY(%s) OR ({BIG_PHARMA_HIT_SQL} AND sh.scanner_name = ANY(%s)))"
                    )
                    params.extend([rules_filter, list(CROSS_PAPER_RULES), active_pool])
                else:
                    where_clauses.append(
                        f"(sh.scanner_name = ANY(%s) OR {BREAKING_FLAGSHIP_HIT_SQL})"
                    )
                    params.append(active_pool)
            elif not private_scope and lane == "open_data_precision":
                od_rules = sorted(set(HIGH_PRECISION_OPEN_DATA_RULES) - set(hard_excluded))
                if rules_filter:
                    od_rules = sorted(set(od_rules) & set(rules_filter))
                where_clauses.append("sh.scanner_name = ANY(%s)")
                params.append(od_rules)
                where_clauses.append(
                    f"(COALESCE(g.citations, p.citations, 0) >= 20 OR (COALESCE(g.year, p.year, 0) >= 2024 AND ({prestigious} OR {BREAKING_FLAGSHIP_HIT_SQL})))"
                )
                params.append(PRESTIGIOUS_KEYS)
            elif rules_filter:
                where_clauses.append(
                    f"(sh.scanner_name = ANY(%s) OR {BREAKING_FLAGSHIP_HIT_SQL} OR ({BIG_PHARMA_HIT_SQL} AND sh.scanner_name = ANY(%s)))"
                )
                params.extend([rules_filter, active_pool])
            elif not private_scope:
                where_clauses.append(
                    f"(sh.scanner_name = ANY(%s) OR {BREAKING_FLAGSHIP_HIT_SQL})"
                )
                params.append(active_pool)

            if args.min_cites > 0:
                where_clauses.append("COALESCE(g.citations, p.citations, 0) >= %s")
                params.append(args.min_cites)

            min_ei = float(getattr(args, "min_expected_impact", 0.0) or 0.0)
            if min_ei > 0.0 and not manual_rule and not private_scope:
                where_clauses.append(
                    f"(sh.expected_impact IS NULL OR sh.expected_impact >= %s OR sh.scanner_name LIKE 'batch_v21/%%' OR sh.scanner_name = ANY(%s) OR {BREAKING_FLAGSHIP_HIT_SQL} OR ({BIG_PHARMA_HIT_SQL} AND sh.scanner_name = ANY(%s)))"
                )
                params.extend([min_ei, list(CROSS_PAPER_RULES), active_pool])

            if args.prestigious_only:
                where_clauses.append(prestigious)
                params.append(PRESTIGIOUS_KEYS)

            worker_list = [w.strip() for w in (getattr(args, "workers", "") or "").split(",") if w.strip()]
            if not worker_list:
                worker_list = [args.worker] * limit

            if lane == "high_impact":
                raw_order = (
                    "is_breaking_flagship DESC, is_cross_paper DESC, "
                    "(sh.expected_impact IS NOT NULL) DESC, sh.expected_impact DESC NULLS LAST, "
                    "cites DESC, rule_tier ASC, venue_tier ASC, sh.score DESC, sh.id DESC"
                )
                ranked_order = (
                    "paper_id, is_breaking_flagship DESC, is_cross_paper DESC, "
                    "(expected_impact IS NOT NULL) DESC, expected_impact DESC NULLS LAST, "
                    "cites DESC, rule_tier ASC, venue_tier ASC, score DESC, id DESC"
                )
                picked_order = (
                    "r.is_breaking_flagship DESC, r.is_cross_paper DESC, "
                    "(r.expected_impact IS NOT NULL) DESC, r.expected_impact DESC NULLS LAST, "
                    "r.cites DESC, r.rule_tier ASC, r.venue_tier ASC, sh.score DESC, sh.id DESC"
                )
            elif lane == "open_data_precision":
                raw_order = (
                    "(sh.expected_impact IS NOT NULL) DESC, sh.expected_impact DESC NULLS LAST, "
                    "cites DESC, rule_tier ASC, venue_tier ASC, sh.score DESC, sh.id DESC"
                )
                ranked_order = (
                    "paper_id, (expected_impact IS NOT NULL) DESC, expected_impact DESC NULLS LAST, "
                    "cites DESC, rule_tier ASC, venue_tier ASC, score DESC, id DESC"
                )
                picked_order = (
                    "(r.expected_impact IS NOT NULL) DESC, r.expected_impact DESC NULLS LAST, "
                    "r.cites DESC, r.rule_tier ASC, r.venue_tier ASC, sh.score DESC, sh.id DESC"
                )
            else:
                raw_order = (
                    "is_breaking_flagship DESC, is_cross_paper DESC, is_big_pharma DESC, "
                    "(sh.expected_impact IS NOT NULL) DESC, sh.expected_impact DESC NULLS LAST, "
                    "rule_tier ASC, venue_tier ASC, cites DESC, sh.score DESC, sh.id DESC"
                )
                ranked_order = (
                    "paper_id, is_breaking_flagship DESC, is_cross_paper DESC, is_big_pharma DESC, "
                    "(expected_impact IS NOT NULL) DESC, expected_impact DESC NULLS LAST, "
                    "rule_tier ASC, venue_tier ASC, cites DESC, score DESC, id DESC"
                )
                picked_order = (
                    "r.is_breaking_flagship DESC, r.is_cross_paper DESC, r.is_big_pharma DESC, "
                    "(r.expected_impact IS NOT NULL) DESC, r.expected_impact DESC NULLS LAST, "
                    "r.rule_tier ASC, r.venue_tier ASC, r.cites DESC, sh.score DESC, sh.id DESC"
                )

            sql = f"""
                WITH raw_ranked AS (
                    SELECT sh.id,
                           sh.paper_id,
                           sh.scanner_name,
                           sh.score,
                           sh.expected_impact,
                           {BREAKING_FLAGSHIP_HIT_SQL} AS is_breaking_flagship,
                           (sh.scanner_name = ANY(%s)) AS is_cross_paper,
                           {BIG_PHARMA_HIT_SQL} AS is_big_pharma,
                           COALESCE(NULLIF(g.journal, ''), p.journal_canonical, '') AS journal,
                           COALESCE(g.citations, p.citations, 0) AS cites,
                           CASE
                               WHEN sh.scanner_name = ANY(%s) THEN 0
                               WHEN sh.scanner_name = ANY(%s) THEN 3
                               WHEN sh.scanner_name = %s THEN
                                   CASE WHEN sh.evidence_json->'a'->>0 = sh.evidence_json->'b'->>0
                                             AND sh.evidence_json->>'asset_b' IS NULL THEN 1 ELSE 2 END
                               WHEN sh.scanner_name = ANY(%s) THEN 1
                               WHEN sh.scanner_name = ANY(%s) THEN 2
                               ELSE 3
                           END AS rule_tier,
                           CASE
                               WHEN {prestigious} THEN 1
                               ELSE 2
                           END AS venue_tier
                    FROM scanner_hits sh
                    LEFT JOIN grade_s_candidates g ON g.pmcid = sh.paper_id
                    LEFT JOIN papers p ON p.pmcid = sh.paper_id
                    WHERE {' AND '.join(where_clauses)}
                    ORDER BY {raw_order}
                    LIMIT %s
                ),
                ranked AS (
                    SELECT DISTINCT ON (paper_id) *
                    FROM raw_ranked
                    ORDER BY {ranked_order}
                ),
                picked AS (
                    SELECT sh.id
                    FROM scanner_hits sh
                    JOIN ranked r ON r.id = sh.id
                    WHERE sh.status = 'new'
                    ORDER BY {picked_order}
                    FOR UPDATE OF sh SKIP LOCKED
                    LIMIT %s
                ),
                assigned AS (
                    SELECT id, ROW_NUMBER() OVER () AS rn FROM picked
                ),
                workers AS (
                    SELECT w, ord FROM UNNEST(%s::text[]) WITH ORDINALITY AS t(w, ord)
                )
                UPDATE scanner_hits sh
                SET status = 'under_review',
                    claimed_by = COALESCE(workers.w, %s),
                    claimed_at = NOW()
                FROM assigned
                LEFT JOIN workers ON workers.ord = assigned.rn
                WHERE sh.id = assigned.id
                RETURNING sh.id, sh.paper_id, sh.scanner_name, sh.score, sh.summary, sh.evidence_json, sh.source_metadata, sh.claimed_by
            """
            select_params: list[Any] = [
                list(CROSS_PAPER_RULES),
                list(IMAGE_PRIORITY_RULES),
                list(LOW_YIELD_RULES),
                OFFSET_CLONE_RULE,
                list(GOLD_RULES),
                list(MID_RULES),
                PRESTIGIOUS_KEYS,
            ]
            tail_params: list[Any] = [max(limit * 20, 60), limit, worker_list, args.worker]
            full_params = select_params + params + tail_params
            cur.execute(sql, full_params)
            claimed = [dict(r) for r in cur.fetchall()]

            # Enrich with paper metadata from grade_s_candidates / papers.
            for item in claimed:
                cur.execute(
                    """
                    SELECT COALESCE(p.doi, g.doi) AS doi,
                           COALESCE(p.pmid, g.pmid) AS pmid,
                           COALESCE(p.title, g.title) AS title,
                           COALESCE(NULLIF(g.journal, ''), p.journal_canonical) AS journal,
                           COALESCE(p.year, g.year) AS year,
                           COALESCE(p.citations, g.citations, 0) AS citations,
                           COALESCE(p.url, '') AS url,
                           g.s3_bucket,
                           g.s3_key, g.source_urls,
                           g.impact_signals->>'staged_gcs_prefix' AS staged_gcs_prefix,
                           g.impact_signals->>'staged_local_dir' AS staged_local_dir,
                           g.impact_signals->>'openalex_pdf_gcs_uri' AS openalex_pdf_gcs_uri
                    FROM (SELECT %s::text AS pmcid) k
                    LEFT JOIN papers p ON p.pmcid = k.pmcid
                    LEFT JOIN grade_s_candidates g ON g.pmcid = k.pmcid
                    """,
                    (item["paper_id"],),
                )
                meta = cur.fetchone()
                item["paper_meta"] = dict(meta) if meta else {}
                item["lane"] = lane
                item["is_prestigious_venue"] = journal_key(item["paper_meta"].get("journal")) in PRESTIGIOUS_KEYS
                smeta = item.get("source_metadata") if isinstance(item.get("source_metadata"), dict) else {}
                evj = item.get("evidence_json") if isinstance(item.get("evidence_json"), dict) else {}
                item["is_breaking_flagship"] = bool(
                    smeta.get("breaking_flagship") or evj.get("breaking_flagship")
                )
                if item["is_breaking_flagship"]:
                    item["breaking_published_date"] = (
                        smeta.get("breaking_published_date") or evj.get("published_date")
                    )
                if private_scope:
                    cur.execute(
                        """
                        SELECT l.ticker, i.company_name, l.link_type, l.nct_id, l.filing_accession
                        FROM issuer_paper_links l
                        JOIN public_biotech_issuers i ON i.ticker = l.ticker
                        WHERE l.paper_id = %s
                        ORDER BY l.confidence DESC, l.ticker
                        """,
                        (item["paper_id"],),
                    )
                    item["issuer_links"] = [dict(r) for r in cur.fetchall()]
                    item["is_private"] = True
                    item["private_scope"] = private_scope
        conn.commit()

    print(json.dumps({"worker": args.worker, "lane": lane, "claimed": claimed}, default=str))
    return 0


def cmd_dismiss_s1(args: argparse.Namespace) -> int:
    with connect() as conn:
        with conn.cursor() as cur:
            meta_patch = {
                "dismissed_by": args.worker,
                "dismiss_reason": args.reason_code,
                "dismiss_note": args.note,
                "dismissed_at": datetime.now(timezone.utc).isoformat(),
            }
            cur.execute(
                """
                UPDATE scanner_hits
                SET status = 'dismissed',
                    source_metadata = COALESCE(source_metadata, '{}'::jsonb) || %s::jsonb
                WHERE id = %s
                  AND status = 'under_review'
                RETURNING id, paper_id, scanner_name, status
                """,
                (json.dumps(meta_patch), args.hit_id),
            )
            row = cur.fetchone()
            if not row:
                print(json.dumps({"ok": False, "error": f"hit {args.hit_id} not in under_review"}))
                return 2
        conn.commit()
    print(json.dumps({"ok": True, "dismissed": dict(row)}, default=str))
    return 0


def cmd_promote_s1(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.payload).read_text(encoding="utf-8"))
    errors: list[str] = []

    for req in PROMOTE_REQUIRED_FIELDS:
        val = payload.get(req)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"missing or empty required field: {req}")

    try:
        category = normalize_category(payload.get("category_canonical"))
    except ValueError as exc:
        errors.append(str(exc))
        category = None

    sev = (payload.get("initial_severity") or "").strip().lower()
    if sev not in VALID_SEVERITIES:
        errors.append(f"invalid initial_severity: {sev!r}")
    impact = (payload.get("conclusion_impact") or "").strip()
    if impact not in VALID_IMPACTS:
        errors.append(f"invalid conclusion_impact: {impact!r}")

    # PubPeer positive-control gate
    pp = payload.get("pubpeer") or {}
    if not isinstance(pp, dict) or int(pp.get("positive_control_count") or 0) < 15:
        errors.append("pubpeer.positive_control_count must be >= 15 (verify 10.1038/s41419-019-1320-z live)")
    if "comment_count" not in pp:
        errors.append("pubpeer.comment_count is required")

    # Copy lint
    errors.extend(lint_copy(payload))

    # Evidence / reader_brief / explainer_spec checks
    ev = payload.get("evidence_json") or {}
    if not isinstance(ev, dict):
        errors.append("evidence_json must be a dict")
    else:
        rb = ev.get("reader_brief")
        # Normalize top-level explainer_spec into canonical reader_brief.explainer_spec (crates/api/src/findings.rs:40)
        if "explainer_spec" in ev and ev["explainer_spec"] is not None and isinstance(rb, dict):
            rb.setdefault("explainer_spec", ev.pop("explainer_spec"))
        errors.extend(validate_reader_brief(rb))
        scope_tone = (rb.get("scope_tone") or "").strip().lower() if isinstance(rb, dict) else ""
        if sev == "critical" and scope_tone in ("amber", "teal"):
            errors.append(
                f"critical severity cannot use non-central scope_tone={scope_tone!r}; "
                "use scope_tone='crimson' if central or lower initial_severity to 'high'"
            )
        if sev == "high" and scope_tone == "teal":
            errors.append(
                "high severity cannot use scope_tone='teal'; "
                "use scope_tone='amber' or 'crimson' or lower initial_severity"
            )
        if sev == "critical" and impact in ("minor_reporting_error", "unknown"):
            errors.append(f"critical severity cannot use conclusion_impact={impact!r}")
        spec = rb.get("explainer_spec") if isinstance(rb, dict) else ev.get("explainer_spec")
        is_image_reuse = (
            category in ("image_duplication", "unexplained_image_duplication")
            or (payload.get("issue_type") or "") in ("image_duplication", "unexplained_image_duplication")
            or (isinstance(spec, dict) and spec.get("kind") == "paired_crops")
        )
        if isinstance(rb, dict) and rb.get("image_compare") is not None:
            _, align_errs = ensure_image_compare_align(rb, require_align=is_image_reuse)
            errors.extend(align_errs)
        gap_info, gap_errs = _parse_template_gap(
            payload.get("explainer_template_gap") or (rb.get("explainer_template_gap") if isinstance(rb, dict) else None),
            worker=args.worker,
            model=args.model,
        )
        errors.extend(gap_errs)
        if spec is not None:
            py_errs = validate_explainer_spec(spec)
            errors.extend(f"python explainer_spec: {e}" for e in py_errs)
            if not py_errs:
                errors.extend(validate_explainer_bun(spec))
            errors.extend(validate_explainer_fit(payload.get("issue_type") or "", spec))

    if errors:
        print(json.dumps({"ok": False, "errors": errors}, indent=2))
        return 2

    script_sha = compute_script_sha256(payload["verification_script"])
    paper = payload.get("paper") or {}
    paper_id = payload["paper_id"].strip()

    # Embargo check: automatically embargo private-scope targets (unconditionally)
    # and newly staged NIH-funded findings unless opted out.
    is_embargoed = bool(payload.get("is_embargoed", False))
    embargo_reason = (payload.get("embargo_reason") or "").strip() or None
    private_scope_detected: str | None = None
    linked_tickers: list[str] = []
    with connect() as pconn:
        with pconn.cursor() as pcur:
            paper_embargoed = False
            if ev["reader_brief"].get("image_compare"):
                pcur.execute("SELECT is_embargoed FROM papers WHERE pmcid = %s", (paper_id,))
                paper_embargoed = (pcur.fetchone() or {}).get("is_embargoed")
            if args.hit_id:
                pcur.execute(
                    "SELECT is_private, private_scope FROM scanner_hits WHERE id = %s",
                    (args.hit_id,),
                )
                hrow = pcur.fetchone()
                if hrow and hrow["is_private"]:
                    private_scope_detected = hrow["private_scope"] or "public_biotech"
            if not private_scope_detected:
                pcur.execute(
                    "SELECT is_private, private_scope FROM grade_s_candidates WHERE pmcid = %s AND is_private",
                    (paper_id,),
                )
                crow = pcur.fetchone()
                if crow:
                    private_scope_detected = crow["private_scope"] or "public_biotech"
            if private_scope_detected:
                pcur.execute(
                    "SELECT DISTINCT ticker FROM issuer_paper_links WHERE paper_id = %s ORDER BY ticker",
                    (paper_id,),
                )
                linked_tickers = [r["ticker"] for r in pcur.fetchall()]
    if private_scope_detected:
        is_embargoed = True
        if not embargo_reason:
            suffix = ",".join(linked_tickers[:8]) if linked_tickers else private_scope_detected
            embargo_reason = f"private_biotech:{suffix}"

    nih_info: dict[str, Any] = {"is_nih_funded": False, "grants": [], "sources": [], "errors": []}
    if not is_embargoed and not getattr(args, "allow_nih_public", False) and not getattr(args, "no_nih_check", False):
        nih_info = check_nih_funding(
            pmid=paper.get("pmid"),
            doi=paper.get("doi"),
            pmcid=paper_id if paper_id.startswith("PMC") else None,
        )
        if nih_info["is_nih_funded"]:
            is_embargoed = True
            embargo_reason = "nih_funded:" + ",".join(nih_info["grants"][:6])

    if not (is_embargoed or paper_embargoed):
        publish_inline_crops(ev["reader_brief"].get("image_compare"))

    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(99001)")

            # Check for existing finding on same paper + same category/title
            cur.execute(
                "SELECT id, effective_verdict, title, is_embargoed FROM findings WHERE paper_id = %s",
                (paper_id,),
            )
            existing = cur.fetchall()
            if existing and not payload.get("allow_second_finding_on_paper"):
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "errors": [
                                f"paper {paper_id} already has finding(s): {[dict(r) for r in existing]}"
                            ],
                        },
                        default=str,
                    )
                )
                return 2

            has_existing_public_confirmed = any(
                r["effective_verdict"] == "confirmed" and not r["is_embargoed"]
                for r in existing
            )
            paper_should_embargo = is_embargoed and not has_existing_public_confirmed

            # Fall back to grade_s_candidates for any missing paper metadata so papers rows never land blank
            cur.execute(
                "SELECT doi, pmid, title, journal, year, citations, impact_signals FROM grade_s_candidates WHERE pmcid = %s",
                (paper_id,),
            )
            gsc_row = cur.fetchone() or {}
            gsc_signals = gsc_row.get("impact_signals") if isinstance(gsc_row.get("impact_signals"), dict) else {}
            hit_breaking = False
            hit_pub_date = gsc_signals.get("breaking_published_date")
            if args.hit_id:
                cur.execute(
                    "SELECT source_metadata, evidence_json FROM scanner_hits WHERE id = %s",
                    (args.hit_id,),
                )
                hmeta_row = cur.fetchone() or {}
                hm = hmeta_row.get("source_metadata") if isinstance(hmeta_row.get("source_metadata"), dict) else {}
                he = hmeta_row.get("evidence_json") if isinstance(hmeta_row.get("evidence_json"), dict) else {}
                hit_breaking = bool(hm.get("breaking_flagship") or he.get("breaking_flagship"))
                hit_pub_date = hm.get("breaking_published_date") or he.get("published_date") or hit_pub_date
            is_breaking_finding = bool(hit_breaking or gsc_signals.get("breaking_flagship"))
            paper = dict(paper)
            if not (paper.get("title") or "").strip() and gsc_row.get("title"):
                paper["title"] = gsc_row["title"]
            if not (paper.get("title") or "").strip():
                try:
                    doi_q = (paper.get("doi") or gsc_row.get("doi") or "").strip()
                    if doi_q:
                        oa_key = os.environ.get("OPENALEX_API_KEY", "")
                        oa_hdr = {"Authorization": f"Bearer {oa_key}"} if oa_key else {}
                        req = urllib.request.Request(
                            f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(doi_q)}?select=title,display_name",
                            headers=oa_hdr,
                        )
                        with urllib.request.urlopen(req, timeout=5) as resp:
                            w = json.loads(resp.read().decode("utf-8"))
                            t = (w.get("title") or w.get("display_name") or "").strip()
                            if t:
                                paper["title"] = t
                    if not (paper.get("title") or "").strip() and str(paper_id).startswith("PMC"):
                        url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
                            {"query": f"PMCID:{paper_id}", "format": "json", "pageSize": 1, "resultType": "lite"}
                        )
                        with urllib.request.urlopen(url, timeout=5) as resp:
                            items = (json.loads(resp.read().decode("utf-8")).get("resultList") or {}).get("result") or []
                            if items and items[0].get("title"):
                                paper["title"] = str(items[0]["title"]).strip().rstrip(".")
                except Exception:
                    pass
            if not (paper.get("journal_canonical") or paper.get("journal_raw") or "").strip() and gsc_row.get("journal"):
                paper["journal_canonical"] = gsc_row["journal"]
            if not paper.get("doi") and gsc_row.get("doi"):
                paper["doi"] = gsc_row["doi"]
            if not paper.get("pmid") and gsc_row.get("pmid"):
                paper["pmid"] = gsc_row["pmid"]
            if not paper.get("year") and gsc_row.get("year"):
                paper["year"] = gsc_row["year"]
            if not paper.get("citations") and gsc_row.get("citations"):
                paper["citations"] = gsc_row["citations"]

            journal_canon = paper.get("journal_canonical") or paper.get("journal_raw") or ""
            venue_tier = normalize_venue_tier(paper.get("venue_tier"), journal_canon)
            authors_json = normalize_authors(paper.get("authors"))

            # Upsert papers row cleanly (omit generated column is_novel_discovery)
            cur.execute(
                """
                INSERT INTO papers (
                    pmcid, doi, pmid, title, authors, journal_raw, journal_canonical,
                    venue_tier, field_canonical, year, citations, url,
                    pubpeer_checked_at, pubpeer_url, pubpeer_comment_count, is_on_pubpeer,
                    is_retracted, has_correction, has_expression_of_concern,
                    notice_details, status, is_embargoed, embargo_reason, embargoed_at
                )
                VALUES (
                    %s, %s, %s, %s, %s::jsonb, %s, %s,
                    %s, %s, %s, %s, %s,
                    NOW(), %s, %s, %s,
                    %s, %s, %s,
                    %s::jsonb, 'audited', %s, %s, CASE WHEN %s THEN NOW() ELSE NULL END
                )
                ON CONFLICT (pmcid) DO UPDATE SET
                    doi = COALESCE(EXCLUDED.doi, papers.doi),
                    pmid = COALESCE(EXCLUDED.pmid, papers.pmid),
                    title = COALESCE(NULLIF(EXCLUDED.title, ''), papers.title),
                    journal_canonical = COALESCE(NULLIF(EXCLUDED.journal_canonical, ''), papers.journal_canonical),
                    year = COALESCE(EXCLUDED.year, papers.year),
                    citations = GREATEST(COALESCE(EXCLUDED.citations, 0), COALESCE(papers.citations, 0)),
                    url = COALESCE(NULLIF(EXCLUDED.url, ''), papers.url),
                    pubpeer_checked_at = NOW(),
                    pubpeer_url = COALESCE(EXCLUDED.pubpeer_url, papers.pubpeer_url),
                    pubpeer_comment_count = EXCLUDED.pubpeer_comment_count,
                    is_on_pubpeer = EXCLUDED.is_on_pubpeer,
                    is_retracted = EXCLUDED.is_retracted,
                    has_correction = EXCLUDED.has_correction,
                    has_expression_of_concern = EXCLUDED.has_expression_of_concern,
                    notice_details = COALESCE(EXCLUDED.notice_details, papers.notice_details),
                    is_embargoed = papers.is_embargoed OR EXCLUDED.is_embargoed,
                    embargo_reason = COALESCE(papers.embargo_reason, EXCLUDED.embargo_reason),
                    embargoed_at = COALESCE(papers.embargoed_at, EXCLUDED.embargoed_at),
                    updated_at = NOW()
                """,
                (
                    paper_id,
                    paper.get("doi"),
                    paper.get("pmid"),
                    paper.get("title") or "",
                    authors_json,
                    paper.get("journal_raw") or journal_canon,
                    journal_canon,
                    venue_tier,
                    paper.get("field_canonical") or "Biomedical Sciences",
                    paper.get("year"),
                    int(paper.get("citations") or 0),
                    paper.get("url") or (f"https://doi.org/{paper['doi']}" if paper.get("doi") else ""),
                    pp.get("url"),
                    int(pp.get("comment_count") or 0),
                    int(pp.get("comment_count") or 0) > 0,
                    bool(paper.get("is_retracted", False)),
                    bool(paper.get("has_correction", False)),
                    bool(paper.get("has_expression_of_concern", False)),
                    json.dumps(paper.get("notice_details") or {}),
                    paper_should_embargo,
                    embargo_reason if paper_should_embargo else None,
                    paper_should_embargo,
                ),
            )

            # Allocate finding_id and review_id atomically
            cur.execute("SELECT COALESCE(MAX(id), 0) + 1 AS next_id FROM findings")
            finding_id = int(cur.fetchone()["next_id"])
            cur.execute("SELECT COALESCE(MAX(id), 0) + 1 AS next_id FROM reviews")
            review_id = int(cur.fetchone()["next_id"])

            issue_type = payload["issue_type"].strip()
            if issue_type not in VALID_ISSUE_TYPES:
                issue_type = CANONICAL_CATEGORIES[category]

            vp = payload.get("visual_proofs") or []
            if not vp and isinstance(rb, dict):
                ic_vp = rb.get("image_compare")
                if isinstance(ic_vp, dict):
                    a_u = str(ic_vp.get("panel_a_url") or "").strip()
                    b_u = str(ic_vp.get("panel_b_url") or "").strip()
                    if a_u.startswith("https://") and b_u.startswith("https://"):
                        vp = [
                            {"url": a_u, "kind": "crop_a", "label": str(ic_vp.get("panel_a_label") or "Panel A")},
                            {"url": b_u, "kind": "crop_b", "label": str(ic_vp.get("panel_b_label") or "Panel B")},
                        ]

            s1_meta: dict[str, Any] = {"stage1_model": args.model, "stage1_family": model_family(args.model)}
            if is_breaking_finding:
                s1_meta["breaking_flagship"] = True
                if hit_pub_date:
                    s1_meta["breaking_published_date"] = str(hit_pub_date)
            if gap_info is not None:
                s1_meta["explainer_template_gap"] = gap_info
            # Omit generated columns has_visual_proof and search_tsv
            cur.execute(
                """
                INSERT INTO findings (
                    id, paper_id, auditor_agent, category_raw, category_canonical,
                    issue_type, conclusion_impact, initial_severity, effective_severity,
                    effective_verdict, initial_confidence, title, summary,
                    lay_title, lay_summary, lay_what_happened, lay_why_it_matters,
                    visual_proofs, evidence_json,
                    verification_script, verification_output, verification_sha256,
                    cross_model_verified, vlm_visual_verified, source_hit_id, source_metadata,
                    is_embargoed, embargo_reason, embargoed_at
                )
                VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    'under_review', %s, %s, %s,
                    %s, %s, %s, %s,
                    %s::jsonb, %s::jsonb,
                    %s, %s, %s,
                    FALSE, %s, %s, %s::jsonb,
                    %s, %s, CASE WHEN %s THEN NOW() ELSE NULL END
                )
                """,
                (
                    finding_id,
                    paper_id,
                    args.worker,
                    payload.get("category_raw") or payload["category_canonical"],
                    category,
                    issue_type,
                    impact,
                    sev,
                    sev,
                    float(payload.get("initial_confidence", 0.95)),
                    payload["title"].strip(),
                    payload["summary"].strip(),
                    payload["lay_title"].strip(),
                    payload["lay_summary"].strip(),
                    payload["lay_what_happened"].strip(),
                    payload["lay_why_it_matters"].strip(),
                    json.dumps(vp),
                    json.dumps(ev),
                    payload["verification_script"],
                    payload["verification_output"],
                    script_sha,
                    bool(payload.get("vlm_visual_verified", False)),
                    args.hit_id,
                    json.dumps(s1_meta),
                    is_embargoed,
                    embargo_reason,
                    is_embargoed,
                ),
            )

            counter_checks = dict(payload.get("counter_checks_json") or {})
            counter_checks["stage"] = 1
            counter_checks["model"] = args.model
            counter_checks["model_family"] = model_family(args.model)
            counter_checks["pubpeer_comments"] = int(pp.get("comment_count") or 0)
            counter_checks["pubpeer_pos_control"] = int(pp.get("positive_control_count") or 0)

            cur.execute(
                """
                INSERT INTO reviews (
                    id, finding_id, reviewer_agent, reviewer_model,
                    verdict, final_severity, rationale, counter_checks_json
                )
                VALUES (%s, %s, %s, %s, 'confirmed', %s, %s, %s::jsonb)
                """,
                (
                    review_id,
                    finding_id,
                    args.worker,
                    args.model,
                    sev,
                    payload["rationale"].strip(),
                    json.dumps(counter_checks),
                ),
            )

            if args.hit_id:
                cur.execute(
                    """
                    UPDATE scanner_hits
                    SET status = 'promoted',
                        source_metadata = COALESCE(source_metadata, '{}'::jsonb) || %s::jsonb
                    WHERE id = %s
                    """,
                    (json.dumps({"finding_id": finding_id, "promoted_by": args.worker}), args.hit_id),
                )
        conn.commit()

    if gap_info is not None:
        _log_template_gap(finding_id, paper_id, issue_type, payload["title"].strip(), gap_info)

    print(
        json.dumps(
            {
                "ok": True,
                "finding_id": finding_id,
                "review_id": review_id,
                "paper_id": paper_id,
                "verification_sha256": script_sha,
                "effective_verdict": "under_review",
                "is_embargoed": is_embargoed,
                "embargo_reason": embargo_reason,
                "nih_funding": nih_info,
            }
        )
    )
    return 0


def cmd_claim_s2(args: argparse.Namespace) -> int:
    claimer_family = model_family(args.model)
    lease_min = max(10, int(args.lease_minutes))
    private_scope = (getattr(args, "private_scope", "") or "").strip()
    scope_clause = (
        "AND f.is_embargoed = TRUE AND COALESCE(f.embargo_reason, '') LIKE 'private_biotech%%'"
        if private_scope == "public_biotech"
        else "AND NOT (f.is_embargoed = TRUE AND COALESCE(f.embargo_reason, '') LIKE 'private_biotech%%')"
    )

    with connect() as conn:
        with conn.cursor() as cur:
            # Find 1 eligible under_review finding whose Stage-1 reviewer belongs to a DIFFERENT model family.
            cur.execute(
                f"""
                WITH eligible AS (
                    SELECT f.id,
                           f.effective_severity,
                           COALESCE(p.journal_canonical, '') AS journal,
                           COALESCE(p.citations, 0) AS cites,
                           (SELECT r.reviewer_model FROM reviews r WHERE r.finding_id = f.id ORDER BY r.id ASC LIMIT 1) AS s1_model,
                           (SELECT r.reviewer_agent FROM reviews r WHERE r.finding_id = f.id ORDER BY r.id ASC LIMIT 1) AS s1_agent,
                           (SELECT COUNT(*) FROM reviews r WHERE r.finding_id = f.id) AS n_reviews
                    FROM findings f
                    LEFT JOIN papers p ON p.pmcid = f.paper_id
                    WHERE f.effective_verdict = 'under_review'
                      AND f.cross_model_verified = FALSE
                      {scope_clause}
                      AND (
                          (f.source_metadata->'s2_lease'->>'claimed_at') IS NULL
                          OR (f.source_metadata->'s2_lease'->>'claimed_at')::timestamptz < NOW() - (%s * INTERVAL '1 minute')
                      )
                    ORDER BY
                        COALESCE((f.source_metadata->>'breaking_flagship')::boolean, FALSE) DESC,
                        CASE
                            WHEN f.issue_type IN ('unexplained_image_duplication', 'image_duplication')
                                 OR f.has_image_compare
                                 OR EXISTS (
                                     SELECT 1 FROM scanner_hits sh
                                     WHERE sh.id = f.source_hit_id
                                       AND (sh.scanner_name LIKE 'batch_v21/%%' OR sh.scanner_name = ANY(%s))
                                 )
                            THEN 0 ELSE 1
                        END,
                        CASE WHEN {prestigious_sql("p.journal_canonical")} THEN 1 ELSE 2 END,
                        CASE f.effective_severity WHEN 'critical' THEN 1 WHEN 'high' THEN 2 ELSE 3 END,
                        COALESCE(p.citations, 0) DESC,
                        f.id DESC
                    FOR UPDATE OF f SKIP LOCKED
                    LIMIT 40
                )
                SELECT id, s1_model, s1_agent, n_reviews
                FROM eligible
                """,
                (lease_min, list(IMAGE_PRIORITY_RULES), PRESTIGIOUS_KEYS),
            )
            picked_id = None
            picked_s1_model = None
            require_diff_family = bool(getattr(args, "require_different_family", False))
            for row in cur.fetchall():
                if int(row["n_reviews"]) != 1:
                    continue
                if row["s1_agent"] == args.worker:
                    continue
                if require_diff_family and model_family(row["s1_model"]) == claimer_family:
                    continue
                picked_id = int(row["id"])
                picked_s1_model = row["s1_model"]
                break

            if picked_id is None:
                print(json.dumps({"worker": args.worker, "claimed": None}))
                return 0

            lease = {
                "worker": args.worker,
                "model": args.model,
                "family": claimer_family,
                "claimed_at": datetime.now(timezone.utc).isoformat(),
            }
            cur.execute(
                """
                UPDATE findings
                SET source_metadata = COALESCE(source_metadata, '{}'::jsonb) || jsonb_build_object('s2_lease', %s::jsonb)
                WHERE id = %s
                """,
                (json.dumps(lease), picked_id),
            )

            cur.execute(
                """
                SELECT f.id, f.paper_id, f.auditor_agent, f.category_canonical, f.issue_type,
                       f.conclusion_impact, f.initial_severity, f.effective_severity,
                       f.title, f.summary, f.lay_title, f.lay_summary,
                       f.lay_what_happened, f.lay_why_it_matters,
                       f.visual_proofs, f.evidence_json, f.verification_script,
                       f.verification_output, f.verification_sha256,
                       p.doi, p.pmid, p.title AS paper_title, p.journal_canonical,
                       p.year, p.citations, p.url, p.pubpeer_comment_count,
                       p.has_correction, p.is_retracted, p.notice_details,
                       g.s3_bucket, g.s3_key,
                       g.impact_signals->>'staged_gcs_prefix' AS staged_gcs_prefix,
                       g.impact_signals->>'staged_local_dir' AS staged_local_dir
                FROM findings f
                LEFT JOIN papers p ON p.pmcid = f.paper_id
                LEFT JOIN grade_s_candidates g ON g.pmcid = f.paper_id
                WHERE f.id = %s
                """,
                (picked_id,),
            )
            finding = dict(cur.fetchone())
            cur.execute(
                "SELECT id, reviewer_agent, reviewer_model, verdict, final_severity, rationale, counter_checks_json FROM reviews WHERE finding_id = %s ORDER BY id ASC",
                (picked_id,),
            )
            finding["stage1_reviews"] = [dict(r) for r in cur.fetchall()]
            finding["stage1_model"] = picked_s1_model
            finding["stage1_family"] = model_family(picked_s1_model)
            finding["is_prestigious_venue"] = journal_key(finding.get("journal_canonical")) in PRESTIGIOUS_KEYS
        conn.commit()

    print(json.dumps({"worker": args.worker, "claimed": finding}, default=str))
    return 0


def cmd_commit_s2(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.payload).read_text(encoding="utf-8"))
    verdict = (payload.get("verdict") or "").strip().lower()
    final_sev = (payload.get("final_severity") or "").strip().lower()
    impact = (payload.get("conclusion_impact") or "").strip()
    rationale = (payload.get("rationale") or "").strip()

    errors: list[str] = []
    if verdict not in VALID_S2_VERDICTS:
        errors.append(f"verdict must be one of {sorted(VALID_S2_VERDICTS)}, got {verdict!r}")
    if final_sev not in VALID_SEVERITIES:
        errors.append(f"final_severity must be one of {sorted(VALID_SEVERITIES)}, got {final_sev!r}")
    if verdict == "confirmed" and impact not in VALID_IMPACTS:
        errors.append(f"conclusion_impact must be one of {sorted(VALID_IMPACTS)}, got {impact!r}")
    if len(rationale) < 40:
        errors.append("rationale must be >= 40 characters documenting independent verification")

    # Optional copy / evidence / script updates
    updates = payload.get("finding_updates") or {}
    if updates:
        errors.extend(lint_copy(updates))
        ev_upd = updates.get("evidence_json")
        if isinstance(ev_upd, dict):
            rb_upd = ev_upd.get("reader_brief")
            if "explainer_spec" in ev_upd and ev_upd["explainer_spec"] is not None and isinstance(rb_upd, dict):
                rb_upd.setdefault("explainer_spec", ev_upd.pop("explainer_spec"))
            if "reader_brief" in ev_upd:
                errors.extend(validate_reader_brief(rb_upd))
            spec_upd = (rb_upd.get("explainer_spec") if isinstance(rb_upd, dict) else None) or ev_upd.get("explainer_spec")
            if spec_upd is not None:
                py_errs = validate_explainer_spec(spec_upd)
                errors.extend(f"python explainer_spec: {e}" for e in py_errs)
                if not py_errs:
                    errors.extend(validate_explainer_bun(spec_upd))

    if errors:
        print(json.dumps({"ok": False, "errors": errors}, indent=2))
        return 2

    s2_family = model_family(args.model)

    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(99001)")

            cur.execute(
                """
                SELECT f.id, f.paper_id, f.category_canonical, f.issue_type, f.effective_verdict, f.cross_model_verified,
                       f.title, f.verification_script, f.verification_sha256, f.evidence_json, f.source_metadata,
                       f.has_visual_proof, f.has_catalog_explainer,
                       f.is_embargoed, f.embargo_reason, p.pmid, p.doi, p.is_embargoed AS paper_embargoed
                FROM findings f
                LEFT JOIN papers p ON p.pmcid = f.paper_id
                WHERE f.id = %s FOR UPDATE OF f
                """,
                (args.finding_id,),
            )
            f_row = cur.fetchone()
            if not f_row:
                print(json.dumps({"ok": False, "errors": [f"finding {args.finding_id} not found"]}))
                return 2
            if f_row["effective_verdict"] != "under_review":
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "errors": [f"finding {args.finding_id} already {f_row['effective_verdict']}"],
                        }
                    )
                )
                return 2

            cur.execute(
                "SELECT id, reviewer_agent, reviewer_model FROM reviews WHERE finding_id = %s ORDER BY id ASC",
                (args.finding_id,),
            )
            revs = cur.fetchall()
            if len(revs) != 1:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "errors": [f"finding {args.finding_id} has {len(revs)} review rows (expected 1)"],
                        }
                    )
                )
                return 2

            s1_family = model_family(revs[0]["reviewer_model"])
            if revs[0]["reviewer_agent"] == args.worker:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "errors": [f"self-review violation: worker {args.worker!r} cannot verify its own Stage-1 finding"],
                        }
                    )
                )
                return 2
            if getattr(args, "require_different_family", False) and s1_family == s2_family:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "errors": [
                                f"cross-model violation: stage1={revs[0]['reviewer_model']} ({s1_family}) "
                                f"== stage2={args.model} ({s2_family})"
                            ],
                        }
                    )
                )
                return 2

            try:
                category = normalize_category(updates.get("category_canonical", f_row["category_canonical"]))
            except ValueError as exc:
                print(json.dumps({"ok": False, "errors": [str(exc)]}))
                return 2

            # Validate existing explainer_spec + script sha256 if confirming without replacement
            final_script = updates.get("verification_script") or f_row["verification_script"] or ""
            final_sha = compute_script_sha256(final_script) if final_script else f_row["verification_sha256"]

            merged_ev = dict(f_row["evidence_json"] or {})
            if isinstance(updates.get("evidence_json"), dict):
                merged_ev.update(updates["evidence_json"])
            merged_rb = merged_ev.get("reader_brief") if isinstance(merged_ev.get("reader_brief"), dict) else {}
            ic_mutated = False
            if verdict == "confirmed":
                scope_tone = (merged_rb.get("scope_tone") or "").strip().lower()
                if final_sev == "critical" and scope_tone in ("amber", "teal"):
                    print(
                        json.dumps(
                            {
                                "ok": False,
                                "errors": [
                                    f"critical severity cannot use non-central scope_tone={scope_tone!r}; "
                                    "update reader_brief.scope_tone to 'crimson' if central or calibrate final_severity to 'high'"
                                ],
                            }
                        )
                    )
                    return 2
                if final_sev == "high" and scope_tone == "teal":
                    print(
                        json.dumps(
                            {
                                "ok": False,
                                "errors": [
                                    "high severity cannot use scope_tone='teal'; "
                                    "update reader_brief.scope_tone or calibrate final_severity"
                                ],
                            }
                        )
                    )
                    return 2
                if final_sev == "critical" and impact in ("minor_reporting_error", "unknown"):
                    print(
                        json.dumps(
                            {
                                "ok": False,
                                "errors": [f"critical severity cannot use conclusion_impact={impact!r}"],
                            }
                        )
                    )
                    return 2
                spec_chk = merged_rb.get("explainer_spec") or merged_ev.get("explainer_spec")
                is_image_reuse = (
                    category == "image_duplication"
                    or f_row["issue_type"] == "unexplained_image_duplication"
                    or (isinstance(spec_chk, dict) and spec_chk.get("kind") == "paired_crops")
                )
                if merged_rb.get("image_compare") is not None:
                    ic_mutated, align_errs = ensure_image_compare_align(
                        merged_rb, require_align=is_image_reuse
                    )
                    if align_errs:
                        print(json.dumps({"ok": False, "errors": align_errs}))
                        return 2
                s2_gap, s2_gap_errs = _parse_template_gap(
                    payload.get("explainer_template_gap") or updates.get("explainer_template_gap"),
                    worker=args.worker,
                    model=args.model,
                )
                if s2_gap_errs:
                    print(json.dumps({"ok": False, "errors": s2_gap_errs}))
                    return 2
                existing_meta = f_row["source_metadata"] if isinstance(f_row["source_metadata"], dict) else {}
                has_gap_flag = s2_gap is not None or bool(existing_meta.get("explainer_template_gap"))
                if spec_chk is not None:
                    py_errs = validate_explainer_spec(spec_chk)
                    if py_errs:
                        print(json.dumps({"ok": False, "errors": [f"existing explainer_spec invalid: {e}" for e in py_errs]}))
                        return 2
                    bun_errs = validate_explainer_bun(spec_chk)
                    if bun_errs:
                        print(json.dumps({"ok": False, "errors": bun_errs}))
                        return 2
                    fit_errs = validate_explainer_fit(updates.get("issue_type") or f_row["issue_type"] or "", spec_chk)
                    if fit_errs:
                        print(json.dumps({"ok": False, "errors": fit_errs}))
                        return 2
                will_have_explainer = (
                    spec_chk is not None
                    or bool(f_row["has_visual_proof"])
                    or bool(f_row["has_catalog_explainer"])
                )
                is_public_headline = (
                    final_sev in ("critical", "high")
                    and (f_row["issue_type"] or "") != "legacy_cell_line"
                    and not bool(f_row["is_embargoed"] or f_row["paper_embargoed"])
                )
                if (
                    is_public_headline
                    and not will_have_explainer
                    and not has_gap_flag
                    and not getattr(args, "allow_no_explainer", False)
                ):
                    print(
                        json.dumps(
                            {
                                "ok": False,
                                "errors": [
                                    "public critical/high confirmation requires reader_brief.explainer_spec "
                                    "(build via scripts/explainer_spec_builder.py), visual proof, OR "
                                    "explainer_template_gap: {\"reason\": ..., \"suggested_template\": ...} when no template fits"
                                ],
                            }
                        )
                    )
                    return 2
            else:
                s2_gap = None

            cur.execute("SELECT COALESCE(MAX(id), 0) + 1 AS next_id FROM reviews")
            review_id = int(cur.fetchone()["next_id"])

            cc = dict(payload.get("counter_checks_json") or {})
            cc["stage"] = 2
            cc["model"] = args.model
            cc["model_family"] = s2_family
            cc["stage1_family"] = s1_family
            cc["same_model_adversarial"] = s1_family == s2_family

            cur.execute(
                """
                INSERT INTO reviews (
                    id, finding_id, reviewer_agent, reviewer_model,
                    verdict, final_severity, rationale, counter_checks_json
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                """,
                (
                    review_id,
                    args.finding_id,
                    args.worker,
                    args.model,
                    verdict,
                    final_sev,
                    rationale,
                    json.dumps(cc),
                ),
            )

            meta_expr = "COALESCE(source_metadata, '{}'::jsonb) - 's2_lease'"
            set_parts = [
                "effective_verdict = %s",
                "effective_severity = %s",
                "cross_model_verified = TRUE",
                "verification_sha256 = %s",
                "category_canonical = %s",
                f"source_metadata = {meta_expr}" + (" || jsonb_build_object('explainer_template_gap', %s::jsonb)" if s2_gap is not None else ""),
                "updated_at = NOW()",
            ]
            set_vals: list[Any] = [verdict, final_sev, final_sha, category]
            if s2_gap is not None:
                set_vals.append(json.dumps(s2_gap))

            # Defense-in-depth NIH embargo guard on confirmation.
            s2_embargo = bool(f_row["is_embargoed"] or f_row["paper_embargoed"])
            s2_embargo_reason = f_row["embargo_reason"]
            if (
                verdict == "confirmed"
                and not s2_embargo
                and not getattr(args, "allow_nih_public", False)
                and not getattr(args, "no_nih_check", False)
            ):
                nih_chk = check_nih_funding(
                    pmid=f_row["pmid"],
                    doi=f_row["doi"],
                    pmcid=f_row["paper_id"] if str(f_row["paper_id"]).startswith("PMC") else None,
                )
                if nih_chk["is_nih_funded"]:
                    s2_embargo = True
                    s2_embargo_reason = "nih_funded:" + ",".join(nih_chk["grants"][:6])
            uploaded = not s2_embargo and publish_inline_crops(merged_rb.get("image_compare"))
            if uploaded or ic_mutated:
                updates["evidence_json"] = merged_ev
            if s2_embargo and not f_row["is_embargoed"]:
                set_parts.append("is_embargoed = TRUE")
                set_parts.append("embargo_reason = COALESCE(embargo_reason, %s)")
                set_parts.append("embargoed_at = COALESCE(embargoed_at, NOW())")
                set_vals.append(s2_embargo_reason or "nih_funded")

            if impact:
                set_parts.append("conclusion_impact = %s")
                set_vals.append(impact)

            for col in (
                "title",
                "summary",
                "lay_title",
                "lay_summary",
                "lay_what_happened",
                "lay_why_it_matters",
                "verification_script",
                "verification_output",
            ):
                if col in updates and isinstance(updates[col], str) and updates[col].strip():
                    set_parts.append(f"{col} = %s")
                    set_vals.append(updates[col])

            if isinstance(updates.get("evidence_json"), dict):
                set_parts.append("evidence_json = COALESCE(evidence_json, '{}'::jsonb) || %s::jsonb")
                set_vals.append(json.dumps(updates["evidence_json"]))

            if not f_row["has_visual_proof"] and isinstance(merged_rb.get("image_compare"), dict):
                ic_s2 = merged_rb["image_compare"]
                a_u = str(ic_s2.get("panel_a_url") or "").strip()
                b_u = str(ic_s2.get("panel_b_url") or "").strip()
                if a_u.startswith("https://") and b_u.startswith("https://"):
                    vp_s2 = [
                        {"url": a_u, "kind": "crop_a", "label": str(ic_s2.get("panel_a_label") or "Panel A")},
                        {"url": b_u, "kind": "crop_b", "label": str(ic_s2.get("panel_b_label") or "Panel B")},
                    ]
                    set_parts.append("visual_proofs = %s::jsonb")
                    set_vals.append(json.dumps(vp_s2))

            set_vals.append(args.finding_id)
            cur.execute(f"UPDATE findings SET {', '.join(set_parts)} WHERE id = %s", set_vals)

            # Optional papers updates (citations, pubpeer, notices)
            p_upd = payload.get("paper_updates") or {}
            if isinstance(p_upd, dict) and p_upd:
                p_parts = ["updated_at = NOW()"]
                p_vals: list[Any] = []
                for col in ("citations", "pubpeer_comment_count", "is_on_pubpeer", "is_retracted", "has_correction", "has_expression_of_concern", "pubpeer_url"):
                    if col in p_upd:
                        p_parts.append(f"{col} = %s")
                        p_vals.append(p_upd[col])
                if "notice_details" in p_upd and isinstance(p_upd["notice_details"], dict):
                    p_parts.append("notice_details = COALESCE(notice_details, '{}'::jsonb) || %s::jsonb")
                    p_vals.append(json.dumps(p_upd["notice_details"]))
                if "pubpeer_comment_count" in p_upd:
                    p_parts.append("pubpeer_checked_at = NOW()")
                p_vals.append(f_row["paper_id"])
                cur.execute(f"UPDATE papers SET {', '.join(p_parts)} WHERE pmcid = %s", p_vals)

        conn.commit()

    if s2_gap is not None:
        _log_template_gap(args.finding_id, str(f_row["paper_id"]), str(f_row["issue_type"] or ""), str(f_row["title"] or ""), s2_gap)

    # Fresh-connection readback check
    with connect() as conn2:
        with conn2.cursor() as cur2:
            cur2.execute(
                """
                SELECT f.id, f.effective_verdict, f.effective_severity, f.cross_model_verified,
                       f.is_embargoed, f.embargo_reason, f.has_explainer,
                       (SELECT COUNT(*) FROM reviews r WHERE r.finding_id = f.id) AS n_reviews
                FROM findings f WHERE f.id = %s
                """,
                (args.finding_id,),
            )
            rb = dict(cur2.fetchone())

    print(json.dumps({"ok": True, "review_id": review_id, "readback": rb}, default=str))
    return 0


def cmd_archive_zero_tp(args: argparse.Namespace) -> int:
    with connect() as conn:
        with conn.cursor() as cur:
            if args.dry_run:
                cur.execute(
                    """
                    SELECT scanner_name, COUNT(*) AS n
                    FROM scanner_hits
                    WHERE status = 'new' AND scanner_name = ANY(%s)
                    GROUP BY 1 ORDER BY 2 DESC
                    """,
                    (list(ZERO_TP_RULES),),
                )
                rows = [dict(r) for r in cur.fetchall()]
                print(json.dumps({"dry_run": True, "total": sum(r["n"] for r in rows), "by_rule": rows}))
                return 0
            cur.execute(
                """
                UPDATE scanner_hits
                SET status = 'dismissed',
                    source_metadata = COALESCE(source_metadata, '{}'::jsonb) || %s::jsonb
                WHERE status = 'new' AND scanner_name = ANY(%s)
                """,
                (
                    json.dumps(
                        {
                            "dismiss_reason": "zero_tp_rule_archived",
                            "dismissed_by": "audit_queue_cli/archive-zero-tp",
                            "dismissed_at": datetime.now(timezone.utc).isoformat(),
                        }
                    ),
                    list(ZERO_TP_RULES),
                ),
            )
            n = cur.rowcount
        conn.commit()
    print(json.dumps({"ok": True, "archived_zero_tp_hits": n}))
    return 0


def cmd_retire_rule(args: argparse.Namespace) -> int:
    rule_name = args.rule_name.strip()
    if not rule_name:
        print(json.dumps({"ok": False, "error": "rule_name must be non-empty"}))
        return 2
    in_registry = rule_name in RETIRED_RULES
    note = (getattr(args, "note", "") or "").strip()

    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*) AS n
                FROM scanner_hits
                WHERE status = 'new' AND scanner_name = %s
                """,
                (rule_name,),
            )
            pending_n = int(cur.fetchone()["n"])
            if not args.apply:
                payload: dict[str, Any] = {
                    "ok": True,
                    "dry_run": True,
                    "rule_name": rule_name,
                    "in_retired_registry": in_registry,
                    "pending_new_hits": pending_n,
                    "dismissed_hits": 0,
                }
                if not in_registry:
                    payload["registry_hint"] = (
                        f"Add {rule_name!r} to RETIRED_RULES in scripts/audit_queue_cli.py "
                        "to keep future hits excluded from Stage-1 claims."
                    )
                print(json.dumps(payload, indent=2))
                return 0

            meta_patch: dict[str, Any] = {
                "dismiss_reason": "rule_retired",
                "dismissed_by": "audit_queue_cli/retire-rule",
                "dismissed_at": datetime.now(timezone.utc).isoformat(),
            }
            if note:
                meta_patch["retire_note"] = note
            cur.execute(
                """
                UPDATE scanner_hits
                SET status = 'dismissed',
                    source_metadata = COALESCE(source_metadata, '{}'::jsonb) || %s::jsonb
                WHERE status = 'new' AND scanner_name = %s
                """,
                (json.dumps(meta_patch), rule_name),
            )
            dismissed_n = cur.rowcount
        conn.commit()

    payload = {
        "ok": True,
        "dry_run": False,
        "rule_name": rule_name,
        "in_retired_registry": in_registry,
        "pending_new_hits": pending_n,
        "dismissed_hits": dismissed_n,
    }
    if not in_registry:
        payload["registry_hint"] = (
            f"Add {rule_name!r} to RETIRED_RULES in scripts/audit_queue_cli.py "
            "to keep future hits excluded from Stage-1 claims."
        )
    print(json.dumps(payload, indent=2))
    return 0


def cmd_rule_repair_queue(args: argparse.Namespace) -> int:
    state_dir = Path(getattr(args, "state_dir", "") or (REPO_ROOT / "data_tmp" / "rule_repair"))
    tickets_dir = state_dir / "tickets"
    tickets_by_rule: dict[str, dict[str, Any]] = {}
    if tickets_dir.is_dir():
        for path in sorted(tickets_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                rname = str(data.get("rule_name") or "").strip()
                if rname:
                    tickets_by_rule[rname] = {**data, "_ticket_path": str(path)}
            except (OSError, json.JSONDecodeError):
                continue

    with connect() as conn:
        hard_q, soft_q = _quarantine_tiers(conn)
        quarantined = {**hard_q, **soft_q}
        pending = {
            r["scanner_name"]: int(r["n"])
            for r in conn.execute(
                "SELECT scanner_name, COUNT(*) AS n FROM scanner_hits WHERE status = 'new' AND NOT is_private GROUP BY 1"
            )
        }

    rows: list[dict[str, Any]] = []
    for name, q in quarantined.items():
        ticket = tickets_by_rule.get(name) or {}
        rows.append(
            {
                "scanner_name": name,
                "quarantine_tier": q["quarantine_tier"],
                "reason": q["reason"],
                "reviewed": int(q["reviewed"]),
                "promoted": int(q["promoted"]),
                "reviewed_14d": int(q["reviewed_14d"]),
                "promoted_14d": int(q["promoted_14d"]),
                "confirmed": int(q["confirmed"]),
                "pending_new": pending.get(name, 0),
                "repair_state": ticket.get("state") or "untracked",
                "attempt_count": int(ticket.get("attempt_count", 0)),
                "max_attempts": int(ticket.get("max_attempts", 2)),
                "escalation_reason": ticket.get("escalation_reason"),
                "ticket_path": ticket.get("_ticket_path"),
            }
        )
    rows.sort(key=lambda r: (-r["pending_new"], 0 if r["quarantine_tier"] == "hard" else 1, -r["reviewed_14d"], r["scanner_name"]))

    if args.json:
        print(json.dumps({"count": len(rows), "rules": rows}, indent=2))
        return 0

    if not rows:
        print("No quarantined rules in repair queue.")
        return 0

    width = max([len("Rule"), *(len(r["scanner_name"]) for r in rows)])
    print(f"{'Rule':<{width}}  {'Tier':6}  {'Repair State':20}  {'Attempts':8}  {'14d yield':>18}  {'Confirmed':>9}  {'Pending':>7}  Reason")
    for r in rows:
        recent = _yield_text(r["promoted_14d"], r["reviewed_14d"])
        att = f"{r['attempt_count']}/{r['max_attempts']}"
        print(
            f"{r['scanner_name']:<{width}}  {r['quarantine_tier']:6}  {r['repair_state']:20}  {att:8}  "
            f"{recent:>18}  {r['confirmed']:9}  {r['pending_new']:7}  {r['reason'] or ''}"
        )
    return 0


def cmd_embargo(args: argparse.Namespace) -> int:
    if not args.finding_id and not args.paper_id:
        print(json.dumps({"ok": False, "error": "Provide --finding-id or --paper-id"}))
        return 2
    flag = not bool(args.lift)
    reason = (args.reason or "").strip() or None
    if flag and not reason:
        print(json.dumps({"ok": False, "error": "--reason is required when embargoing"}))
        return 2

    with connect() as conn:
        with conn.cursor() as cur:
            updated_papers = 0
            updated_findings = 0
            if args.paper_id:
                if flag:
                    cur.execute(
                        """
                        UPDATE papers
                        SET is_embargoed = TRUE, embargo_reason = %s,
                            embargoed_at = COALESCE(embargoed_at, NOW()), updated_at = NOW()
                        WHERE pmcid = %s
                        """,
                        (reason, args.paper_id),
                    )
                    updated_papers = cur.rowcount
                    cur.execute(
                        """
                        UPDATE findings
                        SET is_embargoed = TRUE, embargo_reason = COALESCE(embargo_reason, %s),
                            embargoed_at = COALESCE(embargoed_at, NOW()), updated_at = NOW()
                        WHERE paper_id = %s
                        """,
                        (reason, args.paper_id),
                    )
                    updated_findings = cur.rowcount
                else:
                    cur.execute(
                        """
                        UPDATE papers
                        SET is_embargoed = FALSE, embargo_reason = NULL, embargoed_at = NULL, updated_at = NOW()
                        WHERE pmcid = %s
                        """,
                        (args.paper_id,),
                    )
                    updated_papers = cur.rowcount
                    cur.execute(
                        """
                        UPDATE findings
                        SET is_embargoed = FALSE, embargo_reason = NULL, embargoed_at = NULL, updated_at = NOW()
                        WHERE paper_id = %s
                        """,
                        (args.paper_id,),
                    )
                    updated_findings = cur.rowcount
            if args.finding_id:
                if flag:
                    cur.execute(
                        """
                        UPDATE findings
                        SET is_embargoed = TRUE, embargo_reason = %s,
                            embargoed_at = COALESCE(embargoed_at, NOW()), updated_at = NOW()
                        WHERE id = %s
                        """,
                        (reason, args.finding_id),
                    )
                else:
                    cur.execute(
                        """
                        UPDATE findings
                        SET is_embargoed = FALSE, embargo_reason = NULL, embargoed_at = NULL, updated_at = NOW()
                        WHERE id = %s
                        """,
                        (args.finding_id,),
                    )
                updated_findings += cur.rowcount
        conn.commit()
    print(
        json.dumps(
            {
                "ok": True,
                "is_embargoed": flag,
                "reason": reason if flag else None,
                "updated_papers": updated_papers,
                "updated_findings": updated_findings,
            }
        )
    )
    return 0


def cmd_claim_explainer(args: argparse.Namespace) -> int:
    """Atomically lease one confirmed public high/critical finding missing an explainer_spec."""
    with connect() as conn:
        with conn.cursor() as cur:
            # Release expired explainer leases
            cur.execute(
                """
                UPDATE findings
                SET source_metadata = source_metadata - 'explainer_lease'
                WHERE (source_metadata->'explainer_lease'->>'claimed_at') IS NOT NULL
                  AND (source_metadata->'explainer_lease'->>'claimed_at')::timestamptz
                      < NOW() - make_interval(mins => %s)
                """,
                (args.lease_minutes,),
            )

            cur.execute(
                """
                WITH picked AS (
                    SELECT f.id
                    FROM findings f
                    JOIN papers p ON p.pmcid = f.paper_id
                    WHERE f.effective_verdict = 'confirmed'
                      AND f.effective_severity IN ('critical', 'high')
                      AND f.issue_type <> 'legacy_cell_line'
                      AND NOT COALESCE(f.is_embargoed, FALSE)
                      AND NOT f.has_explainer
                      AND (f.source_metadata->'explainer_lease'->>'claimed_at') IS NULL
                      AND (f.source_metadata->'explainer_skip'->>'reason') IS NULL
                      AND (f.source_metadata->'explainer_template_gap'->>'reason') IS NULL
                      AND (
                          f.issue_type <> 'unexplained_image_duplication'
                          OR (
                              COALESCE(f.evidence_json->'reader_brief'->'image_compare'->>'panel_a_url', '') <> ''
                              AND COALESCE(f.evidence_json->'reader_brief'->'image_compare'->>'panel_b_url', '') <> ''
                          )
                      )
                    ORDER BY (f.issue_type IN ('unexplained_image_duplication', 'image_duplication') OR f.has_image_compare) DESC,
                             f.cross_model_verified DESC,
                             (f.effective_severity = 'critical') DESC,
                             COALESCE(p.citations, 0) DESC,
                             f.id DESC
                    FOR UPDATE OF f SKIP LOCKED
                    LIMIT 1
                )
                UPDATE findings f
                SET source_metadata = COALESCE(f.source_metadata, '{}'::jsonb) || %s::jsonb
                FROM picked
                WHERE f.id = picked.id
                RETURNING f.id, f.paper_id, f.category_canonical, f.issue_type,
                          f.effective_severity, f.conclusion_impact, f.title, f.summary,
                          f.lay_title, f.lay_summary, f.lay_what_happened, f.lay_why_it_matters,
                          f.verification_script, f.verification_output, f.evidence_json
                """,
                (
                    json.dumps(
                        {
                            "explainer_lease": {
                                "worker": args.worker,
                                "claimed_at": datetime.now(timezone.utc).isoformat(),
                            }
                        }
                    ),
                ),
            )
            row = cur.fetchone()
            claimed = dict(row) if row else None
            if claimed:
                cur.execute(
                    """
                    SELECT pmcid, doi, pmid, title, authors, journal_canonical, year, citations, url
                    FROM papers
                    WHERE pmcid = %s
                    """,
                    (claimed["paper_id"],),
                )
                paper = cur.fetchone()
                if paper:
                    claimed["paper"] = dict(paper)
        conn.commit()
    print(json.dumps({"worker": args.worker, "claimed": claimed}, default=str))
    return 0


def cmd_commit_explainer(args: argparse.Namespace) -> int:
    """Validate and save reader_brief.explainer_spec onto an existing confirmed finding."""
    payload = json.loads(Path(args.payload).read_text(encoding="utf-8"))
    spec = payload.get("explainer_spec") if isinstance(payload, dict) and "explainer_spec" in payload else payload
    if not isinstance(spec, dict):
        print(json.dumps({"ok": False, "errors": ["payload must contain an explainer_spec JSON object"]}))
        return 2

    errors: list[str] = []
    errors.extend(validate_explainer_spec(spec))
    if not errors:
        errors.extend(validate_explainer_bun(spec))
    errors.extend(lint_copy({"evidence_json": {"explainer_spec": spec}}))
    if errors:
        print(json.dumps({"ok": False, "errors": errors}))
        return 2

    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT f.issue_type, f.evidence_json->'reader_brief' AS rb, f.is_embargoed OR p.is_embargoed AS embargoed
                   FROM findings f JOIN papers p ON p.pmcid = f.paper_id
                   WHERE f.id = %s FOR UPDATE OF f""",
                (args.finding_id,),
            )
            frow = cur.fetchone()
            if not frow:
                print(json.dumps({"ok": False, "errors": [f"finding {args.finding_id} not found"]}))
                return 2
            fit_errs = validate_explainer_fit(frow["issue_type"] or "", spec)
            if fit_errs:
                print(json.dumps({"ok": False, "errors": fit_errs}))
                return 2
            rb = frow["rb"] if isinstance(frow["rb"], dict) else {}
            if spec.get("kind") == "paired_crops":
                _, align_errs = ensure_image_compare_align(rb, require_align=True)
                if align_errs:
                    print(json.dumps({"ok": False, "errors": align_errs}))
                    return 2
            if not frow["embargoed"]:
                publish_inline_crops(rb.get("image_compare"))
            rb["explainer_spec"] = spec
            cur.execute(
                """
                UPDATE findings
                SET evidence_json = jsonb_set(COALESCE(evidence_json, '{}'::jsonb), '{reader_brief}', %s::jsonb),
                    source_metadata = (COALESCE(source_metadata, '{}'::jsonb) - 'explainer_lease' - 'explainer_skip')
                                      || %s::jsonb,
                    updated_at = NOW()
                WHERE id = %s
                RETURNING id, has_explainer, (evidence_json->'reader_brief'->'explainer_spec'->>'kind') AS kind
                """,
                (
                    json.dumps(rb),
                    json.dumps(
                        {
                            "explainer_backfill": {
                                "worker": args.worker,
                                "model": args.model,
                                "saved_at": datetime.now(timezone.utc).isoformat(),
                            }
                        }
                    ),
                    args.finding_id,
                ),
            )
            row = cur.fetchone()
            if not row:
                print(json.dumps({"ok": False, "errors": [f"finding {args.finding_id} not found"]}))
                return 2
        conn.commit()
    print(json.dumps({"ok": True, "finding": dict(row)}, default=str))
    return 0


def cmd_skip_explainer(args: argparse.Namespace) -> int:
    """Release an explainer lease and mark finding skipped / template-gap if no valid data explainer can be built."""
    gap = {
        "reason": args.reason,
        "suggested_template": getattr(args, "suggested_template", "") or "",
        "flagged_by": args.worker,
        "model": "",
        "flagged_at": datetime.now(timezone.utc).isoformat(),
    }
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE findings
                SET source_metadata = (COALESCE(source_metadata, '{}'::jsonb) - 'explainer_lease')
                                      || %s::jsonb
                WHERE id = %s
                RETURNING id, paper_id, issue_type, title
                """,
                (
                    json.dumps(
                        {
                            "explainer_skip": {
                                "worker": args.worker,
                                "reason": args.reason,
                                "skipped_at": gap["flagged_at"],
                            },
                            "explainer_template_gap": gap,
                        }
                    ),
                    args.finding_id,
                ),
            )
            row = cur.fetchone()
            if not row:
                print(json.dumps({"ok": False, "errors": [f"finding {args.finding_id} not found"]}))
                return 2
        conn.commit()
    _log_template_gap(int(row["id"]), str(row["paper_id"]), str(row["issue_type"] or ""), str(row["title"] or ""), gap)
    print(json.dumps({"ok": True, "skipped": args.finding_id, "reason": args.reason, "suggested_template": gap["suggested_template"]}))
    return 0


def cmd_template_gaps(args: argparse.Namespace) -> int:
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, paper_id, issue_type, effective_verdict, effective_severity, title,
                       source_metadata->'explainer_template_gap' AS gap
                FROM findings
                WHERE source_metadata->'explainer_template_gap' IS NOT NULL
                ORDER BY id DESC
                LIMIT %s
                """,
                (int(args.limit),),
            )
            rows = [dict(r) for r in cur.fetchall()]
    print(json.dumps({"count": len(rows), "gaps": rows}, indent=2, default=str))
    return 0


def cmd_claim_discovery(args: argparse.Namespace) -> int:
    """Atomically lease one high-impact scanned_clean paper for open-ended Discovery Flywheel audit."""
    with connect() as conn:
        with conn.cursor() as cur:
            # Release expired discovery leases
            cur.execute(
                """
                UPDATE grade_s_candidates
                SET impact_signals = impact_signals - 'discovery_lease'
                WHERE impact_signals ? 'discovery_lease'
                  AND (impact_signals->'discovery_lease'->>'claimed_at')::timestamptz
                      < NOW() - make_interval(mins => %s)
                """,
                (args.lease_minutes,),
            )

            cur.execute(
                f"""
                WITH picked AS (
                    SELECT g.pmcid
                    FROM grade_s_candidates g
                    LEFT JOIN paper_risk_profiles prp ON prp.pmcid = g.pmcid
                    WHERE g.scan_status = 'scanned_clean'
                      AND {FETCHABLE_SOURCE_SQL}
                      AND NOT COALESCE(g.is_private, FALSE)
                      AND (
                          COALESCE(g.citations, 0) >= 250
                          OR (COALESCE(g.year, 0) >= 2024 AND {prestigious_sql("g.journal")})
                          OR (COALESCE(g.citations, 0) >= 100 AND COALESCE(g.has_source_data, FALSE))
                          OR COALESCE(g.impact_signals ? 'ctgov', FALSE)
                          OR COALESCE(g.impact_signals ? 'openalex_pdf_gcs_uri', FALSE)
                      )
                      AND NOT COALESCE((g.impact_signals->>'discovery_done')::boolean, FALSE)
                      AND (g.impact_signals->'discovery_lease'->>'claimed_at') IS NULL
                      AND NOT EXISTS (
                          SELECT 1 FROM findings f
                          WHERE f.paper_id = g.pmcid
                             OR (g.pmid IS NOT NULL AND g.pmid <> '' AND f.paper_id = 'PMID' || g.pmid)
                      )
                    ORDER BY (prp.expected_impact_prescan IS NOT NULL) DESC,
                             prp.expected_impact_prescan DESC NULLS LAST,
                             (
                                 g.corpus_source = 'springer_nature'
                                 OR g.journal LIKE 'Nat %%'
                                 OR g.journal IN ('Nature', 'Science', 'Cell', 'Sci Adv', 'eLife', 'EMBO J', 'EMBO Rep', 'Cell Rep')
                             ) DESC,
                             ({prestigious_sql("g.journal")} AND g.journal <> 'Nucleic Acids Res') DESC,
                             (COALESCE(g.year, 0) >= 2022) DESC,
                             COALESCE(g.citations, 0) DESC,
                             g.pmcid
                    FOR UPDATE OF g SKIP LOCKED
                    LIMIT 1
                )
                UPDATE grade_s_candidates g
                SET impact_signals = COALESCE(g.impact_signals, '{{}}'::jsonb) || %s::jsonb
                FROM picked
                WHERE g.pmcid = picked.pmcid
                RETURNING g.pmcid, g.pmid, g.doi, g.title, g.journal, g.year, g.citations,
                          g.corpus_source, g.s3_bucket, g.s3_key, g.source_urls,
                          g.impact_signals->>'staged_gcs_prefix' AS staged_gcs_prefix,
                          g.has_source_data, g.fda_clearances, g.citing_ncts, g.guideline_pmids
                """,
                (
                    PRESTIGIOUS_KEYS,
                    PRESTIGIOUS_KEYS,
                    json.dumps(
                        {
                            "discovery_lease": {
                                "worker": args.worker,
                                "claimed_at": datetime.now(timezone.utc).isoformat(),
                            }
                        }
                    ),
                ),
            )
            row = cur.fetchone()
            claimed = dict(row) if row else None
            if claimed:
                claimed["is_prestigious_venue"] = journal_key(claimed.get("journal")) in PRESTIGIOUS_KEYS
        conn.commit()
    print(json.dumps({"worker": args.worker, "claimed": claimed}, default=str))
    return 0


def cmd_commit_discovery(args: argparse.Namespace) -> int:
    """Record completion of a Discovery Flywheel audit and store any proposed detector_ideas."""
    payload = json.loads(Path(args.payload).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        print(json.dumps({"ok": False, "errors": ["payload must be a JSON object"]}))
        return 2

    outcome = str(payload.get("outcome") or "").strip()
    if outcome not in VALID_DISCOVERY_OUTCOMES:
        print(json.dumps({"ok": False, "errors": [f"outcome must be one of {sorted(VALID_DISCOVERY_OUTCOMES)}"]}))
        return 2
    summary = str(payload.get("summary") or "").strip()
    finding_id = payload.get("finding_id")
    ideas = payload.get("detector_ideas") or []
    if not isinstance(ideas, list):
        ideas = []

    inserted_idea_ids: list[int] = []
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE grade_s_candidates
                SET impact_signals = (COALESCE(impact_signals, '{}'::jsonb) - 'discovery_lease')
                                     || %s::jsonb
                WHERE pmcid = %s
                RETURNING pmcid
                """,
                (
                    json.dumps(
                        {
                            "discovery_done": True,
                            "discovery_outcome": outcome,
                            "discovery_finding_id": finding_id,
                            "discovery_worker": args.worker,
                            "discovery_model": args.model,
                            "discovery_at": datetime.now(timezone.utc).isoformat(),
                        }
                    ),
                    args.pmcid,
                ),
            )
            row = cur.fetchone()
            if not row:
                print(json.dumps({"ok": False, "errors": [f"pmcid {args.pmcid} not found in grade_s_candidates"]}))
                return 2

            for idea in ideas:
                if not isinstance(idea, dict):
                    continue
                name = str(idea.get("name") or "").strip()
                desc = str(idea.get("description") or "").strip()
                if not name or not desc:
                    continue
                # Deduplicate by exact name
                cur.execute("SELECT id FROM detector_ideas WHERE lower(name) = lower(%s) LIMIT 1", (name,))
                if cur.fetchone():
                    continue
                cur.execute("SELECT COALESCE(MAX(id), 0) + 1 AS next_id FROM detector_ideas")
                next_id = int(cur.fetchone()["next_id"])
                meta = {
                    "source": "discovery_flywheel",
                    "agent_name": args.worker,
                    "model": args.model,
                    "origin_pmcid": args.pmcid,
                    "origin_finding_id": finding_id,
                    "domain": idea.get("domain") or "general",
                    "expected_fp_notes": idea.get("fp_notes") or "",
                    "algorithm_sketch": idea.get("algorithm") or "",
                }
                cur.execute(
                    """
                    INSERT INTO detector_ideas (id, name, description, status, metadata_json)
                    VALUES (%s, %s, %s, 'proposed', %s::jsonb)
                    """,
                    (next_id, name, desc, json.dumps(meta)),
                )
                inserted_idea_ids.append(next_id)
        conn.commit()

    report_dir = REPO_ROOT / "data_tmp" / "discovery_flywheel"
    report_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "pmcid": args.pmcid,
        "worker": args.worker,
        "model": args.model,
        "outcome": outcome,
        "finding_id": finding_id,
        "summary": summary,
        "inserted_idea_ids": inserted_idea_ids,
        "detector_ideas": ideas,
        "checks_performed": payload.get("checks_performed") or [],
    }
    with (report_dir / "reports.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")

    print(
        json.dumps(
            {
                "ok": True,
                "pmcid": args.pmcid,
                "outcome": outcome,
                "finding_id": finding_id,
                "inserted_idea_ids": inserted_idea_ids,
            }
        )
    )
    return 0


def cmd_contract(_args: argparse.Namespace) -> int:
    builders = [
        name
        for name, fn in inspect.getmembers(explainer_spec_builder, inspect.isfunction)
        if name.startswith("build_") and (name.endswith("_spec") or name == "build_partition")
    ]
    print("promote-s1 payload, required non-empty strings:", ", ".join(PROMOTE_REQUIRED_FIELDS))
    print("also required: pubpeer.positive_control_count >= 15, pubpeer.comment_count, evidence_json.reader_brief")
    print("reader_brief, required non-empty strings:", ", ".join(READER_BRIEF_REQUIRED_FIELDS))
    print("initial_severity / final_severity:", " | ".join(sorted(VALID_SEVERITIES)))
    print("conclusion_impact:", " | ".join(sorted(VALID_IMPACTS)))
    print("category_canonical:", " | ".join(sorted(CANONICAL_CATEGORIES)))
    print("issue_type:", " | ".join(sorted(VALID_ISSUE_TYPES)))
    print("commit-s2 accepts category corrections in finding_updates.category_canonical.")
    print("commit-s2 verdict:", " | ".join(sorted(VALID_S2_VERDICTS)))
    print("commit-discovery outcome:", " | ".join(sorted(VALID_DISCOVERY_OUTCOMES)))
    print("build_partition allows 1–240 total rows and 1–3 segments whose counts sum to at most total.")
    print("build_streams_spec requires exactly 4 draws, 4 published values and, if supplied, exactly 4 cells.")
    print("Keep strings short. Use generator != source (algorithm vs figure). Together with a 10 px gap they")
    print("must fit 324 px. Each cell fits 80 px, column 40 px, result and scope 324 px each.")
    print("Use 1–40 blocks with at most 200000 examined in total, nonzero scale and 0–12 decimals.")
    print("image_compare requires unaltered original published crops only. Never pre-flip, pre-rotate,")
    print("scale, recolor or annotate either panel. Store transformations in align.")
    print("\nexplainer_spec builders (from scripts.explainer_spec_builder import ...):")
    for name in builders:
        fn = getattr(explainer_spec_builder, name)
        print(f"\n{name}{inspect.signature(fn)}")
        if fn.__doc__:
            print("    " + inspect.cleandoc(fn.__doc__).replace("\n", "\n    "))
    return 0


def cmd_status(_args: argparse.Namespace) -> int:
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*) FILTER (WHERE effective_verdict = 'confirmed' AND cross_model_verified = TRUE) AS cmv_confirmed,
                       COUNT(*) FILTER (WHERE effective_verdict = 'confirmed' AND NOT is_embargoed) AS public_confirmed,
                       COUNT(*) FILTER (WHERE effective_verdict = 'confirmed' AND effective_severity IN ('critical', 'high') AND issue_type <> 'legacy_cell_line' AND NOT is_embargoed AND has_explainer) AS public_headline_ready,
                       COUNT(*) FILTER (WHERE effective_verdict = 'confirmed' AND effective_severity IN ('critical', 'high') AND issue_type <> 'legacy_cell_line' AND NOT is_embargoed AND NOT has_explainer) AS public_waiting_explainer,
                       COUNT(*) FILTER (WHERE is_embargoed) AS embargoed_findings,
                       COUNT(*) FILTER (WHERE effective_verdict = 'under_review') AS under_review,
                       COUNT(*) FILTER (WHERE effective_verdict = 'confirmed' AND cross_model_verified = TRUE AND updated_at >= NOW() - INTERVAL '1 hour') AS conf_1h,
                       COUNT(*) FILTER (WHERE effective_verdict = 'confirmed' AND cross_model_verified = TRUE AND updated_at >= NOW() - INTERVAL '24 hours') AS conf_24h,
                       COUNT(*) FILTER (WHERE effective_verdict = 'under_review' AND (source_metadata->'s2_lease'->>'claimed_at') IS NOT NULL) AS active_s2_leases,
                       COUNT(*) FILTER (WHERE (source_metadata->'explainer_lease'->>'claimed_at') IS NOT NULL) AS active_s4_leases
                FROM findings
                """
            )
            f_stats = dict(cur.fetchone())
            hard_q, soft_q = _quarantine_tiers(conn)
            hard_excluded = set(EXCLUDED_STATIC_RULES) | set(hard_q)
            auto = {**hard_q, **soft_q}

            cur.execute(
                """
                SELECT COUNT(*) FILTER (WHERE status = 'new' AND NOT is_private AND scanner_name = ANY(%s)) AS gold_new,
                       COUNT(*) FILTER (WHERE status = 'new' AND NOT is_private AND scanner_name = ANY(%s)) AS mid_new,
                       COUNT(*) FILTER (WHERE status = 'new' AND NOT is_private AND scanner_name = ANY(%s)) AS zero_tp_new,
                       COUNT(*) FILTER (WHERE status = 'new' AND NOT is_private AND scanner_name = ANY(%s)) AS retired_new,
                       COUNT(*) FILTER (WHERE status = 'new' AND is_private AND NOT (scanner_name = ANY(%s))) AS private_new,
                       COUNT(*) FILTER (WHERE status = 'new' AND NOT is_private AND (COALESCE((source_metadata->>'breaking_flagship')::boolean, FALSE) OR COALESCE((evidence_json->>'breaking_flagship')::boolean, FALSE))) AS breaking_flagship_new,
                       COUNT(*) FILTER (WHERE status = 'under_review' AND claimed_by LIKE 'pool-s1-%%') AS active_s1_leases
                FROM scanner_hits
                """,
                (sorted(set(GOLD_RULES) - hard_excluded), sorted(set(MID_RULES) - hard_excluded),
                 list(ZERO_TP_RULES), list(RETIRED_RULES), sorted(hard_excluded)),
            )
            h_stats = dict(cur.fetchone())
            if hard_q:
                h_stats["hard_quarantined_rules"] = {name: r["reason"] for name, r in hard_q.items()}
            if soft_q:
                h_stats["soft_quarantined_rules"] = {name: r["reason"] for name, r in soft_q.items()}
            additional = {name: r["reason"] for name, r in auto.items() if name not in EXCLUDED_STATIC_RULES}
            if additional:
                h_stats["auto_quarantined_rules"] = additional

            cur.execute(
                """
                SELECT COALESCE((SELECT r.reviewer_model FROM reviews r WHERE r.finding_id = f.id ORDER BY r.id ASC LIMIT 1), 'unknown') AS s1_model,
                       COUNT(*) AS n
                FROM findings f
                WHERE f.effective_verdict = 'under_review'
                GROUP BY 1 ORDER BY 2 DESC
                """
            )
            s2_by_s1 = [dict(r) for r in cur.fetchall()]

            cur.execute(
                """
                SELECT COUNT(*) FILTER (WHERE COALESCE((impact_signals->>'discovery_done')::boolean, FALSE)) AS discovery_done,
                       COUNT(*) FILTER (WHERE (impact_signals->'discovery_lease'->>'claimed_at') IS NOT NULL) AS active_s5_leases
                FROM grade_s_candidates
                """
            )
            d_stats = dict(cur.fetchone())
            cur.execute(
                """
                SELECT COUNT(*) FILTER (WHERE status = 'proposed' AND metadata_json->>'source' = 'discovery_flywheel') AS flywheel_ideas
                FROM detector_ideas
                """
            )
            d_stats.update(dict(cur.fetchone()))

    print(
        json.dumps(
            {
                "findings": f_stats,
                "scanner_hits": h_stats,
                "discovery": d_stats,
                "under_review_by_stage1_model": s2_by_s1,
            },
            indent=2,
            default=str,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Validated Audit Science worker queue CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    c1 = sub.add_parser("claim-s1")
    c1.add_argument("--worker", required=True)
    c1.add_argument("--workers", default="")
    c1.add_argument("--limit", type=int, default=1)
    c1.add_argument("--lease-minutes", type=int, default=30)
    c1.add_argument("--min-cites", type=int, default=0)
    c1.add_argument("--min-expected-impact", type=float, default=0.0)
    c1.add_argument("--prestigious-only", action="store_true")
    c1.add_argument(
        "--lane",
        choices=VALID_S1_LANES,
        default="all",
        help="Review lane: high_impact, open_data_precision, or all (default)",
    )
    rules = c1.add_mutually_exclusive_group()
    rules.add_argument("--rules", default="")
    rules.add_argument("--rule", help="Manually claim one named rule, bypassing quarantine")
    c1.add_argument("--private-scope", default="", help="Claim only private hits matching this scope (e.g. public_biotech)")
    c1.set_defaults(func=cmd_claim_s1)

    d1 = sub.add_parser("dismiss-s1")
    d1.add_argument("--worker", required=True)
    d1.add_argument("--hit-id", type=int, required=True)
    d1.add_argument("--reason-code", required=True)
    d1.add_argument("--note", required=True)
    d1.set_defaults(func=cmd_dismiss_s1)

    p1 = sub.add_parser("promote-s1")
    p1.add_argument("--worker", required=True)
    p1.add_argument("--model", required=True)
    p1.add_argument("--hit-id", type=int, default=None)
    p1.add_argument("--payload", required=True)
    p1.add_argument("--allow-nih-public", action="store_true", help="Do not auto-embargo NIH-funded findings")
    p1.add_argument("--no-nih-check", action="store_true", help="Skip live NIH funding check")
    p1.set_defaults(func=cmd_promote_s1)

    c2 = sub.add_parser("claim-s2")
    c2.add_argument("--worker", required=True)
    c2.add_argument("--model", required=True)
    c2.add_argument("--lease-minutes", type=int, default=35)
    c2.add_argument("--private-scope", default="", help="Claim only private findings matching this scope (e.g. public_biotech)")
    c2.add_argument("--require-different-family", action="store_true", help="Require a different model family than Stage 1")
    c2.set_defaults(func=cmd_claim_s2)

    m2 = sub.add_parser("commit-s2")
    m2.add_argument("--worker", required=True)
    m2.add_argument("--model", required=True)
    m2.add_argument("--finding-id", type=int, required=True)
    m2.add_argument("--payload", required=True)
    m2.add_argument("--allow-nih-public", action="store_true", help="Do not auto-embargo NIH-funded findings")
    m2.add_argument("--no-nih-check", action="store_true", help="Skip live NIH funding check")
    m2.add_argument("--allow-no-explainer", action="store_true", help="Allow confirming a critical/high public finding without explainer_spec/visual proof (held out of public counts/newest until added)")
    m2.add_argument("--require-different-family", action="store_true", help="Require a different model family than Stage 1")
    m2.set_defaults(func=cmd_commit_s2)

    ce = sub.add_parser("claim-explainer")
    ce.add_argument("--worker", required=True)
    ce.add_argument("--lease-minutes", type=int, default=25)
    ce.set_defaults(func=cmd_claim_explainer)

    me = sub.add_parser("commit-explainer")
    me.add_argument("--worker", required=True)
    me.add_argument("--model", required=True)
    me.add_argument("--finding-id", type=int, required=True)
    me.add_argument("--payload", required=True)
    me.set_defaults(func=cmd_commit_explainer)

    se = sub.add_parser("skip-explainer")
    se.add_argument("--worker", required=True)
    se.add_argument("--finding-id", type=int, required=True)
    se.add_argument("--reason", required=True)
    se.add_argument("--suggested-template", default="")
    se.set_defaults(func=cmd_skip_explainer)

    tg = sub.add_parser("template-gaps")
    tg.add_argument("--limit", type=int, default=50)
    tg.set_defaults(func=cmd_template_gaps)

    cd = sub.add_parser("claim-discovery")
    cd.add_argument("--worker", required=True)
    cd.add_argument("--lease-minutes", type=int, default=45)
    cd.set_defaults(func=cmd_claim_discovery)

    md = sub.add_parser("commit-discovery")
    md.add_argument("--worker", required=True)
    md.add_argument("--model", required=True)
    md.add_argument("--pmcid", required=True)
    md.add_argument("--payload", required=True)
    md.set_defaults(func=cmd_commit_discovery)

    em = sub.add_parser("embargo")
    em.add_argument("--finding-id", type=int, default=None)
    em.add_argument("--paper-id", default=None)
    em.add_argument("--reason", default="")
    em.add_argument("--lift", action="store_true", help="Remove embargo instead of setting it")
    em.set_defaults(func=cmd_embargo)

    az = sub.add_parser("archive-zero-tp")
    az.add_argument("--dry-run", action="store_true")
    az.set_defaults(func=cmd_archive_zero_tp)

    rr = sub.add_parser("retire-rule", help="Retire a rule's remaining new hits (dry-run by default)")
    rr.add_argument("rule_name", help="Full scanner_name to retire (e.g. batch_v14/xlsx_very_hidden_sheet)")
    rr.add_argument("--apply", action="store_true", help="Dismiss remaining new hits with dismiss_reason='rule_retired'")
    rr.add_argument("--note", default="", help="Optional retirement note stored in source_metadata")
    rr.set_defaults(func=cmd_retire_rule)

    rq = sub.add_parser("rule-repair-queue", help="List quarantined rules paired with rule-repair ticket state")
    rq.add_argument("--json", action="store_true")
    rq.add_argument("--state-dir", default="", help="Override rule_repair state directory")
    rq.set_defaults(func=cmd_rule_repair_queue)

    mi = sub.add_parser("migrate-inline-images", help="Publish confirmed inline comparison crops (default dry run)")
    mode = mi.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="apply", action="store_false")
    mode.add_argument("--apply", action="store_true")
    mi.set_defaults(func=cmd_migrate_inline_images, apply=False)

    ct = sub.add_parser("contract", help="Print payload fields, allowed values and explainer builder signatures")
    ct.set_defaults(func=cmd_contract)

    health = sub.add_parser("rule-health", help="Show Stage-1 promotion rates and quarantines")
    health.add_argument("--json", action="store_true")
    health.set_defaults(func=cmd_rule_health)

    st = sub.add_parser("status")
    st.set_defaults(func=cmd_status)

    return p


def main() -> int:
    args = build_parser().parse_args()
    try:
        return args.func(args)
    except CropError as exc:
        print(json.dumps({"ok": False, "errors": [str(exc)]}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
