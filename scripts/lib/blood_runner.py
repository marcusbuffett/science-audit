from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from . import safe_etree as ET
from .fetch import BOOKS, FIGURES, XML, Package

REPO_ROOT = Path(__file__).resolve().parents[2]

HIGH_FP_RULES = {
    "vertical_splice",
    "sub_band_clone",
    "dots_clone",
    "facs_constellation",
    "raw_replicate_formula",
}

ZERO_TP_RULES = {
    "symmetric_triplicate_progression",
    "pdf_whitebox_occluded_text",
    "cross_modal_consort_table_closure",
    "pdf_clipped_xobject_overhang",
    "prism_duplicate_fit_stats",
    "offset_modes",
    "pdf_incremental_save_revision",
    "keyed_offset_pool",
    "formula_breakpoint_splice",
    "keyboard_step_runs",
    "vector_pdf_occluded_na_polygon_overlay",
    "bh_rank_inversion",
    "omics_cloned_expression_samples",
}

V9_RULES = {
    "cross_sheet_fractional_tail",
    "shared_formula_offset",
    "cross_sheet_x_joined_offset",
    "fractional_carryover",
    "offset_modes",
    "zero_clipped_offset",
    "keyed_offset_pool",
    "rezeroed_windows",
    "replicate_equals_mean",
    "short_period_tile",
    "arithmetic_grid",
    "keyboard_step_runs",
}

_RULE_VERSIONS: dict[str, int] = {
    **dict.fromkeys((
        "asift_stretched_reuse",
        "blurred_or_noisy_reuse",
        "partial_edit_and_liquify_tampering",
        "perspective_and_specimen_rephoto",
        "single_band_blot_reuse",
        "small_patch_cross_panel_clone",
        "stain_lut_invariant_reuse",
    ), 21),
    **dict.fromkeys((
        "adjusted_column_raw_test_fingerprint",
        "bh_label_bonferroni_fingerprint",
        "cochran_q_as_i_squared_percent",
        "cross_sheet_repeated_timepoint_consistency",
        "gsea_hit_strip_concordance",
        "hematology_subset_conservation",
        "longitudinal_fixed_shift_rows",
        "paired_signed_rank_dual_floor",
        "sd_from_mean_only_and_proportional_clusters",
    ), 20),
    **dict.fromkeys((
        "heatmap_single_sample_zscore_recovery",
        "interior_cohort_and_dose_mosaic_reuse",
        "lagged_piecewise_gain_cycling_noise",
        "multi_endpoint_ordered_fraction_fingerprint",
    ), 19),
    **dict.fromkeys((
        "bh_rank_inversion",
        "complementary_proportion_sd_consistency",
        "f1_single_component_ceiling",
        "growth_rate_doubling_time_closure",
        "monotonic_axis_tail_splice",
        "piecewise_xrd_intensity_ratio_runs",
        "vector_pdf_occluded_na_polygon_overlay",
    ), 18),
    **dict.fromkeys((
        "fcs_raw_forensics",
        "km_reconstructed_hr_mismatch",
    ), 17),
    **dict.fromkeys((
        "cross_paper_column_affine",
        "cross_paper_curve_reuse",
        "cross_paper_tail_dx_reuse",
        "cross_paper_workbook_genealogy",
        "ctgov_false_prospective_registration",
        "ctgov_posted_result_flip",
        "electrochem_faradaic_thermodynamic_and_bet_physics",
        "genetics_hwe_and_pk_nca_table_closure",
        "km_vector_step_quantization_and_risk_lattice",
        "pharma_hill_ic50_and_synergy_violation",
        "qpcr_ddct_algebra_and_jensen_violation",
        "spec_bezier_handdrawn_spectrum",
        "supp_pdf_phash_overlap",
        "supp_pdf_sift_overlap",
        "xps_spin_orbit_splitting_and_xrd_bragg_physics",
    ), 16),
    **dict.fromkeys((
        "blank_referencing_formula_replicate",
        "cross_column_tail_family",
        "cross_sheet_affine_spectral_clone_graph",
        "digit_edit_replicate_clone",
        "grim_lattice_fracture",
        "lag_shifted_scaled_cycle_clone",
        "piecewise_linear_spectral_patch",
        "row_stratified_keyboard_mashing",
        "row_window_duplicate",
        "small_block_cross_sheet_label_conflict",
        "y_clone_x_rescaled_parametric_curve",
    ), 15),
    **dict.fromkeys((
        "antibody_species_or_rrid_conflict",
        "deg_bh_padj_inconsistency",
        "ethics_timeline_impossibility",
        "gsea_enrichment_impossible",
        "inpainting_noise_deadzone",
        "ipd_covariance_collapse",
        "ipd_physiological_formula_violation",
        "ipd_verbatim_patient_clones",
        "llm_prompt_leakage",
        "microscopy_ai_or_provenance_metadata",
        "misidentified_cell_line_claim",
        "mouse_wrong_gene_primer_or_shrna",
        "multiclass_ml_metric_closure",
        "omics_cloned_expression_samples",
        "omics_sex_gene_contradiction",
        "pdf_clipped_xobject_overhang",
        "pdf_incremental_save_revision",
        "pdf_whitebox_occluded_text",
        "raw_blot_vs_main_mismatch",
        "spec_electrochem_faraday_or_ce_violation",
        "spec_noise_floor_clone",
        "spec_vector_peak_excision",
        "spec_xps_envelope_or_doublet_violation",
        "table_quartile_or_sprite_impossibility",
        "tortured_phrases_cluster",
        "xenograft_volume_formula_violation",
        "xlsx_chart_cache_contradiction",
        "xlsx_hidden_row_pvalue_flip",
        "xlsx_ooxml_style_leverage",
        "xlsx_pivot_cache_contradiction",
        "xlsx_very_hidden_sheet",
    ), 14),
    **dict.fromkeys((
        "blot_rank_ecc_reuse",
        "intra_panel_clone_stamp",
    ), 13),
    **dict.fromkeys((
        "blot_densitometry_dup",
        "dapi_channel_mismatch",
        "mirror_affine_overlap",
        "scale_bar_conflict",
    ), 12),
    **dict.fromkeys((
        "cross_modal_km_closure",
        "fig_vs_sd_phantom_significance",
        "fig_vs_sd_sample_count_mismatch",
        "fig_vs_sd_sd_sem_or_bar_mismatch",
        "rct_bolland_categorical_and_variance_balance",
        "rct_carlisle_stouffer_randomization",
        "registry_ctgov_outcome_or_enrollment_mismatch",
        "vector_dot_exact_symmetric_or_midpoint",
        "vector_dot_phantom_pvalue",
        "vector_dot_vs_bar_or_errorbar_mismatch",
    ), 11),
    **dict.fromkeys((
        "any_position_midpoint_and_sd_mean",
        "block_reorder_or_lag_shift",
        "cross_panel_sd_scaling",
        "digit_alphabet_precision_anomaly",
        "formula_breakpoint_splice",
        "fractional_tail_null_scored",
        "keyboard_decimal_tail_run",
        "low_rank_replicate_matrix",
        "opposing_group_offset_formula",
        "paired_curve_xshift_or_isotherm_grid",
        "partial_column_duplicate",
        "piecewise_scaled_curve",
        "prism_duplicate_fit_stats",
        "rank1_synthetic_replicates",
        "replicate_block_embedded_mean",
        "symmetric_triplicate_progression",
        "within_column_shifted_tails",
    ), 10),
    **dict.fromkeys(V9_RULES, 9),
    **dict.fromkeys((
        "chained_short_group_prng",
        "offset_clone_splice",
        "order_invariant_prng",
        "unseeded_lattice_2m32",
        "volatile_rand_formula",
    ), 8),
    **dict.fromkeys((
        "arm_sum_mismatch",
        "cross_sheet_column_scale",
        "fraction_pct_mismatch",
        "lr_inconsistent",
        "pooled_outside_subgroups",
        "tp_fp_tn_fn_rate_mismatch",
        "workbook_formula_override",
        "youden_mismatch",
    ), 7),
    **dict.fromkeys((
        "partial_column_affine",
        "partial_column_scale",
        "partial_column_shift",
        "seeded_stream_affine",
    ), 6),
    **dict.fromkeys((
        "affine_replicate_formula",
        "constant_offset_midpoint",
        "duplicate_reagent_sequence",
    ), 5),
    **dict.fromkeys((
        "f1_exceeds_harmonic_bound",
        "iou_exceeds_dice",
    ), 4),
}

_MODULE_VERSIONS: dict[str, int] = {
    "ctgov_v16": 16,
    "genetics_pk_forensics": 16,
    "km_step_lattice": 16,
    "materials_physics_v16": 16,
    "numeric_index_v16": 16,
    "qpcr_pharma_v16": 16,
    "source_data_v15": 15,
    "container_v14": 14,
    "microdata_v14": 14,
    "omics_v14": 14,
    "raw_visual_v14": 14,
    "reagent_bio_v14": 14,
    "spectroscopy_v14": 14,
    "text_preprint_v14": 14,
    "visual_v13": 13,
    "visual_v12": 12,
    "clinical_omics_v11": 11,
    "cross_modal_v11": 11,
    "figure_vs_sourcedata_v11": 11,
    "vector_plot_v11": 11,
    "source_data_v10": 10,
    "source_data_v8": 8,
    "source_data_v7": 7,
    "xml_v7": 7,
    "source_data_v6": 6,
    "source_data_v5": 5,
    "xml_v5": 5,
    "xml_v4": 4,
}

FILTERS = {
    "all": "NOT is_private",
    "pmc_oa": "NOT is_private AND corpus_source='pmc_oa'",
    "europe_pmc_ft": "NOT is_private AND corpus_source='europe_pmc_ft'",
    "staged_publisher": "NOT is_private AND (impact_signals ? 'staged_gcs_prefix') AND COALESCE((impact_signals->>'staged_files')::int, 0) > 0",
    "staged_offline": "NOT is_private AND (impact_signals ? 'staged_at') AND COALESCE((impact_signals->>'staged_files')::int, 0) > 0",
    "S_only": "NOT is_private AND predicted_grade='S'",
    "A_only": "NOT is_private AND predicted_grade='A'",
    "B_only": "NOT is_private AND predicted_grade='B'",
    "nih_author_manuscript": "NOT is_private AND corpus_source='nih_author_manuscript'",
    "springer_nature": "NOT is_private AND corpus_source='springer_nature'",
    "datacite_repo": "NOT is_private AND corpus_source='datacite_repo'",
    "non_pmc": "NOT is_private AND corpus_source IN ('springer_nature','datacite_repo','blast_radius_springer','blast_radius_non_pmc')",
    "blast_radius": "NOT is_private AND (impact_signals ? 'blast_radius' OR corpus_source IN ('blast_radius_pmc','blast_radius_springer','blast_radius_non_pmc'))",
    "blast_radius_pmc": "NOT is_private AND (corpus_source='blast_radius_pmc' OR (impact_signals ? 'blast_radius' AND left(pmcid, 3)='PMC'))",
    "blast_radius_springer": "NOT is_private AND (corpus_source='blast_radius_springer' OR (impact_signals ? 'blast_radius' AND corpus_source='springer_nature'))",
    "blast_radius_non_pmc": "NOT is_private AND corpus_source IN ('blast_radius_springer','blast_radius_non_pmc')",
    "breaking_flagship": "NOT is_private AND (corpus_source='breaking_flagship' OR COALESCE((impact_signals->>'breaking_flagship')::boolean, FALSE))",
    "public_biotech": "is_private = TRUE AND private_scope = 'public_biotech'",
}

RETRY_DELAYS = (2, 4, 8, 16, 32)


class LostClaim(RuntimeError):
    pass


def blood_scanner_bin() -> Path:
    env_bin = os.environ.get("BLOOD_SCANNER_BIN")
    if env_bin:
        return Path(env_bin)
    local = REPO_ROOT / "blood_scanner" / "blood_scanner"
    if local.is_file():
        return local
    found = shutil.which("blood_scanner")
    if found:
        return Path(found)
    raise FileNotFoundError("blood_scanner binary not found")


def batch_worker_bin() -> Path:
    env_bin = os.environ.get("BATCH_WORKER_BIN")
    if env_bin:
        return Path(env_bin)
    for rel in (
        REPO_ROOT / "target" / "release" / "science-audit-batch-worker",
        REPO_ROOT / "target" / "debug" / "science-audit-batch-worker",
    ):
        if rel.is_file():
            return rel
    found = shutil.which("science-audit-batch-worker")
    if found:
        return Path(found)
    raise FileNotFoundError("science-audit-batch-worker binary not found")


def run_batch_worker(
    args: Sequence[str],
    *,
    env: dict[str, str] | None = None,
    timeout_sec: int | None = None,
    check: bool = True,
    capture_output: bool = False,
) -> subprocess.CompletedProcess:
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    if "BLOOD_SCANNER_BIN" not in run_env:
        try:
            run_env["BLOOD_SCANNER_BIN"] = str(blood_scanner_bin())
        except FileNotFoundError:
            pass
    cmd = [str(batch_worker_bin()), *[str(a) for a in args]]
    return subprocess.run(
        cmd,
        env=run_env,
        timeout=timeout_sec,
        check=check,
        capture_output=capture_output,
        text=capture_output,
    )


def scanner_name(hit: dict[str, Any]) -> str:
    existing = hit.get("scanner_name") or ""
    rule = hit["rule"]
    m = re.match(r"^batch_v(\d+)/", existing)
    existing_ver = int(m.group(1)) if m else 0
    rule_ver = _RULE_VERSIONS.get(rule, 3)
    mod_ver = _MODULE_VERSIONS.get(hit.get("module") or "", 3)
    ver = max(existing_ver, rule_ver, mod_ver)
    return f"batch_v{ver}/{rule}"


def _normalize_hit(raw: dict[str, Any]) -> dict[str, Any]:
    detail_raw = raw.get("detail_json")
    if isinstance(detail_raw, str) and detail_raw.strip():
        try:
            parsed = json.loads(detail_raw)
            evidence = parsed if isinstance(parsed, dict) else {"value": parsed}
        except ValueError:
            evidence = {}
    elif isinstance(detail_raw, dict):
        evidence = detail_raw
        detail_raw = json.dumps(detail_raw)
    else:
        detail_raw = "{}"
        evidence = {}

    hit: dict[str, Any] = {
        "rule": str(raw.get("rule") or ""),
        "module": str(raw.get("module") or ""),
        "scanner_name": str(raw.get("scanner_name") or ""),
        "tier": str(raw.get("tier") or "high"),
        "score": float(raw.get("score") if raw.get("score") is not None else 0.95),
        "asset": str(raw.get("asset") or ""),
        "summary": str(raw.get("summary") or ""),
        "detail_json": detail_raw,
        "evidence": evidence,
    }
    if hit["rule"] and not hit["scanner_name"]:
        hit["scanner_name"] = scanner_name(hit)
    return hit


def scan_paper(root: Path, mode: str = "all", timeout_sec: int = 180) -> list[dict[str, Any]]:
    root = Path(root)
    env = os.environ.copy()
    if "BLOOD_THREADS" not in env and env.get("BATCH_RUST_THREADS"):
        env["BLOOD_THREADS"] = env["BATCH_RUST_THREADS"]
    proc = subprocess.run(
        [str(blood_scanner_bin()), "scan-paper", str(root), "--mode", mode],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=True,
    )
    payload = json.loads(proc.stdout)
    hits = [_normalize_hit(h) for h in (payload.get("hits") or [])]

    manifest_path = root / "_archive_manifest.json"
    if hits and manifest_path.is_file():
        try:
            archive_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            archive_manifest = {}
        if isinstance(archive_manifest, dict):
            for h in hits:
                for key in ("file", "asset"):
                    name = h.get(key)
                    if isinstance(name, str) and name in archive_manifest:
                        h.setdefault("archive_provenance", archive_manifest[name])
                        break
    return hits


def connect():
    for attempt in range(8):
        try:
            return psycopg.connect(
                os.environ["DATABASE_URL"],
                connect_timeout=8,
                autocommit=True,
                row_factory=dict_row,
            )
        except psycopg.OperationalError:
            if attempt == 7:
                raise
            time.sleep(random.uniform(0.1, min(5, 0.25 * 2**attempt)))


def retrying(work, errors):
    for delay in (*RETRY_DELAYS, None):
        try:
            return work()
        except errors as exc:
            if delay is None:
                raise
            print(json.dumps({"retry": type(exc).__name__, "sleep": delay}), flush=True)
            time.sleep(delay)


def with_db(work):
    def attempt():
        with connect() as db:
            return work(db)

    return retrying(attempt, (psycopg.OperationalError, psycopg.InterfaceError))


def _not_deferred(kind: str) -> str:
    return f"COALESCE((impact_signals->>'{kind}_deferred_until')::timestamptz <= now(), true)"


def defer(db, paper):
    rescan = "lease" in paper
    kind = paper.get("rescan_kind", "v4_xml") if rescan else "scan"
    deferrals = f"COALESCE((impact_signals->>'{kind}_deferrals')::int, 0)"
    patch = f"""jsonb_build_object(
        '{kind}_deferrals', {deferrals} + 1,
        '{kind}_deferred_until', now() + interval '6 hours' * least(4, power(2, {deferrals})))"""
    if rescan:
        db.execute(
            f"""UPDATE grade_s_candidates SET
                impact_signals = (impact_signals - '{kind}_claimed') || {patch}, updated_at=now()
            WHERE pmcid=%s AND impact_signals->>'{kind}_claimed'=%s""",
            (paper["pmcid"], paper["lease"]),
        )
    else:
        db.execute(
            f"""UPDATE grade_s_candidates SET scan_status='pending',
                batch_job_id=NULL,claimed_at=NULL,error_message=NULL,
                impact_signals = COALESCE(impact_signals, '{{}}'::jsonb) || {patch}, updated_at=now()
            WHERE pmcid=%s AND scan_status='claimed' AND batch_job_id=%s AND claimed_at=%s""",
            (paper["pmcid"], paper["batch_job_id"], paper["claimed_at"]),
        )


def rescan_mode():
    return os.getenv("BATCH_SCAN_MODE") in (
        "v4_xml_rescan",
        "v5_rescan",
        "v6_rescan",
        "v7_rescan",
        "v8_rescan",
        "v9_rescan",
        "v10_rescan",
        "v10b_rescan",
        "v12_rescan",
        "v13_rescan",
        "v14_rescan",
        "v15_rescan",
        "v16_rescan",
        "v16_numeric_index",
        "panel_index_backfill",
        "images_only",
    )


def v5_rescan_mode():
    return os.getenv("BATCH_SCAN_MODE") == "v5_rescan"


def v6_rescan_mode():
    return os.getenv("BATCH_SCAN_MODE") == "v6_rescan"


def v7_rescan_mode():
    return os.getenv("BATCH_SCAN_MODE") == "v7_rescan"


def v8_rescan_mode():
    return os.getenv("BATCH_SCAN_MODE") == "v8_rescan"


def v9_rescan_mode():
    return os.getenv("BATCH_SCAN_MODE") == "v9_rescan"


def v10_rescan_mode():
    return os.getenv("BATCH_SCAN_MODE") == "v10_rescan"


def v10b_rescan_mode():
    return os.getenv("BATCH_SCAN_MODE") == "v10b_rescan"


def v12_rescan_mode():
    return os.getenv("BATCH_SCAN_MODE") == "v12_rescan"


def v13_rescan_mode():
    return os.getenv("BATCH_SCAN_MODE") == "v13_rescan"


def v14_rescan_mode():
    return os.getenv("BATCH_SCAN_MODE") == "v14_rescan"


def v15_rescan_mode():
    return os.getenv("BATCH_SCAN_MODE") == "v15_rescan"


def v16_rescan_mode():
    return os.getenv("BATCH_SCAN_MODE") == "v16_rescan"


def v16_numeric_index_mode():
    return os.getenv("BATCH_SCAN_MODE") == "v16_numeric_index"


def panel_index_backfill_mode():
    return os.getenv("BATCH_SCAN_MODE") == "panel_index_backfill"


def images_only_mode():
    return os.getenv("BATCH_SCAN_MODE") == "images_only"


def figures_only_mode():
    return panel_index_backfill_mode() or images_only_mode()


def fast_mode():
    if images_only_mode():
        return False
    return (
        rescan_mode()
        and not v12_rescan_mode()
        and not v13_rescan_mode()
        and not v14_rescan_mode()
        and not panel_index_backfill_mode()
    ) or os.getenv("BATCH_FAST_CLINICAL_ONLY", "0") == "1"


def xml_only_mode():
    return (
        fast_mode()
        and not v5_rescan_mode()
        and not v6_rescan_mode()
        and not v7_rescan_mode()
        and not v8_rescan_mode()
        and not v9_rescan_mode()
        and not v10_rescan_mode()
        and not v10b_rescan_mode()
        and not v16_rescan_mode()
        and not v16_numeric_index_mode()
    )


def min_priority_threshold(value: float | None = None) -> float:
    raw = os.getenv("BATCH_MIN_PRIORITY", "").strip() if value is None else str(value).strip()
    if not raw:
        return 0.0
    parsed = float(raw)
    if parsed != parsed or parsed in (float("inf"), float("-inf")) or parsed < 0.0:
        raise ValueError(f"invalid BATCH_MIN_PRIORITY: {raw!r}")
    return parsed


def claim_rescan(db, job, count, *, min_priority: float | None = None):
    threshold = min_priority_threshold(min_priority)
    min_clause = " AND priority_score >= %(min_priority)s" if threshold > 0 else ""
    if (
        v6_rescan_mode()
        or v7_rescan_mode()
        or v8_rescan_mode()
        or v9_rescan_mode()
        or v10_rescan_mode()
        or v10b_rescan_mode()
        or v12_rescan_mode()
        or v13_rescan_mode()
        or v14_rescan_mode()
        or v15_rescan_mode()
        or v16_rescan_mode()
        or v16_numeric_index_mode()
        or panel_index_backfill_mode()
        or images_only_mode()
    ):
        kind = (
            "v21_img"
            if images_only_mode()
            else "panel_idx"
            if panel_index_backfill_mode()
            else "v16_numeric"
            if v16_numeric_index_mode()
            else "v16"
            if v16_rescan_mode()
            else "v15"
            if v15_rescan_mode()
            else "v14"
            if v14_rescan_mode()
            else "v13"
            if v13_rescan_mode()
            else "v12"
            if v12_rescan_mode()
            else "v10b"
            if v10b_rescan_mode()
            else "v10"
            if v10_rescan_mode()
            else "v9"
            if v9_rescan_mode()
            else "v8"
            if v8_rescan_mode()
            else "v7"
            if v7_rescan_mode()
            else "v6"
        )
        if images_only_mode():
            scope = "NOT is_private AND corpus_source='pmc_oa' AND priority_score >= 70 AND scan_status=states.status"
        else:
            filt = FILTERS[os.getenv("BATCH_CORPUS_FILTER", "all")]
            scope = f"{filt} AND scan_status IN ('scanned_clean','flagged')"
        candidates = f"""
            SELECT pmcid,priority_score,citations FROM grade_s_candidates
            WHERE {scope}{min_clause}
            AND NOT (impact_signals ? '{kind}_done')
            AND {_not_deferred(kind)}
            AND (NOT (impact_signals ? '{kind}_claimed')
                 OR (impact_signals->>'{kind}_claimed')::timestamptz < now()-interval '65 minutes')
            ORDER BY priority_score DESC,citations DESC,pmcid
            FOR UPDATE SKIP LOCKED LIMIT %(count)s"""
        if images_only_mode():
            candidates = f"""
                SELECT candidates.pmcid FROM (VALUES ('pending'),('scanned_clean'),('flagged')) AS states(status)
                CROSS JOIN LATERAL ({candidates}) candidates
                ORDER BY priority_score DESC,citations DESC,pmcid LIMIT %(count)s"""
        params: dict[str, Any] = {"count": count, "job": job}
        if threshold > 0:
            params["min_priority"] = threshold
        with db.transaction():
            return db.execute(
                f"""UPDATE grade_s_candidates SET impact_signals = impact_signals ||
                    jsonb_build_object('{kind}_claimed', now()), updated_at=now()
                WHERE pmcid IN (SELECT pmcid FROM ({candidates}) queue)
                RETURNING *, %(job)s::text AS rescan_job, impact_signals->>'{kind}_claimed' AS lease,
                    '{kind}'::text AS rescan_kind""",
                params,
            ).fetchall()
    if v5_rescan_mode():
        grade_clause = (
            "predicted_grade='S'"
            if os.getenv("BATCH_CORPUS_FILTER") == "S_only"
            else "predicted_grade IN ('S','A')"
        )
        params = {"count": count, "job": job}
        if threshold > 0:
            params["min_priority"] = threshold
        with db.transaction():
            return db.execute(
                f"""UPDATE grade_s_candidates SET impact_signals = impact_signals ||
                    jsonb_build_object('v5_claimed', now()), updated_at=now()
                WHERE pmcid IN (
                    SELECT pmcid FROM grade_s_candidates
                    WHERE {grade_clause} AND NOT is_private AND scan_status IN ('scanned_clean','flagged'){min_clause}
                    AND NOT (impact_signals ? 'v5_done')
                    AND {_not_deferred("v5")}
                    AND (NOT (impact_signals ? 'v5_claimed')
                         OR (impact_signals->>'v5_claimed')::timestamptz < now()-interval '65 minutes')
                    ORDER BY priority_score DESC,citations DESC,pmcid
                    FOR UPDATE SKIP LOCKED LIMIT %(count)s)
                RETURNING *, %(job)s::text AS rescan_job, impact_signals->>'v5_claimed' AS lease, 'v5'::text AS rescan_kind""",
                params,
            ).fetchall()
    params = {"count": count, "job": job}
    if threshold > 0:
        params["min_priority"] = threshold
    with db.transaction():
        return db.execute(
            f"""UPDATE grade_s_candidates SET impact_signals = impact_signals ||
                jsonb_build_object('v4_xml_claimed', now()), updated_at=now()
            WHERE pmcid IN (
                SELECT pmcid FROM grade_s_candidates
                WHERE predicted_grade='S' AND NOT is_private AND scan_status IN ('scanned_clean','flagged'){min_clause}
                AND NOT (impact_signals ? 'v4_xml_done')
                AND {_not_deferred("v4_xml")}
                AND (NOT (impact_signals ? 'v4_xml_claimed')
                     OR (impact_signals->>'v4_xml_claimed')::timestamptz < now()-interval '65 minutes')
                ORDER BY priority_score DESC,citations DESC,pmcid
                FOR UPDATE SKIP LOCKED LIMIT %(count)s)
            RETURNING *, %(job)s::text AS rescan_job, impact_signals->>'v4_xml_claimed' AS lease""",
            params,
        ).fetchall()


def claim(db, job, count, corpus, *, min_priority: float | None = None):
    if rescan_mode():
        return claim_rescan(db, job, count, min_priority=min_priority)
    threshold = min_priority_threshold(min_priority)
    min_clause = " AND priority_score >= %(min_priority)s" if threshold > 0 else ""
    params: dict[str, Any] = {"job": job, "count": count}
    if threshold > 0:
        params["min_priority"] = threshold
    with db.transaction():
        return db.execute(
            f"""
        UPDATE grade_s_candidates SET scan_status='claimed',batch_job_id=%(job)s,claimed_at=now(),updated_at=now()
        WHERE pmcid IN (SELECT pmcid FROM grade_s_candidates WHERE scan_status='pending'
        AND {FILTERS[corpus]}{min_clause} AND {_not_deferred("scan")} ORDER BY priority_score DESC,citations DESC,pmcid
        FOR UPDATE SKIP LOCKED LIMIT %(count)s)
        RETURNING *""",
            params,
        ).fetchall()


def _hit_asset_name(hit):
    for key in ("book", "file", "figure", "asset"):
        val = hit.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    for container in ("evidence_json", "evidence"):
        nested = hit.get(container)
        if isinstance(nested, dict):
            for key in ("book", "file", "figure", "asset"):
                val = nested.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
    return ""


def _asset_update_payload(assets, *, xml_only=False):
    if not isinstance(assets, dict):
        return False, {}
    xml_n = int(assets.get("xml") or 0)
    pdf_n = int(assets.get("pdf") or 0)
    fig_n = int(assets.get("figures") or 0)
    wb_n = int(assets.get("workbooks") or 0)
    if xml_only:
        return False, {}
    if "pdf" not in assets:
        return wb_n > 0, {}
    return wb_n > 0, {
        "assets": {
            "xml": xml_n,
            "pdf": pdf_n,
            "figures": fig_n,
            "workbooks": wb_n,
        }
    }


def finish(db, paper, hits, error, *, assets=None):
    state = "failed" if error else "flagged" if hits else "scanned_clean"
    rescan = "lease" in paper
    ids = []
    has_wb, asset_patch = _asset_update_payload(
        assets,
        xml_only=paper.get("rescan_kind") == "v21_img" or xml_only_mode(),
    )
    with db.transaction():
        if rescan:
            if error:
                return "failed", []
            if paper.get("rescan_kind") in (
                "v6", "v7", "v8", "v9", "v10", "v10b", "v12", "v13",
                "v14", "v15", "v16", "v16_numeric", "panel_idx", "v21_img",
            ):
                kind = paper["rescan_kind"]
                patch = {f"{kind}_done": True, **asset_patch}
                result = db.execute(
                    f"""UPDATE grade_s_candidates SET
                        has_source_data = has_source_data OR %s,
                        impact_signals = (impact_signals - '{kind}_claimed') || %s,
                        updated_at=now()
                    WHERE pmcid=%s AND impact_signals->>'{kind}_claimed'=%s
                    AND NOT (impact_signals ? '{kind}_done')""",
                    (has_wb, Jsonb(patch), paper["pmcid"], paper["lease"]),
                )
            elif paper.get("rescan_kind") == "v5":
                patch = {"v5_done": True, **asset_patch}
                result = db.execute(
                    """UPDATE grade_s_candidates SET
                        has_source_data = has_source_data OR %s,
                        impact_signals = (impact_signals - 'v5_claimed') || %s,
                        updated_at=now()
                    WHERE pmcid=%s AND impact_signals->>'v5_claimed'=%s
                    AND NOT (impact_signals ? 'v5_done')""",
                    (has_wb, Jsonb(patch), paper["pmcid"], paper["lease"]),
                )
            else:
                patch = {"v4_xml_done": True, **asset_patch}
                result = db.execute(
                    """UPDATE grade_s_candidates SET
                        has_source_data = has_source_data OR %s,
                        impact_signals = (impact_signals - 'v4_xml_claimed') || %s,
                        updated_at=now()
                    WHERE pmcid=%s AND impact_signals->>'v4_xml_claimed'=%s
                    AND NOT (impact_signals ? 'v4_xml_done')""",
                    (has_wb, Jsonb(patch), paper["pmcid"], paper["lease"]),
                )
            state = "rescanned"
        else:
            result = db.execute(
                """UPDATE grade_s_candidates SET scan_status=%s,findings_proposed=%s,
                error_message=%s,
                has_source_data = has_source_data OR %s,
                impact_signals = COALESCE(impact_signals, '{}'::jsonb) || %s,
                scanned_at=now(),updated_at=now()
                WHERE pmcid=%s AND scan_status='claimed' AND batch_job_id=%s AND claimed_at=%s""",
                (
                    state,
                    len(hits),
                    error,
                    has_wb,
                    Jsonb(asset_patch),
                    paper["pmcid"],
                    paper["batch_job_id"],
                    paper["claimed_at"],
                ),
            )
        if result.rowcount != 1:
            raise LostClaim("lost claim")
        if hits:
            db.execute("SELECT pg_advisory_xact_lock(99001)")
            next_id = db.execute(
                "SELECT COALESCE(MAX(id),0)+1 AS id FROM scanner_hits"
            ).fetchone()["id"]
            confirmed_pairs: set = set()
            confirmed_scanners: set = set()
            _dedup_prefixes = (
                "batch_v10/",
                "batch_v11/",
                "batch_v12/",
                "batch_v13/",
                "batch_v14/",
                "batch_v15/",
                "batch_v16/",
                "batch_v17/",
            )
            if any(scanner_name(h).startswith(_dedup_prefixes) for h in hits):
                for row in db.execute(
                    """SELECT DISTINCT sh.scanner_name,
                              COALESCE(
                                NULLIF(sh.evidence_json->>'book', ''),
                                NULLIF(sh.evidence_json->>'file', ''),
                                NULLIF(sh.evidence_json->>'figure', ''),
                                NULLIF(sh.evidence_json->'evidence_json'->>'figure', ''),
                                NULLIF(sh.evidence_json->>'asset', ''),
                                ''
                              ) AS asset_name
                       FROM findings f
                       JOIN scanner_hits sh ON sh.id = f.source_hit_id
                       WHERE f.paper_id = %s AND f.effective_verdict = 'confirmed'""",
                    (paper["pmcid"],),
                ).fetchall():
                    sn = row["scanner_name"]
                    asset = (row.get("asset_name") or "").strip()
                    confirmed_pairs.add((sn, asset))
                    confirmed_scanners.add(sn)
            for hit in hits:
                fingerprint = hashlib.sha256(
                    json.dumps(hit, sort_keys=True).encode()
                ).hexdigest()
                name = scanner_name(hit)
                if name.startswith(_dedup_prefixes):
                    hit_asset = _hit_asset_name(hit)
                    if (
                        (name, hit_asset) in confirmed_pairs
                        or (name, "") in confirmed_pairs
                        or (hit_asset == "" and name in confirmed_scanners)
                    ):
                        continue
                if db.execute(
                    """SELECT id FROM scanner_hits WHERE paper_id=%s AND scanner_name=%s
                      AND (%s OR evidence_json->>'fingerprint'=%s)""",
                    (
                        paper["pmcid"],
                        name,
                        name.startswith(("batch_v4/", "batch_v5/", "batch_v6/")),
                        fingerprint,
                    ),
                ).fetchone():
                    continue
                evidence = dict(
                    hit,
                    fingerprint=fingerprint,
                    job=paper["rescan_job"] if rescan else paper["batch_job_id"],
                    grade=paper["predicted_grade"],
                )
                for container in ("evidence_json", "evidence"):
                    nested = hit.get(container)
                    if name.startswith("batch_v21/") and isinstance(nested, dict) and "cluster" in nested:
                        evidence["cluster"] = nested["cluster"]
                        break
                is_priv = bool(paper.get("is_private", False))
                priv_scope = paper.get("private_scope") if is_priv else None
                db.execute(
                    """INSERT INTO scanner_hits (id,paper_id,scanner_name,score,status,summary,evidence_json,is_private,private_scope)
                 VALUES (%s,%s,%s,%s,'new',%s,%s,%s,%s)""",
                    (
                        next_id,
                        paper["pmcid"],
                        name,
                        hit.get("score", 0.95),
                        "Review " + hit["rule"].replace("_", " "),
                        Jsonb(evidence),
                        is_priv,
                        priv_scope,
                    ),
                )
                ids.append(next_id)
                next_id += 1
    return state, ids


def convert(v):
    if isinstance(v, Path):
        return str(v)
    if hasattr(v, "tolist") and hasattr(v, "dtype"):
        return v.tolist()
    if hasattr(v, "item") and hasattr(v, "dtype"):
        return v.item()
    raise TypeError(type(v).__name__)


def _dedup_by_sha256(paths, max_bytes=100 << 20):
    seen = set()
    out = []
    for p in paths:
        try:
            st = p.stat()
            if st.st_size > max_bytes:
                out.append(p)
                continue
            h = hashlib.sha256()
            with p.open("rb") as fh:
                while chunk := fh.read(1 << 18):
                    h.update(chunk)
            digest = h.hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
        except OSError:
            pass
        out.append(p)
    return out


def captions(xml: Iterable[bytes | str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for body in xml:
        root = ET.fromstring(body)
        for fig in root.findall(".//{*}fig"):
            caption = fig.find("{*}caption")
            if caption is None:
                continue
            text = " ".join(caption.itertext())
            for image in fig.findall(".//{*}graphic"):
                key = image.get(
                    "{http://www.w3.org/1999/xlink}href", image.get("href", "")
                )
                if key:
                    result[Path(key).name] = text
                    result[Path(key).stem] = text
    return result


def _strength(hit: dict[str, Any]):
    matrix = hit.get("matrix")
    shift = 0
    if hit.get("rule") == "sift_overlap" and matrix is not None:
        shift = max(abs(matrix[i][2]) for i in (0, 1))
    score = hit.get("zncc", hit.get("score"))
    return (
        bool(hit.get("mirror") or shift > 10),
        hit.get("inliers") or 0,
        score if isinstance(score, (int, float)) else 0,
        shift,
    )


def reserved_leads(hits: Iterable[dict[str, Any]], labels=None) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for hit in hits:
        groups[hit["rule"]].append(hit)
    grouped: list[dict[str, Any]] = []
    for group in groups.values():
        if group[0].get("module") == "pdf" and len(group) > 8:
            continue
        group.sort(key=_strength, reverse=True)
        primary = group[0]
        if len(group) > 1 and "match_count" not in primary:
            primary = dict(primary, match_count=len(group), other_examples=group[1:5])
        grouped.append(primary)
    if len(grouped) > 256:
        grouped.sort(
            key=lambda h: not (
                _RULE_VERSIONS.get(h["rule"], 3) >= 9
                and _RULE_VERSIONS.get(h["rule"], 3) != 12
            )
        )
        print(f"paper hit cap dropped {len(grouped)-256} rules", flush=True)
    return grouped[:256]


def valid_identifier(pmc) -> bool:
    return (
        isinstance(pmc, str)
        and len(pmc) <= 255
        and ".." not in pmc
        and bool(re.fullmatch(r"(?:PMC\d+|PMID\d+|DOI_[A-Za-z0-9._-]+)", pmc))
    )


def process(paper: dict[str, Any], *, mode: str | None = None):
    pmc = paper["pmcid"]
    if not valid_identifier(pmc):
        raise ValueError("invalid identifier")
    work_dir = Path(os.environ.get("BATCH_WORK_DIR") or Path(tempfile.gettempdir()) / "work")
    root = work_dir / pmc
    root.mkdir(parents=True, exist_ok=False)
    try:
        tables_only = v16_rescan_mode() or v16_numeric_index_mode()
        figs_only = figures_only_mode()
        if images_only_mode() and (paper.get("s3_key") or "").endswith((".tar.gz", ".tgz")):
            paper = {**paper, "s3_key": None}
        provider = Package(root).fetch(
            paper,
            workbooks_and_xml_only=tables_only,
            xml_only=xml_only_mode() and not figs_only,
            **({"figures_and_xml_only": True, "fetch_publisher_books": False} if figs_only else {}),
        )
        extensions = [f.suffix.lower() for f in root.iterdir()]
        assets = {
            "xml": sum(x in XML for x in extensions),
            "workbooks": sum(x in BOOKS for x in extensions),
        }
        if not tables_only:
            assets["pdf"] = extensions.count(".pdf")
            assets["figures"] = sum(x in FIGURES for x in extensions)
        scan_mode = mode or (
            "visual-deep"
            if images_only_mode()
            else "visual"
            if panel_index_backfill_mode()
            else "xml"
            if xml_only_mode()
            else "workbook"
            if (tables_only or v10_rescan_mode() or v15_rescan_mode())
            else "all"
        )
        return scan_paper(root, mode=scan_mode), provider, assets
    finally:
        shutil.rmtree(root, ignore_errors=True)
