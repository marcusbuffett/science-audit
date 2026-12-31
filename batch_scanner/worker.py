"""Cloud Run task. No network or scanner work is done inside a database transaction."""

import gc
import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from contextlib import suppress
from pathlib import Path

import cv2 as cv
import numpy as np
import psycopg
from PIL import Image
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .detectors import (
    blot_splice_forensics,
    clinical_diag_forensics,
    clinical_omics_registry,
    closures_v20,
    container_hidden_history,
    cross_modal_closure,
    discovery_flywheel_v18,
    facs_colony_forensics,
    fcs_raw_forensics,
    figure_vs_sourcedata,
    genetics_pk_forensics,
    high_prec_v19,
    km_hr_forensics,
    km_step_lattice,
    materials_physics_forensics,
    microdata_psychometrics_forensics,
    microscopy_blot_raw_forensics,
    omics_deg_forensics,
    preprint_registry_text_forensics,
    qpcr_pharma_forensics,
    reagent_bio_forensics,
    source_data_forensics,
    source_data_forensics_v8,
    source_data_forensics_v9,
    source_data_forensics_v10,
    source_data_forensics_v15,
    spectroscopy_forensics,
    supp_pdf_image_extract,
    vector_plot_forensics,
    visual_forensics_v12,
    visual_forensics_v13,
    visual_sift_forensics,
    visual_transforms_v21,
    xml_forensics_v4,
    xml_forensics_v5,
    xml_forensics_v7,
)
from .fetch import BOOKS, FIGURES, XML, FetchError, Package
from .pacing import RateLimited
from .review import captions, leads

V4_CLINICAL = {"iou_exceeds_dice", "f1_exceeds_harmonic_bound"}
V5_RULES = {
    "affine_replicate_formula",
    "constant_offset_midpoint",
    "duplicate_reagent_sequence",
}
V6_RULES = {
    "seeded_stream_affine",
    "partial_column_scale",
    "partial_column_shift",
    "partial_column_affine",
}
V8_RULES = source_data_forensics_v8.V8_RULES
V7_RULES = xml_forensics_v7.V7_RULES | source_data_forensics.V7_RULES
V10_RULES = source_data_forensics_v10.V10_RULES
V10_NEW_RULES = source_data_forensics_v10.V10_NEW_RULES
V11_RULES = (
    vector_plot_forensics.V11_RULES
    | {
        "registry_ctgov_outcome_or_enrollment_mismatch",
        "rct_carlisle_stouffer_randomization",
        "rct_bolland_categorical_and_variance_balance",
        "cross_modal_km_closure",
    }
    | figure_vs_sourcedata.V11_RULES
)
V11_MODULES = {
    "vector_plot_v11",
    "clinical_omics_v11",
    "cross_modal_v11",
    "figure_vs_sourcedata_v11",
}
V12_RULES = visual_forensics_v12.V12_RULES
V13_RULES = visual_forensics_v13.V13_RULES
V14_RULES = (
    container_hidden_history.V14_RULES
    | spectroscopy_forensics.V14_RULES
    | microdata_psychometrics_forensics.V14_RULES
    | preprint_registry_text_forensics.V14_OFFLINE_RULES
    | omics_deg_forensics.V14_RULES
    | microscopy_blot_raw_forensics.V14_RULES
    | reagent_bio_forensics.V14_RULES
)
V14_MODULES = {
    "container_v14",
    "spectroscopy_v14",
    "microdata_v14",
    "text_preprint_v14",
    "omics_v14",
    "raw_visual_v14",
    "reagent_bio_v14",
}
V15_RULES = source_data_forensics_v15.V15_RULES
V16_RULES = (
    qpcr_pharma_forensics.V16_RULES
    | km_step_lattice.RULES
    | genetics_pk_forensics.RULES
    | materials_physics_forensics.V16_RULES
    | {
        "cross_paper_column_affine",
        "cross_paper_curve_reuse",
        "cross_paper_tail_dx_reuse",
        "cross_paper_workbook_genealogy",
        "ctgov_false_prospective_registration",
        "ctgov_posted_result_flip",
        "supp_pdf_sift_overlap",
        "supp_pdf_phash_overlap",
    }
)
V16_MODULES = {
    "qpcr_pharma_v16",
    "km_step_lattice",
    "genetics_pk_forensics",
    "materials_physics_v16",
    "numeric_index_v16",
    "ctgov_v16",
}
V17_RULES = fcs_raw_forensics.V17_RULES | km_hr_forensics.V17_RULES
V18_RULES = discovery_flywheel_v18.V18_RULES
V19_RULES = high_prec_v19.V19_RULES
V20_RULES = closures_v20.V20_RULES
V21_RULES = visual_transforms_v21.V21_RULES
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


def connect():
    # The instance allows 50 connections. Limit each connection to a short
    # transaction and stagger retries when many Cloud Run tasks start at once.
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


RETRY_DELAYS = (2, 4, 8, 16, 32)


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


class Interrupted(BaseException):
    pass


class Shutdown:
    requested = False
    interruptible = False

    def __call__(self, signum, frame):
        self.requested = True
        if self.interruptible:
            self.interruptible = False
            raise Interrupted


class LostClaim(RuntimeError):
    pass


def _not_deferred(kind):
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


def scanner_name(hit):
    if hit["rule"] in V21_RULES:
        return "batch_v21/" + hit["rule"]
    if hit["rule"] in V20_RULES:
        return "batch_v20/" + hit["rule"]
    if hit["rule"] in V19_RULES:
        return "batch_v19/" + hit["rule"]
    if hit.get("scanner_name", "").startswith("batch_v18/") or hit["rule"] in V18_RULES:
        return "batch_v18/" + hit["rule"]
    if hit.get("scanner_name", "").startswith("batch_v17/") or hit["rule"] in V17_RULES:
        return "batch_v17/" + hit["rule"]
    if (
        hit.get("module") in V16_MODULES
        or hit.get("scanner_name", "").startswith("batch_v16/")
        or hit["rule"] in V16_RULES
    ):
        return "batch_v16/" + hit["rule"]
    if (
        hit.get("module") == "source_data_v15"
        or hit.get("scanner_name", "").startswith("batch_v15/")
        or hit["rule"] in V15_RULES
    ):
        return "batch_v15/" + hit["rule"]
    if (
        hit.get("module") in V14_MODULES
        or hit.get("scanner_name", "").startswith("batch_v14/")
        or hit["rule"] in V14_RULES
    ):
        return "batch_v14/" + hit["rule"]
    if (
        hit.get("module") == "visual_v13"
        or hit.get("scanner_name", "").startswith("batch_v13/")
        or hit["rule"] in V13_RULES
    ):
        return "batch_v13/" + hit["rule"]
    if (
        hit.get("module") == "visual_v12"
        or hit.get("scanner_name", "").startswith("batch_v12/")
        or hit["rule"] in V12_RULES
    ):
        return "batch_v12/" + hit["rule"]
    if (
        hit.get("module") in V11_MODULES
        or hit.get("scanner_name", "").startswith("batch_v11/")
        or hit["rule"] in V11_RULES
    ):
        return "batch_v11/" + hit["rule"]
    if hit.get("module") == "source_data_v10" or hit["rule"] in V10_RULES:
        return "batch_v10/" + hit["rule"]
    if hit["rule"] in source_data_forensics_v9.V9_RULES:
        return "batch_v9/" + hit["rule"]
    if hit.get("module") == "source_data_v8" or hit["rule"] in V8_RULES:
        return "batch_v8/" + hit["rule"]
    if hit.get("module") in ("xml_v7", "source_data_v7") or hit["rule"] in V7_RULES:
        return "batch_v7/" + hit["rule"]
    if hit.get("module") == "source_data_v6" or hit["rule"] in V6_RULES:
        return "batch_v6/" + hit["rule"]
    if hit.get("module") in ("xml_v5", "source_data_v5") or hit["rule"] in V5_RULES:
        return "batch_v5/" + hit["rule"]
    v4 = hit.get("module") == "xml_v4" or hit["rule"] in V4_CLINICAL
    return ("batch_v4/" if v4 else "batch_v3/") + hit["rule"]


def claim_rescan(db, job, count):
    # Keep the original job and queue state. Failed downloads become eligible
    # again after the task deadline, without a hot loop on the same paper.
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
            WHERE {scope}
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
        with db.transaction():
            return db.execute(
                f"""UPDATE grade_s_candidates SET impact_signals = impact_signals ||
                    jsonb_build_object('{kind}_claimed', now()), updated_at=now()
                WHERE pmcid IN (SELECT pmcid FROM ({candidates}) queue)
                RETURNING *, %(job)s::text AS rescan_job, impact_signals->>'{kind}_claimed' AS lease,
                    '{kind}'::text AS rescan_kind""",
                {"count": count, "job": job},
            ).fetchall()
    if v5_rescan_mode():
        grade_clause = (
            "predicted_grade='S'"
            if os.getenv("BATCH_CORPUS_FILTER") == "S_only"
            else "predicted_grade IN ('S','A')"
        )
        with db.transaction():
            return db.execute(
                f"""UPDATE grade_s_candidates SET impact_signals = impact_signals ||
                    jsonb_build_object('v5_claimed', now()), updated_at=now()
                WHERE pmcid IN (
                    SELECT pmcid FROM grade_s_candidates
                    WHERE {grade_clause} AND NOT is_private AND scan_status IN ('scanned_clean','flagged')
                    AND NOT (impact_signals ? 'v5_done')
                    AND {_not_deferred("v5")}
                    AND (NOT (impact_signals ? 'v5_claimed')
                         OR (impact_signals->>'v5_claimed')::timestamptz < now()-interval '65 minutes')
                    ORDER BY priority_score DESC,citations DESC,pmcid
                    FOR UPDATE SKIP LOCKED LIMIT %s)
                RETURNING *, %s::text AS rescan_job, impact_signals->>'v5_claimed' AS lease, 'v5'::text AS rescan_kind""",
                (count, job),
            ).fetchall()
    with db.transaction():
        return db.execute(
            f"""UPDATE grade_s_candidates SET impact_signals = impact_signals ||
                jsonb_build_object('v4_xml_claimed', now()), updated_at=now()
            WHERE pmcid IN (
                SELECT pmcid FROM grade_s_candidates
                WHERE predicted_grade='S' AND NOT is_private AND scan_status IN ('scanned_clean','flagged')
                AND NOT (impact_signals ? 'v4_xml_done')
                AND {_not_deferred("v4_xml")}
                AND (NOT (impact_signals ? 'v4_xml_claimed')
                     OR (impact_signals->>'v4_xml_claimed')::timestamptz < now()-interval '65 minutes')
                ORDER BY priority_score DESC,citations DESC,pmcid
                FOR UPDATE SKIP LOCKED LIMIT %s)
            RETURNING *, %s::text AS rescan_job, impact_signals->>'v4_xml_claimed' AS lease""",
            (count, job),
        ).fetchall()


def claim(db, job, count, corpus):
    if rescan_mode():
        return claim_rescan(db, job, count)
    with db.transaction():
        return db.execute(
            f"""
        UPDATE grade_s_candidates SET scan_status='claimed',batch_job_id=%s,claimed_at=now(),updated_at=now()
        WHERE pmcid IN (SELECT pmcid FROM grade_s_candidates WHERE scan_status='pending'
        AND {FILTERS[corpus]} AND {_not_deferred("scan")} ORDER BY priority_score DESC,citations DESC,pmcid
        FOR UPDATE SKIP LOCKED LIMIT %s)
        RETURNING *""",
            (job, count),
        ).fetchall()


def _hit_asset_name(hit):
    """Best-effort asset filename (workbook or figure) for confirmed-finding dedup."""
    for key in ("book", "file", "figure", "asset"):
        val = hit.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    nested = hit.get("evidence_json")
    if isinstance(nested, dict):
        for key in ("book", "file", "figure", "asset"):
            val = nested.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def _asset_update_payload(assets, *, xml_only=False):
    """Build (has_workbooks_bool, impact_signals_patch_dict) from process() asset counts."""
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
            if paper.get("rescan_kind") in ("v6", "v7", "v8", "v9", "v10", "v10b", "v12", "v13", "v14", "v15", "v16", "v16_numeric", "panel_idx", "v21_img"):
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
            # Batch-fetch confirmed (scanner_name, asset_name) pairs for batch_v10/v11/v12/v14
            # hits so we never re-insert a hit on an asset a curator already confirmed,
            # while still surfacing hits on untouched workbooks/figures of the same paper.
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
            if any(
                scanner_name(h).startswith(_dedup_prefixes) for h in hits
            ):
                for row in db.execute(
                    """SELECT DISTINCT sh.scanner_name,
                              COALESCE(
                                NULLIF(sh.evidence_json->>'book', ''),
                                NULLIF(sh.evidence_json->>'file', ''),
                                NULLIF(sh.evidence_json->>'figure', ''),
                                NULLIF(sh.evidence_json->'evidence_json'->>'figure', ''),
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
                nested = hit.get("evidence_json")
                if name.startswith("batch_v21/") and isinstance(nested, dict) and "cluster" in nested:
                    evidence["cluster"] = nested["cluster"]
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


def rust(root, *, fast=False):
    out = root / "rust.jsonl"
    subprocess.run(
        [
            "science-audit-scanners",
            "--threads",
            os.getenv("BATCH_RUST_THREADS", "4"),
            "--gencode",
            os.environ["GENCODE"],
            "scan",
            "--modules",
            "stats,reagent" if fast else "stats,reagent,pdf",
            "--input",
            str(root),
            "--out",
            str(out),
        ],
        check=True,
        timeout=180,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    return [
        row
        for line in out.read_text().splitlines()
        if (row := json.loads(line))["tier"] == "high"
    ]


def convert(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v).__name__)


HIGH_FP_RULES = {
    "vertical_splice",
    "sub_band_clone",
    "dots_clone",
    "facs_constellation",
    "raw_replicate_formula",
}

# Empirically 0.0% TP across >= 5 reviewed production hits (288+ wasted reviews, 13.9k backlog noise).
# Skipped by default in worker.scan() unless BATCH_INCLUDE_ZERO_TP=1.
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


def skip_high_fp():
    return os.getenv("BATCH_SKIP_HIGH_FP", "0") == "1"


def include_zero_tp():
    return os.getenv("BATCH_INCLUDE_ZERO_TP", "0") == "1"


def fast_mode():
    if images_only_mode():
        return False
    # v12_rescan, v13_rescan, v14_rescan, and panel_index_backfill need images/PDFs.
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


def _dedup_by_sha256(paths, max_bytes=100 << 20):
    """Deduplicate identical downloaded mirror files (e.g. S3 vs publisher MOESM)."""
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


def reserved_leads(hits, labels):
    # Group first so a prolific rule cannot exhaust the paper budget.
    grouped = list(leads(hits, labels))
    if len(grouped) > 256:
        priority_rules = V21_RULES | V20_RULES | V19_RULES | V18_RULES | V17_RULES | V16_RULES | V15_RULES | V14_RULES | V13_RULES | V11_RULES | V10_RULES | source_data_forensics_v9.V9_RULES
        grouped.sort(key=lambda h: h["rule"] not in priority_rules)
        print(f"paper hit cap dropped {len(grouped)-256} rules", flush=True)
    return grouped[:256]


def _extract_candidate_ncts(record):
    """Extract deduplicated NCT IDs from grade_s_candidates citing_ncts / impact_signals."""
    if not isinstance(record, dict):
        return []
    raw_items = []
    citing = record.get("citing_ncts")
    if isinstance(citing, str):
        with suppress(json.JSONDecodeError):
            citing = json.loads(citing)
    if isinstance(citing, (list, tuple, set)):
        raw_items.extend(citing)
    signals = record.get("impact_signals")
    if isinstance(signals, str):
        with suppress(json.JSONDecodeError):
            signals = json.loads(signals)
    if isinstance(signals, dict):
        ctgov = signals.get("ctgov")
        if isinstance(ctgov, dict) and isinstance(ctgov.get("nct_ids"), (list, tuple, set)):
            raw_items.extend(ctgov["nct_ids"])
    out = []
    seen = set()
    for val in raw_items:
        for digits in clinical_omics_registry.NCT_RX.findall(str(val or "")):
            nct = "NCT" + digits
            if nct not in seen:
                seen.add(nct)
                out.append(nct)
    return out


@source_data_forensics.shared_workbooks()
def scan(root, *, panel_emitter=None, numeric_emitter=None, paper_meta=None, hint_ncts=None):
    candidate_ncts = (
        _extract_candidate_ncts(paper_meta)
        if hint_ncts is None
        else [n for n in hint_ncts if n]
    )
    rescan = rescan_mode()
    v5_only = v5_rescan_mode()
    v6_only = v6_rescan_mode()
    v7_only = v7_rescan_mode()
    v8_only = v8_rescan_mode()
    v9_only = v9_rescan_mode()
    v10_only = v10_rescan_mode()
    v10b_only = v10b_rescan_mode()
    v12_only = v12_rescan_mode()
    v13_only = v13_rescan_mode()
    v14_only = v14_rescan_mode()
    v15_only = v15_rescan_mode()
    v16_only = v16_rescan_mode()
    v16_idx_only = v16_numeric_index_mode()
    images_only = images_only_mode()
    figures_only = figures_only_mode()
    fast = fast_mode()
    files = sorted(
        f
        for f in root.iterdir()
        if (not fast and (not figures_only or f.suffix.lower() in FIGURES))
        or f.suffix.lower() in XML
        or (
            (v5_only or v6_only or v7_only or v8_only or v9_only or v10_only or v10b_only or v15_only or v16_only or v16_idx_only)
            and f.suffix.lower() in BOOKS
        )
    )
    images = {}
    pixels = 0
    if not fast and not v14_only and not v15_only and not v16_only and not v16_idx_only:
        for f in files:
            if f.suffix.lower() in FIGURES:
                with Image.open(f) as im:
                    pixels += im.width * im.height
                    if pixels > 320_000_000 or im.width * im.height > 40_000_000:
                        raise ValueError("pixel budget")
                image = cv.imread(str(f))
                if image is None:
                    raise ValueError("unreadable figure")
                if min(image.shape[:2]) >= 12:
                    images[f.name] = image
    has_docs = any(f.suffix.lower() in XML | {".pdf"} for f in files)
    if v6_only or v7_only or v8_only or v9_only or v10_only or v10b_only or v12_only or v13_only or v14_only or v15_only or v16_only or v16_idx_only or figures_only or not has_docs:
        hits = []
    elif v5_only:
        hits = [
            h
            for h in rust(root, fast=True)
            if h["rule"] in ("duplicate_reagent_sequence", "wrong_gene_primers", "wrong_gene_knockdown", "identical_fwd_rev_primer")
        ]
    else:
        hits = [] if rescan else rust(root, fast=fast)
    books = [f for f in files if f.suffix.lower() in BOOKS]
    if numeric_emitter is not None and books:
        try:
            meta = dict(paper_meta or {"paper_id": Path(root).name})
            meta.setdefault("paper_id", Path(root).name)
            xml_for_idx = [f for f in files if f.suffix.lower() in XML]
            numeric_emitter.add_paper(meta, _dedup_by_sha256(books), xml_paths=xml_for_idx or None)
        except Exception:
            pass
    if books and not v12_only and not v13_only and not v14_only and not v16_only and not v16_idx_only and not figures_only:
        disclosed = source_data_forensics_v8.disclosed_books(
            books, (f for f in files if f.suffix.lower() in XML)
        )
        if v15_only:
            hits.extend(
                source_data_forensics_v15.scan_paper(
                    books,
                    disclosed=disclosed,
                    xml=(f for f in files if f.suffix.lower() in XML),
                )
            )
            book_hits = []
        elif v10_only or v10b_only or not rescan:
            book_hits = source_data_forensics_v10.scan_paper(
                books,
                disclosed=disclosed,
                xml=(f for f in files if f.suffix.lower() in XML),
                only=v10_only or v10b_only,
            )
            if not rescan:
                hits.extend(
                    source_data_forensics_v15.scan_paper(
                        books,
                        disclosed=disclosed,
                        xml=(f for f in files if f.suffix.lower() in XML),
                    )
                )
        elif v9_only:
            book_hits = source_data_forensics_v9.scan_paper(
                books,
                disclosed=disclosed,
                xml=(f for f in files if f.suffix.lower() in XML),
                only=True,
            )
        else:
            book_hits = source_data_forensics.scan_paper(books, disclosed=disclosed)
        if v8_only:
            # Include the expanded legacy checks with their original scanner names.
            hits.extend(h for h in book_hits if h["rule"] in V8_RULES | {"seeded_stream", "seeded_stream_affine"})
        elif v7_only or v6_only or v5_only:
            rules = V7_RULES if v7_only else V6_RULES if v6_only else V5_RULES
            hits.extend(h for h in book_hits if h["rule"] in rules)
        elif v10b_only:
            hits.extend(h for h in book_hits if h["rule"] in V10_NEW_RULES)
        else:
            hits.extend(book_hits)
    for f in files:
        if v8_only or v9_only or v10_only or v10b_only or v12_only or v13_only or v14_only or v15_only or v16_only or v16_idx_only or figures_only:
            continue
        if not v5_only and not v6_only and not v7_only and f.suffix.lower() in XML | {".pdf"}:
            hits.extend(clinical_diag_forensics.scan(f, segmentation_only=rescan))
        if not v6_only and not v7_only and f.suffix.lower() in XML:
            if not v5_only:
                hits.extend(xml_forensics_v4.scan_xml(f))
            hits.extend(xml_forensics_v5.scan_xml(f))
        if f.suffix.lower() in XML and (v7_only or not rescan):
            hits.extend(xml_forensics_v7.scan_xml(f))
    if not fast and not v12_only and not v13_only and not v14_only and not v15_only and not v16_only and not v16_idx_only and not figures_only:
        if skip_high_fp():
            hits.extend(visual_sift_forensics.scan(images))
            polar_fn = getattr(facs_colony_forensics, "scan_polar", facs_colony_forensics.scan)
            hits.extend(polar_fn(images))
        else:
            for engine in (blot_splice_forensics, visual_sift_forensics, facs_colony_forensics):
                hits.extend(engine.scan(images))
    if not fast and not v14_only and not v15_only and not v16_only and not v16_idx_only:
        # Collect SIFT hits across the paper so scale_bar_conflict can reuse
        # homographies (both within-figure and cross-figure) without redundant matching.
        paper_sift_hits: list = []
        if not v12_only and not v13_only:
            paper_sift_hits = [
                h
                for h in hits
                if isinstance(h.get("a"), (list, tuple))
                and isinstance(h.get("b"), (list, tuple))
            ]
        # Build figure caption lookup for the DAPI/mirror/v13 caption guards.
        xml_fig_captions: dict = {}
        try:
            xml_fig_captions = captions(f.read_bytes() for f in files if f.suffix.lower() in XML)
        except Exception:
            pass
        # WM-V12-596: correction/erratum reprints re-show already-published figures.
        correction_paper = False
        try:
            correction_paper = any(
                visual_forensics_v12.is_correction_article_xml(f.read_bytes())
                for f in files
                if f.suffix.lower() in XML
            )
        except Exception:
            pass
        if not correction_paper:
            eligible_images: dict = {}
            eligible_captions: dict = {}
            for f in files:
                if f.suffix.lower() not in FIGURES or f.name not in images:
                    continue
                name = re.sub(r"^\d+-", "", f.name) if images_only else f.name
                fig_caption = xml_fig_captions.get(name, "") or xml_fig_captions.get(Path(name).stem, "")
                if visual_forensics_v12.is_reprint_or_abstract_figure(name, fig_caption):
                    continue
                eligible_images[f.name] = images[f.name]
                if fig_caption:
                    eligible_captions[f.name] = fig_caption
            if eligible_images:
                if not v13_only and not figures_only:
                    try:
                        hits.extend(
                            visual_forensics_v12.scan_paper_v12(
                                eligible_images,
                                captions_by_name=eligible_captions,
                                existing_sift_hits=paper_sift_hits or None,
                                max_panels=60,
                            )
                        )
                    except Exception:
                        pass
                if not v12_only and not figures_only:
                    try:
                        hits.extend(
                            visual_forensics_v13.scan_paper_v13(
                                eligible_images,
                                captions_by_name=eligible_captions,
                                max_panels=60,
                                max_strips=60,
                            )
                        )
                    except Exception:
                        pass
                if images_only:
                    hits.extend(visual_sift_forensics.scan(eligible_images))
                if images_only or not rescan:
                    hits.extend(visual_transforms_v21.scan_paper(eligible_images))
                if panel_emitter is not None:
                    try:
                        meta = dict(paper_meta or {"paper_id": Path(root).name})
                        meta.setdefault("paper_id", Path(root).name)
                        panel_emitter.add_paper(meta, eligible_images, eligible_captions)
                    except Exception:
                        if images_only:
                            raise
    if v14_only or not rescan:
        dedup_files = _dedup_by_sha256(files)
        xml_files = [f for f in dedup_files if f.suffix.lower() in XML]
        pdf_files = [f for f in dedup_files if f.suffix.lower() == ".pdf"]
        xlsx_files = [f for f in dedup_files if f.suffix.lower() == ".xlsx"]
        book_files = [f for f in dedup_files if f.suffix.lower() in BOOKS]
        primary_xml = xml_files[0] if xml_files else None

        # --- batch_v14: 7 empirically validated novel forensic tracks ---
        if xml_files:
            try:
                hits.extend(preprint_registry_text_forensics.scan_paper(xml_files))
            except Exception:
                pass
            try:
                hits.extend(
                    reagent_bio_forensics.scan_paper(
                        xml_files,
                        mouse_gencode=os.environ.get("GENCODE_MOUSE"),
                        human_gencode=os.environ.get("GENCODE"),
                    )
                )
            except Exception:
                pass
            run_ctgov = bool(candidate_ncts) and not v14_only
            for xf in xml_files:
                try:
                    hits.extend(
                        clinical_omics_registry.scan_xml(
                            xf,
                            enable_ctgov=run_ctgov,
                            enable_carlisle=True,
                            enable_geo=False,
                            hint_ncts=candidate_ncts or None,
                        )
                    )
                except Exception:
                    pass
        if xml_files or book_files:
            try:
                hits.extend(
                    microdata_psychometrics_forensics.scan_paper(
                        xml_files + book_files, xml=primary_xml
                    )
                )
            except Exception:
                pass
            try:
                hits.extend(
                    omics_deg_forensics.scan_paper(
                        book_files + xml_files, xml=xml_files or None
                    )
                )
            except Exception:
                pass
        if xlsx_files or (pdf_files and not fast and include_zero_tp()):
            try:
                hits.extend(
                    container_hidden_history.scan_paper(
                        xlsx_files + (pdf_files if (not fast and include_zero_tp()) else []),
                        xml=primary_xml,
                    )
                )
            except Exception:
                pass
        if book_files or (pdf_files and not fast):
            try:
                hits.extend(
                    spectroscopy_forensics.scan_paper(
                        book_files + (pdf_files if not fast else []),
                        xml=xml_files or None,
                    )
                )
            except Exception:
                pass
        if not fast:
            fig_and_pdf = [
                f for f in dedup_files if f.suffix.lower() in FIGURES | {".pdf"}
            ]
            if fig_and_pdf:
                try:
                    hits.extend(
                        microscopy_blot_raw_forensics.scan_paper(
                            fig_and_pdf, xml=primary_xml
                        )
                    )
                except Exception:
                    pass
            # --- batch_v11: audited high-precision PDF/cross-modal tracks ---
            if pdf_files:
                try:
                    hits.extend(vector_plot_forensics.scan_paper(pdf_files))
                except Exception:
                    pass
                for pf in pdf_files[:2]:
                    try:
                        hits.extend(
                            cross_modal_closure.scan_paper(
                                pdf_path=pf,
                                xml_path=primary_xml,
                                enable_consort=False,
                            )
                        )
                    except Exception:
                        pass
                if xlsx_files:
                    try:
                        hits.extend(
                            figure_vs_sourcedata.scan_paper(
                                pdf_files, xlsx_files, xml_files
                            )
                        )
                    except Exception:
                        pass
        gc.collect()
    if (v16_only or not rescan) and not v16_idx_only:
        dedup_v16 = _dedup_by_sha256(files)
        v16_xml = [f for f in dedup_v16 if f.suffix.lower() in XML]
        v16_pdf = [f for f in dedup_v16 if f.suffix.lower() == ".pdf"]
        v16_books = [f for f in dedup_v16 if f.suffix.lower() in BOOKS]
        v16_primary_xml = v16_xml[0] if v16_xml else None
        if v16_books or v16_xml:
            try:
                hits.extend(
                    qpcr_pharma_forensics.scan_paper(
                        v16_books + v16_xml, xml=v16_primary_xml
                    )
                )
            except Exception:
                pass
            try:
                hits.extend(
                    genetics_pk_forensics.scan_paper(
                        v16_xml + v16_books, xml=v16_primary_xml
                    )
                )
            except Exception:
                pass
        if v16_books or v16_xml or (v16_pdf and not fast):
            try:
                hits.extend(
                    materials_physics_forensics.scan_paper(
                        v16_books + v16_xml + (v16_pdf if not fast else []),
                        xml=v16_primary_xml,
                    )
                )
            except Exception:
                pass
        if v16_pdf and not fast:
            try:
                hits.extend(
                    km_step_lattice.scan_paper(v16_pdf[:2], xml=v16_primary_xml)
                )
            except Exception:
                pass
            try:
                hits.extend(km_hr_forensics.scan_paper(v16_pdf[:2]))
            except Exception:
                pass
            if not rescan:
                supp_pdfs = [
                    pf
                    for pf in v16_pdf
                    if not re.search(r"(?:^|\d+-)PMC\d+(?:\.\d+)?\.pdf$", pf.name, re.I)
                    and re.search(
                        r"(?:moesm|supp|esm|mmc|appendix|additional|media|extended|source|(?:^|[._-])s\d+\b|(?:^|[._-])si(?:[._-]|$))",
                        pf.name,
                        re.I,
                    )
                ]
                supp_out = Path(root) / "_supp_pdf_imgs"
                supp_records = []
                for pf in supp_pdfs[:6]:
                    try:
                        supp_records.extend(
                            supp_pdf_image_extract.extract_supp_pdf_images(
                                pf, supp_out, render=True, max_pages=40
                            )
                        )
                    except Exception:
                        pass
                if supp_records:
                    main_fig_paths = [
                        f for f in dedup_v16 if f.suffix.lower() in FIGURES
                    ]
                    try:
                        supp_hits = supp_pdf_image_extract.scan_supp_pdf_images(
                            supp_records, main_figures=main_fig_paths
                        )
                        for sh in supp_hits:
                            if sh.get("rule") != "sift_overlap":
                                continue
                            if not (
                                (sh.get("inliers") or 0) >= 45
                                and (sh.get("zncc") or 0) >= 0.88
                            ):
                                continue
                            a_ref = [Path(sh["a"][0]).name, sh["a"][1]]
                            b_ref = [Path(sh["b"][0]).name, sh["b"][1]]
                            if (
                                "-render-" in a_ref[0]
                                and "-render-" in b_ref[0]
                                and a_ref[1] == b_ref[1]
                            ):
                                continue
                            hits.append(
                                dict(
                                    sh,
                                    rule="supp_pdf_sift_overlap",
                                    a=a_ref,
                                    b=b_ref,
                                    file=a_ref[0],
                                )
                            )
                    except Exception:
                        pass
                    if panel_emitter is not None:
                        try:
                            supp_imgs = {}
                            for rec in supp_records[:24]:
                                p = Path(rec["path"])
                                img = cv.imread(str(p))
                                if img is not None:
                                    supp_imgs[p.name] = img
                            if supp_imgs:
                                meta = dict(paper_meta or {"paper_id": Path(root).name})
                                meta.setdefault("paper_id", Path(root).name)
                                panel_emitter.add_paper(meta, supp_imgs, {})
                        except Exception:
                            pass
        fcs_files = [f for f in dedup_v16 if f.suffix.lower() == ".fcs"]
        if len(fcs_files) >= 2 and not fast:
            try:
                hits.extend(fcs_raw_forensics.scan_paper(fcs_files))
            except Exception:
                pass
        if v16_xml or v16_books or (v16_pdf and not fast):
            try:
                hits.extend(
                    discovery_flywheel_v18.scan_paper(
                        xml_paths=v16_xml,
                        workbook_paths=v16_books,
                        pdf_paths=(v16_pdf[:2] if not fast else ()),
                    )
                )
            except Exception:
                pass
        if v16_books:
            with suppress(Exception):
                hits.extend(high_prec_v19.scan_paper(workbook_paths=v16_books))
        with suppress(Exception):
            hits.extend(
                closures_v20.scan_paper(
                    xml_paths=v16_xml,
                    workbook_paths=v16_books,
                    image_paths=([root / name for name in images] if not fast else ()),
                )
            )
        if v16_only and v16_xml:
            for xf in v16_xml:
                try:
                    hits.extend(
                        clinical_omics_registry.scan_xml(
                            xf,
                            enable_ctgov=bool(candidate_ncts),
                            enable_carlisle=True,
                            enable_geo=False,
                            hint_ncts=candidate_ncts or None,
                        )
                    )
                except Exception:
                    pass
    if skip_high_fp():
        hits = [h for h in hits if h.get("rule") not in HIGH_FP_RULES]
    if not include_zero_tp():
        hits = [h for h in hits if h.get("rule") not in ZERO_TP_RULES]
    manifest_path = Path(root) / "_archive_manifest.json"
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
    labels = (
        captions(f.read_bytes() for f in files if f.suffix.lower() in XML)
        if hits and not fast
        else {}
    )
    return json.loads(
        json.dumps(reserved_leads(hits, labels), default=convert, allow_nan=False)
    )


def valid_identifier(pmc):
    return (
        isinstance(pmc, str)
        and len(pmc) <= 255
        and ".." not in pmc
        and bool(re.fullmatch(r"(?:PMC\d+|PMID\d+|DOI_[A-Za-z0-9._-]+)", pmc))
    )


def process(paper, *, panel_emitter=None, numeric_emitter=None):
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
        paper_meta = (
            {
                "paper_id": pmc,
                "doi": paper.get("doi") or "",
                "year": paper.get("year") or 0,
                "journal": paper.get("journal") or "",
                "title": paper.get("title") or "",
            }
            if (panel_emitter is not None or numeric_emitter is not None)
            else None
        )
        candidate_ncts = _extract_candidate_ncts(paper)
        return (
            scan(
                root,
                panel_emitter=panel_emitter,
                numeric_emitter=numeric_emitter,
                paper_meta=paper_meta,
                hint_ncts=candidate_ncts or None,
            ),
            provider,
            assets,
        )
    finally:
        shutil.rmtree(root)


def main():
    cv.setNumThreads(1)
    env = os.environ
    index = int(env.get("CLOUD_RUN_TASK_INDEX", 0))
    tasks = int(env.get("CLOUD_RUN_TASK_COUNT", 1))
    job = env.get("BATCH_JOB_ID") or env.get("CLOUD_RUN_EXECUTION") or str(uuid.uuid4())
    limit = int(env.get("BATCH_MAX_PAPERS", 50))
    claim_size = max(1, int(env.get("BATCH_CLAIM_SIZE", 10)))
    soft_deadline = float(env.get("BATCH_SOFT_DEADLINE_SEC", 0))
    corpus = env.get("BATCH_CORPUS_FILTER", "all")
    start = time.monotonic()
    count = failed = 0

    def log(**fields):
        print(json.dumps(dict(job=job, task=index, tasks=tasks, **fields)), flush=True)

    panel_emitter = None
    panel_index_target = env.get("BATCH_EMIT_PANEL_INDEX_GCS") or env.get("BATCH_EMIT_PANEL_INDEX_DIR")
    if images_only_mode() and not panel_index_target:
        raise ValueError("images_only requires a panel index destination")
    if panel_index_target:
        from .panel_index import PanelIndexEmitter, VisualEmbedder

        embedder = VisualEmbedder(allow_fallback=not images_only_mode() and not env.get("SSCD_ONNX_PATH"))
        panel_emitter = PanelIndexEmitter(
            panel_index_target,
            embedder=embedder,
            flush_every_papers=int(env.get("BATCH_PANEL_INDEX_FLUSH_PAPERS", 50)),
            flush_interval_sec=float(env.get("BATCH_PANEL_INDEX_FLUSH_SEC", 300)),
            worker_id=f"{job}_{index}",
        )
        log(
            panel_index_ready=True,
            panel_index_target=panel_index_target,
            embedder_version=embedder.embedder_version,
            is_fallback=embedder.is_fallback,
        )

    numeric_emitter = None
    numeric_index_target = env.get("BATCH_EMIT_NUMERIC_INDEX_GCS") or env.get("BATCH_EMIT_NUMERIC_INDEX_DIR")
    if numeric_index_target and not images_only_mode():
        from .numeric_index import NumericIndexEmitter

        numeric_emitter = NumericIndexEmitter(
            numeric_index_target,
            flush_every_papers=int(env.get("BATCH_NUMERIC_INDEX_FLUSH_PAPERS", 40)),
            flush_interval_sec=float(env.get("BATCH_NUMERIC_INDEX_FLUSH_SEC", 300)),
            worker_id=f"{job}_{index}",
        )

    held = []

    def commit(paper, hits, error, assets, report):
        try:
            state, ids = with_db(
                lambda db: finish(db, paper, hits, error, assets=assets)
            )
        except LostClaim:
            log(pmcid=paper["pmcid"], lost_claim=True)
            return
        log(pmcid=paper["pmcid"], state=state, ids=ids, assets=assets, **report)

    def settle(force=False):
        if not held:
            return
        if numeric_emitter is not None and numeric_emitter.has_pending():
            if not (force or numeric_emitter.should_flush()):
                return
            retrying(numeric_emitter.flush, Exception)
        if panel_emitter is not None and panel_emitter.has_pending():
            if not (force or panel_emitter.should_flush()):
                return
            retrying(panel_emitter.flush, Exception)
        while held:
            commit(*held[0])
            held.pop(0)

    stop = Shutdown()
    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        # Requeue leases beyond the job's one-hour task deadline. The timestamp
        # fence in finish() prevents late results overwriting a new claim.
        if index == 0 and not rescan_mode():
            with_db(lambda db: db.execute("""UPDATE grade_s_candidates SET scan_status='pending',
                batch_job_id=NULL,claimed_at=NULL,updated_at=now()
                WHERE scan_status='claimed' AND claimed_at < now()-interval '65 minutes'"""))
        while count < limit and not stop.requested:
            if soft_deadline > 0 and (time.monotonic() - start) >= soft_deadline:
                log(soft_deadline_reached=True, elapsed=round(time.monotonic() - start, 1))
                break
            batch = with_db(
                lambda db: claim(db, job, min(claim_size, limit - count), corpus)
            )
            if not batch:
                break
            for paper in batch:
                if stop.requested:
                    break
                if soft_deadline > 0 and (time.monotonic() - start) >= soft_deadline:
                    break
                t = time.monotonic()
                error = provider = assets = None
                hits = []
                try:
                    stop.interruptible = True
                    try:
                        hits, provider, assets = process(
                            paper,
                            panel_emitter=panel_emitter,
                            numeric_emitter=numeric_emitter,
                        )
                    finally:
                        stop.interruptible = False
                except Interrupted:
                    break
                except RateLimited as exc:
                    with_db(lambda db: defer(db, paper))
                    log(pmcid=paper["pmcid"], deferred=str(exc))
                    count += 1
                    settle()
                    continue
                except Exception as exc:  # noqa: BLE001 -- isolate malformed public inputs
                    failed += 1
                    import traceback

                    frame = traceback.extract_tb(exc.__traceback__)[-1]
                    error = (
                        f"{type(exc).__name__} {Path(frame.filename).name}:{frame.lineno}"
                    )
                    if (
                        isinstance(exc, subprocess.CalledProcessError)
                        and b"page operation limit" in exc.stderr
                    ):
                        error = "Rust PDF page operation limit"
                    if isinstance(exc, FetchError):
                        error += " " + str(exc)
                report = dict(
                    error=error, source=provider, seconds=round(time.monotonic() - t, 3)
                )
                done = (paper, hits, error, assets, report)
                if (
                    (numeric_emitter is not None and (assets or {}).get("workbooks"))
                    or (figures_only_mode() and panel_emitter is not None and (assets or {}).get("figures"))
                ):
                    held.append(done)
                else:
                    commit(*done)
                count += 1
                settle()
    finally:
        try:
            settle(force=True)
            if numeric_emitter is not None:
                numeric_emitter.close()
        finally:
            if panel_emitter is not None:
                panel_emitter.close()
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    if stop.requested:
        log(stopped_by_signal=True)
    log(done=count, failed=failed, seconds=round(time.monotonic() - start, 3))
    if count and failed == count:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except psycopg.Error as exc:
        print(
            json.dumps({"error": type(exc).__name__, "sqlstate": exc.sqlstate}),
            flush=True,
        )
        raise SystemExit(1) from None
