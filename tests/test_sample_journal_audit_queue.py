"""Unit tests for stratified random-sample audit queue generator."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.sample_journal_audit_queue import select_stratified_sample


def test_select_stratified_sample_is_deterministic_deduped_and_respects_existing():
    candidates = [
        {"id": 1, "paper_id": "PMC1", "journal": "Nature", "scanner_name": "batch_v3/sift_overlap"},
        {"id": 2, "paper_id": "PMC1", "journal": "Nature", "scanner_name": "batch_v3/duplicate_column"},
        {"id": 3, "paper_id": "PMC2", "journal": "Nature", "scanner_name": "batch_v3/sift_overlap"},
        {"id": 4, "paper_id": "PMC3", "journal": "Nature", "scanner_name": "batch_v8/offset_clone_splice"},
        {"id": 5, "paper_id": "PMC10", "journal": "PLoS One", "scanner_name": "batch_v3/sift_overlap"},
        {"id": 6, "paper_id": "PMC11", "journal": "PLoS One", "scanner_name": "batch_v3/sift_overlap"},
    ]

    a = select_stratified_sample(
        candidates, per_journal=2, seed=42, existing_per_journal={"PLoS One": 1}
    )
    b = select_stratified_sample(
        candidates, per_journal=2, seed=42, existing_per_journal={"PLoS One": 1}
    )
    assert a == b

    nat = [r for r in a if r["journal"] == "Nature"]
    plos = [r for r in a if r["journal"] == "PLoS One"]
    assert len(nat) == 2
    assert len({r["paper_id"] for r in nat}) == 2  # deduplicated by paper_id
    assert len(plos) == 1  # respected existing=1 toward target=2
