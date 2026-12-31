"""Offline checks for the notice checker used by audit workers."""

import pytest

from scripts import notice_check


@pytest.mark.parametrize("direct", [[], [{"DOI": "10.5555/NOTICE", "type": "correction"}]])
def test_crossref_update_types_are_specific_to_the_target(monkeypatch, tmp_path, direct):
    monkeypatch.setattr(notice_check, "CACHE_DIR", tmp_path)
    paper = "10.5555/paper"
    responses = iter([
        {"message": {
            "DOI": paper,
            "updated-by": direct,
            "update-to": [{"DOI": "10.5555/older", "type": "erratum"}],
        }},
        {"message": {"items": [{
            "DOI": "10.5555/notice",
            "type": "journal-article",
            "title": ["Publisher notice"],
            "update-to": [
                {"DOI": "10.5555/other", "type": "retraction"},
                {"DOI": "10.5555/PAPER", "type": "correction"},
                {"DOI": paper, "type": "correction"},
            ],
        }]}},
    ])
    monkeypatch.setattr(notice_check, "_get_json", lambda *a, **kw: next(responses))

    result = notice_check.check_crossref(None, paper)

    assert result["updated_by"] == [{
        "doi": "10.5555/notice",
        "type": "journal-article",
        "title": "Publisher notice",
        "update_types": ["correction"],
    }]
    assert result["updated_by_count"] == 1
    assert result["update_to"] == [{"DOI": "10.5555/older", "type": "erratum"}]
    assert notice_check.check_crossref(None, paper) == result


def test_crossref_keeps_direct_updates_when_reverse_lookup_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(notice_check, "CACHE_DIR", tmp_path)
    notice_check._write_cache("crossref", "10.5555/original", {"updated_by": [], "updated_by_count": 0})
    responses = iter([
        {"message": {"DOI": "10.5555/original", "updated-by": [
            {"DOI": "10.5555/notice", "type": "retraction"},
        ]}},
        {"_error": "HTTP 503"},
    ])
    monkeypatch.setattr(notice_check, "_get_json", lambda *a, **kw: next(responses))

    result = notice_check.check_crossref(None, "10.5555/original")

    assert result["updated_by_count"] == 1
    assert result["updated_by"] == [{
        "doi": "10.5555/notice", "type": None, "title": "", "update_types": ["retraction"],
    }]
    assert result["error"] == "HTTP 503"
