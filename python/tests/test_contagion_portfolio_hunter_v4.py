"""V4 control pairs and offline admission checks."""

from pathlib import Path

import cv2 as cv
import pytest

from tests.test_contagion_portfolio_hunter import OID, article
from tests.test_intrapaper_multimodal_forensics_v2 import bright
from tests.test_within_panel_clonestamp_blot_splice_scanner import photo, strip
from tools.scanners import contagion_portfolio_hunter_v4 as hunter


def test_sweeps_write_to_separate_folders():
    assert (
        len({hunter.ROOT, hunter.previous.ROOT, hunter.engine.W21, hunter.engine.W25})
        == 4
    )
    assert hunter.engine.ROOT == hunter.v.ROOT == hunter.ROOT


def test_teams():
    assert hunter.overlap(article(), article(org="Beta University"))
    assert hunter.overlap(article(oid=OID), article(given="A", oid=OID))
    assert hunter.overlap(
        article(co=["Ben", "Cara"]), article(given="Bob", co=["Ben", "Cara"])
    )
    assert not hunter.overlap(article(), article(given="Bob"))


@pytest.mark.parametrize(
    "change",
    [
        {"given": "A"},
        {"org": "Beta University"},
        {"city": "Oxford"},
        {"oid": "0000-0003-3308-4127"},
        {"org": "Beta University", "co": ["Ben", "Cara"]},
    ],
)
def test_homonym(change):
    assert not hunter.v.identify(
        article(oid=OID, co=["Ben", "Cara"]), article(**change)
    )


@pytest.mark.parametrize("oid,tier", [(OID, "orcid"), ("", "institution")])
def test_crossref(oid, tier):
    row = {
        "doi": "10.1/test",
        "links": hunter.v.identify(article(oid=OID), article(oid=oid)),
    }
    cr = {
        "DOI": row["doi"],
        "author": [{"given": "Alex", "family": "Lee", "ORCID": OID}],
    }
    assert hunter.engine.corroborate(row, cr)["tier"] == tier
    cr["author"][0]["ORCID"] = "0000-0003-3308-4127"
    assert not hunter.engine.corroborate(row, cr)


@pytest.mark.parametrize("kind", ["cell", "colony", "lane", "stamp"])
def test_clone_integration(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(hunter, "ROOT", tmp_path)
    cv.setNumThreads(1)
    a = strip()
    if kind == "lane":
        a[:, 120:160] = a[:, :40][:, ::-1]
    elif kind == "stamp":
        a[:16, 145:161] = a[:16, 2:18]
    else:
        a = photo(kind, "180")
    b = strip() if kind in ("lane", "stamp") else bright(701 + (kind == "cell"))
    for im, expected in [(a, True), (b, False)]:
        f = tmp_path / "papers/S/P/figure.png"
        f.parent.mkdir(exist_ok=True, parents=True)
        assert cv.imwrite(str(f), im)
        hits = hunter.clone_scan(f)["hits"]
        assert bool(hits) == expected
        for hit in hits:
            assert hunter.digest(Path(hit["overlay"])) == hit["sha"]
            assert hit["kind"] == {"lane": "W2a", "stamp": "W2b"}.get(kind, "W1")


def test_affiliation_alias():
    def institution(org, city="Binzhou", department="Breast Surgery", oid=OID):
        a = article(org=org, city=city, oid=oid)
        a["authors"][0]["aff"][0]["raw"] = f"Department of {department}, {org}, {city}"
        return a

    a = institution("Affiliated Hospital of Binzhou Medical University")
    b = "Binzhou Medical University Hospital"
    assert hunter.identify("PMC7519869", a, institution(b, oid=""))
    for change in [
        {"department": "Other"},
        {"city": "London"},
        {"oid": "0000-0003-3308-4127"},
    ]:
        assert not hunter.identify(
            "PMC7519869", a, institution(b, **({"oid": ""} | change))
        )
