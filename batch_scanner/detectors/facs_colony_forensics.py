"""Paper-local wrappers for the corpus scanners' geometry and raster controls."""

from tools.scanners import colony_plate_xenograft_tumor_forensics_scanner as polar
from tools.scanners import facs_scatter_constellation_forensics_scanner as flow


def scan_polar(images):
    """Run colony_reuse and tumor_reuse detectors only (decoupled from FACS)."""
    regions = []
    for name, image in images.items():
        regions.extend(polar.locate(image, "local", name))
    hits = []
    for hit in polar.scan(regions)["hits"]:
        hits.append(
            dict(rule="colony_reuse" if hit["kind"] == "C1" else "tumor_reuse", **hit)
        )
    return hits


def scan(images):
    panels = []
    for name, image in images.items():
        panels.extend(dict(p, path=name, paper="local") for p in flow.segment(image))
    hits = []
    for i, j in flow.candidates(panels) if len(panels) > 1 else []:
        a, b = panels[i], panels[j]
        hit = flow.consensus(a, b)
        if not hit:
            continue
        proof = flow.confirm(hit, a, b, [images[p["path"]] for p in (a, b)], [])
        if proof["passed"]:
            hits.append(
                {
                    "rule": "facs_constellation",
                    "a": [a["path"], a["box"]],
                    "b": [b["path"], b["box"]],
                    "matrix": hit["matrix"],
                    "raster": proof,
                }
            )
    hits.extend(scan_polar(images))
    return hits
