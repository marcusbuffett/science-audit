from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from contextlib import closing
from functools import lru_cache
from itertools import islice
from pathlib import Path

import cv2 as cv
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]

from batch_scanner import safe_etree
from batch_scanner.detectors import visual_sift_forensics as visual
from batch_scanner.detectors.supp_pdf_image_extract import (
    describe,
    panels,
    phash,
    working_panel,
)
from batch_scanner.image_embeddings import digest, root

SCHEMA = pa.schema(
    [
        ("paper", pa.string()),
        ("authors", pa.list_(pa.string())),
        ("path", pa.string()),
        ("sha256", pa.string()),
        ("box", pa.list_(pa.int32(), 4)),
        ("shape", pa.list_(pa.int32(), 2)),
        ("phash", pa.list_(pa.uint64())),
        ("dhash", pa.list_(pa.uint64())),
        ("xy", pa.binary()),
        ("sift", pa.binary()),
        ("pooled", pa.binary()),
    ]
)
PROJECTION = np.random.default_rng(42).standard_normal((128, 24), dtype=np.float32)


def paper_metadata(folder):
    names = []
    paper = folder.name
    pmcid = None
    for filename in ("manifest.json", "meta.json", "metadata.json"):
        path = folder / filename
        if path.exists():
            meta = json.loads(path.read_text())
            pmcid = meta.get("pmcid") or pmcid
            paper = str(meta.get("paper_id") or paper)
            names = meta.get("author_names") or meta.get("authors") or []
            if names:
                break
    if not names:
        for path in sorted(folder.glob("*.xml")) + sorted(folder.glob("*.nxml")):
            try:
                doc = safe_etree.parse(path)
            except safe_etree.ParseError:
                continue
            front = doc.find(".//article-meta")
            if front is None:
                continue
            pmcid = (
                front.findtext('article-id[@pub-id-type="pmc"]')
                or front.findtext('article-id[@pub-id-type="pmcid"]')
                or pmcid
            )
            for author in front.findall('.//contrib[@contrib-type="author"]'):
                name = author.find("name")
                names.append(
                    {
                        "name": " ".join(name.itertext()) if name is not None else "",
                        "orcid": author.findtext(
                            'contrib-id[@contrib-id-type="orcid"]'
                        ),
                    }
                )
            break
    if pmcid:
        paper = str(pmcid).strip()
        if paper.isdigit():
            paper = f"PMC{paper}"
    pmc = re.fullmatch(r"PMC(\d+)(?:\.\d+)?", paper.strip(), re.IGNORECASE)
    if pmc:
        paper = f"PMC{pmc[1]}"
    if isinstance(names, str):
        names = re.split("[;|]", names)
    authors = set()
    for name in names:
        if isinstance(name, dict):
            orcid = name.get("orcid") or name.get("ORCID")
            if orcid:
                authors.add("orcid:" + orcid.strip().rstrip("/").split("/")[-1].upper())
            name = (
                name.get("name")
                or name.get("full_name")
                or name.get("display_name")
                or " ".join(
                    [
                        name.get("given") or name.get("given_names") or "",
                        name.get("family") or name.get("surname") or "",
                    ]
                )
            )
        if name:
            authors.add(" ".join(sorted(re.findall(r"[^\W_]+", name.casefold()))))
    return paper, sorted(authors - {""})


def hashes(gray):
    h, w = gray.shape
    views = [gray, gray[h // 6 : h - h // 6, w // 6 : w - w // 6]]
    views.extend(
        gray[y : y + h // 2, x : x + w // 2]
        for y in (0, h - h // 2)
        for x in (0, w - w // 2)
    )
    p, d = [], []
    for view in views:
        if view.std() < 4:
            continue
        thumb = cv.resize(view, (32, 32), interpolation=cv.INTER_AREA)
        for base in (thumb, thumb[:, ::-1]):
            for k in range(4):
                rotated = np.rot90(base, k)
                p.append(phash(rotated))
                small = cv.resize(rotated, (9, 8), interpolation=cv.INTER_AREA)
                d.append(
                    int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]), "big")
                )
    return p, d


def extract_rows(corpus):
    for folder in sorted(corpus.iterdir()):
        if not folder.is_dir():
            continue
        paper, authors = paper_metadata(folder)
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() not in {
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".tif",
                ".tiff",
                ".webp",
            }:
                continue
            image = cv.imread(str(path))
            if image is None:
                print(f"Cannot decode {path}", file=sys.stderr)
                continue
            sha = digest(path)
            for box, crop in panels(image):
                tile = working_panel(crop)
                gray, xy, bins = describe(tile)
                if len(xy) < 18 or gray.std() < 4:
                    continue
                p, d = hashes(gray)
                pooled = root(bins).mean(axis=0, keepdims=True)
                pooled += visual.sift.reflect(pooled)
                yield {
                    "paper": paper,
                    "authors": authors,
                    "path": str(path.relative_to(corpus)),
                    "sha256": sha,
                    "box": box,
                    "shape": gray.shape,
                    "phash": p,
                    "dhash": d,
                    "xy": xy.astype("<f4").tobytes(),
                    "sift": bins.tobytes(),
                    "pooled": pooled.astype("<f4").tobytes(),
                }


def extract(args):
    args.shards.mkdir(parents=True, exist_ok=True)
    if any(args.shards.glob("*.parquet")):
        raise ValueError("Use an empty shard directory to avoid mixing runs")
    rows = extract_rows(args.corpus)
    count = 0
    while batch := list(islice(rows, args.shard_size)):
        path = args.shards / f"panels-{count:09d}.parquet"
        pq.write_table(
            pa.Table.from_pylist(batch, schema=SCHEMA),
            path,
            row_group_size=16,
            compression="zstd",
        )
        count += len(batch)
    print(f"Extracted {count} panels", file=sys.stderr)


def descriptors(row):
    return np.frombuffer(row["sift"], "B").reshape(-1, 128)


def buckets(row, query=False):
    keys = set()
    for kind, name in enumerate(("phash", "dhash")):
        values = row[name] if query else row[name][::8]
        for value in values:
            for band in range(3):
                bits = (value >> (band * 21)) & 0x1FFFFF
                keys.add(((kind * 3 + band) << 21) | bits)
    local = root(descriptors(row)[:96])
    if query:
        local = np.vstack([local, visual.sift.reflect(local)])
    signs = (local - local.mean(axis=1, keepdims=True)) @ PROJECTION > 0
    for code in np.packbits(signs, axis=1):
        keys.add((1 << 24) | int.from_bytes(code, "big"))
    return keys


def build_index(args):
    files = sorted(args.shards.glob("*.parquet"))
    if not files:
        raise ValueError("No Parquet shards")
    ann = None
    if args.usearch:
        from usearch.index import Index

        ann = Index(ndim=128, metric="cos", dtype="f16")
    args.index.mkdir(parents=True, exist_ok=True)
    dbfile = args.index / "panels.sqlite"
    with closing(sqlite3.connect(dbfile)) as db, db:
        db.executescript("""
            DROP TABLE IF EXISTS panels;
            DROP TABLE IF EXISTS buckets;
            DROP TABLE IF EXISTS config;
            CREATE TABLE panels(id INTEGER PRIMARY KEY, paper TEXT, authors TEXT,
                                shard TEXT, row_group INTEGER, offset INTEGER);
            CREATE TABLE buckets(key INTEGER, panel INTEGER);
            CREATE TABLE config(usearch INTEGER);
        """)
        count = 0
        for path in files:
            with pq.ParquetFile(path) as shard:
                for group in range(shard.num_row_groups):
                    rows = shard.read_row_group(
                        group,
                        columns=[
                            "paper",
                            "authors",
                            "phash",
                            "dhash",
                            "sift",
                            "pooled",
                        ],
                    ).to_pylist()
                    for offset, row in enumerate(rows):
                        db.execute(
                            "INSERT INTO panels VALUES(?,?,?,?,?,?)",
                            (
                                count,
                                row["paper"],
                                json.dumps(row["authors"]),
                                path.name,
                                group,
                                offset,
                            ),
                        )
                        db.executemany(
                            "INSERT INTO buckets VALUES(?,?)",
                            ((key, count) for key in buckets(row)),
                        )
                        count += 1
                    if ann is not None:
                        vectors = np.stack(
                            [np.frombuffer(row["pooled"], "<f4") for row in rows]
                        )
                        ann.add(
                            np.arange(count - len(rows), count, dtype="uint64"),
                            vectors,
                            threads=1,
                        )
        db.execute("CREATE INDEX postings ON buckets(key,panel)")
        db.execute(
            "DELETE FROM buckets WHERE key IN (SELECT key FROM buckets GROUP BY key HAVING count(*)>128)"
        )
        if ann is not None:
            ann.save(str(args.index / "pooled.usearch"))
        db.execute("INSERT INTO config VALUES(?)", (args.usearch,))
    print(f"Indexed {count} panels", file=sys.stderr)


def candidates(db, row, ann, top_k):
    keys = tuple(buckets(row, query=True))
    params = ",".join("?" for _ in keys)
    sql = f"""SELECT panel, count(*) AS votes FROM buckets WHERE key IN ({params})
              GROUP BY panel HAVING votes >= 2 ORDER BY votes DESC, panel LIMIT ?"""
    ids = {i for i, _ in db.execute(sql, (*keys, top_k + 1))}
    if ann is not None:
        hits = ann.search(
            np.frombuffer(row["pooled"], "<f4"), count=top_k + 1, threads=1
        )
        ids.update(map(int, hits.keys))
    return ids


def features(row):
    xy = np.frombuffer(row["xy"], "<f4").reshape(-1, 2)
    return visual.sift.Features(
        row["path"], (0, 0, *row["shape"][::-1]), xy, descriptors(row).astype("f")
    )


def query(args):
    @lru_cache(maxsize=16)
    def group(shard, number):
        with pq.ParquetFile(args.shards / shard) as file:
            return file.read_row_group(number).to_pylist()

    def panel(location):
        row = group(location["shard"], location["row_group"])[location["offset"]]
        if row["paper"] != location["paper"]:
            raise ValueError("Shard does not match the index")
        return row

    @lru_cache(maxsize=8)
    def load(path, sha):
        source = args.corpus / path
        if digest(source) != sha:
            raise ValueError(f"Source changed since extraction: {path}")
        return visual.sift.fields.decode(str(source))

    def image(row):
        x, y, w, h = row["box"]
        return working_panel(load(row["path"], row["sha256"])[y : y + h, x : x + w])

    def evidence(row):
        return {
            "paper": row["paper"],
            "path": row["path"],
            "sha256": row["sha256"],
            "box_xywh": row["box"],
            "shape_hw": row["shape"],
        }

    with closing(
        sqlite3.connect(
            (args.index / "panels.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        db.row_factory = sqlite3.Row
        ann = None
        config = db.execute("SELECT usearch FROM config").fetchone()
        if config is None:
            raise ValueError("Incomplete index, rerun build-index")
        if config[0]:
            from usearch.index import Index

            ann = Index.restore(str(args.index / "pooled.usearch"), view=True)
            if ann is None:
                raise ValueError("Missing pooled descriptor index")
        db.execute(
            "CREATE TEMP TABLE pairs(a INTEGER,b INTEGER,PRIMARY KEY(a,b)) WITHOUT ROWID"
        )
        for loc in db.execute("SELECT * FROM panels"):
            a = panel(loc)
            source = features(a)
            authors = set(a["authors"])
            for other in sorted(candidates(db, a, ann, args.top_k)):
                if loc["id"] == other:
                    continue
                target = db.execute(
                    "SELECT * FROM panels WHERE id=?", (other,)
                ).fetchone()
                if target["paper"] == a["paper"] or authors.intersection(
                    json.loads(target["authors"])
                ):
                    continue
                pair = sorted((loc["id"], other))
                if not db.execute(
                    "INSERT OR IGNORE INTO pairs VALUES(?,?)", pair
                ).rowcount:
                    continue
                b = panel(target)
                dest = features(b)
                for mirror in (False, True):
                    model = visual.sift.fit(
                        source, dest, mirror, dest.reflected if mirror else dest.desc
                    )
                    if model is None:
                        continue
                    hit = visual.sift.verify(image(a), image(b), model)
                    if not hit or not np.isfinite([hit["zncc"], hit["null"]]).all():
                        continue
                    matrix = np.array(hit.pop("matrix"))
                    if hit.pop("flip"):
                        matrix = matrix @ np.array(
                            [[-1, 0, b["shape"][1] - 1], [0, 1, 0], [0, 0, 1]]
                        )
                    result = {
                        "a": evidence(a),
                        "b": evidence(b),
                        "mirror": mirror,
                        "matrix_b_to_a": matrix.tolist(),
                        **hit,
                    }
                    print(
                        json.dumps(result, allow_nan=False),
                        file=args.output,
                        flush=True,
                    )
                    break


def main():
    parser = argparse.ArgumentParser(
        description="Index figure panels in CORPUS/PAPER_ID/**. Use manifest.json, meta.json, metadata.json or JATS XML per paper for IDs and authors."
    )
    commands = parser.add_subparsers(required=True)
    for name, run in (
        ("extract", extract),
        ("build-index", build_index),
        ("query", query),
    ):
        cmd = commands.add_parser(name)
        cmd.set_defaults(run=run)
        cmd.add_argument("--shards", type=Path, required=True)
        if run != build_index:
            cmd.add_argument("--corpus", type=Path, required=True)
        if run != extract:
            cmd.add_argument("--index", type=Path, required=True)
        if run == extract:
            cmd.add_argument("--shard-size", type=int, default=512)
        if run == build_index:
            cmd.add_argument(
                "--usearch",
                action="store_true",
                help="Add HNSW retrieval over pooled RootSIFT descriptors",
            )
        if run == query:
            cmd.add_argument("--top-k", type=int, default=10)
            cmd.add_argument(
                "--output",
                type=argparse.FileType("w"),
                default=sys.stdout,
                help="JSONL, default stdout. Matrix maps B to A in resized panel pixels.",
            )
    args = parser.parse_args()
    if getattr(args, "shard_size", 1) < 1 or getattr(args, "top_k", 1) < 1:
        parser.error("Shard size and top-k must be positive")
    cv.setNumThreads(1)
    args.run(args)


if __name__ == "__main__":
    main()
