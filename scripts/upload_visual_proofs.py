"""Publish only reviewed comparisons. Usage: upload_visual_proofs.py CORPUS [--publish]."""

import argparse
import hashlib
import io
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf
import requests
from audit_db import CONFIRMED, connect, require_env
from google.cloud import storage
from google.oauth2.credentials import Credentials
from PIL import Image
from psycopg.types.json import Jsonb
from xlrd.compdoc import CompDoc

# Independently inspected review sheets where the SQLite record links a
# directory rather than the comparison itself. Keys are v1 finding IDs.
SHEETS = {
    1846: ["oncology_visual_w31/RB-jpeg.png", "oncology_visual_w31/RB-pdf.png"],
    1849: ["oncology_visual_w31/Bax-jpeg.png", "oncology_visual_w31/Bax-pdf.png"],
    2023: ["oncology_visual_w32/PMC5327640_0-detail.png"],
    2112: ["oncology_visual_w32/band0-detail.png"],
    2114: ["contagion_portfolio_v3_w25/verification/PMC3682261/dual.png"],
    2115: ["contagion_portfolio_v3_w25/verification/PMC5302980/dual.png"],
    2233: ["pdf_vector_roc_km_scatter_w27/review/PMC6318225/sheet.png"],
    2306: ["contagion_portfolio_v5_w28/verification/PMC9044631/figure5H.png"],
    2787: ["contagion_portfolio_v8_w32/verification/PMC3418296/paired.png"],
    **{i: [f"oncology_visual_w42/v{i}.png"] for i in (2692, 2693, 2695)},
    **{i: [f"oncology_visual_w43/{i}.png"] for i in (2784, 2785, 2786, 2787, 2791) if i != 2787},
}


def stored(root, i, evidence, hit):
    paths = {}
    for key in ("overlay_path", "jpeg_overlay", "pdf_overlay"):
        path = evidence.get(key)
        if isinstance(path, str) and path:
            paths[path] = evidence.get(key + "_sha256") or (
                evidence.get("overlay_sha256") if key == "overlay_path" else None
            )
    paths.update(evidence.get("overlays", {}))
    for name in SHEETS.get(i, []):
        paths["data/sweeps/" + name] = None
    # A single scanner hit can cover several independent findings.
    if i in (2188, 2189):
        hit = hit["regions"][i - 2188]
    if i in (2584, 2585, 2587, 3177):
        hit = {}
    for name in re.findall(r'[^" ]+\.png(?=")', json.dumps(hit)):
        if "/sweeps/" in name and (
            Path(name).name
            in {
                "proof.png",
                "dual.png",
                "pdf-alignment.png",
                "strict.png",
                "jpeg.png",
                "pdf.png",
                "native.png",
            }
            or name.endswith(("-aligned.png", ".flank.png"))
            or "/cross_corpus_" in name
            and "/overlays/" in name
        ):
            paths.setdefault(name, None)
    for name, digest in paths.items():
        if not re.search(r"\.(?:png|webp|jpe?g)$", name, re.IGNORECASE):
            continue
        relative = Path(name.split("data/", 1)[-1])
        if relative.parts[0] not in ("sweeps", "papers") or ".." in relative.parts:
            raise ValueError((i, name))
        for folder in ("data", "site/assets"):
            path = root / folder / relative
            if path.is_file() and path.resolve().is_relative_to(root):
                content = path.read_bytes()
                if digest and hashlib.sha256(content).hexdigest() != digest:
                    continue
                with Image.open(io.BytesIO(content)) as image:
                    image.verify()
                yield content, "overlay", path.name
                break
        else:
            print("Missing or changed comparison", i, relative)


def compare(pair, channel=None):
    # Preserve original orientation and pixel values. No registration, synthesis
    # or blending. Enlarge small crops by integer nearest-neighbor sampling.
    crops = []
    for image, (x, y, w, h) in pair:
        if min(x, y) < 0 or w <= 0 or h <= 0 or x + w > image.width or y + h > image.height:
            raise ValueError((image.size, x, y, w, h))
        crop = image.crop((x, y, x + w, y + h)).convert("RGB")
        if channel:
            crop = crop.getchannel(channel).convert("RGB")
        crops.append(crop)
    a, b = crops
    sheet = Image.new("RGB", (a.width + b.width + 8, max(a.height, b.height)), "white")
    sheet.paste(a)
    sheet.paste(b, (a.width + 8, 0))
    if sheet.width < 420:
        scale = min(5, 420 // sheet.width + 1)
        sheet = sheet.resize((sheet.width * scale, sheet.height * scale), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return buf.getvalue()


def pairs(paper, i, d):
    def crop(name, box):
        path = paper / "figures" / Path(name).name
        if not path.exists():
            path = paper / path.name
        return Image.open(path), box

    m = d.get("measurements", [])
    if i in (2018, 2019, 2020):
        b = (6, [177, 39, 92, 94])
        e = (6, [466, 39, 92, 94])
        f = (5, [214, 169, 124, 121])
        for pair in {
            2018: [(b, e)],
            2019: [(f, b), (f, e)],
            2020: [((6, [369, 39, 92, 94]), (6, [369, 141, 92, 102]))],
        }[i]:
            yield [crop(f"molcell-37-11-812f{n}.jpg", box) for n, box in pair], None, ""
    elif i == 2082:
        with pymupdf.open(paper / "PMC13649496.1.pdf") as pdf:
            images = [Image.open(io.BytesIO(pdf.extract_image(ref)["image"])) for ref in (362, 620)]
            for x, y, r, b in ((182, 166, 1030, 1100), (1252, 166, 2140, 1100), (2342, 172, 3169, 1100)):
                yield [(a, (x, y, r - x, b - y)) for a in images], None, "Figure 1 and Figure 4"
    elif i == 2355:
        for a, b in zip(m[::2], m[1::2]):
            if "box" in a and "box" in b:
                yield [crop(v["file"], v["box"]) for v in (a, b)], None, a["label"] + " and " + b["label"]
    elif i in (2518, 2520):
        name = next(f for f in m[0]["sha256"] if f.startswith("figures/"))
        yield [crop(name, v["box"]) for v in m[2:4]], None, " and ".join(v["label"] for v in m[2:4])
    elif i in (2583, 2584, 2585, 2586, 2587, 2588, 2589, 2693, 2698):
        files = {v.get("figure"): v["file"] for v in m if "file" in v}
        for v in m:
            if v.get("mode") != "JPEG":
                continue
            ch = v["channel"]
            if i in (2693, 2698) and ch != {2693: "R", 2698: "B"}[i]:
                continue
            pair = [crop(files[n], box) for n, box in zip(v.get("figures", [None, None]), v["overlap"])]
            yield pair, ch if ch in ("R", "G", "B") else None, " and ".join(v["labels"])
    elif i == 2695:
        yield [crop(m[1]["file"], box) for box in m[3]["boxes"]], None, ""
    elif i in (2847, 2849):
        name = "oncsis201684f5.jpg" if i == 2847 else "oncotarget-05-9049-g005.jpg"
        yield [crop(name, box) for box in m[0]["boxes"][-2:]], "B" if i == 2847 else None, ""
    elif i in (3139, 3140):
        meta = d["metadata"]
        for target in meta["targets"]:
            boxes = [meta["boxes"][int(k)] for k in target.split("-")]
            yield [crop(meta["sources"][str(n)]["file"], box) for n, *box in boxes], None, ""
    elif i == 3177:
        raw = CompDoc((paper / "CAS-111-3338-s001.doc").read_bytes()).get_named_stream("Data")
        sheet = Image.open(io.BytesIO(raw[list(re.finditer(b"\x89PNG", raw))[3].start() :]))
        meta = d["metadata"]
        for j, col in enumerate(meta["columns"]):
            yield [(sheet, meta["boxes"][index]) for index in (j, j + 5)], None, col
    elif isinstance(d.get("spec"), dict) and i >= 3026:
        for entry in d["spec"].values():
            yield [crop(name, box) for name, box, *_ in entry[:2]], None, ""


def collect(root, row, hits):
    d = row["evidence_json"]
    i = row["id"]
    h = (
        d.get("source_hit")
        or (d.get("scanner_hit") if i in (3128, 3129, 3130) else None)
        or (d.get("source_hits") or [None])[0]
    )
    items = list(stored(root, i, d, hits.get(h, {})))
    if i < 2018:
        return items
    for pair, ch, caption in pairs(root / "data/papers" / row["paper_id"], i, d):
        channel = {"R": "Red channel", "G": "Green channel", "B": "Blue channel", None: "Original crops"}[
            ch
        ]
        items.append((compare(pair, ch), "comparison", channel + (" · " + caption if caption else "")))
    return items


def publish(root, live):
    bucket_name = require_env("GCS_PUBLIC_BUCKET").removeprefix("gs://")
    with connect() as pg:
        rows = pg.execute(f"""SELECT id,paper_id,title,evidence_json FROM findings WHERE {CONFIRMED}
          AND NOT is_embargoed
          AND category_raw IN ('image_reuse','image_similarity','flow_cytometry') ORDER BY id""").fetchall()
        hits = {
            r["id"]: r["evidence_json"] for r in pg.execute("SELECT id,evidence_json FROM scanner_hits")
        }
        pg.commit()
        tasks = {}
        updates = []
        for row in rows:
            i = row["id"]
            proofs = []
            for content, kind, label in collect(root, row, hits):
                with Image.open(io.BytesIO(content)) as im:
                    if im.width < 100 or im.height < 20:
                        raise ValueError((i, im.size))
                    ext = im.format.lower()
                digest = hashlib.sha256(content).hexdigest()[:20]
                key = f"overlays/{row['paper_id']}/{i}-{digest}.{ext}"
                if key in tasks:
                    continue
                tasks[key] = (content, ext)
                if kind == "overlay":
                    label = "PDF comparison" if "pdf" in label.lower() else "Published figure comparison"
                proofs.append(
                    {
                        "url": f"https://storage.googleapis.com/{bucket_name}/{key}",
                        "kind": kind,
                        "caption": f"{label} — {row['title']}",
                    }
                )
            if not proofs:
                print("No matching proof", i)
            else:
                updates.append((Jsonb(proofs), i))
        print("Findings", len(updates), "of", len(rows), "proofs", len(tasks), flush=True)
        if not live:
            return
        project = require_env("GCP_PROJECT")
        token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
        bucket = storage.Client(project=project, credentials=Credentials(token)).bucket(bucket_name)

        def upload(key):
            data, ext = tasks[key]
            obj = bucket.blob(key)
            obj.cache_control = "public, max-age=31536000, immutable"
            obj.upload_from_string(data, content_type="image/" + ext, timeout=45)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(upload, tasks))
        sample = requests.head(f"https://storage.googleapis.com/{bucket_name}/{next(iter(tasks))}", timeout=20)
        sample.raise_for_status()
        with pg.cursor() as cur:
            cur.executemany("UPDATE findings SET visual_proofs=%s,updated_at=now() WHERE id=%s", updates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    publish(args.corpus.resolve(), args.publish)
