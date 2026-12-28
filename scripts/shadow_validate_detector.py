import argparse
import hashlib
import importlib
import importlib.util
import inspect
import json
import logging
import multiprocessing as mp
import random
import re
import shutil
import sys
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from multiprocessing.connection import wait
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BENCH = ROOT / "data_tmp/shadow_bench_500"
S3 = "https://pmc-oa-opendata.s3.amazonaws.com"
BOOKS = {".xlsx", ".xls", ".xlsm", ".csv", ".tsv"}
IMAGES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
XML = {".xml", ".nxml"}
FLAG = {
    "nature",
    "science",
    "cell",
    "nat commun",
    "nature communications",
    "nat med",
    "nature medicine",
    "nat genet",
    "nature genetics",
    "nat biotechnol",
    "nature biotechnology",
    "nat immunol",
    "nature immunology",
    "nat neurosci",
    "nature neuroscience",
    "nat cell biol",
    "nature cell biology",
    "elife",
    "pnas",
    "proc natl acad sci u s a",
    "sci adv",
    "science advances",
}
BROAD = {
    "sci rep",
    "scientific reports",
    "plos one",
    "commun biol",
    "communications biology",
}


def query(sql, args=()):
    from audit_db import connect

    with connect() as conn:
        conn.read_only = True
        return conn.execute(sql, args).fetchall()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    tmp.replace(path)


def child(pipe, fn, item):
    try:
        pipe.send((fn(item), None))
    except Exception as e:
        logging.getLogger(__name__).debug("Worker failed", exc_info=True)
        pipe.send((None, f"{type(e).__name__}: {e}"[:500]))


def parallel(fn, items, workers, timeout):
    ctx = mp.get_context("fork")
    active = {}
    try:
        while True:
            while len(active) < workers and (item := next(items, None)) is not None:
                read, write = ctx.Pipe(False)
                proc = ctx.Process(target=child, args=(write, fn, item))
                proc.start()
                write.close()
                active[read] = (proc, item, time.monotonic())
            if not active:
                return
            ready = wait(active, timeout=0.2)
            for pipe, (proc, item, start) in list(active.items()):
                elapsed = time.monotonic() - start
                if pipe in ready:
                    try:
                        result, error = pipe.recv()
                    except EOFError:
                        proc.join()
                        result, error = None, f"exit {proc.exitcode}"
                elif elapsed >= timeout:
                    proc.kill()
                    result, error = None, "timeout"
                else:
                    continue
                proc.join()
                pipe.close()
                del active[pipe]
                yield item, result, error, elapsed
    finally:
        for proc, _, _ in active.values():
            proc.kill()
            proc.join()


def caches(out):
    found = defaultdict(list)
    for root in (ROOT / "data_tmp", Path.home() / ".cache"):
        for pattern in ("*/PMC*", "*/*/PMC*"):
            for d in root.glob(pattern):
                if (
                    re.fullmatch(r"PMC\d+", d.name)
                    and out not in d.parents
                    and d.is_dir()
                ):
                    found[d.name].append(d)
    return found


def candidates(cache, target):
    cols = "select pmcid,journal,s3_key from grade_s_candidates where not is_private and s3_key like 'PMC%%' "
    rows = query(cols + "and pmcid=any(%s)", (list(cache),))
    rows += query(cols + "and has_source_data limit %s", (max(10000, target * 40),))
    groups = defaultdict(dict)
    for row in rows:
        journal = (row["journal"] or "").lower()
        if journal in FLAG:
            group = "flagship"
        elif journal in BROAD or journal.startswith(("bmc ", "front ", "frontiers ")):
            group = "broad"
        else:
            continue
        if re.fullmatch(r"PMC\d+", row["pmcid"]):
            groups[group][row["pmcid"]] = dict(row, stratum=group)
    for group, entries in groups.items():
        pool = list(entries.values())
        random.Random(42).shuffle(pool)
        pool.sort(key=lambda r: r["pmcid"] not in cache)
        groups[group] = iter(pool)
    return groups


def assets(folder):
    return [p for p in folder.iterdir() if p.is_file() and p.stat().st_size]


def record(row, folder):
    ext = Counter(p.suffix.lower() for p in assets(folder))
    return {
        "paper_id": row["pmcid"],
        "journal": row["journal"],
        "stratum": row["stratum"],
        "has_xml": bool(ext.keys() & XML),
        "n_pdfs": ext[".pdf"],
        "n_workbooks": sum(ext[k] for k in BOOKS),
        "n_images": sum(ext[k] for k in IMAGES),
    }


def fetch(job):
    row, dirs, dest = job
    pid = row["pmcid"]
    version = (row.get("s3_key") or "").split("/")[0]
    if not re.fullmatch(pid + r"\.\d+", version):
        version = pid + ".1"
    if dest.is_dir():
        return record(row, dest)
    stage = dest.parent / ("." + pid)
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    if row["stratum"] == "origin":
        publisher = Path.home() / ".cache" / "staged_publisher" / pid
        if (publisher / "manifest.json").is_file():
            for file in assets(publisher):
                if file.suffix.lower() in BOOKS:
                    shutil.copyfile(file, stage / file.name)
    if pid.startswith("PMID"):
        from batch_scanner.fetch import fetch_publisher_assets_by_doi

        if not assets(stage) and not (
            row.get("doi") and fetch_publisher_assets_by_doi(row["doi"], stage)
        ):
            raise ValueError("publisher files unavailable")
        stage.rename(dest)
        return record(row, dest)
    with requests.Session() as session:
        response = session.get(f"{S3}/metadata/{version}.json", timeout=6)
        response.raise_for_status()
        meta = response.json()
        if (
            meta["pmcid"] != pid
            or not meta.get("xml_url")
            or (
                row["stratum"] != "origin"
                and not (meta["is_pmc_openaccess"] and meta.get("pdf_url"))
            )
        ):
            raise ValueError("missing OA XML/PDF")
        remaining = 512 << 20
        for url in [
            meta["xml_url"],
            meta.get("pdf_url"),
            *(meta.get("media_urls") or []),
        ]:
            if not url:
                continue
            u = urlsplit(url)
            name = Path(u.path).name
            path = stage / name
            if path.suffix.lower() not in BOOKS | XML | IMAGES | {".pdf"}:
                continue
            digest = parse_qs(u.query).get("md5", [None])[0]
            for d in dirs:
                local = d / name
                if digest and local.is_file() and local.stat().st_size <= remaining:
                    with local.open("rb") as f:
                        if hashlib.file_digest(f, "md5").hexdigest() == digest:
                            shutil.copyfile(local, path)
                            break
            else:
                if path.suffix.lower() in IMAGES and row["stratum"] != "origin":
                    continue
                with session.get(S3 + u.path, stream=True, timeout=6) as r:
                    r.raise_for_status()
                    h = hashlib.md5()
                    with path.open("wb") as f:
                        for chunk in r.iter_content(131072):
                            if f.tell() + len(chunk) > remaining:
                                raise ValueError("package too large")
                            h.update(chunk)
                            f.write(chunk)
                    if digest and h.hexdigest() != digest:
                        raise ValueError("checksum mismatch")
            remaining -= path.stat().st_size
    result = record(row, stage)
    stage.rename(dest)
    return result


def build(a):
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    rows = json.loads(manifest.read_text()) if manifest.exists() else []
    rows = [r for r in rows if (out / "papers" / r["paper_id"]).is_dir()]
    seen = {r["paper_id"] for r in rows}
    counts = Counter(r["stratum"] for r in rows)
    goals = {"flagship": (a.target + 1) // 2, "broad": a.target // 2}
    if any(counts[k] > n for k, n in goals.items()):
        raise SystemExit("Existing benchmark exceeds requested quota")
    if len(rows) == a.target:
        return
    cache = caches(out)
    pools = candidates(cache, a.target)
    pending = Counter()

    def jobs():
        while True:
            for k, n in goals.items():
                if counts[k] + pending[k] >= n or k not in pools:
                    continue
                row = next((r for r in pools[k] if r["pmcid"] not in seen), None)
                if row is None:
                    del pools[k]
                    continue
                pid = row["pmcid"]
                seen.add(pid)
                pending[k] += 1
                yield row, cache[pid], out / "papers" / pid
            if all(
                counts[k] + pending[k] >= n or k not in pools for k, n in goals.items()
            ):
                yield None

    errors = Counter()
    for (row, _, dest), result, error, _ in parallel(fetch, jobs(), a.workers, 15):
        pending[row["stratum"]] -= 1
        if error:
            shutil.rmtree(dest.parent / ("." + dest.name), ignore_errors=True)
            errors[error.split(":")[0]] += 1
            if sum(errors.values()) <= 5:
                print(dest.name, error)
            continue
        rows.append(result)
        counts[result["stratum"]] += 1
        save(manifest, rows)
        if len(rows) % 25 == 0:
            print(len(rows), counts, errors, flush=True)
    if len(rows) != a.target:
        raise SystemExit(f"Incomplete {counts}, skips {errors}")


def detector(spec):
    name, attr = spec.rsplit(":", 1)
    if name.endswith(".py"):
        path = Path(name).resolve()
        sys.path.insert(0, str(path.parent))
        info = importlib.util.spec_from_file_location("_shadow_custom", path)
        module = importlib.util.module_from_spec(info)
        sys.modules[info.name] = module
        info.loader.exec_module(module)
    else:
        module = importlib.import_module(name)
    rules = set()
    for key, value in vars(module).items():
        if (key == "RULES" or re.fullmatch("V[0-9]+_RULES", key)) and isinstance(
            value, (set, frozenset, list, tuple, dict)
        ):
            rules.update(value)
    return getattr(module, attr), rules


def scan(job):
    folder, fn, prefix = job
    files = sorted(assets(folder))
    if not files:
        raise ValueError("empty paper")
    with tempfile.TemporaryDirectory(prefix="shadow_zip_") as tmp:
        extra = []
        for idx, zpath in enumerate(p for p in files if p.suffix.lower() == ".zip"):
            try:
                if zpath.stat().st_size > 50 << 20:
                    continue
                with zipfile.ZipFile(zpath) as zf:
                    extracted = 0
                    for info in zf.infolist():
                        if info.is_dir() or info.file_size > 25 << 20 or extracted >= 24:
                            continue
                        name = Path(info.filename).name
                        if not name or name.startswith(".") or "__MACOSX" in info.filename:
                            continue
                        if Path(name).suffix.lower() not in BOOKS:
                            continue
                        dest = Path(tmp) / f"z{idx}_{extracted}_{name}"
                        dest.write_bytes(zf.read(info))
                        extra.append(dest)
                        extracted += 1
            except (OSError, zipfile.BadZipFile) as exc:
                logging.getLogger(__name__).debug("Skipping zip %s: %s", zpath, exc)
        all_files = files + extra
        params = inspect.signature(fn).parameters
        kw = {
            k: [p for p in all_files if p.suffix.lower() in exts]
            for k, exts in (
                ("xml_paths", XML),
                ("workbook_paths", BOOKS),
                ("pdf_paths", {".pdf"}),
            )
            if k in params
        }
        hits = fn(**kw) if kw else fn(folder)
    return [
        {
            "rule": h["rule"],
            "summary": str(h.get("summary", ""))[:500],
            "file": str(h.get("file", "")),
            "evidence": json.dumps(h.get("evidence", {}), default=str)[:1000],
        }
        for h in hits
        if h["rule"].startswith(prefix)
    ]


def origins(a, fn, declared=()):
    if not a.idea_ids:
        return []
    ids = list(dict.fromkeys(map(int, a.idea_ids.split(","))))
    data = query(
        """
        select i.id,i.name,i.metadata_json->>'origin_finding_id' as finding_id,
          coalesce(nullif(i.metadata_json->>'origin_pmcid',''),f.paper_id) as pmcid
        from detector_ideas i left join findings f on f.id::text=i.metadata_json->>'origin_finding_id'
        where i.id=any(%s)
    """,
        (ids,),
    )
    by_id = {r["id"]: r for r in data}
    rows = [by_id.get(i, {"id": i, "name": None, "pmcid": None}) for i in ids]
    pids = {
        r["pmcid"] for r in rows if re.fullmatch(r"PMC\d+|PMID\d+", r["pmcid"] or "")
    }
    info = {
        r["pmcid"]: r
        for r in query(
            "select pmcid,s3_key,doi from grade_s_candidates where not is_private and pmcid=any(%s)",
            (list(pids),),
        )
    }
    root = a.bench_dir / "origins"
    jobs = []
    for pid in sorted(pids):
        row = dict(info.get(pid, {"pmcid": pid}), stratum="origin", journal="")
        jobs.append((row, [a.bench_dir / "papers" / pid], root / pid))
    errors = {}
    for (_, _, dest), _, err, _ in parallel(fetch, iter(jobs), min(3, a.workers), 60):
        if err:
            shutil.rmtree(dest.parent / ("." + dest.name), ignore_errors=True)
            errors[dest.name] = err
    scans = ((root / pid, fn, a.rule_filter) for pid in sorted(pids - errors.keys()))
    found = {}
    for (folder, _, _), hits, err, _ in parallel(scan, scans, a.workers, a.timeout):
        found[folder.name] = sorted({h["rule"] for h in hits or []})
        if err:
            errors[folder.name] = err
    for r in rows:
        pid = r["pmcid"]
        r["error"] = errors.get(pid) if pid in pids else "unresolved origin"
        r["fired_rules"] = found.get(pid, [])
        r["recalled"] = bool(r["fired_rules"]) and (
            r["name"] in r["fired_rules"]
            or (bool(declared) and r["name"] not in declared)
        )
        print(
            "Origin",
            r["id"],
            pid,
            r["name"],
            r["error"] or ("PASS" if r["recalled"] else "FAIL"),
            flush=True,
        )
    return rows


def validate(a):
    fn, declared = detector(a.detector)
    papers = json.loads((a.bench_dir / "manifest.json").read_text())[: a.limit]
    if not papers or len({r["paper_id"] for r in papers}) != len(papers):
        raise ValueError("empty or duplicate benchmark")
    replay = origins(a, fn, declared)
    rules = {r for r in declared if r.startswith(a.rule_filter)}
    rules.update(
        r["name"] for r in replay if r["name"] and r["name"].startswith(a.rule_filter)
    )
    jobs = ((a.bench_dir / "papers" / r["paper_id"], fn, a.rule_filter) for r in papers)
    journals = {r["paper_id"]: r["journal"] for r in papers}
    counts = Counter()
    affected = Counter()
    samples = defaultdict(list)
    runtimes = {}
    failures = {}
    start = time.monotonic()
    for (folder, _, _), hits, error, elapsed in parallel(
        scan, jobs, a.workers, a.timeout
    ):
        pid = folder.name
        runtimes[pid] = round(elapsed, 3)
        if error:
            failures[pid] = error
            continue
        affected.update({h["rule"] for h in hits})
        for hit in hits:
            rule = hit.pop("rule")
            rules.add(rule)
            counts[rule] += 1
            sample = dict(hit, paper_id=pid, journal=journals[pid])
            if counts[rule] <= a.sample_hits:
                samples[rule].append(sample)
            elif (index := random.randrange(counts[rule])) < a.sample_hits:
                samples[rule][index] = sample
    total = len(papers)
    seconds = time.monotonic() - start
    print(
        f"{total} papers in {seconds:.1f}s, {len(failures)} crashes including timeouts"
    )
    print(f"{'Rule':44} Origin  Crashes  Hits  Papers    Rate   Rate gate")
    report = {}

    def gate(ok):
        return "PASS" if ok else "FAIL"

    for rule in sorted(rules):
        relevant = [r for r in replay if r["name"] == rule]
        recall = gate(all(r["recalled"] for r in relevant)) if relevant else "N/A"
        rate = affected[rule] / total
        crashes = gate(not failures)
        frequency = gate(rate <= a.max_hit_rate)
        print(
            f"{rule:44} {recall:7} {crashes:7} {counts[rule]:5} {affected[rule]:7} {rate:7.2%}   {frequency}"
        )
        report[rule] = {
            "origin_recall": recall,
            "crashes": crashes,
            "hits": counts[rule],
            "papers_hit": affected[rule],
            "paper_hit_rate": rate,
            "rate_gate": frequency,
            "automated_gates": gate("FAIL" not in (recall, crashes, frequency)),
            "samples": samples[rule],
        }
    if not report:
        print("No declared or observed rules matched. No verdict.")
    print(
        "Inspect samples before promotion to GOLD_RULES. Require at least 25% true positives."
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save(
        a.out,
        {
            "detector": a.detector,
            "rule_filter": a.rule_filter,
            "max_hit_rate": a.max_hit_rate,
            "origins": replay,
            "papers": total,
            "seconds": seconds,
            "crash_count": len(failures),
            "failures": failures,
            "paper_seconds": runtimes,
            "rules": report,
            "precision_review": "pending",
        },
    )


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("expected positive integer")
    return int(value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    b = commands.add_parser("build-benchmark")
    b.add_argument("--target", type=positive, default=500)
    b.add_argument("--workers", type=positive, default=8)
    b.add_argument("--out", type=Path, default=BENCH)
    b.set_defaults(run=build)
    v = commands.add_parser("validate")
    v.add_argument("--detector", required=True)
    v.add_argument("--idea-ids")
    v.add_argument("--rule-filter", default="")
    v.add_argument("--bench-dir", type=Path, default=BENCH)
    v.add_argument("--limit", type=positive)
    v.add_argument("--workers", type=positive, default=8)
    v.add_argument("--timeout", type=positive, default=45)
    v.add_argument("--max-hit-rate", type=float, default=0.02)
    v.add_argument("--sample-hits", type=positive, default=20)
    v.add_argument("--out", type=Path, required=True)
    v.set_defaults(run=validate)
    args = parser.parse_args()
    args.run(args)
