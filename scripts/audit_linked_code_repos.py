from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import time
import zipfile
import zlib
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit

import requests
from psycopg.types.json import Jsonb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from batch_scanner.detectors.repo_code_audit import (
    CODE_EXTENSIONS as BASE_CODE_EXTENSIONS,
)
from batch_scanner.detectors.repo_code_audit import (
    CV_EVAL_FUNCTIONS,
    CV_SPLITTER_CLASSES,
    FUNCTIONAL_SCALERS,
    LEAKY_TRANSFORMERS,
    SKIP_DIR_PARTS,
    _collect_imports,
    _extract_notebook_python,
    _extract_rmd_r_chunks,
    _parse_python_quiet,
    extract_code_repo_links,
)
from scripts.audit_db import connect

CODE_EXTENSIONS = BASE_CODE_EXTENSIONS | {".do", ".qmd"}
SCANNER = "batch_v17/code_leakage_or_bug"
JOURNALS = (
    "Nature,Science,Cell,Lancet,The Lancet,N Engl J Med,NEJM,New England Journal of Medicine,"
    "JAMA,Nat Med,Nature Medicine,Nat Mach Intell,Nature Machine Intelligence,Nat Biotechnol,"
    "Nature Biotechnology,Nat Methods,Nature Methods,Nat Commun,Nature Communications,"
    "Sci Adv,Science Advances,BMJ"
)
ELIGIBLE = """
    NOT g.is_private
    AND NOT EXISTS (SELECT FROM findings f WHERE f.paper_id = g.pmcid)
    AND NOT EXISTS (SELECT FROM scanner_hits h WHERE h.paper_id = g.pmcid AND h.scanner_name = %s)
"""


def _load_checked(path: Path | None) -> set[str]:
    if not path or not path.is_file():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _append_checked(path: Path | None, ids: list[str]) -> None:
    if not path or not ids:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for item in ids:
            fh.write(f"{item}\n")


def candidates(limit, minimum, journals, since_year=0, pmc_only=False, exclude=()):
    preferred = [
        s.strip().lower() for s in (journals or JOURNALS).split(",") if s.strip()
    ]
    excluded = list(exclude)
    with connect() as conn:
        return conn.execute(
            f"""
            SELECT pmcid AS paper_id, doi, title, journal, year, citations, predicted_grade,
                   s3_key, source_urls, impact_signals
            FROM grade_s_candidates g
            WHERE {ELIGIBLE}
              AND citations >= %s
              AND (%s OR lower(journal) = ANY(%s))
              AND (%s = 0 OR COALESCE(year, 0) >= %s)
              AND (NOT %s OR pmcid LIKE 'PMC%%')
              AND (NOT %s OR NOT (pmcid = ANY(%s)))
            ORDER BY (lower(journal) = ANY(%s)) DESC NULLS LAST, citations DESC, pmcid
            LIMIT %s
        """,
            (
                SCANNER,
                minimum,
                not journals,
                preferred,
                since_year,
                since_year,
                pmc_only,
                bool(excluded),
                excluded,
                preferred,
                limit,
            ),
        ).fetchall()


MB = 1024 * 1024
MAX_FILES = 120
MAX_BYTES = 50 * MB


class Fetch:
    def __init__(self, session):
        self.session = session
        self.deadline = time.monotonic() + 25
        self.remaining = MAX_BYTES

    def get(self, url, cap=8 * MB, redirects=3):
        timeout = min(8, self.deadline - time.monotonic())
        if timeout <= 0 or self.remaining <= 0:
            raise TimeoutError("fetch budget")
        headers = {}
        if urlsplit(url).netloc == "api.github.com":
            tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
        with self.session.get(
            url, stream=True, timeout=timeout, allow_redirects=False, headers=headers or None
        ) as r:
            if r.is_redirect and redirects:
                target = urljoin(url, r.headers["Location"])
                if (
                    urlsplit(target).scheme == "https"
                    and urlsplit(target).netloc == urlsplit(url).netloc
                ):
                    r.close()
                    return self.get(target, cap, redirects - 1)
            if r.status_code != 200:
                raise ValueError(f"HTTP {r.status_code}")
            cap = min(cap, self.remaining)
            if int(r.headers.get("Content-Length", 0)) > cap:
                raise ValueError("size limit")
            data = bytearray()
            for chunk in r.iter_content(65536):
                self.remaining -= len(chunk)
                if len(data) + len(chunk) > cap or time.monotonic() >= self.deadline:
                    raise TimeoutError("fetch budget")
                data.extend(chunk)
            return data

    def json(self, url):
        return json.loads(self.get(url))


FETCH_ERRORS = (
    requests.RequestException,
    ValueError,
    TimeoutError,
    KeyError,
    TypeError,
    IndexError,
    RecursionError,
    zipfile.BadZipFile,
    NotImplementedError,
    zlib.error,
    EOFError,
)
OTHER_HOSTS = re.compile(
    r"\b(?:https?://)?(gitlab\.com|huggingface\.co)/([\w.\-]+(?:/[\w.\-]+)+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Repo:
    provider: str
    slug: str
    ref: str | None = None

    @property
    def url(self):
        host = {
            "github": "github.com",
            "gitlab": "gitlab.com",
            "hf": "huggingface.co",
            "zenodo": "zenodo.org/records",
        }[self.provider]
        return f"https://{host}/{self.slug}"


def links(xml, metadata):
    extra = json.dumps(metadata, ensure_ascii=False)
    primary, other = [], []
    for x in extract_code_repo_links(xml, [extra]):
        if x["provider"] not in ("github", "zenodo"):
            continue
        context = x["context"].lower()
        direct = x["repo_id"].lower() in context and re.search(
            r"\b(source code|code (?:is|for|and|to)|scripts? (?:are|for)|our code)\b",
            context,
        )
        group = primary if direct or x["source"] == "metadata_source_urls" else other
        group.append(Repo(x["provider"], x["repo_id"], x["ref"]))
    found = primary or other
    for host, path in OTHER_HOSTS.findall(extra + "\n" + xml):
        parts = path.rstrip(".").split("/")
        if any(p in (".", "..", "") for p in parts):
            continue
        if host.lower() == "gitlab.com":
            provider = "gitlab"
            end = parts.index("-") if "-" in parts else len(parts)
        else:
            provider = "hf"
            end = 3 if parts[0] in ("datasets", "spaces") else 2
            if parts[0] in ("docs", "blog", "papers", "collections"):
                continue
        if end < 2 or end > len(parts):
            continue
        tail = parts[end + (provider == "gitlab") :]
        ref = (
            tail[1]
            if len(tail) > 1 and tail[0] in ("tree", "blob", "resolve")
            else None
        )
        found.append(Repo(provider, "/".join(parts[:end]).removesuffix(".git"), ref))
    return list(dict.fromkeys(found))


def discover(session, paper, counts):
    fetch = Fetch(session)
    pid = paper["paper_id"]
    urls = []
    key = paper.get("s3_key") or ""
    if key.endswith((".xml", ".nxml")):
        urls.append("https://pmc-oa-opendata.s3.amazonaws.com/" + quote(key))
    if re.fullmatch(r"PMC\d+", pid):
        urls.append(
            f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pid}/fullTextXML"
        )
    xml = ""
    for url in urls:
        try:
            xml = fetch.get(url).decode(errors="replace")
            counts["full_text"] += 1
            break
        except FETCH_ERRORS:
            counts["xml_fetch_errors"] += 1
    metadata = [paper["source_urls"], paper["impact_signals"]]
    repos = links(xml, metadata)
    if not repos and paper["doi"]:
        try:
            work = fetch.json(
                "https://api.openalex.org/works/https://doi.org/" + quote(paper["doi"])
            )
            counts["openalex"] += 1
            work["locations"] = [
                loc
                for loc in work.get("locations", [])
                if "article" not in (loc.get("raw_type") or "").lower()
            ]
            repos = links("", work)
        except FETCH_ERRORS:
            counts["openalex_errors"] += 1
    return repos


def wanted(path):
    p = Path(path)
    return (
        p.suffix.lower() in CODE_EXTENSIONS
        and not p.is_absolute()
        and ".." not in p.parts
        and SKIP_DIR_PARTS.isdisjoint(p.parts)
    )


def git_tree(fetch, repo):
    slug, ref = repo.slug, quote(repo.ref or "HEAD", safe="")
    if repo.provider == "github":
        base = "https://api.github.com/repos/" + slug
        sha = fetch.json(f"{base}/commits/{ref}")["sha"]
        tree = fetch.json(f"{base}/git/trees/{sha}?recursive=1")
        entries = [
            e for e in tree["tree"] if e["type"] == "blob" and e["mode"] != "120000"
        ]
        raw = f"https://raw.githubusercontent.com/{slug}/{sha}/"
        return sha, entries, raw, tree["truncated"]
    if repo.provider == "gitlab":
        base = (
            "https://gitlab.com/api/v4/projects/" + quote(slug, safe="") + "/repository"
        )
        sha = fetch.json(f"{base}/commits/{ref}")["id"]
        entries = []
        for page in range(1, 11):
            items = fetch.json(
                f"{base}/tree?ref={sha}&recursive=true&per_page=100&page={page}"
            )
            entries.extend(
                e for e in items if e["type"] == "blob" and e["mode"] != "120000"
            )
            if len(items) < 100:
                break
        return sha, entries, f"{repo.url}/-/raw/{sha}/", len(items) == 100
    kind, _, name = slug.partition("/")
    if kind not in ("datasets", "spaces"):
        kind, name = "models", slug
    base = f"https://huggingface.co/api/{kind}/{name}"
    info = fetch.json(base + (f"/revision/{ref}" if repo.ref else ""))
    sha = info["sha"]
    return (
        sha,
        [{"path": e["rfilename"]} for e in info["siblings"]],
        f"{repo.url}/raw/{sha}/",
        False,
    )


def zenodo_files(fetch, repo):
    base = f"https://zenodo.org/api/records/{repo.slug}"
    record = fetch.json(base)
    for item in record["files"]:
        path = item["key"]
        archive = path.lower().endswith(".zip")
        cap = MAX_BYTES if archive else 8 * MB
        if not (archive or wanted(path)) or item["size"] > min(cap, fetch.remaining):
            continue
        data = fetch.get(f"{base}/files/{quote(path, safe='')}/content", cap)
        if not archive:
            yield path, data
            continue
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for entry in z.infolist():
                if (
                    wanted(entry.filename)
                    and entry.file_size <= 8 * MB
                    and not entry.flag_bits & 1
                    and entry.compress_type
                    in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
                ):
                    yield path + "!" + entry.filename, z.read(entry)


def repo_files(fetch, repo, report):
    if repo.provider == "zenodo":
        yield from zenodo_files(fetch, repo)
        return
    sha, entries, raw, truncated = git_tree(fetch, repo)
    if not re.fullmatch("[0-9a-f]{40,64}", sha):
        raise ValueError("bad revision")
    report.update(commit_sha=sha, truncated=truncated)
    for entry in entries:
        path = entry["path"]
        if not wanted(path):
            continue
        cap = 8 * MB if path.lower().endswith(".ipynb") else 2 * MB
        if entry.get("size", 0) > cap:
            report["oversize"] += 1
            continue
        try:
            data = fetch.get(raw + quote(path), cap)
        except (requests.RequestException, ValueError):
            report["file_errors"] += 1
            if report["file_errors"] >= 5:
                raise
            continue
        yield path, data


def symbol(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def argument(call, index, key):
    if len(call.args) > index:
        return call.args[index]
    return next((k.value for k in call.keywords if k.arg == key), None)


def number(node, value):
    return isinstance(node, ast.Constant) and node.value == value


def uncentered(node):
    if not isinstance(node, ast.Call) or symbol(node.func) != "sum":
        return False
    inner = node.args[0] if node.args else getattr(node.func, "value", None)
    if (
        isinstance(inner, ast.BinOp)
        and isinstance(inner.op, ast.Pow)
        and number(inner.right, 2)
    ):
        var = inner.left
    elif isinstance(inner, ast.Call) and symbol(inner.func) == "square" and inner.args:
        var = inner.args[0]
    else:
        return False
    return bool(
        re.fullmatch(
            r"y(?:_?(?:true|test|actual|obs))?|target|actual|observed",
            symbol(var),
            re.IGNORECASE,
        )
    )


def result_literal(node, *, array=False):
    if (
        isinstance(node, ast.Call)
        and symbol(node.func) in {"array", "asarray", "tensor"}
        and node.args
    ):
        node = node.args[0]
    if isinstance(node, (ast.Tuple, ast.List)):
        return bool(node.elts) and all(result_literal(e, array=True) for e in node.elts)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        node = node.operand
    return (
        isinstance(node, ast.Constant)
        and type(node.value) in (float, int)
        and (array or node.value != 0)
    )


METRIC = re.compile(
    r"(?:.*_)?(?:scores?|results?|acc(?:uracy)?|auc|auroc|r2|f1|rmse|mse|mae|predictions?|y_pred)(?:_.*)?$",
    re.IGNORECASE,
)
R2 = re.compile(r"(?:.*_)?(?:r_?2|r_squared|rsquared)(?:_.*)?$", re.IGNORECASE)
TEST_LABEL = re.compile(
    r"^(?:(?:y|targets?|labels?)_?(?:test|holdout)|(?:test|holdout)_?(?:y|targets?|labels?))$",
    re.IGNORECASE,
)
FEATURE = re.compile(r"(?:x|features?)(?:_.*)?$", re.IGNORECASE)
THRESHOLD = re.compile(r".*(?:thresh|cut_?off)", re.IGNORECASE)
SELECT = {"argmax", "argmin", "idxmax", "idxmin", "max", "min"}
CURVES = {"roc_curve", "precision_recall_curve", "roc", "precision_recall"}
CONVERT = {"array", "asarray", "tensor", "from_numpy", "DataFrame", "TensorDataset"}


def check_metric(dest, expr, ops, env, state, first, last, emit):
    if uncentered(expr):
        state["uncentered"] = first
    if R2.fullmatch(dest) and isinstance(expr, ast.BinOp):
        ratio = expr.right if number(expr.left, 1) else expr.left
        if isinstance(ratio, ast.BinOp) and isinstance(ratio.op, ast.Div):
            denominator = ratio.right
            prior = env.get(symbol(denominator), {}).get("uncentered")
            if (
                isinstance(expr.op, ast.Sub)
                and number(expr.left, 1)
                and (uncentered(denominator) or prior)
            ):
                emit(
                    "uncentered_r2",
                    prior or first,
                    last,
                    "R² denominator sums squared observations without subtracting their mean",
                    0.96,
                )
            if (
                (number(expr.left, 1) and isinstance(expr.op, ast.Add))
                or (number(expr.right, 1) and isinstance(expr.op, ast.Sub))
            ) and re.search("res|sse|rss", symbol(ratio.left), re.IGNORECASE):
                emit(
                    "inverted_r2",
                    first,
                    last,
                    "Residual ratio has the opposite sign in R²",
                    0.97,
                )
    if METRIC.fullmatch(dest):
        if not result_literal(expr) and ops - {
            "array",
            "tensor",
            "asarray",
            "zeros",
            "ones",
            "empty",
            "full",
            "list",
        }:
            state["computed"] = first
        if result_literal(expr) and (prior := env.get(dest, {}).get("computed")):
            emit(
                "literal_result_override",
                prior,
                last,
                f"Computed {dest} replaced by literal values",
                0.94,
            )
        if (
            isinstance(expr, ast.UnaryOp)
            and isinstance(expr.op, ast.USub)
            and ops & {"r2_score", "accuracy_score", "roc_auc_score", "f1_score"}
        ):
            emit(
                "negated_score",
                first,
                last,
                f"Negated evaluation score assigned to {dest}",
                0.85,
            )
        if isinstance(expr, ast.Call) and symbol(expr.func) in {
            "accuracy_score",
            "roc_auc_score",
            "f1_score",
            "r2_score",
        }:
            actual = symbol(expr.func).removesuffix("_score")
            expected = {"auc": "roc_auc", "auroc": "roc_auc", "acc": "accuracy"}.get(
                dest.lower(), dest.lower()
            )
            if expected in {"accuracy", "roc_auc", "f1", "r2"} and actual != expected:
                emit(
                    "metric_mismatch",
                    first,
                    last,
                    f"{actual} score assigned to {dest}",
                    0.95,
                )


def check_ticks(breaks, labels, first, last, emit):
    if not breaks or not labels or len(breaks) != len(labels):
        return
    try:
        x, y = ([float(v) for v in values] for values in (breaks, labels))
    except (ValueError, TypeError, OverflowError):
        return
    if not all(map(math.isfinite, x + y)) or min(len(set(x)), len(set(y))) < 3:
        return

    def close(a, b):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-12)

    pairs = list(zip(x, y))
    for factor in (1, -1, 10, 100, 1000, 0.1, 0.01, 0.001, 60, 3600, 24, 1e6, 1e-6):
        if all(close(a * factor, b) for a, b in pairs):
            return
    for base in (10, 2, math.e):
        if all(b > 0 and close(a, math.log(b, base)) for a, b in pairs):
            return
    low, high = min(pairs), max(pairs)
    slope = (high[1] - low[1]) / (high[0] - low[0])
    offset = low[1] - slope * low[0]
    if (
        slope > 0
        and not close(offset, 0)
        and all(close(a * slope + offset, b) for a, b in pairs)
    ):
        return
    emit(
        "ggplot_colorbar_breaks_labels_mismatch",
        first,
        last,
        "Numeric tick labels differ from their positions. Verify the intended scale conversion",
        0.94,
    )


def numeric_vector(node):
    if isinstance(node, (ast.List, ast.Tuple)):
        try:
            values = ast.literal_eval(node)
            if all(type(v) in (int, float, str) for v in values):
                return values
        except (ValueError, TypeError):
            return None


def method(node, op):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == op
    )


def overlap_count(node):
    if not isinstance(node, ast.Call) or symbol(node.func) != "len" or not node.args:
        return False
    obj = node.args[0]
    return (isinstance(obj, ast.BinOp) and isinstance(obj.op, ast.BitAnd)) or method(
        obj, "intersection"
    )


def column_ref(node):
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and isinstance(node.slice, (ast.Constant, ast.Name))
    ):
        return node.value.id, ast.unparse(node.slice)


def check_analysis(stmt, expr, targets, nodes, calls, name, facts, pending, emit):
    def ref(node):
        return node.id if isinstance(node, ast.Name) else column_ref(node)

    def get(node, kind):
        fact = facts.get(ref(node))
        if fact and fact[0] == kind:
            return fact[1]

    def distance(node):
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Sub)
            and number(node.left, 1)
        ):
            return (
                isinstance(node.right, ast.Call)
                and name(node.right.func) == "cosine_similarity"
            )
        if isinstance(node, ast.Call):
            op = name(node.func)
            if op == "squareform" and node.args:
                return distance(node.args[0]) or get(node.args[0], "distance")
            return op in {
                "cosine_distances",
                "euclidean_distances",
                "pairwise_distances",
                "cdist",
                "pdist",
            }

    def rounded(node):
        if isinstance(node, ast.Call) and name(node.func) == "round":
            return get(argument(node, 0, "a"), "fpr") or get(
                getattr(node.func, "value", None), "fpr"
            )
        return get(node, "rounded")

    def selection(node):
        if isinstance(node, ast.Compare) and isinstance(node.ops[0], (ast.Lt, ast.LtE)):
            return rounded(node.left)
        if (
            isinstance(node, ast.Call)
            and name(node.func) in {"where", "nonzero", "flatnonzero"}
            and node.args
        ):
            return selection(node.args[0])
        if isinstance(node, ast.Subscript):
            return selection(node.value)
        return get(node, "selection")

    def filtered(node):
        if method(node, "copy"):
            return filtered(node.func.value)
        if method(node, "query"):
            return symbol(node.func.value)
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and isinstance(
                node.slice,
                (
                    ast.Name,
                    ast.Compare,
                    ast.BinOp,
                    ast.UnaryOp,
                    ast.Call,
                    ast.Subscript,
                ),
            )
        ):
            return node.value.id
        return get(node, "filtered")

    def aggregate(node):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"sum", "count", "size"}
        ):
            group = node.func.value
            if isinstance(group, ast.Subscript):
                group = group.value
            if method(group, "groupby"):
                table = filtered(group.func.value)
                key = argument(group, 0, "by")
                if table and isinstance(key, (ast.Name, ast.Constant)):
                    return table, ast.unparse(key)
        return get(node, "aggregate")

    def hypergeom(node, op):
        return method(node, op) and name(node.func.value) == "hypergeom"

    if isinstance(stmt, ast.AugAssign):
        targets = [stmt.target]
    lhs = targets[0] if targets else None
    dest = ref(lhs)
    first, last = expr.lineno, expr.end_lineno
    result = None
    if overlap_count(expr):
        result = "overlap", first
    elif distance(expr):
        result = "distance", first
    elif origin := rounded(expr):
        result = "rounded", origin
    elif origin := selection(expr):
        result = "selection", origin
    elif table := filtered(expr):
        result = "filtered", table
    elif group := aggregate(expr):
        result = "aggregate", group
    elif method(expr, "map") and isinstance(dest, tuple):
        key = column_ref(expr.func.value)
        if key and key[0] == dest[0] and key == aggregate(argument(expr, 0, "arg")):
            result = "mapped", first

    def correction(total, mass):
        if not hypergeom(mass, "pmf"):
            return
        k = argument(mass, 0, "k")
        if k is None:
            return
        if hypergeom(total, "sf"):
            observed = argument(total, 0, "k")
            if observed and ast.dump(observed) == ast.dump(k):
                corrected.add(total)
        elif (prior := get(total, "tail")) and prior[1] == ast.dump(k):
            pending.pop(("tail", prior[0]), None)

    corrected = set()
    if isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Add):
        correction(stmt.target, expr)
    for node in nodes:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            correction(node.left, node.right)
            correction(node.right, node.left)

    filled = set()
    for call in calls:
        if method(call, "fillna") and number(argument(call, 0, "value"), 0):
            filled.update(ast.walk(call.func.value))
            if origin := get(call.func.value, "mapped"):
                for key in [k for k in pending if k[:2] == ("map", origin)]:
                    del pending[key]
                facts.pop(ref(call.func.value))
            elif ratio := get(call.func.value, "ratio"):
                pending.pop(ratio, None)
        if name(call.func) in {"score_K", "vendi_score"}:
            matrix = argument(call, 0, "K")
            origin = get(matrix, "distance")
            if origin or distance(matrix):
                emit(
                    "vendi_distance_as_similarity",
                    origin or first,
                    last,
                    "Vendi score receives pairwise distances directly as a similarity matrix",
                    0.97,
                )
        if method(call, "set_ticks") or method(call, "set_ticklabels"):
            key = ("ticks", ast.unparse(call.func.value))
            if method(call, "set_ticks"):
                facts[key] = (first, numeric_vector(argument(call, 0, "ticks")))
                labels = numeric_vector(argument(call, 1, "labels"))
            else:
                labels = numeric_vector(argument(call, 0, "labels"))
            if key in facts and labels:
                start, breaks = facts[key]
                check_ticks(breaks, labels, start, last, emit)
        if hypergeom(call, "sf"):
            k = argument(call, 0, "k")
            origin = get(k, "overlap")
            if (origin or overlap_count(k)) and call not in corrected:
                pending["tail", call.lineno] = (
                    "overlap_pvalue_excludes_observation",
                    origin or first,
                    last,
                    "Hypergeometric survival function excludes the observed overlap",
                    0.97,
                )
                if call is expr:
                    result = "tail", (call.lineno, ast.dump(k))

    for node in nodes:
        if (
            isinstance(node, ast.Subscript)
            and (origin := get(node.value, "tpr"))
            and selection(node.slice) == origin
        ):
            emit(
                "rounded_fpr_before_threshold",
                origin,
                last,
                "Sensitivity selected after rounding false-positive rates before the cutoff",
                0.96,
            )
        if node in filled:
            continue
        if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)) or (
            isinstance(node, ast.Call) and name(node.func) in {"mean", "div", "divide"}
        ):
            for part in ast.walk(node):
                if part not in filled and (origin := get(part, "mapped")):
                    key = ("map", origin, last)
                    if node is expr:
                        result = "ratio", key
                    pending[key] = (
                        "pandas_filtered_groupby_map_missing_fillna_zero",
                        origin,
                        last,
                        "Filtered group totals mapped onto the full table can leave absent groups missing in a ratio or mean",
                        0.94,
                    )

    for target in targets:
        key = ref(target)
        facts.pop(key, None)
        if isinstance(key, str):
            facts.pop(("ticks", key), None)
            for item, (kind, source) in list(facts.items()):
                if (
                    (isinstance(item, tuple) and item[0] == key)
                    or (kind == "filtered" and source == key)
                    or (kind == "aggregate" and source[0] == key)
                ):
                    del facts[item]
    if (
        isinstance(expr, ast.Call)
        and name(expr.func) == "roc_curve"
        and len(targets) >= 2
    ):
        for target, kind in zip(targets, ("fpr", "tpr")):
            if isinstance(target, ast.Name):
                facts[target.id] = (kind, first)
    elif dest and result and not isinstance(stmt, ast.AugAssign):
        facts[dest] = result


def python_hits(source, emit):
    tree = _parse_python_quiet(source)
    if tree is None:
        raise SyntaxError
    imports = _collect_imports(tree)

    def name(expr):
        raw = symbol(expr)
        return imports.get(raw, raw)

    def inspect(block, env, in_fold=False, facts=None):
        facts = {} if facts is None else facts
        pending = {}

        def lookup(expr, key):
            if isinstance(expr, ast.Name):
                return env.get(expr.id, {}).get(key)
            return None

        def lineage(expr):
            if isinstance(expr, ast.Name):
                return env.get(expr.id, {}).copy()
            if isinstance(expr, ast.Attribute) and expr.attr in {"values", "T"}:
                return lineage(expr.value)
            if isinstance(expr, ast.Call):
                fn = name(expr.func)
                if fn in CONVERT and expr.args:
                    return lineage(expr.args[0])
                if fn in {
                    "copy",
                    "astype",
                    "to_numpy",
                    "reshape",
                    "float",
                    "clone",
                } and isinstance(expr.func, ast.Attribute):
                    return lineage(expr.func.value)
            return {}

        def constructor(expr):
            return (
                name(expr.func) if isinstance(expr, ast.Call) else lookup(expr, "type")
            )

        for stmt in block:
            if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                inspect(stmt.body, {})
                continue
            expr = getattr(stmt, "value", None)
            if isinstance(stmt, ast.For):
                expr = stmt.iter
            targets = []
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                target = (
                    stmt.targets[0] if isinstance(stmt, ast.Assign) else stmt.target
                )
                targets = (
                    list(target.elts)
                    if isinstance(target, (ast.List, ast.Tuple))
                    else [target]
                )
            lhs = targets[0] if targets else None
            dest = lhs.id if isinstance(lhs, ast.Name) else ""
            first, last = stmt.lineno, stmt.end_lineno
            state = lineage(expr)
            nodes = list(ast.walk(expr)) if expr else []
            names = {n.id for n in nodes if isinstance(n, ast.Name)}
            calls = [n for n in nodes if isinstance(n, ast.Call)]
            ops = {name(c.func) for c in calls}
            if expr:
                check_analysis(
                    stmt, expr, targets, nodes, calls, name, facts, pending, emit
                )
            fold = False
            if isinstance(expr, ast.Call):
                state["type"] = name(expr.func)
            if dest:
                check_metric(dest, expr, ops, env, state, first, last, emit)
            test_labels = any(
                TEST_LABEL.fullmatch(v) or env.get(v, {}).get("test_label")
                for v in names
            )
            curve = next(
                (env[v]["curve"] for v in sorted(names) if env.get(v, {}).get("curve")),
                None,
            )
            if not in_fold and (curve or test_labels):
                if ops & CURVES or curve:
                    state["curve"] = curve or first
                if THRESHOLD.match(dest) and (
                    ops & SELECT or (curve and isinstance(expr, ast.Subscript))
                ):
                    emit(
                        "test_threshold",
                        curve or first,
                        last,
                        "Threshold selected from held-out labels",
                        0.96,
                    )
            if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name):
                col = expr.slice
                if isinstance(col, ast.Constant) and isinstance(col.value, str):
                    state["column"] = (expr.value.id, col.value)
                elif isinstance(col, ast.List):
                    state["columns"] = (
                        expr.value.id,
                        {v.value for v in col.elts if isinstance(v, ast.Constant)},
                        first,
                    )
            lambda_args = {
                a.arg
                for n in nodes
                if isinstance(n, ast.Lambda)
                for a in (n.args.posonlyargs + n.args.args + n.args.kwonlyargs)
            }
            non_lambda_names = names - lambda_args
            label_column = any(
                isinstance(n, ast.Subscript)
                and isinstance(n.slice, ast.Constant)
                and n.slice.value in {"y", "target", "label", "y_test"}
                for n in nodes
            )
            if not in_fold and (
                test_labels or non_lambda_names & {"target", "labels", "y_train", "y_test"} or label_column
            ):
                if isinstance(lhs, ast.Subscript) and FEATURE.fullmatch(
                    symbol(lhs.value)
                ):
                    emit(
                        "target_feature",
                        first,
                        last,
                        "Feature column derived directly from labels",
                        0.97,
                    )
                if FEATURE.fullmatch(dest) and ops & {
                    "concat",
                    "concatenate",
                    "column_stack",
                    "hstack",
                    "stack",
                    "cat",
                    "assign",
                }:
                    emit(
                        "target_feature",
                        first,
                        last,
                        "Labels included in feature construction",
                        0.94,
                    )

            for call in reversed(calls):
                op = name(call.func)
                recv = getattr(call.func, "value", None)
                cls = constructor(recv)
                data = argument(call, 0, "X")
                fit = (
                    op in {"fit", "fit_transform", "fit_resample"}
                    and cls in LEAKY_TRANSFORMERS
                )
                if fit or op in FUNCTIONAL_SCALERS | {"zscore"}:
                    origin = (call.lineno, f"{cls}.{op}" if fit else op)
                    if op == "fit" or not targets:
                        if isinstance(data, ast.Name):
                            env.setdefault(data.id, {})["fit"] = origin
                        if isinstance(recv, ast.Name):
                            env.setdefault(recv.id, {})["fitted"] = origin
                        if op == "fit":
                            state.update(type=cls, fitted=origin)
                    else:
                        state["fit"] = origin
                if op == "transform" and (prior := lookup(recv, "fitted")):
                    state["fit"] = prior
                cv_split = op == "split" and cls in CV_SPLITTER_CLASSES
                split = (
                    op in {"train_test_split", "random_split"}
                    or cv_split
                    or op in CV_EVAL_FUNCTIONS
                )
                if cv_split:
                    fold = True
                if op in CV_EVAL_FUNCTIONS:
                    data = argument(call, 1, "X")
                if split or op == "fit":
                    info = lineage(data)
                    if split and (origin := info.get("fit")):
                        emit(
                            "fit_before_split",
                            origin[0],
                            call.end_lineno,
                            f"{origin[1]} before {op} on the same data",
                            0.97,
                        )
                    label = argument(call, 2 if op in CV_EVAL_FUNCTIONS else 1, "y")
                    col = lineage(label).get("column")
                    cols = info.get("columns")
                    if cols and col and cols[0] == col[0] and col[1] in cols[1]:
                        emit(
                            "target_feature",
                            cols[2],
                            call.end_lineno,
                            f"Target column {col[1]} included in features",
                            0.99,
                        )
                    elif (
                        cols
                        and not col
                        and symbol(label) in {"y", "target", "label"}
                        and symbol(label) in cols[1]
                    ):
                        emit(
                            "target_feature",
                            cols[2],
                            call.end_lineno,
                            f"Features include a column named for the target {symbol(label)}",
                            0.90,
                        )
            for i, target in enumerate(targets):
                if isinstance(target, ast.Name):
                    env[target.id] = state if i == 0 else {}
                    if i == 3 and "train_test_split" in ops:
                        env[target.id]["test_label"] = True
                    if "curve" in state and ops & CURVES:
                        env[target.id]["curve"] = state["curve"]
            for field in ("body", "orelse", "finalbody"):
                nested = getattr(stmt, field, None)
                if nested:
                    inspect(
                        nested,
                        {k: v.copy() for k, v in env.items()},
                        in_fold or fold,
                        facts.copy(),
                    )

        for hit in pending.values():
            emit(*hit)

    inspect(tree.body, {})


RID = r"[a-zA-Z.][\w.]*"
RVAR = rf"{RID}(?:\s*\$\s*{RID}|\[\[[^\[\]]+\]\]|\[\s*,?\s*[\w.]+\])?"
RINDEX = re.compile(r"\[\s*,\s*(?:[\w.]+|'')\s*\]")
RMEAN = re.compile(r"(?<![\w.$])mean\s*\(([^()]*)\)")
RASSIGN = re.compile(rf"^({RID})(?:\$({RID}))?\s*(?:<-|=(?!=))\s*(.+)")
RSPLIT = re.compile(
    rf"\b(initial_split|createDataPartition|sample\.split|createFolds|vfold_cv|train_test_split|sample)\s*\(\s*(?:(?:nrow|seq_len|length)\s*\(\s*)*({RID})"
)
RSTAT = re.compile(rf"\b(scale|sd|cor)\s*\(\s*({RID})")
RNUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
RFIXED = re.compile(
    rf"(?:\bscale\s*\(.*\b(?:center|scale)\s*=\s*{RNUM}|-\s*{RNUM}\s*\)\s*/\s*{RNUM})"
)
RLEVELS = re.compile(r"\blevels\s*=\s*c\s*\(([^()]*)\)")
RSTRING = re.compile(r"""(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|#.*""")


def r_statements(source, ext):
    lines = (
        _extract_rmd_r_chunks(source)
        if ext == ".rmd"
        else enumerate(source.splitlines(), 1)
    )
    pending, depth = [], 0
    for line, raw in lines:
        masked = RSTRING.sub(
            lambda m: "" if m[0].startswith("#") else "''", raw
        ).strip()
        if not masked:
            continue
        if not pending:
            first = line
        pending.append(masked)
        depth += masked.count("(") - masked.count(")")
        if depth <= 0 or "{" in masked or "}" in masked:
            yield first, line, " ".join(pending)
            pending, depth = [], 0


def r_hits(source, ext, emit):
    fitted, newdata, factors, models, stats = {}, {}, {}, {}, {}
    lines = source.splitlines()
    for first, last, code in r_statements(source, ext):
        if re.search(r"\bfunction\s*\(", code):
            fitted, newdata, factors, models, stats = {}, {}, {}, {}, {}
        for m in RMEAN.finditer(code):
            args = [
                a.strip()
                for a in RINDEX.sub("[col]", m[1]).split(",")
                if not re.match(r"\s*(na.rm|trim)\s*=", a)
            ]
            if len(args) < 2 or not all(re.fullmatch(RVAR, a) for a in args):
                continue
            if any(
                re.fullmatch(r"T|F|TRUE|FALSE|NA|NULL|.*trim.*|na.rm", a, re.IGNORECASE)
                for a in args[1:]
            ):
                continue
            score = 0.98 if len(args) >= 3 or "$" in args[1] or "[" in args[1] else 0.90
            emit(
                "r_variadic_mean",
                first,
                last,
                f"mean receives {len(args)} separate inputs. The second binds to trim, not another observation",
                score,
            )

        if split := RSPLIT.search(code):
            fn, dataset = split.groups()
            if dataset in fitted:
                prior, op = fitted[dataset]
                emit(
                    "r_fit_before_split",
                    prior,
                    last,
                    f"{op} on {dataset} before {fn}",
                    0.95,
                )
            elif dataset in stats:
                prior, op = stats[dataset]
                emit(
                    "r_stat_before_split",
                    prior,
                    last,
                    f"{op} computed on {dataset} before {fn}. Verify how the estimate is used",
                    0.80,
                )
        if pred := re.search(
            rf"\bpredict\s*\(\s*({RID})\s*,.*?\bnewdata\s*=\s*(.+)", code
        ):
            model, expr = pred.groups()
            data = re.match(RID, expr)
            dataset = data[0] if data else ""
            if RFIXED.search(expr) or dataset in newdata:
                emit(
                    "r_fixed_prediction_scale",
                    newdata.get(dataset, first),
                    last,
                    "Prediction data standardized with literal constants. Verify against training estimates",
                    0.83,
                )
            training = models.get(model)
            for (table, column), (line, values) in factors.items():
                if table == dataset and (training, column) in factors:
                    train_line, expected = factors[training, column]
                    if values - expected:
                        emit(
                            "r_prediction_levels",
                            min(line, train_line),
                            last,
                            f"Prediction factor {column} declares levels absent from training",
                            0.93,
                        )
        if not (assignment := RASSIGN.match(code)):
            continue
        dest, column, rhs = assignment.groups()
        if not column:
            fitted.pop(dest, None)
            stats.pop(dest, None)
            newdata.pop(dest, None)
            models.pop(dest, None)
            factors = {k: v for k, v in factors.items() if k[0] != dest}
        else:
            factors.pop((dest, column), None)
        if match := RSTAT.search(rhs):
            fitted[dest] = (first, match[1])
            stats[match[2]] = (first, match[1])
        elif column or re.search(r"[/\-*]", rhs):
            for var in re.findall(RID, rhs):
                if var in fitted:
                    fitted[dest] = fitted[var]
                    break
        if RFIXED.search(rhs):
            newdata[dest] = first
        if (
            column
            and "factor(" in rhs
            and (lev := RLEVELS.search(" ".join(lines[first - 1 : last])))
        ):
            factors[dest, column] = (
                first,
                {x.strip().strip("'\"") for x in lev[1].split(",")},
            )
        if fit := re.search(
            r"\b(?:lm|glm|randomForest|train|rpart|lmer)\s*\(.*?\bdata\s*=\s*("
            + RID
            + ")",
            rhs,
        ):
            models[dest] = fit[1]


def r_analysis(source, ext, emit):
    lines = source.splitlines()
    active = list(lines) if ext == ".r" else [""] * len(lines)
    if ext != ".r":
        for line, code in _extract_rmd_r_chunks(source):
            active[line - 1] = code

    def mask(match):
        literal = match[0]
        if literal.startswith("#"):
            return ""
        return literal if re.fullmatch(RNUM, literal[1:-1].strip()) else "''"

    code = "\n".join(RSTRING.sub(mask, line) for line in active)
    starts = [0] + [m.end() for m in re.finditer("\n", code)]

    def line(pos):
        return bisect_right(starts, pos)

    pairs, commas, stack = {}, defaultdict(list), []
    for token in re.finditer(r"[()[\]{},]", code):
        if token[0] in "([{":
            stack.append(token.start())
        elif stack:
            if token[0] == ",":
                commas[stack[-1]].append(token.start())
            else:
                pairs[stack.pop()] = token.start()

    def arguments(start):
        edges = [start, *commas[start], pairs[start]]
        return [code[a + 1 : b].strip() for a, b in pairwise(edges)]

    def vector(value):
        if m := re.fullmatch(r"c\s*\(([^()]*)\)", value):
            values = [v.strip().strip("'\"") for v in m[1].split(",")]
            if all(re.fullmatch(RNUM, v) for v in values):
                return values

    def overlap(value):
        return re.fullmatch(
            r"length\s*\(\s*intersect\s*\(.*\)\s*\)|sum\s*\(.*&.*\)", value, re.DOTALL
        )

    def through_origin(value):
        fit = re.match(r"(?:stats::)?lm\s*\(", value)
        if not fit:
            return False
        formula = value[fit.end() : -1]
        while "(" in formula:
            simplified = re.sub(r"\([^()]*\)", "term", formula)
            if simplified == formula:
                return False
            formula = simplified
        _, _, rhs = formula.split(",", 1)[0].partition("~")
        terms = re.findall(
            r"(?:^|\+)\s*[01](?=\s*(?:[+-]|$))|-\s*1(?=\s*(?:[+-]|$))", rhs
        )
        return bool(terms and (terms[-1].endswith("0") or "-" in terms[-1]))

    models, counts, loops = {}, {}, []
    events = re.compile(
        rf"(?<![\w.])(?:(?P<field>{RID})\s*\$\s*(?:adj\.)?r\.squared\b|"
        rf"(?P<dest>{RID})\s*(?:<-|=(?!=))\s*|"
        r"(?P<fn>for|[sl]apply|ks\.test|wilcox\.test|t\.test|function|phyper|summary|glance|scale_\w+)\s*\()"
    )

    def report_r2(origin, last):
        if (
            origin
            and last - origin <= 30
            and not re.search(
                r"cent(?:er|re)(?:ed|d)?|standardi[sz]ed|\bscale\s*\(",
                "\n".join(lines[max(0, origin - 2) : last]),
                re.IGNORECASE,
            )
        ):
            emit(
                "r_uncentered_r2_through_origin",
                origin,
                last,
                "R² from a model without an intercept uses the uncentered sum of squares",
                0.95,
            )

    for event in events.finditer(code):
        pos = event.start()
        first = line(pos)
        if field := event["field"]:
            report_r2(models.get(field), first)
            continue
        if dest := event["dest"]:
            models.pop(dest, None)
            counts.pop(dest, None)
            rhs = re.compile(r"(?:\w+::)?(?:lm|length|sum|summary|glance)\s*\(").match(
                code, event.end()
            )
            if rhs and rhs.end() - 1 in pairs:
                stop = pairs[rhs.end() - 1] + 1
                value = code[rhs.start() : stop]
                summary = re.fullmatch(
                    rf"(?:\w+::)?(?:summary|glance)\s*\(\s*({RID})\s*\)", value
                )
                if summary and summary[1] in models:
                    models[dest] = models[summary[1]]
                elif through_origin(value):
                    models[dest] = first
                elif overlap(value) and re.compile(r"[ \t]*(?:$|[;\n}])").match(
                    code, stop
                ):
                    counts[dest] = first
            continue
        fn = event["fn"]
        start = event.end() - 1
        if start not in pairs:
            continue
        end = pairs[start]
        last = line(end)
        if fn == "function":
            models.clear()
            counts.clear()
            continue
        args = arguments(start)
        if fn in {"for", "sapply", "lapply"}:
            if fn == "for":
                loop = re.fullmatch(rf"({RID})\s+in\s+({RID})", args[0])
                if not loop:
                    continue
                iterator, vec = loop.groups()
                body = re.compile(r"\S").search(code, end + 1)
                if not body:
                    continue
                stop = pairs.get(
                    body.start(),
                    starts[line(body.start())]
                    if line(body.start()) < len(starts)
                    else len(code),
                )
            else:
                if len(args) < 2 or not re.fullmatch(RID, args[0]):
                    continue
                loop = re.match(rf"function\s*\(\s*({RID})\s*\)", args[1])
                if not loop:
                    continue
                iterator, vec, stop = loop[1], args[0], end
            loops = [loop for loop in loops if loop[0] > pos]
            loops.append((stop, iterator, vec, first))
        elif fn in {"ks.test", "wilcox.test", "t.test"}:
            nested = [loop for loop in loops if loop[0] > pos][-2:]
            if len(nested) != 2 or len(args) < 2:
                continue
            selectors = [
                set(
                    re.findall(
                        RID,
                        " ".join(
                            selector
                            for selector in re.findall(r"\[([^\]]+)\]", arg)
                            if "==" in selector
                            or "!=" in selector
                            or re.fullmatch(RID, selector.strip())
                        ),
                    )
                )
                for arg in args[:2]
            ]
            if all(
                vec in sel and it not in sel
                for (_, it, vec, _), sel in zip(nested, selectors)
            ):
                emit(
                    "r_pairwise_test_recycled_selectors",
                    nested[0][3],
                    last,
                    f"Both {fn} subsets use whole loop vectors instead of the current values",
                    0.97,
                )
        elif fn in {"summary", "glance"}:
            if not re.compile(r"\s*\$\s*(?:adj\.)?r\.squared\b").match(code, end + 1):
                continue
            origin = models.get(args[0])
            if not origin and through_origin(args[0]):
                origin = first
            report_r2(origin, last)
        else:
            named = {
                k.strip(): v.strip()
                for arg in args
                if "=" in arg
                for k, v in [arg.split("=", 1)]
            }
            if fn == "phyper" and named.get("lower.tail") in {"FALSE", "F"}:
                k = named.get("q", args[0])
                correction = re.compile(
                    r"\s*\+\s*(?:stats::)?dhyper\s*\(\s*(?:x\s*=\s*)?"
                    + re.escape(k)
                    + r"\s*,"
                )
                if (k in counts or overlap(k)) and not correction.match(code, end + 1):
                    emit(
                        "overlap_pvalue_excludes_observation",
                        counts.get(k, first),
                        last,
                        "Upper hypergeometric tail excludes the observed overlap",
                        0.97,
                    )
            elif fn.endswith("_continuous") or fn.startswith(
                ("scale_fill_", "scale_color_", "scale_colour_")
            ):
                check_ticks(
                    vector(named.get("breaks", "")),
                    vector(named.get("labels", "")),
                    first,
                    last,
                    emit,
                )


def stata_hits(source, emit):
    def mask(match):
        if match[0].startswith('"'):
            return "''"
        if match[0].startswith("///"):
            return "///"
        return "\n" * match[0].count("\n")

    code = re.sub(
        r'(?m)"[^"\n]*"|/\*[\s\S]*?\*/|//[^\n]*|^[ \t]*\*[^\n]*', mask, source
    )
    complete = set()
    for line, raw in enumerate(code.splitlines(), 1):
        command = raw.strip()
        if re.match(r"(?:use|clear|merge|append|import|restore)\b", command):
            complete.clear()
        if guard := re.fullmatch(
            r"(?:drop\s+if\s+|(?:keep\s+if|assert)\s+!\s*)missing\(\s*(\w+)\s*\)",
            command,
        ):
            complete.add(guard[1])
        if re.match(
            r"^(?:(?:qui(?:etly)?|cap(?:ture)?|noi(?:sily)?)\s+)*merge\s+m:m\b", command
        ):
            emit(
                "stata_merge_mm",
                line,
                line,
                "Many-to-many merge pairs repeated keys by observation order",
                0.98,
            )
        condition = re.match(
            r"(?:(?:gen(?:erate)?|replace)\s+(?:byte\s+|int\s+|float\s+|double\s+)?\w+\s*=|(?:keep|drop)\s+if)\s*\(?\s*([A-Za-z_]\w*)\s*>=?\s*"
            + RNUM
            + r"\s*\)?\s*$",
            command,
        )
        if condition and condition[1] not in complete:
            emit(
                "stata_missing_gt_trap",
                line,
                line,
                f"Stata counts missing {condition[1]} values as greater than a numeric cutoff",
                0.94,
            )


def scanpy_warnings(raw, cells, emit):
    positions = {index: start for start, _, index in cells}
    for index, cell in enumerate(json.loads(raw)["cells"]):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        for output in cell.get("outputs", []):
            if (
                not isinstance(output, dict)
                or output.get("output_type") != "stream"
                or output.get("name", "stderr") != "stderr"
            ):
                continue
            message = "".join(output.get("text", ""))
            context = (
                r"(?:scanpy[/\\]tools[/\\]_rank_genes_groups\.py|rank_genes_groups\b)"
            )
            overflow = r"RuntimeWarning:\s*overflow encountered in expm1\b"
            warning = re.search(
                rf"{context}[^\n]*\s*{overflow}|{overflow}[^\n]*{context}", message
            )
            if warning:
                start = positions.get(index, 1)
                emit(
                    "scanpy_raw_count_expm1_dge_overflow",
                    start,
                    start,
                    "Saved Scanpy differential-expression warning reports expm1 overflow. Verify input normalization",
                    0.99,
                    output_cell=index + 1,
                    warning=warning[0][:500],
                )
                break


def scan_source(path, source):
    ext = Path(path).suffix.lower()
    cells = []
    if ext == ".ipynb":
        raw = source
        notebook = _extract_notebook_python(source)
        if not notebook:
            raise ValueError("notebook format")
        source, cells = notebook
    lines = source.splitlines()
    matches = {}

    def emit(rule, start, end, summary, score, *, output_cell=None, warning=None):
        snippet = (
            lines[start - 1 : end]
            if end - start <= 2
            else [lines[start - 1], "...", lines[end - 1]]
        )
        evidence = {
            "scanner_name": SCANNER,
            "file_path": path,
            "line_start": start,
            "line_end": end,
            "rule": rule,
            "score": score,
            "severity": "high",
            "summary": summary,
            "code_snippet": "\n".join(line[:500] for line in snippet),
        }
        if cells:
            for key, line in (("start", start), ("end", end)):
                for a, b, idx in cells:
                    if a <= line <= b:
                        evidence["cell_" + key] = idx + 1
                        evidence["cell_line_" + key] = line - a + 1
                        break
        if output_cell is not None:
            evidence.update(
                cell_start=output_cell, cell_end=output_cell, warning=warning
            )
            if not any(index + 1 == output_cell for _, _, index in cells):
                evidence["code_snippet"] = ""
        matches[rule, start, end, output_cell] = evidence

    if ext in (".r", ".rmd"):
        r_hits(source, ext, emit)
    if ext in (".r", ".rmd", ".qmd"):
        r_analysis(source, ext, emit)
    elif ext == ".do":
        stata_hits(source, emit)
    elif ext in (".py", ".ipynb"):
        if ext == ".ipynb":
            scanpy_warnings(raw, cells, emit)
        try:
            python_hits(source, emit)
        except SyntaxError:
            if not matches:
                raise
    return list(matches.values())


def audit_repo(session, repo):
    report = {
        "repo_url": repo.url,
        "commit_sha": None,
        "files": 0,
        "bytes": 0,
        "file_errors": 0,
        "parse_errors": 0,
        "oversize": 0,
        "truncated": False,
    }
    hits = []
    fetch = Fetch(session)
    try:
        for index, (path, data) in enumerate(repo_files(fetch, repo, report)):
            if report["bytes"] + len(data) > MAX_BYTES or index >= MAX_FILES:
                report["truncated"] = True
                break
            report["bytes"] += len(data)
            try:
                matches = scan_source(path, data.decode("utf-8-sig", errors="replace"))
            except (
                ValueError,
                SyntaxError,
                TypeError,
                AttributeError,
                RecursionError,
                OverflowError,
            ):
                report["parse_errors"] += 1
                continue
            report["files"] += 1
            for hit in matches:
                hit.update(
                    repo_url=repo.url,
                    commit_sha=report["commit_sha"],
                    file_sha256=hashlib.sha256(data).hexdigest(),
                )
                hits.append(hit)
    except FETCH_ERRORS as e:
        report["error"] = (
            str(e)
            if type(e) is ValueError and str(e).startswith("HTTP ")
            else type(e).__name__
        )
    report["hits"] = len(hits)
    return report, hits


def enqueue(hits):
    grouped = defaultdict(dict)
    for h in hits:
        if h["score"] >= 0.93:
            grouped[h["paper_id"]][h["fingerprint"]] = h
    if not grouped:
        return []
    inserted = {}
    with connect() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(99001)")
        next_id = conn.execute(
            "SELECT COALESCE(MAX(id),0)+1 AS id FROM scanner_hits"
        ).fetchone()["id"]
        for pid, unique in grouped.items():
            if not conn.execute(
                f"SELECT 1 FROM grade_s_candidates g WHERE pmcid=%s AND {ELIGIBLE}",
                (pid, SCANNER),
            ).fetchone():
                continue
            for hit in unique.values():
                conn.execute(
                    """
                    INSERT INTO scanner_hits(id, paper_id, scanner_name, score, status, summary, evidence_json)
                    VALUES (%s, %s, %s, %s, 'new', %s, %s)
                """,
                    (next_id, pid, SCANNER, hit["score"], hit["summary"], Jsonb(hit)),
                )
                inserted[next_id] = hit
                next_id += 1
    if inserted:
        with connect() as conn:
            rows = conn.execute(
                """
                SELECT id, evidence_json FROM scanner_hits WHERE id = ANY(%s)
                AND scanner_name = %s AND paper_id = evidence_json->>'paper_id'
            """,
                (list(inserted), SCANNER),
            ).fetchall()
        if {r["id"]: r["evidence_json"] for r in rows} != inserted:
            raise RuntimeError("Post-commit verification failed")
        subprocess.run(
            [sys.executable, ROOT / "scripts/check_db_invariants.py", "--strict"],
            check=False,
            stdout=sys.stderr,
        )
    return list(inserted)


def main():
    parser = argparse.ArgumentParser(
        description="Statically inspect repositories linked from highly cited papers"
    )
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--min-citations", type=int, default=50)
    parser.add_argument("--journals", help="Comma-separated journal names to include")
    parser.add_argument("--since-year", type=int, default=0)
    parser.add_argument("--pmc-only", action="store_true")
    parser.add_argument("--checked-file", type=Path, help="Persist checked paper IDs to skip on future runs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Print evidence without writing (default)",
    )
    mode.add_argument(
        "--enqueue", action="store_true", help="Queue high-confidence review leads"
    )
    args = parser.parse_args()
    if args.limit < 0 or args.min_citations < 0:
        parser.error("Limits must be nonnegative")
    checked = _load_checked(args.checked_file)
    papers = candidates(
        args.limit, args.min_citations, args.journals, args.since_year, args.pmc_only, checked
    )
    counts = Counter(papers=len(papers), hits=0, files=0, repositories=0)
    hits = []
    processed_ids = []
    with requests.Session() as session:
        session.trust_env = False
        session.headers["User-Agent"] = (
            "AuditScience-LinkedCode/1 (+https://audit.science)"
        )
        for paper in papers:
            processed_ids.append(paper["paper_id"])
            repos = discover(session, paper, counts)
            meta = {
                k: v
                for k, v in paper.items()
                if k not in {"impact_signals", "source_urls", "s3_key"}
            }
            reports = []
            counts["papers_with_links"] += bool(repos)
            counts["links"] += len(repos)
            for repo in repos[:3]:
                report, matches = audit_repo(session, repo)
                reports.append(report)
                counts["repositories"] += 1
                counts["repositories_with_code"] += bool(report["files"])
                counts["files"] += report["files"]
                counts["hits"] += len(matches)
                for match in matches:
                    hit = {**meta, **match}
                    key = [
                        hit[k]
                        for k in (
                            "paper_id",
                            "repo_url",
                            "file_path",
                            "file_sha256",
                            "line_start",
                            "line_end",
                            "rule",
                        )
                    ]
                    hit["fingerprint"] = hashlib.sha256(
                        json.dumps(key).encode()
                    ).hexdigest()
                    print(json.dumps(hit), flush=True)
                    hits.append(hit)
            print(
                json.dumps(
                    {
                        "paper_id": paper["paper_id"],
                        "citations": paper["citations"],
                        "links": len(repos),
                        "repositories": reports,
                    }
                ),
                file=sys.stderr,
                flush=True,
            )
    counts["inserted"] = len(enqueue(hits)) if args.enqueue else 0
    _append_checked(args.checked_file, processed_ids)
    print(json.dumps(counts), file=sys.stderr)


if __name__ == "__main__":
    main()
