"""Build and validate data-driven Stage-4 explainer specs.

A spec lives in Postgres at ``findings.evidence_json -> 'reader_brief' ->
'explainer_spec'`` and is rendered by ``web/src/components/featured/
DynamicExplainer.tsx`` with no code change or redeploy. Pass raw Python arrays
to the ``build_*`` functions: they normalise every plot into the SVG geometry
the renderer expects, so nobody has to print coordinate lists by hand. Every
builder validates its result and raises ``ValueError`` listing all problems.

    from explainer_spec_builder import build_series_recordings_spec
    spec = build_series_recordings_spec(
        "Fig. 3b · Growth over 120 min", "All 121 readings match",
        [("P65", "P66")], [[1.0, 2.0, 4.0, 3.0]])
    # UPDATE findings SET evidence_json = jsonb_set(evidence_json,
    #   '{reader_brief,explainer_spec}', %s::jsonb) WHERE id = ...

``validate_explainer_spec(spec)`` returns a list of error strings (empty when
valid). The checks mirror the renderer: plot bounds, finite numbers, non-empty
labels and conservative text widths for the 360 x 240 card.
"""

from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable, Sequence

KINDS = (
    "offsets", "averages", "streams", "paired_crops", "series", "volatile_formula",
    "code_proof", "bound_check", "reagent_target", "table_check",
)
AVERAGES_VARIANTS = ("midpoint", "imputed", "derived")
SERIES_VARIANTS = ("curve_check", "recordings", "scaled", "overlay")
CODE_PROOF_VARIANTS = ("value_shift", "split_leak")
BOUND_CHECK_VARIANTS = ("limit", "paired_bars")
TABLE_CHECK_VARIANTS = ("swap", "breakdown")
PARTITION_COLORS = ("teal", "tealMid", "tealLight")

# Plot geometry (SVG units) shared with the renderer.
RECORDINGS_X = (0.0, 130.0)
RECORDINGS_Y = (0.0, 1.0)
OVERLAY_X = (20.0, 340.0)
OVERLAY_Y = (0.0, 100.0)
CURVE_Y = (4.0, 78.0)
CURVE_WIDTH_ONE = 320.0
CURVE_WIDTH_TWO = 148.0
SCALED_X = (0.0, 148.0)
SCALED_Y = (3.0, 84.0)

MAX_POINTS = 400
MAX_TEXT = 400
_EPS = 1e-6


# --------------------------------------------------------------------------
# Text width model. Deliberately conservative: DM Sans averages ~0.45-0.5 em, IBM
# Plex Mono is exactly 0.6 em. Semi-bold and bold get a wider factor.
# --------------------------------------------------------------------------

def text_width(text: str, size: float, weight: int = 400, mono: bool = False) -> float:
    factor = 0.6 if mono else (0.55 if weight >= 600 else 0.5)
    return len(text) * size * factor


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class _Checker:
    def __init__(self) -> None:
        self.errors: list[str] = []

    def err(self, path: str, message: str) -> None:
        self.errors.append(f"{path}: {message}")

    def obj(self, value: Any, path: str) -> dict | None:
        if not isinstance(value, dict):
            self.err(path, "must be an object")
            return None
        return value

    def text(self, parent: dict, key: str, path: str, size: float, max_width: float,
             weight: int = 400, mono: bool = False, optional: bool = False,
             allow_empty: bool = False) -> str | None:
        value = parent.get(key)
        where = f"{path}.{key}"
        if value is None and optional:
            return None
        if not isinstance(value, str):
            self.err(where, "must be a string")
            return None
        if not allow_empty and not value.strip():
            self.err(where, "must not be empty")
            return None
        if value != value.strip():
            self.err(where, "must not have leading or trailing whitespace")
        if len(value) > MAX_TEXT:
            self.err(where, f"longer than {MAX_TEXT} characters")
            return value
        width = text_width(value, size, weight, mono)
        if width > max_width + _EPS:
            self.err(where, f"too wide for the card ({width:.0f} > {max_width:.0f} units): {value!r}")
        return value

    def number(self, value: Any, path: str, low: float | None = None,
               high: float | None = None) -> float | None:
        if not _finite(value):
            self.err(path, "must be a finite number")
            return None
        if low is not None and value < low - _EPS:
            self.err(path, f"must be >= {low}")
        if high is not None and value > high + _EPS:
            self.err(path, f"must be <= {high}")
        return float(value)

    def integer(self, value: Any, path: str, low: int, high: int) -> int | None:
        if isinstance(value, bool) or not isinstance(value, int):
            self.err(path, "must be an integer")
            return None
        if not low <= value <= high:
            self.err(path, f"must be between {low} and {high}")
        return value

    def array(self, value: Any, path: str, low: int, high: int) -> list | None:
        if not isinstance(value, list):
            self.err(path, "must be an array")
            return None
        if not low <= len(value) <= high:
            self.err(path, f"must have {low}–{high} items, has {len(value)}")
        return value

    def points(self, value: Any, path: str, xs: tuple[float, float], ys: tuple[float, float],
               minimum: int = 2, monotonic_x: bool = True) -> list | None:
        pts = self.array(value, path, minimum, MAX_POINTS)
        if pts is None:
            return None
        previous = -math.inf
        for i, pt in enumerate(pts):
            where = f"{path}[{i}]"
            if (not isinstance(pt, list) or len(pt) != 2 or not _finite(pt[0]) or not _finite(pt[1])):
                self.err(where, "must be a finite [x, y] pair")
                return pts
            x, y = pt
            if not xs[0] - 0.01 <= x <= xs[1] + 0.01:
                self.err(where, f"x={x} outside [{xs[0]}, {xs[1]}]")
            if not ys[0] - 0.01 <= y <= ys[1] + 0.01:
                self.err(where, f"y={y} outside [{ys[0]}, {ys[1]}]")
            if monotonic_x and x < previous - _EPS:
                self.err(where, "x must not decrease")
            previous = x
        return pts


# --------------------------------------------------------------------------
# Validators
# --------------------------------------------------------------------------

def validate_explainer_spec(spec: Any) -> list[str]:
    """Return a list of error strings. An empty list means the spec is valid."""
    c = _Checker()
    root = c.obj(spec, "spec")
    if root is None:
        return c.errors
    kind = root.get("kind")
    if kind == "offsets":
        _offsets(c, root)
    elif kind == "averages":
        _averages(c, root)
    elif kind == "streams":
        _streams(c, root)
    elif kind == "paired_crops":
        _paired_crops(c, root)
    elif kind == "series":
        _series(c, root)
    elif kind == "volatile_formula":
        _volatile_formula(c, root)
    elif kind == "code_proof":
        _code_proof(c, root)
    elif kind == "bound_check":
        _bound_check(c, root)
    elif kind == "reagent_target":
        _reagent_target(c, root)
    elif kind == "table_check":
        _table_check(c, root)
    else:
        c.err("spec.kind", f"must be one of {', '.join(KINDS)}")
    return c.errors


def assert_valid_explainer_spec(spec: Any) -> dict:
    errors = validate_explainer_spec(spec)
    if errors:
        raise ValueError("Invalid explainer spec:\n  " + "\n  ".join(errors))
    return spec


def _header(c: _Checker, root: dict, path: str, title_width: float = 324.0) -> None:
    title = c.text(root, "title", path, 15, title_width, 650)
    source = c.text(root, "source", path, 14, title_width)
    if title and source and text_width(title, 15, 650) + text_width(source, 14) + 8 > title_width:
        c.err(path, "title and source overlap")


def _mono_size(rows: Sequence[dict]) -> float:
    if any(len(r["tail"]) > 10 for r in rows):
        return 10.5
    for r in rows:
        tail, a, b, d = r["tail"], r["a"], r["b"], r["shift"]
        if not tail or len(tail) > 7 or len(a) - len(tail) > 5 or len(b) - len(tail) > 5 or len(d) > 6:
            return 13
    return 16


def _offsets(c: _Checker, root: dict) -> None:
    path = "spec"
    _header(c, root, path, 320)
    c.text(root, "colA", path, 14, 112, 600)
    c.text(root, "colB", path, 14, 112, 600)
    c.text(root, "shiftLabel", path, 14, 160)
    c.text(root, "result", path, 15, 320, 700)
    c.text(root, "detail", path, 13, 320)
    rows = c.array(root.get("rows"), f"{path}.rows", 1, 4)
    ok_rows: list[dict] = []
    for i, row in enumerate(rows or []):
        where = f"{path}.rows[{i}]"
        r = c.obj(row, where)
        if r is None:
            continue
        a = c.text(r, "a", where, 16, 400, mono=True)
        b = c.text(r, "b", where, 16, 400, mono=True)
        d = c.text(r, "shift", where, 16, 400, 600, mono=True)
        tail = c.text(r, "tail", where, 16, 400, mono=True, allow_empty=True)
        c.text(r, "label", where, 14, 400, optional=True)
        if None in (a, b, d, tail):
            continue
        if tail and not (a.endswith(tail) and b.endswith(tail)):
            c.err(f"{where}.tail", "must be a suffix of both a and b")
            continue
        ok_rows.append({"a": a, "b": b, "shift": d, "tail": tail})
    if ok_rows and len(ok_rows) == len(rows or []):
        size = _mono_size(ok_rows)
        cw = size * 0.6
        long_tail = any(len(r["tail"]) > 10 for r in ok_rows)
        for i, r in enumerate(ok_rows):
            half = cw * len(r["shift"]) / 2
            for j, value in enumerate((r["a"], r["b"])):
                tail = r["tail"]
                if tail:
                    x = (250 if j else 52) if long_tail else (264 if j else 56)
                    left, right = x - cw * (len(value) - len(tail)), x + cw * len(tail)
                else:
                    left, right = (284 if j else 76) - cw * len(value) / 2, (284 if j else 76) + cw * len(value) / 2
                inner_ok = left >= 180 + half + 6 if j else right <= 180 - half - 6
                outer_ok = right <= 340 if j else left >= 20
                if not inner_ok or not outer_ok:
                    c.err(f"{path}.rows[{i}]", f"values and shift do not fit their columns at {size}px")
    matched, total = root.get("matched"), root.get("total")
    if matched is not None or total is not None:
        t = c.integer(total, f"{path}.total", 1, 10**9)
        m = c.integer(matched, f"{path}.matched", 0, 10**9)
        if t is not None and m is not None and m > t:
            c.err(f"{path}.matched", "must not exceed total")


def _partition(c: _Checker, value: Any, path: str) -> None:
    p = c.obj(value, path)
    if p is None:
        return
    c.text(p, "label", path, 12.5, 240)
    total = c.integer(p.get("total"), f"{path}.total", 1, 240)
    segments = c.array(p.get("segments"), f"{path}.segments", 1, 3)
    counts: list[int] = []
    legend_end = 0.0
    for i, seg in enumerate(segments or []):
        where = f"{path}.segments[{i}]"
        s = c.obj(seg, where)
        if s is None:
            counts.append(0)
            continue
        label = c.text(s, "label", where, 11.5, 324)
        count = c.integer(s.get("count"), f"{where}.count", 0, 240)
        counts.append(count or 0)
        if s.get("color") not in PARTITION_COLORS:
            c.err(f"{where}.color", f"must be one of {', '.join(PARTITION_COLORS)}")
        if label is not None and count is not None:
            # Mirrors PartitionBar's legend offsets: 24 + 6.2 per character.
            text = f"{label} ({count})"
            legend_end += (13.5 if i == len(segments) - 1 else 24) + len(text) * 6.2
    if legend_end > 324:
        c.err(f"{path}.segments", f"legend too wide ({legend_end:.0f} > 324 units); shorten labels")
    slots = p.get("slots")
    if total is not None:
        if slots is not None:
            if (not isinstance(slots, list) or len(slots) != total
                    or any(isinstance(v, bool) or not isinstance(v, int) or not -1 <= v < len(counts) for v in slots)):
                c.err(f"{path}.slots", f"must be {total} integers in [-1, {len(counts) - 1}]")
            else:
                for i, count in enumerate(counts):
                    if slots.count(i) != count:
                        c.err(f"{path}.slots", f"segment {i} appears {slots.count(i)} times, expected {count}")
        elif sum(counts) > total:
            c.err(f"{path}.segments", "counts exceed total")


def _averages(c: _Checker, root: dict) -> None:
    path = "spec"
    variant = root.get("variant")
    if variant not in AVERAGES_VARIANTS:
        c.err(f"{path}.variant", f"must be one of {', '.join(AVERAGES_VARIANTS)}")
        return
    _header(c, root, path)
    c.text(root, "result", path, 14, 324, 600)
    _partition(c, root.get("partition"), f"{path}.partition")
    if variant == "midpoint":
        inputs = c.array(root.get("inputs"), f"{path}.inputs", 2, 2)
        cells = c.array(root.get("cells"), f"{path}.cells", 3, 3)
        for i, v in enumerate(inputs or []):
            c.text({"v": v}, "v", f"{path}.inputs[{i}]", 15, 84, mono=True)
        cell_texts = []
        for i, v in enumerate(cells or []):
            cell_texts.append(c.text({"v": v}, "v", f"{path}.cells[{i}]", 14, 64))
        c.text(root, "value", path, 15, 108, 600, mono=True)
        c.text(root, "note", path, 13, 324, optional=True)
        formula = root.get("formula")
        if formula not in (None, "geometric"):
            c.err(f"{path}.formula", "must be 'geometric' when present")
        if len(cell_texts) == 3 and cell_texts[2]:
            heading = ("Geometric mean" if formula == "geometric" else "Halfway") + " · " + cell_texts[2]
            if text_width(heading, 14, 600) > 160:
                c.err(f"{path}.cells[2]", "heading too wide; shorten the cell name")
    elif variant == "imputed":
        measured = c.array(root.get("measured"), f"{path}.measured", 2, 8)
        values: list[float] = []
        names: list[str] = []
        for i, m in enumerate(measured or []):
            where = f"{path}.measured[{i}]"
            if (not isinstance(m, dict)):
                c.err(where, "must be an object {cell, value}")
                continue
            name = c.text(m, "cell", where, 14, 80)
            value = c.number(m.get("value"), f"{where}.value", -1e15, 1e15)
            if name:
                names.append(name)
            if value is not None:
                values.append(value)
        if len(values) >= 2 and len(values) == len(measured or []):
            if max(values) - min(values) <= 0:
                c.err(f"{path}.measured", "values must not all be equal")
            digits = root.get("digits", 2)
            if c.integer(digits, f"{path}.digits", 0, 8) is not None:
                mean = f"{sum(values) / len(values):,.{digits}f}"
                if text_width(mean, 15, 600, True) > 130:
                    c.err(f"{path}.measured", "mean too wide to print; reduce digits or scale")
        if names and text_width("Mean of " + ", ".join(names), 14, 600) > 300:
            c.err(f"{path}.measured", "cell list too wide; use fewer or shorter cell names")
        copies = c.array(root.get("copies"), f"{path}.copies", 1, 6)
        copy_texts = [c.text({"v": v}, "v", f"{path}.copies[{i}]", 13, 324) for i, v in enumerate(copies or [])]
        detail = c.text(root, "detail", path, 13, 324, optional=True)
        if detail is None and all(copy_texts) and copy_texts:
            default = (f"{' and '.join(copy_texts)} {'equal' if len(copy_texts) > 1 else 'equals'} "
                       f"the mean of the other {len(values)}")
            if text_width(default, 13) > 324:
                c.err(f"{path}.detail", "default detail too wide; supply a shorter detail")
    else:
        rows = c.array(root.get("rows"), f"{path}.rows", 2, 3)
        for i, r in enumerate(rows or []):
            where = f"{path}.rows[{i}]"
            row = c.obj(r, where)
            if row is None:
                continue
            c.text(row, "label", where, 14, 88)
            value = c.text(row, "value", where, 15, 96, mono=True)
            rule = c.text(row, "rule", where, 14, 230 - (text_width(value, 15, 400, True) if value else 0) - 10, 600)
        c.text(root, "detail", path, 13, 800, optional=True)


def _js_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() and abs(value) < 1e15 else repr(float(value))


def _streams(c: _Checker, root: dict) -> None:
    path = "spec"
    generator = c.text(root, "generator", path, 14, 324, 700)
    source = c.text(root, "source", path, 14, 324)
    if generator and source and text_width(generator, 14, 700) + text_width(source, 14) + 10 > 324:
        c.err(path, "generator and source overlap")
    c.text(root, "column", path, 14, 40, allow_empty=True)
    c.integer(root.get("firstRow"), f"{path}.firstRow", 0, 10**7)
    offset = c.number(root.get("offset"), f"{path}.offset", -1e12, 1e12)
    scale = c.number(root.get("scale"), f"{path}.scale", -1e12, 1e12)
    if scale == 0:
        c.err(f"{path}.scale", "must not be zero")
    decimals = c.integer(root.get("decimals"), f"{path}.decimals", 0, 12)
    draws = _four(c, root.get("draws"), f"{path}.draws")
    published = _four(c, root.get("published"), f"{path}.published")
    cells = root.get("cells")
    if cells is not None:
        arr = c.array(cells, f"{path}.cells", 4, 4)
        for i, v in enumerate(arr or []):
            c.text({"v": v}, "v", f"{path}.cells[{i}]", 14, 80)
    blocks = c.array(root.get("blocks"), f"{path}.blocks", 1, 40)
    total = 0
    for i, b in enumerate(blocks or []):
        where = f"{path}.blocks[{i}]"
        if (not isinstance(b, list) or len(b) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in b)
                or not 0 <= b[0] <= b[1] or b[1] < 1):
            c.err(where, "must be [matched, examined] integers with 0 <= matched <= examined, examined >= 1")
            continue
        total += b[1]
    if total > 200000:
        c.err(f"{path}.blocks", "examined total exceeds 200000")
    c.text(root, "result", path, 14, 324, 700)
    c.text(root, "scope", path, 13, 324)
    if draws and offset is not None and scale is not None and decimals is not None:
        before = (_js_number(offset) + " + " if offset else "") + _js_number(scale) + "×"
        widest = max(len(f"{offset + scale * d:.{decimals}f}") for d in draws)
        fit = round(294 / 0.6 / (len(before) + 8 + 2 + widest) * 2) / 2
        if fit < 9:
            c.err(f"{path}.offset", "recipe line would render below 9px; use fewer decimals or simpler constants")
    del published


def _four(c: _Checker, value: Any, path: str) -> list[float] | None:
    arr = c.array(value, path, 4, 4)
    if arr is None or len(arr) != 4:
        return None
    out = [c.number(v, f"{path}[{i}]", -1e12, 1e12) for i, v in enumerate(arr)]
    return None if any(v is None for v in out) else out  # type: ignore[return-value]


def _paired_crops(c: _Checker, root: dict) -> None:
    c.text(root, "labelA", "spec", 14, 150, 600)
    c.text(root, "labelB", "spec", 14, 150, 600)
    fade = root.get("alignedFade")
    if fade is not None and not isinstance(fade, bool):
        c.err("spec.alignedFade", "must be a boolean when present")


def _series(c: _Checker, root: dict) -> None:
    variant = root.get("variant")
    if variant not in SERIES_VARIANTS:
        c.err("spec.variant", f"must be one of {', '.join(SERIES_VARIANTS)}")
        return
    data = c.obj(root.get("data"), "spec.data")
    if data is None:
        return
    {"curve_check": _curve_check, "recordings": _recordings, "scaled": _scaled, "overlay": _overlay}[variant](c, data)


def _recordings(c: _Checker, d: dict) -> None:
    path = "spec.data"
    c.text(d, "title", path, 15, 324, 650)
    c.text(d, "result", path, 14, 324, 600)
    if d.get("marks") not in (None, "lines", "dots"):
        c.err(f"{path}.marks", "must be 'lines' or 'dots'")
    for i, plot in enumerate(c.array(d.get("plots"), f"{path}.plots", 1, 4) or []):
        where = f"{path}.plots[{i}]"
        p = c.obj(plot, where)
        if p is None:
            continue
        labels = c.array(p.get("labels"), f"{where}.labels", 2, 2)
        for j, label in enumerate(labels or []):
            c.text({"v": label}, "v", f"{where}.labels[{j}]", 13, 120, 600)
        c.points(p.get("points"), f"{where}.points", RECORDINGS_X, RECORDINGS_Y)


def _scaled(c: _Checker, d: dict) -> None:
    path = "spec.data"
    c.text(d, "title", path, 15, 320, 650)
    c.text(d, "a", path, 14, 105, 600)
    c.text(d, "b", path, 14, 157, 600)
    c.text(d, "scaledLabel", path, 14, 157, 600)
    c.text(d, "operation", path, 14, 320, 600)
    c.text(d, "result", path, 14, 320, 600)
    c.text(d, "tolerance", path, 14, 320)
    for i, plot in enumerate(c.array(d.get("plots"), f"{path}.plots", 1, 2) or []):
        where = f"{path}.plots[{i}]"
        p = c.obj(plot, where)
        if p is None:
            continue
        c.text(p, "label", where, 13, 140)
        zero = c.number(p.get("zeroY"), f"{where}.zeroY", -1e5, 1e5)
        scale = c.number(p.get("scale"), f"{where}.scale", 0.01, 100)
        lines = c.array(p.get("lines"), f"{where}.lines", 2, 2)
        parsed = [c.points(line, f"{where}.lines[{j}]", SCALED_X, SCALED_Y) for j, line in enumerate(lines or [])]
        if zero is not None and scale is not None and len(parsed) == 2 and parsed[1]:
            for k, pt in enumerate(parsed[1]):
                if isinstance(pt, list) and len(pt) == 2 and _finite(pt[1]):
                    y = zero + scale * (pt[1] - zero)
                    if not SCALED_Y[0] - 0.5 <= y <= SCALED_Y[1] + 0.5:
                        c.err(f"{where}.lines[1][{k}]", f"scaled y={y:.2f} leaves the plot [{SCALED_Y[0]}, {SCALED_Y[1]}]")
                        break


def _curve_check(c: _Checker, d: dict) -> None:
    path = "spec.data"
    c.text(d, "title", path, 15, 320, 650)
    labels = c.array(d.get("labels"), f"{path}.labels", 2, 2)
    if labels and len(labels) == 2:
        c.text({"v": labels[0]}, "v", f"{path}.labels[0]", 14, 108, 600)
        c.text({"v": labels[1]}, "v", f"{path}.labels[1]", 14, 160, 600)
    c.text(d, "operation", path, 13, 320, 600)
    c.text(d, "example", path, 13, 320, mono=True)
    c.text(d, "result", path, 14, 320, 650)
    c.text(d, "detail", path, 13, 320)
    plots = c.array(d.get("plots"), f"{path}.plots", 1, 2)
    width = CURVE_WIDTH_ONE if plots is not None and len(plots) == 1 else CURVE_WIDTH_TWO
    for i, plot in enumerate(plots or []):
        where = f"{path}.plots[{i}]"
        p = c.obj(plot, where)
        if p is None:
            continue
        c.text(p, "caption", where, 13, width)
        lines = c.array(p.get("lines"), f"{where}.lines", 2, 2)
        parsed = [c.points(line, f"{where}.lines[{j}]", (0, width), CURVE_Y) for j, line in enumerate(lines or [])]
        shift_x = c.number(p.get("shiftX", 0), f"{where}.shiftX", -1000, 1000)
        scale_x = c.number(p.get("scaleX", 1), f"{where}.scaleX", 0.01, 100)
        scale_y = c.number(p.get("scaleY", 1), f"{where}.scaleY", 0.01, 100)
        rise = c.number(p.get("rise", 0), f"{where}.rise", -1000, 1000)
        if (len(parsed) == 2 and parsed[0] and None not in (shift_x, scale_x, scale_y, rise)
                and all(isinstance(pt, list) and len(pt) == 2 and _finite(pt[0]) and _finite(pt[1]) for pt in parsed[0])):
            for k, (x, y) in enumerate(parsed[0]):
                tx, ty = scale_x * x + shift_x, scale_y * y + rise
                if not -0.5 <= tx <= width + 0.5 or not CURVE_Y[0] - 0.5 <= ty <= CURVE_Y[1] + 0.5:
                    c.err(f"{where}.lines[0][{k}]", "transformed point leaves the plot; check shiftX/scaleX/scaleY/rise")
                    break
        if p.get("release") is not None:
            c.points(p.get("release"), f"{where}.release", (0, width), CURVE_Y, minimum=2)


def _volatile_formula(c: _Checker, root: dict) -> None:
    path = "spec"
    _header(c, root, path, 324)
    c.text(root, "cellRange", path, 11, 120, mono=True)
    formula = c.text(root, "formula", path, 8.5, 252, 600, mono=True)
    if formula and not formula.startswith("="):
        c.err(f"{path}.formula", "formula must start with '='")
    if formula and len(formula) > 54:
        c.err(f"{path}.formula", "formula too long for formula bar (max 54 chars)")
    c.text(root, "scopeLabel", path, 12.5, 230)
    c.text(root, "result", path, 14.5, 324, 700)
    c.text(root, "detail", path, 12.5, 324)
    total = c.integer(root.get("total"), f"{path}.total", 1, 10**9)
    affected = c.integer(root.get("affected"), f"{path}.affected", 1, 10**9)
    if total is not None and affected is not None and affected > total:
        c.err(f"{path}.affected", "must not exceed total")
    rows = c.array(root.get("rows"), f"{path}.rows", 2, 3)
    for i, row in enumerate(rows or []):
        where = f"{path}.rows[{i}]"
        r = c.obj(row, where)
        if r is None:
            continue
        c.text(r, "cell", where, 11.5, 96, mono=True)
        saved = c.text(r, "saved", where, 11.5, 104, mono=True)
        recalcs = c.array(r.get("recalcs"), f"{where}.recalcs", 3, 3)
        parsed_recalcs: list[str] = []
        for j, v in enumerate(recalcs or []):
            val = c.text({"v": v}, "v", f"{where}.recalcs[{j}]", 11.5, 104, mono=True)
            if val is not None:
                parsed_recalcs.append(val)
        if saved and len(parsed_recalcs) == 3 and all(v == saved for v in parsed_recalcs):
            c.err(f"{where}.recalcs", "recalcs must differ from saved value")


def _code_proof(c: _Checker, root: dict) -> None:
    path = "spec"
    _header(c, root, path, 324)
    variant = root.get("variant")
    if variant not in CODE_PROOF_VARIANTS:
        c.err(f"{path}.variant", f"must be one of {CODE_PROOF_VARIANTS}")
        return
    phase_w = 212 if variant == "value_shift" else 290
    c.text(root, "beforeLabel", path, 11.5, phase_w, 600)
    c.text(root, "afterLabel", path, 11.5, phase_w, 600)
    c.text(root, "result", path, 14, 324, 700)
    c.text(root, "detail", path, 12, 324)
    if variant == "value_shift":
        max_val = c.number(root.get("maxValue"), f"{path}.maxValue", 1e-9, 1e12)
        rows = c.array(root.get("rows"), f"{path}.rows", 1, 4)
        for i, row in enumerate(rows or []):
            where = f"{path}.rows[{i}]"
            r = c.obj(row, where)
            if r is None:
                continue
            c.text(r, "label", where, 11.5, 88)
            bt = c.text(r, "beforeText", where, 10.5, 48, 700, mono=True)
            at = c.text(r, "afterText", where, 10.5, 48, 700, mono=True)
            if bt and at and text_width(f"{bt}→{at}", 10.5, 700, mono=True) > 96:
                c.err(where, f"combined '{bt}→{at}' too wide for value column")
            if max_val is not None:
                c.number(r.get("before"), f"{where}.before", 0, max_val * 1.01)
                c.number(r.get("after"), f"{where}.after", 0, max_val * 1.01)
        ref = root.get("reference")
        if ref is not None:
            ro = c.obj(ref, f"{path}.reference")
            if ro is not None:
                c.text(ro, "label", f"{path}.reference", 11.5, 88, 600)
                c.text(ro, "text", f"{path}.reference", 10.5, 92, 700, mono=True)
                if max_val is not None:
                    c.number(ro.get("value"), f"{path}.reference.value", 0, max_val * 1.01)
        win = root.get("window")
        if win is not None:
            wo = c.obj(win, f"{path}.window")
            if wo is not None:
                c.text(wo, "label", f"{path}.window", 10.5, 220, 600)
                items = c.array(wo.get("items"), f"{path}.window.items", 2, 6)
                for j, it in enumerate(items or []):
                    c.text({"v": it}, "v", f"{path}.window.items[{j}]", 10.5, 48, 700, mono=True)
                if items is not None:
                    c.integer(wo.get("kept"), f"{path}.window.kept", 0, len(items))
    elif variant == "split_leak":
        c.text(root, "trainCode", path, 9.5, 24, 700, mono=True)
        c.text(root, "testCode", path, 9.5, 24, 700, mono=True)
        groups = c.array(root.get("groups"), f"{path}.groups", 3, 4)
        for i, grp in enumerate(groups or []):
            where = f"{path}.groups[{i}]"
            g = c.obj(grp, where)
            if g is None:
                continue
            c.text(g, "label", where, 11.5, 66, 600)
            if g.get("claimed") not in ("train", "test"):
                c.err(f"{where}.claimed", "must be 'train' or 'test'")
            actual = c.array(g.get("actual"), f"{where}.actual", 6, 10)
            for j, v in enumerate(actual or []):
                if v not in (0, 1) or isinstance(v, bool):
                    c.err(f"{where}.actual[{j}]", "must be 0 or 1")


def _bound_check(c: _Checker, root: dict) -> None:
    path = "spec"
    _header(c, root, path, 324)
    variant = root.get("variant")
    if variant not in BOUND_CHECK_VARIANTS:
        c.err(f"{path}.variant", f"must be one of {BOUND_CHECK_VARIANTS}")
        return
    max_val = c.number(root.get("maxValue"), f"{path}.maxValue", 1e-9, 1e12)
    c.text(root, "result", path, 14, 324, 700)
    c.text(root, "detail", path, 12, 324)
    if variant == "limit":
        c.text(root, "boundLabel", path, 11.5, 240, 600)
        c.text(root, "actualLabel", path, 11.5, 240, 600)
        rows = c.array(root.get("rows"), f"{path}.rows", 1, 4)
        for i, row in enumerate(rows or []):
            where = f"{path}.rows[{i}]"
            r = c.obj(row, where)
            if r is None:
                continue
            c.text(r, "label", where, 12, 92, 600)
            c.text(r, "boundText", where, 9.5, 78, mono=True)
            c.text(r, "actualText", where, 11.5, 82, 700, mono=True)
            if r.get("direction") not in ("exceeds", "below"):
                c.err(f"{where}.direction", "must be 'exceeds' or 'below'")
            if max_val is not None:
                c.number(r.get("bound"), f"{where}.bound", 0, max_val * 1.01)
                c.number(r.get("actual"), f"{where}.actual", 0, max_val * 1.01)
    elif variant == "paired_bars":
        c.text(root, "seriesA", path, 11, 92, 600)
        c.text(root, "seriesB", path, 11, 92, 600)
        c.text(root, "note", path, 10, 124, optional=True)
        rows = c.array(root.get("rows"), f"{path}.rows", 2, 4)
        for i, row in enumerate(rows or []):
            where = f"{path}.rows[{i}]"
            r = c.obj(row, where)
            if r is None:
                continue
            c.text(r, "label", where, 12, 84, 600)
            c.text(r, "aText", where, 11, 66, 700, mono=True)
            c.text(r, "bText", where, 11, 66, 600, mono=True)
            if max_val is not None:
                c.number(r.get("a"), f"{where}.a", 0, max_val * 1.01)
                c.number(r.get("b"), f"{where}.b", 0, max_val * 1.01)


def _reagent_target(c: _Checker, root: dict) -> None:
    path = "spec"
    _header(c, root, path, 324)
    reagent = c.text(root, "reagent", path, 11.5, 240, 600)
    span = c.text(root, "span", path, 10.5, 110, mono=True, optional=True)
    if reagent and span and text_width(reagent, 11.5, 600) + text_width(span, 10.5, 400, True) + 12 > 308:
        c.err(path, "reagent and span overlap")
    c.text(root, "claimedGene", path, 15, 218, 700)
    c.text(root, "claimedNote", path, 10, 160, 700)
    c.text(root, "claimedMatch", path, 12, 74, 700, mono=True)
    c.text(root, "actualGene", path, 15, 218, 700)
    c.text(root, "actualNote", path, 10, 165, 700)
    c.text(root, "actualMatch", path, 12, 74, 700, mono=True)
    c.text(root, "result", path, 14, 324, 700)
    c.text(root, "detail", path, 12, 324)


def _table_check(c: _Checker, root: dict) -> None:
    path = "spec"
    _header(c, root, path, 324)
    variant = root.get("variant")
    if variant not in TABLE_CHECK_VARIANTS:
        c.err(f"{path}.variant", f"must be one of {TABLE_CHECK_VARIANTS}")
        return
    c.text(root, "result", path, 14, 324, 700)
    c.text(root, "detail", path, 12, 324)
    if variant == "swap":
        c.text(root, "leftCol", path, 12, 116, 600)
        c.text(root, "rightCol", path, 12, 116, 600)
        c.text(root, "labelA", path, 13, 56, 700)
        c.text(root, "labelB", path, 13, 56, 700)
        for key in ("leftA", "rightA", "leftB", "rightB"):
            c.text(root, key, path, 13, 76, 700, mono=True)
    elif variant == "breakdown":
        headers = c.array(root.get("headers"), f"{path}.headers", 3, 3)
        if headers and len(headers) == 3:
            c.text({"v": headers[0]}, "v", f"{path}.headers[0]", 11, 124, 600)
            c.text({"v": headers[1]}, "v", f"{path}.headers[1]", 11, 96, 600)
            c.text({"v": headers[2]}, "v", f"{path}.headers[2]", 11, 108, 600)
        rows = c.array(root.get("rows"), f"{path}.rows", 2, 3)
        for i, row in enumerate(rows or []):
            where = f"{path}.rows[{i}]"
            r = c.obj(row, where)
            if r is None:
                continue
            c.text(r, "c1", where, 12.5, 132, 600)
            c.text(r, "c2", where, 12, 92, mono=True)
            c.text(r, "c3", where, 12.5, 108, 700, mono=True)
            if r.get("tone") not in (None, "crimson", "teal", "muted"):
                c.err(f"{where}.tone", "must be 'crimson', 'teal', or 'muted'")
        scope = root.get("scope")
        if scope is not None:
            sc = c.obj(scope, f"{path}.scope")
            if sc is not None:
                lbl = c.text(sc, "label", f"{path}.scope", 12, 220)
                txt = c.text(sc, "text", f"{path}.scope", 12, 150, 700, mono=True)
                if lbl and txt and text_width(lbl, 12) + text_width(txt, 12, 700, True) + 8 > 324:
                    c.err(f"{path}.scope", "scope label and text overlap")
                tot = c.integer(sc.get("total"), f"{path}.scope.total", 1, 10**9)
                aff = c.integer(sc.get("affected"), f"{path}.scope.affected", 0, 10**9)
                if tot is not None and aff is not None and aff > tot:
                    c.err(f"{path}.scope.affected", "must not exceed total")
                if sc.get("tone") not in (None, "crimson", "teal"):
                    c.err(f"{path}.scope.tone", "must be 'crimson' or 'teal'")


def _overlay(c: _Checker, d: dict) -> None:
    path = "spec.data"
    c.text(d, "title", path, 15, 320, 650)
    c.text(d, "a", path, 14, 130, 600)
    c.text(d, "left", path, 13, 150)
    c.text(d, "right", path, 13, 150)
    c.text(d, "result", path, 14, 320, 600)
    shift = c.number(d.get("shift", 0), f"{path}.shift", 0, 1e12)
    span = c.number(d.get("span", 1), f"{path}.span", 1e-12, 1e12)
    b = c.text(d, "b", path, 14, 130, 600)
    if shift:
        label = c.text(d, "shiftLabel", path, 14, 130, 600)
        if b and label and text_width(f"{b} + {label}", 14, 600) > 133:
            c.err(f"{path}.shiftLabel", "'b + shiftLabel' too wide for the legend")
        if b and label and text_width(f"{b} + {label} · compare each reading", 14, 600) > 320:
            c.err(f"{path}.shiftLabel", "prompt line '<b> + <shiftLabel> · compare each reading' too wide")
        if span is None:
            c.err(f"{path}.span", "required when shift is non-zero")
    c.points(d.get("points"), f"{path}.points", OVERLAY_X, OVERLAY_Y)


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------

def _num_list(values: Iterable[Any], name: str, minimum: int = 2) -> list[float]:
    out = list(values)
    if len(out) < minimum:
        raise ValueError(f"{name}: need at least {minimum} values, got {len(out)}")
    if not all(_finite(v) for v in out):
        raise ValueError(f"{name}: all values must be finite numbers")
    return [float(v) for v in out]


def _scale(value: float, lo: float, hi: float, out_lo: float, out_hi: float) -> float:
    if hi == lo:
        return (out_lo + out_hi) / 2
    return out_lo + (out_hi - out_lo) * (value - lo) / (hi - lo)


def _rdp(points: list[list[float]], tol: float) -> list[list[float]]:
    """Ramer-Douglas-Peucker, iterative so long series never hit recursion limits."""
    if len(points) <= 2:
        return points
    keep = [False] * len(points)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        lo, hi = stack.pop()
        (x1, y1), (x2, y2) = points[lo], points[hi]
        dx, dy = x2 - x1, y2 - y1
        norm = math.hypot(dx, dy)
        best, index = -1.0, -1
        for i in range(lo + 1, hi):
            x, y = points[i]
            d = abs(dy * (x - x1) - dx * (y - y1)) / norm if norm else math.hypot(x - x1, y - y1)
            if d > best:
                best, index = d, i
        if best > tol:
            keep[index] = True
            stack += [(lo, index), (index, hi)]
    return [p for p, k in zip(points, keep) if k]


def _simplify(points: list[list[float]], max_points: int, weights: tuple[float, float] = (1.0, 1.0)) -> list[list[float]]:
    """Simplify only when over ``max_points``. ``weights`` converts to SVG-like units."""
    if len(points) <= max_points:
        return points
    scaled = [[x * weights[0], y * weights[1]] for x, y in points]
    tol = 0.02
    while True:
        kept = _rdp(scaled, tol)
        if len(kept) <= max_points:
            break
        tol *= 1.6
    keep_set = {(round(x, 9), round(y, 9)) for x, y in kept}
    return [p for p, s in zip(points, scaled) if (round(s[0], 9), round(s[1], 9)) in keep_set]


def _round_points(points: list[list[float]], x_digits: int = 2, y_digits: int = 2) -> list[list[float]]:
    return [[round(x, x_digits) + 0.0, round(y, y_digits) + 0.0] for x, y in points]


def _xs(x: Sequence[float] | None, n: int, name: str) -> list[float]:
    if x is None:
        return [float(i) for i in range(n)]
    xs = _num_list(x, name)
    if len(xs) != n:
        raise ValueError(f"{name}: expected {n} values, got {len(xs)}")
    return xs


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------

def _finish(spec: dict) -> dict:
    return assert_valid_explainer_spec(spec)


def _signed(delta: Decimal) -> str:
    text = f"{abs(delta):f}"
    if delta == 0:
        return "0"
    return ("+" if delta > 0 else "−") + (text.rstrip("0").rstrip(".") if "." in text else text)


def _auto_tail(a: str, b: str) -> str:
    """Longest shared decimal ending, keeping the point when every fractional digit is shared."""
    if "." not in a or "." not in b:
        return ""
    fa, fb = a.rsplit(".", 1)[1], b.rsplit(".", 1)[1]
    n = 0
    while n < min(len(fa), len(fb)) and fa[-1 - n] == fb[-1 - n]:
        n += 1
    if not n:
        return ""
    return ("." if n == len(fa) == len(fb) else "") + fa[len(fa) - n:]


def build_offsets_spec(title: str, source: str, col_a: str, col_b: str, shift_label: str,
                       rows: Sequence[dict | Sequence[str]], result: str, detail: str,
                       matched: int | None = None, total: int | None = None) -> dict:
    """Rows may be dicts ``{a, b, shift?, tail?, label?}`` or ``(a, b)`` strings.

    ``shift`` is computed as b − a and ``tail`` as the shared decimal ending when omitted.
    """
    out_rows = []
    for row in rows:
        r = dict(row) if isinstance(row, dict) else {"a": row[0], "b": row[1]}
        if "shift" not in r:
            try:
                r["shift"] = _signed(Decimal(r["b"]) - Decimal(r["a"]))
            except (InvalidOperation, KeyError) as exc:
                raise ValueError(f"cannot compute shift for row {row!r}") from exc
        if "tail" not in r:
            r["tail"] = _auto_tail(r["a"], r["b"])
        out_rows.append({k: r[k] for k in ("label", "a", "b", "shift", "tail") if k in r})
    spec: dict[str, Any] = {
        "kind": "offsets", "title": title, "source": source, "colA": col_a, "colB": col_b,
        "shiftLabel": shift_label, "rows": out_rows, "result": result, "detail": detail,
    }
    if matched is not None or total is not None:
        spec["matched"], spec["total"] = matched, total
    return _finish(spec)


def build_partition(label: str, total: int, segments: Sequence[tuple[str, int] | tuple[str, int, str]],
                    slots: Sequence[int] | None = None) -> dict:
    out = []
    for i, seg in enumerate(segments):
        color = seg[2] if len(seg) > 2 else PARTITION_COLORS[i % 3]
        out.append({"label": seg[0], "count": seg[1], "color": color})
    partition: dict[str, Any] = {"label": label, "total": total, "segments": out}
    if slots is not None:
        partition["slots"] = list(slots)
    return partition


def build_averages_spec(variant: str, title: str, source: str, result: str, partition: dict, *,
                        inputs: Sequence[str] | None = None, cells: Sequence[str] | None = None,
                        value: str | None = None, formula: str | None = None, note: str | None = None,
                        measured: Sequence[tuple[str, float]] | None = None,
                        copies: Sequence[str] | None = None, digits: int | None = None,
                        detail: str | None = None, rows: Sequence[dict | Sequence[str]] | None = None) -> dict:
    """``variant`` is ``midpoint`` (inputs, cells, value), ``imputed`` (measured, copies)
    or ``derived`` (rows of label, rule, value). ``partition`` comes from ``build_partition``."""
    spec: dict[str, Any] = {"kind": "averages", "variant": variant, "title": title, "source": source,
                            "partition": partition, "result": result}
    if variant == "midpoint":
        spec.update(inputs=list(inputs or []), cells=list(cells or []), value=value)
        if formula:
            spec["formula"] = formula
        if note:
            spec["note"] = note
    elif variant == "imputed":
        spec.update(measured=[{"cell": cell, "value": v} for cell, v in (measured or [])],
                    copies=list(copies or []))
        if digits is not None:
            spec["digits"] = digits
        if detail:
            spec["detail"] = detail
    elif variant == "derived":
        spec["rows"] = [r if isinstance(r, dict) else {"label": r[0], "rule": r[1], "value": r[2]}
                        for r in rows or []]
        if detail:
            spec["detail"] = detail
    else:
        raise ValueError(f"variant must be one of {', '.join(AVERAGES_VARIANTS)}")
    return _finish(spec)


def build_streams_spec(generator: str, source: str, column: str, first_row: int, offset: float,
                       scale: float, decimals: int, draws: Sequence[float], published: Sequence[float],
                       blocks: Sequence[tuple[int, int]], result: str, scope: str,
                       cells: Sequence[str] | None = None) -> dict:
    """``draws``/``published`` are the first four values; ``blocks`` are (matched, examined) runs.

    Each draw is rendered as ``offset + scale * draw`` rounded to ``decimals``.
    """
    spec: dict[str, Any] = {
        "kind": "streams", "generator": generator, "source": source, "column": column,
        "firstRow": first_row, "offset": offset, "scale": scale, "decimals": decimals,
        "draws": list(draws), "published": list(published), "blocks": [list(b) for b in blocks],
        "result": result, "scope": scope,
    }
    if cells:
        spec["cells"] = list(cells)
    return _finish(spec)


def build_volatile_formula_spec(
    title: str,
    source: str,
    cell_range: str,
    formula: str,
    rows: Sequence[dict | Sequence[Any]],
    affected: int,
    total: int,
    scope_label: str,
    result: str,
    detail: str,
) -> dict:
    """Live Excel RAND()/RANDBETWEEN() explainer showing formula bar + animated recalculations.

    Each row is ``{cell, saved, recalcs: [r1, r2, r3]}`` or ``(cell, saved, [r1, r2, r3])``.
    """
    out_rows = []
    for row in rows:
        if isinstance(row, dict):
            out_rows.append({
                "cell": str(row["cell"]),
                "saved": str(row["saved"]),
                "recalcs": [str(x) for x in row["recalcs"]],
            })
        else:
            out_rows.append({
                "cell": str(row[0]),
                "saved": str(row[1]),
                "recalcs": [str(x) for x in row[2]],
            })
    return _finish({
        "kind": "volatile_formula",
        "title": title,
        "source": source,
        "cellRange": cell_range,
        "formula": formula,
        "rows": out_rows,
        "affected": int(affected),
        "total": int(total),
        "scopeLabel": scope_label,
        "result": result,
        "detail": detail,
    })


def build_code_value_shift_spec(
    title: str,
    source: str,
    before_label: str,
    after_label: str,
    max_value: float,
    rows: Sequence[dict[str, Any]],
    result: str,
    detail: str,
    *,
    reference: dict[str, Any] | None = None,
    window: dict[str, Any] | None = None,
) -> dict:
    """Animated plain-English metric shift explainer for code bugs (no raw code in animation)."""
    out_rows = [
        {
            "label": str(r["label"]),
            "before": float(r["before"]),
            "after": float(r["after"]),
            "beforeText": str(r["beforeText"]),
            "afterText": str(r["afterText"]),
        }
        for r in rows
    ]
    spec: dict[str, Any] = {
        "kind": "code_proof",
        "variant": "value_shift",
        "title": title,
        "source": source,
        "beforeLabel": before_label,
        "afterLabel": after_label,
        "maxValue": float(max_value),
        "rows": out_rows,
        "result": result,
        "detail": detail,
    }
    if reference is not None:
        spec["reference"] = {
            "label": str(reference["label"]),
            "value": float(reference["value"]),
            "text": str(reference["text"]),
        }
    if window is not None:
        spec["window"] = {
            "label": str(window["label"]),
            "items": [str(x) for x in window["items"]],
            "kept": int(window["kept"]),
        }
    return _finish(spec)


def build_code_split_leak_spec(
    title: str,
    source: str,
    before_label: str,
    after_label: str,
    groups: Sequence[dict[str, Any]],
    result: str,
    detail: str,
    *,
    train_code: str = "TR",
    test_code: str = "TE",
) -> dict:
    """Animated group-split leakage explainer (claimed disjoint groups -> mixed leaked rows)."""
    out_groups = [
        {
            "label": str(g["label"]),
            "claimed": str(g["claimed"]),
            "actual": [int(v) for v in g["actual"]],
        }
        for g in groups
    ]
    return _finish({
        "kind": "code_proof",
        "variant": "split_leak",
        "title": title,
        "source": source,
        "beforeLabel": before_label,
        "afterLabel": after_label,
        "trainCode": train_code,
        "testCode": test_code,
        "groups": out_groups,
        "result": result,
        "detail": detail,
    })


def build_bound_limit_spec(
    title: str,
    source: str,
    bound_label: str,
    actual_label: str,
    max_value: float,
    rows: Sequence[dict[str, Any]],
    result: str,
    detail: str,
) -> dict:
    """Claimed value vs mathematical/physical/cohort ceiling or floor (bound_check/limit).

    Each row is ``{label, bound, actual, boundText, actualText, direction}`` where
    ``direction`` is ``"exceeds"`` (actual bursts past ceiling) or ``"below"`` (actual falls below floor).
    """
    out_rows = [
        {
            "label": str(r["label"]),
            "bound": float(r["bound"]),
            "actual": float(r["actual"]),
            "boundText": str(r["boundText"]),
            "actualText": str(r["actualText"]),
            "direction": str(r["direction"]),
        }
        for r in rows
    ]
    return _finish({
        "kind": "bound_check",
        "variant": "limit",
        "title": title,
        "source": source,
        "boundLabel": bound_label,
        "actualLabel": actual_label,
        "maxValue": float(max_value),
        "rows": out_rows,
        "result": result,
        "detail": detail,
    })


def build_paired_bars_spec(
    title: str,
    source: str,
    series_a: str,
    series_b: str,
    max_value: float,
    rows: Sequence[dict[str, Any]],
    result: str,
    detail: str,
    *,
    note: str | None = None,
) -> dict:
    """Two-group direct bar comparison (bound_check/paired_bars) for reversed advantages or unequal inputs.

    ``series_a`` is crimson (contradicting/advantaged group), ``series_b`` is teal (baseline/control).
    Each row is ``{label, a, b, aText, bText}``.
    """
    spec: dict[str, Any] = {
        "kind": "bound_check",
        "variant": "paired_bars",
        "title": title,
        "source": source,
        "seriesA": series_a,
        "seriesB": series_b,
        "maxValue": float(max_value),
        "rows": [
            {
                "label": str(r["label"]),
                "a": float(r["a"]),
                "b": float(r["b"]),
                "aText": str(r["aText"]),
                "bText": str(r["bText"]),
            }
            for r in rows
        ],
        "result": result,
        "detail": detail,
    }
    if note:
        spec["note"] = note
    return _finish(spec)


def build_reagent_target_spec(
    title: str,
    source: str,
    reagent: str,
    claimed_gene: str,
    claimed_note: str,
    claimed_match: str,
    actual_gene: str,
    actual_note: str,
    actual_match: str,
    result: str,
    detail: str,
    *,
    span: str | None = None,
) -> dict:
    """Wrong-target primer, siRNA, shRNA, or probe explainer (reagent_target)."""
    spec: dict[str, Any] = {
        "kind": "reagent_target",
        "title": title,
        "source": source,
        "reagent": reagent,
        "claimedGene": claimed_gene,
        "claimedNote": claimed_note,
        "claimedMatch": claimed_match,
        "actualGene": actual_gene,
        "actualNote": actual_note,
        "actualMatch": actual_match,
        "result": result,
        "detail": detail,
    }
    if span:
        spec["span"] = span
    return _finish(spec)


def build_table_swap_spec(
    title: str,
    source: str,
    left_col: str,
    right_col: str,
    label_a: str,
    left_a: str,
    right_a: str,
    label_b: str,
    left_b: str,
    right_b: str,
    result: str,
    detail: str,
) -> dict:
    """Swapped two-item comparison between figure and source table (table_check/swap)."""
    return _finish({
        "kind": "table_check",
        "variant": "swap",
        "title": title,
        "source": source,
        "leftCol": left_col,
        "rightCol": right_col,
        "labelA": label_a,
        "leftA": left_a,
        "rightA": right_a,
        "labelB": label_b,
        "leftB": left_b,
        "rightB": right_b,
        "result": result,
        "detail": detail,
    })


def build_table_breakdown_spec(
    title: str,
    source: str,
    headers: Sequence[str],
    rows: Sequence[dict[str, Any] | Sequence[str]],
    result: str,
    detail: str,
    *,
    scope: dict[str, Any] | None = None,
) -> dict:
    """Labeled 3-column discrepancy table with optional proportional scope bar (table_check/breakdown).

    Each row is ``{c1, c2, c3, tone?}`` or ``(c1, c2, c3[, tone])`` with tone in ``crimson|teal|muted``.
    ``scope`` is ``{label, affected, total, text, tone?}``.
    """
    out_rows = []
    for r in rows:
        if isinstance(r, dict):
            item: dict[str, Any] = {"c1": str(r["c1"]), "c2": str(r["c2"]), "c3": str(r["c3"])}
            if r.get("tone"):
                item["tone"] = str(r["tone"])
        else:
            item = {"c1": str(r[0]), "c2": str(r[1]), "c3": str(r[2])}
            if len(r) > 3 and r[3]:
                item["tone"] = str(r[3])
        out_rows.append(item)
    spec: dict[str, Any] = {
        "kind": "table_check",
        "variant": "breakdown",
        "title": title,
        "source": source,
        "headers": [str(h) for h in headers],
        "rows": out_rows,
        "result": result,
        "detail": detail,
    }
    if scope is not None:
        sc: dict[str, Any] = {
            "label": str(scope["label"]),
            "affected": int(scope["affected"]),
            "total": int(scope["total"]),
            "text": str(scope["text"]),
        }
        if scope.get("tone"):
            sc["tone"] = str(scope["tone"])
        spec["scope"] = sc
    return _finish(spec)


def build_paired_crops_spec(label_a: str, label_b: str, aligned_fade: bool = False) -> dict:
    """Panels come from ``reader_brief.image_compare``; this only names the two crops."""
    spec: dict[str, Any] = {"kind": "paired_crops", "labelA": label_a, "labelB": label_b}
    if aligned_fade:
        spec["alignedFade"] = True
    return _finish(spec)


def build_series_recordings_spec(title: str, result: str, labels: Sequence[Sequence[str]],
                                 rows: Sequence[Sequence[float]], marks: str = "lines",
                                 max_points: int = 200) -> dict:
    """Each row is one matched pair; both labelled recordings share that row's values.

    Values are normalised to [0, 1] (top = high) and spread over x in [0, 130].
    """
    if len(labels) != len(rows):
        raise ValueError("labels and rows must have the same length")
    plots = []
    for i, (pair, row) in enumerate(zip(labels, rows)):
        values = _num_list(row, f"rows[{i}]")
        lo, hi = min(values), max(values)
        n = len(values)
        points = [[RECORDINGS_X[1] * k / (n - 1), 1 - _scale(v, lo, hi, 0, 1) if hi != lo else 0.5]
                  for k, v in enumerate(values)]
        points = _simplify(points, max_points, (1.0, 100.0))
        plots.append({"labels": list(pair), "points": _round_points(points, 2, 3)})
    return _finish({"kind": "series", "variant": "recordings",
                    "data": {"title": title, "result": result, "marks": marks, "plots": plots}})


def build_series_scaled_spec(title: str, a: str, b: str, scaled_label: str, operation: str, result: str,
                             tolerance: str, plots: Sequence[dict], max_points: int = 200) -> dict:
    """Each plot is ``{label, a: [...], b: [...], scale, x?: [...]}``.

    ``b * scale`` should land on ``a``. Values map into x in [0, 148], y in [3, 84];
    ``b`` is drawn unscaled and animated about the zero line by ``scale``.
    """
    out = []
    for i, plot in enumerate(plots):
        av, bv = _num_list(plot["a"], f"plots[{i}].a"), _num_list(plot["b"], f"plots[{i}].b")
        factor = float(plot["scale"])
        if not _finite(factor) or factor <= 0:
            raise ValueError(f"plots[{i}].scale must be a positive finite number")
        sv = [v * factor for v in bv]
        lo, hi = min(av + bv + sv), max(av + bv + sv)
        if hi == lo:
            raise ValueError(f"plots[{i}]: values are constant")
        if len(av) == len(bv):
            span = hi - lo
            worst = max(abs(x - y) for x, y in zip(av, sv))
            if worst > 0.005 * span and not plot.get("allow_mismatch"):
                raise ValueError(f"plots[{i}]: b * scale differs from a by {worst:.6g} "
                                 f"(> 0.5% of range); fix scale or pass allow_mismatch")
        lines = []
        for values in (av, bv):
            shared = plot.get("x")
            xs = _xs(shared if shared is not None and len(shared) == len(values) else None, len(values), "x")
            xlo, xhi = min(xs), max(xs)
            pts = [[_scale(x, xlo, xhi, *SCALED_X), SCALED_Y[1] - _scale(v, lo, hi, 0, SCALED_Y[1] - SCALED_Y[0]) + 0.0]
                   for x, v in zip(xs, values)]
            lines.append(_round_points(_simplify(pts, max_points), 2, 2))
        zero_y = SCALED_Y[1] - _scale(0.0, lo, hi, 0, SCALED_Y[1] - SCALED_Y[0])
        out.append({"label": plot["label"], "zeroY": round(zero_y, 3), "scale": factor, "lines": lines})
    return _finish({"kind": "series", "variant": "scaled", "data": {
        "title": title, "a": a, "b": b, "scaledLabel": scaled_label, "operation": operation,
        "result": result, "tolerance": tolerance, "plots": out}})


def build_series_overlay_spec(title: str, a: str, b: str, left: str, right: str, result: str,
                              values: Sequence[float], times: Sequence[float] | None = None,
                              shift: float = 0, unit: str | None = None, max_points: int = 300) -> dict:
    """Two traces share one normalised polyline (x in [20, 340], y in [0, 100], top = high).

    With ``shift``, the second trace is the first raised by that amount (labelled with ``unit``).
    """
    vs = _num_list(values, "values")
    high, low = max(vs), min(vs)
    span = high - low
    if span <= 0:
        raise ValueError("values are constant")
    ts = _xs(times, len(vs), "times")
    if times is not None and ts[-1] == ts[0]:
        raise ValueError("times must span a non-zero interval")
    points = [[20 + 320 * (t - ts[0]) / (ts[-1] - ts[0]) if times is not None else 20 + 320 * i / (len(vs) - 1),
               100 * (high - v) / span] for i, (t, v) in enumerate(zip(ts, vs))]
    points = _round_points(_simplify(points, max_points), 2, 2)
    data: dict[str, Any] = {"title": title, "a": a, "b": b, "left": left, "right": right,
                            "result": result, "points": points}
    if shift:
        data.update(shift=shift, shiftLabel=f"{_js_number(shift)} {unit}" if unit else _js_number(shift), span=span)
    return _finish({"kind": "series", "variant": "overlay", "data": data})


def build_series_curve_check_spec(title: str, labels: Sequence[str], operation: str, example: str,
                                  result: str, detail: str, plots: Sequence[dict],
                                  max_points: int = 200, tol_fraction: float = 0.005) -> dict:
    """Each plot is ``{caption, a_y, b_y, a_x?, b_x?, scale_y?, offset_y?, scale_x?, shift_x?, release?}``.

    The first source (``a``) is drawn orange and animates onto the second (``b``, teal)
    through the audited relation ``b = scale * a + offset``. Both curves are normalised
    together into x in [0, W], y in [4, 78], so the relation is exact in plot space.
    ``release`` is an optional ``(start, stop)`` index range of ``b`` to highlight.
    With equal lengths the relation is verified against the raw numbers.
    """
    width = CURVE_WIDTH_ONE if len(plots) == 1 else CURVE_WIDTH_TWO
    out = []
    for i, plot in enumerate(plots):
        ay, by = _num_list(plot["a_y"], f"plots[{i}].a_y"), _num_list(plot["b_y"], f"plots[{i}].b_y")
        ax, bx = _xs(plot.get("a_x"), len(ay), "a_x"), _xs(plot.get("b_x"), len(by), "b_x")
        sy, oy = float(plot.get("scale_y", 1)), float(plot.get("offset_y", 0))
        sx, ox = float(plot.get("shift_x", 0)), 0.0
        scx = float(plot.get("scale_x", 1))
        if not all(_finite(v) for v in (sy, oy, sx, scx)) or sy <= 0 or scx <= 0:
            raise ValueError(f"plots[{i}]: scale factors must be positive and finite")
        if len(ay) == len(by):
            yr = (max(by + ay) - min(by + ay)) or 1.0
            worst = max(abs(b - (sy * a + oy)) for a, b in zip(ay, by))
            if worst > tol_fraction * yr:
                raise ValueError(f"plots[{i}]: b differs from {sy}*a+{oy} by {worst:.6g} "
                                 f"(> {tol_fraction:.1%} of range)")
        if len(ax) == len(bx):
            xr = (max(bx + ax) - min(bx + ax)) or 1.0
            worst = max(abs(b - (scx * a + sx)) for a, b in zip(ax, bx))
            if worst > tol_fraction * xr:
                raise ValueError(f"plots[{i}]: x relation b = {scx}*a+{sx} off by {worst:.6g}")
        # Shared normalisation over both curves in each axis.
        ylo, yhi = min(ay + by), max(ay + by)
        xlo, xhi = min(ax + bx), max(ax + bx)
        ky = (CURVE_Y[1] - CURVE_Y[0]) / ((yhi - ylo) or 1.0)
        kx = width / ((xhi - xlo) or 1.0)
        ny = lambda v: CURVE_Y[0] + ky * (v - ylo)  # noqa: E731
        nx = lambda v: kx * (v - xlo)  # noqa: E731
        a_pts = _simplify([[nx(x), ny(y)] for x, y in zip(ax, ay)], max_points)
        b_pts = _simplify([[nx(x), ny(y)] for x, y in zip(bx, by)], max_points)
        entry: dict[str, Any] = {
            "caption": plot["caption"],
            "lines": [_round_points(a_pts), _round_points(b_pts)],
        }
        # b_plot = sy * a_plot + rise;  rise = CURVE_Y0*(1-sy) + ky*(sy*ylo + oy - ylo)
        rise = CURVE_Y[0] * (1 - sy) + ky * (sy * ylo + oy - ylo)
        # b_x_plot = scx * a_x_plot + shiftX; shiftX = kx*(scx*xlo + sx - xlo)
        shift_x = kx * (scx * xlo + sx - xlo)
        if abs(sy - 1) > 1e-9:
            entry["scaleY"] = round(sy, 6)
        if abs(rise) > 1e-9:
            entry["rise"] = round(rise, 4)
        if abs(scx - 1) > 1e-9:
            entry["scaleX"] = round(scx, 6)
        if abs(shift_x) > 1e-9:
            entry["shiftX"] = round(shift_x, 4)
        if plot.get("release"):
            start, stop = plot["release"]
            seg = [[nx(x), ny(y)] for x, y in zip(bx[start:stop], by[start:stop])]
            if len(seg) < 2:
                raise ValueError(f"plots[{i}].release must cover at least two points")
            entry["release"] = _round_points(_simplify(seg, max_points))
        out.append(entry)
    return _finish({"kind": "series", "variant": "curve_check", "data": {
        "title": title, "labels": list(labels), "operation": operation, "example": example,
        "result": result, "detail": detail, "plots": out}})


# --------------------------------------------------------------------------
# Sample specs: documentation, and shared fixtures for the Python and web tests.
# --------------------------------------------------------------------------

def sample_specs() -> dict[str, dict]:
    """One valid spec per kind and variant, built from small raw arrays."""
    wave = [math.sin(i / 6) * 10 + 20 for i in range(60)]
    steps = [100 + i * 3 + (i % 5) for i in range(60)]
    partition = build_partition("All 8 replicate rows", 8, [("Midpoint", 6), ("Mid − 1.0", 1)],
                                slots=[0, 1, 0, 0, -1, 0, 0, 0])
    return {
        "offsets": build_offsets_spec(
            "Gapdh qPCR · cycles", "Suppl. Fig. 4d", "Experiment 1", "Experiment 3", "cycles",
            [("17.761623", "18.761623"), ("17.610294", "18.610294"), ("17.708874", "18.708874")],
            "9 of 9 pairs differ by exactly 1 cycle", "All 9 shifts round to +1 at 6 decimals", 9, 9),
        "averages_midpoint": build_averages_spec(
            "midpoint", "Acetone FE · Cu/C-6", "Supp. Fig. 19 · −1.0 V", "7 of 8 rows are averages", partition,
            inputs=["5.83137", "9.78377"], cells=["AA11", "AB11", "AC11"], value="7.80757",
            note="Trial 3 = mean of trials 1 and 2"),
        "averages_imputed": build_averages_spec(
            "imputed", "Wheat −N−N · nirK", "Fig. 3a · row 5", "55 cells in 31 of 54 rows",
            build_partition("All 54 rows of Fig. 3a–c", 54, [("Mean of others", 31)]),
            measured=[("C5", 8181989.34), ("E5", 12810593.01), ("G5", 8421700.23), ("H5", 7046443.51)],
            copies=["D5", "F5"], digits=2),
        "averages_derived": build_averages_spec(
            "derived", "Site 179–180 · column C", "Supp. Fig. 16F", "64 of 96 cells derived",
            build_partition("All 96 replicate cells", 96, [("Scaled Rep 2", 32), ("Formula Rep 3", 32)],
                            slots=[(-1, 0, 1)[i % 3] for i in range(96)]),
            rows=[("Rep 1 · C20", "measured", "1.753478"), ("Rep 2 · C21", "0.9 × C20 + 19/450", "1.620353"),
                  ("Rep 3 · C22", "=C20+F18*0.5", "1.819616")]),
        "streams": build_streams_spec(
            "MT19937 · seed 5489", "Fig. 2f", "A", 2, 96, 2.9, 5,
            [0.8147236863931789, 0.9057919370756192, 0.12698681629350606, 0.9133758561390194],
            [98.36270, 98.62680, 96.36826, 98.64879], [(60, 60), (84, 84), (128, 128)],
            "394 of 394 values match at five decimals", "33 columns with separate scales and offsets"),
        "paired_crops": build_paired_crops_spec("3c · Ctr", "8c · Ctr", True),
        "series_recordings": build_series_recordings_spec(
            "Fig. 3b · Serum fluorescence", "All 60 readings match in each pair",
            [("P65 · IgG", "P66 · IgG"), ("N55 · IgG", "N65 · IgG")], [wave, steps]),
        "series_scaled": build_series_scaled_spec(
            "Fig. 4E · Charging voltage", "Thicker gels", "10 µm", "10 µm × factor",
            "Multiply each 10 µm voltage by the factor", "All 60 readings match", "Largest difference · 0.000005 V",
            [{"label": "100 µm · ×1.02", "a": [v * 1.02 for v in steps], "b": steps, "scale": 1.02}]),
        "series_overlay": build_series_overlay_spec(
            "Fig. 3a · Heating under UV", "p-Br-TRZ", "m-Br-TRZ", "4.534 s", "15 s",
            "All 60 gaps are 10 °C", wave, shift=10, unit="°C"),
        "series_curve_check": build_series_curve_check_spec(
            "Fig. S27 · Current density", ["S27a · n-Cu", "S29 · Cu-Co"],
            "Subtract 5, then halve", "(a − 5) / 2 = b", "All 60 points match", "Max difference 1e-12",
            [{"caption": "All 60 readings", "a_y": steps, "b_y": [(v - 5) / 2 for v in steps],
              "scale_y": 0.5, "offset_y": -2.5, "release": (10, 40)}]),
        "volatile_formula": build_volatile_formula_spec(
            "Body surface area", "S1 · Sheet1", "G5962:G7159",
            "=RANDBETWEEN(85111,130000)/100000",
            [
                ("G5962", "0.87750", ["1.04219", "0.91844", "1.21503"]),
                ("G5963", "1.14525", ["0.90312", "1.27641", "0.99418"]),
                ("G5964", "0.93412", ["1.18805", "0.86290", "1.11274"]),
            ],
            1198, 1198, "2005 survey rows",
            "All 1,198 in 2005 use RANDBETWEEN",
            "Sheet 2 holds different fixed values for every row",
        ),
        "code_proof_value_shift": build_code_value_shift_spec(
            "Validation R²", "Fig. 3B · Table S5",
            "Published (measured vs. 0%)", "Fixed (measured vs. mean)", 1.0,
            [
                {"label": "Weighted fit", "before": 0.73, "after": 0.19, "beforeText": "0.73", "afterText": "0.19"},
                {"label": "Unweighted", "before": 0.73, "after": 0.14, "beforeText": "0.73", "afterText": "0.14"},
            ],
            "True R² is 0.14–0.19, not 0.73",
            "No-intercept fit compares against 0%, not the mean",
        ),
        "code_proof_split_leak": build_code_split_leak_spec(
            "DigestPath split", "62,713 patches",
            "Claimed · slide-disjoint split", "Actual · random 70/30 patch shuffle",
            [
                {"label": "Slide A", "claimed": "train", "actual": [1, 1, 0, 1, 1, 0, 1, 1]},
                {"label": "Slide B", "claimed": "train", "actual": [1, 0, 1, 1, 0, 1, 1, 0]},
                {"label": "Slide C", "claimed": "train", "actual": [0, 1, 1, 0, 1, 1, 0, 1]},
                {"label": "Slide D", "claimed": "test", "actual": [1, 1, 0, 1, 0, 1, 1, 0]},
            ],
            "Every slide leaks into train & test",
            "Overlapping 2x–32x crops split 43,899 / 18,814",
        ),
        "bound_check_limit": build_bound_limit_spec(
            "FDCA mass balance", "Figs. 3f, 5d, 5f",
            "Max possible from HMF feed", "Reported mass exceeds ceiling", 1300.0,
            [{"label": "Isolated FDCA", "bound": 878.9, "actual": 1170.0,
              "boundText": "878.9 g", "actualText": "1,170 g", "direction": "exceeds"}],
            "1,170 g exceeds the 879 g limit by 291 g",
            "5.63 mol HMF feed yields at most 878.9 g at 100% yield",
        ),
        "bound_check_paired_bars": build_paired_bars_spec(
            "Eye fluid inflammation", "Fig. 6b · pg/mL",
            "TrExoCap", "TA steroid", 1450.0,
            [
                {"label": "IL-1β", "a": 345.5, "b": 86.38, "aText": "345.5", "bText": "86.4"},
                {"label": "IL-6", "a": 1353.43, "b": 263.45, "aText": "1,353", "bText": "263.5"},
                {"label": "IL-8", "a": 357.1, "b": 14.32, "aText": "357.1", "bText": "14.3"},
                {"label": "TNF", "a": 87.5, "b": 38.27, "aText": "87.5", "bText": "38.3"},
            ],
            "Capsules exceed steroid on all 4 markers",
            "Source labels reverse the reported advantage over TA",
            note="Paper claims lower",
        ),
        "reagent_target": build_reagent_target_spec(
            "Listed Bcl2 primers", "Table 1 · Fig. 6D",
            "2 qPCR primers (Fwd + Rev)",
            "Bcl2", "Mouse RefSeq (2 isoforms)", "0 / 2 ✗",
            "Bag1", "Mouse RefSeq · exact pair", "2 / 2 ✓",
            "Both listed primers target Bag1, not Bcl2",
            "Neither matches Bcl2; pair spans 274 bp of Bag1",
            span="274 bp",
        ),
        "table_check_swap": build_table_swap_spec(
            "PMS binding (eV)", "Fig. 5a vs Table S2",
            "Figure 5a", "Table S2 min",
            "ST", "−3.44", "−4.428",
            "STLC", "−4.43", "−3.436",
            "ST and STLC trade places after rounding",
            "Reverses which surface binds PMS more tightly",
        ),
        "table_check_breakdown": build_table_breakdown_spec(
            "Repeated 3D molecules", "Figshare v2 · S1",
            ["Database check", "Count", "Share"],
            [
                ("All valid records", "341,838", "100%", "muted"),
                ("Distinct structures", "139,101", "40.7%", "teal"),
                ("Exact repeats", "202,737", "59.3%", "crimson"),
            ],
            "59.3% repeat an earlier 3D structure",
            "Includes two verbatim 15,965-row runs",
            scope={"label": "Repeated rows", "affected": 202737, "total": 341838, "text": "202,737 / 341,838"},
        ),
    }


if __name__ == "__main__":
    import json
    import sys

    if sys.argv[1:] == ["--samples"]:
        print(json.dumps(sample_specs()))
    else:
        raise SystemExit("usage: explainer_spec_builder.py --samples")
