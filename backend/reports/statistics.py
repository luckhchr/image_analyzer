"""
Statistics engine for reports.
Computes per-object and group-level statistics with derived expression support.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from .models import (
    DerivedExpression,
    DerivedStatResult,
    GroupStatistics,
    ObjectStatistics,
    ReportGroup,
    StatResult,
)


# ── Core Statistics ───────────────────────────────────────────────


def compute_stat_result(variable: str, values: list) -> StatResult:
    """Compute full statistical summary for a single variable over a list of values."""
    count = len(values)

    if count == 0:
        return StatResult(
            variable=variable,
            count=0,
            mean=0.0,
            median=0.0,
            min=0.0,
            max=0.0,
            stdDev=0.0,
            range=0.0,
            percentiles={},
        )

    # Handle string values (e.g., classification)
    if values and isinstance(values[0], str):
        from collections import Counter
        freq = Counter(values)
        most_common_label = freq.most_common(1)[0][0] if freq else None
        return StatResult(
            variable=variable,
            count=count,
            mean=0.0,
            median=0.0,
            min=0.0,
            max=0.0,
            stdDev=0.0,
            range=0.0,
            percentiles={},
            mostFrequent=most_common_label,
        )

    arr = np.array(values, dtype=np.float64)
    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    std_dev = float(np.std(arr, ddof=0))
    range_val = max_val - min_val

    percentiles = {
        "p5": float(np.percentile(arr, 5)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
    }

    return StatResult(
        variable=variable,
        count=count,
        mean=mean_val,
        median=median_val,
        min=min_val,
        max=max_val,
        stdDev=std_dev,
        range=range_val,
        percentiles=percentiles,
    )


# ── Expression Evaluator ──────────────────────────────────────────

AGGREGATE_FUNCTIONS = {
    "mean",
    "median",
    "min",
    "max",
    "stdDev",
    "range",
    "p5",
    "p25",
    "p75",
    "p95",
}


def _tokenize_expr(expr: str) -> list[str]:
    """Tokenize a derived expression like 'max - avg' or 'p95 - p5'."""
    tokens: list[str] = []
    i = 0
    s = expr.strip()
    while i < len(s):
        if s[i].isspace():
            i += 1
            continue
        if s[i] in "+-*/()":
            tokens.append(s[i])
            i += 1
            continue
        if s[i].isdigit() or (s[i] == "." and i + 1 < len(s) and s[i + 1].isdigit()):
            num = ""
            while i < len(s) and (s[i].isdigit() or s[i] == "."):
                num += s[i]
                i += 1
            tokens.append(num)
            continue
        word = ""
        while i < len(s) and (s[i].isalnum() or s[i] in "*°_"):
            word += s[i]
            i += 1
        if word:
            tokens.append(word)
            continue
        i += 1
    return tokens


def _eval_tokens(tokens: list[str], stats: StatResult) -> float:
    """Evaluate tokenized expression against a StatResult using recursive descent."""
    pos = [0]

    def peek():
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def consume():
        tok = tokens[pos[0]]
        pos[0] += 1
        return tok

    def parse_expr() -> float:
        left = parse_term()
        while peek() in ("+", "-"):
            op = consume()
            right = parse_term()
            left = left + right if op == "+" else left - right
        return left

    def parse_term() -> float:
        left = parse_atom()
        while peek() in ("*", "/"):
            op = consume()
            right = parse_atom()
            if op == "*":
                left *= right
            elif op == "/":
                left = left / right if right != 0 else 0.0
        return left

    def parse_atom() -> float:
        tok = peek()
        if tok is None:
            return 0.0
        if tok == "(":
            consume()
            val = parse_expr()
            if peek() == ")":
                consume()
            return val
        consume()
        alias_map = {"avg": "mean"}
        normalized = alias_map.get(tok, tok)
        if normalized in AGGREGATE_FUNCTIONS:
            if normalized == "mean":
                return stats.mean
            if normalized == "median":
                return stats.median
            if normalized == "min":
                return stats.min
            if normalized == "max":
                return stats.max
            if normalized == "stdDev":
                return stats.stdDev
            if normalized == "range":
                return stats.range
            if normalized in stats.percentiles:
                return stats.percentiles[normalized]
        try:
            return float(tok)
        except ValueError:
            return 0.0

    return parse_expr()


def evaluate_derived_expression(expression: str, stat: StatResult) -> float:
    """Evaluate a derived expression string against a computed StatResult."""
    tokens = _tokenize_expr(expression)
    if not tokens:
        return 0.0
    return _eval_tokens(tokens, stat)


def compute_derived_results(
    expressions: list[DerivedExpression | dict], stats: list[StatResult]
) -> list[DerivedStatResult]:
    """Compute derived expression results for all variables."""
    results = []
    for expr in expressions:
        expr_id = expr.id if isinstance(expr, DerivedExpression) else expr.get("id", "")
        expr_label = expr.label if isinstance(expr, DerivedExpression) else expr.get("label", "")
        expr_body = expr.expression if isinstance(expr, DerivedExpression) else expr.get("expression", "")
        for stat in stats:
            value = evaluate_derived_expression(expr_body, stat)
            results.append(
                DerivedStatResult(
                    expressionId=expr_id,
                    label=f"{expr_label} ({stat.variable})",
                    expression=expr_body,
                    value=value,
                )
            )
    return results


# ── Per-Object Statistics ─────────────────────────────────────────


def extract_segment_values(
    evaluation: dict[str, Any], variable: str
) -> list:
    """Extract values for a given variable from an evaluation's segments."""
    segments = evaluation.get("segments", [])
    if not segments:
        return []

    # Handle classification (string or numeric values)
    if variable == "classification":
        result = []
        for seg in segments:
            shade = seg.get("shade_name") or seg.get("classification")
            if shade is not None:
                # Try to convert to float if it's a numeric string
                try:
                    result.append(float(shade))
                except (ValueError, TypeError):
                    result.append(str(shade))
        return result

    values = []
    var_map = {
        "L*": ("avg_lab", "l"),
        "a*": ("avg_lab", "a"),
        "b*": ("avg_lab", "b"),
        "C": None,
        "h°": None,
        "L": ("avg_hsl", "l"),
        "S": ("avg_hsl", "s"),
        "H": ("avg_hsl", "h"),
        "R": ("avg_rgb", "r"),
        "G": ("avg_rgb", "g"),
        "B": ("avg_rgb", "b"),
    }

    for seg in segments:
        if variable == "area":
            val = seg.get("area", 0)
            try:
                values.append(float(val))
            except (ValueError, TypeError):
                pass
            continue

        mapping = var_map.get(variable)
        if mapping is None and variable == "C":
            lab = seg.get("avg_lab", {})
            try:
                a_val = float(lab.get("a", 0))
                b_val = float(lab.get("b", 0))
                values.append(math.sqrt(a_val ** 2 + b_val ** 2))
            except (ValueError, TypeError):
                pass
        elif mapping is None and variable == "h°":
            lab = seg.get("avg_lab", {})
            try:
                a_val = float(lab.get("a", 0))
                b_val = float(lab.get("b", 0))
                hue = math.atan2(b_val, a_val) * 180 / math.pi
                if hue < 0:
                    hue += 360
                values.append(hue)
            except (ValueError, TypeError):
                pass
        elif mapping:
            container_key, field_key = mapping
            container = seg.get(container_key, {})
            val = container.get(field_key, 0)
            try:
                values.append(float(val))
            except (ValueError, TypeError):
                pass

    return values


def extract_segment_shades(evaluation: dict[str, Any]) -> list[str]:
    """Extract the shade label (as a string) for each of an evaluation's segments."""
    segments = evaluation.get("segments", [])
    result: list[str] = []
    for seg in segments:
        shade = seg.get("shade_name") or seg.get("classification")
        if shade is not None and str(shade) != "":
            result.append(str(shade))
    return result


# ── Run identity (collected entries) ─────────────────────────────


MAX_RUN_TAGS = 8
MAX_RUN_TAG_FIELD_LEN = 60


def evaluation_run_tags(evaluation: dict[str, Any]) -> list[tuple[str, str]]:
    """Defensively validated collector tags attached to one evaluation.

    The client attaches the collected run's tags (e.g. side: top) to every
    evaluation it contains so the report can distinguish runs/objects. Tags
    are display-only labels (same trust level as run_label) and are escaped
    at render time.
    """
    raw = evaluation.get("tags")
    if not isinstance(raw, list):
        return []
    out: list[tuple[str, str]] = []
    for tag in raw[:MAX_RUN_TAGS]:
        if not isinstance(tag, dict):
            continue
        key = tag.get("key")
        value = tag.get("value")
        if isinstance(key, str) and isinstance(value, str) and key and value:
            out.append((key[:MAX_RUN_TAG_FIELD_LEN], value[:MAX_RUN_TAG_FIELD_LEN]))
    return out


def evaluation_run_tag_string(evaluation: dict[str, Any]) -> str:
    """The run's tags as a display string, e.g. 'side: top tray: 1'."""
    return " ".join(f"{k}: {v}" for k, v in evaluation_run_tags(evaluation))


def evaluation_run_label(evaluation: dict[str, Any]) -> str:
    """Display label for the evaluation's run, e.g. 'Run 1 (side: top)'.

    The run label comes from the validated measurement block; the collector
    tags are appended. Empty string when nothing is available.
    """
    measurement = evaluation.get("measurement")
    label = measurement.get("run_label") if isinstance(measurement, dict) else None
    label = label if isinstance(label, str) else ""
    tag_str = evaluation_run_tag_string(evaluation)
    if not tag_str:
        return label
    return f"{label} ({tag_str})" if label else tag_str


def evaluation_run_id(evaluation: dict[str, Any]) -> str:
    """The evaluation's run id (validated in the measurement block), '' if absent."""
    measurement = evaluation.get("measurement")
    run_id = measurement.get("run_id") if isinstance(measurement, dict) else None
    return run_id if isinstance(run_id, str) and run_id else ""


# ── Histograms ────────────────────────────────────────────────────


def compute_histogram(values: list[float], bin_count: int) -> list[dict[str, Any]]:
    """Bin values into equal-width bins.

    Exact port of the client buildHistogram (frontend/src/utils/histogram.ts)
    so report charts match the workspace view: equal-width bins over the
    data range, the max value clamped into the last bin, and a single bin
    when all values are equal.
    """
    if not values:
        return []
    vmin = min(values)
    vmax = max(values)
    if vmin == vmax:
        return [{"low": vmin, "high": vmax, "count": len(values)}]
    bin_width = (vmax - vmin) / bin_count
    bins = [
        {"low": vmin + i * bin_width, "high": vmin + (i + 1) * bin_width, "count": 0}
        for i in range(bin_count)
    ]
    for v in values:
        idx = math.floor((v - vmin) / bin_width)
        if idx >= bin_count:
            idx = bin_count - 1
        if idx < 0:
            idx = 0
        bins[idx]["count"] += 1
    return bins


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except (ValueError, TypeError):
        return False


def compute_categorical_histogram(labels: list[str]) -> list[dict[str, Any]]:
    """One bin per unique label, count per label.

    Exact port of the client buildCategoricalHistogram (frontend/src/utils/histogram.ts):
    numeric-looking labels sort numerically (so 2 < 10), the rest alphabetically.
    """
    if not labels:
        return []
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    keys = list(counts.keys())
    all_numeric = all(k.strip() != "" and _is_number(k) for k in keys)
    keys.sort(key=(lambda k: float(k)) if all_numeric else (lambda k: k))
    return [{"label": k, "count": counts[k]} for k in keys]


def _per_run_histogram_items(
    groups: list[ReportGroup],
    variable: str,
    bin_count: int,
) -> list[dict[str, Any]]:
    """One aggregated histogram per collected run.

    Only when the report is NOT already split into tag groups (a single
    'all' group): otherwise the group charts already provide the breakdown
    and per-run charts would duplicate them. Runs without a run id (legacy
    data) are pooled into one chart.
    """
    if len(groups) != 1:
        return []
    categorical = variable in ("Shade", "classification")

    run_evals: dict[str, list[dict[str, Any]]] = {}
    run_order: list[str] = []
    for ev in groups[0].evaluations:
        run_key = evaluation_run_id(ev) or "_all"
        if run_key not in run_evals:
            run_evals[run_key] = []
            run_order.append(run_key)
        run_evals[run_key].append(ev)

    if len(run_order) < 2:
        return []

    result: list[dict[str, Any]] = []
    for run_key in run_order:
        evals = run_evals[run_key]
        label = evaluation_run_label(evals[0]) or "Run"
        if categorical:
            labels: list[str] = []
            for ev in evals:
                labels.extend(extract_segment_shades(ev))
            if labels:
                result.append({
                    "label": label,
                    "objectId": None,
                    "categorical": True,
                    "bins": compute_categorical_histogram(labels),
                })
        else:
            values: list[float] = []
            for ev in evals:
                values.extend(extract_segment_values(ev, variable))
            if values:
                result.append({
                    "label": label,
                    "objectId": None,
                    "categorical": False,
                    "bins": compute_histogram(values, bin_count),
                })
    return result


def compute_section_histograms(
    groups: list[ReportGroup],
    variable: str,
    scope: str,
    bin_count: int,
) -> list[dict[str, Any]]:
    """Histogram data for the report histogram section.

    Values come from the verified segment measurements only.
    Returns a list of {"label", "objectId", "categorical", "bins", "tagLabel"}
    — one entry per group (aggregated scope) or per object (per-object scope).
    In aggregated scope, one entry per collected run is added as well (when
    there is more than one run and no tag grouping), so runs stay
    distinguishable instead of being pooled into a single chart.
    For the categorical variable ("Shade"), each bin is {"label", "count"}
    (one per shade); for numeric variables each bin is {"low", "high", "count"}.
    """
    categorical = variable in ("Shade", "classification")
    result: list[dict[str, Any]] = []

    # Per-run charts come first (the primary comparison); the group aggregate
    # ("All Objects") follows as a summary.
    if scope == "aggregated":
        result.extend(_per_run_histogram_items(groups, variable, bin_count))

    for group in groups:
        if scope == "aggregated":
            if categorical:
                labels: list[str] = []
                for ev in group.evaluations:
                    labels.extend(extract_segment_shades(ev))
                if labels:
                    result.append({
                        "label": group.label,
                        "objectId": None,
                        "categorical": True,
                        "bins": compute_categorical_histogram(labels),
                    })
            else:
                values: list[float] = []
                for ev in group.evaluations:
                    values.extend(extract_segment_values(ev, variable))
                if values:
                    result.append({
                        "label": group.label,
                        "objectId": None,
                        "categorical": False,
                        "bins": compute_histogram(values, bin_count),
                    })
        else:  # per-object
            for ev in group.evaluations:
                # The run's collector tags (e.g. "side: top") disambiguate
                # objects that share an ID across collected runs.
                tag_label = evaluation_run_tag_string(ev)
                if categorical:
                    labels = extract_segment_shades(ev)
                    if labels:
                        result.append({
                            "label": ev.get("object_id", "unknown"),
                            "objectId": ev.get("object_id"),
                            "categorical": True,
                            "bins": compute_categorical_histogram(labels),
                            "tagLabel": tag_label or None,
                        })
                else:
                    values = extract_segment_values(ev, variable)
                    if values:
                        result.append({
                            "label": ev.get("object_id", "unknown"),
                            "objectId": ev.get("object_id"),
                            "categorical": False,
                            "bins": compute_histogram(values, bin_count),
                            "tagLabel": tag_label or None,
                        })
    return result


def compute_object_statistics(
    evaluation: dict[str, Any],
    variables: list[str],
    derived_expressions: Optional[list[DerivedExpression | dict]] = None,
) -> ObjectStatistics:
    """Compute statistics for a single object's segments."""
    object_id = evaluation.get("object_id", evaluation.get("objectId", "unknown"))
    stats = []

    for var in variables:
        values = extract_segment_values(evaluation, var)
        stat_result = compute_stat_result(var, values)
        stats.append(stat_result)

    derived = None
    if derived_expressions:
        derived = compute_derived_results(derived_expressions, stats)

    return ObjectStatistics(objectId=object_id, stats=stats, derived=derived)


# ── Group-Level Statistics ────────────────────────────────────────


def extract_object_values(
    evaluations: list[dict[str, Any]], variable: str
) -> list[float]:
    """Extract a single representative value per object for group-level aggregation."""
    values = []
    for ev in evaluations:
        seg_values = extract_segment_values(ev, variable)
        if seg_values:
            # Handle string values (e.g., classification) by taking the first non-empty value
            if isinstance(seg_values[0], str):
                # For strings, use mode (most common) or first valid value
                from collections import Counter
                valid = [v for v in seg_values if v]
                if valid:
                    values.append(Counter(valid).most_common(1)[0][0])
            else:
                try:
                    values.append(float(np.mean(seg_values)))
                except (ValueError, TypeError):
                    pass
    return values


def compute_group_statistics(
    group: ReportGroup,
    variables: list[str],
    derived_expressions: Optional[list[DerivedExpression | dict]] = None,
) -> GroupStatistics:
    """Compute aggregated statistics across all objects in a report group."""
    stats = []

    for var in variables:
        values = extract_object_values(group.evaluations, var)
        stat_result = compute_stat_result(var, values)
        stats.append(stat_result)

    derived = None
    if derived_expressions:
        derived = compute_derived_results(derived_expressions, stats)

    return GroupStatistics(
        groupId=group.id,
        groupLabel=group.label,
        stats=stats,
        derived=derived,
    )


# ── Public API ────────────────────────────────────────────────────


def compute_all_statistics(
    groups: list[ReportGroup],
    variables: list[str],
    scope: str = "both",
    derived_expressions: Optional[list[DerivedExpression | dict]] = None,
):
    """Compute full statistics for a report.

    Args:
        groups: List of report groups to analyze.
        variables: Variables (e.g. 'L*', 'a*') to compute stats for.
        scope: 'per-object', 'group-level', or 'both'.
        derived_expressions: Optional list of derived expressions like 'max - avg'.

    Returns:
        Dict with 'perObject' and/or 'groupLevel' keys depending on scope.
    """
    result = {}

    if scope in ("per-object", "both"):
        per_object = []
        for group in groups:
            for ev in group.evaluations:
                obj_stats = compute_object_statistics(ev, variables, derived_expressions)
                per_object.append(obj_stats)
        result["perObject"] = per_object

    if scope in ("group-level", "both"):
        group_level = []
        for group in groups:
            grp_stats = compute_group_statistics(group, variables, derived_expressions)
            group_level.append(grp_stats)
        result["groupLevel"] = group_level

    return result
