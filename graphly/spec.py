"""The chart spec: the only thing the LLM produces. Code validates and executes it."""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from .profiler import CATEGORY, NUMERIC, TEMPORAL, profile

ChartType = Literal["bar", "line", "scatter", "pie", "histogram"]
Agg = Literal["sum", "mean", "count", "min", "max", "none"]


class Filter(BaseModel):
    column: str
    op: Literal["==", "!=", ">", ">=", "<", "<=", "in"] = "=="
    value: str | float | int | list


class ChartSpec(BaseModel):
    chart: ChartType
    x: str
    y: str | None = None
    agg: Agg = "sum"
    color: str | None = None
    filters: list[Filter] = Field(default_factory=list)
    top_n: int | None = Field(default=None, ge=1, le=50)
    sort: Literal["none", "asc", "desc"] = "none"
    title: str = ""
    reason: str = ""


def _num_in(s, v) -> bool:
    try:
        return pd.api.types.is_numeric_dtype(s) and (s == float(v)).any()
    except (TypeError, ValueError):
        return False


def apply_filters(spec: ChartSpec, df: pd.DataFrame) -> pd.DataFrame:
    for f in spec.filters:
        col = df[f.column]
        numeric = pd.api.types.is_numeric_dtype(col)
        cast = (lambda v: float(v)) if numeric else (lambda v: str(v))
        lhs = col if numeric else col.astype(str)
        if f.op == "in":
            vals = f.value if isinstance(f.value, list) else [f.value]
            mask = lhs.isin([cast(v) for v in vals])
        else:
            v = cast(f.value[0] if isinstance(f.value, list) else f.value)
            mask = {"==": lhs == v, "!=": lhs != v, ">": lhs > v, ">=": lhs >= v, "<": lhs < v, "<=": lhs <= v}[f.op]
        df = df[mask]
    return df


def validate(spec: ChartSpec, df) -> list[str]:
    """Return a list of human-readable problems; empty means the spec is safe to draw."""
    errors: list[str] = []
    kinds = {c.name: c.kind for c in profile(df)}
    for field_name in ("x", "y", "color"):
        col = getattr(spec, field_name)
        if col is not None and col not in kinds:
            errors.append(f"{field_name}={col!r} is not a column. Columns: {list(kinds)}")
    for f in spec.filters:
        if f.column not in kinds:
            errors.append(f"filter column {f.column!r} is not a column")
        elif f.op in ("==", "!=", "in"):
            vals = f.value if isinstance(f.value, list) else [f.value]
            present = set(df[f.column].dropna().astype(str))
            missing = [v for v in vals if str(v) not in present and not _num_in(df[f.column], v)]
            if missing:
                errors.append(f"filter value(s) {missing} not found in {f.column!r}; examples: {sorted(present)[:8]}")
        elif not pd.api.types.is_numeric_dtype(df[f.column]):
            errors.append(f"filter {f.op} needs a numeric column; {f.column!r} is not")
    if errors:
        return errors
    df = apply_filters(spec, df)
    if df.empty:
        return ["filters leave no rows"]

    xk = kinds[spec.x]
    yk = kinds.get(spec.y) if spec.y else None

    if spec.chart == "histogram":
        if xk != NUMERIC:
            errors.append("histogram needs a numeric x column")
        return errors

    if spec.y is None and spec.agg != "count":
        errors.append("y is required unless agg is 'count'")
    if spec.y is not None and yk != NUMERIC and spec.agg != "count":
        errors.append(f"y={spec.y!r} is {yk}, must be numeric (or use agg='count')")

    if spec.chart == "line" and xk not in (TEMPORAL, NUMERIC):
        errors.append(f"line chart needs an ordered x (time or numeric); {spec.x!r} is {xk}. Use bar instead")
    if spec.chart == "scatter":
        if xk != NUMERIC or yk != NUMERIC:
            errors.append("scatter needs numeric x and numeric y")
        if spec.agg != "none":
            errors.append("scatter must use agg='none'")
    if spec.chart == "pie":
        if xk not in (CATEGORY,):
            errors.append("pie needs a categorical x")
        n = df[spec.x].nunique()
        if n > 8 and not (spec.top_n and spec.top_n <= 8):
            errors.append(f"pie with {n} slices is unreadable; set top_n<=8 or use bar")
        if spec.y and spec.agg in ("sum", "none") and (df[spec.y] < 0).any():
            errors.append("pie cannot show negative values")
        if spec.agg in ("mean", "min", "max"):
            errors.append("pie slices must be parts of a whole (use sum or count)")
    if spec.chart == "bar" and xk == CATEGORY and df[spec.x].nunique() > 30 and not spec.top_n:
        errors.append("bar with >30 categories: set top_n")
    if spec.chart in ("bar", "line", "pie") and spec.agg == "none":
        keys = [spec.x] + ([spec.color] if spec.color else [])
        if df.duplicated(subset=keys).any():
            errors.append(
                f"agg='none' but several rows share the same {'/'.join(keys)}; choose sum, mean, count, min or max"
            )
    if spec.color and kinds[spec.color] != CATEGORY:
        errors.append("color must be categorical")
    return errors
