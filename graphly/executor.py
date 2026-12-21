"""Compute the chart's data deterministically with pandas. No LLM arithmetic."""

from __future__ import annotations

import pandas as pd

from .profiler import TEMPORAL, column_kind
from .spec import ChartSpec, apply_filters


def execute(spec: ChartSpec, df: pd.DataFrame) -> pd.DataFrame:
    df = apply_filters(spec, df)
    if spec.chart == "histogram" or spec.agg == "none":
        cols = [c for c in (spec.x, spec.y, spec.color) if c]
        out = df[cols].dropna()
    else:
        keys = [spec.x] + ([spec.color] if spec.color else [])
        g = df.groupby(keys, dropna=True)
        if spec.agg == "count":
            out = g.size().reset_index(name=spec.y or "count")
        else:
            out = g[spec.y].agg(spec.agg).reset_index()

    value = spec.y or "count"
    if spec.top_n and value in out.columns:
        top = out.groupby(spec.x)[value].sum().nlargest(spec.top_n).index
        out = out[out[spec.x].isin(top)]

    if column_kind(df[spec.x]) == TEMPORAL and spec.chart in ("line", "bar"):
        order = pd.to_datetime(out[spec.x].astype(str), errors="coerce", format="mixed")
        if order.notna().all():
            out = out.assign(_o=order).sort_values("_o").drop(columns="_o")
        else:
            out = out.sort_values(spec.x)
    elif spec.sort != "none" and value in out.columns:
        out = out.sort_values(value, ascending=spec.sort == "asc")
    return out.reset_index(drop=True)
