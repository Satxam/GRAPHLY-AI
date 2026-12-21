"""Rule-based chart suggestions: works offline and grounds the LLM."""

from __future__ import annotations

import pandas as pd

from .profiler import CATEGORY, NUMERIC, TEMPORAL, profile
from .spec import ChartSpec, validate


def recommend(df: pd.DataFrame, limit: int = 6) -> list[ChartSpec]:
    cols = profile(df)
    num = [c.name for c in cols if c.kind == NUMERIC]
    cat = [c.name for c in cols if c.kind == CATEGORY]
    tim = [c.name for c in cols if c.kind == TEMPORAL]
    out: list[ChartSpec] = []

    for t in tim[:1]:
        for y in num[:2]:
            out.append(
                ChartSpec(
                    chart="line",
                    x=t,
                    y=y,
                    agg="sum",
                    title=f"{y} over {t}",
                    reason="A time column with a measure shows a trend.",
                )
            )
    for c in cat[:2]:
        for y in num[:2]:
            n = df[c].nunique()
            out.append(
                ChartSpec(
                    chart="bar",
                    x=c,
                    y=y,
                    agg="sum",
                    sort="desc",
                    top_n=15 if n > 15 else None,
                    title=f"{y} by {c}",
                    reason="Compares a measure across categories.",
                )
            )
        if num and 2 <= df[c].nunique() <= 6 and (df[num[0]] >= 0).all():
            out.append(
                ChartSpec(
                    chart="pie",
                    x=c,
                    y=num[0],
                    agg="sum",
                    title=f"Share of {num[0]} by {c}",
                    reason="Few categories forming a whole.",
                )
            )
    if len(num) >= 2:
        out.append(
            ChartSpec(
                chart="scatter",
                x=num[0],
                y=num[1],
                agg="none",
                title=f"{num[1]} vs {num[0]}",
                reason="Two measures: look for correlation.",
            )
        )
    if num and not out:
        out.append(
            ChartSpec(
                chart="histogram",
                x=num[0],
                agg="none",
                title=f"Distribution of {num[0]}",
                reason="Shows how values are spread.",
            )
        )
    return [s for s in out if not validate(s, df)][:limit]
