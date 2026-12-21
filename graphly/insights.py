"""Plain-language findings computed by code from the chart's own data. No LLM involved."""

from __future__ import annotations

import pandas as pd

from .spec import ChartSpec


def fmt(v: float) -> str:
    a = abs(v)
    if a >= 1e9:
        return f"{v / 1e9:.1f}B"
    if a >= 1e6:
        return f"{v / 1e6:.1f}M"
    if a >= 1e4:
        return f"{v / 1e3:.1f}k"
    if a >= 100:
        return f"{v:,.0f}"
    return f"{v:,.2f}".rstrip("0").rstrip(".")


def pct(a: float, b: float) -> str:
    if b == 0:
        return "n/a"
    return f"{(a - b) / abs(b) * 100:+.0f}%"


def insights(spec: ChartSpec, data: pd.DataFrame) -> list[str]:
    y = spec.y or "count"
    out: list[str] = []
    try:
        if spec.chart == "scatter":
            r = data[spec.x].corr(data[y])
            strength = "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.4 else "weak"
            direction = "positive" if r > 0 else "negative"
            out.append(f"{strength.capitalize()} {direction} relationship between {spec.x} and {y} (r = {r:.2f}).")
            if abs(r) < 0.4:
                out.append(f"{spec.x} explains little of the variation in {y}.")
        elif spec.chart == "histogram":
            s = data[spec.x]
            out.append(
                f"Median {spec.x} is {fmt(s.median())}; half the values fall between "
                f"{fmt(s.quantile(0.25))} and {fmt(s.quantile(0.75))}."
            )
            out.append(f"Range: {fmt(s.min())} to {fmt(s.max())} across {len(s)} rows.")
        elif spec.chart == "line":
            if spec.color:
                changes = {}
                for name, g in data.groupby(spec.color, sort=False):
                    if len(g) >= 2 and g[y].iloc[0] != 0:
                        changes[name] = (g[y].iloc[-1] - g[y].iloc[0]) / abs(g[y].iloc[0])
                if changes:
                    best = max(changes, key=changes.get)
                    worst = min(changes, key=changes.get)
                    out.append(f"{best} grew the most from first to last period ({changes[best] * 100:+.0f}%).")
                    if worst != best:
                        out.append(f"{worst} changed the least ({changes[worst] * 100:+.0f}%).")
                totals = data.groupby(spec.color)[y].sum()
                out.append(f"{totals.idxmax()} has the highest total {y} ({fmt(totals.max())}).")
            else:
                first, last = data[y].iloc[0], data[y].iloc[-1]
                out.append(
                    f"{y} moved from {fmt(first)} to {fmt(last)} ({pct(last, first)}) "
                    f"between {data[spec.x].iloc[0]} and {data[spec.x].iloc[-1]}."
                )
                hi, lo = data[y].idxmax(), data[y].idxmin()
                out.append(
                    f"Peak in {data[spec.x][hi]} ({fmt(data[y][hi])}); low in {data[spec.x][lo]} ({fmt(data[y][lo])})."
                )
        else:
            totals = data.groupby(spec.x, sort=False)[y].sum().sort_values(ascending=False)
            if len(totals) >= 1:
                total = totals.sum()
                top = totals.index[0]
                share = (
                    f", {totals.iloc[0] / total * 100:.0f}% of the total"
                    if total > 0 and spec.agg in ("sum", "count")
                    else ""
                )
                out.append(f"{top} is highest at {fmt(totals.iloc[0])}{share}.")
            if len(totals) >= 2:
                out.append(f"{top} leads {totals.index[1]} by {pct(totals.iloc[0], totals.iloc[1])}.")
                out.append(f"{totals.index[-1]} is lowest at {fmt(totals.iloc[-1])}.")
    except Exception:
        return []
    return out
