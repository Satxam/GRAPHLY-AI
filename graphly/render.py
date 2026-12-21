"""Draw a computed ChartSpec with Plotly, using Graphly's single chart style."""

from __future__ import annotations

import pandas as pd
import plotly.express as px

from .spec import ChartSpec

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(fig, spec: ChartSpec):
    multi = bool(spec.color) or spec.chart == "pie"
    fig.update_layout(
        template="none",
        font=dict(family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif", size=13, color=TEXT),
        title=dict(text=spec.title or None, x=0, xanchor="left", font=dict(size=16)),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        margin=dict(l=8, r=8, t=48 if spec.title else 16, b=8),
        showlegend=multi,
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0, title=None),
        hoverlabel=dict(bgcolor="#ffffff", font_color=TEXT, bordercolor=GRID),
        bargap=0.25,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont_color=TEXT_2, title_font_color=TEXT_2, automargin=True)
    fig.update_yaxes(
        gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont_color=TEXT_2, title_font_color=TEXT_2, automargin=True
    )
    fig.update_traces(selector=dict(type="bar"), marker_line_width=0)
    fig.update_traces(selector=dict(type="scatter", mode="lines+markers"), line_width=2, marker_size=8)
    fig.update_traces(
        selector=dict(type="scatter", mode="markers"),
        marker=dict(size=8, opacity=0.85, line=dict(width=1, color="#ffffff")),
    )
    fig.update_traces(
        selector=dict(type="pie"), marker_line=dict(color="#ffffff", width=2), textinfo="label+percent", sort=False
    )
    return fig


def figure(spec: ChartSpec, data: pd.DataFrame):
    y = spec.y or "count"
    kw = dict(color_discrete_sequence=SERIES)
    if spec.chart == "bar":
        fig = px.bar(data, x=spec.x, y=y, color=spec.color, barmode="group", **kw)
    elif spec.chart == "line":
        fig = px.line(data, x=spec.x, y=y, color=spec.color, markers=True, **kw)
    elif spec.chart == "scatter":
        fig = px.scatter(data, x=spec.x, y=y, color=spec.color, **kw)
    elif spec.chart == "pie":
        fig = px.pie(data, names=spec.x, values=y, **kw)
    else:
        fig = px.histogram(data, x=spec.x, color=spec.color, **kw)
    if spec.chart in ("bar", "line"):
        fig.update_yaxes(
            title=y if spec.agg in ("none", "sum") else ("count" if spec.agg == "count" else f"{spec.agg} of {y}")
        )
    return _style(fig, spec)
