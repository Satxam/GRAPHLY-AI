"""Export as native, editable charts: PowerPoint slides (single or a deck) and Excel workbooks.

Colours match the app (graphly/render.py) so exported charts look the same as on screen.
"""

from __future__ import annotations

import datetime as dt
import io

import pandas as pd

from .render import SERIES, TEXT, TEXT_2
from .spec import ChartSpec


def _series_table(spec: ChartSpec, data: pd.DataFrame) -> tuple[list[str], dict[str, list[float]]]:
    y = spec.y or "count"
    if spec.chart == "histogram":
        counts = pd.cut(data[spec.x], bins=10).value_counts().sort_index()
        return [f"{i.left:,.0f}–{i.right:,.0f}" for i in counts.index], {"count": counts.astype(float).tolist()}
    if spec.color:
        wide = data.pivot_table(index=spec.x, columns=spec.color, values=y, aggfunc="sum", sort=False)
        return [str(i) for i in wide.index], {str(c): wide[c].fillna(0).astype(float).tolist() for c in wide.columns}
    return [str(v) for v in data[spec.x]], {y: data[y].astype(float).tolist()}


def _rgb(hex_: str):
    from pptx.dml.color import RGBColor

    return RGBColor.from_string(hex_.lstrip("#"))


def _text(slide, text, left, top, width, height, size, color=TEXT, bold=False):
    from pptx.util import Pt

    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    lines = text if isinstance(text, list) else [text]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.space_after = Pt(6)
        for r in p.runs:
            r.font.size, r.font.bold, r.font.color.rgb = Pt(size), bold, _rgb(color)
    return tb


def _chart_slide(prs, spec: ChartSpec, data: pd.DataFrame, source: str, notes: list[str]):
    from pptx.chart.data import CategoryChartData, XyChartData
    from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
    from pptx.util import Inches, Pt

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _text(slide, spec.title or "Chart", Inches(0.6), Inches(0.35), Inches(12), Inches(0.8), 26, bold=True)
    chart_w = Inches(8.4) if notes else Inches(12.1)
    y = spec.y or "count"

    if spec.chart == "scatter":
        cd = XyChartData()
        s = cd.add_series(f"{y} vs {spec.x}")
        for a, b in zip(data[spec.x], data[y], strict=True):
            s.add_data_point(float(a), float(b))
        kind = XL_CHART_TYPE.XY_SCATTER
        n_series = 1
    else:
        cats, series = _series_table(spec, data)
        cd = CategoryChartData()
        cd.categories = cats
        for name, vals in series.items():
            cd.add_series(name, vals)
        kind = {
            "bar": XL_CHART_TYPE.COLUMN_CLUSTERED,
            "histogram": XL_CHART_TYPE.COLUMN_CLUSTERED,
            "line": XL_CHART_TYPE.LINE_MARKERS,
            "pie": XL_CHART_TYPE.PIE,
        }[spec.chart]
        n_series = len(series)

    chart = slide.shapes.add_chart(kind, Inches(0.6), Inches(1.3), chart_w, Inches(5.4), cd).chart
    chart.font.size, chart.font.color.rgb = Pt(12), _rgb(TEXT_2)
    plot = chart.plots[0]
    if spec.chart == "pie":
        for i, point in enumerate(plot.series[0].points):
            point.format.fill.solid()
            point.format.fill.fore_color.rgb = _rgb(SERIES[i % len(SERIES)])
    else:
        for i, s in enumerate(plot.series):
            c = _rgb(SERIES[i % len(SERIES)])
            if spec.chart in ("line", "scatter"):
                s.format.line.color.rgb = c
                s.format.line.width = Pt(2) if spec.chart == "line" else Pt(0)
                if spec.chart == "scatter":
                    s.format.line.fill.background()
                s.marker.format.fill.solid()
                s.marker.format.fill.fore_color.rgb = c
                s.marker.size = 7
            else:
                s.format.fill.solid()
                s.format.fill.fore_color.rgb = c
        if spec.chart in ("bar", "histogram"):
            plot.gap_width = 60
        try:
            chart.value_axis.major_gridlines.format.line.color.rgb = _rgb("#e6e6e6")
            chart.value_axis.format.line.fill.background()
        except Exception:
            pass
    chart.has_legend = spec.chart == "pie" or n_series > 1
    if chart.has_legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False

    if notes:
        _text(slide, "Key findings", Inches(9.3), Inches(1.4), Inches(3.5), Inches(0.5), 14, bold=True)
        _text(slide, notes, Inches(9.3), Inches(1.9), Inches(3.5), Inches(4.8), 13)
    if source:
        _text(slide, f"Source: {source}", Inches(0.6), Inches(6.85), Inches(12), Inches(0.4), 10, TEXT_2)
    return slide


def _new_prs():
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    return prs


def to_pptx(spec: ChartSpec, data: pd.DataFrame, source: str = "", notes: list[str] | None = None) -> bytes:
    prs = _new_prs()
    _chart_slide(prs, spec, data, source, notes or [])
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def to_deck(title: str, slides: list[tuple[ChartSpec, pd.DataFrame, list[str]]], source: str = "") -> bytes:
    """A title slide followed by one chart slide per item."""
    from pptx.util import Inches

    prs = _new_prs()
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bar = s.shapes.add_shape(1, Inches(0.6), Inches(2.9), Inches(0.12), Inches(1.5))
    bar.fill.solid()
    bar.fill.fore_color.rgb = _rgb(SERIES[0])
    bar.line.fill.background()
    _text(s, title, Inches(0.95), Inches(2.75), Inches(11.5), Inches(1.0), 36, bold=True)
    _text(
        s,
        f"{len(slides)} charts · {source} · {dt.date.today():%d %b %Y}",
        Inches(0.95),
        Inches(3.75),
        Inches(11.5),
        Inches(0.6),
        16,
        TEXT_2,
    )
    for spec, data, notes in slides:
        _chart_slide(prs, spec, data, source, notes)
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def to_xlsx(spec: ChartSpec, data: pd.DataFrame, source: str = "") -> bytes:
    y = spec.y or "count"
    if spec.chart == "scatter":
        table = data[[spec.x, y]]
    else:
        cats, series = _series_table(spec, data)
        table = pd.DataFrame({spec.x: cats, **series})
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as xw:
        table.to_excel(xw, sheet_name="data", index=False)
        wb, ws = xw.book, xw.sheets["data"]
        n, ncols = len(table), len(table.columns)
        kind = {"bar": "column", "histogram": "column", "line": "line", "pie": "pie", "scatter": "scatter"}[spec.chart]
        ch = wb.add_chart({"type": kind})
        for i, ci in enumerate(range(1, ncols)):
            color = SERIES[i % len(SERIES)]
            series = {"name": ["data", 0, ci], "categories": ["data", 1, 0, n, 0], "values": ["data", 1, ci, n, ci]}
            if kind == "pie":
                series["points"] = [{"fill": {"color": SERIES[j % len(SERIES)]}} for j in range(n)]
            elif kind == "line":
                series.update(
                    line={"color": color, "width": 2},
                    marker={"type": "circle", "fill": {"color": color}, "border": {"color": color}},
                )
            elif kind == "scatter":
                series.update(marker={"type": "circle", "size": 6, "fill": {"color": color}, "border": {"none": True}})
            else:
                series.update(fill={"color": color}, gap=60)
            ch.add_series(series)
        ch.set_title({"name": spec.title or "Chart", "name_font": {"size": 14, "color": TEXT}})
        ch.set_legend({"position": "bottom"} if (kind == "pie" or ncols > 2) else {"none": True})
        ch.set_size({"width": 820, "height": 440})
        ws.insert_chart(1, ncols + 1, ch)
        ws.set_column(0, ncols - 1, 16)
        if source:
            ws.write(n + 2, 0, f"Source: {source}")
    return buf.getvalue()
