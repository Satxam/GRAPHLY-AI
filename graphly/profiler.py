"""Describe a table's columns so the planner and validator know what each one is."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

NUMERIC, CATEGORY, TEMPORAL, TEXT = "numeric", "category", "temporal", "text"


@dataclass
class Column:
    name: str
    kind: str
    unique: int
    sample: list


def _is_temporal(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    name = str(s.name).lower()
    if pd.api.types.is_numeric_dtype(s):
        vals = s.dropna()
        return any(k in name for k in ("year", "yr")) and len(vals) > 0 and vals.between(1800, 2200).all()
    if pd.api.types.is_string_dtype(s) or s.dtype == object:
        if any(k in name for k in ("date", "month", "quarter", "period", "time", "year")):
            return True
        parsed = pd.to_datetime(s.dropna().astype(str).head(20), errors="coerce", format="mixed")
        return len(parsed) > 0 and parsed.notna().mean() > 0.9
    return False


def column_kind(s: pd.Series) -> str:
    if _is_temporal(s):
        return TEMPORAL
    if pd.api.types.is_numeric_dtype(s):
        return NUMERIC
    n = s.nunique(dropna=True)
    return CATEGORY if n <= max(50, len(s) * 0.5) else TEXT


def profile(df: pd.DataFrame) -> list[Column]:
    return [
        Column(
            c, column_kind(df[c]), int(df[c].nunique(dropna=True)), [str(v) for v in df[c].dropna().head(3).tolist()]
        )
        for c in df.columns
    ]


def profile_text(df: pd.DataFrame) -> str:
    lines = [f"Rows: {len(df)}"]
    for col in profile(df):
        lines.append(f"- {col.name!r}: {col.kind}, {col.unique} unique, e.g. {col.sample}")
    return "\n".join(lines)
