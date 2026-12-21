"""Extract real tables (DataFrames) from Excel, CSV and PDF files, with provenance."""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Table:
    name: str
    df: pd.DataFrame
    source: str
    notes: list[str] = field(default_factory=list)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(how="all").dropna(axis=1, how="all").copy()
    df.columns = [str(c).strip() or f"col_{i}" for i, c in enumerate(df.columns)]
    seen: dict[str, int] = {}
    cols = []
    for c in df.columns:
        if c in seen:
            seen[c] += 1
            cols.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            cols.append(c)
    df.columns = cols
    for c in df.columns:
        if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object:
            df[c] = _coerce_numeric(df[c])
    return df.reset_index(drop=True)


def _coerce_numeric(s: pd.Series) -> pd.Series:
    """Convert '1,234', '$5.2', '12%', '(3.4)' to numbers when most of the column parses."""
    txt = s.astype(str).str.strip()
    cleaned = txt.str.replace(r"[,$€£₹%\s]", "", regex=True).str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    nums = pd.to_numeric(cleaned, errors="coerce")
    non_empty = s.notna() & (txt != "") & (txt.str.lower() != "nan")
    if non_empty.sum() and nums[non_empty].notna().mean() >= 0.8:
        return nums
    return s


def from_csv(data: bytes, filename: str) -> list[Table]:
    df = pd.read_csv(io.BytesIO(data))
    return [Table(filename, _clean(df), filename)]


def from_excel(data: bytes, filename: str) -> list[Table]:
    sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
    out = []
    for sheet, df in sheets.items():
        df = _clean(df)
        if not df.empty:
            out.append(Table(f"{filename} › {sheet}", df, f"{filename} › sheet '{sheet}'"))
    return out


def _is_number(cell) -> bool:
    txt = str(cell).strip()
    txt = txt.replace(",", "").replace("$", "").replace("%", "").replace("₹", "").replace("€", "").replace("£", "")
    if txt.startswith("(") and txt.endswith(")"):
        txt = txt[1:-1]
    try:
        float(txt)
        return True
    except ValueError:
        return False


def _looks_like_header(row: list) -> bool:
    """A header row has mostly non-numeric, non-empty cells."""
    cells = [c for c in row if c not in (None, "")]
    return bool(cells) and sum(_is_number(c) for c in cells) / len(cells) < 0.5


def _fix_header(header: list, rows: list[list]) -> tuple[list, list[list]]:
    """Join a two-row header ("2024" over "Revenue") and fill blank header cells from the left."""
    header = [("" if h is None else str(h).replace("\n", " ").strip()) for h in header]
    if rows and _looks_like_header(rows[0]) and sum(1 for h in header if not h) >= 1:
        second = [("" if c is None else str(c).replace("\n", " ").strip()) for c in rows[0]]
        filled, last = [], ""
        for h in header:
            last = h or last
            filled.append(last)
        header = [f"{a} {b}".strip() if a != b else a for a, b in zip(filled, second, strict=False)]
        rows = rows[1:]
    return header, rows


def from_pdf(data: bytes, filename: str) -> list[Table]:
    """Read ruled tables page by page. A table that continues on the next page (same columns,
    repeated or missing header) is merged into one table."""
    import pdfplumber

    found: list[dict] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for p, page in enumerate(pdf.pages, start=1):
            for t, raw in enumerate(page.extract_tables(), start=1):
                raw = [r for r in (raw or []) if any(c not in (None, "") for c in r)]
                if len(raw) < 2:
                    continue
                prev = found[-1] if found else None
                continues = (
                    prev is not None and t == 1 and prev["pages"][-1] == p - 1 and len(raw[0]) == len(prev["header"])
                )
                if continues:
                    first = [("" if c is None else str(c).replace("\n", " ").strip()) for c in raw[0]]
                    body = raw[1:] if (first == prev["header"] or _looks_like_header(raw[0])) else raw
                    prev["rows"].extend(body)
                    prev["pages"].append(p)
                    continue
                header, rows = _fix_header(raw[0], raw[1:])
                found.append(dict(header=header, rows=rows, pages=[p], idx=t))

    out = []
    for f in found:
        df = _clean(pd.DataFrame(f["rows"], columns=f["header"]))
        if df.shape[0] >= 2 and df.shape[1] >= 2:
            pages = f["pages"]
            where = f"page {pages[0]}" if len(pages) == 1 else f"pages {pages[0]}–{pages[-1]}"
            out.append(Table(f"{where} · table {f['idx']}", df, f"{filename} › {where}, table {f['idx']}"))
    return out


def pdf_text(data: bytes) -> str:
    import pdfplumber

    with pdfplumber.open(io.BytesIO(data)) as pdf:
        return "\n\n".join(page.extract_text() or "" for page in pdf.pages)


def extract(data: bytes, filename: str) -> list[Table]:
    name = filename.lower()
    if name.endswith(".csv"):
        return from_csv(data, filename)
    if name.endswith((".xlsx", ".xls", ".xlsm")):
        return from_excel(data, filename)
    if name.endswith(".pdf"):
        return from_pdf(data, filename)
    raise ValueError(f"Unsupported file type: {filename}")
