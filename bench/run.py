"""Benchmark: does each system produce the right chart for a question?

Systems
  rules       no LLM: always the top rule-based suggestion (ignores the question)
  llm_direct  one LLM call, no validation, no repair (what most "AI chart" demos do)
  graphly     LLM + validator + repair loop + refusal of unanswerable questions

Run:  python bench/run.py [--systems graphly,llm_direct,rules] [--limit N]
Writes bench/results.json and bench/RESULTS.md
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pydantic import ValidationError  # noqa: E402

from graphly import extraction, llm, planner, recommender  # noqa: E402
from graphly.spec import ChartSpec, validate  # noqa: E402


def _secrets():
    p = ROOT / ".streamlit" / "secrets.toml"
    return tomllib.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _as_list(v):
    return v if isinstance(v, list) else [v]


def _agg_ok(spec: ChartSpec, expect: dict, df) -> bool:
    if spec.agg in expect["agg"]:
        return True
    keys = [spec.x] + ([spec.color] if spec.color else [])
    return (
        spec.agg == "none"
        and set(expect["agg"]) & {"sum", "mean", "min", "max"}
        and not df.duplicated(subset=keys).any()
    )


def score(expect: dict, spec: ChartSpec | None, refused: bool, df=None) -> bool:
    if expect.get("unanswerable"):
        return refused
    if refused or spec is None:
        return False
    if spec.chart not in expect["chart"]:
        return False
    xs, ys = _as_list(expect["x"]), expect.get("y")
    if expect.get("either_order"):
        if {spec.x, spec.y} != {expect["x"], ys}:
            return False
    else:
        if spec.x not in xs:
            return False
        if ys is not None and spec.chart != "histogram" and spec.y != ys:
            return False
    if "agg" in expect and spec.chart not in ("scatter", "histogram") and not _agg_ok(spec, expect, df):
        return False
    if "color" in expect and spec.color not in _as_list(expect["color"]):
        return False
    if "top_n" in expect and spec.top_n != expect["top_n"]:
        return False
    return True


def run_case(system: str, case: dict, df, chat) -> dict:
    t = time.time()
    spec, refused, valid, repairs, error = None, False, False, 0, None
    try:
        if system == "rules":
            recs = recommender.recommend(df)
            spec = recs[0] if recs else None
        elif system == "llm_direct":
            raw = chat(
                [
                    {"role": "system", "content": planner.SYSTEM},
                    {"role": "user", "content": f"Table profile:\n{planner.profile_text(df)}\n\nQuestion: {case['q']}"},
                ]
            )
            obj = json.loads(raw)
            if obj.get("unanswerable"):
                refused = True
            else:
                spec = ChartSpec.model_validate(obj)
        else:
            spec, log = planner.plan(case["q"], df, chat)
            repairs = len(log)
    except planner.Unanswerable:
        refused = True
    except (planner.PlanError, ValidationError, json.JSONDecodeError) as e:
        error = str(e)[:200]
    except Exception as e:
        error = f"API error: {type(e).__name__}"
    if spec is not None:
        valid = not validate(spec, df)
    correct = score(case["expect"], spec, refused, df) and (refused or valid)
    return dict(
        system=system,
        q=case["q"],
        data=case["data"],
        correct=correct,
        valid=valid or refused,
        refused=refused,
        repairs=repairs,
        seconds=round(time.time() - t, 2),
        error=error,
        spec=spec.model_dump() if spec else None,
    )


def _ratio(xs, f) -> str:
    hits = sum(map(f, xs))
    return f"{hits}/{len(xs)} ({hits / max(len(xs), 1):.0%})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="rules,llm_direct,graphly")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="", help="file stem for results, e.g. RESULTS_gpt-oss-20b")
    args = ap.parse_args()

    cases = json.loads((ROOT / "bench" / "cases.json").read_text(encoding="utf-8"))
    if args.limit:
        cases = cases[: args.limit]
    chat, label = llm.configure(_secrets())
    systems = args.systems.split(",")
    if chat is None and any(s != "rules" for s in systems):
        sys.exit(f"LLM not configured: {label}")

    tables = {}
    results = []
    out_name = args.out or "RESULTS"
    for case in cases:
        key = (case["data"], case.get("sheet", 0))
        if key not in tables:
            data = (ROOT / "samples" / case["data"]).read_bytes()
            tables[key] = extraction.extract(data, case["data"])[case.get("sheet", 0)].df
        for s in systems:
            r = run_case(s, case, tables[key], chat)
            results.append(r)
            print(f"{'PASS' if r['correct'] else 'FAIL'}  {s:<10} {case['q']}")

    (ROOT / "bench" / f"{out_name}.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8"
    )

    n_ans = sum(1 for c in cases if not c["expect"].get("unanswerable"))
    n_un = len(cases) - n_ans
    lines = [
        "# Benchmark results\n",
        f"{len(cases)} questions over 4 datasets (CSV, Excel, PDF): {n_ans} answerable, {n_un} unanswerable. "
        f"Model: `{label}`.\n",
        "| System | Overall correct | Answerable correct | Refused unanswerable | Valid specs | Needed repair "
        "| Median time |",
        "|---|---|---|---|---|---|---|",
    ]
    api_errors = sum(1 for r in results if (r["error"] or "").startswith("API error"))
    if api_errors:
        lines.insert(
            2, f"**Warning:** {api_errors} calls failed with API errors (e.g. rate limits); those count as failures.\n"
        )
    for s in systems:
        rs = [r for r in results if r["system"] == s]
        ans = [r for r, c in zip(rs, cases, strict=True) if not c["expect"].get("unanswerable")]
        una = [r for r, c in zip(rs, cases, strict=True) if c["expect"].get("unanswerable")]
        lines.append(
            f"| {s} | {_ratio(rs, lambda r: r['correct'])} | {_ratio(ans, lambda r: r['correct'])} | "
            f"{_ratio(una, lambda r: r['refused'])} | {_ratio(rs, lambda r: r['valid'])} | "
            f"{sum(r['repairs'] > 0 for r in rs)} | {statistics.median(r['seconds'] for r in rs):.1f}s |"
        )
    lines += [
        "",
        "Correct = right chart type, columns, aggregation (and grouping when asked) and a spec that passes "
        "validation; for unanswerable questions, correct = refused.",
        "",
        "The original RAG version charted every number in retrieved text and cannot answer any of these, "
        "so it is not listed.",
        "",
        "## Failures",
        "",
    ]
    for r in results:
        if not r["correct"] and r["system"] != "rules":
            got = (
                "refused"
                if r["refused"]
                else (
                    r["error"]
                    or json.dumps(
                        {k: r["spec"][k] for k in ("chart", "x", "y", "agg", "color")} if r["spec"] else None,
                        ensure_ascii=False,
                    )
                )
            )
            lines.append(f"- **{r['system']}** · {r['data']} · “{r['q']}” → {got}")
    (ROOT / "bench" / f"{out_name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:8]))


if __name__ == "__main__":
    main()
