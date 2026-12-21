"""LLM planner: question + table profile -> ChartSpec JSON, with a validate-and-repair loop.

The LLM never sees raw numbers to add up and never draws anything. It only chooses
columns, chart type and aggregation; pandas does the maths.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import pandas as pd
from pydantic import ValidationError

from .profiler import profile_text
from .spec import ChartSpec, validate

SYSTEM = """You design charts. Reply with ONE JSON object only, matching:
{"chart": "bar|line|scatter|pie|histogram", "x": <column>, "y": <column or null>,
 "agg": "sum|mean|count|min|max|none", "color": <categorical column or null>,
 "filters": [{"column": <column>, "op": "==|!=|>|>=|<|<=|in", "value": <value or list>}],
 "top_n": <int or null>, "sort": "none|asc|desc", "title": <short title>,
 "reason": <one sentence: why this chart answers the question>}
Rules: use exact column names from the profile. line needs a time/numeric x.
scatter needs two numeric columns and agg "none". pie only for <=8 parts of a whole.
Prefer bar for comparing categories. Never invent columns.
Use filters to keep only some rows ("solar only", "in 2024", "score above 50"); values must exist in the column.
If the question needs data that is not in the table (no matching column), do NOT substitute
another column. Reply instead with {"unanswerable": "<short reason naming what is missing>"}."""

LLM = Callable[[list[dict]], str]


class PlanError(RuntimeError):
    pass


class Unanswerable(PlanError):
    """The table does not contain the data the question asks about."""


def plan(
    question: str, df: pd.DataFrame, llm: LLM, max_repairs: int = 2, current: ChartSpec | None = None
) -> tuple[ChartSpec, list[str]]:
    """Return (spec, log). With `current`, the question is a change to that chart ("make it a bar chart").

    log records each attempt's problems, useful for the UI and the benchmark.
    """
    ask = f"Table profile:\n{profile_text(df)}\n\n"
    if current is not None:
        ask += (
            f"Current chart spec:\n{current.model_dump_json()}\n\n"
            f"Change it as requested and keep everything else. Request: {question}"
        )
    else:
        ask += f"Question: {question}"
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ask}]
    log: list[str] = []
    for attempt in range(max_repairs + 1):
        raw = llm(messages)
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and obj.get("unanswerable"):
                raise Unanswerable(str(obj["unanswerable"]))
            spec = ChartSpec.model_validate(obj)
            problems = validate(spec, df)
        except (json.JSONDecodeError, ValidationError) as e:
            problems = [f"invalid JSON/spec: {e}".splitlines()[0]]
        if not problems:
            return spec, log
        log.append(f"attempt {attempt + 1}: " + "; ".join(problems))
        messages += [
            {"role": "assistant", "content": raw},
            {
                "role": "user",
                "content": "That spec is invalid: " + "; ".join(problems) + ". Return a corrected JSON object.",
            },
        ]
    raise PlanError("Could not produce a valid chart: " + " | ".join(log))
