import json
from pathlib import Path

import pandas as pd
import pytest

from graphly import export, extraction, planner, recommender
from graphly.executor import execute
from graphly.profiler import CATEGORY, NUMERIC, TEMPORAL, column_kind
from graphly.spec import ChartSpec, validate

SAMPLE = Path(__file__).parent.parent / "samples" / "sales.csv"


@pytest.fixture
def df():
    return extraction.extract(SAMPLE.read_bytes(), "sales.csv")[0].df


def test_column_kinds(df):
    assert column_kind(df["Month"]) == TEMPORAL
    assert column_kind(df["Region"]) == CATEGORY
    assert column_kind(df["Revenue"]) == NUMERIC


def test_numeric_coercion():
    s = pd.Series(["$1,200", "3,400", "(50)", "12%"])
    assert extraction._coerce_numeric(s).tolist() == [1200, 3400, -50, 12]


def test_aggregation_matches_pandas(df):
    spec = ChartSpec(chart="bar", x="Region", y="Revenue", agg="sum", sort="desc")
    out = execute(spec, df)
    expected = df.groupby("Region")["Revenue"].sum().sort_values(ascending=False)
    assert out["Revenue"].tolist() == pytest.approx(expected.tolist())


def test_line_sorted_by_time(df):
    out = execute(ChartSpec(chart="line", x="Month", y="Units"), df)
    assert out["Month"].tolist() == sorted(out["Month"])


@pytest.mark.parametrize(
    "spec,needle",
    [
        (ChartSpec(chart="line", x="Region", y="Revenue"), "ordered x"),
        (ChartSpec(chart="bar", x="Region", y="Nope"), "not a column"),
        (ChartSpec(chart="scatter", x="Revenue", y="Units", agg="sum"), "agg='none'"),
        (ChartSpec(chart="pie", x="Region", y="Revenue", agg="mean"), "parts of a whole"),
    ],
)
def test_validator_rejects(df, spec, needle):
    assert any(needle in e for e in validate(spec, df))


def test_recommender_valid(df):
    recs = recommender.recommend(df)
    assert recs and all(not validate(s, df) for s in recs)
    assert {s.chart for s in recs} >= {"line", "bar"}


def test_planner_self_repair(df):
    replies = iter(
        [
            json.dumps({"chart": "line", "x": "Region", "y": "Revenue"}),  # invalid
            json.dumps({"chart": "bar", "x": "Region", "y": "Revenue", "agg": "sum"}),
        ]
    )
    spec, log = planner.plan("revenue by region", df, lambda msgs: next(replies))
    assert spec.chart == "bar" and len(log) == 1


def test_planner_gives_up(df):
    with pytest.raises(planner.PlanError):
        planner.plan("x", df, lambda m: "not json", max_repairs=1)


@pytest.mark.parametrize(
    "spec",
    [
        ChartSpec(chart="bar", x="Region", y="Revenue"),
        ChartSpec(chart="line", x="Month", y="Revenue", color="Region"),
        ChartSpec(chart="pie", x="Region", y="Units"),
        ChartSpec(chart="scatter", x="Marketing Spend", y="Revenue", agg="none"),
        ChartSpec(chart="histogram", x="Revenue", agg="none"),
    ],
)
def test_exports(df, spec):
    data = execute(spec, df)
    assert export.to_pptx(spec, data, "sales.csv")[:2] == b"PK"
    assert export.to_xlsx(spec, data, "sales.csv")[:2] == b"PK"


def test_planner_unanswerable(df):
    with pytest.raises(planner.Unanswerable, match="profit"):
        planner.plan("profit", df, lambda m: json.dumps({"unanswerable": "no profit column"}))


def test_validator_rejects_unaggregated_duplicates(df):
    errs = validate(ChartSpec(chart="bar", x="Region", y="Revenue", agg="none"), df)
    assert any("several rows" in e for e in errs)
    assert not validate(ChartSpec(chart="line", x="Month", y="Revenue", agg="none", color="Region"), df)


# ---------------- insights, deck, PDF, providers ----------------
from graphly import llm  # noqa: E402
from graphly.insights import insights  # noqa: E402

SAMPLES = Path(__file__).parent.parent / "samples"


def test_insights_bar_matches_data(df):
    spec = ChartSpec(chart="bar", x="Region", y="Revenue", agg="sum", sort="desc")
    data = execute(spec, df)
    notes = insights(spec, data)
    assert notes and notes[0].startswith(str(data["Region"].iloc[0]))


def test_insights_scatter_reports_r(df):
    spec = ChartSpec(chart="scatter", x="Marketing Spend", y="Revenue", agg="none")
    assert "r = " in insights(spec, execute(spec, df))[0]


def test_deck_has_title_plus_chart_slides(df):
    import io

    from pptx import Presentation

    specs = recommender.recommend(df, limit=3)
    blob = export.to_deck("Test", [(s, execute(s, df), insights(s, execute(s, df))) for s in specs], "sales.csv")
    assert len(Presentation(io.BytesIO(blob)).slides) == 1 + len(specs)


def test_pdf_table_across_pages_is_merged():
    tables = extraction.extract((SAMPLES / "energy_report.pdf").read_bytes(), "energy_report.pdf")
    assert len(tables) == 1
    t = tables[0]
    assert t.df.shape == (40, 3) and "pages 1" in t.source
    assert column_kind(t.df["Generation (GWh)"]) == NUMERIC


def test_excel_sheets_and_currency_columns():
    tables = extraction.extract((SAMPLES / "city_budget.xlsx").read_bytes(), "city_budget.xlsx")
    assert [t.df.shape[0] for t in tables] == [49, 7]
    assert column_kind(tables[0].df["Year"]) == TEMPORAL


def test_provider_without_key(monkeypatch):
    for k in ("GROQ_API_KEY", "GRAPHLY_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    chat, label = llm.configure({})
    assert chat is None and "GROQ_API_KEY" in label
    chat, label = llm.configure({"GRAPHLY_PROVIDER": "deepseek"})
    assert chat is None and "DEEPSEEK_API_KEY" in label


def test_planner_refine_sends_current_spec(df):
    seen = {}

    def fake(msgs):
        seen["prompt"] = msgs[-1]["content"]
        return json.dumps({"chart": "bar", "x": "Region", "y": "Revenue", "agg": "sum"})

    cur = ChartSpec(chart="pie", x="Region", y="Revenue")
    spec, _ = planner.plan("make it a bar chart", df, fake, current=cur)
    assert spec.chart == "bar" and '"chart":"pie"' in seen["prompt"]


def test_filters_apply_and_validate(df):
    spec = ChartSpec(chart="bar", x="Month", y="Revenue", filters=[{"column": "Region", "value": "North"}])
    assert not validate(spec, df)
    out = execute(spec, df)
    assert out["Revenue"].sum() == pytest.approx(df[df.Region == "North"].Revenue.sum())
    bad = ChartSpec(chart="bar", x="Month", y="Revenue", filters=[{"column": "Region", "value": "Mars"}])
    assert any("not found" in e for e in validate(bad, df))
    num = ChartSpec(chart="bar", x="Region", y="Units", filters=[{"column": "Units", "op": ">", "value": 150}])
    assert execute(num, df)["Units"].sum() == df[df.Units > 150].groupby("Region").Units.sum().sum()


class _RateLimited(Exception):
    status_code = 429


def test_llm_falls_back_across_keys(monkeypatch):
    for k in list(__import__("os").environ):
        if k.startswith(("GROQ_API_KEY", "NVIDIA_API_KEY", "DEEPSEEK_API_KEY", "GRAPHLY_")):
            monkeypatch.delenv(k)
    calls = []

    def fake(self, messages, json_mode):
        calls.append((self.key, self.model))
        if self.key == "k1":
            raise _RateLimited()
        return "ok"

    monkeypatch.setattr(llm.Backend, "complete", fake)
    chat, label = llm.configure({"GROQ_API_KEY": "k1", "GROQ_API_KEY_2": "k2"})
    assert "2 keys" in label
    assert chat([]) == "ok"
    assert calls == [("k1", "openai/gpt-oss-120b"), ("k2", "openai/gpt-oss-120b")]
    calls.clear()
    assert chat([]) == "ok" and calls == [("k2", "openai/gpt-oss-120b")]


def test_llm_reports_when_all_fail(monkeypatch):
    def fake(self, messages, json_mode):
        raise _RateLimited()

    monkeypatch.setattr(llm.Backend, "complete", fake)
    chat, _ = llm.configure({"GROQ_API_KEY": "k1"})
    with pytest.raises(llm.AllProvidersFailed):
        chat([])


def test_llm_does_not_hide_programming_errors(monkeypatch):
    def fake(self, messages, json_mode):
        raise ValueError("bad request shape")

    monkeypatch.setattr(llm.Backend, "complete", fake)
    chat, _ = llm.configure({"GROQ_API_KEY": "k1", "GROQ_API_KEY_2": "k2"})
    with pytest.raises(ValueError):
        chat([])
