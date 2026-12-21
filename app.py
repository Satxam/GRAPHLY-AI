"""Graphly: from a spreadsheet, CSV or PDF table to a correct, slide-ready chart."""

import hashlib
from pathlib import Path

import streamlit as st

from graphly import export, extraction, llm, planner, recommender, render
from graphly.executor import execute
from graphly.insights import insights
from graphly.profiler import profile

ROOT = Path(__file__).parent
SAMPLES = [
    ("sales.csv", "Monthly sales", "Revenue and units by region, 12 months"),
    ("city_budget.xlsx", "City budget", "Excel, two sheets: spending and headcount"),
    ("students.csv", "Student results", "Scores, study hours and attendance"),
    ("energy_report.pdf", "Energy report", "PDF with a table across two pages"),
]
KIND_LABEL = {"numeric": "Number", "category": "Category", "temporal": "Date / time", "text": "Text"}

st.set_page_config(page_title="Graphly", page_icon=":material/insert_chart:", layout="wide")

st.markdown(
    """
<style>
  :root { --g-accent:#1f5fbf; --g-text:#191919; --g-muted:#666666; --g-line:#e6e6e6; }
  .block-container { padding-top: 4.5rem; padding-bottom: 3rem; max-width: 1200px; }
  .g-bar { display:flex; align-items:center; justify-content:space-between; gap:1rem;
           padding: .25rem 0 1rem; border-bottom:1px solid var(--g-line); margin-bottom:1.25rem; flex-wrap:wrap; }
  .g-mark { display:flex; align-items:center; gap:.6rem; font-weight:700; font-size:1.35rem;
            letter-spacing:-.01em; color:var(--g-text); }
  .g-mark span { color:var(--g-accent); }
  .g-mark svg { width:2rem; height:2rem; flex:none; }
  .g-status { font-size:.85rem; color:var(--g-muted); }
  .g-status b { font-weight:600; color:var(--g-text); }
  .g-hero h1 { font-size:clamp(1.8rem, 4vw, 2.6rem); line-height:1.15; letter-spacing:-.02em;
                margin:.5rem 0; padding:0; }
  .g-hero p { color:var(--g-muted); font-size:1.05rem; max-width:40rem; margin:0 0 1.5rem; }
  .g-steps { display:flex; gap:1.5rem; flex-wrap:wrap; color:var(--g-muted); font-size:.9rem; margin: 0 0 1.5rem; }
  .g-steps b { color:var(--g-accent); margin-right:.35rem; }
  .g-findings h4 { font-size:.8rem; text-transform:uppercase; letter-spacing:.06em; color:var(--g-muted);
                   margin:.25rem 0 .5rem; padding:0; }
  .g-findings ul { padding-left:1.1rem; margin:0 0 1rem; }
  .g-findings li { margin-bottom:.45rem; }
  .g-meta { font-size:.85rem; color:var(--g-muted); }
  @media (max-width: 640px) { .block-container { padding-left:1rem; padding-right:1rem; } }
</style>
""",
    unsafe_allow_html=True,
)


def get_chat():
    try:
        secrets = st.secrets
        secrets.get("x")
    except Exception:
        secrets = None
    return llm.configure(secrets)


chat, model_label = get_chat()
status = f"Model: <b>{model_label.split(' · ', 2)[1]}</b>" if chat else f"Questions off: {model_label}"
MARK = (ROOT / "docs" / "logo-mark.svg").read_text(encoding="utf-8")
st.markdown(
    f'<div class="g-bar"><div class="g-mark">{MARK}<div>Graph<span>ly</span></div></div>'
    f'<div class="g-status">{status}</div></div>',
    unsafe_allow_html=True,
)


def friendly(e: Exception) -> str:
    if isinstance(e, llm.AllProvidersFailed):
        return "Every configured model key is busy or out of quota right now. Please try again in a few minutes."
    return f"The model request failed: {str(e)[:300]}"


@st.cache_data(show_spinner="Reading tables from the file…")
def load_tables(data: bytes, name: str):
    return extraction.extract(data, name)


@st.cache_resource(show_spinner="Indexing the document text…")
def text_index(digest: str, data: bytes):
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    text = extraction.pdf_text(data)
    chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_text(text)
    return FAISS.from_texts(chunks, HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"))


if not st.session_state.get("upload") and not st.session_state.get("sample"):
    st.markdown(
        """
<div class="g-hero">
  <h1>Turn a spreadsheet into a slide-ready chart.</h1>
  <p>Upload Excel, CSV or a PDF report and say what you want to show. Graphly picks the chart,
  computes every number from your table, explains what it shows and exports it to PowerPoint or Excel.</p>
  <div class="g-steps"><span><b>1</b>Add a file</span><span><b>2</b>Ask or pick a suggestion</span>
  <span><b>3</b>Download the slide</span></div>
</div>""",
        unsafe_allow_html=True,
    )
up = st.file_uploader(
    "Data file",
    key="upload",
    type=["xlsx", "xls", "csv", "pdf"],
    help="Excel sheets and CSV files work best. From a PDF, only ruled tables can be charted.",
)

if up:
    st.session_state.pop("sample", None)
    file_name, file_bytes = up.name, up.getvalue()
elif st.session_state.get("sample"):
    file_name = st.session_state["sample"]
    file_bytes = (ROOT / "samples" / file_name).read_bytes()
else:
    st.markdown("**Or try an example**")
    cols = st.columns(len(SAMPLES))
    for col, (fname, label, desc) in zip(cols, SAMPLES, strict=True):
        with col:
            if st.button(label, key=f"s_{fname}", width="stretch"):
                st.session_state["sample"] = fname
                st.rerun()
            st.caption(desc)
    st.stop()

try:
    tables = load_tables(file_bytes, file_name)
except Exception as e:
    st.error(f"Could not read {file_name}: {e}")
    st.stop()

is_pdf = file_name.lower().endswith(".pdf")
digest = hashlib.sha1(file_bytes).hexdigest()
table, scope = None, digest

if not tables:
    st.warning(
        f"No tables were found in {file_name}." + (" You can still ask questions about its text." if is_pdf else "")
    )
    if not is_pdf:
        st.stop()
else:
    head_l, head_r = st.columns([3, 2], vertical_alignment="bottom")
    with head_r:
        idx = st.selectbox("Table", range(len(tables)), disabled=len(tables) == 1, format_func=lambda i: tables[i].name)
    table = tables[idx]
    with head_l:
        sample_note = " · example file" if not up else ""
        st.markdown(
            f"**{file_name}**<br><span class='g-meta'>{table.df.shape[0]} rows · "
            f"{table.df.shape[1]} columns{sample_note}</span>",
            unsafe_allow_html=True,
        )
        if not up and st.button("Choose another example", type="tertiary", icon=":material/arrow_back:"):
            st.session_state.pop("sample", None)
            st.rerun()

    scope = f"{digest}:{idx}"
    if st.session_state.get("scope") != scope:
        recs0 = recommender.recommend(table.df, limit=6)
        st.session_state.update(
            scope=scope, spec=None, repairs=[], deck_file=None, pick=recs0[0].title if recs0 else None
        )

names = (["Chart", "Slide deck", "Data"] if table is not None else []) + (["Ask the document"] if is_pdf else [])
tabs = dict(zip(names, st.tabs(names), strict=True))
df = None
if table is not None:
    with tabs["Data"]:
        st.caption("Check the extracted table. Fix any cell here and every chart and export uses the corrected data.")
        df = st.data_editor(table.df, key=f"edit_{scope}", width="stretch", hide_index=True, num_rows="dynamic")
        st.markdown(f"<span class='g-meta'>Source: {table.source}</span>", unsafe_allow_html=True)
        st.dataframe(
            [{"Column": c.name, "Type": KIND_LABEL[c.kind], "Distinct values": c.unique} for c in profile(df)],
            width="stretch",
            hide_index=True,
        )


def chart_block(spec, data, source):
    notes = insights(spec, data)
    filters = "; ".join(f"{f.column} {f.op} {f.value}" for f in spec.filters)
    left, right = st.columns([3, 1], gap="large")
    with left:
        st.plotly_chart(
            render.figure(spec, data),
            width="stretch",
            config={
                "displaylogo": False,
                "modeBarButtonsToRemove": ["lasso2d", "select2d", "zoomIn2d", "zoomOut2d", "pan2d", "autoScale2d"],
            },
        )
    with right:
        items = "".join(f"<li>{n}</li>" for n in notes) or "<li>No notable pattern found.</li>"
        st.markdown(
            f"<div class='g-findings'><h4>Key findings</h4><ul>{items}</ul>"
            + (f"<h4>Filter</h4><p class='g-meta'>{filters}</p>" if spec.filters else "")
            + f"<h4>Why this chart</h4><p class='g-meta'>{spec.reason or '—'}</p>"
            f"<h4>Source</h4><p class='g-meta'>{source}</p></div>",
            unsafe_allow_html=True,
        )
        if st.session_state.get("repairs"):
            st.caption("Corrected automatically: " + "; ".join(st.session_state["repairs"]))
    stem = "".join(ch if ch.isalnum() else "_" for ch in (spec.title or "chart"))[:40].strip("_") or "chart"
    c1, c2, c3 = st.columns(3)
    c1.download_button(
        "Download PowerPoint",
        export.to_pptx(spec, data, source, notes),
        f"{stem}.pptx",
        type="primary",
        width="stretch",
        icon=":material/slideshow:",
    )
    c2.download_button(
        "Download Excel",
        export.to_xlsx(spec, data, source),
        f"{stem}.xlsx",
        width="stretch",
        icon=":material/table_chart:",
    )
    c3.download_button(
        "Download CSV",
        data.to_csv(index=False).encode(),
        f"{stem}.csv",
        width="stretch",
        icon=":material/download:",
    )
    with st.expander("Chart data"):
        st.dataframe(data, width="stretch", hide_index=True)


if table is not None:
    with tabs["Chart"]:
        recs = recommender.recommend(df, limit=6)
        current = st.session_state.get("spec")

        refine = False
        if current is not None:
            mode = st.segmented_control(
                "Request type",
                ["New chart", "Change this chart"],
                default="New chart",
                key="mode",
                label_visibility="collapsed",
            )
            refine = mode == "Change this chart"
        with st.form("ask", border=False):
            q = st.text_input(
                "Change this chart" if refine else "What do you want to show?",
                placeholder="e.g. make it a bar chart, only top 3" if refine else "e.g. monthly revenue per region",
                disabled=chat is None,
            )
            submitted = st.form_submit_button(
                "Update chart" if refine else "Make chart",
                type="primary",
                disabled=chat is None,
                icon=":material/auto_awesome:",
            )
        if chat is None:
            st.caption(
                "Add GROQ_API_KEY to .streamlit/secrets.toml to ask in your own words. Suggestions work without it."
            )

        if submitted:
            if not q.strip():
                st.warning("Type what you want to show first, for example “revenue by region”.")
            else:
                try:
                    with st.spinner("Choosing columns and chart type…"):
                        spec, log = planner.plan(q, df, chat, current=current if refine else None)
                    st.session_state.update(spec=spec, repairs=log, pick=None)
                except planner.Unanswerable as e:
                    st.warning(f"This table can’t answer that: {e}")
                except planner.PlanError as e:
                    st.error(f"Couldn’t make a valid chart for that request. Try naming the columns. ({e})")
                except Exception as e:
                    st.error(friendly(e))

        if recs:
            titles = [s.title for s in recs]
            pick = st.pills("Suggestions", titles, selection_mode="single", key="pick")
            if pick:
                st.session_state.update(spec=recs[titles.index(pick)], repairs=[])

        spec = st.session_state.get("spec") or (recs[0] if recs else None)
        if spec is None:
            st.info("No chart fits this table automatically. Describe what you want to show above.")
        else:
            data = execute(spec, df)
            if data.empty:
                st.warning("This chart has no data after empty values are removed.")
            else:
                chart_block(spec, data, table.source)
    with tabs["Slide deck"]:
        st.caption("Build a PowerPoint with a title slide and one slide per chart, each with its key findings.")
        options = {s.title: s for s in recommender.recommend(df, limit=6)}
        cur = st.session_state.get("spec")
        if cur is not None and cur.title not in options:
            options = {cur.title: cur, **options}
        with st.form("deck", border=False):
            title = st.text_input("Deck title", value=Path(file_name).stem.replace("_", " ").title() + " — overview")
            chosen = st.multiselect("Charts to include", list(options), default=list(options)[:4])
            build = st.form_submit_button("Build deck", type="primary", icon=":material/slideshow:")
        if build:
            if not chosen:
                st.warning("Choose at least one chart.")
            else:
                with st.spinner("Building slides…"):
                    slides = []
                    for t in chosen:
                        d = execute(options[t], df)
                        if not d.empty:
                            slides.append((options[t], d, insights(options[t], d)))
                    st.session_state["deck_file"] = (title, export.to_deck(title, slides, table.source), len(slides))
        if st.session_state.get("deck_file"):
            dt, blob, n = st.session_state["deck_file"]
            st.success(f"Deck ready: title slide and {n} chart slides.")
            st.download_button(
                "Download deck", blob, f"{dt.replace(' ', '_')[:50]}.pptx", type="primary", icon=":material/download:"
            )
if is_pdf:
    with tabs["Ask the document"]:
        if chat is None:
            st.info("Add GROQ_API_KEY to .streamlit/secrets.toml to ask questions about the document text.")
        else:
            with st.form("rag", border=False):
                q2 = st.text_input(
                    "Question about the document", placeholder="e.g. what does the report say about solar?"
                )
                go = st.form_submit_button("Ask", type="primary")
            if go and q2.strip():
                try:
                    db = text_index(digest, file_bytes)
                    with st.spinner("Searching the document…"):
                        docs = db.similarity_search(q2, k=4)
                        context = "\n\n".join(d.page_content for d in docs)
                        answer = chat(
                            [
                                {
                                    "role": "system",
                                    "content": "Answer only from the context. Say so if the answer is not there.",
                                },
                                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q2}"},
                            ],
                            json_mode=False,
                        )
                    st.write(answer)
                    with st.expander("Passages used"):
                        for d in docs:
                            st.markdown(f"> {d.page_content}")
                except ImportError:
                    st.error("Document Q&A needs extra packages: pip install -r requirements.txt")
                except Exception as e:
                    st.error(friendly(e))
