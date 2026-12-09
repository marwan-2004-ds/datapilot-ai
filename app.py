"""DataPilot AI web interface:  streamlit run app.py"""
from __future__ import annotations

import hashlib
import io
import json
import os
from html import escape
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from datapilot import (cleaning, explore, lab_ui, compare, decide, discovery, export, gallery, privacy, profiling, transform,
                       viz)
from datapilot.assistant import ClaudeAssistant, OfflineAssistant
from datapilot.drift import drift_report
from datapilot.forecast import forecast, forecast_chart
from datapilot.loading import load_data
from datapilot import powerbi
from datapilot.pipeline import run_pipeline
from datapilot.sample import make_sample

st.set_page_config(page_title="DataPilot AI", layout="wide",
                   page_icon=str(Path(__file__).parent / "assets" / "icon.png"))

st.markdown("""<style>
[data-testid="stAppViewContainer"] {
  background: radial-gradient(900px 520px at 100% 0%, #5c0a12 0%, transparent 65%),
              radial-gradient(800px 520px at 0% 100%, #33070b 0%, transparent 65%), #0a0a0b; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #101012; border-right: 1px solid #3a1216; }
.hero { background: linear-gradient(120deg, #0f0f11 20%, #7f0f19 100%); border: 1px solid #a3141f;
        border-radius: 18px; padding: 22px 26px; margin-bottom: 14px; }
.hero h2 { margin: 0; padding: 0; color: #fff; }
.hero p { margin: 6px 0 0; color: #e7d4d6; }
[class*="st-key-card-"] { background: #141416; border-color: #4a161b; border-radius: 16px; }
[data-testid="stMetric"] { background: #141416; border: 1px solid #3a1216; border-left: 4px solid #e11d2e;
                           border-radius: 12px; padding: 12px 16px; }
.stButton button, .stDownloadButton button { border-radius: 10px; min-height: 46px; font-weight: 600; }
.stButton button:hover, .stDownloadButton button:hover { box-shadow: 0 0 16px #e11d2e66; }
[data-testid="stFileUploaderDropzone"] { border: 1px dashed #a3141f; }
button[data-baseweb="tab"] p { font-size: 1.05rem; }
[data-testid="stMetricValue"] { font-size: 1.6rem; }
</style>""", unsafe_allow_html=True)

# Light mode flips the whole dark design, tables and charts included, keeping the hues. Pictures and
# the main buttons are flipped back. It is per visitor and keeps the loaded data.
LIGHT_CSS = """<style>
html { filter: invert(1) hue-rotate(180deg); background: #0a0a0b; }
img, video, [data-testid="stBaseButton-primary"] { filter: invert(1) hue-rotate(180deg); }
/* This pink shows as a readable crimson once flipped. */
button[data-baseweb="tab"][aria-selected="true"] p { color: #ff8c9d !important; }
[data-baseweb="tab-highlight"] { background-color: #ff8c9d !important; }
</style>"""


def switch_theme() -> None:
    st.session_state.light = not st.session_state.get("light", False)


light = st.session_state.get("light", False)
# Always drawn, so the page below keeps its place (and the chosen tab) when the mode changes.
st.markdown(LIGHT_CSS if light else "<style></style>", unsafe_allow_html=True)
_, corner = st.columns([11, 1])
corner.button("", key="theme-toggle", on_click=switch_theme, width="stretch",
              icon=":material/dark_mode:" if light else ":material/light_mode:",
              help="Switch to dark mode" if light else "Switch to light mode")


def hero(title: str, text: str) -> None:
    st.markdown(f'<div class="hero"><h2 dir="auto">{escape(title)}</h2><p dir="auto">{escape(text)}</p></div>',
                unsafe_allow_html=True)


def show(figure, key: str) -> None:
    st.plotly_chart(viz.dark(figure), width="stretch", key=key, theme=None)


@st.cache_data(show_spinner=False)
def read_upload(content: bytes, name: str) -> pd.DataFrame:
    return load_data(content, name)


def use_dataset(df: pd.DataFrame, name: str, fingerprint: str) -> None:
    """Reset every derived result when the data changes."""
    if st.session_state.get("fingerprint") != fingerprint:
        for key in ("result", "chat", "assistant", "assistant_mode", "predictions", "challenge", "audit",
                    "excel", "package", "web", "steps"):
            st.session_state.pop(key, None)
        st.session_state.update(raw=df, name=name, fingerprint=fingerprint)


@st.dialog("How DataPilot works", width="large")
def show_help() -> None:
    st.markdown("""
DataPilot takes a table of data and does the routine analyst work for you.

#### Three steps
1. **Add data**: upload a file, open the demo data, or use **Find data** to search public sources.
2. **Run**: choose the column you want to predict (or *no model*) and press **Run full analysis**.
   Turn on **Autopilot** to run as soon as data arrives.
3. **Download**: take everything as one ZIP, or just the Excel or web report.

#### The sections
| Section | What you do there |
|---|---|
| 📋 **Results** | Every analysis step explained, quality score, key findings and charts |
| 📊 **Visualization** | Pick any chart from the library, choose columns, download it |
| 🧹 **Prepare data** | Filter, calculate columns, split dates, group, then use the result |
| 🤖 **Models** | Compare machine learning and deep learning, score new files, test what-if cases, check fairness, forecast, protect personal data, compare with your own work |
| 💬 **Ask your data** | Ask questions such as *average monthly_charges by contract* |
| ⚙️ **Automate** | Save the cleaning recipe and process a whole folder without clicking |

#### Words you will see
- **Column to predict**: the answer you want the computer to learn, such as *will this customer leave?*
- **Quality score**: how complete and consistent the raw data is, out of 100.
- **Held-out**: rows the model never saw while learning, used to test it honestly.

#### Your privacy
Your file is processed by the computer that runs this app. If you opened it from a web link, that is the
hosting server, so do not upload sensitive or personal data. **Find data** sends only search words to the public sources.
An API key is optional; with it, your questions, column summaries and query results go to the Anthropic API.

#### Before you rely on a result
This is a fast first analysis, not a final decision. Check the findings with someone who knows the data.
""")


# --- Sidebar --------------------------------------------------------------------------------
MY_DATA, FIND_DATA = "📂 My data", "🔎 Find data (chat)"
if "open_view" in st.session_state:  # must be applied before the radio is created
    st.session_state.view = st.session_state.pop("open_view")

with st.sidebar:
    st.title("📊 DataPilot AI")
    st.caption("From a raw file to a report, a model, Excel and Power BI.")
    view = st.radio("Workspace", [MY_DATA, FIND_DATA], key="view", label_visibility="collapsed")
    upload = st.file_uploader("Upload data", type=["csv", "tsv", "txt", "xlsx", "xls", "json", "parquet"])
    if st.button("Try the demo dataset", width="stretch"):
        use_dataset(make_sample(), "demo_customers.csv", "demo")
    if st.button("❓ How it works", width="stretch"):
        show_help()
    if upload is not None:
        content = upload.getvalue()
        digest = hashlib.sha256(content).hexdigest()
        # Only a newly chosen file replaces the current data (which may be a transformed copy).
        if st.session_state.get("last_upload") != digest:
            try:
                use_dataset(read_upload(content, upload.name), upload.name, digest)
            except Exception as error:
                st.error(f"Could not read the file: {error}")
                st.stop()
            st.session_state.last_upload = digest
    else:
        st.session_state.pop("last_upload", None)
    autopilot = st.toggle("Autopilot", help="Run the whole analysis as soon as data arrives.")
    power_bi = powerbi.find()  # only on a computer that has Power BI Desktop
    open_after = bool(power_bi) and st.toggle("Open Power BI after analysis", key="open-power-bi")

    st.divider()
    api_key = st.text_input("Anthropic API key (optional)", type="password",
                            help="Enables the AI chat. Kept in memory for this session only.")


def find_data() -> None:
    st.header("🔎 What data do you need?")
    st.write("Describe your project, for example: 'customer churn data' or 'inflation in Egypt'.")
    st.caption("Searches Hugging Face, UCI and the World Bank. Only the search words are sent to them. "
               "Check each dataset's license before using it for work.")
    requirement = st.chat_input("Describe the data you need")
    if requirement:
        words = None
        key = api_key or os.getenv("ANTHROPIC_API_KEY")
        with st.spinner("Searching..."):
            if key:
                try:
                    import anthropic
                    words = discovery.claude_keywords(requirement, anthropic.Anthropic(api_key=key))
                except Exception as error:
                    st.warning(f"The AI could not help with the search words: {error}")
            words = words or discovery.keywords(requirement)
            found, failed = discovery.search(requirement, words)
        st.session_state.discovered = (requirement, words, found, failed)
    if "discovered" not in st.session_state:
        return
    requirement, words, found, failed = st.session_state.discovered
    with st.chat_message("user"):
        st.write(requirement)
    with st.chat_message("assistant"):
        if failed:
            st.warning("Could not reach: " + ", ".join(failed))
        if not found:
            st.write("Nothing suitable found. Try one clear word, such as churn, sales or housing.")
            return
        st.write(f"Found {len(found)} results for: {', '.join(words) or requirement}")
        for index, item in enumerate(found):
            with st.container(border=True):
                left, right = st.columns([5, 1], vertical_alignment="center")
                left.markdown(f"**{item['title']}** · {item['source']} · [page]({item['url']})")
                left.caption(f"License: {item['license']}. {item['description']}")
                if right.button("Load", key=f"load-{index}", width="stretch"):
                    try:
                        with st.spinner("Downloading..."):
                            data, file_name = discovery.load(item)
                    except Exception as error:
                        st.error(str(error))
                    else:
                        use_dataset(data, file_name, f"{item['source']}:{item['id']}")
                        st.session_state.open_view = MY_DATA
                        st.rerun()


if view == FIND_DATA:
    find_data()
    st.stop()

if "raw" not in st.session_state:
    hero("Upload your data and press one button", "Cleaning, analysis, models, Excel and Power BI. Choose how to start:")
    mine, demo, search = st.columns(3)
    with mine.container(border=True, key="card-upload"):
        st.subheader("📂 I have a file")
        st.write("CSV, Excel, JSON or Parquet")
        first_file = st.file_uploader("Upload the file", key="first_file", label_visibility="collapsed",
                                      type=["csv", "tsv", "txt", "xlsx", "xls", "json", "parquet"])
        if first_file is not None:
            content = first_file.getvalue()
            try:
                use_dataset(read_upload(content, first_file.name), first_file.name,
                            hashlib.sha256(content).hexdigest())
            except Exception as error:
                st.error(f"Could not read the file: {error}")
            else:
                st.rerun()
    with demo.container(border=True, key="card-demo"):
        st.subheader("🎯 Just trying")
        st.write("A ready customer dataset to explore")
        if st.button("Open the demo data", type="primary", width="stretch"):
            use_dataset(make_sample(), "demo_customers.csv", "demo")
            st.rerun()
    with search.container(border=True, key="card-find"):
        st.subheader("🔎 I need data")
        st.write("Describe your project and search for it")
        if st.button("Search for data", type="primary", width="stretch"):
            st.session_state.open_view = FIND_DATA
            st.rerun()
    st.stop()

raw: pd.DataFrame = st.session_state.raw
name: str = st.session_state.name
kinds = profiling.detect_kinds(raw)

# --- One-click run --------------------------------------------------------------------------
hero(name, f"{len(raw):,} rows and {raw.shape[1]} columns. Choose the column to predict, then press Run full analysis.")

from datapilot.automl import suggest_target  # noqa: E402

options = ["(no model)"] + [c for c, k in kinds.items()
                            if k in (profiling.NUMERIC, profiling.CATEGORICAL, profiling.BOOLEAN)]
suggestion = suggest_target(raw, kinds)
left, right = st.columns([3, 1], vertical_alignment="bottom")
target = left.selectbox("Which column do you want to predict?", options,
                        index=options.index(suggestion) if suggestion in options else 0)
clicked = right.button("🚀 Run full analysis", type="primary", width="stretch")
# Always present, so the tabs below keep their place (and the chosen tab) after a run.
progress_slot = st.empty()
if clicked or (autopilot and "result" not in st.session_state):
    running = progress_slot.container()
    bar = running.progress(0.0)
    log_box = running.status("Analysing your data...", expanded=True)

    def report_progress(fraction: float, message: str) -> None:
        bar.progress(fraction, text=message)
        if message != "Done":
            log_box.write(f"• {message}")

    try:
        st.session_state.result = run_pipeline(
            raw, name, None if target == "(no model)" else target,
            progress=report_progress)
        st.session_state.pop("predictions", None)
        st.session_state.pop("audit", None)
        st.session_state.pop("assistant", None)
        bar.progress(1.0, text="Writing Excel, Power BI and the report")
        done = st.session_state.result
        st.session_state.excel = export.excel_report(done)
        st.session_state.package = export.delivery_package(done)
        st.session_state.web = done.report_html()
    except Exception as error:
        st.error(f"The analysis failed: {error}")
        log_box.update(label="The analysis stopped", state="error")
    else:
        log_box.update(label="Analysis complete", state="complete", expanded=False)
        if open_after:
            st.session_state.open_now = True
    bar.empty()

result = st.session_state.get("result")
if result and "package" in st.session_state:
    st.success(f"Finished in {result.seconds} seconds. Your files are ready:")
    stem = Path(name).stem
    a, b, c = st.columns(3)
    a.download_button("📦 Download everything (ZIP)", st.session_state.package, f"{stem}_delivery.zip",
                      "application/zip", type="primary", width="stretch")
    b.download_button("📗 Excel report", st.session_state.excel, f"{stem}_report.xlsx",
                      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    c.download_button("🌐 Web report", st.session_state.web, f"{stem}_report.html", "text/html", width="stretch")
    st.caption("The Power BI project is inside the ZIP, in the powerbi folder.")
    if power_bi:
        asked = st.button("📊 Open in Power BI", width="stretch", key="power-bi")
        if st.session_state.pop("open_now", False) or asked:
            try:
                project = powerbi.open_project(result.cleaned, result.name, power_bi)
            except Exception as error:
                st.error(f"Could not open Power BI: {error}")
            else:
                st.info("Power BI is opening (about a minute). When it appears, press **Refresh now** "
                        f"to load the data. Saved in: {project.parent}")

# Five plain choices first; the detail sits inside each one.
results_group, visual, shape, models_group, chat, automate = st.tabs(
    ["📋 Results", "📊 Visualization", "🧹 Prepare data", "🤖 Models", "💬 Ask your data", "⚙️ Automate"])
with results_group:
    steps_tab, overview, charts = st.tabs(["Analysis steps", "Summary", "Charts"])
with steps_tab:
    if not result:
        st.info("Press **Run full analysis** to see every step that is done to your data.")
    else:
        st.subheader(f"What was done to your data: {len(result.steps)} steps")
        for number, step in enumerate(result.steps, 1):
            with st.expander(f"✅ {number}. {step['title']}", expanded=number <= 4):
                st.caption(step["what"])
                for item in step["found"]:
                    st.markdown(f"- {item}")
                if step["table"]:
                    st.dataframe(pd.DataFrame(step["table"]), hide_index=True, width="stretch")
with models_group:
    model_tab, deep_tab, predict_tab, lab, versus = st.tabs(
        ["Machine learning", "Deep learning", "Predict new file", "Decision lab", "Compare my work"])

with overview:
    report = result.profile if result else profiling.profile(raw)
    tiles = st.columns(4)
    tiles[0].metric("Quality score", f"{report['quality_score']}/100")
    tiles[1].metric("Missing cells", f"{report['missing_cells']:,}")
    tiles[2].metric("Duplicated rows", f"{report['duplicates']:,}")
    tiles[3].metric("Unusual rows", f"{len(result.anomalies):,}" if result else "—")
    if result:
        st.subheader("Key findings")
        for finding in result.insights:
            st.markdown(f"- {finding}")
        st.subheader("Cleaning applied")
        for line in result.cleaning_log:
            st.markdown(f"- {line}")
        # A server that has not restarted since an update can still hold an older result type.
        changes = getattr(result, "changes", None)
        if changes is not None:
            with st.expander(f"Every change, row by row ({len(changes):,})"):
                st.caption("Row 1 is the first data row of your file. \"all\" means the whole column.")
                st.dataframe(changes.head(1000), width="stretch", hide_index=True)
                if len(changes) > 1000:
                    st.caption("The first 1,000 are shown. The download has all of them.")
                st.download_button("⬇️ Changes (CSV)", changes.to_csv(index=False).encode("utf-8-sig"),
                                   "changes.csv", "text/csv")
        downloads = st.columns(2)
        downloads[0].download_button("⬇️ HTML report", st.session_state.get("web", ""), "report.html", "text/html",
                                     width="stretch")
        downloads[1].download_button("⬇️ Cleaned data", result.cleaned.to_csv(index=False).encode("utf-8-sig"),
                                     "cleaned.csv", "text/csv", width="stretch")
        if len(result.anomalies):
            with st.expander("Unusual rows (Isolation Forest)"):
                st.dataframe(result.anomalies.head(100), width="stretch")
    st.subheader("Columns")
    st.dataframe(pd.DataFrame(report["columns"]), width="stretch", hide_index=True)
    st.subheader("Data preview")
    st.dataframe((result.cleaned if result else raw).head(100), width="stretch")

with visual:
    plot_data = result.cleaned if result else cleaning.apply_recipe(raw, cleaning.structural_only(
        cleaning.suggest_recipe(raw)))[0]
    mine_tab, library_tab = st.tabs(["🎯 Plot my features", "📚 Chart library"])
with mine_tab:
    types = explore.feature_types(plot_data)
    picked = st.multiselect(f"Features to plot (1, 2, 3 or up to {explore.MAX_FEATURES})", list(types),
                            max_selections=explore.MAX_FEATURES, key="f-features",
                            format_func=lambda c: f"{c} ({types[c]})",
                            help="The first number chosen goes on the X axis.")
    plots = explore.options(plot_data, picked)
    if not picked:
        st.info("Choose one or more features, then choose how to draw them.")
    elif not plots:
        st.warning("No plot suits this mix. Remove or change a feature.")
    else:
        first, second = st.columns([2, 1])
        plot = first.selectbox(f"Plot type ({len(plots)} suit these features)", plots, key="f-plot")
        how = second.selectbox("Summary", viz.AGGREGATIONS, key="f-agg") if plot in explore.SUMMARISED else "mean"
        try:
            figure = explore.draw(plot_data, picked, plot, how)
        except Exception as error:
            st.warning(str(error))
        else:
            show(figure, "features")
            st.download_button("⬇️ Download this plot", viz.dark(figure).to_html(include_plotlyjs="cdn"),
                               "my_plot.html", "text/html", key="f-download")
        if len(plots) > 1 and st.toggle("Show all suitable plots", key="f-all"):
            grid = st.columns(2)
            for index, other in enumerate(plots):
                with grid[index % 2]:
                    try:
                        show(explore.draw(plot_data, picked, other), f"f-all-{other}")
                    except Exception as error:
                        st.caption(f"{other}: {error}")
with library_tab:
    available = gallery.columns_for(plot_data)
    st.subheader(f"Chart library: {len(gallery.CHARTS)} chart types")
    first, second = st.columns([1, 2])
    group = first.selectbox("Category", gallery.groups(), key="v-group")
    chosen_chart = second.selectbox("Chart", [n for n, c in gallery.CHARTS.items() if c.group == group],
                                    key="v-chart")
    entry = gallery.CHARTS[chosen_chart]
    st.caption(entry.hint)
    try:
        suggested = gallery.defaults(plot_data, chosen_chart)
    except ValueError as error:
        st.info(f"{error} Your data does not have what this chart needs.")
    else:
        choices = {}
        boxes = st.columns(len(entry.needs) + (1 if entry.summary else 0))
        for box, (role, spec) in zip(boxes, entry.needs.items()):
            pool = available[spec.rstrip("?")]
            label = {"color": "Split by", "path": "Columns", "numbers": "Columns", "size": "Size",
                     "date": "Date"}.get(role, role.upper())
            widget = f"v-{chosen_chart}-{role}"
            if role in ("path", "numbers"):
                choices[role] = box.multiselect(label, pool, default=suggested[role], key=widget)
            else:
                options = (["(none)"] if spec.endswith("?") else []) + pool
                start = options.index(suggested[role]) if suggested.get(role) in options else 0
                picked = box.selectbox(label, options, index=start, key=widget)
                choices[role] = None if picked == "(none)" else picked
        how = "mean"
        if entry.summary:
            how = boxes[-1].selectbox("Summary", viz.AGGREGATIONS, key=f"v-{chosen_chart}-summary",
                                      index=viz.AGGREGATIONS.index(gallery.default_summary(chosen_chart)))
        try:
            figure = gallery.draw(plot_data, chosen_chart, choices, how)
        except Exception as error:
            st.warning(str(error))
        else:
            show(figure, "library")
            st.download_button("⬇️ Download this chart", viz.dark(figure).to_html(include_plotlyjs="cdn"),
                               f"{chosen_chart.lower().replace(' ', '_')}.html", "text/html")
    st.divider()
    if st.toggle(f"Show every {group.lower()} chart at once", key="v-all"):
        grid = st.columns(2)
        shown = 0
        for other, details in gallery.CHARTS.items():
            if details.group != group:
                continue
            try:
                figure = gallery.draw(plot_data, other, gallery.defaults(plot_data, other))
            except Exception as error:
                st.caption(f"{other}: not available for this data ({error})")
                continue
            with grid[shown % 2]:
                st.markdown(f"**{other}**")
                show(figure, f"all-{other}")
            shown += 1

with shape:
    st.write("Add steps one by one, check the preview, then use the result as your dataset.")
    steps = st.session_state.setdefault("steps", [])
    try:
        current = transform.apply_steps(raw, steps)
    except ValueError as error:
        st.error(str(error))
        steps.clear()
        current = raw
    columns = list(current.columns)
    operation = st.selectbox("Step", transform.OPERATIONS)
    step = {"op": operation}
    a, b, c, d = st.columns(4)
    if operation == "Filter rows":
        step["column"] = a.selectbox("Column", columns, key="t-column")
        step["compare"] = b.selectbox("Condition", [*transform.COMPARISONS, "contains"])
        step["value"] = c.text_input("Value")
    elif operation == "Calculate a column":
        step["left"] = a.selectbox("First", columns, key="t-left")
        step["math"] = b.selectbox("Math", list(transform.MATHS))
        step["right"] = c.selectbox("Second", columns, key="t-right")
        step["name"] = d.text_input("New column name", "result")
    elif operation == "Split a date":
        step["column"] = a.selectbox("Date column", columns, key="t-column")
    elif operation == "Change text case":
        step["column"] = a.selectbox("Column", columns, key="t-column")
        step["case"] = b.selectbox("Case", ["lower", "upper", "title"])
    elif operation == "Rename a column":
        step["column"] = a.selectbox("Column", columns, key="t-column")
        step["name"] = b.text_input("New name")
    elif operation == "Drop columns":
        step["columns"] = st.multiselect("Columns to drop", columns)
    else:
        step["by"] = a.multiselect("Group by", columns)
        step["values"] = b.multiselect("Summarise", columns)
        step["how"] = c.selectbox("Using", transform.SUMMARIES)
    add, clear, use = st.columns(3)
    if add.button("➕ Add step", width="stretch"):
        try:
            transform.apply_steps(current, [step])
        except (ValueError, TypeError, KeyError) as error:
            st.error(str(error))
        else:
            steps.append(step)
            st.rerun()
    if clear.button("Clear steps", width="stretch", disabled=not steps):
        steps.clear()
        st.rerun()
    if use.button("✅ Use as my dataset", width="stretch", disabled=not steps):
        label = f"{Path(name).stem}_transformed.csv"
        use_dataset(current, label, f"{st.session_state.fingerprint}:{json.dumps(steps, default=str)}")
        st.rerun()
    for number, done_step in enumerate(steps, 1):
        st.markdown(f"{number}. **{done_step['op']}** `{ {k: v for k, v in done_step.items() if k != 'op'} }`")
    st.caption(f"Preview: {len(current):,} rows × {current.shape[1]} columns")
    st.dataframe(current.head(50), width="stretch")
    first, second = st.columns(2)
    first.download_button("⬇️ Transformed CSV", current.to_csv(index=False).encode("utf-8-sig"),
                          "transformed.csv", "text/csv", width="stretch")
    second.download_button("⬇️ ML-ready table (encoded and scaled)",
                           transform.ml_ready(current).to_csv(index=False).encode("utf-8-sig"),
                           "ml_ready.csv", "text/csv", width="stretch")

with charts:
    data = result.cleaned if result else cleaning.apply_recipe(raw, cleaning.structural_only(
        cleaning.suggest_recipe(raw)))[0]
    st.subheader("Build your own chart")
    a, b, c, d, e = st.columns(5)
    columns = list(data.columns)
    kind = a.selectbox("Type", viz.CHART_KINDS)
    # Start on a column that groups rows, not on an identifier.
    useful = [i for i, col in enumerate(columns) if kinds.get(col) in (profiling.CATEGORICAL, profiling.BOOLEAN)]
    x = b.selectbox("X", columns, index=useful[0] if useful else 0)
    y = c.selectbox("Y", ["(none)"] + columns)
    colour = d.selectbox("Colour", ["(none)"] + columns)
    agg = e.selectbox("Summary", viz.AGGREGATIONS)
    try:
        show(viz.build_chart(data, kind, x, None if y == "(none)" else y,
                             None if colour == "(none)" else colour, agg), "custom")
    except Exception as error:
        st.warning(str(error))
    if result:
        st.subheader("Automatic charts")
        grid = st.columns(2)
        for index, figure in enumerate(result.charts):
            with grid[index % 2]:
                show(figure, f"auto-{index}")
    else:
        st.info("Run the full analysis to generate charts automatically.")

with model_tab:
    automatic_ml, own_ml = st.tabs(["Automatic (best model)", "🧪 Choose my model"])
with deep_tab:
    automatic_net, own_net = st.tabs(["Automatic network", "🧠 Design my network"])
with own_ml:
    lab_ui.render_ml(raw, st.session_state.fingerprint)
with own_net:
    lab_ui.render_network(raw, st.session_state.fingerprint)

with automatic_ml:
    if not result:
        st.info("Choose a column to predict and run the full analysis.")
    elif not result.model:
        st.warning(result.model_note)
    else:
        model = result.model
        st.subheader(f"Best model for '{model.target}': {model.best_name}")
        for warning in model.warnings:
            st.warning(warning)
        for tile, (metric, value) in zip(st.columns(len(model.metrics)), model.metrics.items()):
            tile.metric(f"{metric.upper()} (held-out)", f"{value:,.3f}")
        st.dataframe(pd.DataFrame(model.leaderboard), width="stretch", hide_index=True)
        st.caption(f"cv_score is {model.metric_name} from cross-validation on the training split.")
        left, right = st.columns(2)
        with left:
            show(viz.importance_chart(model.importance), "importance")
        with right:
            if model.task == "classification":
                show(viz.confusion_chart(model.evaluation["confusion"], model.evaluation["labels"]), "confusion")
            else:
                show(viz.actual_vs_predicted(model.evaluation["actual"], model.evaluation["predicted"]), "fit")
        buffer = io.BytesIO()
        joblib.dump(model, buffer)
        st.download_button("⬇️ Trained model", buffer.getvalue(), "model.joblib")

with automatic_net:
    if not (result and result.model and "deep" in result.model.evaluation):
        st.info("Choose a column to predict and run the full analysis.")
    else:
        model = result.model
        deep = model.evaluation["deep"]
        st.write(f"A neural network with {len(deep['layers'])} hidden layers "
                 f"({' → '.join(map(str, deep['layers']))}), trained on the same rows as the other models.")
        a, b, c = st.columns(3)
        a.metric(f"Deep network {deep['score_name']} (held-out)", f"{deep['score']:.3f}")
        b.metric(f"Best model {deep['score_name']} (held-out)", f"{model.metrics[deep['score_name']]:.3f}")
        c.metric("Training epochs", deep["epochs"])
        if model.best_name != "Deep neural network":
            st.info(f"{model.best_name} won the cross-validation. On small tables, classic machine learning "
                    "often beats deep learning.")
        left, right = st.columns(2)
        for box, series, title in ((left, deep["loss"], "Training loss per epoch"),
                                   (right, deep["validation"], "Validation score per epoch")):
            curve = pd.DataFrame({"epoch": range(1, len(series) + 1), "value": series})
            with box:
                show(viz.build_chart(curve, "line", "epoch", "value", None, "mean").update_layout(title=title),
                     f"deep-{title}")

with predict_tab:
    if not (result and result.model):
        st.info("Train a model first.")
    else:
        new_file = st.file_uploader("New rows to score", key="new_rows",
                                    type=["csv", "tsv", "txt", "xlsx", "xls", "json", "parquet"])
        if new_file is not None:
            try:
                new_data = load_data(new_file.getvalue(), new_file.name)
                predictions = result.model.predict(new_data)
                st.dataframe(predictions.head(200), width="stretch")
                st.download_button("⬇️ Predictions", predictions.to_csv(index=False).encode("utf-8-sig"),
                                   "predictions.csv", "text/csv")
                st.subheader("Data drift against the training data")
                st.dataframe(pd.DataFrame(drift_report(result.model, new_data)), width="stretch", hide_index=True)
            except Exception as error:
                st.error(str(error))

with lab:
    simulate, audit_tab, future_tab, privacy_tab = st.tabs(
        ["What-if simulator", "Fairness and model card", "Forecast", "Privacy shield"])
    with simulate:
        if not (result and result.model):
            st.info("Train a model first.")
        else:
            model = result.model
            row = decide.typical_row(model)
            st.write("Change a customer, order or case and watch the prediction react.")
            grid = st.columns(3)
            for index, (column, kind) in enumerate(model.features.items()):
                box = grid[index % 3]
                if kind == profiling.NUMERIC:
                    row[column] = box.number_input(column, value=float(row[column]), key=f"sim-{column}")
                elif kind != profiling.DATETIME:
                    options = sorted(model.reference[column].dropna().astype(str).unique())[:100]
                    start = options.index(str(row[column])) if str(row[column]) in options else 0
                    row[column] = box.selectbox(column, options, index=start, key=f"sim-{column}")
            outcome = decide.what_if(model, row)
            if model.task == "classification":
                st.subheader(f"Prediction: {outcome['prediction']}")
                for label, chance in outcome["probabilities"].items():
                    st.progress(chance, text=f"{label}: {chance:.0%}")
                goal = st.selectbox("I want to push the result towards", list(outcome["probabilities"]))
            else:
                st.subheader(f"Prediction: {outcome['prediction']:,.2f}")
                goal = st.selectbox("I want the result to", ["increase", "decrease"])
            changes = decide.best_changes(model, row, goal)
            if changes:
                st.dataframe(pd.DataFrame(changes), hide_index=True, width="stretch")
            else:
                st.caption("No single change moves the model further in that direction.")
            st.caption("This shows how the model behaves, not proof that the change would cause the result.")
    with audit_tab:
        if not (result and result.model):
            st.info("Train a model first.")
        else:
            model = result.model
            audit = None
            if model.task == "classification":
                groups = [c for c, k in result.profile["kinds"].items()
                          if k in ("categorical", "boolean") and c != model.target]
                first, second = st.columns(2)
                group = first.selectbox("Compare groups of", groups) if groups else None
                positive = second.selectbox("Positive class", [str(c) for c in model.pipeline.classes_][::-1])
                if group and st.button("Run fairness audit"):
                    try:
                        with st.spinner("Auditing..."):
                            st.session_state.audit = decide.fairness(model, raw, group, positive)
                    except Exception as error:
                        st.error(str(error))
                audit = st.session_state.get("audit")
                if audit:
                    st.dataframe(pd.DataFrame(audit["table"]), hide_index=True, width="stretch")
                    if audit["flag"]:
                        st.warning(f"Selection-rate ratio {audit['ratio']} is below 0.8: investigate before using this model.")
                    elif audit["ratio"] is not None:
                        st.info(f"Selection-rate ratio {audit['ratio']}. A screening signal, not a clearance.")
                    if audit["small_groups"]:
                        st.caption("Too few rows to judge: " + ", ".join(audit["small_groups"]))
            st.download_button("⬇️ Model card", decide.model_card(model, audit), "model_card.md", "text/markdown")
    with future_tab:
        source = result.cleaned if result else raw
        dates = [c for c, k in kinds.items() if k == profiling.DATETIME and c in source]
        if not dates:
            st.info("Forecasting needs a date column.")
        else:
            a, b, c, d = st.columns(4)
            date_column = a.selectbox("Date", dates)
            how = b.selectbox("Measure", ["count", "sum", "mean"])
            numbers = [x for x, k in kinds.items() if k == profiling.NUMERIC and x in source]
            value = c.selectbox("Value", numbers, disabled=how == "count") if numbers else None
            horizon = d.slider("Periods ahead", 1, 24, 6)
            try:
                if how != "count" and value is None:
                    raise ValueError("No numeric column to forecast.")
                outcome = forecast(source, date_column, value, how, horizon)
                title = f"Forecast of {'row count' if how == 'count' else f'{how} of {value}'} ({outcome['unit']})"
                show(forecast_chart(outcome, title), "forecast")
                st.caption(f"Method chosen by backtest: {outcome['method']}. The band is a rough 80% range.")
                left, right = st.columns(2)
                left.dataframe(outcome["table"], hide_index=True, width="stretch")
                right.dataframe(pd.DataFrame(outcome["backtest"]), hide_index=True, width="stretch")
            except Exception as error:
                st.warning(str(error))
    with privacy_tab:
        personal = privacy.find_personal_data(raw)
        if personal:
            st.warning("Possible personal data: " + "; ".join(f"{c} ({why})" for c, why in personal.items()))
        else:
            st.success("No obvious personal data found. This screening can miss things.")
        chosen = st.multiselect("Columns to protect", list(raw.columns), default=list(personal))
        method = st.radio("Method", ["pseudonym", "mask", "drop"], horizontal=True)
        if chosen:
            safe = privacy.protect(raw, chosen, method)
            st.dataframe(safe.head(20), width="stretch")
            st.download_button("⬇️ Protected data", safe.to_csv(index=False).encode("utf-8-sig"),
                               "protected.csv", "text/csv")
            st.caption("Pseudonymised data can still identify people through other columns.")

with versus:
    model_part, cleaning_part, analysis_part = st.tabs(["My model (ML / DL)", "My cleaning", "My analysis"])
    with model_part:
        st.write("Train your own model with any tool (scikit-learn, TensorFlow, PyTorch...). "
                 "You and the app learn from the same rows and are scored on the same hidden rows.")
        if target == "(no model)":
            st.info("Choose a column to predict above.")
        elif st.button("1. Create the challenge"):
            try:
                with st.spinner("Splitting the data and training the app's model..."):
                    st.session_state.challenge = compare.make_challenge(raw, target)
            except Exception as error:
                st.error(str(error))
        challenge = st.session_state.get("challenge")
        if challenge and challenge.target == target:
            first, second = st.columns(2)
            first.download_button("2. ⬇️ train.csv", challenge.train.to_csv(index=False).encode("utf-8-sig"),
                                  "train.csv", "text/csv", width="stretch")
            second.download_button("⬇️ test.csv (no answers)", challenge.test.to_csv(index=False).encode("utf-8-sig"),
                                   "test.csv", "text/csv", width="stretch")
            st.caption(f"Predict '{target}' for every row of test.csv and save two columns: row_id, prediction. "
                       "Use only train.csv for learning, otherwise the comparison is not fair.")
            mine = st.file_uploader("3. Upload your predictions", type=["csv", "xlsx"], key="my_predictions")
            if mine is not None:
                try:
                    outcome = compare.score_submission(challenge, load_data(mine.getvalue(), mine.name))
                    if outcome["percent_of_app"] is not None:
                        st.metric(f"Your {outcome['headline']} as a share of the app's",
                                  f"{outcome['percent_of_app']}%")
                    st.dataframe(pd.DataFrame(outcome["table"]), hide_index=True, width="stretch")
                    note = f"App model: {outcome['app_model']}. Scored on {outcome['test_rows']} hidden rows."
                    if "agreement" in outcome:
                        note += f" Your predictions agree with the app's on {outcome['agreement']}%."
                    st.caption(note)
                except Exception as error:
                    st.error(str(error))
    with cleaning_part:
        st.write(f"Upload your cleaned version of **{name}**.")
        cleaned_file = st.file_uploader("Your cleaned data", key="my_cleaned",
                                        type=["csv", "tsv", "txt", "xlsx", "xls", "json", "parquet"])
        if cleaned_file is not None:
            try:
                outcome = compare.compare_cleaning(raw, load_data(cleaned_file.getvalue(), cleaned_file.name))
                tiles = st.columns(4)
                tiles[0].metric("Your cleaning score", f"{outcome['your_score']}%")
                tiles[1].metric("App cleaning score", f"{outcome['app_score']}%")
                tiles[2].metric("Rows you kept", f"{outcome['rows_kept']}%")
                tiles[3].metric("Columns you kept", f"{outcome['columns_kept']}%")
                st.dataframe(pd.DataFrame(outcome["table"]), hide_index=True, width="stretch")
                st.caption("Deleting rows also removes their problems, so read the score with 'Rows you kept'.")
            except Exception as error:
                st.error(str(error))
    with analysis_part:
        if not result:
            st.info("Run the full analysis first.")
        else:
            analysed = st.multiselect("Columns you examined", list(raw.columns))
            st.write("Tick the findings you also discovered:")
            found = [text for i, text in enumerate(result.insights) if st.checkbox(text, key=f"found-{i}")]
            outcome = compare.analysis_coverage(raw, analysed, result.insights, found)
            first, second = st.columns(2)
            first.metric("Columns covered", f"{outcome['columns']}%")
            second.metric("Findings matched", f"{outcome['findings']}%")
            if outcome["not_examined"]:
                st.caption("Not examined yet: " + ", ".join(outcome["not_examined"]))
            st.caption("A self-assessment: it relies on what you tick.")

with chat:
    key = api_key or os.getenv("ANTHROPIC_API_KEY")
    mode = "claude" if key else "offline"
    data = result.cleaned if result else cleaning.apply_recipe(raw, cleaning.suggest_recipe(raw))[0]
    hidden = list(privacy.find_personal_data(data)) if key else []
    if hidden:
        data = data.drop(columns=hidden)
        st.caption("Privacy shield: not shared with the AI: " + ", ".join(hidden))
    st.caption("Claude is connected. Column summaries and query results are sent to the Anthropic API."
               if key else "Offline mode: simple questions only. Add an API key in the sidebar for the AI analyst.")
    if "assistant" not in st.session_state or st.session_state.get("assistant_mode") != (mode, key):
        try:
            st.session_state.assistant = ClaudeAssistant(data, key) if key else OfflineAssistant(data)
        except ImportError:
            st.warning("Install the SDK to enable the AI chat:  pip install anthropic")
            st.session_state.assistant = OfflineAssistant(data)
        st.session_state.assistant_mode = (mode, key)

    history = st.session_state.setdefault("chat", [])
    with st.form("ask", clear_on_submit=True):
        question = st.text_input("Your question", placeholder="average monthly_charges by contract")
        asked = st.form_submit_button("Ask")
    if asked and question.strip():
        try:
            with st.spinner("Analysing..."):
                answer, figures = st.session_state.assistant.ask(question)
        except Exception as error:
            answer, figures = f"⚠️ {error}", []
        history.append((question, answer, figures))
    for turn, (question, answer, figures) in reversed(list(enumerate(history))):
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            st.markdown(answer)
            for index, figure in enumerate(figures):
                show(figure, f"chat-{turn}-{index}")

with automate:
    st.subheader("Repeat this on every new file")
    if not result:
        st.info("Run the full analysis to get a reusable cleaning recipe.")
    else:
        st.download_button("⬇️ recipe.json", json.dumps(result.recipe, indent=2, ensure_ascii=False),
                           "recipe.json", "application/json")
        flag = f' --target "{result.model.target}"' if result.model else " --target none"
        st.markdown("Run one file:")
        st.code(f"python -m datapilot run data.csv --recipe recipe.json{flag}", language="bash")
        st.markdown("Watch a folder and process whatever arrives:")
        st.code(f"python -m datapilot watch inbox --recipe recipe.json{flag}", language="bash")
        st.json(result.recipe, expanded=False)
