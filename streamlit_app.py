"""A read-only workspace for inspecting v1 development reports."""

from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import streamlit as st

from ragbench import dashboard_data as db

ROOT = Path(__file__).resolve().parent
DATA, RUNS = ROOT / "data", ROOT / "runs"
NAMES = db.METHODS
COLORS = {"bm25": "#345FCE", "dense": "#D08532", "hybrid": "#9160CE", "reranked": "#008676"}
CUTOFFS = [1, 3, 5, 20]
PUBLISHED = "Published v1"


def table(rows, alt):
    st.table(rows, hide_index=True, border="horizontal", alt=alt)


def pretty(name):
    return name.replace("_", " ").capitalize()


def pct(value):
    return str((Decimal(str(value)) * 100).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)) + "%"


def run_name(name):
    if name == PUBLISHED:
        return name
    try:
        stamp = datetime.strptime(name.split("-")[-1], "%Y%m%dT%H%M%S%fZ")
        return stamp.strftime("%d %b %Y · %H:%M:%S")
    except ValueError:
        return name


def bars(values, colors, alt, *, percent=True):
    chart = {
        "animation": False,
        "grid": {"left": 5, "right": 64, "top": 8, "bottom": 6, "containLabel": True},
        "xAxis": {"type": "value", "max": 100 if percent else 1, "show": False},
        "yAxis": {"type": "category", "inverse": True, "data": list(values),
                  "axisTick": {"show": False}, "axisLine": {"show": False},
                  "axisLabel": {"color": "#354961", "fontSize": 12, "margin": 12}},
        "series": [{"type": "bar", "barWidth": 16, "showBackground": True,
                    "backgroundStyle": {"color": "#EDF2F6", "borderRadius": 5},
                    "label": {"show": True, "position": "right", "color": "#20364C",
                              "fontWeight": 600, "distance": 8, "formatter": "{c}%" if percent else "{c}"},
                    "data": [{"value": float(pct(v)[:-1] if percent else f"{v:.3f}"),
                              "itemStyle": {"color": color, "borderRadius": 5}}
                             for v, color in zip(values.values(), colors, strict=True)]}],
    }
    st.echarts_chart(chart, height=50 * len(values) + 24, alt=alt)


def recall_curve(report, ids):
    points = [db.aggregate(report, ids, k) for k in CUTOFFS]
    series = []
    for m in report:
        series.append({"name": NAMES[m], "type": "bar", "barMaxWidth": 18,
                       "itemStyle": {"borderRadius": [4, 4, 0, 0]}, "color": COLORS[m],
                       "data": [float(pct(row[m]["Recall"])[:-1]) for row in points]})
    st.echarts_chart({
        "animation": False,
        "grid": {"top": 16, "left": 48, "right": 28, "bottom": 68},
        "legend": {"bottom": 0, "type": "scroll", "itemWidth": 18, "itemHeight": 9},
        "tooltip": {"trigger": "axis", "confine": True},
        "xAxis": {"type": "category", "data": [f"Top {k}" for k in CUTOFFS]},
        "yAxis": {"type": "value", "min": 0, "max": 100, "interval": 25,
                  "axisLabel": {"formatter": "{value}%"}, "splitLine": {"lineStyle": {"color": "#E5EBF1"}}},
        "series": series,
    }, height=250, alt="Mean evidence recall for the first 1, 3, 5 and 20 results. "
                       "Use the legend to isolate any method.")


def scores_table(results, cutoff):
    table([{"Method": NAMES[m], **{f"{k}@{cutoff}": f"{v:.3f}" if k == "MRR" else pct(v)
                                  for k, v in row.items()}} for m, row in results.items()],
          "Fact recall, any hit, complete coverage and mean reciprocal rank by method")


def reference(q):
    ref = q.expected_answer
    if ref is None:
        return "Abstain. The documents do not establish this fact."
    if hasattr(ref, "text"):
        return ref.text
    return f"{ref.value:g} {ref.unit} · {ref.period} · tolerance ±{ref.tolerance:g}"


def overview(report, questions):
    ids = [k for k, q in questions.items() if q.answerable]
    results = db.aggregate(report, ids, 5)
    st.title("Benchmark overview")
    st.caption(f"{len(report)} retrieval methods  ·  {len(ids)} answerable questions  ·  180-token windows")
    best = max(results, key=lambda m: results[m]["MRR"])
    top = results[best]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge("Highest MRR@5", icon=":material/leaderboard:", color="green")
        st.markdown(f"**{NAMES[best]}**")
        st.caption("Compared with BM25")
    for col, (label, key, tip) in zip(st.columns(4), [
        ("Evidence recall", "Recall", "Average fraction of required facts retrieved."),
        ("First match · MRR", "MRR", "Average reciprocal rank of the earliest hit. Misses score zero."),
        ("Complete coverage", "Complete", "Share of questions with every required fact."),
        ("Hit rate", "Hit", "Share of questions with at least one fact retrieved."),
    ]):
        diff = top[key] - results["bm25"][key]
        value = f"{top[key]:.3f}" if key == "MRR" else pct(top[key])
        delta = f"{diff:+.3f}" if key == "MRR" else f"{diff*100:+.2f} pp"
        col.metric(label + " @5", value, delta if diff else "Tied with BM25",
                   delta_color="normal" if diff else "off", delta_arrow="auto" if diff else "off",
                   border=True, help=tip)
    left, right = st.columns([1.25, 1])
    with left, st.card("Evidence coverage", icon=":material/bar_chart:",
                       caption="Recall as more results are included"):
        recall_curve(report, ids)
    with right, st.card("Ranking quality", icon=":material/sort:",
                        caption="MRR@5 · higher means an earlier first match"):
        order = sorted(results, key=lambda m: results[m]["MRR"], reverse=True)
        bars({NAMES[m]: results[m]["MRR"] for m in order}, [COLORS[m] for m in order],
             "First-match scores ordered from highest to lowest", percent=False)
    with st.card("Method comparison", icon=":material/table_rows:",
                 caption="Top five results · each answerable question has equal weight"):
        scores_table(results, 5)
        if "reranked" in results:
            gain = results["reranked"]["Recall"] - results["hybrid"]["Recall"]
            st.markdown(f"**{gain*100:+.3f} percentage points** in recall after reranking hybrid results. "
                        "This measures retrieved evidence, not generated answer accuracy.")


def retrieval(report, questions):
    st.title("Retrieval performance")
    st.caption("Compare all methods on the same questions and evidence labels.")
    left, right = st.columns([2, 3])
    cutoff = left.segmented_control("Results per query", CUTOFFS, default=5, required=True,
                                    key="cutoff", width="stretch")
    category = right.selectbox("Question category", ["All"] + sorted(
        {q.category for q in questions.values() if q.answerable}), format_func=pretty, key="category")
    ids = [k for k, q in questions.items() if q.answerable and category in ("All", q.category)]
    results = db.aggregate(report, ids, cutoff)
    a, b = st.columns(2)
    for col, key, label in ((a, "Recall", "Required facts found"), (b, "Complete", "All facts found")):
        with col, st.card(label, caption=f"{key}@{cutoff} · {len(ids)} questions"):
            bars({NAMES[m]: row[key] for m, row in results.items()}, [COLORS[m] for m in report],
                 f"{key} for {len(ids)} selected questions")
    scores_table(results, cutoff)
    with st.expander("CPU timing across the full development set"):
        table([{"Stage": "Reranker only" if m == "reranked" else NAMES[m],
                **{k + " (ms)": f"{v:,.3f}" for k, v in arm["ms"].items()}}
               for m, arm in report.items()], "Median and 95th percentile warm times")
        st.caption("Five passes over all 20 questions. Add reranking time to hybrid retrieval. "
                   "Other CPU activity affected these measurements.")


def windows(rows):
    st.title("Chunk size comparison")
    st.caption("BM25 · 30-token prose overlap · 16 answerable development questions")
    for col, metric, title in zip(st.columns(2), ("Recall@5", "Recall@900tokens"),
                                  ("Five results", "900-token budget")):
        with col, st.card(title, caption="Mean evidence recall"):
            bars({f"{size} tokens": r[metric] for size, r in rows.items()}, ["#345FCE", "#008676"],
                 f"Window size comparison at {title}")
            diff = rows["180"][metric] - rows["120"][metric]
            st.badge(f"{diff*100:+.3f} pp at 180 tokens" if diff else "Equal recall",
                     color="green" if diff >= 0 else "orange")
    with st.card("Window details", icon=":material/view_agenda:"):
        table([{"Tokens": size, "Chunks": r["chunks"], "Recall@1": pct(r["Recall@1"]),
                "Recall@5": pct(r["Recall@5"]), "MRR@5": f"{r['MRR@5']:.3f}",
                "Recall@900 tokens": pct(r["Recall@900tokens"])} for size, r in rows.items()],
              "BM25 scores and index sizes for both window lengths")
        st.write("Five short windows carry up to 600 tokens. Five long windows carry up to 900. "
                 "A shared 900-token budget lets the shorter windows include more results.")


def choose(questions, default):
    keys = list(questions)
    key = st.selectbox("Development question", keys, index=keys.index(default),
                       format_func=lambda k: f"{k}  ·  {questions[k].question}", key="question_" + default)
    q = questions[key]
    with st.container(border=True):
        with st.container(horizontal=True):
            st.badge(key.upper(), color="green")
            st.badge(pretty(q.category), color="blue")
        st.subheader(q.question, anchor=False)
        st.caption("Reference answer")
        st.text(reference(q))
    return key, q


def explorer(report, questions, folder):
    st.title("Question explorer")
    key, q = choose(questions, "q038")
    if q.answerable:
        with st.card("First matching rank", caption="A rank of 1–5 reaches the top five. Miss means absent from the top 20."):
            table([{"Required fact": group.fact, **{
                NAMES[m]: str(arm["ranks"][key][i] or "Miss") for m, arm in report.items()}}
                   for i, group in enumerate(q.evidence_groups)],
                  "First position that contains each complete evidence span")
    else:
        st.info("This question tests abstention. It has no required evidence ranks.")
    if not folder:
        st.caption("Select a local retrieval run to inspect passage text.")
        return
    method = st.segmented_control("Retrieved passages", list(report), format_func=NAMES.__getitem__,
                                  required=True, default="bm25", key="passages")
    chunks = {c["id"]: c for c in db.read(folder / "chunks.json")}
    hits = db.read(folder / method / "rankings.json")[key]
    for n, hit in enumerate(hits, 1):
        chunk = chunks[hit["chunk_id"]]
        matched = q.answerable and n in report[method]["ranks"][key]
        with st.expander(f"{n} · {chunk['id']}" + (" · First evidence match" if matched else "")):
            st.text(chunk["text"])
            st.caption(f"{chunk['tokens']} tokens · Raw score {hit['score']:.5f}")

def evaluation(questions, folder):
    st.title("Answer evaluation")
    st.caption("Compare model outputs and inspect the judge’s decisions. Automated grades need human review.")
    available = [m for m in ("reranked", "hybrid") if folder and
                 (folder / f"answers-{m}" / "manifest.json").is_file()]
    if not available:
        if not folder:
            with st.card("Published run", caption="BM25 and reranked hybrid · 20 questions per method"):
                table([{"Method": NAMES[m], "Valid outputs": "19 / 20", "Failed": "q039",
                        "Answered despite missing evidence": "4 / 4"} for m in ("bm25", "reranked")],
                      "Both methods answered all four unanswerable questions and failed on q039")
        st.info("Select a local run with generated answers to inspect text, citations and individual grades.")
        return
    challenger = st.selectbox("Compare BM25 with", available, format_func=NAMES.__getitem__)
    outputs, scores, rubric = db.answers(folder, challenger, questions)
    methods = ["bm25", challenger]
    negatives = sum(not q.answerable for q in questions.values())
    with st.card("Run coverage", caption=f"{rubric or 'No matching rubric'} · {len(questions)} questions per method"):
        rows = []
        for m in methods:
            arm = outputs.get(m, {})
            failed = sum("error" in a for a in arm.values())
            false_answers = sum(not questions[k].answerable and a.get("output", {}).get("abstain") is False
                                for k, a in arm.items())
            graded = sum(any(v is not None for v in r["metrics"].values()) for r in scores.get(m, {}).values())
            rows.append({"Method": NAMES[m], "Valid": len(arm) - failed, "Failed": failed,
                         "Pending generation": len(questions) - len(arm),
                         "False answers": f"{false_answers} / {negatives}", "Any grade": graded})
        table(rows, "Generation failures, unanswerable questions answered and grading coverage")
        st.caption("False answers count responses to unanswerable questions. Any grade means at least one score is present.")
    key, q = choose(questions, "q001")
    for col, m in zip(st.columns(2), methods):
        row = outputs.get(m, {}).get(key)
        with col, st.card(NAMES[m]):
            if not row:
                st.info("Generation pending")
                continue
            if "error" in row:
                st.error(f"Generation failed · {row['error']}")
                continue
            answer = row["output"]
            st.text("Abstained" if answer["abstain"] else answer["answer"])
            grade = scores.get(m, {}).get(key)
            if not q.answerable:
                if answer["abstain"]:
                    st.success("Correct abstention")
                else:
                    st.warning("False answer. This question requires abstention.")
            elif not grade:
                st.badge("Grading pending", color="gray")
            if grade:
                notes = db.review_notes(q, row, grade)
                for note in notes:
                    st.warning(note)
                with st.expander("Original judge scores", expanded=bool(q.answerable and not notes)):
                    for name, value in grade["metrics"].items():
                        st.write(name.title(), "Unavailable" if value is None else f"{value:.1%}")
                    if grade.get("errors"):
                        st.caption("Missing judgments · " + ", ".join(grade["errors"]))
                    if grade.get("points"):
                        for i, fact in enumerate(q.evidence_groups, 1):
                            covered = grade["points"].get(f"point_{i}")
                            if covered is not None:
                                st.text(f"{'Credited' if covered else 'Not credited'} · {fact.fact}")
                    for c in grade.get("claims", []):
                        st.text(f"{c['status'].title()} · {c['text']}")
            with st.expander("Citations and supplied passages"):
                st.text("Cited passages " + str(answer["citations"]))
                st.text(row["context"])


def main():
    st.set_page_config(layout="wide", page_icon=":material/query_stats:")
    st.logo(str(ROOT / ".streamlit/brand.svg"), size="large",
            icon_image=str(ROOT / ".streamlit/icon.svg"))
    questions = db.labels(DATA)
    snapshot = db.published(ROOT / "reports/dashboard-v1.json", DATA, questions)
    pages = [
        ("Overview", "overview", "space_dashboard", "Compare performance across all methods."),
        ("Retrieval", "retrieval", "manage_search", "Filter by category and result count."),
        ("Chunking", "chunking", "view_agenda", "Compare BM25 with two window sizes."),
        ("Question explorer", "questions", "find_in_page", "Locate the first match for each fact."),
        ("Answer evaluation", "answers", "fact_check", "Inspect generated text and missing grades."),
    ]

    def render():
        if current.title == "Chunking":
            windows(snapshot["windows"] if not folder else db.chunking(folder, DATA))
            return
        report = db.retrieval(folder, DATA, questions) if folder else snapshot["methods"]
        if current.title == "Question explorer":
            explorer(report, questions, folder)
        elif current.title == "Answer evaluation":
            evaluation(questions, folder)
        elif current.title == "Retrieval":
            retrieval(report, questions)
        else:
            overview(report, questions)

    links = [st.Page(render, title=title, icon=f":material/{icon}:", url_path=slug,
                     default=slug == "overview", help=hint)
             for title, slug, icon, hint in pages]
    current = st.navigation({"Benchmark": links[:3], "Inspect": links[3:]})
    with st.sidebar:
        is_window = current.title == "Chunking"
        prefix = "dev" if is_window else "retrieval"
        runs = sorted((p.parent.name for p in RUNS.glob(f"{prefix}-*/manifest.json")), reverse=True)
        source = st.selectbox("BM25 comparison" if is_window else "Retrieval run",
                              runs + [PUBLISHED], format_func=run_name, key=prefix + "_run")
        folder = RUNS / source if source in runs else None
        st.caption("Local report · UTC" if folder else "Published snapshot")
        st.divider()
        st.markdown("**Swiggy corpus · v1**")
        counts = db.read(DATA / "gold/v1/splits.json")["splits"]
        docs = len(db.read(DATA / "manifest.json")["documents"])
        st.caption(f"{docs} documents · {sum(map(len, counts.values()))} golden questions")
        for name, keys in counts.items():
            st.markdown(f"{'Development' if name == 'dev' else pretty(name)}  **{len(keys)}**")
        st.caption("Only development questions appear in this dashboard.")
    current.run()


if __name__ == "__main__":
    try:
        main()
    except db.INVALID as exc:
        st.error(f"Cannot verify this report ({type(exc).__name__}). Check the files or select Published v1.")
