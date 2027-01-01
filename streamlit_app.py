"""Read-only RAGBench dashboard. Run from the repository root."""

from pathlib import Path

import streamlit as st

from ragbench import dashboard_data as db

ROOT = Path(__file__).resolve().parent
DATA, RUNS = ROOT / "data", ROOT / "runs"
NAMES = db.METHODS
COLORS = ["#3767D6", "#9074D9", "#259DA5", "#13805E"]
PAGES = ["Overview", "Retrieval", "Chunking", "Question explorer", "Answer evaluation"]


def table(rows, alt):
    st.dataframe(rows, hide_index=True, alt=alt)


def bars(values, alt):
    st.echarts_chart({
        "grid": {"left": 130, "right": 66, "top": 6, "bottom": 26},
        "xAxis": {"type": "value", "max": 100, "interval": 25, "axisLabel": {"formatter": "{value}%"}},
        "yAxis": {"type": "category", "inverse": True, "data": list(values)},
        "series": [{"type": "bar", "barWidth": 22,
                    "label": {"show": True, "position": "right", "formatter": "{c}%"},
                    "data": [{"value": float(f"{v*100:.2f}"), "itemStyle": {
                        "color": COLORS[i], "borderRadius": [0, 5, 5, 0]}}
                             for i, v in enumerate(values.values())]}],
    }, height=52 * len(values) + 42, alt=alt)


def reference(q):
    ref = q.expected_answer
    if ref is None:
        return "Abstain. The documents do not establish this fact."
    if hasattr(ref, "text"):
        return ref.text
    return f"{ref.value:g} {ref.unit} · {ref.period} · tolerance ±{ref.tolerance:g}"


def overview(report, questions):
    splits = db.read(DATA / "gold/v1/splits.json")["splits"]
    ids = [k for k, q in questions.items() if q.answerable]
    results = db.aggregate(report, ids, 5)
    stats = [("Source documents", len(db.read(DATA / "manifest.json")["documents"])),
             ("Golden questions", sum(map(len, splits.values()))),
             ("Development questions", len(questions)), ("Retrieval methods", len(report))]
    for col, (name, value) in zip(st.columns(4), stats):
        col.metric(name, value, border=True)
    left, right = st.columns([3, 2])
    with left, st.card("Evidence recall at five", icon=":material/bar_chart:",
                       caption=f"{len(ids)} answerable questions · 180-token windows"):
        bars({NAMES[m]: row["Recall"] for m, row in results.items()},
             "Mean fraction of required facts found in the first five results by method")
    with right, st.card("First relevant result", icon=":material/target:",
                        caption="Higher MRR means earlier matches"):
        table([{"Method": NAMES[m], "MRR@5": f"{row['MRR']:.3f}",
                "Complete@5": f"{row['Complete']:.2%}"} for m, row in results.items()],
              "First-hit ranking and complete fact coverage by retrieval method")
    if "reranked" in results:
        gain = results["reranked"]["Recall"] - results["hybrid"]["Recall"]
        st.info(f"Reranking changed hybrid Recall@5 by **{gain*100:+.3f} percentage points**. "
                "Open the question explorer to see which facts moved across the cutoff.")
    with st.expander("How to read these results"):
        st.write("Recall measures the fraction of required facts retrieved. Complete requires every fact. "
                 "Hit requires any fact. MRR averages the reciprocal rank of the first match, "
                 "with zero for misses. Each answerable question contributes equally.")
        st.write("Unanswerable questions are evaluated through abstention. "
                 "The regression and private holdout splits are excluded.")


def retrieval(report, questions):
    left, right = st.columns([2, 3])
    cutoff = left.segmented_control("Top K", [1, 3, 5, 20], default=5, required=True)
    category = right.selectbox("Question category", ["All"] + sorted(
        {q.category for q in questions.values() if q.answerable}))
    ids = [k for k, q in questions.items() if q.answerable and category in ("All", q.category)]
    results = db.aggregate(report, ids, cutoff)
    with st.card(f"Recall@{cutoff}", caption=f"{len(ids)} questions · {category}"):
        bars({NAMES[m]: r["Recall"] for m, r in results.items()}, "Fact coverage for the selected questions")
    table([{"Method": NAMES[m], **{f"{k}@{cutoff}": f"{v:.3f}" if k == "MRR" else f"{v:.2%}"
                                 for k, v in row.items()}} for m, row in results.items()],
          "Mean retrieval scores for the selected questions")
    with st.expander("CPU timing across all development questions"):
        table([{"Stage": "Reranker only" if m == "reranked" else NAMES[m],
                **{k + " (ms)": f"{v:,.3f}" for k, v in arm["ms"].items()}}
               for m, arm in report.items()], "Median and 95th percentile warm times")
        st.caption("Five passes over all 20 questions. Reranker time is additional to hybrid search. "
                   "Other CPU activity affected those measurements.")


def windows(snapshot):
    sources = sorted(RUNS.glob("dev-*/manifest.json"), reverse=True)
    selected = st.selectbox("BM25 comparison", ["Published v1"] + [p.parent.name for p in sources])
    rows = snapshot["windows"] if selected == "Published v1" else db.chunking(RUNS / selected, DATA)
    for col, metric, title in zip(st.columns(2), ("Recall@5", "Recall@900tokens"),
                                  ("Five results", "900-token budget")):
        with col, st.card(title, caption="Evidence recall · 30-token prose overlap"):
            bars({f"{size} tokens": r[metric] for size, r in rows.items()}, f"Window size comparison at {title}")
    table([{"Window": size, "Chunks": r["chunks"], "Recall@1": f"{r['Recall@1']:.2%}",
            "Recall@5": f"{r['Recall@5']:.2%}", "MRR@5": f"{r['MRR@5']:.3f}",
            "Recall@900": f"{r['Recall@900tokens']:.2%}"} for size, r in rows.items()],
          "BM25 scores and index sizes for both window lengths")
    st.caption("Five 120-token windows carry up to 600 tokens. Five 180-token windows carry up to 900. "
               "A shared token budget lets shorter windows contribute more results.")


def choose(questions, default):
    keys = list(questions)
    key = st.selectbox("Development question", keys, index=keys.index(default),
                       format_func=lambda k: f"{k}  ·  {questions[k].question}")
    q = questions[key]
    with st.card(q.question, caption=f"{key} · {q.category.replace('_', ' ')}"):
        st.write("**Reference answer**")
        st.text(reference(q))
    return key, q


def explorer(report, questions, folder):
    key, q = choose(questions, "q038")
    if q.answerable:
        st.subheader("First rank for each required fact")
        table([{"Required fact": group.fact, **{
            NAMES[m]: str(arm["ranks"][key][i] or "Miss") for m, arm in report.items()}}
               for i, group in enumerate(q.evidence_groups)],
              "First position that contains each complete evidence span")
        st.caption("Ranks 1–5 reach the top five. Miss means absent from the first 20 results.")
    else:
        st.info("This question tests abstention. It has no required evidence ranks.")
    if not folder:
        st.caption("Select a local retrieval run to inspect passage text.")
        return
    method = st.selectbox("Retrieved passages", list(report), format_func=NAMES.__getitem__)
    chunks = {c["id"]: c for c in db.read(folder / "chunks.json")}
    hits = db.read(folder / method / "rankings.json")[key]
    for n, hit in enumerate(hits, 1):
        chunk = chunks[hit["chunk_id"]]
        matched = q.answerable and n in report[method]["ranks"][key]
        with st.expander(f"{n} · {chunk['id']}" + (" · First evidence match" if matched else "")):
            st.text(chunk["text"])
            st.caption(f"{chunk['tokens']} tokens · Raw score {hit['score']:.5f}")


def evaluation(questions, folder):
    available = [m for m in ("reranked", "hybrid") if folder and
                 (folder / f"answers-{m}" / "manifest.json").is_file()]
    if not available:
        st.info("No local answer files for this selection. Generated text and grades stay on the machine "
                "that ran the models. Choose a local run with saved answers to inspect them.")
        st.caption("Published v1 observations")
        st.write("BM25 and reranked hybrid each returned 19 valid outputs for 20 questions. "
                 "Both answered all four unanswerable questions. Final answer accuracy is unverified.")
        st.code("uv run --no-sync python -m ragbench.generate RUN --challenger reranked\n"
                "uv run --no-sync python -m ragbench.answer_eval RUN --challenger reranked", language="shell")
        return
    challenger = st.selectbox("Compare BM25 with", available, format_func=NAMES.__getitem__)
    outputs, scores, rubric = db.answers(folder, challenger, questions)
    st.caption(f"Advisory grades · {rubric or 'No matching rubric'} · "
               "Pending means ungraded. A dash means the score is unavailable.")
    key, q = choose(questions, "q001")
    for col, m in zip(st.columns(2), ["bm25", challenger]):
        grades = scores.get(m, {})
        row = outputs.get(m, {}).get(key)
        with col, st.card(NAMES[m], caption=f"{len(grades)} of {len(questions)} evaluation records"):
            if not row:
                st.info("Generation pending")
                continue
            if "error" in row:
                st.error(f"Generation failed · {row['error']}")
                continue
            answer = row["output"]
            st.text("Abstained" if answer["abstain"] else answer["answer"])
            if not q.answerable and not answer["abstain"]:
                st.warning("Answered an unanswerable question")
            grade = grades.get(key)
            if grade:
                for name, value in grade["metrics"].items():
                    st.write(name.title(), "—" if value is None else f"{value:.0%}")
                if grade.get("citation_issue"):
                    st.warning("Citation mismatch detected")
                if grade.get("errors"):
                    st.caption("Missing judgments · " + ", ".join(grade["errors"]))
                for c in grade.get("claims", []):
                    st.text(f"{c['status'].title()} · {c['text']}")
            else:
                st.info("Grading pending")
            with st.expander("Citations and supplied passages"):
                st.text("Cited passages " + str(answer["citations"]))
                st.text(row["context"])


def main():
    st.set_page_config(page_title="RAGBench · Evaluation dashboard", layout="wide",
                       page_icon=":material/query_stats:")
    st.title(":material/query_stats: RAGBench")
    st.caption("Development benchmark   /   Swiggy corpus   /   v1")
    page = st.segmented_control("View", PAGES, default=PAGES[0], required=True,
                                label_visibility="collapsed", width="stretch")
    snapshot = db.read(ROOT / "reports/dashboard-v1.json")
    if snapshot["split_sha256"] != db.digest(DATA / "gold/v1/splits.json"):
        st.error("Published results do not match these labels.")
        return
    if page == "Chunking":
        windows(snapshot)
        return
    questions = db.labels(DATA)
    runs = sorted((p.parent.name for p in RUNS.glob("retrieval-*/manifest.json")), reverse=True)
    source = st.selectbox("Retrieval run", runs + ["Published v1"], key="retrieval_run", persist_state="session")
    folder = RUNS / source if source in runs else None
    report = db.retrieval(folder, DATA, questions) if folder else snapshot["methods"]
    if page == "Overview":
        overview(report, questions)
    elif page == "Retrieval":
        retrieval(report, questions)
    elif page == "Question explorer":
        explorer(report, questions, folder)
    else:
        evaluation(questions, folder)


if __name__ == "__main__":
    try:
        main()
    except db.INVALID as exc:
        st.error(f"Cannot load this report ({type(exc).__name__}). Check the run files or select Published v1.")
