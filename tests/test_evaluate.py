"""Hand-calculated evidence-group cases, independent of BM25 scores."""

import pytest

from ragbench.chunking import Chunk, SourceRange
from ragbench.evaluate import averages, compare, grade
from ragbench.schemas import Passage, Question


def question():
    return Question.model_validate({
        "id": "route", "family_id": "route", "corpus_version": "demo",
        "split": "dev", "category": "factual", "tags": [],
        "question": "Which depot serves the east and how long does it take?",
        "answerable": True, "expected_answer": {"text": "Harbor, 20 minutes."},
        "evidence_groups": [
            {"fact": "depot", "any_of": ["a", "alt"]},
            {"fact": "duration", "any_of": ["b"]},
        ],
        "review": {"status": "draft", "date": None, "reviewer": None, "notes": ""},
    })


PASSAGES = {
    key: Passage(id=key, document_id="guide", block_id=key, start=2, end=8,
                 span_sha256="0" * 64)
    for key in ("a", "alt", "b")
}


def chunk(name, *blocks, start=0, end=10):
    return Chunk(name, "", 180, tuple(SourceRange(key, start, end) for key in blocks))


def test_partial_credit_alternatives_overlap_and_last_rank():
    hits = [chunk("x"), chunk("y", "alt"), chunk("z", "a"), chunk("w"), chunk("v", "b")]
    row = grade(question(), hits, PASSAGES)
    assert row["first_ranks"] == {"depot": 2, "duration": 5}
    assert row["metrics"] == {
        "Recall@1": 0, "Hit@1": 0, "Complete@1": 0,
        "Recall@3": 0.5, "Hit@3": 1, "Complete@3": 0,
        "Recall@5": 1, "Hit@5": 1, "Complete@5": 1,
        "MRR@5": 0.5, "Recall@20": 1, "Recall@900tokens": 1,
    }


def test_facts_in_one_chunk_and_split_evidence():
    both = chunk("both", "a", "b", start=2, end=8)
    assert grade(question(), [both], PASSAGES)["metrics"]["Complete@1"] == 1
    split = [chunk("left", "a", end=7), chunk("right", "a", start=3)]
    assert grade(question(), split, PASSAGES)["metrics"]["Recall@5"] == 0
    assert not any(grade(question(), [], PASSAGES)["metrics"].values())


def test_hit_beyond_budget_and_mrr_cutoff():
    ranked = [chunk(str(i)) for i in range(5)] + [chunk("late", "b")]
    row = grade(question(), ranked, PASSAGES)
    assert row["budget_tokens"] == 900
    assert row["metrics"]["Recall@900tokens"] == row["metrics"]["MRR@5"] == 0
    assert row["metrics"]["Recall@20"] == 0.5


def test_comparison_identifies_removed_hit_and_excludes_negatives():
    q = question()
    negative = q.model_copy(update={"answerable": False, "evidence_groups": []})
    ranked = [chunk("one", "a"), chunk("two", "b")]
    good = grade(q, ranked, PASSAGES)
    before = {"route": good, "other": good, "absent": grade(negative, ranked, PASSAGES)}
    after = {**before, "route": grade(q, ranked[:-1], PASSAGES)}
    delta = compare(before, after)
    assert {key for key in delta if delta[key]["Recall@5"] < 0} == {"route"}
    assert delta["route"]["Recall@5"] == -0.5
    assert averages(after)["Recall@5"] == 0.75
    assert "absent" not in delta
    with pytest.raises(ValueError, match="No answerable"):
        averages({"absent": None})
    with pytest.raises(ValueError, match="different question sets"):
        compare(before, {"route": good})
