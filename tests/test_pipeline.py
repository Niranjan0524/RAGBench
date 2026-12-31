import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from ragbench import answer_eval as ae
from ragbench import generate, regression, rerank
from ragbench.gold import load_labels
from ragbench.schemas import NumericAnswer

BASE = Path("baselines/bm25-v1")


def test_detect_real_fixture_loss():
    fixture = runpy.run_path("scripts/fixture_gate.py")
    hits = fixture["retrieve"]()
    before = fixture["grades"](hits)
    assert all(row["metrics"]["Complete@5"] == 1 for row in before.values())
    hits["both"].remove("table0")
    status, report = regression.compare(before, fixture["grades"](hits),
                                        {k: "cross_document" if k == "both" else "factual" for k in hits},
                                        {k: {"fixture"} for k in hits})
    assert status == 1 and "both lost fact 1" in report


def test_answer_schema_constrains_citations():
    yes, no = generate.answer_schema(2)["oneOf"]
    assert yes["properties"]["citations"]["items"]["enum"] == [1, 2]
    assert no["properties"]["citations"]["const"] == []
    assert no["properties"]["abstain"]["const"] is True


def test_cross_encoder_reorders_same_pool_and_breaks_ties():
    chunks = {k: SimpleNamespace(text=k) for k in "bac"}
    hits = [{"chunk_id": k} for k in chunks]
    ranked = rerank.rescore("q", hits, chunks, lambda q, text: int(text == "c"))
    assert [h["chunk_id"] for h in ranked] == list("cab")
    for bad in (hits*2, [{"chunk_id": "other"}]):
        with pytest.raises(ValueError):
            rerank.rescore("q", bad, chunks, lambda *_: 1)
    with pytest.raises(ValueError):
        rerank.rescore("q", hits, chunks, lambda *_: float("nan"))


def test_generation_contract():
    tok = SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=text.split()))
    chunks = {k: SimpleNamespace(id=k, text="word " * 460) for k in "ab"}
    hits = [{"chunk_id": k} for k in chunks]

    def timeout(*args):
        raise TimeoutError()

    row = generate.generate_one("question", hits, chunks, tok, timeout)
    assert row["ids"] == ["a"] and row["error"] == "TimeoutError"
    assert generate.generate_one("q", [], chunks, tok, timeout)["output"]["abstain"]
    for answer, cites, abstain in [("x", [2], False), ("x", [], True), ("", [1], False)]:
        with pytest.raises(ValueError):
            generate.validate(generate.Answer(answer=answer, citations=cites, abstain=abstain), 1)
    with pytest.raises(ValueError):
        generate.Answer.model_validate_json("not JSON")


@pytest.mark.parametrize("text,ok", [("−1.1% March 2026", True), ("1.1% March 2026", False),
                                      ("-1.1% April 2026", False), ("-1.1 March 2026", False)])
def test_numeric(text, ok):
    assert ae.numeric(NumericAnswer(value=-1.1, unit="percent", period="March 2026"), text) == ok


@pytest.mark.parametrize("answer,direct,supported,expected", [
    ("2014", True, False, [1, 0, 1]), ("2015", True, False, [0, 0, 1]),
    ("Red apples", False, True, [0, 1, 0]),
])
def test_blinded_dimensions(answer, direct, supported, expected):
    q = next(q for q in load_labels(Path("data"), expanded=True)[1] if q.id == "q004")

    def judge(system, prompt, schema):
        data = json.loads(prompt)
        if schema is ae.Relevance:
            assert set(data) == {"answer", "question"}
            return schema(direct=direct), {}
        assert set(data) == {"answer", "context"}
        return schema(claims=[ae.Claim(text=answer, status="supported" if supported else "unsupported",
                                       evidence=[1] if supported else [])]), {}

    row = {"coverage": 0, "output": {"abstain": False, "answer": answer, "citations": [1]},
           "context": "[1] Red apples", "ids": ["one"]}
    scores = ae.score(q, row, judge)
    assert list(scores["metrics"].values()) == expected
    assert scores["citation_issue"] != supported


def test_judge_cannot_replace_a_wrong_year_with_the_source_year():
    context = {"context": "[1] Founded in 2014.", "ids": ["a"]}
    hallucinated = ae.Claim(text="Founded in 2014", status="supported", evidence=[1])
    assert ae.check_claims([hallucinated], "2015", context)[0].status == "unsupported"
    with pytest.raises(ValueError):
        ae.check_claims([hallucinated], "Founded in 2015", context)


def test_verbatim_support_requires_a_whole_sentence():
    row = {"context": "[1] No. Cats are mammals. Dogs are not cats.", "ids": ["a"]}
    assert ae.check_claims([], "Cats are mammals.", row)[0].evidence == [1]
    assert ae.check_claims([], "cats.", row) == []


def test_paired_denominators_keep_errors_separate_from_abstentions():
    questions = {"pos": SimpleNamespace(answerable=True), "neg": SimpleNamespace(answerable=False)}
    rows = {k: ae.score(q, {"coverage": None}, None) for k, q in questions.items()}
    other = {k: ae.score(q, {"coverage": None, "output": {"abstain": True}}, None)
             for k, q in questions.items()}
    report = ae.summary(questions, {"a": rows, "b": other})
    assert report["a"]["errors"]["generation"] == 2
    assert report["a"]["abstained_positives"] == 0
    assert report["b"]["abstained_positives"] == 1
    assert report["b"]["correctness"] == {"paired": 0, "missing": 0, "mean": None}
    assert "N/A" in ae.advisory(report, {"rubric": "test", "model": "fake"}, False)


@pytest.mark.parametrize("loss,category,code", [(0, "factual", 0), (.05, "factual", 0),
                                                 (.05001, "factual", 1), (.01, "cross_document", 1)])
def test_policy(loss, category, code):
    def grades(d):
        return {"q": {"metrics": {"Recall@5": 1-d, "MRR@5": 1, "Complete@5": int(not d)},
                      "first_ranks": {"fact": None if d else 1}}}
    status, report = regression.compare(grades(0), grades(loss), {"q": category}, {"q": {"s"}})
    assert status == code
    assert ("lost fact 1" in report) == bool(loss)


def test_gate_replays_and_rejects_changed_corpus(tmp_path, capsys):
    assert regression.main([str(BASE)]) == 0
    manifest = json.loads((BASE / "manifest.json").read_bytes())
    manifest["corpus"]["version"] = "other"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert regression.main([str(tmp_path)]) == 2
    assert "INVALID" in capsys.readouterr().out
