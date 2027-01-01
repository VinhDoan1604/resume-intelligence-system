"""Metrics on examples worked out by hand, and a whole eval run with a fake API."""
import json

import numpy as np
import pytest

from src import config, embed, evaluate, extract, llm, metrics
from src.common import UserError


def content(**fields):
    return {**extract.empty_content(), **fields}


def school(**fields):
    return {"institution": "Red River University", "degree": "B.Sc.", "field_of_study": "Physics", "gpa": None,
            "start_date": "2020-09", "end_date": "2024-06", "is_current": False, "page": 1, **fields}


# --- extraction

@pytest.mark.parametrize("kind, predicted, gold, expected", [
    ("name", "AN VO", "An  Vo", (1, 0, 0)),
    ("name", "An Vu", "An Vo", (0, 1, 1)),  # wrong: counts against precision and recall
    ("name", "An Vo", None, (0, 1, 0)),
    ("name", None, "An Vo", (0, 0, 1)),
    ("name", None, None, (0, 0, 0)),
    ("phone", "0900 000 101", "+84 900-000-101", (1, 0, 0)),
    ("url", "https://www.example.com/a/", "example.com/a", (1, 0, 0)),
    ("start_date", "2020-05", "2020", (1, 0, 0)),  # the label has only the year
    ("start_date", "2020", "2020-05", (0, 1, 1)),
    ("is_current", False, False, (0, 0, 0)),  # "not current" is nothing to find
    ("is_current", False, True, (0, 0, 1)),
])
def test_compare_value(kind, predicted, gold, expected):
    assert metrics.compare_value(kind, predicted, gold) == expected


def test_skills_are_compared_as_a_set_with_synonyms():
    assert metrics.compare_set("skills", ["JS", "python", "Go"], ["JavaScript", "Python", "Rust", "C"]) == (2, 1, 2)


def test_entries_are_matched_and_compared_by_part():
    gold = content(name="An Vo", education=[school()])
    # One wrong part (gpa invented) in a matched entry: 5 right, 1 false positive.
    counts, differences = metrics.compare_resume(content(name="An Vo", education=[school(gpa="3.5")]), gold)
    assert counts["name"] == (1, 0, 0) and counts["education"] == (5, 1, 0)
    assert differences == [{"field": "education.gpa", "predicted": "3.5", "gold": None}]
    # Another school is not a match: every part is wrong on both sides.
    other = school(institution="Coral Bay Institute", degree="Diploma")
    assert metrics.compare_resume(content(education=[other]), gold)[0]["education"] == (0, 5, 5)


def test_precision_recall_f1():
    # tp 6, fp 2, fn 4: P = 6/8, R = 6/10, F1 = 12/18
    assert metrics.prf([(5, 1, 4), (1, 1, 0)]) == {
        "precision": 0.75, "recall": 0.6, "f1": 0.6667, "tp": 6, "fp": 2, "fn": 4}
    assert metrics.prf([])["f1"] is None


# --- retrieval and judge

def test_retrieval_metrics():
    chunks = [{"resume_id": r, "page": p, "text": t} for r, p, t in
              [("b", 1, "x"), ("a", 1, "Python"), ("a", 1, "GPA: 3.5"), ("a", 2, "Awards")]]
    sources = [{"resume_id": "a", "page": 1, "evidence": "GPA: 3.5"}, {"resume_id": "a", "page": 2, "evidence": "Awards"}]
    assert [metrics.page_recall(chunks, sources, k) for k in (1, 3, 4)] == [0, 0.5, 1]
    assert [metrics.evidence_recall(chunks, sources, k) for k in (2, 3, 4)] == [0, 0.5, 1]
    assert metrics.reciprocal_rank(chunks, sources) == 0.5
    assert metrics.reciprocal_rank(chunks[:1], sources) == 0


def test_kappa_and_percentile():
    # Observed agreement 3/4. By chance: 0.5 * 0.75 + 0.5 * 0.25 = 0.5. Kappa = 0.25 / 0.5.
    pairs = [("correct", "correct"), ("correct", "correct"), ("partial", "correct"), ("partial", "partial")]
    assert metrics.kappa(pairs) == 0.5
    assert metrics.kappa([("correct", "correct")]) is None
    assert metrics.percentile([4, 1, 3, 2], 50) == 2 and metrics.percentile([4, 1, 3, 2], 95) == 4


# --- the whole command

PAGES = {"a": "An Vo\nan@example.com\nSkills: Python, SQL\n" + "Search projects in Python. " * 3,
         "b": "Binh Le\nSkills: Java\n" + "Payment services in Java. " * 3}


@pytest.fixture
def labels(monkeypatch, tmp_path):
    """Two resumes, four questions and a fake API that counts its calls."""
    import pymupdf
    for name, text in PAGES.items():
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_textbox(page.rect + (40, 40, -40, -40), text)
        doc.save(tmp_path / f"{name}.pdf")
    folder = tmp_path / "labels"
    folder.mkdir()

    def question(number, kind, expected, *sources):
        return {"id": f"q{number}", "question": f"question {number}", "type": kind, "split": "test",
                "answerable": bool(sources), "expected_answer": expected,
                "sources": [{"resume_id": r, "page": 1, "evidence": e} for r, e in sources]}

    questions = [question(1, "single", "an@example.com", ("a", "an@example.com")),
                 question(2, "multi", "An and Binh", ("a", "Python"), ("b", "Java")),
                 question(3, "unanswerable", "not stated"),
                 question(4, "unanswerable", "not stated")]
    (folder / "qa_gold.jsonl").write_text("\n".join(map(json.dumps, questions)), encoding="utf-8")
    (folder / "ie_gold.json").write_text(
        json.dumps({"a": content(name="An Vo", email="an@example.com", skills=["Python", "SQL"])}), encoding="utf-8")
    (folder / "dataset.json").write_text(json.dumps({"as_of": "2027-01", "resumes_dir": str(tmp_path), "resumes": [
        {"resume_id": n, "file": f"{n}.pdf", "split": "test", "input_type": "text_pdf", "layout": "single"}
        for n in PAGES]}), encoding="utf-8")

    def respond(purpose, user):
        if purpose == "extract":
            return content(name="An Vo", skills=["Python"]) if "An Vo" in user else content(name="Binh Le")
        if purpose == "judge":
            return {"reason": "", "verdict": "partial" if "question 2" in user else "correct"}
        number = user.split("question ")[1][0]
        if purpose == "select":
            return {"scope": "single", "resume_ids": ["a"], "search_query": "Python"}
        if number == "4":
            raise llm.LLMError("cut off")
        quotes = [{"resume_id": "a", "page": 1, "quote": "an@example.com"}, {"resume_id": "b", "page": 1, "quote": "Java"}]
        return {"answerable": number != "3", "answer": "text", "citations": quotes}

    calls = []

    def fake(purpose, system, user, effort, schema, model):
        assert model == (config.JUDGE_MODEL if purpose == "judge" else config.LLM_MODEL)
        calls.append(purpose)
        if purpose == "extract":  # text and page images
            user = user[0]["text"]
        result = respond(purpose, user)
        entry = {"purpose": purpose, "item": getattr(llm._worker, "item", None), "model": "m", "input_tokens": 1000,
                 "cached_tokens": 0, "output_tokens": 100, "seconds": 1.5}
        llm.usage.append(entry)
        if getattr(llm._worker, "calls", None) is not None:
            llm._worker.calls.append(entry)
        return result

    monkeypatch.setattr(llm, "_call", fake)
    monkeypatch.setattr(llm, "usage", [])
    monkeypatch.setattr(embed, "_run_model", lambda texts: np.array([[t.count("Python"), t.count("Java"), 1] for t in texts]))
    monkeypatch.setattr(config, "EVAL_CACHE_DIR", tmp_path / "eval_cache")
    monkeypatch.setattr(config, "SELECT_EACH", False)
    for name in ("STATE_DIR", "DOCS_DIR", "EXTRACTED_PATH", "INDEX_PATH"):
        monkeypatch.setattr(config, name, tmp_path / "state" / name)
    return folder, calls


def run(folder, name, live=False):
    llm.usage.clear()
    assert evaluate.run(folder, folder.parent / name, live) == 0
    return json.loads((folder.parent / name).read_text(encoding="utf-8"))


def test_eval_computes_every_metric(labels):
    folder, _ = labels
    report = run(folder, "m.json")
    assert report["extraction"]["test"]["micro"] == {
        "precision": 1.0, "recall": 0.5, "f1": 0.6667, "tp": 2, "fp": 0, "fn": 2}  # email and SQL are missing
    assert report["retrieval"]["test"]["recall_at_1"] == 1 and report["retrieval"]["test"]["mrr"] == 1
    assert report["retrieval"]["test"]["candidate_selection"]["recall"] == {"value": 0.5, "count": 1, "total": 2}
    qa = report["qa"]["test"]
    assert qa["answer_correctness"] == {"value": 0.5, "count": 1, "total": 2} and qa["partial"] == 1
    # q1 cites a right and a wrong page, q2 two right ones, q3 is refused.
    assert qa["citation_accuracy"] == {"value": 0.75, "count": 3, "total": 4}
    # q4 failed with an error: that is not a correct refusal.
    assert qa["correct_refusal_rate"] == {"value": 0.5, "count": 1, "total": 2} and qa["system_errors"] == 1
    assert report["cost"]["questions"]["seconds_p50"] == 3.0
    assert not (folder.parent / "state").exists()


def test_saved_responses_are_replayed(labels, monkeypatch):
    folder, calls = labels
    first = run(folder, "first.json")
    calls.clear()
    second = run(folder, "second.json")
    assert calls == ["answer"]  # only the failed question is tried again
    for key in ("extraction", "retrieval", "qa", "cost"):
        assert first[key] == second[key]
    monkeypatch.setattr(evaluate, "JUDGE_PROMPT", "changed")
    calls.clear()
    run(folder, "third.json")
    assert sorted(calls) == ["answer", "judge", "judge"]  # a changed prompt needs new responses
    files = {p: p.read_bytes() for p in config.EVAL_CACHE_DIR.rglob("*.json")}
    calls.clear()
    report = run(folder, "live.json", live=True)
    assert report["run"]["api_calls_replayed"] == 0 and len(calls) > 9
    assert files == {p: p.read_bytes() for p in config.EVAL_CACHE_DIR.rglob("*.json")}


def test_experiments_use_saved_responses_unless_asked(labels, monkeypatch):
    folder, calls = labels
    changes = {"baseline": {}, "effort": {"ANSWER_EFFORT": "other"}}
    monkeypatch.setattr(evaluate, "EXPERIMENTS", changes)
    before = {name: getattr(config, name) for name in evaluate.BASELINE}
    assert run(folder, "a.json")["experiments"] is None  # nothing saved for them, and no extra calls
    llm.usage.clear()
    assert evaluate.run(folder, folder.parent / "b.json", experiments=True) == 0
    report = json.loads((folder.parent / "b.json").read_text(encoding="utf-8"))
    assert list(report["experiments"]) == ["baseline", "effort"]
    assert report["experiments"]["effort"]["settings"]["answer_effort"] == "other"
    assert report["experiments"]["effort"]["qa"]["test"]["answer_correctness"]["count"] == 1
    assert before == {name: getattr(config, name) for name in evaluate.BASELINE} and llm.saved_only is False


def test_missing_key_without_saved_responses_is_a_clear_error(labels, monkeypatch):
    def no_key(*args):
        raise llm.LLMFatalError("LLM_API_KEY is empty.")
    monkeypatch.setattr(llm, "_call", no_key)
    with pytest.raises(UserError, match="eval_cache"):
        evaluate.run(labels[0], labels[0].parent / "m.json")
    assert not (labels[0].parent / "m.json").exists()


@pytest.mark.parametrize("delimiter", [",", ";"])
def test_judge_is_compared_with_the_human(labels, delimiter):
    folder, _ = labels
    rows = [["id", "question", "expected", "answer", "human"], ["q1", "question 1", "x", "y", "correct"],
            ["q2", "question 2", "x", "y", "incorrect"], ["q3", "question 3", "x", "y", ""]]
    (folder / "judge_human.csv").write_text("\n".join(delimiter.join(r) for r in rows), encoding="utf-8-sig")
    check = run(folder, "m.json")["judge_check"]
    assert check["agreement"] == {"value": 0.5, "count": 1, "total": 2}
    assert [d["id"] for d in check["disagreements"]] == ["q2"]
