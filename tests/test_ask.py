"""Index, answers and citations. The API and the embedding model are faked."""
import json

import numpy as np
import pytest

from src import ask, citations, config, embed, extract, index, llm

PAGE = "An Vo\nPython – FastAPI\nRaised accuracy from 86% to\n91% in “June” 2026\nĐầu bếp món Việt"


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DOCS_DIR", tmp_path / "docs")
    monkeypatch.setattr(config, "EXTRACTED_PATH", tmp_path / "extracted.json")
    monkeypatch.setattr(config, "INDEX_PATH", tmp_path / "index.json")
    monkeypatch.setattr(config, "SELECT_EACH", False)  # the tests of these settings switch them on
    monkeypatch.setattr(config, "CALCULATE_MONTHS", False)
    monkeypatch.setattr(embed, "embed_passages", lambda texts: np.array([vector(t) for t in texts]))
    monkeypatch.setattr(embed, "embed_query", vector)


def vector(text):
    """Counts of two words are enough to test the ranking."""
    v = np.array([text.lower().count("python"), text.lower().count("java"), 0.1])
    return v / np.linalg.norm(v)


def document(resume_id, *pages, **content):
    pages = [{"page": n, "text": t, "source": "text", "error": None} for n, t in enumerate(pages, 1)]
    return resume_id, f"{resume_id}.pdf", pages, {**extract.empty_content(), **content}


def assistant(*documents):
    return ask.Assistant(index.build(documents), today="2027-01-01")


def fake_llm(monkeypatch, plan, *answers):
    queue, sent = list(answers), []

    def call(purpose, system, user, effort, schema=None):
        sent.append((purpose, user))
        result = plan if purpose == "select" else queue.pop(0)
        if isinstance(result, Exception):
            raise result
        return dict(result)

    monkeypatch.setattr(llm, "call", call)
    return sent


def reply(*quotes, answerable=True):
    return {"answerable": answerable, "answer": "text",
            "citations": [{"resume_id": r, "page": p, "quote": q} for r, p, q in quotes]}


def test_citation_marks_of_the_model_are_removed():
    assert ask.clean_answer("An \ue200cite\ue202cv01\ue201.\nBinh") == "An.\nBinh"


# --- citations

@pytest.mark.parametrize("quote, found", [
    ("python - fastapi", "Python – FastAPI"),  # case and dash
    ('from 86% to 91% in "June"', "from 86% to 91% in “June”"),  # line break and quote marks
    ("Đầu bếp món Việt", "Đầu bếp món Việt"),  # accents stored as separate characters
    ("Raised acuracy from 86% to 91%", "Raised accuracy from 86% to 91%"),  # small slip
    ("Raised accuracy from 86% to 97%", None),  # a wrong number is never accepted
    ("Knows Kubernetes and Terraform", None),
    ("", None),
])
def test_find_quote(quote, found):
    assert citations.find_quote(quote, PAGE) == found


def test_verify_fixes_the_page_and_drops_invented_quotes():
    pages = {("a", 1): "First page", ("a", 2): "Second page", ("b", 1): "Other person"}
    given = [{"resume_id": "a", "page": 1, "quote": "second page"}, {"resume_id": "a", "page": 1, "quote": "Other person"},
             {"resume_id": "zzz", "page": 1, "quote": "First page"}]
    assert citations.verify(given, pages) == [{"resume_id": "a", "page": 2, "quote": "Second page"}]


# --- index

def test_chunks_overlap_and_cover_the_text():
    words = [f"w{i}" for i in range(300)]
    chunks = index.split_chunks(" ".join(words))
    assert [len(c.split()) for c in chunks] == [120, 120, 110]
    assert chunks[1].split()[:25] == chunks[0].split()[-25:]
    assert index.split_chunks("short") == ["short"] and index.split_chunks("  ") == []


def write_record(folder, name="An", **changes):
    folder.mkdir(exist_ok=True)
    content = {**extract.empty_content(), "name": name, "skills": ["Python"], **changes}
    record = extract.make_record("cv", "cv.pdf", {"content": content, "status": "ok", "errors": [], "pages": []})
    (folder / "cv.json").write_text(json.dumps(record), encoding="utf-8")
    return content


def test_json_folder_uses_original_text_only_for_the_same_record(tmp_path):
    content = write_record(tmp_path / "json")
    config.DOCS_DIR.mkdir()
    pages = [{"page": 1, "text": "Original text", "source": "text", "error": None}]
    (config.DOCS_DIR / "x.json").write_text(json.dumps({"pages": pages, "content": content}), encoding="utf-8")
    config.EXTRACTED_PATH.write_text('{"cv": "x.json"}', encoding="utf-8")
    index.run(tmp_path / "json")
    assert ask.json.loads(config.INDEX_PATH.read_text(encoding="utf-8"))["chunks"][0]["text"] == "Original text"

    write_record(tmp_path / "json", name="Somebody else")  # same id, another person
    index.run(tmp_path / "json")
    text = ask.json.loads(config.INDEX_PATH.read_text(encoding="utf-8"))["chunks"][0]["text"]
    assert "Somebody else" in text and "Python" in text


def test_new_index_replaces_the_old_one(tmp_path):
    write_record(tmp_path / "json", name="Old")
    index.run(tmp_path / "json")
    write_record(tmp_path / "json", name="New")
    index.run(tmp_path / "json")
    assert "Old" not in config.INDEX_PATH.read_text(encoding="utf-8")


# --- answers

def test_every_resume_is_shown_to_the_select_step(monkeypatch):
    docs = [document(f"cv{i}", "Python", name=f"Person {i}") for i in range(40)]
    sent = fake_llm(monkeypatch, {"scope": "multi", "resume_ids": ["cv39", "ghost"], "search_query": ""},
                    reply(("cv39", 1, "Python")))
    result = assistant(*docs).answer("q", "Who?")
    assert all(f"Person {i}" in sent[0][1] for i in range(40))
    assert "ghost" not in sent[1][1] and "cv38" not in sent[1][1]
    assert result == {"id": "q", "answer": "text", "answerable": True,
                      "citations": [{"resume_id": "cv39", "page": 1, "quote": "Python"}]}


def test_single_question_uses_the_closest_chunks(monkeypatch):
    sent = fake_llm(monkeypatch, {"scope": "single", "resume_ids": ["b"], "search_query": "java"}, reply(("b", 1, "Java")))
    monkeypatch.setattr(config, "TOP_K", 1)
    assistant(document("a", "Python work"), document("b", "Java work")).answer("q", "?")
    assert "Java work" in sent[1][1] and "Python work" not in sent[1][1]


@pytest.mark.parametrize("scope, selected, expected", [
    ("all", ["a"], ["b", "a"]), ("selected", ["a"], ["a"]),
    ("selected", [], ["b", "a"]),  # nobody selected: search everyone
])
def test_search_scope(monkeypatch, scope, selected, expected):
    monkeypatch.setattr(config, "SEARCH_SCOPE", scope)
    bot = assistant(document("a", "Python work"), document("b", "Java work"))
    plan = {"scope": "single", "resume_ids": selected, "search_query": "java"}
    assert [c["resume_id"] for c in bot.retrieve("?", plan)] == expected


def test_select_each_passes_its_findings_to_the_answer(monkeypatch):
    monkeypatch.setattr(config, "SELECT_EACH", True)
    checks = [{"resume_id": "a", "finding": "no Java", "needed": False}, {"resume_id": "b", "finding": "knows Java", "needed": True},
              {"resume_id": "ghost", "finding": "", "needed": True}]
    bot = assistant(document("a", "Python", name="An"), document("b", "Java", name="Binh"))
    sent = fake_llm(monkeypatch, {"scope": "multi", "search_query": "", "candidates": checks}, reply(("b", 1, "Java")))
    assert bot.select("?")["resume_ids"] == ["b"]
    bot.answer("q", "?")
    assert "b Binh: knows Java" in sent[-1][1] and "no Java" not in sent[-1][1]


def job(start, end=None, current=False):
    return {"title": "Job", "company": "X", "start_date": start, "end_date": end, "is_current": current}


@pytest.mark.parametrize("jobs, months", [
    ([job("2025-06", "2025-09"), job("2026-07", "2026-12")], 10),
    ([job("2025-01", "2025-06"), job("2025-04", "2025-08")], 8),  # the overlap counts once
    ([job("2020-07", current=True)], 78),
    ([job("2020", "2021")], None),  # no months given: never guessed
    ([job("2025-01")], None),
])
def test_worked_months(jobs, months):
    result = ask.worked_months(jobs, "2027-01")
    assert (None if result is None else len(result)) == months


def test_calculated_months_reach_both_steps(monkeypatch):
    monkeypatch.setattr(config, "CALCULATE_MONTHS", True)
    sent = fake_llm(monkeypatch, {"scope": "single", "resume_ids": ["a"], "search_query": "x"}, reply(("a", 1, "Python")))
    assistant(document("a", "Python", name="An", experience=[job("2025-06", "2025-09")])).answer("q", "?")
    assert all("total without double counting: 4 months" in user for _, user in sent)


def test_answer_without_a_real_quote_is_asked_again_then_refused(monkeypatch):
    plan = {"scope": "single", "resume_ids": [], "search_query": "x"}
    bot = assistant(document("a", "Python work"))
    fake_llm(monkeypatch, plan, reply(("a", 1, "invented quote")), reply(("a", 1, "Python work")))
    assert bot.answer("q", "?")["answerable"] is True
    fake_llm(monkeypatch, plan, reply(("a", 1, "invented quote")), reply())
    assert bot.answer("q", "?") == ask.make_answer("q", "I cannot find evidence for this in the resumes.")


def test_refusal_has_no_citations(monkeypatch):
    fake_llm(monkeypatch, {"scope": "none", "resume_ids": [], "search_query": ""}, reply(("a", 1, "Python"), answerable=False))
    assert assistant(document("a", "Python")).answer("q", "?")["citations"] == []


def test_failed_question_is_marked_as_system_error(monkeypatch):
    fake_llm(monkeypatch, llm.LLMError("overloaded"))
    answers, fatal = ask.answer_all(assistant(document("a", "Python")), [("q1", "?"), ("q2", None)])
    assert fatal is None
    assert all(a["answer"].startswith("System error") and not a["answerable"] for a in answers)
