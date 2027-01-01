"""Format and consistency of the labels. Drafts and final labels follow the same rules."""
import json
import sys
from collections import Counter
from pathlib import Path

import pymupdf
import pytest
from jsonschema import Draft202012Validator

from src.citations import find_quote
from src.extract import CONTENT_SCHEMA

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "labels"
DATASET = json.loads((LABELS / "dataset.json").read_text(encoding="utf-8"))
RESUMES = {r["resume_id"]: r for r in DATASET["resumes"]}
FOLDERS = [f for f in (LABELS, LABELS / "draft") if (f / "ie_gold.json").exists()]


@pytest.fixture(params=FOLDERS, ids=lambda f: f.name)
def folder(request):
    return request.param


def questions(folder):
    return [json.loads(line) for line in (folder / "qa_gold.jsonl").read_text(encoding="utf-8").splitlines()]


def test_dataset_covers_the_assignment():
    files = [ROOT / DATASET["resumes_dir"] / r["file"] for r in RESUMES.values()]
    assert len(files) >= 20 and all(f.is_file() for f in files)
    assert {r["input_type"] for r in RESUMES.values()} == {"text_pdf", "scan_pdf", "image"}
    assert {r["layout"] for r in RESUMES.values()} == {"single", "multi", "designed"}


def test_extraction_labels(folder):
    labels = json.loads((folder / "ie_gold.json").read_text(encoding="utf-8"))
    assert set(labels) == {i for i, r in RESUMES.items() if r["split"]} and len(labels) >= 10
    for label in labels.values():
        Draft202012Validator(CONTENT_SCHEMA).validate(label)


def test_questions(folder):
    items = questions(folder)
    assert len({q["id"] for q in items}) == len(items) >= 20
    assert Counter(q["split"] for q in items) == {"dev": 12, "test": 24}
    assert sum(not q["answerable"] for q in items) >= 3
    for q in items:
        assert set(q) == {"id", "question", "type", "split", "answerable", "expected_answer", "sources"}
        assert q["question"] and q["expected_answer"]
        assert q["answerable"] == bool(q["sources"]) == (q["type"] != "unanswerable")
        if q["split"] == "test" and q["type"] == "single":  # no question on a resume used for tuning
            assert all(RESUMES[s["resume_id"]]["split"] == "test" for s in q["sources"]), q["id"]


def page_text(resume_id, number):
    """Text layer of the file, or the source text of a rendered scan. None if there is neither."""
    path = ROOT / DATASET["resumes_dir"] / RESUMES[resume_id]["file"]
    if path.suffix == ".pdf":
        with pymupdf.open(path) as doc:
            text = doc[number - 1].get_text()
        if text.strip():
            return text
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_dataset import RESUMES as SOURCES, render_html
    if resume_id not in SOURCES:
        return None
    html = render_html(SOURCES[resume_id]).split("<body>")[1].split('class="break"')
    with pymupdf.open(stream=html[min(number, len(html)) - 1].encode(), filetype="html") as doc:
        return "\n".join(page.get_text() for page in doc)


def test_evidence_is_on_the_labeled_page(folder):
    unchecked = set()
    for q in questions(folder):
        for s in q["sources"]:
            text = page_text(s["resume_id"], s["page"])
            if text is None:
                unchecked.add(s["resume_id"])
            else:
                assert find_quote(s["evidence"], text), (q["id"], s)
    assert unchecked <= {"cv23", "cv24"}  # images made in Canva: checked by eye
