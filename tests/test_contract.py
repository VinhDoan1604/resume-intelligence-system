"""Interface contract from ASSIGNMENT.md, tested through the real command line."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent.parent
REQUIRED_KEYS = {"name", "email", "phone", "education", "experience", "skills", "projects", "certifications"}
LIST_KEYS = {"education", "experience", "skills", "projects", "certifications"}


@pytest.fixture
def cli(tmp_path):
    """Run `python run.py ...` from another folder, with its own state folder and no API key."""
    def run(*args):
        env = {**os.environ, "RESUME_STATE_DIR": str(tmp_path / "state"), "LLM_API_KEY": ""}
        return subprocess.run(
            [sys.executable, str(ROOT / "run.py"), *map(str, args)],
            cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8",
        )
    return run


@pytest.fixture
def resumes(tmp_path):
    folder = tmp_path / "resumes"
    folder.mkdir()
    # Not real documents: a broken file must still produce valid output.
    for name in ["an.pdf", "Bình Trần.PNG", "same.pdf", "same.jpg", "notes.txt"]:
        (folder / name).write_bytes(b"not a real document")
    return folder


def write_questions(path, encoding="utf-8"):
    path.write_text(
        '{"id": "q1", "question": "Who knows Python?"}\n'
        '{"id": 2, "question": "Ai biết Python?", "extra": true}\n'
        "\n"
        "this is not json\n"
        '{"id": "q4"}\n',
        encoding=encoding,
    )
    return path


def check_answers(path):
    answers = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for a in answers:
        assert set(a) == {"id", "answer", "citations", "answerable"}
        assert isinstance(a["answer"], str) and a["answer"]
        assert type(a["answerable"]) is bool
        for c in a["citations"]:
            assert set(c) == {"resume_id", "page", "quote"}
            assert type(c["page"]) is int and c["page"] >= 1
    return answers


def test_schema_is_valid_and_has_required_keys():
    schema = json.loads((ROOT / "resume.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    assert REQUIRED_KEYS <= set(schema["required"])
    assert all(schema["properties"][k]["type"] == "array" for k in LIST_KEYS)


def test_extract_writes_one_valid_json_per_resume(cli, resumes, tmp_path):
    result = cli("extract", "--input", resumes, "--output", tmp_path / "out")
    assert result.returncode == 0, result.stderr
    files = {p.stem: p for p in (tmp_path / "out").iterdir()}
    assert set(files) == {"an", "Bình Trần", "same_pdf", "same_jpg"}
    schema = json.loads((ROOT / "resume.schema.json").read_text(encoding="utf-8"))
    for resume_id, path in files.items():
        record = json.loads(path.read_text(encoding="utf-8"))
        Draft202012Validator(schema).validate(record)
        assert record["resume_id"] == resume_id


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_index_then_ask(cli, resumes, tmp_path, encoding):
    assert cli("index", "--input", resumes).returncode == 0
    questions = write_questions(tmp_path / "q.jsonl", encoding)
    result = cli("ask", "--questions", questions, "--output", tmp_path / "new" / "a.jsonl")
    assert result.returncode == 0, result.stderr
    answers = check_answers(tmp_path / "new" / "a.jsonl")
    assert [a["id"] for a in answers] == ["q1", 2, "line_4", "q4"]


def test_index_accepts_extracted_json_folder(cli, resumes, tmp_path):
    cli("extract", "--input", resumes, "--output", tmp_path / "out")
    assert cli("index", "--input", tmp_path / "out").returncode == 0


def test_ask_without_index_fails_clearly_but_writes_valid_lines(cli, tmp_path):
    questions = write_questions(tmp_path / "q.jsonl")
    result = cli("ask", "--questions", questions, "--output", tmp_path / "a.jsonl")
    assert result.returncode == 2
    assert "index" in result.stderr and "Traceback" not in result.stderr
    assert len(check_answers(tmp_path / "a.jsonl")) == 4


def test_eval_writes_metrics(cli, tmp_path):
    (tmp_path / "labels").mkdir()
    result = cli("eval", "--labels", tmp_path / "labels", "--output", tmp_path / "metrics.json")
    assert result.returncode == 0, result.stderr
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert {"extraction", "retrieval", "qa"} <= set(metrics)


@pytest.mark.parametrize("args", [
    ["extract", "--input", "missing", "--output", "out"],
    ["index", "--input", "missing"],
    ["ask", "--questions", "missing.jsonl", "--output", "a.jsonl"],
    ["eval", "--labels", "missing", "--output", "m.json"],
])
def test_missing_input_is_a_clear_error(cli, args):
    result = cli(*args)
    assert result.returncode == 2
    assert "ERROR" in result.stderr and "Traceback" not in result.stderr
