"""Reading, extraction and error handling. The API is always faked: no network, no cost."""
import json
import time
from types import SimpleNamespace

import httpx2 as httpx
import openai
import pymupdf
import pytest
from jsonschema import Draft202012Validator
from PIL import Image, ImageDraw

from src import config, extract, llm, reader
from src.common import UserError

TEXT = "An Vo\nan@example.com\n" + "Python developer with projects in search. " * 3


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DOCS_DIR", tmp_path / "docs")
    monkeypatch.setattr(config, "EXTRACTED_PATH", tmp_path / "extracted.json")
    monkeypatch.setattr(llm, "_fatal", None)
    monkeypatch.setattr(llm, "usage", [])
    monkeypatch.setattr(llm, "time", SimpleNamespace(sleep=lambda seconds: None, perf_counter=time.perf_counter))


def make_pdf(path, *pages):
    """Each page is text, an image, or None for a blank page."""
    doc = pymupdf.open()
    for content in pages:
        page = doc.new_page()
        if isinstance(content, str):
            page.insert_textbox(page.rect + (40, 40, -40, -40), content)
        elif content is not None:
            content.save(path.with_suffix(".tmp.png"))
            page.insert_image(page.rect, filename=str(path.with_suffix(".tmp.png")))
    doc.save(path)
    return path


def fake_llm(monkeypatch, content=None, transcript="Scanned text"):
    calls = []

    def call(purpose, system, user, effort, schema=None, input_id=None):
        calls.append((purpose, user))
        if purpose == "transcribe":
            if isinstance(transcript, Exception):
                raise transcript
            return transcript
        return {**extract.empty_content(), **(content or {"name": "An Vo"})}

    monkeypatch.setattr(llm, "call", call)
    return calls


def test_each_pdf_page_is_routed_on_its_own(monkeypatch, tmp_path):
    calls = fake_llm(monkeypatch)
    path = make_pdf(tmp_path / "cv.pdf", TEXT, Image.new("RGB", (60, 80), "gray"), None)
    pages, images = reader.read_pages(path)
    assert list(images) == [1, 2, 3]
    assert [p["source"] for p in pages] == ["text", "vision", "text"]
    assert [p["page"] for p in pages] == [1, 2, 3]
    assert pages[1]["text"] == "Scanned text"
    assert [c[0] for c in calls] == ["transcribe"]  # the blank page costs nothing


def test_hidden_ocr_layer_of_a_scan_is_not_trusted(monkeypatch, tmp_path):
    fake_llm(monkeypatch)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(page.rect + (40, 40, -40, -40), TEXT, render_mode=3)
    doc.save(tmp_path / "scan.pdf")
    assert reader.read_pages(tmp_path / "scan.pdf")[0][0]["source"] == "vision"


def test_link_behind_a_word_is_added_to_the_text(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(page.rect + (40, 40, -40, -40), TEXT)
    page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(40, 40, 90, 60), "uri": "https://git.example.com/an"})
    doc.save(tmp_path / "cv.pdf")
    assert "https://git.example.com/an" in reader.read_pages(tmp_path / "cv.pdf")[0][0]["text"]


def test_image_is_turned_upright_and_resized():
    image = Image.new("RGBA", (3000, 1500), (0, 0, 0, 0))
    image.getexif()[0x0112] = 6  # photo taken with the phone on its side
    result = reader.prepare_image(image)
    assert result.size == (1024, 2048)
    assert result.getpixel((0, 0)) == (255, 255, 255)


def text_page(ink, paper):
    image = Image.new("RGB", (800, 1000), paper)
    draw = ImageDraw.Draw(image)
    for y in range(100, 900, 30):
        draw.text((100, y), "Python developer with projects in search and data " * 2, fill=ink)
    return image


@pytest.mark.parametrize("ink, paper", [("black", "white"), ("white", "darkred")])
@pytest.mark.parametrize("angle", [0, 12, -9])
def test_tilted_page_is_turned_straight(ink, paper, angle):
    tilted = text_page(ink, paper).rotate(angle, expand=True, fillcolor="gray")
    assert abs(reader.find_tilt(tilted) + angle) <= 0.5
    assert abs(reader.find_tilt(reader.straighten(tilted))) <= 0.5


def test_page_without_text_is_not_turned():
    image = Image.new("RGB", (60, 80), "gray")
    assert reader.straighten(image) is image


def test_extraction_gets_the_text_and_a_picture_of_each_page_with_text(monkeypatch, tmp_path):
    calls = fake_llm(monkeypatch)
    extract.process(make_pdf(tmp_path / "cv.pdf", TEXT, None, TEXT))
    assert [part["type"] for part in calls[-1][1]] == ["text", "image_url", "image_url"]


def test_bad_values_from_the_model_are_cleaned(monkeypatch, tmp_path):
    job = {"company": " Acme ", "title": "", "location": None, "start_date": "2024", "end_date": "2025",
           "is_current": True, "description": ["", "Did things"], "page": 9}
    fake_llm(monkeypatch, {"name": " An ", "experience": [job]})
    content = extract.mark_current(extract.process(make_pdf(tmp_path / "cv.pdf", TEXT))["content"])
    assert content["name"] == "An"
    assert content["experience"] == [{**job, "company": "Acme", "title": None, "is_current": False,
                                      "description": ["Did things"], "page": None}]


@pytest.mark.parametrize("start, end, flag, expected", [
    ("2023-09", "2027-06", False, True),   # still studying
    ("2023", "2027", False, True),
    ("2023", "2026", False, False),        # only a year, and it is this year: not clearly ahead
    ("2023-09", "2026-12", False, False),
    ("2027-02", "2027-06", False, False),  # not started yet
    ("2023-09", None, True, True),         # "Present"
    ("2023-09", None, False, False),       # no end date given
])
def test_entry_that_ends_in_the_future_is_current(start, end, flag, expected):
    content = {"name": "An", "education": [{"start_date": start, "end_date": end, "is_current": flag}]}
    item = extract.mark_current(content, "2026-12-31")["education"][0]
    assert item == {"start_date": start, "end_date": end, "is_current": expected}


def test_copies_of_one_resume_can_be_processed_together(monkeypatch, tmp_path):
    fake_llm(monkeypatch)
    path = make_pdf(tmp_path / "cv.pdf", TEXT)
    documents, _ = extract.process_all([(f"copy{n}", path) for n in range(40)])
    assert {d["status"] for d in documents} == {"ok"}


def test_one_bad_file_does_not_stop_the_others(monkeypatch, tmp_path):
    fake_llm(monkeypatch)
    folder = tmp_path / "in"
    folder.mkdir()
    make_pdf(folder / "good.pdf", TEXT)
    (folder / "broken.pdf").write_bytes(b"%PDF-1.7 broken")
    (folder / "empty.png").write_bytes(b"")
    assert extract.run(folder, tmp_path / "out") == 0
    records = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (tmp_path / "out").iterdir()}
    for record in records.values():
        Draft202012Validator(extract.SCHEMA).validate(record)
    assert {k: r["processing"]["status"] for k, r in records.items()} == {
        "good": "ok", "broken": "failed", "empty": "failed"}
    assert records["broken"]["processing"]["errors"]


def test_failed_page_gives_partial_result_and_is_retried(monkeypatch, tmp_path):
    calls = fake_llm(monkeypatch, transcript=llm.LLMError("cut off"))
    path = make_pdf(tmp_path / "cv.pdf", TEXT, Image.new("RGB", (60, 80), "gray"))
    document = extract.process(path)
    assert document["status"] == "partial" and document["content"]["name"] == "An Vo"
    extract.process(path)
    assert len(calls) == 4


def test_saved_state_avoids_a_second_call(monkeypatch, tmp_path):
    calls = fake_llm(monkeypatch)
    path = make_pdf(tmp_path / "cv.pdf", TEXT)
    assert extract.process(path) == extract.process(path)
    assert len(calls) == 1


# --- llm.py

def api_error(status, code):
    response = httpx.Response(status, request=httpx.Request("POST", "http://test"))
    return openai.APIStatusError(code, response=response, body={"code": code, "message": code})


def fake_api(monkeypatch, *results):
    """Each result is an error to raise, or (text, finish_reason)."""
    queue, sent = list(results), []

    def create(**params):
        sent.append(params)
        result = queue.pop(0)
        if isinstance(result, Exception):
            raise result
        message = SimpleNamespace(content=result[0], refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=result[1])], model="m",
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None))

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(llm, "_get_client", lambda: client)
    return sent


@pytest.mark.parametrize("status, code", [
    (401, "invalid_api_key"), (429, "credit_balance_exhausted"), (429, "insufficient_quota"),
    (429, "api_key_spend_limit_exceeded"), (403, "insufficient_user_quota"), (404, "model_not_found"),
])
def test_key_and_credit_errors_stop_at_once(monkeypatch, status, code):
    sent = fake_api(monkeypatch, api_error(status, code))
    for _ in range(2):  # the second call must not reach the API at all
        with pytest.raises(UserError):
            llm.call("x", "s", "u", "low")
    assert len(sent) == 1


def test_temporary_errors_are_retried(monkeypatch):
    sent = fake_api(monkeypatch, api_error(429, "slow_down"), api_error(503, "overloaded"), ("ok", "stop"))
    assert llm.call("x", "s", "u", "low") == "ok"
    assert len(sent) == 3 and len(llm.usage) == 1


def test_retries_are_limited(monkeypatch):
    sent = fake_api(monkeypatch, *[api_error(500, "server_error")] * 10)
    with pytest.raises(llm.LLMError):
        llm.call("x", "s", "u", "low")
    assert len(sent) == config.MAX_ATTEMPTS


def test_output_that_breaks_the_schema_is_asked_again_once(monkeypatch):
    schema = {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}}, "additionalProperties": False}
    fake_api(monkeypatch, ('{"a": "x"}', "stop"), ('{"a": 1}', "stop"))
    assert llm.call("x", "s", "u", "low", schema) == {"a": 1}
    fake_api(monkeypatch, ("not json", "stop"), ("{}", "stop"))
    with pytest.raises(llm.LLMError):
        llm.call("x", "s", "u", "low", schema)


def test_cut_off_output_is_an_error(monkeypatch):
    fake_api(monkeypatch, ("half of the", "length"))
    with pytest.raises(llm.LLMError):
        llm.call("x", "s", "u", "low")


def test_missing_key_still_writes_every_file(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setattr(llm, "_client", None)
    (tmp_path / "in").mkdir()
    make_pdf(tmp_path / "in" / "cv.pdf", TEXT)
    with pytest.raises(UserError, match="LLM_API_KEY"):
        extract.run(tmp_path / "in", tmp_path / "out")
    record = json.loads((tmp_path / "out" / "cv.json").read_text(encoding="utf-8"))
    assert record["processing"]["status"] == "failed"
