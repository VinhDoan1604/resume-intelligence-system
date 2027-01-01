"""extract: one JSON file per resume, valid against resume.schema.json."""
import datetime
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from jsonschema import Draft202012Validator

from src import config, llm, reader
from src.common import list_resumes, read_saved, require_dir, write_json

SCHEMA = json.loads(config.SCHEMA_PATH.read_text(encoding="utf-8"))
EXTRACT_PROMPT = (config.PROMPTS_DIR / "extract.md").read_text(encoding="utf-8")

# The model fills in the content; our code adds the other three fields.
CONTENT_FIELDS = [k for k in SCHEMA["properties"] if k not in ("resume_id", "source_file", "processing")]
CONTENT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": CONTENT_FIELDS,
    "properties": {k: SCHEMA["properties"][k] for k in CONTENT_FIELDS},
    "$defs": SCHEMA["$defs"],
}


def empty_content():
    """No content: also what a failed file gets."""
    return {k: [] if SCHEMA["properties"][k]["type"] == "array" else None for k in CONTENT_FIELDS}


def clean(value):
    """Tidy spaces and line breaks; blank strings become null and disappear from lists."""
    if isinstance(value, str):
        return " ".join(value.split()) or None
    if isinstance(value, list):
        return [v for v in map(clean, value) if v is not None]
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    return value


def extract_content(pages, images, file_id):
    """The model gets the text of all pages and their pictures: on designed pages the position carries meaning."""
    text = "\n\n".join(f"=== PAGE {p['page']} ===\n{p['text']}" for p in pages if p["text"])
    parts = [{"type": "text", "text": f"<resume>\n{text}\n</resume>"}]
    if config.PAGE_IMAGES:
        parts += [reader.image_part(images[p["page"]]) for p in pages if p["text"]]
    content = clean(llm.call("extract", EXTRACT_PROMPT, parts, config.EXTRACT_EFFORT, CONTENT_SCHEMA,
                             input_id=[file_id, text, config.PAGE_IMAGES, config.MAX_IMAGE_SIDE, config.MIN_TILT]))
    numbers = {p["page"] for p in pages}
    for value in content.values():
        for item in value if isinstance(value, list) else []:
            if isinstance(item, dict):
                if item["page"] not in numbers:
                    item["page"] = None
    return content


def mark_current(content, today=None):
    """An entry whose end date is still ahead is current, for example a degree that ends in 2027.

    Done in code because the model does not know the date. Without an end date the model's answer stays.
    """
    today = today or datetime.date.today().isoformat()

    def is_future(date):
        return bool(date) and date > today[:len(date)]  # "2027" and "2027-06" are both compared correctly

    for value in content.values():
        for item in value if isinstance(value, list) else []:
            if isinstance(item, dict) and item.get("end_date"):
                item["is_current"] = is_future(item["end_date"]) and not is_future(item["start_date"])
    return content


def _state_path(path):
    """Saved state is reused only for the same file, prompts, schema and settings."""
    settings = json.dumps([config.LLM_MODEL, config.EXTRACT_EFFORT, config.TRANSCRIBE_EFFORT,
                           config.MAX_IMAGE_SIDE, config.MIN_TILT, config.PAGE_IMAGES, reader.TRANSCRIBE_PROMPT, EXTRACT_PROMPT, CONTENT_SCHEMA])
    digest = hashlib.sha256(path.read_bytes() + settings.encode("utf-8")).hexdigest()
    return config.DOCS_DIR / f"{digest}.json"


def process(path, use_state=True):
    """Read and extract one file. Returns {"pages", "content", "status", "errors"}.

    Never raises for a bad file or a failed request; only LLMFatalError gets out.
    `eval` passes use_state=False: it must not read or change the saved state.
    """
    pages = []
    try:
        state_path = _state_path(path)
        saved = read_saved(state_path) if use_state else None
        if saved:
            return saved
        pages, images = reader.read_pages(path)
        errors = [p["error"] for p in pages if p["error"]]
        if not any(p["text"] for p in pages):
            errors.append("no readable text")
            return {"pages": pages, "content": empty_content(), "status": "failed", "errors": errors}
        content = extract_content(pages, images, hashlib.sha256(path.read_bytes()).hexdigest())
    except llm.LLMFatalError:
        raise
    except Exception as error:  # a broken file can fail anywhere inside the PDF or image library
        message = str(error) if isinstance(error, llm.LLMError) else f"cannot read the file: {error}"
        return {"pages": pages, "content": empty_content(), "status": "failed", "errors": [message]}
    document = {"pages": pages, "content": content, "status": "partial" if errors else "ok", "errors": errors}
    if use_state and not errors:  # problems may be temporary, so they are tried again next time
        write_json(state_path, document)
    return document


def load_saved(resume_id):
    """The document behind the last JSON written for this resume_id, or None."""
    if not config.EXTRACTED_PATH.is_file():
        return None
    name = json.loads(config.EXTRACTED_PATH.read_text(encoding="utf-8")).get(resume_id)
    path = config.DOCS_DIR / name if name else None
    return json.loads(path.read_text(encoding="utf-8")) if path and path.is_file() else None


def remember(resumes):
    """Note which saved document each resume_id belongs to, for `index` on a JSON folder."""
    known = {}
    if config.EXTRACTED_PATH.is_file():
        known = json.loads(config.EXTRACTED_PATH.read_text(encoding="utf-8"))
    known.update({resume_id: _state_path(path).name for resume_id, path in resumes})
    write_json(config.EXTRACTED_PATH, known)


def make_record(resume_id, source_file, document):
    return {
        "resume_id": resume_id,
        "source_file": source_file,
        **document["content"],
        "processing": {
            "status": document["status"],
            "errors": document["errors"],
            "page_sources": [p["source"] for p in document["pages"]],
        },
    }


def process_all(resumes, today=None, use_state=True):
    """Process [(resume_id, path)] in parallel. Returns (documents, fatal error or None)."""
    def work(item):
        llm.set_item(item[0])
        try:
            document = process(item[1], use_state)
            mark_current(document["content"], today)  # not saved: it changes with the date
            return document, None
        except llm.LLMFatalError as error:
            return {"pages": [], "content": empty_content(), "status": "failed", "errors": [str(error)]}, error

    with ThreadPoolExecutor(config.WORKERS) as pool:
        results = list(pool.map(work, resumes))
    return [r[0] for r in results], next((r[1] for r in results if r[1]), None)


def run(input_dir, output_dir):
    resumes = list_resumes(require_dir(input_dir))
    validator = Draft202012Validator(SCHEMA)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    documents, fatal = process_all(resumes)
    for (resume_id, path), document in zip(resumes, documents):
        record = make_record(resume_id, path.name, document)
        validator.validate(record)
        write_json(Path(output_dir) / f"{resume_id}.json", record)
        if document["status"] != "ok":
            print(f"extract: {path.name}: {document['status']}: {'; '.join(document['errors'])}", file=sys.stderr)
    remember(resumes)
    ok = sum(d["status"] == "ok" for d in documents)
    print(f"extract: {ok} of {len(resumes)} resume(s) ok, JSON files in {output_dir}")
    print(f"extract: {llm.summary()}")
    if fatal:
        raise fatal  # every file was still written, with the reason inside
    return 0
