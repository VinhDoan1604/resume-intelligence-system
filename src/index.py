"""index: page text, extracted data and embeddings of all resumes in one file."""
import json
import re
import sys

import numpy as np
from jsonschema import Draft202012Validator

from src import config, embed, extract, llm
from src.common import UserError, list_resumes, require_dir, write_text


def split_chunks(text):
    """Overlapping windows of words. Line breaks inside a window are kept."""
    words = [m.span() for m in re.finditer(r"\S+", text)]
    step = config.CHUNK_WORDS - config.CHUNK_OVERLAP
    chunks = []
    for start in range(0, len(words), step):
        window = words[start:start + config.CHUNK_WORDS]
        chunks.append(text[window[0][0]:window[-1][1]])
        if start + config.CHUNK_WORDS >= len(words):
            break
    return chunks


def pages_from_record(record):
    """Page text rebuilt from the JSON, for a JSON file whose resume we have never read."""
    pages = {1: []}
    for field in extract.CONTENT_FIELDS:
        value = record[field]
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, dict):
                parts = [v if isinstance(v, str) else ", ".join(v) for k, v in item.items()
                         if k not in ("page", "is_current") and v]
                if item.get("is_current") and not item["end_date"]:
                    parts.append("Present")
                pages.setdefault(item["page"] or 1, []).append(f"{field}: " + " | ".join(parts))
            elif item:
                pages[1].append(f"{field}: {item}")
    return [{"page": n, "text": "\n".join(lines), "source": "text", "error": None}
            for n, lines in sorted(pages.items()) if lines]


def load_records(folder, known_ids):
    """Documents for the JSON files that have no resume file next to them."""
    validator = Draft202012Validator(extract.SCHEMA)
    documents = []
    for path in sorted(folder.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
        except ValueError:
            record = None
        if not validator.is_valid(record):
            print(f"index: {path.name} is not a valid resume JSON, skipped", file=sys.stderr)
            continue
        if record["resume_id"] in known_ids:
            continue
        content = extract.mark_current({k: record[k] for k in extract.CONTENT_FIELDS})
        saved = extract.load_saved(record["resume_id"])
        # Use the original page text only if it belongs to exactly this record.
        pages = saved["pages"] if saved and extract.mark_current(saved["content"]) == content else pages_from_record(record)
        documents.append((record["resume_id"], record["source_file"], pages, content))
    return documents


def build(documents):
    """`documents` is a list of (resume_id, source_file, pages, content)."""
    resumes, chunks = [], []
    for resume_id, source_file, pages, content in documents:
        pages = [{"page": p["page"], "text": p["text"]} for p in pages if p["text"]]
        if not pages:
            print(f"index: {source_file} has no readable text, not searchable", file=sys.stderr)
            continue
        resumes.append({"resume_id": resume_id, "source_file": source_file, "pages": pages, "content": content})
        for page in pages:
            for text in split_chunks(page["text"]):
                chunks.append({"resume_id": resume_id, "page": page["page"], "text": text})
    vectors = embed.embed_passages([c["text"] for c in chunks]) if chunks else np.zeros((0, 0))
    return {"resumes": resumes, "chunks": chunks, "vectors": [[round(float(x), 6) for x in v] for v in vectors]}


def run(input_dir):
    folder = require_dir(input_dir)
    resumes = list_resumes(folder)
    documents, fatal = extract.process_all(resumes)
    if fatal:
        raise fatal  # keep the previous index instead of replacing it with an empty one
    items = [(rid, path.name, d["pages"], d["content"]) for (rid, path), d in zip(resumes, documents)]
    items += load_records(folder, {rid for rid, _ in resumes})
    if not items:
        raise UserError(f"No resumes (PDF, JPG, PNG) or extracted JSON files in {folder}")
    index = build(items)
    # One file, replaced in one step: `ask` never sees a mix of old and new resumes.
    write_text(config.INDEX_PATH, json.dumps(index, ensure_ascii=False))
    print(f"index: {len(index['resumes'])} resume(s), {len(index['chunks'])} chunk(s)")
    print(f"index: {llm.summary()}")
    return 0
