"""Small helpers: errors, file listing, resume ids, JSON writing."""
import json
import os
import threading
import time
from collections import Counter
from pathlib import Path

from src.config import RESUME_EXTENSIONS


# Windows refuses to replace a file while another thread reads it, so both take turns.
_file_lock = threading.Lock()


class UserError(Exception):
    """A problem the user can fix. Shown without a traceback, exit code 2."""


def require_dir(path):
    path = Path(path)
    if not path.is_dir():
        raise UserError(f"Folder not found: {path}")
    return path


def list_resumes(folder):
    """Return [(resume_id, path)] for every supported file, in a stable order.

    resume_id is the file name without extension. If several files share a
    name (cv.pdf and cv.png), all of them get the extension added: cv_pdf, cv_png.
    """
    files = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in RESUME_EXTENSIONS),
        key=lambda p: (p.name.casefold(), p.name),
    )
    # casefold: Windows treats CV.json and cv.json as the same file.
    stems = Counter(p.stem.casefold() for p in files)
    used = {p.stem.casefold() for p in files if stems[p.stem.casefold()] == 1}
    result = []
    for path in files:
        resume_id = path.stem
        if stems[path.stem.casefold()] > 1:
            base = f"{path.stem}_{path.suffix[1:].lower()}"
            resume_id, n = base, 2
            while resume_id.casefold() in used:
                resume_id, n = f"{base}_{n}", n + 1
            used.add(resume_id.casefold())
        result.append((resume_id, path))
    return result


def write_text(path, text):
    """Write through a temp file so an interrupted run never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with _file_lock:
        tmp.write_text(text, encoding="utf-8", newline="\n")
        for attempt in range(100):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:  # another program, such as a virus scanner, has the file open
                if attempt == 99:
                    raise
                time.sleep(0.02)


def read_saved(path):
    """JSON saved earlier by write_text or write_json, or None. Safe while other threads write it."""
    with _file_lock:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def write_json(path, data):
    write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
