"""Build out/review/index.html: every labeled resume next to its labels, then the questions.

    python scripts/review_page.py [labels folder, default labels]
"""
import html
import json
import shutil
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / "review"
CSS = """body{font:15px/1.45 system-ui,sans-serif;margin:0 20px 60px;color:#222} nav{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ccc}
nav a{margin-right:9px} .cv{display:grid;grid-template-columns:1fr 1fr;gap:22px;border-top:4px solid #345;padding:14px 0;scroll-margin-top:60px}
img{width:100%;border:1px solid #bbb} table{border-collapse:collapse;width:100%} td{border:1px solid #ddd;padding:4px 7px;vertical-align:top} td:first-child{white-space:nowrap;color:#567}
.item{border-left:3px solid #9ab;padding-left:8px;margin:0 0 9px} .none{color:#b33} .q{border-top:1px solid #ccc;padding:9px 0} small{color:#567}"""


def show(value):
    if value in (None, []):
        return '<span class="none">none</span>'
    if isinstance(value, dict):
        return '<div class="item">' + "<br>".join(f"<small>{k}</small> {show(v)}" for k, v in value.items()) + "</div>"
    if isinstance(value, list):
        if isinstance(value[0], dict):
            return "".join(map(show, value))
        return "<br>".join("• " + html.escape(v) for v in value)
    return html.escape(str(value))


def images(path):
    if path.suffix != ".pdf":
        shutil.copy(path, OUT / path.name)
        return [path.name]
    names = []
    with pymupdf.open(path) as doc:
        for n, page in enumerate(doc, 1):
            names.append(f"{path.stem}_{n}.png")
            page.get_pixmap(dpi=110).save(OUT / names[-1])
    return names


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "labels"
    OUT.mkdir(parents=True, exist_ok=True)
    dataset = json.loads((ROOT / "labels" / "dataset.json").read_text(encoding="utf-8"))
    files = {r["resume_id"]: r for r in dataset["resumes"]}
    labels = json.loads((folder / "ie_gold.json").read_text(encoding="utf-8"))
    parts = ["<nav>" + "".join(f'<a href="#{i}">{i}</a>' for i in labels) + '<a href="#questions">questions</a></nav>']
    for resume_id, label in labels.items():
        pictures = "".join(f'<a href="{n}"><img src="{n}"></a>' for n in images(ROOT / dataset["resumes_dir"] / files[resume_id]["file"]))
        rows = "".join(f"<tr><td>{k}</td><td>{show(v)}</td></tr>" for k, v in label.items())
        parts.append(f'<div class="cv" id="{resume_id}"><div><h2>{resume_id} <small>{files[resume_id]["split"]}</small></h2>{pictures}</div><div><table>{rows}</table></div></div>')
    parts.append('<h2 id="questions">Questions</h2>')
    for line in (folder / "qa_gold.jsonl").read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        sources = "<br>".join(f"{s['resume_id']} p.{s['page']}: “{html.escape(s['evidence'])}”" for s in q["sources"])
        parts.append(f'<div class="q"><small>{q["id"]} · {q["split"]} · {q["type"]}</small><br><b>{html.escape(q["question"])}</b><br>{html.escape(q["expected_answer"])}<br><small>{sources}</small></div>')
    page = f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Label review</title><style>{CSS}</style><body>{"".join(parts)}</body></html>'
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(OUT / "index.html")


if __name__ == "__main__":
    main()
