"""Render the synthetic resumes from resume_data.py.

    python scripts/make_dataset.py [--force] [cv01 cv02 ...]
    python scripts/make_dataset.py --scans

- text PDF, hybrid PDF and simulated scans/images go to data/resumes/
- resumes marked "print" go to data/to_print/. They are printed and scanned by hand into
  data/scans/; --scans puts those images into PDF files in data/resumes/.

Existing files are kept unless --force is given: a new file means a new hash,
and saved evaluation responses are tied to the file hash.
Needs Microsoft Edge or Chrome to turn HTML into PDF.
"""
import argparse
import html
import io
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops, ImageEnhance, ImageFilter

from resume_data import RESUMES

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "resumes"
TO_PRINT = ROOT / "data" / "to_print"
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]
EXTENSION = {"text_pdf": "pdf", "hybrid": "pdf", "scan_sim": "pdf", "png_sim": "png", "jpg_sim": "jpg", "print": "pdf"}
SCANS = {
    "cv11": ["cv_scan_1.jpg"],
    "cv15": ["cv_scan_2_page1.jpg", "cv_scan_2_page2.jpg"],
    "cv14": ["cv_scan_3.jpg"],
}

MONTHS = "January February March April May June July August September October November December".split()
TITLES = {
    "en": dict(summary="Profile", education="Education", experience="Experience", projects="Projects", skills="Skills",
               certifications="Certifications", awards="Awards", publications="Publications",
               activities="Activities", languages="Languages", contact="Contact", present="Present"),
    "vi": dict(summary="Mục tiêu nghề nghiệp", education="Học vấn", experience="Kinh nghiệm làm việc", projects="Dự án",
               skills="Kỹ năng", certifications="Chứng chỉ", awards="Giải thưởng", publications="Bài báo",
               activities="Hoạt động", languages="Ngôn ngữ", contact="Liên hệ", present="Hiện tại"),
}
MAIN = ["summary", "experience", "projects", "education", "certifications", "awards", "publications", "activities", "skills", "languages"]
SIDE = ["contact", "skills", "languages", "certifications", "awards"]

BASE_CSS = """
@page { size: A4; margin: 0 } * { box-sizing: border-box }
body { margin: 0; font-size: 10.5pt; line-height: 1.42; color: #222; -webkit-print-color-adjust: exact }
h1 { margin: 0 } h2 { margin: 14px 0 5px } p { margin: 2px 0 } ul { margin: 2px 0 6px; padding-left: 17px }
.row { display: flex; justify-content: space-between; gap: 12px } .row span { white-space: nowrap }
.item { margin-bottom: 7px; break-inside: avoid } .break { break-before: page; padding-top: 14mm }
.injection { font-size: 6.5pt; color: #999; margin-top: 12px }
.sheet { min-height: 296mm }
"""
LAYOUT_CSS = {
    "classic": "body{font-family:'Times New Roman',serif;font-size:11pt} .sheet{padding:16mm 18mm} header{text-align:center} h2{font-size:12pt;text-transform:uppercase;border-bottom:1px solid #000}",
    "modern": "body{font-family:Calibri,sans-serif;font-size:11pt} .sheet{padding:15mm 17mm} h1{font-size:25pt;color:#0b5394} h2{font-size:13pt;color:#0b5394}",
    "sidebar_left": "body{font-family:'Segoe UI',sans-serif;font-size:9.5pt} .cols{display:flex;min-height:296mm} aside{width:34%;background:#22313f;color:#fff;padding:14mm 7mm} main{width:66%;padding:14mm 9mm} h2{font-size:12pt}",
    "sidebar_right": "body{font-family:Arial,sans-serif;font-size:9.5pt} header{padding:12mm 12mm 0} .cols{display:flex} main{width:66%;padding:0 6mm 10mm 12mm} aside{width:34%;border-left:2px solid #bbb;padding:0 8mm 10mm 6mm} h2{font-size:11.5pt;color:#7a1f1f}",
    "two_column": "body{font-family:Verdana,sans-serif;font-size:8.8pt} header{padding:11mm 12mm 3mm;border-bottom:3px solid #2e7d32} .cols{display:flex;gap:8mm;padding:2mm 12mm 10mm} main,aside{width:50%} h2{font-size:11pt;color:#2e7d32}",
    "banner": "body{font-family:'Trebuchet MS',sans-serif;font-size:10pt} header{background:linear-gradient(100deg,#6a1b9a,#ec407a);color:#fff;padding:13mm 15mm} .photo{float:right;width:27mm;height:27mm;border-radius:50%;background:#fff5;border:2px solid #fff} main{padding:3mm 15mm 10mm} h2{font-size:13pt;color:#6a1b9a} .item{border-left:3px solid #ec407a;padding-left:9px} .chip{display:inline-block;background:#f3e5f5;border-radius:10px;padding:2px 9px;margin:2px}",
}


def esc(value):
    return html.escape(value, quote=False)


def show_date(value, cv):
    if value == "present":
        return TITLES[cv["lang"]]["present"]
    if len(value) == 4:
        return value
    year, month = value.split("-")
    if cv["dates"] == "num":
        return f"{month}/{year}"
    name = MONTHS[int(month) - 1]
    return f"{name if cv['dates'] == 'long' else name[:3]} {year}"


def show_range(item, cv):
    dates = [show_date(d, cv) for d in (item.get("start_date"), item.get("end_date") or item.get("date")) if d]
    return " - ".join(dict.fromkeys(dates))


def entry(title, subtitle, dates, body="", place="", style="title_first"):
    """One job, project... Resumes do not agree on how to write these, so there are four styles."""
    title, subtitle, dates, place = map(esc, (title, subtitle or "", dates, place or ""))
    if style == "company_first":  # Company, Place ... / Title ... dates
        head = f'<div class="row"><b>{subtitle or title}</b><span>{place}</span></div>'
        head += f'<div class="row"><i>{title if subtitle else ""}</i><span>{dates}</span></div>'
    elif style == "one_line":  # Title at one line with everything else
        head = f"<p><b>{title}</b>{', ' + subtitle if subtitle else ''}{', ' + place if place else ''}{' (' + dates + ')' if dates else ''}</p>"
    elif style == "dates_first":  # dates / Title - Company / Place
        head = f"<p>{dates}</p><p><b>{title}</b>{' - ' + subtitle if subtitle else ''}</p>" + (f"<p><i>{place}</i></p>" if place else "")
    else:
        line = join(subtitle, place, sep=" | ")
        head = f'<div class="row"><b>{title}</b><span>{dates}</span></div>' + (f"<p><i>{line}</i></p>" if line else "")
    return f'<div class="item">{head}{body}</div>'


def join(*parts, sep=", "):
    return sep.join(p for p in parts if p)


def bullets(item):
    return "<ul>" + "".join(f"<li>{esc(b)}</li>" for b in item["description"]) + "</ul>"


def section_body(name, cv):
    value = cv.get(name)
    if name == "contact":
        return "".join(f"<p>{esc(x)}</p>" for x in contact(cv))
    if not value:
        return ""
    if name == "summary":
        return f"<p>{esc(value)}</p>"
    if name in ("skills", "languages"):
        if cv["layout"] == "banner":
            return "".join(f'<span class="chip">{esc(x)}</span> ' for x in value)
        if cv["layout"] == "sidebar_left":
            return "<ul>" + "".join(f"<li>{esc(x)}</li>" for x in value) + "</ul>"
        return f"<p>{esc(', '.join(value))}</p>"
    out = []
    style = cv.get("entries", "title_first")
    for x in value:
        dates = show_range(x, cv)
        if name == "education":
            out.append(entry(x["institution"], join(x["degree"], x["field_of_study"]), dates, f"<p>GPA: {esc(x['gpa'])}</p>" if x["gpa"] else "", style=style))
        elif name == "experience":
            out.append(entry(x["title"], x["company"], dates, bullets(x), x["location"], style))
        elif name == "projects":
            out.append(entry(x["name"], join(*x["technologies"]), dates, bullets(x) + (f"<p>{esc(x['url'])}</p>" if x["url"] else ""), style="title_first" if style == "company_first" else style))
        elif name == "activities":
            out.append(entry(x["role"], x["organization"], dates, f"<p>{esc(x['description'])}</p>", style=style))
        else:  # certifications, awards, publications
            out.append(entry(x.get("name") or x["title"], x.get("issuer") or x.get("venue"), dates, style="title_first" if style == "company_first" else style))
    return "".join(out)


def contact(cv):
    return [x for x in (cv["email"], cv["phone"], cv["location"], *cv["links"]) if x]


def render_html(cv):
    def sections(names):
        parts = []
        for name in names:
            body = section_body(name, cv)
            if body:
                css = ' class="break"' if cv.get("break_before") == name else ""
                parts.append(f"<section{css}><h2>{TITLES[cv['lang']][name]}</h2>{body}</section>")
        return "".join(parts)

    layout, name = cv["layout"], f"<h1>{esc(cv['name'])}</h1>"
    line = f"<p>{esc(' | '.join(contact(cv)))}</p>"
    main_only = [s for s in MAIN if s not in SIDE]
    if layout in ("classic", "modern"):
        body = f'<div class="sheet"><header>{name}{line}</header>{sections(MAIN)}'
    elif layout == "banner":
        body = f'<div><header><div class="photo"></div>{name}{line}</header><main>{sections(MAIN)}</main>'
    elif layout == "sidebar_left":
        body = f'<div><div class="cols"><aside>{name}{sections(SIDE)}</aside><main>{sections(main_only)}</main></div>'
    elif layout == "sidebar_right":
        body = f'<div><header>{name}</header><div class="cols"><main>{sections(main_only)}</main><aside>{sections(SIDE)}</aside></div>'
    else:  # two_column
        left = ["summary", "experience", "education", "activities"]
        right = ["projects", "skills", "certifications", "awards", "publications", "languages"]
        body = f'<div><header>{name}{line}</header><div class="cols"><main>{sections(left)}</main><aside>{sections(right)}</aside></div>'
    if cv.get("injection"):
        body += f'<p class="injection">{esc(cv["injection"])}</p>'
    return f'<!doctype html><html lang="{cv["lang"]}"><meta charset="utf-8"><style>{BASE_CSS}{LAYOUT_CSS[layout]}{cv.get('css', '')}</style><body>{body}</div></body></html>'


def html_to_pdf(text):
    browser = next((b for b in BROWSERS if Path(b).is_file()), None)
    if not browser:
        sys.exit("Microsoft Edge or Chrome is needed to render the PDFs.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        source, target = Path(tmp) / "cv.html", Path(tmp) / "cv.pdf"
        source.write_text(text, encoding="utf-8")
        subprocess.run(
            [browser, "--headless", "--disable-gpu", "--no-first-run", f"--user-data-dir={tmp}/profile",
             "--no-pdf-header-footer", f"--print-to-pdf={target}", source.as_uri()],
            check=True, capture_output=True, timeout=90)
        return target.read_bytes()


def page_image(page, dpi):
    pix = page.get_pixmap(dpi=dpi)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def degrade(image, angle, blur, background, seed):
    """Imitate a scan or a photo: slight rotation, blur, grain, lower contrast."""
    image = image.rotate(angle, expand=True, fillcolor=background, resample=Image.Resampling.BICUBIC)
    image = image.filter(ImageFilter.GaussianBlur(blur))
    image = ImageEnhance.Contrast(image).enhance(0.85)
    rng = random.Random(seed)
    grain = Image.frombytes("L", (256, 256), bytes(rng.randrange(0, 26) for _ in range(256 * 256)))
    tiled = Image.new("L", image.size)
    for x in range(0, image.width, 256):
        for y in range(0, image.height, 256):
            tiled.paste(grain, (x, y))
    return ImageChops.subtract(image, Image.merge("RGB", [tiled] * 3))


def add_image_page(doc, image):
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=60)
    page = doc.new_page(width=595, height=842)
    page.insert_image(page.rect, stream=buffer.getvalue())


def build(resume_id):
    cv = RESUMES[resume_id]
    kind = cv["kind"]
    target = (TO_PRINT if kind == "print" else OUT) / f"{resume_id}.{EXTENSION[kind]}"
    pdf = html_to_pdf(render_html(cv))
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    pages = doc.page_count
    seed = int(resume_id[2:])
    if kind in ("text_pdf", "print"):
        target.write_bytes(pdf)
    elif kind == "png_sim":
        page_image(doc[0], 130).save(target)
    elif kind == "jpg_sim":
        degrade(page_image(doc[0], 170), cv.get("angle", 4), 0.8, (96, 88, 80), seed).save(target, quality=70)
    else:
        result = pymupdf.open()
        for number, page in enumerate(doc):
            if kind == "hybrid" and number == 0:
                result.insert_pdf(doc, from_page=0, to_page=0)
            else:
                add_image_page(result, degrade(page_image(page, 170), cv.get("angle", 1.2), 0.7, (255, 255, 255), seed))
        result.save(target)
    return f"{resume_id}: {pages} page(s), {kind} -> {target.relative_to(ROOT)}"


def scans_to_pdf():
    """The scan app saved one JPG per page. The image bytes go into the PDF unchanged."""
    for resume_id, names in SCANS.items():
        doc = pymupdf.open()
        for name in names:
            page = doc.new_page(width=595, height=842)
            page.insert_image(page.rect, filename=str(ROOT / "data" / "scans" / name))
        doc.save(OUT / f"{resume_id}.pdf")
        print(f"{resume_id}: {len(names)} scanned page(s)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="*", help="default: all")
    parser.add_argument("--force", action="store_true", help="overwrite existing generated files")
    parser.add_argument("--scans", action="store_true", help="only build the PDFs from data/scans/")
    args = parser.parse_args()
    if args.scans:
        return scans_to_pdf()
    OUT.mkdir(parents=True, exist_ok=True)
    TO_PRINT.mkdir(parents=True, exist_ok=True)
    todo = []
    for resume_id in args.ids or RESUMES:
        folder = TO_PRINT if RESUMES[resume_id]["kind"] == "print" else OUT
        exists = (folder / f"{resume_id}.{EXTENSION[RESUMES[resume_id]['kind']]}").exists()
        if exists and not args.force:
            print(f"{resume_id}: exists, skipped")
        else:
            todo.append(resume_id)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for line in pool.map(build, todo):
            print(line)


if __name__ == "__main__":
    main()
