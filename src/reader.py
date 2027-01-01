"""Turn a resume file into pages of text.

Each page is {"page": n, "text": str, "source": "text" | "vision" | "failed", "error": str | None}.
A PDF page with a usable text layer is read directly; any other page goes to the vision model.
"""
import base64
import hashlib
import io

import numpy as np
import pymupdf
from PIL import Image, ImageOps

from src import config, llm

TRANSCRIBE_PROMPT = (config.PROMPTS_DIR / "transcribe.md").read_text(encoding="utf-8")
INVISIBLE = 3  # PDF text render mode used by scan apps for their hidden OCR layer


def read_pages(path):
    """Returns (pages, images). images maps a page number to the picture of that page."""
    file_id = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.suffix.lower() == ".pdf":
        return _read_pdf(path, file_id)
    with Image.open(path) as image:
        image = straighten(prepare_image(image))
        return [_transcribe(1, image, file_id)], {1: image}


def _read_pdf(path, file_id):
    pages, images = [], {}
    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise ValueError("the PDF is password protected")
        for number, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            images[number] = _render(page)
            if needs_vision(page, text):
                images[number] = straighten(images[number])
                pages.append(_transcribe(number, images[number], file_id))
            else:
                pages.append(_page(number, text + _hidden_links(page, text), "text"))
    return pages, images


def _page(number, text, source, error=None):
    return {"page": number, "text": text, "source": source, "error": error}


def needs_vision(page, text):
    """True when the text layer is missing, broken or only a scan app's OCR."""
    letters = [c for c in text if not c.isspace()]
    if len(letters) < config.MIN_PAGE_CHARS:
        # A blank page has nothing to look at, so it does not need a call.
        return bool(letters or page.get_images() or page.get_drawings())
    # Fonts without a character map produce replacement or private-use characters.
    broken = sum(c == "\ufffd" or "\ue000" <= c <= "\uf8ff" or ord(c) < 32 for c in letters)
    if broken / len(letters) > 0.1:
        return True
    spans = page.get_texttrace()
    hidden = sum(len(s["chars"]) for s in spans if s["type"] == INVISIBLE)
    return hidden > 0.5 * sum(len(s["chars"]) for s in spans)


def _hidden_links(page, text):
    """Links behind words or icons ("LinkedIn") are not part of the visible text."""
    targets = []
    for link in page.get_links():
        uri = (link.get("uri") or "").removeprefix("mailto:").removeprefix("tel:")
        if uri and uri not in targets and uri.split("://")[-1].rstrip("/") not in text:
            targets.append(uri)
    return "\n\nLink targets on this page:\n" + "\n".join(targets) if targets else ""


def _render(page):
    zoom = config.MAX_IMAGE_SIDE / max(page.rect.width, page.rect.height)
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def prepare_image(image):
    """Upright RGB image on a white background, at most MAX_IMAGE_SIDE pixels."""
    image = ImageOps.exif_transpose(image).convert("RGBA")
    white = Image.new("RGBA", image.size, "white")
    image = Image.alpha_composite(white, image).convert("RGB")
    image.thumbnail((config.MAX_IMAGE_SIDE, config.MAX_IMAGE_SIDE))
    return image


def find_tilt(image):
    """Degrees to turn the image so that its text lines are horizontal.

    Tries angles on a small copy. With horizontal lines, rows full of text and empty rows alternate,
    so the amount of ink changes most from one row to the next.
    """
    gray = image.convert("L")
    gray.thumbnail((500, 500))
    blocks = gray.resize((max(1, gray.width // 16), max(1, gray.height // 16)), Image.Resampling.BOX)
    around = np.asarray(blocks.resize(gray.size, Image.Resampling.BILINEAR), dtype=np.float32)
    # Ink is darker than what is around it. This also works in the shadow part of a photo.
    ink = np.clip((around - np.asarray(gray, dtype=np.float32)) / (around + 1), 0, 1)
    ink = Image.fromarray((ink * 255).astype(np.uint8))

    def score(angle):
        rows = np.asarray(ink.rotate(angle, resample=Image.Resampling.BILINEAR), dtype=np.float32).sum(axis=1)
        return (np.diff(rows) ** 2).sum()

    best = max(sorted(range(-20, 21), key=abs), key=score)  # without any ink this gives 0
    return max([best, *np.arange(best - 1, best + 1.01, 0.25)], key=score)


def straighten(image):
    angle = find_tilt(image)
    if abs(angle) < config.MIN_TILT:
        return image
    image = image.rotate(angle, expand=True, fillcolor="white", resample=Image.Resampling.BICUBIC)
    image.thumbnail((config.MAX_IMAGE_SIDE, config.MAX_IMAGE_SIDE))
    return image


def image_part(image):
    """The image as a content part of an API message."""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url, "detail": "high"}}


def _transcribe(number, image, file_id):
    try:
        text = llm.call(
            "transcribe", TRANSCRIBE_PROMPT,
            [{"type": "text", "text": "Transcribe this resume page."}, image_part(image)],
            config.TRANSCRIBE_EFFORT, input_id=[file_id, number, config.MAX_IMAGE_SIDE, config.MIN_TILT],
        )
    except llm.LLMError as error:  # one bad page must not lose the other pages
        return _page(number, "", "failed", f"page {number}: {error}")
    return _page(number, "" if text == "[empty page]" else text, "vision")
