"""Paths and settings shared by all commands."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "resume.schema.json"
PROMPTS_DIR = ROOT / "prompts"

# Variables already set in the shell win over .env.
load_dotenv(ROOT / ".env")

# Anchored to the repo, not the current directory, so `index` and `ask` always
# find the same state. The override lets tests run without touching it.
STATE_DIR = Path(os.environ.get("RESUME_STATE_DIR", ROOT / ".state" / "main"))
INDEX_PATH = STATE_DIR / "index.json"
DOCS_DIR = STATE_DIR / "docs"  # page text and extracted content, one file per resume version
EXTRACTED_PATH = STATE_DIR / "extracted.json"  # resume_id -> file in docs/

RESUME_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png"}

# --- model
LLM_MODEL = os.environ.get("LLM_MODEL", "").strip() or "gpt-6-luna"
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "").strip() or "https://api.openai.com/v1"
EXTRACT_EFFORT = "low"
TRANSCRIBE_EFFORT = "low"
MAX_OUTPUT_TOKENS = 16000  # includes reasoning tokens
REQUEST_TIMEOUT = 180  # seconds
MAX_ATTEMPTS = 4  # for temporary errors only
WORKERS = 8  # resumes or questions processed at the same time

# Official OpenAI prices, USD per 1M tokens: input, cached input, output.
# A model that is not listed is reported with tokens only, never a guessed cost.
PRICES = {"gpt-6-luna": (0.10, 0.01, 0.50), "gpt-6.1-terra": (1.00, 0.05, 5.00)}

# --- reading pages
MIN_PAGE_CHARS = 50  # fewer visible characters: the page is treated as an image
MAX_IMAGE_SIDE = 2048  # pixels, long side of the image sent to the model
# E11. The extract step gets a picture of each page together with its text.
PAGE_IMAGES = os.environ.get("PAGE_IMAGES", "1").strip() != "0"
MIN_TILT = 2  # degrees: scans and photos tilted at least this much are turned straight

# --- search
EMBED_MODEL = "intfloat/multilingual-e5-small"
MODEL_CACHE = Path(os.environ.get("MODEL_CACHE", ROOT / ".cache" / "models"))
CHUNK_WORDS = 120  # about 200 tokens
CHUNK_OVERLAP = 25
TOP_K = 5  # chunks used to answer a question about one candidate

# --- answering
JOB_DESCRIPTION_PATH = ROOT / "job_description.md"

# Each improvement can be switched off in the shell, to measure it. The baseline is
# SEARCH_SCOPE=all SELECT_EACH=0 CALCULATE_MONTHS=0 ANSWER_EFFORT=low
# E1. "selected": search only the resumes chosen by the select step. "all": search every resume.
SEARCH_SCOPE = os.environ.get("SEARCH_SCOPE", "").strip() or "selected"
# E6. Effort of the select step; "medium" gave no clear gain.
SELECT_EFFORT = os.environ.get("SELECT_EFFORT", "").strip() or "low"
# E7. The select step gives a decision for every candidate instead of a list of ids,
# and the answer step gets these decisions.
SELECT_EACH = os.environ.get("SELECT_EACH", "1").strip() != "0"
# E8. The length of work experience is calculated in code, not by the model.
CALCULATE_MONTHS = os.environ.get("CALCULATE_MONTHS", "1").strip() != "0"
# E10. Effort of the answer step.
ANSWER_EFFORT = os.environ.get("ANSWER_EFFORT", "").strip() or "medium"

# --- evaluation
RESUMES_DIR = ROOT / "data" / "resumes"  # used when the labels folder has no dataset.json
EVAL_CACHE_DIR = ROOT / "eval_cache"  # saved model responses, part of the repo
# Not the model of the system, so that the judge does not share its mistakes.
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "").strip() or "gpt-6.1-terra"
JUDGE_EFFORT = "medium"
