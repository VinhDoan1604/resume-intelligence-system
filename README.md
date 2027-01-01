# Resume Intelligence System

Extracts structured data from resumes (text PDF, scanned PDF, JPG, PNG) and answers questions about the
candidates with quotes from the source pages. Results, experiments and error analysis are in [REPORT.md](REPORT.md).

## Setup

You need an OpenAI API key, except for `eval`, which replays saved responses.

```bash
cp .env.example .env      # then put your key in LLM_API_KEY; leave the other lines empty
```

**Docker**

```bash
docker compose build
docker compose run --rm app python run.py --help
```

Put `docker compose run --rm app` in front of every command below. The repo folder is mounted, so the output and the
index stay on your computer between runs. Use paths inside the repo folder.

**Or Python 3.13**

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux, macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The embedding model (0.47 GB) is downloaded once, at the first `index` or `ask`. The Docker image contains it.

## Run

```bash
python run.py extract --input data/resumes --output out/json
python run.py index   --input data/resumes
python run.py ask     --questions questions.jsonl --output answers.jsonl
python run.py eval    --labels labels/ --output metrics.json
```

- **extract** writes one JSON file per resume, valid against `resume.schema.json`. A broken file also gets a valid JSON,
  with empty fields and the reason in `processing`.
- **index** takes a folder with resumes, with extracted JSON files, or with both. It replaces the previous index. Resumes that were
  already extracted are not sent to the API again.
- **ask** reads lines like `{"id": "1", "question": "Who knows Docker?"}` and writes
  `{"id", "answer", "citations": [{"resume_id", "page", "quote"}], "answerable"}`.
- **eval** reproduces every metric of the report table by table, including the experiments, without a key and at no cost.
  - `--live` calls the API for everything instead. Results then vary a little between runs.
  - `--experiments` also runs the experiments for labels whose responses are not saved.
  - A second file, `metrics_details.json`, holds every answer, verdict and extraction difference.

Exit code 0 means success. With a missing or rejected key, or no credit, `extract` and `ask` still write every file or line, explain the
problem and exit with code 2.

## Models

| Use | Model |
|---|---|
| Reading scans and images, extraction, answering | `gpt-6-luna` through the OpenAI API (`LLM_MODEL`) |
| Judge in `eval` | `gpt-6.1-terra` through the OpenAI API (`JUDGE_MODEL`) |
| Embeddings | `intfloat/multilingual-e5-small`, local, on the CPU |

## Cost

Calculated from the token counts of the saved runs, at 0.10 / 0.01 / 0.50 USD per million input / cached input / output tokens.
The judge costs 1.00 / 0.05 / 5.00 USD and is used only by `eval`, not by `extract`, `index` or `ask`.

| | Cost | Time (p50 / p95) |
|---|---|---|
| One resume | 0.0011 USD | 8 s / 13 s |
| One question, 24 resumes indexed | 0.0021 USD | 4 s / 14 s |
| **30 resumes and 36 questions** (estimate from the two rows above) | **about 0.11 USD** | |

Eight resumes or questions are processed at the same time.

## Good to know

- Resume text and page images are sent to the OpenAI API.
- `resume_id` is the file name without its extension. Files that differ only in the extension get it added: `cv_pdf`, `cv_png`.
- Pages are counted from 1.
- "Does anyone know X?" has `answerable: false` when no resume mentions X.
- "Most relevant candidate" questions use `job_description.md`.
- A question that failed because of an API problem has an answer starting with "System error", so it is not mistaken for a refusal.

## Files

```
run.py                command line
src/reader.py         file -> text and picture per page (text layer or vision model)
src/extract.py        pages -> JSON
src/index.py embed.py chunks and vectors
src/ask.py citations.py   choose candidates, answer, check quotes
src/evaluate.py metrics.py   evaluation
src/llm.py            the only place that calls the API
prompts/              all prompts
data/ labels/         dataset and labels, see data/README.md
eval_cache/           saved model responses used by eval
tests/                python -m pytest
```
