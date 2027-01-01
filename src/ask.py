"""ask: one JSON answer line per question line."""
import datetime
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from src import citations, config, embed, llm
from src.common import UserError, write_text

SELECT_PROMPT = (config.PROMPTS_DIR / "select.md").read_text(encoding="utf-8")
SELECT_EACH_PROMPT = (config.PROMPTS_DIR / "select_each.md").read_text(encoding="utf-8")
ANSWER_PROMPT = (config.PROMPTS_DIR / "answer.md").read_text(encoding="utf-8")


def _object(**properties):
    return {"type": "object", "additionalProperties": False, "required": list(properties), "properties": properties}


SELECT_SCHEMA = _object(
    scope={"type": "string", "enum": ["single", "multi", "none"]},
    resume_ids={"type": "array", "items": {"type": "string"}},
    search_query={"type": "string"},
)
SELECT_EACH_SCHEMA = _object(
    scope=SELECT_SCHEMA["properties"]["scope"],
    search_query={"type": "string"},
    candidates={"type": "array", "items": _object(
        resume_id={"type": "string"}, finding={"type": "string"}, needed={"type": "boolean"})},
)
ANSWER_SCHEMA = _object(
    answerable={"type": "boolean"},
    answer={"type": "string"},
    citations={"type": "array", "items": _object(
        resume_id={"type": "string"}, page={"type": "integer"}, quote={"type": "string"})},
)


def read_questions(path):
    """Return [(id, question)]. question is None when the line is unusable."""
    path = Path(path)
    if not path.is_file():
        raise UserError(f"Questions file not found: {path}")
    questions = []
    # utf-8-sig also accepts files saved with a BOM by Windows tools.
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            item = None
        if not isinstance(item, dict):
            item = {}
        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            print(f"ask: line {number} has no valid question", file=sys.stderr)
            question = None
        questions.append((item.get("id", f"line_{number}"), question))
    return questions


def clean_answer(text):
    """Remove the model's own citation marks: private-use characters around text such as "cite cv01"."""
    return re.sub(r" *\ue200[^\ue201]*\ue201", "", text).strip()


def make_answer(question_id, answer, citations=(), answerable=False):
    return {
        "id": question_id,
        "answer": answer,
        "citations": list(citations),
        "answerable": answerable,
    }


def compact(content):
    """Candidate data without empty fields and page numbers, to save tokens."""
    if isinstance(content, dict):
        return {k: compact(v) for k, v in content.items() if k != "page" and v not in (None, [], False)}
    if isinstance(content, list):
        return [compact(v) for v in content]
    return content


def worked_months(jobs, today):
    """Set of months (as numbers) covered by these jobs, or None if a date is missing or has no month.

    First and last month both count; for a current job the running month does not.
    """
    def number(date):
        return int(date[:4]) * 12 + int(date[5:7]) - 1

    months = set()
    for job in jobs:
        start, end = job["start_date"], job["end_date"]
        if job["is_current"]:
            last = number(today) - 1
        elif end and len(end) >= 7:
            last = number(end)
        else:
            return None
        if not start or len(start) < 7:
            return None
        months.update(range(number(start), last + 1))
    return months


def describe_experience(content, today):
    """One line with the length of each job and the total, where overlapping months count once."""
    parts = []
    for job in content["experience"]:
        months = worked_months([job], today)
        parts.append(f"{job['title'] or job['company']}: {'unknown' if months is None else len(months)} months")
    total = worked_months(content["experience"], today)
    if total is not None:
        parts.append(f"total without double counting: {len(total)} months ({len(total) // 12} years {len(total) % 12} months)")
    return "; ".join(parts)


class Assistant:
    """Answers questions about one index."""

    def __init__(self, index, today=None):
        self.resumes = {r["resume_id"]: r for r in index["resumes"]}
        self.chunks = index["chunks"]
        self.vectors = np.array(index["vectors"], dtype=np.float32)
        self.pages = {(r["resume_id"], p["page"]): p["text"] for r in index["resumes"] for p in r["pages"]}
        self.today = today or datetime.date.today().isoformat()
        self.job = ""
        if config.JOB_DESCRIPTION_PATH.is_file():
            self.job = config.JOB_DESCRIPTION_PATH.read_text(encoding="utf-8")

    def candidate_json(self, resume_ids):
        lines = []
        for i in resume_ids:
            content = self.resumes[i]["content"]
            data = {"resume_id": i, **compact(content)}
            if config.CALCULATE_MONTHS and content["experience"]:
                data["calculated_experience_length"] = describe_experience(content, self.today)
            lines.append(json.dumps(data, ensure_ascii=False))
        return "\n".join(lines)

    def select(self, question):
        """Look at the data of ALL resumes and decide which ones matter."""
        # The question comes last, so the long first part can be served from the API's prompt cache.
        user = (f"<candidates>\n{self.candidate_json(self.resumes)}\n</candidates>\n\n"
                f"<job_description>\n{self.job}\n</job_description>\n\nToday: {self.today}\n\n"
                f"<question>\n{question}\n</question>")
        if config.SELECT_EACH:
            plan = llm.call("select", SELECT_EACH_PROMPT, user, config.SELECT_EFFORT, SELECT_EACH_SCHEMA)
            needed = [c for c in plan.pop("candidates") if c["needed"] and c["resume_id"] in self.resumes]
            plan["resume_ids"] = [c["resume_id"] for c in needed]
            plan["findings"] = {c["resume_id"]: c["finding"] for c in needed}
        else:
            plan = llm.call("select", SELECT_PROMPT, user, config.SELECT_EFFORT, SELECT_SCHEMA)
        plan["resume_ids"] = [i for i in dict.fromkeys(plan["resume_ids"]) if i in self.resumes]
        return plan

    def search(self, query, k=None, resume_ids=()):
        """The k chunks closest to the query, best first. All of them without k.

        With `resume_ids`, only chunks of these resumes."""
        scores = self.vectors @ embed.embed_query(query)
        ranking = [self.chunks[i] for i in np.argsort(-scores, kind="stable")]
        return [c for c in ranking if not resume_ids or c["resume_id"] in resume_ids][:k]

    def retrieve(self, question, plan, k=None):
        """The chunks used for a question about one candidate. `eval` measures exactly this ranking."""
        only = plan["resume_ids"] if config.SEARCH_SCOPE == "selected" else ()
        return self.search(plan["search_query"].strip() or question, k, only)

    def context(self, question, plan):
        """Text for the answer step: whole resumes for several candidates, otherwise the best chunks."""
        if plan["scope"] == "multi" and plan["resume_ids"]:
            blocks = [(i, p["page"], p["text"]) for i in plan["resume_ids"] for p in self.resumes[i]["pages"]]
            data = f"<candidate_data>\n{self.candidate_json(plan['resume_ids'])}\n</candidate_data>\n\n"
        else:
            found = self.retrieve(question, plan, config.TOP_K)
            blocks = [(c["resume_id"], c["page"], c["text"]) for c in found]
            data = ""
        texts = "\n\n".join(
            f'<resume resume_id="{i}" candidate="{self.resumes[i]["content"]["name"]}" page="{page}">\n{text}\n</resume>'
            for i, page, text in blocks)
        if plan.get("findings") and plan["scope"] == "multi":
            data += ("<first_check>\nA first look at all resumes found these candidates. Go through every line: confirm it "
                     "with the resume text, then include the candidate or say why not. Counts must match your list.\n"
                     + "\n".join(f"{i} {self.resumes[i]['content']['name']}: {finding}"
                                 for i, finding in plan["findings"].items()) + "\n</first_check>\n\n")
        if config.CALCULATE_MONTHS:
            lines = [f"{i} {self.resumes[i]['content']['name']}: {describe_experience(self.resumes[i]['content'], self.today)}"
                     for i in plan["resume_ids"] if self.resumes[i]["content"]["experience"]]
            if lines:
                data += ("<work_experience_length>\nCalculated by a program from the dates in the resumes. "
                         "Use these numbers, do not add up months yourself.\n" + "\n".join(lines)
                         + "\n</work_experience_length>\n\n")
        return data + texts

    def answer(self, question_id, question):
        return self.answer_with_plan(question_id, question, self.select(question))

    def answer_with_plan(self, question_id, question, plan):
        user = (f"{self.context(question, plan)}\n\n<job_description>\n{self.job}\n</job_description>\n\n"
                f"Today: {self.today}\n\n<question>\n{question}\n</question>")
        result = llm.call("answer", ANSWER_PROMPT, user, config.ANSWER_EFFORT, ANSWER_SCHEMA)
        quotes = citations.verify(result["citations"], self.pages)
        if result["answerable"] and not quotes:
            user += "\n\nYour last answer had no quote that appears in the resume text. Copy the quotes exactly."
            result = llm.call("answer", ANSWER_PROMPT, user, config.ANSWER_EFFORT, ANSWER_SCHEMA)
            quotes = citations.verify(result["citations"], self.pages)
            if result["answerable"] and not quotes:  # an answer without evidence is not given
                return make_answer(question_id, "I cannot find evidence for this in the resumes.")
        text = clean_answer(result["answer"]) or "The resumes do not give this information."
        return make_answer(question_id, text, quotes if result["answerable"] else (), result["answerable"])


def answer_all(assistant, questions):
    """Returns (answers, fatal error or None). A failed question never looks like a real refusal."""
    def work(item):
        question_id, question = item
        if question is None:
            return make_answer(question_id, "System error: this line has no valid question."), None
        if not assistant.resumes:
            return make_answer(question_id, "No readable resume is indexed."), None
        try:
            return assistant.answer(question_id, question), None
        except (llm.LLMError, llm.LLMFatalError) as error:
            print(f"ask: question {question_id}: {error}", file=sys.stderr)
            return make_answer(question_id, f"System error: {error}"), error

    with ThreadPoolExecutor(config.WORKERS) as pool:
        results = list(pool.map(work, questions))
    return [r[0] for r in results], next((r[1] for r in results if isinstance(r[1], llm.LLMFatalError)), None)


def run(questions_path, output_path):
    questions = read_questions(questions_path)
    if config.INDEX_PATH.is_file():
        assistant = Assistant(json.loads(config.INDEX_PATH.read_text(encoding="utf-8")))
        answers, fatal = answer_all(assistant, questions)
    else:
        fatal = UserError("No index found. Run `python run.py index --input <dir>` first.")
        answers = [make_answer(question_id, f"System error: {fatal}") for question_id, _ in questions]
    write_text(output_path, "".join(json.dumps(a, ensure_ascii=False) + "\n" for a in answers))
    print(f"ask: wrote {len(answers)} answer(s) to {output_path}")
    print(f"ask: {llm.summary()}")
    if fatal:
        raise fatal  # every line was still written
    return 0
