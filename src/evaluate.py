"""eval: run the whole pipeline on the labeled data and compute every reported metric.

Model responses saved in eval_cache/ are reused, so the numbers can be reproduced without an API key.
A changed prompt, model, setting or file needs a new response, which is then saved. `--live` ignores
the saved responses and does not change them. The state of `index` and `ask` is never touched.
"""
import csv
import datetime
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src import config, embed, extract, index, llm, metrics
from src.ask import Assistant
from src.citations import find_quote
from src.common import UserError, list_resumes, require_dir, write_json

JUDGE_PROMPT = (config.PROMPTS_DIR / "judge.md").read_text(encoding="utf-8")
VERDICTS = ["correct", "partial", "incorrect"]
JUDGE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["reason", "verdict"],
    "properties": {"reason": {"type": "string"}, "verdict": {"type": "string", "enum": VERDICTS}},
}
SPLITS = ["dev", "test"]

# Improvement experiments: each one changes one setting of the same baseline. "final" has all that helped.
BASELINE = {"SEARCH_SCOPE": "all", "SELECT_EFFORT": "low", "SELECT_EACH": False, "CALCULATE_MONTHS": False,
            "ANSWER_EFFORT": "low"}
EXPERIMENTS = {
    "baseline": {},
    "E1 search only selected resumes": {"SEARCH_SCOPE": "selected"},
    "E6 select effort medium": {"SELECT_EFFORT": "medium"},
    "E7 decision for every candidate": {"SELECT_EACH": True},
    "E8 months calculated in code": {"CALCULATE_MONTHS": True},
    "E10 answer effort medium": {"ANSWER_EFFORT": "medium"},
    "final (E1+E7+E8+E10)": {"SEARCH_SCOPE": "selected", "SELECT_EACH": True, "CALCULATE_MONTHS": True,
                             "ANSWER_EFFORT": "medium"},
}
RECALL_K = [1, 3, 5]


# --- labels

def load_labels(folder):
    """Returns (dataset, extraction labels, questions). Missing files give empty labels."""
    def read(name, default):
        path = folder / name
        return path.read_text(encoding="utf-8-sig") if path.is_file() else default

    try:
        dataset = json.loads(read("dataset.json", "{}"))
        ie_gold = json.loads(read("ie_gold.json", "{}"))
        questions = [json.loads(line) for line in read("qa_gold.jsonl", "").split("\n") if line.strip()]
    except json.JSONDecodeError as error:
        raise UserError(f"The labels in {folder} are not valid JSON: {error}") from error
    return dataset, ie_gold, questions


def find_resumes(dataset):
    """[(resume_id, path)] of the labeled dataset, or of data/resumes without a dataset.json."""
    if "resumes" not in dataset:
        return list_resumes(require_dir(config.RESUMES_DIR))
    folder = require_dir(config.ROOT / dataset["resumes_dir"])
    resumes = [(r["resume_id"], folder / r["file"]) for r in dataset["resumes"]]
    missing = [path.name for _, path in resumes if not path.is_file()]
    if missing:
        raise UserError(f"Resumes missing in {folder}: {', '.join(missing)}")
    return resumes


# --- running the system

def ask_question(assistant, question):
    """Answer one labeled question and keep what the metrics need."""
    llm.set_item(question["id"])
    result = {"id": question["id"], "error": None, "plan": None, "answer": None, "ranking": []}
    try:
        result["plan"] = assistant.select(question["question"])
        if question["type"] == "single" and question["answerable"]:
            result["ranking"] = assistant.retrieve(question["question"], result["plan"])
        result["answer"] = assistant.answer_with_plan(question["id"], question["question"], result["plan"])
    except llm.LLMError as error:
        result["error"] = str(error)
    return result


def judge(question, expected, answer):
    """{"reason", "verdict"} of the LLM judge."""
    text = (f"<question>\n{question}\n</question>\n\n<expected_answer>\n{expected}\n</expected_answer>\n\n"
            f"<system_answer>\n{answer}\n</system_answer>")
    return llm.call("judge", JUDGE_PROMPT, text, config.JUDGE_EFFORT, JUDGE_SCHEMA, model=config.JUDGE_MODEL)


def grade(question, result):
    """Verdict for an answerable question. A refusal or an error is wrong without asking the judge."""
    llm.set_item(question["id"])
    if result["error"]:
        return {"reason": f"system error: {result['error']}", "verdict": "incorrect"}
    if not result["answer"]["answerable"]:
        return {"reason": "the system refused an answerable question", "verdict": "incorrect"}
    return judge(question["question"], question["expected_answer"], result["answer"]["answer"])


def parallel(function, items):
    with ThreadPoolExecutor(config.WORKERS) as pool:
        return list(pool.map(function, items))


# --- scores

def score_extraction(ie_gold, contents, info):
    """Scores per split, and per input type and layout inside it. Also returns all differences."""
    compared = {i: metrics.compare_resume(contents[i], gold) for i, gold in ie_gold.items()}
    scores = {}
    for split in SPLITS:
        ids = [i for i in ie_gold if (info.get(i, {}).get("split") or "test") == split]
        if not ids:
            continue
        scores[split] = metrics.extraction_scores([compared[i][0] for i in ids])
        for group in ("input_type", "layout"):
            names = sorted({info[i][group] for i in ids if group in info.get(i, {})})
            scores[split][f"by_{group}"] = {
                name: {"resumes": len(members), **metrics.prf(
                    [compared[i][0][f] for i in members for f in metrics.MAIN_FIELDS])}
                for name in names for members in [[i for i in ids if info[i][group] == name]]}
    return scores, {i: differences for i, (_, differences) in compared.items()}


def score_retrieval(items):
    """`items` is [(question, result)] of one split."""
    single = [(q["sources"], r["ranking"]) for q, r in items if q["type"] == "single" and q["answerable"]]
    several = [({s["resume_id"] for s in q["sources"]}, set(r["plan"]["resume_ids"]) if r["plan"] else set())
               for q, r in items if q["type"] in ("multi", "comparison") and q["answerable"]]
    found = sum(len(gold & chosen) for gold, chosen in several)
    return {
        "single_questions": len(single),
        **{f"recall_at_{k}": metrics.mean([metrics.page_recall(c, s, k) for s, c in single]) for k in RECALL_K},
        "mrr": metrics.mean([metrics.reciprocal_rank(c, s) for s, c in single]),
        **{f"evidence_recall_at_{k}": metrics.mean([metrics.evidence_recall(c, s, k) for s, c in single])
           for k in RECALL_K},
        "candidate_selection": {  # questions about several people do not use the vector search
            "questions": len(several),
            "precision": metrics.ratio(found, sum(len(chosen) for _, chosen in several)),
            "recall": metrics.ratio(found, sum(len(gold) for gold, _ in several)),
        },
    }


def score_qa(items, verdicts, pages):
    """`items` is [(question, result)] of one split, `verdicts` maps question id to the judge's output."""
    answerable = [q for q, _ in items if q["answerable"]]
    refused = {q["id"] for q, r in items if r["answer"] and not r["answer"]["answerable"]}
    counts = Counter(verdicts[q["id"]]["verdict"] for q in answerable)
    good = cited = gold_total = gold_cited = 0
    for q, r in items:
        gold = metrics.gold_pages(q["sources"])
        quotes = r["answer"]["citations"] if r["answer"] else []
        right = [(c["resume_id"], c["page"]) for c in quotes if (c["resume_id"], c["page"]) in gold
                 and find_quote(c["quote"], pages[(c["resume_id"], c["page"])])]
        good, cited = good + len(right), cited + len(quotes)
        gold_cited, gold_total = gold_cited + len(set(right)), gold_total + len(gold)
    unanswerable = [q for q, _ in items if not q["answerable"]]
    return {
        "answer_correctness": metrics.ratio(counts["correct"], len(answerable)),
        "partial": counts["partial"],
        "correctness_by_type": {
            t: metrics.ratio(sum(verdicts[q["id"]]["verdict"] == "correct" for q in group), len(group))
            for t in ("single", "multi", "comparison") for group in [[q for q in answerable if q["type"] == t]]},
        "citation_accuracy": metrics.ratio(good, cited),
        "citation_recall": metrics.ratio(gold_cited, gold_total),
        "correct_refusal_rate": metrics.ratio(sum(q["id"] in refused for q in unanswerable), len(unanswerable)),
        "false_refusal_rate": metrics.ratio(sum(q["id"] in refused for q in answerable), len(answerable)),
        "system_errors": sum(r["error"] is not None for _, r in items),
    }


def check_judge(path):
    """Compare the judge with the person who graded the same answers in judge_human.csv."""
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8-sig")
    # Excel uses ";" in countries that write decimals with a comma.
    delimiter = ";" if text.split("\n")[0].count(";") > text.split("\n")[0].count(",") else ","
    rows = [r for r in csv.DictReader(text.splitlines(keepends=True), delimiter=delimiter)
            if (r.get("human") or "").strip()]
    for r in rows:
        r["human"] = r["human"].strip().lower()
        if r["human"] not in VERDICTS:
            raise UserError(f"{path.name}: verdict of {r['id']} must be one of {', '.join(VERDICTS)}")
    graded = parallel(lambda r: judge(r["question"], r["expected"], r["answer"]), rows)
    pairs = [(r["human"], g["verdict"]) for r, g in zip(rows, graded)]
    return {
        "agreement": metrics.ratio(sum(a == b for a, b in pairs), len(pairs)),
        "agreement_correct_or_not": metrics.ratio(
            sum((a == "correct") == (b == "correct") for a, b in pairs), len(pairs)),
        "kappa": metrics.kappa(pairs),
        "disagreements": [{"id": r["id"], "human": r["human"], "judge": g["verdict"], "reason": g["reason"]}
                          for r, g in zip(rows, graded) if r["human"] != g["verdict"]],
    }


def cost_and_latency(purposes, count, first=0):
    """Average cost and time per resume or question. Time is the sum of its API calls, without waiting.

    `first` is the position in llm.usage where the measured calls start."""
    entries = [e for e in llm.usage[first:] if e["purpose"] in purposes]
    seconds = {}
    for e in entries:
        seconds[e["item"]] = seconds.get(e["item"], 0) + e["seconds"]
    cost = llm.cost_usd(entries)
    return {
        "items": count,
        "api_calls": len(entries),
        "input_tokens": sum(e["input_tokens"] for e in entries),
        "cached_tokens": sum(e["cached_tokens"] for e in entries),
        "output_tokens": sum(e["output_tokens"] for e in entries),
        "cost_usd": None if cost is None else round(cost, 5),
        "cost_usd_per_item": None if cost is None or not count else round(cost / count, 6),
        "seconds_p50": metrics.percentile([round(s, 2) for s in seconds.values()], 50),
        "seconds_p95": metrics.percentile([round(s, 2) for s in seconds.values()], 95),
    }


def run_questions(built_index, questions, as_of):
    """Answer and grade all questions with the current settings. Returns (retrieval, qa, details)."""
    assistant = Assistant(built_index, as_of)
    pairs = list(zip(questions, parallel(lambda q: ask_question(assistant, q), questions)))
    to_grade = [(q, r) for q, r in pairs if q["answerable"]]
    verdicts = {q["id"]: v for (q, _), v in zip(to_grade, parallel(lambda p: grade(*p), to_grade))}
    retrieval, qa = {}, {}
    for split in SPLITS:
        items = [(q, r) for q, r in pairs if q.get("split", "test") == split]
        if items:
            retrieval[split] = score_retrieval(items)
            qa[split] = score_qa(items, verdicts, assistant.pages)
    details = [{
        **{k: q.get(k) for k in ("id", "split", "type", "question", "expected_answer")},
        "expected_answerable": q["answerable"], "expected_pages": sorted(metrics.gold_pages(q["sources"])),
        "answer": r["answer"], "error": r["error"], "judge": verdicts.get(q["id"]), "plan": r["plan"],
        "top_chunks": [[c["resume_id"], c["page"]] for c in r["ranking"][:max(RECALL_K)]],
    } for q, r in pairs]
    return retrieval, qa, details


def run_experiments(built_index, questions, as_of, new_responses):
    """The before/after table. Without `new_responses` only saved ones are used, so it costs nothing."""
    original = {name: getattr(config, name) for name in BASELINE}
    table, details = {}, {}
    llm.saved_only = not new_responses
    try:
        for name, change in EXPERIMENTS.items():
            for setting, value in {**BASELINE, **change}.items():
                setattr(config, setting, value)
            first = len(llm.usage)
            retrieval, qa, details[name] = run_questions(built_index, questions, as_of)
            table[name] = {"settings": {k.lower(): v for k, v in {**BASELINE, **change}.items()}, "retrieval": retrieval,
                           "qa": qa, "cost": cost_and_latency({"select", "answer"}, len(questions), first)}
    except llm.NotSavedError:
        print("eval: experiments skipped, their responses are not saved for these labels (--experiments runs them)")
        return None, None
    finally:
        llm.saved_only = False
        for setting, value in original.items():
            setattr(config, setting, value)
    return table, details


def extraction_without_images(resumes, ie_gold, info, as_of, new_responses):
    """E11: the extraction scores when the model gets only the text of each page."""
    original, first = config.PAGE_IMAGES, len(llm.usage)
    config.PAGE_IMAGES, llm.saved_only = False, not new_responses
    try:
        documents, fatal = extract.process_all(resumes, as_of, use_state=False)
    finally:
        config.PAGE_IMAGES, llm.saved_only = original, False
    if isinstance(fatal, llm.NotSavedError):
        print("eval: extraction without images skipped, its responses are not saved (--experiments runs it)")
        return None
    if fatal:
        raise fatal
    contents = {i: d["content"] for (i, _), d in zip(resumes, documents)}
    return {"extraction": score_extraction(ie_gold, contents, info)[0],
            "cost": cost_and_latency({"transcribe", "extract"}, len(resumes), first)}


# --- command

def run(labels_dir, output_path, live=False, experiments=False):
    folder = require_dir(labels_dir)
    dataset, ie_gold, questions = load_labels(folder)
    llm.saved_dir = None if live else config.EVAL_CACHE_DIR
    embed.saved_dir = config.EVAL_CACHE_DIR  # local model: always the same vectors
    try:
        report, details = evaluate(folder, dataset, ie_gold, questions, live, experiments)
    except llm.LLMFatalError as error:
        raise UserError(f"{error} Some responses are not saved in eval_cache/, so eval needs the API. "
                        "No metrics were written.") from error
    finally:
        llm.saved_dir = embed.saved_dir = None
    write_json(output_path, report)
    output_path = Path(output_path)
    details_path = output_path.with_name(f"{output_path.stem}_details.json")
    write_json(details_path, details)
    print_summary(report)
    print(f"eval: metrics in {output_path}, every answer and extraction difference in {details_path}")
    return 0


def evaluate(folder, dataset, ie_gold, questions, live=False, experiments=False):
    as_of = dataset.get("as_of") or datetime.date.today().isoformat()
    info = {r["resume_id"]: r for r in dataset.get("resumes", [])}
    resumes = find_resumes(dataset) if ie_gold or questions else []
    if not questions:  # without questions only the labeled resumes are needed
        resumes = [r for r in resumes if r[0] in ie_gold]
    known = {i for i, _ in resumes}
    unknown = (set(ie_gold) | {s["resume_id"] for q in questions for s in q["sources"]}) - known
    if unknown:
        raise UserError(f"The labels name resumes that are not in the dataset: {', '.join(sorted(unknown))}")

    documents, fatal = extract.process_all(resumes, as_of, use_state=False)
    if fatal:
        raise fatal
    contents = {i: d["content"] for (i, _), d in zip(resumes, documents)}
    extraction, differences = score_extraction(ie_gold, contents, info)

    retrieval, qa, answers, built_index = {}, {}, [], None
    if questions:
        built_index = index.build([(i, path.name, d["pages"], d["content"])
                                   for (i, path), d in zip(resumes, documents)])
        retrieval, qa, answers = run_questions(built_index, questions, as_of)

    judge_check = check_judge(folder / "judge_human.csv")
    replayed = sum(e.get("replayed", False) for e in llm.usage)
    report = {
        "run": {
            "model": config.LLM_MODEL, "judge_model": config.JUDGE_MODEL, "embedding_model": config.EMBED_MODEL, "as_of": as_of,
            "search_scope": config.SEARCH_SCOPE, "select_effort": config.SELECT_EFFORT,
            "select_each": config.SELECT_EACH, "calculate_months": config.CALCULATE_MONTHS,
            "answer_effort": config.ANSWER_EFFORT,
            "resumes": len(resumes), "questions": len(questions),
            "failed_resumes": [i for (i, _), d in zip(resumes, documents) if d["status"] != "ok"],
            "api_calls_replayed": replayed, "api_calls_live": len(llm.usage) - replayed,
        },
        "extraction": extraction,
        "retrieval": retrieval,
        "qa": qa,
        "judge_check": judge_check,
        "cost": {
            "extraction": cost_and_latency({"transcribe", "extract"}, len(resumes)),
            "questions": cost_and_latency({"select", "answer"}, len(questions)),
            "judge": cost_and_latency({"judge"}, sum(e["purpose"] == "judge" for e in llm.usage)),
        },
    }
    details = {"questions": answers, "extraction_differences": differences}
    if questions and (experiments or not live):  # after the report, so its cost and calls are not mixed in
        report["experiments"], details["experiments"] = run_experiments(built_index, questions, as_of, experiments)
        report["extraction_without_images"] = extraction_without_images(resumes, ie_gold, info, as_of, experiments)
    return report, details


def print_summary(report):
    def show(r):
        return f"{r['value']} ({r['count']}/{r['total']})"

    for split in SPLITS:
        if split in report["extraction"]:
            e = report["extraction"][split]
            print(f"{split:4} extraction   P {e['micro']['precision']}  R {e['micro']['recall']}  "
                  f"F1 {e['micro']['f1']}  macro F1 {e['macro_f1']}  ({e['resumes']} resumes)")
        if split in report["qa"]:
            r, q = report["retrieval"][split], report["qa"][split]
            print(f"{split:4} retrieval    " + "  ".join(f"R@{k} {r[f'recall_at_{k}']}" for k in RECALL_K)
                  + f"  MRR {r['mrr']}  ({r['single_questions']} questions)")
            print(f"{split:4} answers      correct {show(q['answer_correctness'])}  "
                  f"citations {show(q['citation_accuracy'])}  refusals {show(q['correct_refusal_rate'])}")
    if report["judge_check"]:
        print(f"judge agrees with the human grader: {show(report['judge_check']['agreement'])}")
    for name, e in (report.get("experiments") or {}).items():
        print(f"{name:32} " + "  ".join(f"{s} correct {show(q['answer_correctness'])}" for s, q in e["qa"].items())
              + f"  p50 {e['cost']['seconds_p50']} s")
    print(f"eval: {report['run']['api_calls_replayed']} saved and {report['run']['api_calls_live']} new API response(s)")
