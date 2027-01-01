"""Metric formulas. Pure functions: no API calls and no files."""
import difflib
import math
from collections import Counter

from src.citations import find_quote, normalize

# The eight fields named in the assignment. Micro and macro scores use only these.
MAIN_FIELDS = ["name", "email", "phone", "education", "experience", "skills", "projects", "certifications"]
OTHER_FIELDS = ["location", "links", "awards", "publications", "activities", "languages"]
# Not scored: summary and descriptions (long free text) and page numbers.

# For lists of objects: the parts that identify an entry, and the parts that are compared.
ENTRY_KEYS = {
    "education": ["institution", "degree"],
    "experience": ["company", "title"],
    "projects": ["name"],
    "certifications": ["name"],
    "awards": ["title"],
    "publications": ["title"],
    "activities": ["organization", "role"],
}
ENTRY_PARTS = {
    "education": ["institution", "degree", "field_of_study", "gpa", "start_date", "end_date", "is_current"],
    "experience": ["company", "title", "location", "start_date", "end_date", "is_current"],
    "projects": ["name", "url", "technologies", "start_date", "end_date", "is_current"],
    "certifications": ["name", "issuer", "date"],
    "awards": ["title", "issuer", "date"],
    "publications": ["title", "venue", "date", "url"],
    "activities": ["organization", "role", "start_date", "end_date", "is_current"],
}
MIN_ENTRY_SIMILARITY = 0.8

# Different spellings of the same skill. Fixed before the first run on the test split.
SYNONYMS = {
    "js": "javascript", "ts": "typescript", "golang": "go", "postgres": "postgresql", "k8s": "kubernetes",
    "sklearn": "scikit-learn", "reactjs": "react", "react.js": "react", "nextjs": "next.js",
    "nodejs": "node.js", "vuejs": "vue", "vue.js": "vue", "rest api": "rest apis",
}


def ratio(count, total):
    """A share that always shows its own size, because the test set is small."""
    return {"value": round(count / total, 4) if total else None, "count": count, "total": total}


def mean(values):
    return round(sum(values) / len(values), 4) if values else None


def percentile(values, p):
    """Nearest-rank percentile."""
    return sorted(values)[max(0, math.ceil(p / 100 * len(values)) - 1)] if values else None


# --- information extraction

def canonical(kind, value):
    """The form in which two values are compared. None means the value is absent."""
    if value in (None, "", [], False):
        return None
    if value is True:
        return True
    text = normalize(value)[0]
    if kind == "phone":
        return "".join(c for c in text if c.isdigit())[-9:] or None
    if kind in ("url", "links"):
        return text.split("://")[-1].removeprefix("www.").rstrip("/")
    text = text.rstrip(" .,;")
    return SYNONYMS.get(text, text) if kind in ("skills", "technologies") else text


def same(kind, predicted, gold):
    if kind in ("start_date", "end_date", "date") and len(gold) == 4:
        return predicted[:4] == gold  # the label has only a year
    return predicted == gold


def compare_value(kind, predicted, gold):
    """(tp, fp, fn) for one value. A wrong value is both a false positive and a false negative."""
    predicted, gold = canonical(kind, predicted), canonical(kind, gold)
    if predicted is None or gold is None:
        return (0, int(predicted is not None), int(gold is not None))
    return (1, 0, 0) if same(kind, predicted, gold) else (0, 1, 1)


def compare_set(kind, predicted, gold):
    predicted = {canonical(kind, v) for v in predicted} - {None}
    gold = {canonical(kind, v) for v in gold} - {None}
    return (len(predicted & gold), len(predicted - gold), len(gold - predicted))


def match_entries(field, predicted, gold):
    """Pair entries one to one, most similar first. An entry without a partner is paired with {}."""
    def key(entry):
        return " ".join(canonical(k, entry.get(k)) or "" for k in ENTRY_KEYS[field])

    scores = sorted(((difflib.SequenceMatcher(None, key(p), key(g), autojunk=False).ratio(), -i, -j)
                     for i, p in enumerate(predicted) for j, g in enumerate(gold)), reverse=True)
    pairs, used_p, used_g = [], set(), set()
    for score, i, j in scores:
        if score >= MIN_ENTRY_SIMILARITY and -i not in used_p and -j not in used_g:
            used_p.add(-i)
            used_g.add(-j)
            pairs.append((predicted[-i], gold[-j]))
    pairs += [(p, {}) for i, p in enumerate(predicted) if i not in used_p]
    pairs += [({}, g) for j, g in enumerate(gold) if j not in used_g]
    return pairs


def compare_resume(predicted, gold):
    """Returns ({field: (tp, fp, fn)}, [differences]) for one resume."""
    counts, differences = {f: (0, 0, 0) for f in MAIN_FIELDS + OTHER_FIELDS}, []

    def add(field, part, result, p, g):
        counts[field] = tuple(a + b for a, b in zip(counts[field], result))
        if result[1] or result[2]:
            differences.append({"field": part, "predicted": p, "gold": g})

    for field in MAIN_FIELDS + OTHER_FIELDS:
        p, g = predicted[field], gold[field]
        if field in ENTRY_PARTS:
            for pe, ge in match_entries(field, p, g):
                for part in ENTRY_PARTS[field]:
                    compare = compare_set if part == "technologies" else compare_value
                    empty = [] if part == "technologies" else None
                    pv, gv = pe.get(part, empty), ge.get(part, empty)
                    add(field, f"{field}.{part}", compare(part, pv, gv), pv, gv)
        elif isinstance(g, list):
            add(field, field, compare_set(field, p, g), p, g)
        else:
            add(field, field, compare_value(field, p, g), p, g)
    return counts, differences


def prf(counts):
    """Precision, recall and F1 of summed (tp, fp, fn) counts."""
    tp, fp, fn = (sum(c[i] for c in counts) for i in range(3))
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    rounded = [None if v is None else round(v, 4) for v in (p, r, f1)]
    return {**dict(zip(("precision", "recall", "f1"), rounded)), "tp": tp, "fp": fp, "fn": fn}


def extraction_scores(per_resume):
    """`per_resume` is a list of {field: (tp, fp, fn)}."""
    fields = {f: prf([c[f] for c in per_resume]) for f in MAIN_FIELDS + OTHER_FIELDS}
    f1 = [fields[f]["f1"] for f in MAIN_FIELDS if fields[f]["f1"] is not None]
    return {
        "resumes": len(per_resume),
        "micro": prf([c[f] for c in per_resume for f in MAIN_FIELDS]),
        "macro_f1": mean(f1),
        "fields": {f: fields[f] for f in MAIN_FIELDS},
        "other_fields": {f: fields[f] for f in OTHER_FIELDS},
    }


# --- retrieval

def gold_pages(sources):
    return {(s["resume_id"], s["page"]) for s in sources}


def page_recall(chunks, sources, k):
    """Share of the labeled pages that have a chunk among the first k."""
    gold = gold_pages(sources)
    return len(gold & gold_pages(chunks[:k])) / len(gold)


def evidence_recall(chunks, sources, k):
    """Share of the labeled evidence texts that are inside one of the first k chunks."""
    return sum(any(c["resume_id"] == s["resume_id"] and c["page"] == s["page"] and find_quote(s["evidence"], c["text"])
                   for c in chunks[:k]) for s in sources) / len(sources)


def reciprocal_rank(chunks, sources):
    """1 / rank of the first chunk from a labeled page, 0 if there is none. `chunks` is the full ranking."""
    gold = gold_pages(sources)
    return next((1 / n for n, c in enumerate(chunks, 1) if (c["resume_id"], c["page"]) in gold), 0.0)


# --- judge

def kappa(pairs):
    """Cohen's kappa: agreement beyond what chance would give. None if it is not defined."""
    n = len(pairs)
    if not n:
        return None
    observed = sum(a == b for a, b in pairs) / n
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(first[v] * second[v] for v in first) / n ** 2
    return round((observed - expected) / (1 - expected), 4) if expected < 1 else None
