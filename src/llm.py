"""The only place that calls the LLM API."""
import hashlib
import json
import os
import random
import threading
import time

import openai
from jsonschema import Draft202012Validator

from src import config
from src.common import UserError, read_saved, write_json


class LLMError(Exception):
    """This request failed. Other requests may still work."""


class LLMFatalError(UserError):
    """No request can work: bad key, no credit, wrong model or URL."""


class NotSavedError(LLMFatalError):
    """`eval` may only use saved responses here, and this one is missing."""


# Codes that mean "no money or limit reached". Waiting does not help.
BILLING_WORDS = ("insufficient_quota", "insufficient_user_quota", "credit_balance", "spend_limit",
                 "usage_limit", "quota", "balance")

usage = []  # one entry per successful call: purpose, item, tokens, seconds
saved_dir = None  # set by `eval`: responses found here are used instead of calling the API
saved_only = False  # set by `eval`: never call the API, a missing response is an error
_worker = threading.local()
_fatal = None  # first fatal error; later calls fail at once instead of calling the API
_client = None
_lock = threading.Lock()


def set_item(name):
    """Name the resume or question this thread works on, so its cost and time can be added up."""
    _worker.item = name


def _get_client():
    global _client
    with _lock:
        if _client is None:
            key = os.environ.get("LLM_API_KEY", "").strip()
            if not key:
                raise LLMFatalError("LLM_API_KEY is empty. Copy .env.example to .env and put your key in it.")
            _client = openai.OpenAI(api_key=key, base_url=config.LLM_BASE_URL,
                                    timeout=config.REQUEST_TIMEOUT, max_retries=0)
        return _client


def _classify(error, model):
    """Return a fatal error, a request error, or None when a retry makes sense."""
    if isinstance(error, openai.APIConnectionError):  # includes timeouts
        return None
    status = getattr(error, "status_code", None)
    text = f"{getattr(error, 'code', '')} {getattr(error, 'type', '')} {error}".lower()
    if status == 401:
        return LLMFatalError("The API key was rejected (401). Check LLM_API_KEY and LLM_BASE_URL in .env.")
    if status == 402 or (status in (403, 429) and any(word in text for word in BILLING_WORDS)):
        return LLMFatalError("The API account has no credit left or reached its spending limit. "
                             "Add credit or use another key in .env.")
    if status == 403:
        return LLMFatalError(f"The API key has no access to model {model} (403).")
    if status == 404:
        return LLMFatalError(f"Model {model} was not found at {config.LLM_BASE_URL} (404).")
    if status in (408, 409, 429) or (status and status >= 500):
        return None
    return LLMError(f"the API refused the request ({status}): {str(error)[:200]}")


def _request(purpose, params):
    global _fatal
    for attempt in range(1, config.MAX_ATTEMPTS + 1):
        if _fatal:
            raise _fatal
        try:
            client = _get_client()
            start = time.perf_counter()
            response = client.chat.completions.create(**params)
        except LLMFatalError as error:
            _fatal = error
            raise
        except openai.APIError as error:
            problem = _classify(error, params["model"])
            if isinstance(problem, LLMFatalError):
                _fatal = problem
            if problem:
                raise problem from error
            if attempt == config.MAX_ATTEMPTS:
                raise LLMError(f"the API failed {attempt} times: {type(error).__name__}") from error
            time.sleep(2 ** attempt + random.random())
            continue
        _record(purpose, response, time.perf_counter() - start)
        return response


def _record(purpose, response, seconds):
    u = response.usage
    details = getattr(u, "prompt_tokens_details", None)
    entry = {
        "purpose": purpose,
        "item": getattr(_worker, "item", None),
        "model": response.model,
        "input_tokens": u.prompt_tokens if u else 0,
        "cached_tokens": (getattr(details, "cached_tokens", 0) or 0) if details else 0,
        "output_tokens": u.completion_tokens if u else 0,
        "seconds": round(seconds, 2),
    }
    usage.append(entry)
    if getattr(_worker, "calls", None) is not None:
        _worker.calls.append(entry)


def call(purpose, system, user, effort, schema=None, input_id=None, model=None):
    """Return a dict when a schema is given, otherwise text.

    `user` is a string or a list of content parts (text and images). `input_id` stands for it in the
    name of a saved response: the bytes of a rendered image can differ between computers.
    """
    model = model or config.LLM_MODEL
    if saved_dir is None:
        return _call(purpose, system, user, effort, schema, model)
    parts = [purpose, model, effort, system, schema, input_id or user]
    name = hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()[:32]
    path = saved_dir / purpose / f"{name}.json"
    saved = read_saved(path)
    if saved:
        usage.extend({**entry, "item": getattr(_worker, "item", None), "replayed": True} for entry in saved["usage"])
        return saved["response"]
    if saved_only:
        raise NotSavedError(f"No saved response for a {purpose} call.")
    mine = _worker.calls = []  # a call can need more than one request; all of them cost money
    try:
        response = _call(purpose, system, user, effort, schema, model)
    finally:
        _worker.calls = None
    entries = [{k: v for k, v in entry.items() if k != "item"} for entry in mine]
    write_json(path, {"api": config.LLM_BASE_URL, "response": response, "usage": entries})
    return response


def _call(purpose, system, user, effort, schema, model):
    params = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "reasoning_effort": effort,
        "max_completion_tokens": config.MAX_OUTPUT_TOKENS,
    }
    if schema:
        params["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": purpose, "strict": True, "schema": schema},
        }
    problem = ""
    for _ in range(2):  # a second try only for unusable output
        response = _request(purpose, params)
        if not response.choices:
            problem = "empty response"
            continue
        choice = response.choices[0]
        if getattr(choice.message, "refusal", None):
            raise LLMError("the model refused the request")
        if choice.finish_reason == "length":
            raise LLMError("the output was cut off")
        text = (choice.message.content or "").strip()
        if not schema:
            return text
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            problem = "output is not JSON"
            continue
        # Checked here too: not every OpenAI-compatible provider enforces the schema.
        error = next(Draft202012Validator(schema).iter_errors(data), None)
        if error is None:
            return data
        problem = f"output does not match the schema: {error.message[:150]}"
    raise LLMError(problem)


def cost_usd(entries):
    """Cost at official prices, or None when a price is unknown."""
    total = 0
    for e in entries:
        price = config.PRICES.get(config.JUDGE_MODEL if e["purpose"] == "judge" else config.LLM_MODEL)
        if price is None:
            return None
        total += ((e["input_tokens"] - e["cached_tokens"]) * price[0] + e["cached_tokens"] * price[1]
                  + e["output_tokens"] * price[2])
    return total / 1_000_000


def summary():
    cost = cost_usd(usage)
    tokens = sum(e["input_tokens"] for e in usage), sum(e["output_tokens"] for e in usage)
    text = f"{len(usage)} API call(s), {tokens[0]} input + {tokens[1]} output tokens"
    return text + (f", about ${cost:.4f} at OpenAI list prices" if cost is not None else "")
