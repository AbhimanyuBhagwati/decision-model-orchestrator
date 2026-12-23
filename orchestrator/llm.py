"""Thin client for the local Ollama server. Standard library only."""
import json
import time
import urllib.error
import urllib.request

from . import config

_no_think_flag: set[str] = set()   # models that reject the "think" option


class LLMError(RuntimeError):
    pass


def _post(path: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(config.OLLAMA_URL + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        raise LLMError(f"Ollama {e.code} on {path}: {e.read().decode(errors='replace')[:400]}") from e
    except urllib.error.URLError as e:
        raise LLMError(f"Cannot reach Ollama at {config.OLLAMA_URL} ({e.reason}). Is `ollama serve` running?") from e


def chat(model: str, messages: list[dict], schema: dict | None = None, max_tokens: int | None = None,
         temperature: float = 0.0, timeout: float = 600) -> tuple[str, float]:
    """One non-streaming chat call. Returns (text, seconds).

    schema: a JSON schema; Ollama then constrains the output to valid JSON of that shape.
    Temperature 0 and a fixed seed keep runs repeatable.
    """
    options = {"temperature": temperature, "seed": 7, "num_ctx": config.NUM_CTX}
    if max_tokens:
        options["num_predict"] = max_tokens
    payload = {"model": model, "messages": messages, "stream": False, "options": options}
    if schema is not None:
        payload["format"] = schema
    if model not in _no_think_flag:
        payload["think"] = False          # we want the answer, not a hidden reasoning pass
    t0 = time.perf_counter()
    try:
        out = _post("/api/chat", payload, timeout)
    except LLMError as e:
        if "think" not in str(e).lower() or "think" not in payload:
            raise
        _no_think_flag.add(model)
        payload.pop("think")
        t0 = time.perf_counter()
        out = _post("/api/chat", payload, timeout)
    return out.get("message", {}).get("content", "").strip(), time.perf_counter() - t0


def chat_json(model: str, messages: list[dict], schema: dict, **kw) -> tuple[dict, float, str]:
    """chat() with a schema, parsed. Returns (object, seconds, raw text). Object is {} if unparseable."""
    text, secs = chat(model, messages, schema=schema, **kw)
    return parse_json(text), secs, text


def parse_json(text: str) -> dict:
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start:end + 1])
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            pass
    return {}


def embed(texts: list[str], model: str | None = None, timeout: float = 300) -> list[list[float]]:
    out = _post("/api/embed", {"model": model or config.EMBED_MODEL, "input": texts}, timeout)
    return out["embeddings"]


def installed_models() -> list[str]:
    req = urllib.request.Request(config.OLLAMA_URL + "/api/tags")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return [m["name"] for m in json.load(resp).get("models", [])]
    except urllib.error.URLError as e:
        raise LLMError(f"Cannot reach Ollama at {config.OLLAMA_URL} ({e.reason}). Is `ollama serve` running?") from e
