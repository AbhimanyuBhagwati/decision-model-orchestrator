"""RAG route: find the handbook sections that match the question, answer only from them."""
import hashlib
import json
import math
import time

from . import config, llm

ANSWER_SYSTEM = """You answer questions from staff at Larkspur Outfitters using ONLY the handbook excerpts provided.
- If the excerpts contain the answer, give it in one to three sentences, with the exact figures (days, dollars, percentages) as written.
- If the excerpts do not contain the answer, say that the handbook does not cover it. Do not guess.
- End with the source in square brackets, for example [returns_policy.md]."""


def _chunks() -> list[dict]:
    """One chunk per '## ' section, with the document title kept in the text for context."""
    out = []
    for path in sorted(config.DOCS_DIR.glob("*.md")):
        title, section, lines = path.stem, None, []

        def flush():
            body = "\n".join(lines).strip()
            if section and body:
                out.append({"doc": path.name, "section": section, "text": f"{title} - {section}\n{body}"})

        for line in path.read_text().splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
            elif line.startswith("## "):
                flush()
                section, lines = line[3:].strip(), []
            else:
                lines.append(line)
        flush()
    return out


class Retriever:
    def __init__(self):
        self.chunks = _chunks()
        self._norms: list[float] = []
        self._load_or_embed()

    def _load_or_embed(self):
        key = hashlib.sha256((config.EMBED_MODEL + "".join(c["text"] for c in self.chunks)).encode()).hexdigest()[:16]
        cache = config.CACHE_DIR / f"doc_vectors_{key}.json"
        if cache.exists():
            vectors = json.loads(cache.read_text())
        else:
            vectors = llm.embed(["search_document: " + c["text"] for c in self.chunks])
            config.CACHE_DIR.mkdir(exist_ok=True)
            cache.write_text(json.dumps(vectors))
        for c, v in zip(self.chunks, vectors):
            c["vector"] = v
        self._norms = [math.sqrt(sum(x * x for x in v)) for v in vectors]

    def search(self, question: str, k: int | None = None) -> list[dict]:
        q = llm.embed(["search_query: " + question])[0]
        qn = math.sqrt(sum(x * x for x in q))
        scored = []
        for c, n in zip(self.chunks, self._norms):
            score = sum(a * b for a, b in zip(q, c["vector"])) / (qn * n)
            scored.append((score, c))
        scored.sort(key=lambda s: -s[0])
        return [{"doc": c["doc"], "section": c["section"], "text": c["text"], "score": round(s, 3)}
                for s, c in scored[:k or config.RAG_TOP_K]]


_retriever: Retriever | None = None


def retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


def answer(question: str) -> dict:
    t0 = time.perf_counter()
    hits = retriever().search(question)
    t_retrieve = time.perf_counter() - t0
    context = "\n\n".join(f"[{h['doc']}]\n{h['text']}" for h in hits)
    text, t_answer = llm.chat(config.WORKER_MODEL, [
        {"role": "system", "content": ANSWER_SYSTEM},
        {"role": "user", "content": f"Handbook excerpts:\n\n{context}\n\nQuestion: {question}"},
    ], max_tokens=300)
    return {"answer": text, "sources": [{k: h[k] for k in ("doc", "section", "score")} for h in hits],
            "timings": {"retrieve": t_retrieve, "answer": t_answer}}
