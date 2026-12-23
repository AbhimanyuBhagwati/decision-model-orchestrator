"""The decision step: look at the conversation, pick one route for the latest user message.

Three kinds of decision maker share one interface, so they can be compared on the same test set:

  LLMRouter        any chat model in Ollama, with the output constrained to a JSON schema
  ArchRouter       katanemo/Arch-Router-1.5B, a model trained only for routing, in its own prompt format
  EmbeddingRouter  no generation at all: nearest example by embedding similarity (a cheap baseline)
  KeywordRouter    hand-written rules (the floor any model has to beat)
"""
import json
import math
import re
import time
from dataclasses import dataclass, field

from . import config, llm

ROUTES = {
    "sql": "The answer is a fact or figure held in the shop's database: orders, revenue, sales, customers, "
           "products (their prices, costs, stock levels), and return records. Counts, totals, averages, "
           "rankings, lists and look-ups of specific records.",
    "rag": "The answer is written in the shop's handbook documents: returns and refunds policy, shipping "
           "policy, warranty terms, the Trail Club loyalty program rules, product care instructions, and "
           "customer-support procedures. Rules, time limits, fees, how-to steps.",
    "chat": "No look-up is needed: greetings, thanks, goodbyes, small talk, questions about the assistant "
            "itself, general knowledge, or anything unrelated to the shop.",
    "clarify": "The message is about the shop but too vague or incomplete to act on, even after reading the "
               "earlier conversation: it is unclear what it refers to, or it could equally mean the "
               "database or the handbook. The assistant should ask the user a question instead of guessing.",
}
ROUTE_NAMES = list(ROUTES)


@dataclass
class Decision:
    route: str                 # one of ROUTE_NAMES
    reason: str = ""           # the decision model's own one-line explanation, if it gives one
    seconds: float = 0.0
    valid: bool = True         # False when the model's output could not be read and we fell back
    raw: str = ""
    router: str = ""
    scores: dict = field(default_factory=dict)   # per-route scores, for routers that have them


def _recent(history: list[dict]) -> list[dict]:
    return history[-config.HISTORY_MESSAGES:] if config.HISTORY_MESSAGES else []


# --------------------------------------------------------------------------- LLM router

SYSTEM_PROMPT = """You are the decision step of an assistant used by staff at Larkspur Outfitters, an online outdoor-gear shop. You do not answer the user. You only decide which route should handle the user's latest message.

Routes:
{routes}

How to decide:
- Decide for the LATEST user message only. Earlier messages are context: use them to work out what a short follow-up such as "and last month?" or "yes please" refers to.
- A follow-up usually stays on the route of the question it continues, but the user can change topic at any time, so judge by what the latest message needs.
- The same word can belong to either look-up route. "How many returns did we get?" needs the database (sql). "How long do customers have to return something?" needs the handbook (rag). Ask yourself: is the answer a record or number about our business, or a rule or instruction written in a document?
- Choose clarify only when you truly cannot tell what is being asked. If the earlier conversation makes the meaning clear, do not choose clarify.

Reply with JSON: first "reason" (one short sentence), then "route"."""

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "route": {"type": "string", "enum": ROUTE_NAMES},
    },
    "required": ["reason", "route"],
}


def format_transcript(history: list[dict], message: str) -> str:
    lines = []
    past = _recent(history)
    if past:
        lines.append("Earlier conversation:")
        for m in past:
            who = "User" if m["role"] == "user" else "Assistant"
            lines.append(f"{who}: {m['content']}")
        lines.append("")
    lines.append(f"Latest user message: {message}")
    return "\n".join(lines)


class LLMRouter:
    def __init__(self, model: str | None = None):
        self.model = model or config.ROUTER_MODEL
        self.name = self.model
        routes = "\n".join(f"- {name}: {desc}" for name, desc in ROUTES.items())
        self.system = SYSTEM_PROMPT.format(routes=routes)

    def decide(self, message: str, history: list[dict] | None = None) -> Decision:
        messages = [{"role": "system", "content": self.system},
                    {"role": "user", "content": format_transcript(history or [], message)}]
        obj, secs, raw = llm.chat_json(self.model, messages, DECISION_SCHEMA, max_tokens=120)
        route = str(obj.get("route", "")).strip().lower()
        if route not in ROUTES:
            # Unreadable output: asking the user is the safe fallback, and we record that it happened.
            return Decision("clarify", "decision model output could not be read", secs, False, raw, self.name)
        return Decision(route, str(obj.get("reason", "")).strip(), secs, True, raw, self.name)


# --------------------------------------------------------------------------- Arch-Router

# Prompt text copied from the model card (huggingface.co/katanemo/Arch-Router-1.5B), which says the
# model "works best with our provided prompt format".
ARCH_TASK = """
You are a helpful assistant designed to find the best suited route.
You are provided with route description within <routes></routes> XML tags:
<routes>

{routes}

</routes>

<conversation>

{conversation}

</conversation>
"""
ARCH_FORMAT = """
Your task is to decide which route is best suit with user intent on the conversation in <conversation></conversation> XML tags.  Follow the instruction:
1. If the latest intent from user is irrelevant or user intent is full filled, response with other route {"route": "other"}.
2. You must analyze the route descriptions and find the best match route for user latest intent.
3. You only response the name of the route that best matches the user's request, use the exact name in the <routes></routes>.

Based on your analysis, provide your response in the following JSON formats if you decide to match any route:
{"route": "route_name"}
"""


# Route list for the "native" set-up: only the two look-up routes are described, and the model's own
# built-in answer "other" covers everything else. Chosen on the practice messages in EXAMPLES (not on the
# test set), where it scored 35/48 against 32/48 for the four-route set-up. It can never pick clarify.
ARCH_NATIVE_ROUTES = [
    ("database_lookup", "sql", "Looking up figures and records in the shop database: orders, revenue, sales, "
                               "customers, product prices and stock, return counts"),
    ("handbook_question", "rag", "Answering questions about shop policies and instructions from the handbook: "
                                 "returns and refunds, shipping, warranty, loyalty program, product care, "
                                 "support procedures"),
]


class ArchRouter:
    """Arch-Router answers with one of the offered route names or with its built-in "other", which
    its prompt defines as "irrelevant, or the user's intent is fulfilled". We map "other" to chat.

    mode "four":   all four of our routes are offered, with the same descriptions the other models get.
    mode "native": only sql and rag are offered; anything else comes back as "other" -> chat.
    """

    # With no system message, the model's chat template inserts this default one (tokenizer_config.json).
    DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

    def __init__(self, model: str = "arch-router:1.5b-q4", mode: str = "four"):
        self.model = model
        if mode == "native":
            self.name = "Arch-Router-1.5B (sql, rag, other)"
            self.to_route = {name: route for name, route, _ in ARCH_NATIVE_ROUTES}
            self.routes_json = json.dumps([{"name": n, "description": d} for n, _, d in ARCH_NATIVE_ROUTES])
        else:
            self.name = "Arch-Router-1.5B (all 4 routes)"
            self.to_route = {r: r for r in ROUTES}
            self.routes_json = json.dumps([{"name": n, "description": d} for n, d in ROUTES.items()])

    def decide(self, message: str, history: list[dict] | None = None) -> Decision:
        conversation = [{"role": m["role"], "content": m["content"]} for m in _recent(history or [])]
        conversation.append({"role": "user", "content": message})
        prompt = ARCH_TASK.format(routes=self.routes_json, conversation=json.dumps(conversation)) + ARCH_FORMAT
        raw, secs = llm.chat(self.model, [{"role": "system", "content": self.DEFAULT_SYSTEM},
                                           {"role": "user", "content": prompt}], max_tokens=40)
        # The model often writes {'route': 'sql'} with single quotes, which is not valid JSON.
        found = re.search(r"""['"]route['"]\s*:\s*['"]([^'"]+)['"]""", raw)
        answer = found.group(1).strip().lower() if found else ""
        if answer == "other":
            return Decision("chat", 'model answered "other"', secs, True, raw, self.name)
        if answer not in self.to_route:
            return Decision("clarify", "decision model output could not be read", secs, False, raw, self.name)
        return Decision(self.to_route[answer], "", secs, True, raw, self.name)


# --------------------------------------------------------------------------- embedding baseline

# Example messages per route. None of them is in the test set (eval/run_eval.py refuses to run if one is).
EXAMPLES = {
    "sql": [
        "How many orders did we get last week?", "What were total sales in March?",
        "Which customer has spent the most money?", "List the products that are out of stock",
        "What is the average order value this year?", "How many customers signed up in June?",
        "Which jacket sells best?", "How many items were sent back in August?",
        "What does the lantern sell for?", "Show revenue by state",
        "How many Silver members are there?", "Count the express orders from last year",
    ],
    "rag": [
        "What is our policy on refunds?", "How long does standard delivery take?",
        "Is a broken buckle covered by warranty?", "How do members move up a tier?",
        "How should I clean hiking boots?", "What do I do if a parcel is lost?",
        "Can a customer exchange an item twice?", "Are gift cards returnable?",
        "How much is delivery to Canada?", "What are the rules for price matching?",
        "How do points turn into rewards?", "How do I look after a camping stove?",
    ],
    "chat": [
        "Hello", "Thank you so much", "Goodbye", "What's your name?", "How are you today?",
        "Tell me something funny", "Who built you?", "ok great", "What is the tallest mountain in the world?",
        "That's all for now", "Can you help me?", "Nice one",
    ],
    "clarify": [
        "What about it?", "Show me that", "Can you look into this?", "How did it go?", "Get me the figures",
        "Which is it?", "Tell me more", "Is that okay?", "And the other?", "Check the thing for me",
        "What's the situation?", "The usual one",
    ],
}


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class EmbeddingRouter:
    """Nearest examples by embedding similarity. Sees only the latest message, never the history."""

    PREFIX = "classification: "     # nomic-embed-text expects a task prefix

    def __init__(self, model: str | None = None, top: int = 3):
        self.model = model or config.EMBED_MODEL
        self.name = f"embedding ({self.model})"
        self.top = top
        self._index: list[tuple[str, list[float]]] | None = None

    def _build(self):
        labels, texts = [], []
        for route, examples in EXAMPLES.items():
            for e in examples:
                labels.append(route)
                texts.append(self.PREFIX + e)
        self._index = list(zip(labels, llm.embed(texts, self.model)))

    def decide(self, message: str, history: list[dict] | None = None) -> Decision:
        if self._index is None:
            self._build()
        t0 = time.perf_counter()
        q = llm.embed([self.PREFIX + message], self.model)[0]
        per_route: dict[str, list[float]] = {r: [] for r in ROUTES}
        for route, vec in self._index:
            per_route[route].append(_cos(q, vec))
        scores = {r: sum(sorted(v, reverse=True)[:self.top]) / self.top for r, v in per_route.items()}
        route = max(scores, key=scores.get)
        return Decision(route, f"closest examples are {route} ({scores[route]:.2f})", time.perf_counter() - t0,
                        True, "", self.name, {r: round(s, 3) for r, s in scores.items()})


# --------------------------------------------------------------------------- keyword baseline

class KeywordRouter:
    """Hand-written rules. No model. Sees only the latest message."""

    name = "keyword rules"
    SQL = re.compile(r"\b(how many|how much|total|average|count|top \d+|most|highest|lowest|revenue|sales|sold|"
                     r"stock|price|list|which (product|customer|state|month|category))\b", re.I)
    RAG = re.compile(r"\b(policy|warranty|covered|how long|how do i|how should|can (a|the) customer|allowed|"
                     r"fee|points|tier|wash|clean|ship to|refund|return window|hours)\b", re.I)
    CHAT = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|bye|goodbye|good (morning|evening|afternoon)|ok|okay|"
                      r"cool|great|lol)\b", re.I)

    def decide(self, message: str, history: list[dict] | None = None) -> Decision:
        t0 = time.perf_counter()
        if self.CHAT.search(message):
            route = "chat"
        elif self.SQL.search(message):
            route = "sql"
        elif self.RAG.search(message):
            route = "rag"
        elif len(message.split()) <= 5:
            route = "clarify"
        else:
            route = "chat"
        return Decision(route, "matched a hand-written rule", time.perf_counter() - t0, True, "", self.name)


def make_router(spec: str):
    """'keyword', 'embedding', 'arch', 'arch-native', or any Ollama model name."""
    if spec == "keyword":
        return KeywordRouter()
    if spec == "embedding":
        return EmbeddingRouter()
    if spec == "arch":
        return ArchRouter()
    if spec == "arch-native":
        return ArchRouter(mode="native")
    return LLMRouter(spec)
