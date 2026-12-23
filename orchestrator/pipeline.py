"""The orchestration: decide -> (rewrite follow-up) -> run the chosen route -> answer, with a full trace."""
import time
from dataclasses import asdict

from . import config, llm, rag, sql
from .router import Decision, format_transcript, make_router

REWRITE_SYSTEM = """Rewrite the user's latest message as one complete, self-contained question that someone could understand without seeing the conversation. Use the earlier conversation to fill in whatever the latest message leaves out: the subject, the measure, the time period, or what "it", "that one" or "yes please" refers to.
- Keep the user's meaning exactly. Do not answer the question and do not add new requirements.
- Keep names of products, people and places exactly as they were written earlier.
- Only if the latest message is already a complete question on its own, return it unchanged.

Examples:
Earlier: User: What were sales in March 2026? / Assistant: Sales in March 2026 were $48,200.
Latest: and April?
{"question": "What were sales in April 2026?"}

Earlier: User: Is the Lumen Camp Lantern covered if the switch fails? / Assistant: Yes, lighting has a 1 year warranty.
Latest: what about a stove?
{"question": "Is a stove covered by warranty if a part fails?"}

Earlier: User: Which state has the most customers? / Assistant: Colorado. Do you want the count for every state?
Latest: sure
{"question": "How many customers are there in each state?"}

Reply with JSON: {"question": "..."}"""
REWRITE_SCHEMA = {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}

CHAT_SYSTEM = """You are the assistant for staff at Larkspur Outfitters, an online outdoor-gear shop. You can look up figures in the shop's database (orders, revenue, customers, products, returns) and answer questions from the handbook (returns, shipping, warranty, loyalty program, product care, support procedures).
The user's latest message needs no look-up. Reply briefly and naturally, in one or two sentences. If they ask for something you cannot do (live weather, sending email, changing records), say so plainly."""

CLARIFY_SYSTEM = """You are the assistant for staff at Larkspur Outfitters. You can look up figures in the shop's database (orders, revenue, customers, products, returns) or answer from the handbook (returns, shipping, warranty, loyalty program, product care, support procedures).
The user's latest message is too vague to act on. Ask ONE short question that would let you proceed, offering the two or three most likely meanings. Do not answer and do not apologise."""


def _history_messages(history: list[dict]) -> list[dict]:
    return [{"role": m["role"], "content": m["content"]} for m in history[-config.HISTORY_MESSAGES:]]


def rewrite(message: str, history: list[dict]) -> tuple[str, float]:
    """Turn a follow-up into a standalone question. With no history there is nothing to resolve."""
    if not history:
        return message, 0.0
    obj, secs, _ = llm.chat_json(config.WORKER_MODEL, [
        {"role": "system", "content": REWRITE_SYSTEM},
        {"role": "user", "content": format_transcript(history, message)},
    ], REWRITE_SCHEMA, max_tokens=200)
    return (str(obj.get("question", "")).strip() or message), secs


class Orchestrator:
    def __init__(self, router=None):
        self.router = router if router is not None else make_router(config.ROUTER_MODEL)

    def handle(self, message: str, history: list[dict] | None = None, forced_route: str | None = None) -> dict:
        """Process one user turn. history is a list of {"role", "content"} for the earlier turns.

        Returns a trace: the decision, every intermediate artefact, the answer and the time each step took.
        forced_route skips the decision step (used by the evaluation to test a route on its own).
        """
        history = history or []
        t_start = time.perf_counter()
        if forced_route:
            decision = Decision(forced_route, "route forced by caller", 0.0, True, "", "forced")
        else:
            decision = self.router.decide(message, history)
        trace = {"message": message, "decision": asdict(decision), "question": message,
                 "timings": {"decide": decision.seconds}}

        if decision.route in ("sql", "rag"):
            question, secs = rewrite(message, history)
            trace["question"] = question
            trace["timings"]["rewrite"] = secs
            result = sql.answer(question) if decision.route == "sql" else rag.answer(question)
            trace["timings"].update(result.pop("timings"))
            trace.update(result)
        else:
            system = CHAT_SYSTEM if decision.route == "chat" else CLARIFY_SYSTEM
            text, secs = llm.chat(config.LIGHT_MODEL, [{"role": "system", "content": system},
                                                       *_history_messages(history),
                                                       {"role": "user", "content": message}], max_tokens=150)
            trace["answer"] = text
            trace["timings"]["answer"] = secs
        trace["timings"]["total"] = time.perf_counter() - t_start
        return trace
