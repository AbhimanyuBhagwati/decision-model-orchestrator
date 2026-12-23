"""Talk to the orchestrator in the terminal and see every decision it makes.

  python3 chat.py                         interactive
  python3 chat.py "How many orders in October 2026?" "And in November?"     scripted turns, then exit
  python3 chat.py --router arch           use another decision model (keyword | embedding | arch | arch-native | any Ollama model)
"""
import argparse
import sys

from orchestrator import config
from orchestrator.llm import LLMError
from orchestrator.pipeline import Orchestrator
from orchestrator.router import make_router

DIM, BOLD, RESET = "\033[2m", "\033[1m", "\033[0m"
COLOUR = {"sql": "\033[36m", "rag": "\033[35m", "chat": "\033[32m", "clarify": "\033[33m"}


def show(trace: dict, plain: bool):
    d = trace["decision"]
    c, dim, bold, reset = ("", "", "", "") if plain else (COLOUR.get(d["route"], ""), DIM, BOLD, RESET)
    print(f"{dim}  decision  {reset}{c}{bold}{d['route'].upper()}{reset}{dim}  by {d['router']} in {d['seconds']:.2f}s"
          f"{'' if d['valid'] else '  (output unreadable, fell back)'}{reset}")
    if d["reason"]:
        print(f"{dim}  because   {d['reason']}{reset}")
    if trace["question"] != trace["message"]:
        print(f"{dim}  read as   {trace['question']}{reset}")
    if d["route"] == "sql":
        for a in trace.get("attempts", []):
            print(f"{dim}  sql       {' '.join(a['sql'].split())}{reset}")
            if a["error"]:
                print(f"{dim}  failed    {a['error']}{reset}")
        if trace.get("columns"):
            print(f"{dim}  result    {len(trace['rows'])} row(s): {', '.join(trace['columns'])}{reset}")
            for row in trace["rows"][:8]:
                print(f"{dim}            {' | '.join(f'{v:,.2f}' if isinstance(v, float) else str(v) for v in row)}{reset}")
            if len(trace["rows"]) > 8:
                print(f"{dim}            ... {len(trace['rows']) - 8} more{reset}")
    if d["route"] == "rag":
        src = ", ".join(f"{s['doc']} › {s['section']} ({s['score']:.2f})" for s in trace.get("sources", []))
        print(f"{dim}  found     {src}{reset}")
    steps = "  ".join(f"{k} {v:.1f}s" for k, v in trace["timings"].items() if k != "total" and v >= 0.05)
    print(f"{dim}  time      {trace['timings']['total']:.1f}s total  ({steps}){reset}")
    print(f"\n{trace['answer']}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("turns", nargs="*", help="user messages to run in order; omit for interactive mode")
    ap.add_argument("--router", default=config.ROUTER_MODEL)
    args = ap.parse_args()
    plain = not sys.stdout.isatty()
    orch = Orchestrator(make_router(args.router))
    history: list[dict] = []
    print(f"decision model: {orch.router.name}   worker model: {config.WORKER_MODEL}")
    if not args.turns:
        print("Ask about the shop's data or its handbook. Ctrl-D or 'quit' to leave.\n")
    queue = list(args.turns)
    while True:
        if args.turns:
            if not queue:
                break
            message = queue.pop(0)
            print(f"\n> {message}")
        else:
            try:
                message = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if message.lower() in ("quit", "exit"):
                break
            if not message:
                continue
        try:
            trace = orch.handle(message, history)
        except LLMError as e:
            print(f"error: {e}")
            if args.turns:
                sys.exit(1)
            continue
        show(trace, plain)
        history += [{"role": "user", "content": message}, {"role": "assistant", "content": trace["answer"]}]


if __name__ == "__main__":
    main()
