"""Measure the orchestration on the labelled test set.

  python3 eval/run_eval.py routing --routers keyword embedding qwen3:4b-instruct arch
        How often does each decision maker pick the right route? (152 decisions each)

  python3 eval/run_eval.py answers --worker qwen3:4b-instruct
        Given the right route, how often is the final answer right? (text-to-SQL and RAG cases)

  python3 eval/run_eval.py status
        How far a running job has got.

Results are appended to eval/results/*.jsonl as each case finishes, so a job can be stopped and
restarted without losing work. Each row carries a fingerprint of the test set, prompts, data and code
it was produced with; eval/report.py ignores rows whose fingerprint is out of date.
"""
import argparse
import hashlib
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orchestrator import config, llm, router as router_mod, sql as sql_mod   # noqa: E402
from orchestrator.pipeline import Orchestrator                               # noqa: E402

RESULTS = ROOT / "eval" / "results"
TESTSET = ROOT / "eval" / "testset.json"


# ----------------------------------------------------------------------------- test set

def load_cases() -> list[dict]:
    """Flatten single-turn cases and conversation turns into one list of decisions to make."""
    data = json.loads(TESTSET.read_text())
    cases = []
    for c in data["single"]:
        cases.append({**c, "history": [], "source": "single", "conversation": None,
                      "needs_context": False, "switch": False, "tags": c.get("tags", [])})
    for conv in data["conversations"]:
        history, prev_route = [], None
        for i, turn in enumerate(conv["turns"], start=1):
            case = {k: v for k, v in turn.items() if k not in ("user", "assistant")}
            case.update(id=f"{conv['id']}.t{i}", text=turn["user"], history=list(history), source="conversation",
                        conversation=conv["id"], needs_context=turn.get("needs_context", False),
                        switch=prev_route is not None and prev_route != turn["route"], tags=turn.get("tags", []))
            cases.append(case)
            history += [{"role": "user", "content": turn["user"]}, {"role": "assistant", "content": turn["assistant"]}]
            prev_route = turn["route"]
    return cases


def check_no_leakage(cases: list[dict]):
    """The embedding router's example messages must not appear in the test set."""
    def norm(s):
        return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()
    test = {norm(c["text"]) for c in cases}
    leaked = [e for examples in router_mod.EXAMPLES.values() for e in examples if norm(e) in test]
    if leaked:
        sys.exit(f"Test-set messages are also used as router examples, results would be inflated: {leaked}")


def _sha(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode())
    return h.hexdigest()[:12]


def routing_fingerprint() -> str:
    return _sha(TESTSET.read_text(), (ROOT / "orchestrator" / "router.py").read_text(), str(config.HISTORY_MESSAGES))


def answers_fingerprint() -> str:
    files = [TESTSET, ROOT / "data" / "build_db.py", *sorted(config.DOCS_DIR.glob("*.md")),
             *(ROOT / "orchestrator" / f for f in ("sql.py", "rag.py", "pipeline.py"))]
    return _sha(*(f.read_text() for f in files), config.EMBED_MODEL, str(config.RAG_TOP_K))


# ----------------------------------------------------------------------------- bookkeeping

def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_row(path: Path, row: dict):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def write_progress(job: str, who: str, done: int, total: int, started: float):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "progress.json").write_text(json.dumps({
        "job": job, "running": who, "done": done, "total": total,
        "elapsed_s": round(time.time() - started), "updated": time.strftime("%Y-%m-%d %H:%M:%S")}))


def model_available(name: str, installed: list[str]) -> bool:
    return name in installed or f"{name}:latest" in installed


# ----------------------------------------------------------------------------- job: routing

def run_routing(specs: list[str]):
    cases = load_cases()
    check_no_leakage(cases)
    fp = routing_fingerprint()
    out = RESULTS / "routing.jsonl"
    done = {(r["router"], r["id"]) for r in read_rows(out) if r["fingerprint"] == fp}
    installed = llm.installed_models()
    for spec in specs:
        r = router_mod.make_router(spec)
        model = getattr(r, "model", None)
        if model and not model_available(model, installed):
            print(f"[skip] {r.name}: model {model} is not installed in Ollama")
            continue
        todo = [c for c in cases if (r.name, c["id"]) not in done]
        if not todo:
            print(f"[done] {r.name}: all {len(cases)} decisions already recorded")
            continue
        r.decide("Hello", [])            # warm-up: load the model so loading time is not counted
        started, correct = time.time(), 0
        for n, c in enumerate(todo, start=1):
            d = r.decide(c["text"], c["history"])
            ok = d.route == c["route"]
            correct += ok
            append_row(out, {"fingerprint": fp, "router": r.name, "id": c["id"], "text": c["text"],
                             "expected": c["route"], "got": d.route, "ok": ok, "valid": d.valid,
                             "seconds": round(d.seconds, 3), "reason": d.reason, "source": c["source"],
                             "conversation": c["conversation"], "needs_context": c["needs_context"],
                             "switch": c["switch"], "hard": "hard" in c["tags"]})
            write_progress("routing", r.name, n, len(todo), started)
            if n % 10 == 0 or n == len(todo):
                print(f"[{r.name}] {n}/{len(todo)}  correct so far {correct}/{n}", flush=True)
    (RESULTS / "progress.json").unlink(missing_ok=True)


# ----------------------------------------------------------------------------- job: answers

def _norm(v):
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (int, float)):
        return float(v)
    return str(v).strip().lower()


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 0.01
    return a == b


def rows_match(gold: list, pred: list) -> bool:
    """Lenient execution match: same number of rows, and every reference row is contained in a
    different returned row. Extra columns (a name next to a count, say) are allowed; order is ignored."""
    if len(gold) != len(pred):
        return False
    used = set()
    for g in gold:
        gv = [_norm(x) for x in g]
        for i, p in enumerate(pred):
            if i in used:
                continue
            pv = [_norm(x) for x in p]
            if all(any(_same(a, b) for b in pv) for a in gv):
                used.add(i)
                break
        else:
            return False
    return True


def answer_states(gold: list, answer: str) -> bool:
    """Does the final sentence actually contain every reference value? Numbers may be rounded to whole
    units or shown with thousands separators."""
    text = answer.lower().replace(",", "")
    for row in gold:
        for v in row:
            if isinstance(v, (int, float)):
                forms = {f"{v:.2f}", f"{v:.1f}", str(int(round(v)))}
                if float(v).is_integer():
                    forms.add(str(int(v)))
                if not any(re.search(rf"(?<![\d.]){re.escape(f)}(?!\d)", text) for f in forms):
                    return False
            elif str(v).lower() not in text:
                return False
    return True


def run_answers(worker: str):
    config.WORKER_MODEL = worker
    cases = [c for c in load_cases() if "gold_sql" in c or "expect" in c]
    fp = answers_fingerprint()
    out = RESULTS / "answers.jsonl"
    done = {(r["worker"], r["id"]) for r in read_rows(out) if r["fingerprint"] == fp}
    if not model_available(worker, llm.installed_models()):
        sys.exit(f"model {worker} is not installed in Ollama")
    todo = [c for c in cases if (worker, c["id"]) not in done]
    if not todo:
        print(f"[done] {worker}: all {len(cases)} answers already recorded")
        return
    llm.chat(worker, [{"role": "user", "content": "Hello"}], max_tokens=5)      # warm-up
    orch = Orchestrator(router=router_mod.KeywordRouter())      # router unused: the route is forced
    gold_db = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    started, good = time.time(), 0
    for n, c in enumerate(todo, start=1):
        trace = orch.handle(c["text"], c["history"], forced_route=c["route"])
        row = {"fingerprint": fp, "worker": worker, "id": c["id"], "text": c["text"], "route": c["route"],
               "needs_context": c["needs_context"], "question": trace["question"], "answer": trace["answer"],
               "seconds": round(trace["timings"]["total"], 2),
               "timings": {k: round(v, 2) for k, v in trace["timings"].items()}}
        if c["route"] == "sql":
            gold = gold_db.execute(c["gold_sql"]).fetchall()
            row.update(sql=trace.get("sql", ""), sql_error=trace.get("error"), attempts=len(trace.get("attempts", [])),
                       result_ok=trace.get("error") is None and rows_match(gold, trace.get("rows", [])),
                       gold=[list(g) for g in gold[:10]], got=trace.get("rows", [])[:10])
            row["answer_ok"] = row["result_ok"] and answer_states(gold, trace["answer"])
            row["ok"] = row["result_ok"]
        else:
            docs = [s["doc"] for s in trace.get("sources", [])]
            row.update(sources=docs, retrieval_ok=any(re.fullmatch(c["doc"], d) for d in docs) if "doc" in c else None,
                       answer_ok=all(re.search(p, trace["answer"], re.I) for p in c["expect"]))
            row["ok"] = row["answer_ok"]
        good += row["ok"]
        append_row(out, row)
        write_progress("answers", worker, n, len(todo), started)
        if n % 5 == 0 or n == len(todo):
            print(f"[{worker}] {n}/{len(todo)}  correct so far {good}/{n}", flush=True)
    (RESULTS / "progress.json").unlink(missing_ok=True)


# ----------------------------------------------------------------------------- cli

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="job", required=True)
    p = sub.add_parser("routing")
    p.add_argument("--routers", nargs="+", default=["keyword", "embedding", config.ROUTER_MODEL])
    p = sub.add_parser("answers")
    p.add_argument("--worker", default=config.WORKER_MODEL)
    sub.add_parser("status")
    args = ap.parse_args()
    if args.job == "status":
        f = RESULTS / "progress.json"
        if not f.exists():
            print("no evaluation job is running (or the last one finished)")
        else:
            p = json.loads(f.read_text())
            print(f"{p['job']}: {p['running']}  {p['done']}/{p['total']}  after {p['elapsed_s']}s  (updated {p['updated']})")
    elif args.job == "routing":
        run_routing(args.routers)
    else:
        run_answers(args.worker)


if __name__ == "__main__":
    main()
