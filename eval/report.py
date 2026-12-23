"""Turn eval/results/*.jsonl into eval/report.html and a short text summary.

  python3 eval/report.py

Only rows produced with the current test set, prompts, data and code are counted.
"""
import html
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.run_eval import RESULTS, answers_fingerprint, load_cases, read_rows, routing_fingerprint   # noqa: E402
from orchestrator.router import ROUTE_NAMES                                                          # noqa: E402

OUT = ROOT / "eval" / "report.html"


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% Wilson interval for a proportion: how far the true rate could plausibly be from k/n."""
    if n == 0:
        return 0.0, 0.0
    z, p = 1.96, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def frac(rows, pred=lambda r: True) -> tuple[int, int]:
    sel = [r for r in rows if pred(r)]
    return sum(r["ok"] for r in sel), len(sel)


def pct(k: int, n: int) -> str:
    return f"{100 * k / n:.0f}%" if n else "n/a"


def routing_summary(rows: list[dict]) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        by[r["router"]].append(r)
    out = []
    for name, rs in by.items():
        k, n = frac(rs)
        convs = defaultdict(list)
        for r in rs:
            if r["conversation"]:
                convs[r["conversation"]].append(r["ok"])
        secs = sorted(r["seconds"] for r in rs)
        out.append({
            "router": name, "rows": rs, "overall": (k, n), "ci": wilson(k, n),
            "single": frac(rs, lambda r: r["source"] == "single"),
            "conv": frac(rs, lambda r: r["source"] == "conversation"),
            "context": frac(rs, lambda r: r["needs_context"]),
            "switch": frac(rs, lambda r: r["switch"]),
            "hard": frac(rs, lambda r: r["hard"]),
            "per_route": {rt: frac(rs, lambda r, rt=rt: r["expected"] == rt) for rt in ROUTE_NAMES},
            "whole_conv": (sum(all(v) for v in convs.values()), len(convs)),
            "invalid": sum(not r["valid"] for r in rs),
            "median_s": statistics.median(secs), "p90_s": secs[int(0.9 * (len(secs) - 1))],
            "confusion": {e: {g: sum(1 for r in rs if r["expected"] == e and r["got"] == g) for g in ROUTE_NAMES}
                          for e in ROUTE_NAMES},
        })
    out.sort(key=lambda s: -s["overall"][0] / max(1, s["overall"][1]))
    return out


def answers_summary(rows: list[dict]) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        by[r["worker"]].append(r)
    out = []
    for worker, rs in by.items():
        sql = [r for r in rs if r["route"] == "sql"]
        rag = [r for r in rs if r["route"] == "rag"]
        out.append({
            "worker": worker, "rows": rs,
            "sql_result": (sum(r["result_ok"] for r in sql), len(sql)),
            "sql_answer": (sum(r["answer_ok"] for r in sql), len(sql)),
            "sql_failed": sum(1 for r in sql if r["sql_error"]),
            "sql_context": frac(sql, lambda r: r["needs_context"]),
            "rag_answer": (sum(r["answer_ok"] for r in rag), len(rag)),
            "rag_retrieval": (sum(bool(r["retrieval_ok"]) for r in rag), len(rag)),
            "rag_context": frac(rag, lambda r: r["needs_context"]),
            "median_sql_s": statistics.median(r["seconds"] for r in sql) if sql else 0,
            "median_rag_s": statistics.median(r["seconds"] for r in rag) if rag else 0,
        })
    return out


# ----------------------------------------------------------------------------- html

CSS = """
:root{--ink:#1c2430;--muted:#5d6b7a;--line:#dfe5ec;--bg:#f6f8fa;--card:#fff;--good:#1a7f4b;--bad:#b3261e;--accent:#2457a6}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
main{max-width:1080px;margin:0 auto;padding:32px 24px 64px}h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:36px 0 8px}h3{font-size:15px;margin:20px 0 6px}
p{margin:6px 0 12px;max-width:78ch}.muted{color:var(--muted)}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin:12px 0;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{font-weight:600;color:var(--muted);font-size:12.5px}th:first-child,td:first-child{text-align:left}td.l,th.l{text-align:left;white-space:normal}
tr:last-child td{border-bottom:0}.n{color:var(--muted);font-size:12px}.bar{display:inline-block;height:8px;border-radius:4px;background:var(--accent);vertical-align:middle;margin-right:8px}
.ok{color:var(--good)}.no{color:var(--bad)}code{font:12.5px ui-monospace,SFMono-Regular,Menlo,monospace;background:#eef2f6;padding:1px 5px;border-radius:4px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}.cm td,.cm th{text-align:center}.cm td.d{font-weight:600;background:#e9f5ee}.cm td.x{background:#fbeceb}
.flow{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:10px 0}.box{border:1px solid var(--line);background:#fff;border-radius:8px;padding:8px 12px;font-size:13.5px}
.box b{display:block}.arrow{color:var(--muted)}
"""


def cell(kn: tuple[int, int]) -> str:
    k, n = kn
    return f"{pct(k, n)} <span class=n>{k}/{n}</span>" if n else "<span class=n>n/a</span>"


def esc(s) -> str:
    return html.escape(str(s))


def build_html(routing: list[dict], answers: list[dict], n_cases: int, stale: dict) -> str:
    h = [f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>Decision model: evaluation</title>"
         f"<meta name=viewport content='width=device-width,initial-scale=1'><style>{CSS}</style></head><body><main>"]
    h.append("<h1>Decision model orchestration: how good are the decisions?</h1>")
    h.append(f"<p class=muted>Generated {time.strftime('%Y-%m-%d %H:%M')} from <code>eval/results/</code>. "
             f"Every number on this page was measured on this machine by <code>eval/run_eval.py</code>.</p>")
    h.append("<div class=flow><div class=box><b>User message</b>plus earlier turns</div><span class=arrow>→</span>"
             "<div class=box><b>Decision model</b>picks one route</div><span class=arrow>→</span>"
             "<div class=box><b>sql</b>write query, run read-only</div><div class=box><b>rag</b>search handbook, answer</div>"
             "<div class=box><b>chat</b>reply directly</div><div class=box><b>clarify</b>ask the user back</div></div>")

    h.append("<h2>1. Does it pick the right route?</h2>")
    h.append(f"<p>Each decision maker made the same {n_cases} decisions: 100 single messages (25 per route) and 52 turns "
             "inside 12 scripted conversations. The range after the overall figure is the 95% interval: with a test "
             "set this small, two decision makers whose ranges overlap cannot be told apart reliably.</p>")
    if routing:
        h.append("<div class=card><table><tr><th>Decision maker</th><th>Overall</th><th>95% range</th><th>Single messages</th>"
                 "<th>Turns in conversations</th><th>Turns that need context</th><th>Turns that change route</th>"
                 "<th>Misleading wording</th><th>Whole conversations right</th><th>Median time</th><th>90th pct.</th></tr>")
        for s in routing:
            k, n = s["overall"]
            lo, hi = s["ci"]
            h.append(f"<tr><td>{esc(s['router'])}</td><td><span class=bar style='width:{60 * k / n:.0f}px'></span><b>{pct(k, n)}</b> <span class=n>{k}/{n}</span></td>"
                     f"<td>{100 * lo:.0f}–{100 * hi:.0f}%</td><td>{cell(s['single'])}</td><td>{cell(s['conv'])}</td><td>{cell(s['context'])}</td>"
                     f"<td>{cell(s['switch'])}</td><td>{cell(s['hard'])}</td><td>{cell(s['whole_conv'])}</td>"
                     f"<td>{s['median_s']:.2f}s</td><td>{s['p90_s']:.2f}s</td></tr>")
        h.append("</table></div>")
        n_clar = routing[0]["per_route"]["clarify"][1]
        h.append("<p class=muted>Turns that need context: the message cannot be routed without the earlier turns (“And in November?”, “Yes please”). "
                 "Turns that change route: the correct route differs from the previous turn's. Misleading wording: the words point at another route "
                 "(“How many returns did we get?” is a database question although it says “returns”). "
                 f"The Arch-Router set-up with only sql and rag can never choose clarify, so the most it can score is {n_cases - n_clar}/{n_cases}.</p>")
        h.append("<h3>By route: of the messages that belong to a route, how many were sent there?</h3><div class=card><table><tr><th>Decision maker</th>"
                 + "".join(f"<th>{r}</th>" for r in ROUTE_NAMES) + "<th>Unreadable outputs</th></tr>")
        for s in routing:
            h.append(f"<tr><td>{esc(s['router'])}</td>" + "".join(f"<td>{cell(s['per_route'][r])}</td>" for r in ROUTE_NAMES)
                     + f"<td>{s['invalid']}</td></tr>")
        h.append("</table></div>")
        h.append("<h3>Where the wrong decisions went</h3><p class=muted>Rows: the correct route. Columns: the route chosen.</p><div class=grid>")
        for s in routing:
            h.append(f"<div class=card><b>{esc(s['router'])}</b><table class=cm><tr><th></th>" + "".join(f"<th>{g}</th>" for g in ROUTE_NAMES) + "</tr>")
            for e in ROUTE_NAMES:
                h.append(f"<tr><th>{e}</th>" + "".join(
                    f"<td class='{'d' if e == g else 'x' if s['confusion'][e][g] else ''}'>{s['confusion'][e][g] or ''}</td>" for g in ROUTE_NAMES) + "</tr>")
            h.append("</table></div>")
        h.append("</div>")
        h.append("<h3>Every wrong decision</h3>")
        for s in routing:
            wrong = [r for r in s["rows"] if not r["ok"]]
            if not wrong or len(wrong) > 45:
                continue
            h.append(f"<details class=card><summary><b>{esc(s['router'])}</b>: {len(wrong)} wrong</summary><table><tr><th>Case</th><th class=l>Message</th><th>Should be</th><th>Chose</th><th class=l>Its stated reason</th></tr>")
            for r in wrong:
                h.append(f"<tr><td>{r['id']}</td><td class=l>{esc(r['text'])}</td><td>{r['expected']}</td><td class=no>{r['got']}</td><td class=l>{esc(r['reason'])}</td></tr>")
            h.append("</table></details>")
    else:
        h.append("<p class=no>No routing results yet. Run <code>python3 eval/run_eval.py routing</code>.</p>")

    h.append("<h2>2. Once routed correctly, is the answer right?</h2>")
    h.append("<p>Here the route is fixed to the correct one, so this measures the worker model alone. "
             "Text-to-SQL: the query's result is compared with a reference query's result (extra columns allowed). "
             "RAG: the answer must contain the fact from the handbook, and the right document must be among the sections retrieved.</p>")
    if answers:
        h.append("<div class=card><table><tr><th>Worker model</th><th>SQL: correct result</th><th>SQL: sentence states it</th><th>SQL: query failed</th>"
                 "<th>SQL follow-ups</th><th>RAG: correct answer</th><th>RAG: right document found</th><th>RAG follow-ups</th><th>Median SQL turn</th><th>Median RAG turn</th></tr>")
        for a in answers:
            h.append(f"<tr><td>{esc(a['worker'])}</td><td>{cell(a['sql_result'])}</td><td>{cell(a['sql_answer'])}</td><td>{a['sql_failed']}</td>"
                     f"<td>{cell(a['sql_context'])}</td><td>{cell(a['rag_answer'])}</td><td>{cell(a['rag_retrieval'])}</td><td>{cell(a['rag_context'])}</td>"
                     f"<td>{a['median_sql_s']:.1f}s</td><td>{a['median_rag_s']:.1f}s</td></tr>")
        h.append("</table></div>")
        for a in answers:
            wrong = [r for r in a["rows"] if not r["ok"]]
            if not wrong:
                continue
            h.append(f"<details class=card><summary><b>{esc(a['worker'])}</b>: {len(wrong)} wrong answers</summary><table><tr><th>Case</th><th class=l>Question as understood</th><th class=l>What it produced</th><th class=l>Reference</th></tr>")
            for r in wrong:
                if r["route"] == "sql":
                    got = f"<code>{esc(r['sql'])}</code><br>{esc(r['sql_error'] or r['got'][:4])}"
                    ref = esc(r["gold"][:4])
                else:
                    got, ref = esc(r["answer"]), "sources: " + esc(", ".join(dict.fromkeys(r["sources"])))
                h.append(f"<tr><td>{r['id']}</td><td class=l>{esc(r['question'])}</td><td class=l>{got}</td><td class=l>{ref}</td></tr>")
            h.append("</table></details>")
    else:
        h.append("<p class=no>No answer results yet. Run <code>python3 eval/run_eval.py answers</code>.</p>")

    h.append("<h2>What this does and does not show</h2><div class=card><ul>"
             "<li>The test set was written by hand for this project (by the same author as the prompts). It is not real user traffic, and it is small.</li>"
             "<li>The route labels for vague messages are a judgement call: a reasonable person could send “Tell me about returns” to the handbook instead of asking back.</li>"
             "<li>Conversation histories are scripted, so every decision maker sees identical context. In live use a wrong early turn changes what follows; that is not measured here.</li>"
             "<li>Times are for this machine with one request at a time and the model already loaded.</li>"
             f"<li>Result rows left out because the test set, prompts or code changed after they were produced: {stale['routing']} routing, {stale['answers']} answers.</li>"
             "</ul></div></main></body></html>")
    return "".join(h)


def main():
    rf, af = routing_fingerprint(), answers_fingerprint()
    all_r, all_a = read_rows(RESULTS / "routing.jsonl"), read_rows(RESULTS / "answers.jsonl")
    r_rows = [r for r in all_r if r["fingerprint"] == rf]
    a_rows = [r for r in all_a if r["fingerprint"] == af]
    stale = {"routing": len(all_r) - len(r_rows), "answers": len(all_a) - len(a_rows)}
    routing, answers = routing_summary(r_rows), answers_summary(a_rows)
    n_cases = len(load_cases())
    OUT.write_text(build_html(routing, answers, n_cases, stale))

    print(f"Routing ({n_cases} decisions each)")
    print(f"  {'decision maker':32s} {'overall':>12s} {'95% range':>10s} {'context':>9s} {'switch':>8s} {'hard':>8s} {'clarify':>8s} {'median':>7s}")
    for s in routing:
        k, n = s["overall"]
        note = "" if n == n_cases else f"  (incomplete: {n}/{n_cases})"
        print(f"  {s['router']:32s} {pct(k, n):>5s} {k:3d}/{n:<3d} {100 * s['ci'][0]:3.0f}-{100 * s['ci'][1]:.0f}%  "
              f"{'%d/%d' % s['context']:>9s} {'%d/%d' % s['switch']:>8s} {'%d/%d' % s['hard']:>8s} "
              f"{'%d/%d' % s['per_route']['clarify']:>8s} {s['median_s']:6.2f}s{note}")
    print("Answers (route fixed to the correct one)")
    for a in answers:
        print(f"  {a['worker']:24s} SQL result {'%d/%d' % a['sql_result']}, sentence {'%d/%d' % a['sql_answer']}, failed {a['sql_failed']}"
              f" | RAG answer {'%d/%d' % a['rag_answer']}, retrieval {'%d/%d' % a['rag_retrieval']}"
              f" | median SQL {a['median_sql_s']:.1f}s, RAG {a['median_rag_s']:.1f}s")
    if any(stale.values()):
        print(f"(ignored out-of-date rows: {stale})")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
