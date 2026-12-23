"""Text-to-SQL route: write one read-only query, run it safely, put the result into words."""
import re
import sqlite3
import time

from . import config, llm

RULES = """Business rules:
- Dates are text in 'YYYY-MM-DD' form. Filter a month with e.g. order_date BETWEEN '2026-10-01' AND '2026-10-31', or with strftime('%Y-%m', order_date).
- Revenue, sales and units sold always EXCLUDE orders whose status is 'cancelled'. Plain counts of orders include every status unless the question says otherwise.
- Revenue is the sum of orders.total. Revenue for a product or category is the sum of order_items.quantity * order_items.unit_price.
- Units sold is the sum of order_items.quantity.
- A customer's spend is the sum of their non-cancelled orders' totals.
- Each row of the returns table is one returned order line.
- The data runs from 2025-01-01 to 2026-11-30. "This year" means 2026."""

SQL_SYSTEM = """You write SQLite queries for the Larkspur Outfitters shop database.

Schema:
{schema}

{rules}

Values that appear in the data (use these exact spellings; users often write names loosely or in the plural):
{values}

Write ONE SELECT statement that answers the question. Select only the columns needed to answer it, with readable column names. When the question asks for a ranking or "which ... most", order the rows and use LIMIT. Never modify data.
Reply with JSON: {{"sql": "..."}}"""

SQL_SCHEMA = {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}

ANSWER_SYSTEM = """You report database results to staff at Larkspur Outfitters.
Answer the question in one to three full sentences, using ONLY the query result given. Write every figure digit for digit as it appears in the result; you may put a $ sign in front of money. If the result is empty, say that no matching records were found. Do not mention SQL or queries."""

_FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex)\b", re.I)


class UnsafeSQL(ValueError):
    pass


def schema_text() -> str:
    con = _connect()
    try:
        rows = con.execute("SELECT sql FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
    finally:
        con.close()
    return "\n".join(r[0] + ";" for r in rows)


def value_hints() -> str:
    """The distinct values of the short text columns, read from the database, so the model can match
    what the user typed ("Granite Mid boots") to what is stored ('Granite Mid Hiking Boot')."""
    con = _connect()
    try:
        lines = []
        for table, column in (("products", "name"), ("products", "category"), ("customers", "state"),
                              ("customers", "loyalty_tier"), ("orders", "status"),
                              ("orders", "shipping_method"), ("returns", "reason")):
            vals = [r[0] for r in con.execute(f"SELECT DISTINCT {column} FROM {table} ORDER BY 1")]
            lines.append(f"- {table}.{column}: " + ", ".join(f"'{v}'" for v in vals))
        return "\n".join(lines)
    finally:
        con.close()


def _connect() -> sqlite3.Connection:
    # mode=ro: the file is opened read-only by SQLite itself, whatever the query says.
    return sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)


def check(sql: str) -> str:
    """Reject anything that is not a single SELECT. Returns the cleaned statement."""
    s = sql.strip().rstrip(";").strip()
    if not s:
        raise UnsafeSQL("empty query")
    if ";" in s:
        raise UnsafeSQL("more than one statement")
    if not re.match(r"(?is)^\s*(select|with)\b", s):
        raise UnsafeSQL("only SELECT statements are allowed")
    if _FORBIDDEN.search(s):
        raise UnsafeSQL("statement contains a keyword that could modify the database")
    return s


def run(sql: str, max_rows: int | None = None, seconds: float = 10.0) -> tuple[list[str], list[tuple]]:
    """Run a checked query on a read-only connection, with a time limit and a row cap."""
    s = check(sql)
    con = _connect()
    deadline = time.monotonic() + seconds
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10000)
    try:
        cur = con.execute(s)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchmany(max_rows or config.SQL_MAX_ROWS)
        return cols, rows
    finally:
        con.close()


def _table(cols: list[str], rows: list[tuple]) -> str:
    lines = [" | ".join(cols)]
    for r in rows:
        # Floats are written out with separators here so the model copies them instead of reformatting
        # them itself (a small model turned 47259.0 into "$472,590").
        lines.append(" | ".join("" if v is None else f"{v:,.2f}" if isinstance(v, float) else str(v) for v in r))
    return "\n".join(lines)


def answer(question: str) -> dict:
    """Generate SQL (one retry if it fails), run it, describe the result."""
    system = SQL_SYSTEM.format(schema=schema_text(), rules=RULES, values=value_hints())
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    timings = {"write_sql": 0.0, "run_sql": 0.0, "answer": 0.0}
    attempts, cols, rows, sql, error = [], [], [], "", None
    for _ in range(2):
        obj, secs, raw = llm.chat_json(config.WORKER_MODEL, messages, SQL_SCHEMA, max_tokens=400)
        timings["write_sql"] += secs
        sql = str(obj.get("sql", "")).strip()
        t0 = time.perf_counter()
        try:
            cols, rows = run(sql)
            error = None
        except (UnsafeSQL, sqlite3.Error) as e:
            error = f"{type(e).__name__}: {e}"
        timings["run_sql"] += time.perf_counter() - t0
        attempts.append({"sql": sql, "error": error})
        if error is None:
            break
        messages += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": f"That query failed with: {error}\nWrite a corrected query."}]
    if error is not None:
        return {"answer": "I could not get that from the database: the query I wrote failed twice "
                          f"({error}).", "sql": sql, "columns": [], "rows": [], "error": error,
                "attempts": attempts, "timings": timings}
    table = _table(cols, rows)
    note = f"\n(only the first {len(rows)} rows are shown)" if len(rows) >= config.SQL_MAX_ROWS else ""
    text, secs = llm.chat(config.WORKER_MODEL, [
        {"role": "system", "content": ANSWER_SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\nQuery result:\n{table}{note}"},
    ], max_tokens=300)
    timings["answer"] = secs
    return {"answer": text, "sql": sql, "columns": cols, "rows": [list(r) for r in rows], "error": None,
            "attempts": attempts, "timings": timings}
