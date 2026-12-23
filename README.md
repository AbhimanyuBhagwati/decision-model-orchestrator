# Decision-model orchestration

A user sends a message. A small **decision model** reads it (and the conversation so far) and picks one of
four routes. The chosen route does the work and answers. Everything runs locally through Ollama.

```
user message + earlier turns
        │
        ▼
  decision model ──►  sql      write one SELECT, run it read-only on SQLite, put the result into words
   (picks a route)    rag      find the matching handbook sections, answer only from them, cite the file
                      chat     reply directly (greetings, thanks, general questions)
                      clarify  ask the user a question back instead of guessing
```

![A four-turn conversation in the terminal, showing the route chosen for each turn](docs/chat.png)

*Output of a real `chat.py` run, rendered as an image.*

For `sql` and `rag`, a follow-up such as "And in November?" is first rewritten into a complete question
using the earlier turns, so the route itself never has to read the conversation.

The demo domain is a made-up outdoor-gear shop, Larkspur Outfitters: a SQLite database (600 customers,
40 products, 4,000 orders, 335 returns, generated from a fixed seed by `data/build_db.py`) and six handbook
documents in `data/docs/`.

## Try it

```sh
ollama serve                       # if it is not already running
python3 data/build_db.py           # creates data/shop.db
python3 chat.py                    # interactive; shows the decision, its reason, the SQL or sources, and timings
python3 chat.py "Which product has been returned the most?" "And what's the warranty on it?"
python3 chat.py --router arch-native     # keyword | embedding | arch | arch-native | any Ollama model name
```

No Python packages are needed (standard library only; written and run on Python 3.15).

## How good are the decisions? (measured 2026-12-23 on an M3 Max, 36 GB)

Test set: 152 labelled decisions in `eval/testset.json`: 100 single messages (25 per route) and 52 turns
inside 12 scripted conversations. Full detail, including every wrong decision, is in `eval/report.html`.

| Decision maker | Right route | 95% range | Turns that need context | Turns that change route | Misleading wording | Asks back when it should | Median time |
|---|---|---|---|---|---|---|---|
| qwen3:4b-instruct (general 4B model, JSON-constrained) | **137/152 (90%)** | 84–94% | 21/23 | 25/26 | 22/29 | 16/28 | 0.46 s |
| Embedding similarity (nomic-embed-text, no generation) | 123/152 (81%) | 74–86% | 11/23 | 23/26 | 16/29 | 21/28 | 0.02 s |
| llama3.2:3b (general 3B model, JSON-constrained) | 121/152 (80%) | 73–85% | 20/23 | 23/26 | 16/29 | 11/28 | 0.33 s |
| gemma3:4b (general 4B model, JSON-constrained) | 121/152 (80%) | 73–85% | 21/23 | 25/26 | 15/29 | 5/28 | 0.98 s |
| Arch-Router-1.5B, only sql and rag offered | 117/152 (77%) | 70–83% | 20/23 | 23/26 | 18/29 | 0/28 (cannot) | 0.14 s |
| Arch-Router-1.5B, all four routes offered | 98/152 (64%) | 57–72% | 13/23 | 16/26 | 17/29 | 11/28 | 0.13 s |
| Keyword rules (no model) | 91/152 (60%) | 52–67% | 8/23 | 15/26 | 15/29 | 17/28 | <0.01 s |

What the numbers say:

- **The general 4B model is the best decision maker here.** It got all 50 single database and handbook
  questions right, including the ones worded to mislead ("How many returns did we get?" is a database
  question).
- **Its weakness is turn-taking: knowing when to ask instead of guessing.** 12 of its 15 mistakes are vague
  messages ("Show me the numbers", "Is it covered?") that it sent to a look-up route instead of asking back.
- **It follows conversations well:** 21 of 23 turns that only make sense with the earlier turns, and 25 of 26
  turns where the user changes topic. 8 of the 12 conversations were routed correctly from start to finish.
- **Arch-Router**, the public model trained only for routing, is three times faster but does not fit this
  job as well. Offered all four routes it sends most handbook questions to `chat`. Offered only `sql` and
  `rag` (its own built-in "other" answer covers the rest) it gets 117 of the 124 decisions it is able to get,
  but it has no way to say "ask the user".
- **llama3.2:3b** follows conversations about as well (20/23) but guesses even more often: it asked back
  on only 11 of 28 vague messages and sent 9 handbook questions to the database.
- **gemma3:4b** matches the best model on conversations (21/23, 25/26) but almost never asks back (5 of 28).
- The embedding baseline is surprisingly good on single messages and poor on follow-ups (11/23), because it
  only sees the latest message.

### Once routed correctly, is the answer right?

The route is fixed to the correct one, so this measures the worker model alone (69 cases with a known answer).

| Worker model | SQL: correct result | SQL: sentence states it | RAG: correct answer | RAG: right document retrieved | Median SQL turn | Median RAG turn |
|---|---|---|---|---|---|---|
| qwen3:4b-instruct (default) | 28/34 | 27/34 | 35/35 | 35/35 | 1.2 s | 1.0 s |
| qwen3.6:35b | 33/34 | 31/34 | 35/35 | 35/35 | 2.8 s | 1.4 s |

- The small model's SQL errors are wrong joins and forgetting the "revenue excludes cancelled orders" rule.
- The "sentence states it" check is strict: two of the large model's three misses are correct answers that
  spell the number out ("Seven packs").
- **Why the small model is the default worker:** on this 36 GB Mac the 22 GB model and the 4B decision model
  do not stay loaded together, and Ollama then reloads a model at every step (measured: about 30 s per
  swap, 30 to 50 s per turn). To use the large worker anyway: `WORKER_MODEL=qwen3.6:35b ROUTER_MODEL=qwen3.6:35b python3 chat.py`
  (one model for both jobs, so nothing is swapped; this combination's routing accuracy was not measured).

### What was and was not tested

- Tested: the 152 routing decisions for each decision maker above; the 69 answer checks for two worker
  models; three live conversations of five or six turns through `chat.py`.
- **The test set was written by hand for this project, by the same author as the prompts. It is small and
  it is not real user traffic.** Labels for vague messages are a judgement call.
- **The worker prompts were revised once after the first answer run**, which scored 56/69 for the small
  worker (kept in `eval/results/answers_first_run.jsonl`). Changes: real product names and category values
  added to the SQL prompt, worked examples added to the follow-up rewriter, numbers pre-formatted before
  the model words them (it had turned 47,259 into "$472,590"), and five answer patterns loosened so that
  "2-year" counts as "2 years". The numbers above are after that revision, so they are somewhat optimistic.
  The decision model's prompt was **not** changed after seeing test results.
- Not tested: conversations where an early wrong decision changes what follows (histories are scripted);
  more than one request at a time; `eval/report.html` was checked only as the rendered image below, not by clicking through it in a browser.

![Top of the evaluation report: routing accuracy per decision maker and per route](docs/report.png)

## Run the measurements yourself

```sh
./models/setup_models.sh llama3.2:3b gemma3:4b    # fetch Arch-Router and extra models; result lines in logs/models.log
./eval/run_all.sh qwen3:4b-instruct qwen3.6:35b   # routing for every installed decision model, then answers per worker
tail -f logs/eval.log                             # or: python3 eval/run_eval.py status
open eval/report.html
```

Results are saved case by case, so a run can be stopped and restarted. Each result row is stamped with a
fingerprint of the test set, prompts, data and code; changing any of them makes old rows count as out of
date and they are re-run.

## Files

| Path | What it is |
|---|---|
| `orchestrator/router.py` | The decision step: route definitions, the decision prompt, and the four kinds of decision maker |
| `orchestrator/pipeline.py` | Decide → rewrite follow-up → run route → trace with timings |
| `orchestrator/sql.py` | Text-to-SQL: prompt, safety check (single SELECT, read-only connection, time limit, row cap), one retry |
| `orchestrator/rag.py` | Handbook search (one chunk per section, nomic-embed-text) and grounded answer |
| `orchestrator/config.py` | Model names and limits, each overridable by environment variable |
| `chat.py` | Terminal chat that shows every decision |
| `eval/testset.json` | The labelled test set, with reference SQL and expected facts |
| `eval/run_eval.py`, `eval/report.py`, `eval/run_all.sh` | Measurement, report, and a runner for both |
| `models/` | Arch-Router Modelfile and the model setup script |

## Notes on the models

- **Arch-Router-1.5B** (katanemo, fine-tuned from Qwen2.5-1.5B): `ollama pull hf.co/katanemo/Arch-Router-1.5B.gguf`
  failed twice here with "http: no Location header in response" (Ollama 0.40.3), so `models/setup_models.sh`
  downloads the Q4_K_M file directly and registers it as `arch-router:1.5b-q4`. Its licence is
  "katanemo-research" (`models/arch-router/LICENSE` after setup): read it before any use beyond evaluation.
- qwen3.8:27b-mlx was tried as the worker and dropped: about 9 to 15 s to read a 900-token prompt on every
  call, against about 1.2 s for qwen3.6:35b.
