# AI pipeline for expense processing

This pipeline processes Example Ltd expense claims. For each claim in `data/claims.csv`
it reads the attached PDF and decides on the **category**, the **amount in EUR** and the outcome:
`APPROVED`, `REJECTED` or `MANUAL_REVIEW`, with a short reasoning a person can read.
The output is `results.csv`.

**TL;DR of the approach:** Gemini reads each document and acts as the *judge*: it classifies the line
items, spots alcohol and personal items, assesses whether the business purpose is plausible, and checks
that the description matches the receipt. It also gives its own recommended decision. A small
deterministic rule engine then applies the policy's numbers (limits, duplicates, credit notes, amount
match) to those facts. The final decision is the stricter of the two: the AI can always escalate a claim
to a human, but it can never approve something the rules reject. Every reasoning line says which rule fired.

### Who decides what

| Policy rule | Decided by | How |
|---|---|---|
| Category (largest line-item total) | AI + code | AI categorises each line item, code sums them and picks the largest |
| 1 Meal limits, client name | AI + code | AI: is it a client meal, who is the client. Code: 30 / 80 EUR limits |
| 2 Public transport vs taxi for business | AI | AI: taxi or not, is the purpose plausible (e.g. 03:10 on a Saturday) |
| 3 Accommodation per night | AI + code | AI: number of nights. Code: 120 EUR/night |
| 4 Equipment/software/services > 200 | code | exact threshold, 200.00 is still approved |
| 5 Alcohol, 6 Personal | AI | flags per line item (beer, brandy, video game, ...) |
| 7 Clear business purpose | AI | `clear / doubtful / missing / personal`, plus a vendor plausibility check |
| 8 Amount matches | code | claim vs the `TOTAL` parsed from the PDF text |
| 9 Duplicates | code | file hash, text hash, vendor + document number |
| 10 Credit note | AI + code | document type from AI, negative total from code |
| Anything else | AI | second-opinion recommendation; an objection to an approval → `MANUAL_REVIEW` |

## How to run

Requirements: Python 3.10+.

```bash
pip install -r requirements.txt

# API key: copy the template and put your Gemini key in it (.env is git-ignored)
cp .env.example .env        # then edit GEMINI_API_KEY=...
# or set it in the shell instead:
#   PowerShell:  $env:GEMINI_API_KEY="..."
#   bash:        export GEMINI_API_KEY=...

python main.py              # writes results.csv and results_details.json
python -m pytest -q         # unit tests, no API calls needed
```

Useful options: `--limit 5` (first N claims only), `--no-cache` (ignore cached model
responses), `--model gemini-...`, `--claims/--documents/--policy/--output` for other inputs.
Settings in `.env`: `GEMINI_API_KEY`, `GEMINI_MODEL` (default `gemini-flash-lite-latest`),
`GEMINI_RPM` (default 12).

## Which AI model and why

**Google Gemini `gemini-flash-lite-latest`**, called through the REST API (no SDK needed).

- The free tier gives about 15 requests/min and 500/day, enough for 40 claims plus
  re-runs. Flash allows only 20 requests/day.
- It supports **structured output** (`responseSchema`), so every answer is valid JSON that
  matches a schema, with enums for categories and judgements. This removes most
  parsing problems.
- It is multimodal. When a PDF has no text layer (a scan), the pipeline sends the PDF
  itself instead of the extracted text.
- These documents are short and simple, so a small model is enough as long as it only
  extracts facts and leaves the arithmetic to code (see below).

## How the pipeline arrives at its results

```
claims.csv ─┐
PDFs ───────┼─► 1. Load ─► 2. AI extraction (Gemini) ─► 3. Duplicate detection ─► 4. Policy engine ─► results.csv
policy.md ──┘     (pdfplumber text)  (facts + judgements)    (hash / vendor+number)   (deterministic rules)
```

1. **Load** (`loader.py`): reads the claims, extracts the PDF text with `pdfplumber`, and loads
   the policy from `policy/expense_policy.md`. The policy text is also sent to the model as context.
2. **AI extraction** (`extraction.py`): one Gemini call per claim with the claim (amount,
   description) and the document text. The model returns JSON with:
   - document type (invoice / receipt / ticket / **credit note**), vendor, document number, total, currency;
   - **line items**, each with an amount, a category and `is_alcohol` / `is_personal` flags;
   - client meal + **client name**, taxi flag, number of accommodation nights;
   - **business purpose**: `clear | doubtful | missing | personal`, with a one-line reason;
   - whether the **claim description matches the document** (e.g. "headset" claimed,
     receipt shows a game controller and a video game).

   This is the part code cannot do well: reading free-form documents and judging plausibility
   (a "business meeting" taxi at 03:10 on a Saturday, a "workshop room" from a car dealership,
   "misc" or "Expenses" as the only description).
3. **Duplicate detection** (`pipeline.py`): the same document submitted twice is found by
   file hash, normalised-text hash, and the vendor + document number from the AI step.
   So it also catches a re-scanned copy of the same receipt.
4. **Policy engine** (`rules.py`, deterministic): applies the policy to the extracted facts.
   - **Category**: the category with the largest line-item total (computed in code, not guessed).
   - **Amount**: the document total in EUR, read **deterministically** from the `TOTAL … EUR` line of
     the PDF text, so a model misreading cannot change the amount. When the AI line items do not add up
     to that total, the claim goes to `MANUAL_REVIEW`. When the claim differs, the document amount is reported.
   - **Rules**: duplicates and credit notes → `MANUAL_REVIEW`. Alcohol-only or personal →
     `REJECTED`. Meals over 30 EUR (80 EUR with a client, client name required) → `REJECTED`.
     Accommodation over 120 EUR per night → `REJECTED`. Equipment/software/services over 200 EUR →
     `MANUAL_REVIEW`. Amount mismatch, description mismatch, or missing/doubtful business purpose
     → `MANUAL_REVIEW`. Public transport is always approved. A taxi needs a clear business purpose.
   - **Precedence**: "blocking" review rules (duplicate, credit note) > `REJECTED` > `MANUAL_REVIEW` > `APPROVED`.
   - **Reasoning** is built from the rules that fired. For `MANUAL_REVIEW` it always ends with
     *"Reviewer should check: …"*. For `APPROVED` it says which limit was checked.

**Evidence from the committed run:** the AI reviewer's own recommendation agreed with the final
decision on 32/40 claims. Of the 8 disagreements, 4 are duplicates (the model sees only one claim, so it
cannot know about the other submission). On claim #9 the model wrote *"95.00 EUR is greater than 80 EUR,
thus it should be REJECTED"* and still output `APPROVED`. That is exactly why the numeric limits live in
code. The other 3 (#13, #29, #36) were stricter than the rules (REJECTED vs MANUAL_REVIEW). The pipeline
prints these disagreements at the end of every run.

**Why split the work like this:** LLMs are good at reading and judging, but unreliable with
thresholds and arithmetic ("is 200.00 over 200?", "per night or total?"). Keeping the limits in
code makes them exact and testable, and every decision can be traced to a named rule.
`results_details.json` stores the raw AI extraction and the findings for each claim as an audit trail.

### Rate limits and errors

- A sliding-window **rate limiter** keeps calls at `GEMINI_RPM` (default 12, below the ~15 RPM free limit).
- **Retries** with exponential backoff and jitter on HTTP 429/500/502/503/504, network errors,
  timeouts and malformed model JSON. When the server sends a `retryDelay`, that delay is used.
  Non-retryable errors (400/401/403) fail immediately.
- A **daily-quota** 429 (quota id `…PerDay…`) is recognised and the run stops calling the API
  immediately instead of retrying every claim. The remaining claims go to `MANUAL_REVIEW`.
- If a claim still fails, the batch **does not crash**: that claim becomes `MANUAL_REVIEW` with
  "Automatic processing failed …" and the rest is processed.
- Model responses are **cached** in `.cache/llm/`, keyed by model + prompt + document, so re-runs
  use no quota and give the same results. Use `--no-cache` to force fresh calls.

## Results of the committed run

`results.csv` was produced by a real Gemini run (`gemini-flash-lite-latest`; several HTTP 503s
and one per-minute HTTP 429 during the run were retried automatically): **21 APPROVED, 5 REJECTED, 14 MANUAL_REVIEW**.
Examples of what the AI step caught:

| Claim | What happened |
|---|---|
| #1 "Lunch with client" | Receipt is only beer and plum brandy → REJECTED (alcohol) |
| #10 "Headset for online meetings" | Receipt is a game controller + video game → REJECTED (personal) |
| #33 "Taxi, business meeting" | Ride at 03:10 on a Saturday → MANUAL_REVIEW (doubtful purpose) |
| #8/#23, #21/#25 | Same receipt submitted twice → MANUAL_REVIEW for both |
| #13 "Bus to the airport" | Claimed 30.00, ticket is 10.00 → MANUAL_REVIEW, amount reported as 10.00 |
| #17 hotel 140 EUR | Room 110 + dinner 20 + parking 10 → accommodation, 110/night → APPROVED |
| #22 Amsterdam | 2 nights × 150 EUR → REJECTED (over 120/night) |
| #11 "misc", #29 "Expenses" | No business purpose → MANUAL_REVIEW |
| #36 "Room for a team workshop" | Invoiced by a car dealership → MANUAL_REVIEW (implausible vendor) |

Debatable cases: #11/#29 (no purpose) and #13/#33 could also be read as REJECTED. I chose
MANUAL_REVIEW because the employee may be able to clarify, and a wrong rejection is hard to undo.

## What I would improve with more time

- **Ground-truth evaluation set**: label the 40 claims by hand and report accuracy per field
  (see Regression protection below).
- **Partial approvals**: the policy only allows three outcomes. In practice you would approve the
  allowed part (e.g. a meal without the alcohol, or up to the meal limit) and show it as a separate amount.
- **Currency conversion** using the ECB rate on the document date (now non-EUR goes to manual review).
- **Cross-claim context for the AI**: give the model the employee's other claims, so it can reason about
  duplicates and patterns itself.
- **Self-consistency for borderline judgements**: run the business-purpose judgement 2–3 times
  (or with a stronger model) and send disagreements to manual review.
- **Employee history**: catch duplicates across months and repeated patterns, and check that the
  document date is not after the submission date or too old.
- **Policy as configuration**: limits in a YAML file instead of constants, so finance can change them.
- **Batching/concurrency**: several documents per request, or async calls within the RPM budget, for large volumes.
- A small web UI for reviewers to work through the `MANUAL_REVIEW` queue.

## Regression protection (bonus)

How to make sure a prompt or model change does not break results:

1. **Golden dataset**: keep the 40 claims (and every new tricky case found in production) with
   human-verified expected `category`, `amount_eur`, `decision` and the expected key AI facts
   (e.g. `is_alcohol`, `business_purpose`).
2. **Two test layers**:
   - *Deterministic* (`tests/`, already implemented): the policy engine is unit-tested with
     hand-made extractions, so rule changes are covered without calling the model. These run on every commit.
   - *Model evaluation*: a script runs the full pipeline on the golden set (with `--no-cache`) and
     compares to the expected values. It reports accuracy per field, a confusion matrix of decisions,
     and the exact claims that changed compared to the last accepted run.
3. **Gates in CI** for any change to `extraction.py`, the prompt, the schema or `GEMINI_MODEL`: no
   drop in decision accuracy, and **zero new false APPROVED** (approving a bad claim costs more than
   sending a good one to review). Amount and category must match exactly.
4. **Stability**: run the evaluation 3× (temperature is already 0) to find flaky cases, and pin a
   specific model version in production instead of `-latest`, so the provider cannot change it silently.
5. Save the AI extractions (`results_details.json`) per run, so a diff shows whether a regression
   came from the AI step or from the rules.

## Project layout

```
main.py                     CLI entry point
expense_pipeline/
  loader.py                 claims, PDF text, policy
  llm.py                    Gemini REST client: rate limiter, retries, cache
  extraction.py             prompt + JSON schema, AI facts/judgements
  rules.py                  deterministic policy engine + reasoning
  pipeline.py               orchestration, duplicate detection, CSV output
policy/expense_policy.md    the expense policy (loaded at runtime)
data/claims.csv, data/documents/   input
tests/                      unit tests (no API key needed)
results.csv                 output of one run
results_details.json        audit trail of that run
```
