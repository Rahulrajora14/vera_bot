# Vera: magicpin Merchant AI Assistant (challenge submission by Rahul Rajora)

## Approach
I built it in two layers. The first layer writes every message from verified facts. The second layer can make the wording sound more natural, but a validator checks its output before anything is sent.

1. **Deterministic composer (`composer.py`).** It dispatches on `trigger.kind` and has 30+ handlers covering all 24 dataset kinds plus the brief's extra kinds. Every handler pulls facts only from the 4 contexts:
   - the trigger payload (dates, deltas, batch numbers, slots)
   - the category (digest citations, peer stats, seasonal beats, trend signals, voice/taboos)
   - the merchant (performance, 7-day deltas, live offers, review themes and quotes, customer aggregates, conversation history)
   - the customer (name, language preference, last visit, preferred slots)

   Each message follows the same pattern: the "why now" hook first, one merchant-specific anchor in the middle, and exactly **one CTA as the last sentence**. Merchant-facing messages are Hinglish when the merchant's languages include `hi`. Customer-facing messages follow `language_pref`, with Namaste/"ji" for Hindi speakers and seniors and Vanakkam/Namaskara for Tamil/Kannada speakers.
2. **LLM-first writer (`llm.py`).** An LLM writes the final message from all 4 contexts. It is given the deterministic draft as a fact-checked reference, so the draft keeps the facts and the judgment while the LLM improves the flow, the "why now" hook and the pull of the CTA. Providers are tried in this order: **OpenRouter free models** (auto-picked from the live catalogue: Gemma-4-31B, GLM-5.3, Nemotron), then **Gemini**, then the deterministic draft. Every LLM output must pass a validator:
   - every number must exist in the contexts
   - at least 88% of the draft's facts and quotes must be kept
   - no taboo words
   - the CTA keyword and the salutation must survive
   - the length must stay within bounds

   **Built for free-tier limits** (20 requests/minute, 50/day):
   - a per-minute limiter and a daily budget, read from the key itself
   - an input-hash cache, so the same input never costs a second call
   - messages are **pre-composed in the background as soon as a trigger is pushed**, so `/v1/tick` answers instantly
   - messages are re-composed when the merchant's data changes
3. **Multi-turn engine (`conversation_handlers.py`).** Each reply is routed rules-first:
   - **Opt-out:** end immediately.
   - **Auto-reply:** detected by canned patterns or identical repeats, tracked per merchant across conversation ids. The bot sends one nudge aimed at the owner, then ends.
   - **Commitment** ("let's do it", "haan kar do"): action mode. The bot delivers the actual artefact (post copy, checklist, WhatsApp draft) with no re-qualifying. After that it confirms the work is live, and stops when the merchant says thanks.
   - **Abuse:** one apology plus a STOP option. Repeated abuse ends the conversation.
   - **Busy:** `wait`.
   - **Decline:** a graceful one-line close.
   - **Off-topic** (GST/loans): a polite boundary, then a steer back to the pending item.
   - **"What will it say?":** the bot shows a preview of the draft.

   Language is re-detected on every turn.
4. **Server (`bot.py`, FastAPI).**
   - Versioned, idempotent context store (409 on a stale version).
   - Tick ranking by urgency, then expiry.
   - One new thread per recipient per tick.
   - Dedup by `suppression_key` and by identical body per recipient.
   - Stops after 3 unanswered nudges.
   - Never more than 20 actions per tick.
   - A 20-second tick budget with deterministic fallback, so the bot never times out.
   - `/v1/teardown` wipes all state.

5. **Adapts to injected context.** For every merchant the bot keeps a snapshot from its last message. When the judge pushes new numbers, the next message cites exactly what moved (e.g. "calls 18 → 27, views 2,410 → 3,100"), and messages written before the update are rewritten.
6. **Reliability.**
   - State (contexts, suppression, conversations) is saved to disk and reloaded, so a restart doesn't lose the 255 pushed contexts.
   - The bot pings its own `/v1/healthz` every 10 minutes (`RENDER_EXTERNAL_URL`) so a free host never sleeps into a timeout.
   - Questions about the merchant's own numbers (calls, views, CTR, offers, plan, customers, reviews) are answered straight from the context, even when the LLM budget is used up.
   - The single CTA is phrased differently on each turn, so threads don't read like a script.

## Tradeoffs
- **Being correct mattered more than being clever.** Many triggers in the generated dataset carry only placeholder payloads. In those cases the bot falls back to comparisons against peers, subscription state, or catalog offers clearly labelled as catalog suggestions. It never invents a competitor name, a price or a study. For festival triggers without details it uses fixed-date events only (Yoga Day, World No Tobacco Day, …).
- **Rules first, LLM second.** This gives deterministic, testable behaviour within the 30-second limit and fully covers the judge's stress scenarios. The LLM can only improve on a draft that is already correct, never replace its facts.
- **Time anchoring.** The bot uses the judge's `now`. If that clock is far past a trigger's `expires_at` (for example, the local simulator running on today's date), it anchors to the dataset's own timeline.

## What extra context would help most
Real appointment slots and service prices per merchant; review counts and ratings in the generated merchants; trigger payloads for the placeholder kinds; and a feedback signal on which CTA types each merchant actually answers.

## Run
```bash
pip install -r requirements.txt
cd dataset && python generate_dataset.py --out ./expanded && cd ..
export OPENROUTER_API_KEY=...        # optional (GEMINI_API_KEY also works as a fallback)
uvicorn bot:app --host 0.0.0.0 --port 8080
python generate_submission.py        # -> submission.jsonl (30 test pairs)
python tests/harness.py              # full contract + replay checks against the local server
python tests/test_llm_layer.py       # LLM layer tests (providers mocked)
python tests/test_upgrades.py        # context-change adaptation, data Q&A, restart persistence
# GET /v1/debug/llm shows provider, quota used and cache state
```
Deploy: `render.yaml` is included (Render). Set `OPENROUTER_API_KEY` in the dashboard. The store is in memory, so run with a single worker and no restarts during the test.
