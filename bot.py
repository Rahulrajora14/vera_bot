"""
Vera — magicpin merchant AI assistant (challenge submission).

Run:  uvicorn bot:app --host 0.0.0.0 --port 8080
Env:  GEMINI_API_KEY (optional, enables the Gemini layer), GEMINI_MODEL, TEAM_NAME, TEAM_MEMBERS, CONTACT_EMAIL

Endpoints: POST /v1/context, POST /v1/tick, POST /v1/reply, GET /v1/healthz, GET /v1/metadata
           (+ POST /v1/teardown, GET / for a friendly ping)

Also exposes the brief's offline contract:
    compose(category, merchant, trigger, customer) -> {body, cta, send_as, suppression_key, rationale}
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait as fwait
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import llm
from composer import compose_deterministic, describe_changes, parse_dt
import pickle
import urllib.request
from conversation_handlers import ConversationState, reset_memory, respond

VERSION = "2.1.0"
START = time.time()
SCOPES = ("category", "merchant", "customer", "trigger")
TICK_BUDGET_S = 20.0
MAX_ACTIONS = 20

app = FastAPI(title="Vera — magicpin merchant assistant", version=VERSION)

_lock = threading.RLock()
contexts: dict[tuple[str, str], dict] = {}          # (scope, id) -> {"version", "payload"}
conversations: dict[str, ConversationState] = {}
sent_suppression: set[str] = set()
merchant_optout: set[str] = set()
unanswered: dict[str, int] = {}                      # recipient -> proactive sends with no reply since
sent_bodies_by_recipient: dict[str, set] = {}        # recipient -> bodies already sent (anti-repetition)


baseline: dict[str, dict] = {}                       # merchant_id -> snapshot at our last message (for "what changed")
STATE_FILE = os.environ.get("VERA_STATE_FILE", "/tmp/vera_state.pkl")
_dirty = threading.Event()


def _merchant(mid: Optional[str]) -> Optional[dict]:
    """Merchant context + what moved since the last snapshot we messaged them on."""
    m = _get("merchant", mid)
    if not m:
        return None
    base = baseline.get(mid)
    if base is not None and base is not m:
        ch = describe_changes(base, m)
        if ch:
            return dict(m, _changes=ch)
    return m


def _save_state() -> None:
    try:
        with _lock:
            blob = pickle.dumps({"contexts": contexts, "conversations": conversations, "sent_suppression": sent_suppression,
                                 "merchant_optout": merchant_optout, "unanswered": unanswered, "baseline": baseline,
                                 "sent_bodies_by_recipient": sent_bodies_by_recipient})
        tmp = STATE_FILE + ".tmp"
        with open(tmp, "wb") as fh:
            fh.write(blob)
        os.replace(tmp, STATE_FILE)
    except Exception:
        pass


def _load_state() -> None:
    try:
        with open(STATE_FILE, "rb") as fh:
            s = pickle.load(fh)
        with _lock:
            contexts.update(s.get("contexts", {}))
            conversations.update(s.get("conversations", {}))
            sent_suppression.update(s.get("sent_suppression", set()))
            merchant_optout.update(s.get("merchant_optout", set()))
            unanswered.update(s.get("unanswered", {}))
            baseline.update(s.get("baseline", {}))
            sent_bodies_by_recipient.update(s.get("sent_bodies_by_recipient", {}))
    except Exception:
        pass


def _saver_loop() -> None:
    while True:
        _dirty.wait()
        time.sleep(3)
        _dirty.clear()
        _save_state()


def _keepalive_loop() -> None:
    """Free hosts sleep after ~15 idle minutes; a sleeping bot times out the judge's first calls."""
    url = (os.environ.get("KEEPALIVE_URL") or os.environ.get("RENDER_EXTERNAL_URL") or "").rstrip("/")
    if not url:
        return
    while True:
        time.sleep(int(os.environ.get("KEEPALIVE_SECONDS", "600")))
        try:
            urllib.request.urlopen(url + "/v1/healthz", timeout=20).read()
        except Exception:
            pass


def _recipient(mid: Optional[str], cust_id: Optional[str]) -> str:
    return f"{mid}|{cust_id}" if cust_id else str(mid)
_pool = ThreadPoolExecutor(max_workers=8)
_bg = ThreadPoolExecutor(max_workers=3)          # background pre-composition (paced by the LLM rate limiter)
precomputed: dict[str, tuple] = {}               # trigger_id -> (fingerprint, result)
inflight: dict[str, tuple] = {}                  # trigger_id -> (fingerprint, future)


# --------------------------------------------------------------------------------------
# Offline contract (brief §7.1)
# --------------------------------------------------------------------------------------

def compose(category: dict, merchant: dict, trigger: dict, customer: Optional[dict] = None,
            now: Optional[datetime] = None, use_llm: bool = True, llm_timeout: Optional[float] = None) -> dict:
    """Deterministic, fact-checked draft -> LLM composes the final message from all 4 contexts (validated).
    Any LLM failure (no key, quota, timeout, validation) keeps the deterministic draft."""
    out = compose_deterministic(category, merchant, trigger, customer, now)
    out["composer"] = "deterministic"
    if use_llm and llm.enabled():
        try:
            res = llm.compose(out, category, merchant, trigger, customer,
                              timeout=llm_timeout if llm_timeout is not None else llm.TIMEOUT)
        except Exception:
            res = None
        if res:
            out["body"] = res["body"]
            out["composer"] = "llm"
            extra = f" LLM: {res['rationale']}" if res.get("rationale") else ""
            out["rationale"] = out["rationale"] + extra + " [LLM-composed from all 4 contexts; numbers validated against context]"
    return out


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------

def _get(scope: str, cid: Optional[str]) -> Optional[dict]:
    if not cid:
        return None
    rec = contexts.get((scope, cid))
    return rec["payload"] if rec else None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _bad(reason: str, details: str = "", code: int = 400) -> JSONResponse:
    return JSONResponse(status_code=code, content={"accepted": False, "reason": reason, "details": details})


def _ver(scope: str, cid: Optional[str]) -> Optional[int]:
    rec = contexts.get((scope, cid)) if cid else None
    return rec["version"] if rec else None


def _resolve(trg: dict) -> tuple:
    """(merchant, category, customer, fingerprint) for a trigger, from the freshest stored contexts."""
    mid = trg.get("merchant_id") or (trg.get("payload") or {}).get("merchant_id")
    merchant = _merchant(mid)
    slug = (merchant or {}).get("category_slug")
    category = _get("category", slug) or {}
    cust_id = trg.get("customer_id") or (trg.get("payload") or {}).get("customer_id")
    customer = _get("customer", cust_id) if cust_id else None
    fp = (_ver("trigger", trg.get("id")), _ver("merchant", mid), _ver("category", slug), _ver("customer", cust_id),
          json.dumps((merchant or {}).get("_changes"), default=str))
    return merchant, category, customer, fp


def _schedule_precompute(tid: str) -> None:
    """Compose in the background as soon as a trigger (or its merchant data) arrives, so /v1/tick is instant."""
    if not llm.enabled():
        return
    with _lock:
        trg = _get("trigger", tid)
        if not trg or (trg.get("suppression_key") or tid) in sent_suppression:
            return
        merchant, category, customer, fp = _resolve(trg)
        if not merchant or (trg.get("customer_id") and customer is None):
            return
        if precomputed.get(tid, (None,))[0] == fp or inflight.get(tid, (None,))[0] == fp:
            return

        def job():
            res = compose(category, merchant, trg, customer, now=None)
            with _lock:
                precomputed[tid] = (fp, res)
                inflight.pop(tid, None)
            return res
        inflight[tid] = (fp, _bg.submit(job))


def _conv_id(merchant_id: str, kind: str, customer_id: Optional[str]) -> str:
    short = "_".join(merchant_id.split("_")[:2])
    base = f"conv_{short}_{kind}" + (f"_{customer_id.split('_')[1]}" if customer_id and "_" in customer_id else "")
    cid, i = base, 2
    while cid in conversations:
        cid, i = f"{base}_{i}", i + 1
    return cid


# --------------------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------------------

@app.get("/")
async def root():
    return {"service": "vera", "status": "ok", "docs": "/docs"}


@app.get("/v1/healthz")
async def healthz():
    counts = {s: 0 for s in SCOPES}
    with _lock:
        for (scope, _) in contexts:
            counts[scope] = counts.get(scope, 0) + 1
    return {"status": "ok", "uptime_seconds": int(time.time() - START), "contexts_loaded": counts}


@app.get("/v1/metadata")
async def metadata():
    members = [m.strip() for m in os.environ.get("TEAM_MEMBERS", "Rahul Rajora").split(",") if m.strip()]
    return {
        "team_name": os.environ.get("TEAM_NAME", "Rahul Rajora"),
        "team_members": members,
        "model": (f"{llm.describe_model()} — LLM-first composer over a fact-checked deterministic draft"
                  if llm.enabled() else "deterministic composer (no LLM key set)"),
        "approach": ("Two-layer composer: a per-trigger-kind deterministic engine builds a fact-checked draft from the 4 "
                     "contexts (judgment: why-now, merchant anchor, category voice, single CTA); an LLM (OpenRouter free "
                     "models, Gemini fallback, temperature 0) then writes the final message from all contexts, gated by a "
                     "validator (every number must exist in context, taboo words, CTA + salutation kept). Messages are "
                     "pre-composed in the background when triggers arrive and re-composed when merchant data changes. "
                     "Rule-first multi-turn engine: auto-reply detection (cross-conversation), intent->action handoff with "
                     "real artefacts, opt-out, hostility, off-topic boundaries, per-turn language mirroring."),
        "contact_email": os.environ.get("CONTACT_EMAIL", "rajorarahul850@gmail.com"),
        "version": VERSION,
        "submitted_at": os.environ.get("SUBMITTED_AT", "2026-12-10T00:00:00Z"),
    }


@app.post("/v1/context")
async def push_context(request: Request):
    try:
        body = await request.json()
    except Exception:
        return _bad("malformed_json")
    if not isinstance(body, dict):
        return _bad("malformed_body")
    scope, cid, version, payload = body.get("scope"), body.get("context_id"), body.get("version"), body.get("payload")
    if scope not in SCOPES:
        return _bad("invalid_scope", f"scope must be one of {SCOPES}")
    if not cid or not isinstance(cid, str):
        return _bad("invalid_context_id")
    try:
        version = int(version)
    except Exception:
        return _bad("invalid_version")
    if not isinstance(payload, dict):
        return _bad("invalid_payload")
    with _lock:
        cur = contexts.get((scope, cid))
        if cur and cur["version"] >= version:
            return JSONResponse(status_code=409, content={"accepted": False, "reason": "stale_version",
                                                          "current_version": cur["version"]})
        contexts[(scope, cid)] = {"version": version, "payload": payload}
        if scope == "merchant" and cid not in baseline:
            baseline[cid] = cur["payload"] if cur else payload
        # keep in-flight conversations on the freshest data
        for st in conversations.values():
            if scope == "merchant" and st.merchant_id == cid:
                st.merchant = _merchant(cid) or payload
            elif scope == "customer" and st.customer_id == cid:
                st.customer = payload
            elif scope == "category" and (st.merchant or {}).get("category_slug") == cid:
                st.category = payload
        # which pending triggers need (re)composing with this new data?
        todo = []
        if scope == "trigger":
            todo = [cid]
        elif scope in ("merchant", "customer"):
            key = "merchant_id" if scope == "merchant" else "customer_id"
            todo = [tid for (sc, tid), rec in contexts.items() if sc == "trigger"
                    and (rec["payload"].get(key) == cid) and tid in precomputed]
    for tid in todo:
        _schedule_precompute(tid)
    _dirty.set()
    return {"accepted": True, "ack_id": f"ack_{cid}_v{version}", "stored_at": _now_iso()}


@app.post("/v1/tick")
async def tick(request: Request):
    t0 = time.time()
    try:
        body = await request.json()
    except Exception:
        body = {}
    now = parse_dt((body or {}).get("now")) or datetime.now(timezone.utc)
    trig_ids = [t for t in ((body or {}).get("available_triggers") or []) if isinstance(t, str)]

    plans = []
    with _lock:
        for tid in dict.fromkeys(trig_ids):
            trg = _get("trigger", tid)
            if not trg:
                continue
            skey = trg.get("suppression_key") or f"{tid}"
            if skey in sent_suppression:
                continue
            mid = trg.get("merchant_id") or (trg.get("payload") or {}).get("merchant_id")
            merchant = _merchant(mid)
            if not merchant or mid in merchant_optout:
                continue
            category = _get("category", merchant.get("category_slug")) or {}
            cust_id = trg.get("customer_id") or (trg.get("payload") or {}).get("customer_id")
            if unanswered.get(_recipient(mid, cust_id), 0) >= 3:   # 3 unanswered nudges -> stop
                continue
            customer = _get("customer", cust_id) if cust_id else None
            if cust_id and customer is None:
                continue          # never message a customer we hold no context (or consent) for
            if customer and (customer.get("preferences") or {}).get("reminder_opt_in") is False:
                continue
            plans.append((tid, trg, merchant, category, customer, skey))

    # rank: urgency desc, soonest expiry first
    def _rank(p):
        trg = p[1]
        exp = parse_dt(trg.get("expires_at"))
        return (-(trg.get("urgency") or 0), exp.timestamp() if exp else 9e18)
    plans.sort(key=_rank)

    chosen, merchant_slots = [], set()
    for p in plans:
        tid, trg, merchant, category, customer, skey = p
        mid = merchant.get("merchant_id")
        key = (mid, customer.get("customer_id") if customer else None)
        if key in merchant_slots:               # max one new thread per recipient per tick
            continue
        merchant_slots.add(key)
        chosen.append(p)
        if len(chosen) >= MAX_ACTIONS:
            break

    def build(p):
        tid, trg, merchant, category, customer, skey = p
        with _lock:
            _, _, _, fp = _resolve(trg)
            pre = precomputed.get(tid)
            fl = inflight.get(tid)
        if pre and pre[0] == fp:
            return p, pre[1]
        left = TICK_BUDGET_S - (time.time() - t0) - 1.5
        if fl and fl[0] == fp and left > 1:
            try:
                return p, fl[1].result(timeout=left)
            except Exception:
                pass
        left = TICK_BUDGET_S - (time.time() - t0) - 1.5
        return p, compose(category, merchant, trg, customer, now=now, use_llm=left > 4, llm_timeout=max(1.0, left))

    futures = [_pool.submit(build, p) for p in chosen]
    remaining = max(1.0, TICK_BUDGET_S - (time.time() - t0))
    done, not_done = fwait(futures, timeout=remaining)
    results = []
    for f in futures:
        if f in done and not f.exception():
            results.append(f.result())
        else:  # LLM too slow -> deterministic draft, never miss the budget
            idx = futures.index(f)
            p = chosen[idx]
            results.append((p, compose(p[3], p[2], p[1], p[4], now=now, use_llm=False)))

    actions = []
    with _lock:
        for p, out in results:
            tid, trg, merchant, category, customer, skey = p
            mid = merchant.get("merchant_id")
            cust_id = customer.get("customer_id") if customer else None
            rkey = _recipient(mid, cust_id)
            if out["body"] in sent_bodies_by_recipient.get(rkey, set()):
                sent_suppression.add(skey)     # identical message already delivered -> nothing new to say
                continue
            sent_bodies_by_recipient.setdefault(rkey, set()).add(out["body"])
            conv_id = _conv_id(mid, trg.get("kind", "msg"), cust_id)
            st = ConversationState(conversation_id=conv_id, merchant_id=mid, customer_id=cust_id, trigger_id=tid,
                                   kind=trg.get("kind"), send_as=out["send_as"], category=category, merchant=merchant,
                                   trigger=trg, customer=customer)
            st.history.append({"role": "bot", "text": out["body"]})
            st.sent_bodies.add(out["body"])
            conversations[conv_id] = st
            sent_suppression.add(skey)
            unanswered[rkey] = unanswered.get(rkey, 0) + 1
            if not cust_id:
                baseline[mid] = _get("merchant", mid)   # changes are now "since this message"
            actions.append({
                "conversation_id": conv_id, "merchant_id": mid, "customer_id": cust_id,
                "send_as": out["send_as"], "trigger_id": tid,
                "template_name": out["template_name"], "template_params": out["template_params"],
                "body": out["body"], "cta": out["cta"], "suppression_key": out["suppression_key"],
                "rationale": out["rationale"],
            })
    if actions:
        _dirty.set()
    return {"actions": actions}


@app.post("/v1/reply")
async def reply(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"action": "wait", "wait_seconds": 60, "rationale": "malformed request"})
    conv_id = str(body.get("conversation_id") or f"conv_adhoc_{int(time.time() * 1000)}")
    mid = body.get("merchant_id")
    cust_id = body.get("customer_id")
    msg = body.get("message") or ""

    with _lock:
        st = conversations.get(conv_id)
        if st is None:
            merchant = _merchant(mid) or {}
            category = _get("category", merchant.get("category_slug")) or {}
            customer = _get("customer", cust_id) if cust_id else None
            st = ConversationState(conversation_id=conv_id, merchant_id=mid, customer_id=cust_id,
                                   send_as="merchant_on_behalf" if customer else "vera",
                                   category=category, merchant=merchant, customer=customer)
            # Unknown thread: attach the most relevant open topic for this recipient so replies stay on-mission.
            prev = [c for c in conversations.values() if c.merchant_id == mid and c.customer_id == cust_id and c.trigger]
            if prev:
                st.trigger, st.kind, st.trigger_id = prev[-1].trigger, prev[-1].kind, prev[-1].trigger_id
            else:
                cands = [rec["payload"] for (sc, _), rec in contexts.items() if sc == "trigger"
                         and rec["payload"].get("merchant_id") == mid
                         and (rec["payload"].get("customer_id") or None) == (cust_id or None)]
                if cands:
                    cands.sort(key=lambda t: -(t.get("urgency") or 0))
                    st.trigger, st.kind, st.trigger_id = cands[0], cands[0].get("kind"), cands[0].get("id")
            conversations[conv_id] = st
        if st.merchant_id:
            unanswered[_recipient(st.merchant_id, st.customer_id)] = 0

    def run():
        return respond(st, msg)

    fut = _pool.submit(run)
    try:
        out = fut.result(timeout=25)
    except Exception:
        out = {"action": "wait", "wait_seconds": 600, "rationale": "Internal timeout; backing off safely."}

    if out.get("action") == "end" and st.merchant_id and re.search(r"stop|not interested|opt|hostil",
                                                                       out.get("rationale", ""), re.I):
        with _lock:
            merchant_optout.add(st.merchant_id)
    _dirty.set()
    if out.get("action") == "send" and not (out.get("body") or "").strip():
        out = {"action": "wait", "wait_seconds": 600, "rationale": "Nothing useful to add right now."}
    return out


@app.get("/v1/debug/llm")
async def debug_llm():
    return {"llm": llm.stats(), "precomputed": len(precomputed), "inflight": len(inflight)}


@app.on_event("startup")
async def _startup():
    _load_state()
    threading.Thread(target=_saver_loop, daemon=True).start()
    threading.Thread(target=_keepalive_loop, daemon=True).start()
    _bg.submit(llm.warmup)


@app.post("/v1/teardown")
async def teardown():
    with _lock:
        contexts.clear()
        conversations.clear()
        sent_suppression.clear()
        merchant_optout.clear()
        unanswered.clear()
        sent_bodies_by_recipient.clear()
        precomputed.clear()
        inflight.clear()
        baseline.clear()
    reset_memory()
    try:
        os.remove(STATE_FILE)
    except OSError:
        pass
    return {"ok": True, "wiped_at": _now_iso()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
