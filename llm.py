"""
LLM layer for Vera — OpenRouter (free models) first, Gemini second, deterministic draft always last.

Why this shape
--------------
* The LLM is the primary *writer*: it gets all four contexts plus a fact-checked reference draft and composes
  the message. The deterministic composer stays the source of truth for facts and judgment.
* Every LLM output is validated before use: every number must exist in the contexts/draft, no taboo words,
  the salutation and the CTA keyword must survive, length must stay sane. Fail -> the draft is sent.
* Free tiers are small (OpenRouter :free = 20 req/min, 50 req/day without credits), so the client has a
  per-minute limiter, a daily budget, an input-hash cache, and falls through providers on 429/5xx/timeouts.

Env vars
--------
  OPENROUTER_API_KEY     enables OpenRouter (recommended)
  OPENROUTER_MODELS      comma list; default = auto-picked best free models from the live catalogue
  OPENROUTER_DAILY_LIMIT default: read from /api/v1/key (falls back to 50)
  GEMINI_API_KEY         enables Gemini as second provider
  GEMINI_MODEL           default gemini-flash-latest
  LLM_TIMEOUT            seconds per provider attempt (default 14)
  LLM_COMPOSE            "0" disables LLM composition of proactive messages
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Any, Optional

OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-latest").strip()
TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "14"))
COMPOSE = os.environ.get("LLM_COMPOSE", "1") != "0"
POLISH = COMPOSE  # backwards-compatible name

# Preference order for free models (substring match against the live catalogue). Non-reasoning instruct
# models first (fast), then strong reasoning models with reasoning effort forced low.
PREFERRED_FREE = ["google/gemma-4-31b-it", "z-ai/glm-5", "meta/muse-ember", "nvidia/nemotron-3-ultra",
                  "google/gemma-4-26b", "deepseek", "qwen", "llama-3.3-70b", "mistral"]
STATIC_FALLBACK_MODELS = ["google/gemma-4-31b-it:free", "z-ai/glm-5.3:free", "nvidia/nemotron-3-ultra-550b-a55b:free"]

_lock = threading.Lock()
_cache: dict[str, Optional[str]] = {}
_stats = {"calls": 0, "ok": 0, "rejected": 0, "errors": 0, "rate_limited": 0, "budget_skips": 0,
          "by_provider": {}}
_models: list[str] = []
_working = {"openrouter_model": None, "gemini_thinking": "unset"}


MOCK_DELAY = float(os.environ.get("LLM_MOCK_DELAY", "0") or 0)   # test-only: fake provider that echoes the draft


def enabled() -> bool:
    return bool(OPENROUTER_KEY or GEMINI_KEY or MOCK_DELAY)


def provider_names() -> list[str]:
    out = []
    if OPENROUTER_KEY:
        out.append("openrouter")
    if GEMINI_KEY:
        out.append("gemini")
    return out


# --------------------------------------------------------------------------------------
# Rate limiting + daily budget
# --------------------------------------------------------------------------------------

class Limiter:
    def __init__(self, per_minute: int, per_day: int):
        self.per_minute, self.per_day = per_minute, per_day
        self.window: deque = deque()
        self.day = time.strftime("%Y-%m-%d", time.gmtime())
        self.used_today = 0
        self.blocked_until = 0.0
        self.lock = threading.Lock()

    def try_acquire(self, max_wait: float = 0.0) -> bool:
        """Take a slot; if only the per-minute window is full, wait up to max_wait seconds for one."""
        end = time.time() + max_wait
        while True:
            r = self._try()
            if r is not None:
                return r
            if time.time() + 1 > end:
                return False
            time.sleep(1)

    def _try(self):
        """True = acquired, False = hard no (daily cap / blocked), None = per-minute window full."""
        with self.lock:
            now = time.time()
            today = time.strftime("%Y-%m-%d", time.gmtime())
            if today != self.day:
                self.day, self.used_today = today, 0
            if self.used_today >= self.per_day:
                return False
            if now < self.blocked_until:
                return None
            while self.window and now - self.window[0] > 60:
                self.window.popleft()
            if len(self.window) >= self.per_minute:
                return None
            self.window.append(now)
            self.used_today += 1
            return True

    def block(self, seconds: float) -> None:
        with self.lock:
            self.blocked_until = max(self.blocked_until, time.time() + seconds)

    def state(self) -> dict:
        return {"used_today": self.used_today, "per_day": self.per_day, "per_minute": self.per_minute,
                "blocked_for_s": max(0, round(self.blocked_until - time.time()))}


def _openrouter_daily_limit() -> int:
    env = os.environ.get("OPENROUTER_DAILY_LIMIT")
    if env:
        return int(env)
    if not OPENROUTER_KEY:
        return 0
    try:
        req = urllib.request.Request("https://openrouter.ai/api/v1/key",
                                     headers={"Authorization": f"Bearer {OPENROUTER_KEY}"})
        with urllib.request.urlopen(req, timeout=6) as r:
            d = json.loads(r.read()).get("data") or {}
        fm = d.get("free_model_daily_requests") or {}
        if fm.get("remaining") is not None:
            return max(0, int(fm["remaining"]) - 2)   # keep a tiny safety margin
        if fm.get("limit"):
            return int(fm["limit"]) - 2
    except Exception:
        pass
    return 48


OR_LIMIT = Limiter(per_minute=18, per_day=_openrouter_daily_limit()) if OPENROUTER_KEY else None
GEM_LIMIT = Limiter(per_minute=9, per_day=int(os.environ.get("GEMINI_DAILY_LIMIT", "240"))) if GEMINI_KEY else None


def stats() -> dict:
    return dict(_stats, enabled=enabled(), providers=provider_names(), models=_models[:4],
                openrouter=OR_LIMIT.state() if OR_LIMIT else None, gemini=GEM_LIMIT.state() if GEM_LIMIT else None)


def describe_model() -> str:
    parts = []
    if OPENROUTER_KEY:
        parts.append(f"OpenRouter[{(_models or STATIC_FALLBACK_MODELS)[0]} +fallbacks]")
    if GEMINI_KEY:
        parts.append(f"Gemini[{GEMINI_MODEL}]")
    return " -> ".join(parts) if parts else "none"


# --------------------------------------------------------------------------------------
# Model discovery
# --------------------------------------------------------------------------------------

def _discover_models() -> list[str]:
    env = os.environ.get("OPENROUTER_MODELS", "").strip()
    if env:
        return [m.strip() for m in env.split(",") if m.strip()]
    try:
        with urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=8) as r:
            data = json.loads(r.read()).get("data") or []
        free = [m for m in data if str(m.get("id", "")).endswith(":free")
                and "text" in str((m.get("architecture") or {}).get("output_modalities", ["text"]))
                and (m.get("context_length") or 0) >= 32000]
        ids = [m["id"] for m in free if not m["id"].startswith("~")]
        ranked = []
        for pref in PREFERRED_FREE:
            for i in ids:
                if pref in i and i not in ranked:
                    ranked.append(i)
        ranked += [i for i in ids if i not in ranked and not re.search(r"(1\.7b|nano|toolcall|-vl)", i)]
        return ranked[:6] or STATIC_FALLBACK_MODELS
    except Exception:
        return STATIC_FALLBACK_MODELS


def warmup() -> None:
    global _models
    if OPENROUTER_KEY and not _models:
        _models = _discover_models()


# --------------------------------------------------------------------------------------
# Providers
# --------------------------------------------------------------------------------------

def _extract_json(text: str) -> Optional[dict]:
    if not text:
        return None
    text = re.sub(r"<think>[\s\S]*?</think>", "", text)
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M)
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return None
    try:
        return json.loads(m.group())
    except Exception:
        try:
            return json.loads(re.sub(r",\s*}", "}", m.group()))
        except Exception:
            return None


def _http_json(url: str, body: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                                 headers=dict({"Content-Type": "application/json"}, **headers))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_openrouter(system: str, prompt: str, timeout: float) -> Optional[dict]:
    if not OPENROUTER_KEY or not OR_LIMIT:
        return None
    warmup()
    models = _models or STATIC_FALLBACK_MODELS
    if _working["openrouter_model"] in models:
        models = [_working["openrouter_model"]] + [m for m in models if m != _working["openrouter_model"]]
    deadline = time.time() + timeout
    for i in range(0, min(len(models), 6), 3):   # OpenRouter routes within a 3-model `models` list itself
        group = models[i:i + 3]
        left = deadline - time.time()
        if left < 2:
            break
        if not OR_LIMIT.try_acquire(max_wait=max(0.0, deadline - time.time() - 6)):
            _stats["budget_skips"] += 1
            return None
        body = {"model": group[0], "models": group,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "temperature": 0, "top_p": 1, "seed": 7, "max_tokens": 900,
                "reasoning": {"effort": "low", "exclude": True},
                "response_format": {"type": "json_object"}}
        try:
            data = _http_json("https://openrouter.ai/api/v1/chat/completions", body,
                              {"Authorization": f"Bearer {OPENROUTER_KEY}",
                               "HTTP-Referer": "https://github.com/Rahulrajora14/vera_bot",
                               "X-Title": "Vera magicpin bot"}, left)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                _stats["rate_limited"] += 1
                OR_LIMIT.block(30)
                return None
            if e.code == 400 and "response_format" in body:   # some free models reject json mode
                continue
            _stats["errors"] += 1
            continue
        except Exception:
            _stats["errors"] += 1
            continue
        if data.get("error"):
            _stats["errors"] += 1
            code = (data.get("error") or {}).get("code")
            if code == 429:
                OR_LIMIT.block(30)
                return None
            continue
        msg = ((data.get("choices") or [{}])[0].get("message") or {})
        obj = _extract_json(msg.get("content") or "")
        if obj:
            _working["openrouter_model"] = data.get("model") or group[0]
            _stats["by_provider"][data.get("model", "openrouter")] = _stats["by_provider"].get(data.get("model", "openrouter"), 0) + 1
            return obj
    return None


def _call_gemini(system: str, prompt: str, timeout: float) -> Optional[dict]:
    if not GEMINI_KEY or not GEM_LIMIT:
        return None
    gen = {"temperature": 0, "topP": 1, "maxOutputTokens": 1024, "responseMimeType": "application/json"}
    base = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    models = [GEMINI_MODEL] + [m for m in ("gemini-flash-latest", "gemini-flash-lite-latest", "gemini-2.5-flash")
                               if m != GEMINI_MODEL]
    thinking = [{"thinkingLevel": "low"}, {"thinkingBudget": 0}, None]
    if _working["gemini_thinking"] != "unset":
        thinking = [_working["gemini_thinking"]] + [t for t in thinking if t != _working["gemini_thinking"]]
    deadline = time.time() + timeout
    for model in models:
        for think in thinking:
            left = deadline - time.time()
            if left < 2:
                return None
            if not GEM_LIMIT.try_acquire(max_wait=max(0.0, deadline - time.time() - 6)):
                _stats["budget_skips"] += 1
                return None
            cfg = dict(gen, thinkingConfig=think) if think else dict(gen)
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            try:
                data = _http_json(url, dict(base, generationConfig=cfg), {"x-goog-api-key": GEMINI_KEY}, left)
            except urllib.error.HTTPError as e:
                if e.code == 400:
                    continue
                if e.code == 429:
                    _stats["rate_limited"] += 1
                    GEM_LIMIT.block(30)
                    return None
                _stats["errors"] += 1
                break   # 404/5xx -> next model
            except Exception:
                _stats["errors"] += 1
                return None
            _working["gemini_thinking"] = think
            text = "".join(p.get("text", "") for p in
                           (data.get("candidates") or [{}])[0].get("content", {}).get("parts", []))
            obj = _extract_json(text)
            if obj:
                _stats["by_provider"][model] = _stats["by_provider"].get(model, 0) + 1
            return obj
    return None


def generate_json(system: str, prompt: str, timeout: float = TIMEOUT) -> Optional[dict]:
    """Try providers in order. Cached by input hash so identical inputs never cost a second call."""
    if not enabled():
        return None
    key = hashlib.sha256((system + "\n" + prompt).encode()).hexdigest()
    with _lock:
        if key in _cache and _cache[key] is not None:
            return json.loads(_cache[key])
    _stats["calls"] += 1
    if MOCK_DELAY and not (OPENROUTER_KEY or GEMINI_KEY):
        time.sleep(MOCK_DELAY)
        m = re.search(r"(?:REFERENCE DRAFT \(fact-checked\):|SAFE FALLBACK \(facts you may use\):)\s*([\s\S]*?)(?:\n\n(?:Write|$)|$)", prompt)
        return {"body": (m.group(1).strip() if m else ""), "rationale": "mock"}
    obj = None
    start = time.time()
    for fn in (_call_openrouter, _call_gemini):
        left = timeout - (time.time() - start)
        if left < 3:
            break
        obj = fn(system, prompt, left)
        if obj:
            break
    if obj:
        with _lock:
            _cache[key] = json.dumps(obj)
    return obj


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
GENERIC_TABOO = ["guaranteed", "100% safe", "miracle", "best in city", "i hope you are doing well",
                 "i hope this message finds you", "hope you're doing well", "i am reaching out"]


def _nums(text: str) -> set[str]:
    out = set()
    for n in _NUM.findall(text or ""):
        n = n.replace(",", "").rstrip(".")
        if n:
            out.add(n.lstrip("0") or "0")
    return out


def allowed_numbers(*sources: Any) -> set[str]:
    blob = " ".join(json.dumps(s, ensure_ascii=False, default=str) if not isinstance(s, str) else s
                    for s in sources if s is not None)
    nums = _nums(blob)
    extra = set()
    for n in list(nums):
        try:
            f = float(n)
        except ValueError:
            continue
        if f < 1:
            p = f * 100
            extra.update({f"{p:g}", str(round(p)), f"{p:.1f}".rstrip("0").rstrip(".")})
        if f >= 1 and float(f).is_integer() and f < 3000:  # day/month arithmetic the draft may not spell out
            extra.add(str(int(f)))
    small = {str(i) for i in range(0, 13)}
    return nums | extra | small | {"24", "48", "30", "60", "90", "2026"}


def fact_retention(candidate: str, draft: str) -> float:
    """Share of the draft's numbers + quoted phrases that survive in the candidate."""
    facts = {n for n in _nums(draft) if len(n) > 1 or n not in "0123456789"}
    quotes = set(re.findall(r'"([^"]{6,80})"', draft))
    if not facts and not quotes:
        return 1.0
    c_nums, c_low = _nums(candidate), candidate.lower()
    kept = sum(1 for n in facts if n in c_nums) + sum(1 for q in quotes if q.lower()[:25] in c_low)
    return kept / (len(facts) + len(quotes))


def validate(candidate: str, draft: str, sources: list, *, taboo: list[str], must_have: list[str],
             forbid: list[str] = (), min_ratio: float = 0.45, max_ratio: float = 1.6,
             max_len: int = 900, min_retention: float = 0.0) -> tuple[bool, str]:
    if not candidate or not isinstance(candidate, str) or not candidate.strip():
        return False, "empty"
    c = candidate.strip()
    if len(c) < len(draft) * min_ratio or len(c) > max(min(len(draft) * max_ratio, max_len), 300):
        return False, f"length {len(c)} vs draft {len(draft)}"
    bad = _nums(c) - allowed_numbers(draft, *sources)
    if bad:
        return False, f"unsupported numbers {sorted(bad)}"
    low = c.lower()
    for t in list(taboo) + GENERIC_TABOO:
        t = str(t).lower().split(" (")[0].strip()
        if t and t in low and t not in draft.lower():
            return False, f"taboo '{t}'"
    for m in must_have:
        if m and m.lower() not in low:
            return False, f"missing '{m}'"
    for f in forbid:
        if f in low:
            return False, f"forbidden '{f}'"
    if "http" in low and "http" not in draft.lower():
        return False, "new url"
    if re.search(r"\{\{|\}\}|\[name\]|<[a-z]+>", c):
        return False, "template residue"
    if min_retention and fact_retention(c, draft) < min_retention:
        return False, f"dropped facts (retention {fact_retention(c, draft):.2f})"
    return True, "ok"


# --------------------------------------------------------------------------------------
# Composition (proactive messages)
# --------------------------------------------------------------------------------------

COMPOSE_SYSTEM = """You are Vera (female; in Hindi always use feminine first person: "kar deti hoon", "bhejti hoon"),
magicpin's AI assistant that grows Indian local merchants (dentists, salons, restaurants,
gyms, pharmacies) over WhatsApp. When send_as = "merchant_on_behalf" you write AS the merchant to their own customer.

You will get the four contexts (category, merchant, trigger, optional customer) and a REFERENCE DRAFT that was
built deterministically from the same data and is already fact-checked. Write the best possible WhatsApp message.

A judge scores you 0-10 on each of:
1. Specificity - anchor on concrete, verifiable facts from the contexts (numbers, dates, sources, prices, names).
2. Category fit - dentists/pharmacies: clinical-peer, precise, no hype; salons: warm, practical; restaurants: lively
   but operator-to-operator; gyms: motivating coach tone, no body-shaming. Use service+price offers ("Haircut @ ₹99"),
   never generic "% off" if a service+price exists.
3. Merchant fit - personalise to THIS merchant's numbers, offers, reviews, history, locality and language.
4. Trigger relevance - the first sentence must make "why now" obvious (the trigger).
5. Engagement compulsion - use 1-2 levers: loss aversion, social proof, curiosity, reciprocity ("I've drafted X"),
   effort externalisation ("just reply YES"), asking the merchant. One single, easy CTA as the LAST sentence.

HARD RULES (violations make the message unusable):
- Use ONLY facts present in the contexts or the reference draft. Never invent numbers, prices, competitor names,
  studies, dates, slots, links or promises. Arithmetic shown in the draft is fine. If unsure, leave it out.
- Keep EVERY number, date, price, source citation, review quote, offer and slot from the reference draft — these
  are what the judge rewards. Keep the draft's judgment/advice (it encodes domain reasoning). Improve flow,
  naturalness, the why-now hook and the pull of the CTA; do NOT shorten by dropping facts.
- Keep the same CTA keyword as the draft (e.g. "Reply YES", "Reply 1 ya 2", "Reply CONFIRM") and exactly one CTA.
- Language: if the draft is Hinglish (Roman-script Hindi-English mix), write natural Hinglish like an Indian
  operator texting (not translated-sounding); if English, write English. Customers with language_pref "hi" get
  Hindi-leaning Hinglish, "en" gets English.
- No preamble ("Hope you are well"), no self-introduction, no ALL CAPS, no hashtags, max 2 emojis, no markdown
  headers. Bullets are allowed only if the draft uses them.
- Length: WhatsApp-short — roughly the draft's length (0.8x-1.25x).
- Category taboo words listed in voice.vocab_taboo must not appear.

Return ONLY JSON: {"body": "<message>", "rationale": "<one line: why this message, which levers>"}"""


def _trim_category(cat: dict, trigger: dict) -> dict:
    cat = cat or {}
    p = (trigger or {}).get("payload") or {}
    ids = {p.get("top_item_id"), p.get("digest_item_id"), p.get("alert_id")}
    digest = cat.get("digest") or []
    rel = [d for d in digest if d.get("id") in ids] or digest[:3]
    return {"slug": cat.get("slug"), "voice": cat.get("voice"),
            "offer_catalog": [o.get("title") for o in (cat.get("offer_catalog") or [])][:8],
            "peer_stats": cat.get("peer_stats"), "relevant_digest": rel,
            "seasonal_beats": cat.get("seasonal_beats"), "trend_signals": cat.get("trend_signals")}


def _trim_merchant(m: dict) -> dict:
    m = m or {}
    out = {k: m.get(k) for k in ("merchant_id", "identity", "subscription", "performance", "offers",
                                 "customer_aggregate", "signals", "review_themes")}
    out["conversation_history"] = (m.get("conversation_history") or [])[-4:]
    return out


def compose(draft: dict, category: dict, merchant: dict, trigger: dict, customer: Optional[dict],
            timeout: float = TIMEOUT) -> Optional[dict]:
    """LLM-first composition. Returns {"body", "rationale"} or None (caller keeps the draft)."""
    if not (enabled() and COMPOSE):
        return None
    body = draft["body"]
    payload = {
        "send_as": draft.get("send_as"),
        "category": _trim_category(category, trigger),
        "merchant": _trim_merchant(merchant),
        "trigger": {k: (trigger or {}).get(k) for k in ("kind", "source", "urgency", "payload", "expires_at")},
        "customer": customer,
    }
    prompt = (f"CONTEXTS:\n{json.dumps(payload, ensure_ascii=False, default=str)[:12000]}\n\n"
              f"REFERENCE DRAFT (fact-checked):\n{body}\n\n"
              "Write the improved message now. JSON only.")
    out = generate_json(COMPOSE_SYSTEM, prompt, timeout)
    cand = (out or {}).get("body") if isinstance(out, dict) else None
    if not cand:
        return None
    voice = (category or {}).get("voice") or {}
    ok, why = validate(cand, body, [payload], taboo=voice.get("vocab_taboo") or [], must_have=_must_have(body),
                       min_ratio=0.75, max_ratio=1.35, min_retention=0.88)
    if not ok:
        _stats["rejected"] += 1
        return None
    _stats["ok"] += 1
    cand = cand.strip()
    if draft.get("send_as") != "merchant_on_behalf":
        cand = vera_voice(cand)
    return {"body": cand, "rationale": str((out or {}).get("rationale") or "")[:300]}


_FEM = [(r"\bkar raha hoon\b", "kar rahi hoon"), (r"\bkar deta hoon\b", "kar deti hoon"), (r"\bdeta hoon\b", "deti hoon"),
        (r"\bbol raha hoon\b", "bol rahi hoon"), (r"\bbhej deta hoon\b", "bhej deti hoon"), (r"\bbana deta hoon\b", "bana deti hoon"),
        (r"\bkarunga\b", "karungi"), (r"\bdunga\b", "dungi"), (r"\bbhejunga\b", "bhejungi"), (r"\bbataunga\b", "bataungi"),
        (r"\bsakta hoon\b", "sakti hoon"), (r"\braha hoon\b", "rahi hoon"), (r"\bkar dunga\b", "kar dungi")]


def vera_voice(text: str) -> str:
    """Vera speaks in the feminine first person in Hindi; LLMs sometimes slip into the masculine form."""
    for pat, rep in _FEM:
        text = re.sub(pat, rep, text, flags=re.I)
    return text


def _must_have(body: str) -> list[str]:
    must = []
    low = body.lower()
    if "reply yes" in low:
        must.append("YES")
    if "confirm" in low and "reply confirm" in low:
        must.append("CONFIRM")
    if "reply 1" in low:
        must.append("1")
    first = re.split(r"[,—]", body)[0].split()
    if first:
        name = first[-1].strip("👋 ")
        if len(name) > 2 and name.lower() not in ("hi", "namaste", "vanakkam"):
            must.append(name)
    return must


def polish(draft: dict, category: dict, merchant: dict, trigger: dict, customer: Optional[dict]) -> Optional[str]:
    """Backwards-compatible wrapper."""
    out = compose(draft, category, merchant, trigger, customer)
    return out["body"] if out else None


# --------------------------------------------------------------------------------------
# Replies (multi-turn)
# --------------------------------------------------------------------------------------

REPLY_SYSTEM = """You are Vera, magicpin's merchant-growth assistant on WhatsApp, mid-conversation with a merchant
(or, if send_as is merchant_on_behalf, replying AS the merchant to their customer).

Write the next reply.
- Answer the latest message directly in 1-4 short sentences, then end with exactly ONE clear next step.
- Use ONLY facts present in CONTEXT, CONVERSATION or the SAFE FALLBACK. Never invent numbers, prices, names, studies,
  links or promises. If the answer isn't there, say you'll check, and still offer the next step.
- Mirror the language of the latest message (Hinglish in Roman script if they wrote Hinglish, else English).
- No re-introduction, no preamble, no hype, never ask qualifying questions after the merchant has agreed.
- Anything outside marketing / Google profile / customer messaging (GST, loans, legal): politely decline in one line and
  steer back to the pending item.
- Never repeat any message from ALREADY_SENT.
Return ONLY JSON: {"body": "<reply>"}"""


ACTION_NOTE = ("The merchant has just AGREED. You are now in ACTION mode: deliver the artefact from the SAFE FALLBACK "
               "(you may make its copy sharper and more specific to this merchant, but keep every element and fact), then "
               "end with the single next step from the fallback. Ask NO questions.")


def reply(context: dict, history: list[dict], latest: str, fallback: str, *, forbid: list[str] = (),
          timeout: float = 12, instruction: str = "", min_ratio: float = 0.25) -> Optional[str]:
    if not enabled():
        return None
    prompt = ((f"MODE: {instruction}\n\n" if instruction else "") +f"CONTEXT:\n{json.dumps(context, ensure_ascii=False, default=str)[:7000]}\n\n"
              f"ALREADY_SENT:\n{json.dumps([h['text'] for h in history if h.get('role') == 'bot'][-4:], ensure_ascii=False)}\n\n"
              "CONVERSATION (oldest first):\n"
              + "\n".join(f"{h['role'].upper()}: {h['text']}" for h in history[-8:])
              + f"\n\nLATEST MESSAGE: {latest}\n\nSAFE FALLBACK (facts you may use): {fallback}\nWrite the reply.")
    out = generate_json(REPLY_SYSTEM, prompt, timeout)
    cand = (out or {}).get("body") if isinstance(out, dict) else None
    if not cand:
        return None
    sent = {h["text"] for h in history if h.get("role") == "bot"}
    ok, why = validate(cand, fallback, [context, history, latest], taboo=[], must_have=[], forbid=list(forbid),
                       min_ratio=min_ratio, max_ratio=2.5, max_len=1100)
    if ok and cand.strip() not in sent:
        _stats["ok"] += 1
        return vera_voice(cand.strip()) if context.get("send_as") != "merchant_on_behalf" else cand.strip()
    _stats["rejected"] += 1
    return None
