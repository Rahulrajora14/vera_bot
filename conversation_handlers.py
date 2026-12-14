"""
Multi-turn reply engine for Vera.

respond(state, merchant_message) -> {"action": "send"|"wait"|"end", ...}

Routing order (first match wins):
  1. empty message                      -> wait
  2. opt-out / "stop messaging"         -> end (immediately, no further sends)
  3. WhatsApp-Business auto-reply       -> 1 owner-directed nudge, then end
  4. explicit commitment ("let's do it")-> ACTION mode: deliver the artefact now, no re-qualifying
  5. abuse without opt-out              -> one apology + offer to stop; repeat abuse -> end
  6. "later / busy"                     -> wait
  7. polite decline                     -> graceful close, conversation ended
  8. off-topic ask (GST, loans, ...)    -> polite boundary + steer back to the pending item
  9. on-topic question                  -> answer from context (Gemini, validated) + one next step
 10. anything else                      -> acknowledge + advance one step
Language is re-detected on every turn and mirrored.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import llm
from composer import Ctx, _g, humanize, nice_date, num, pct, pct1

# --------------------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------------------


@dataclass
class ConversationState:
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    trigger_id: Optional[str] = None
    kind: Optional[str] = None
    send_as: str = "vera"
    category: dict = field(default_factory=dict)
    merchant: dict = field(default_factory=dict)
    trigger: dict = field(default_factory=dict)
    customer: Optional[dict] = None
    history: list = field(default_factory=list)        # [{"role": "bot"|"merchant", "text": ...}]
    sent_bodies: set = field(default_factory=set)
    auto_replies: int = 0
    hostile: int = 0
    mode: str = "pitch"                                  # pitch -> action -> closed
    ended: bool = False
    last_merchant_msgs: list = field(default_factory=list)


# --------------------------------------------------------------------------------------
# Classifiers
# --------------------------------------------------------------------------------------

def _any(pats, text):
    return any(re.search(p, text) for p in pats)


AUTO = [
    r"thank(s| you)\s+for\s+(contacting|reaching|your (message|query|interest)|messaging|getting in touch)",
    r"\b(we|team|someone)\s*(will|shall|'ll)\s+(get back|respond|revert|reply|contact you)",
    r"will (get back|respond|revert|reply) to you (shortly|soon|asap|at the earliest)",
    r"our (team|executive|representative)s? will",
    r"automated (assistant|message|reply|response)", r"auto[- ]?reply", r"this is an automated",
    r"currently (unavailable|away|closed|out of (the )?office)", r"outside (our )?(business|working) hours",
    r"we have received your (message|query|request)", r"for (urgent|immediate) (queries|assistance|help)",
    r"aapki jaankari ke liye", r"hamari team tak", r"main ek automated", r"jald hi (aapse )?sampark",
    r"(business|office|working) hours (are|:)",
]
OPTOUT = [
    r"\bunsubscribe\b", r"\bstop\b(?! by)", r"don'?t (message|text|contact|send|call|disturb)",
    r"do not (message|contact|text|send|disturb)", r"(stop|quit) (messaging|sending|texting|spamming)",
    r"remove (me|my number)", r"not interested", r"no interest", r"band karo", r"mat bhejo",
    r"message (mat|band)", r"leave me alone", r"never (message|contact)", r"\bblock(ing)?\b",
    r"pareshan mat", r"disturb mat",
]
HOSTILE = [
    r"useless", r"\bspam", r"idiot", r"stupid", r"nonsense", r"bakwas", r"fraud", r"\bscam", r"shut up",
    r"bloody", r"\bpagal", r"rubbish", r"waste of (my )?time", r"chor\b", r"bekaar", r"\bf+u+c*k", r"\bdamn",
    r"irritat", r"annoying", r"get lost",
]
ACCEPT = [
    r"^(yes|yeah|yep|yup|ya|ok|okay|okk*|sure|haan|haa|han|ji|ji haan|done|go|proceed|chalo|theek hai|thik hai|"
    r"kar do|karo|confirm|confirmed|1|2|go ahead|absolutely|definitely|please)\b",
    r"let'?s (do it|go|start|proceed)", r"lets do it", r"go ahead", r"please (do|send|proceed|go ahead|start|share)",
    r"\bsend (it|me|the|over)\b", r"sounds (good|great)", r"(i )?want to (join|start|go ahead)", r"judna hai",
    r"join karna", r"\bkar do\b", r"shuru karo", r"\bbook (it|kar|me)\b", r"\bdo it\b", r"what'?s next",
    r"whats next", r"next step", r"\bagreed\b", r"\bfine,? (go|do)", r"bhej do", r"draft kar",
]
LATER = [
    r"\blater\b", r"baad mein", r"abhi (nahi|busy)", r"\bbusy\b", r"call (me )?(later|tomorrow)",
    r"\bkal\b", r"in a meeting", r"\btomorrow\b", r"next week", r"after some time", r"thodi der",
    r"not right now", r"give me (some )?time",
]
DECLINE = [
    r"^(no|nah|nope|nahi|nahin|na)\b", r"not now", r"no thanks", r"not needed", r"zarurat nahi",
    r"don'?t need", r"\bnot required\b", r"we('re| are) (good|fine)", r"already have",
]
OFFTOPIC = [
    r"\bgst\b", r"income tax", r"\bitr\b", r"\btax (return|filing)", r"\bloan\b", r"\binsurance\b",
    r"\bvisa\b", r"\bpassport\b", r"electricity bill", r"\baadhaa?r\b", r"\bpan card\b", r"cricket score",
    r"\bcrypto", r"stock (tip|market)", r"\bjob\b", r"\blawyer\b", r"legal notice", r"\bcourt\b",
    r"\bbank account\b", r"\bfile my\b",
]
THANKS = [r"^(thanks|thank you|thx|ty|shukriya|dhanyavaad|dhanyawad|great|perfect|awesome|nice|super|👍|🙏)\b(?!.*for (contacting|reaching))"]
PREVIEW = [r"what (will|would) (the|it|you|this) ?(post|say|look|message|draft)?", r"show (me )?(the )?(draft|post|message|preview)",
           r"(draft|post|message) (kya|kaisa)", r"kya likh", r"preview", r"what exactly", r"sample", r"example"]
TIMEQ = r"(how long|how much time|kitne din|kitna time|kab tak|time lagega|when will|take long|kitni der)"
QUESTION_START = r"^(what|how|why|when|where|which|who|can|could|is|are|does|do|will|kya|kaise|kab|kitna|kitne|kaun|kahan|kyun)\b"
HINDI_TOKENS = {"hai", "hain", "nahi", "nahin", "haan", "karo", "kar", "kya", "aap", "mujhe", "chahiye", "theek",
                "thik", "kitna", "kaise", "abhi", "baad", "bhai", "ji", "mein", "ka", "ki", "ke", "ko", "se", "bhej",
                "do", "hoga", "tha", "kal", "accha", "acha", "batao", "bataiye", "karna", "karein", "matlab", "sahi"}


def detect_lang(msg: str, default_hinglish: bool) -> bool:
    """True -> reply in Hinglish, False -> English."""
    if re.search(r"[ऀ-ॿ]", msg):
        return True
    toks = re.findall(r"[a-z]+", msg.lower())
    if not toks:
        return default_hinglish
    hits = sum(1 for t in toks if t in HINDI_TOKENS and t not in ("do", "ka", "ko", "se"))
    if hits >= 1 and (hits >= 2 or len(toks) <= 4):
        return True
    if len(toks) >= 3:
        return False
    return default_hinglish


def classify(state: ConversationState, msg: str) -> str:
    t = msg.strip().lower()
    if not t:
        return "empty"
    # identical text repeated by the merchant side = canned auto-reply
    repeats = sum(1 for m in state.last_merchant_msgs if m.strip().lower() == t)
    if _any(OPTOUT, t):
        return "optout"
    if _any(AUTO, t) or (repeats >= 1 and len(t) > 25):
        return "auto_reply"
    if _any(THANKS, t) and len(t) < 40 and "?" not in t:
        return "thanks"
    if _any(PREVIEW, t) and not _any(OFFTOPIC, t):
        return "preview"
    if _any(ACCEPT, t) and not _any(DECLINE, t) and not _any(OFFTOPIC, t):
        return "accept"
    if _any(HOSTILE, t):
        return "hostile_offtopic" if _any(OFFTOPIC, t) else "hostile"
    if _any(LATER, t):
        return "later"
    if _any(DECLINE, t):
        return "decline"
    if _any(OFFTOPIC, t):
        return "offtopic"
    if "?" in t or re.search(QUESTION_START, t):
        return "question"
    return "statement"


# --------------------------------------------------------------------------------------
# Action-mode deliverables (what Vera actually hands over after a YES)
# --------------------------------------------------------------------------------------

def _offer(ctx: Ctx) -> Optional[str]:
    off, _ = ctx.best_offer()
    return off


def _google_post(ctx: Ctx, angle: str) -> str:
    off = _offer(ctx)
    loc = ctx.locality or ctx.city
    return f"\"{angle} at {ctx.mname}, {loc}." + (f" {off}." if off else "") + " WhatsApp or call to book.\""


def deliverable(ctx: Ctx) -> tuple[str, str]:
    """(artefact text, next-step line) for the conversation's trigger kind."""
    k = ctx.kind
    L = ctx.L
    p = ctx.p
    if ctx.c is not None:  # customer said yes to a booking / refill
        if k == "chronic_refill_due":
            return (L(f"Confirmed — order pack ho raha hai, saved address pe dispatch kar denge. Delivery se pehle ek confirmation message aayega.",
                      "Confirmed — your order is being packed and will be dispatched to your saved address. You'll get a message before delivery."),
                    L("Dose mein koi badlaav ho toh isi chat pe bata dijiye.", "If the dosage has changed, just tell us here."))
        slots = p.get("available_slots") or p.get("next_session_options") or []
        pick = 0
        last = (ctx.__dict__.get("_last_msg") or "").strip()
        if re.match(r"^\s*2\b", last) and len(slots) > 1:
            pick = 1
        slot = slots[pick].get("label") if slots else None
        return (L(f"Done — aapka slot{(' ' + slot) if slot else ''} book ho gaya hai. Ek din pehle reminder bhej denge.",
                  f"Done — you're booked{(' for ' + slot) if slot else ''}. We'll send a reminder the day before."),
                L("Time badalna ho toh bas yahin reply kar dijiye.", "Need to change the time? Just reply here."))
    if k in ("research_digest", "category_research_digest_release", "research_digest_release"):
        item = ctx.digest_item(p.get("top_item_id") or p.get("digest_item_id"), kinds=("research", "trend", "tech")) or {}
        who = {"dentists": "patients", "gyms": "members", "salons": "clients"}.get(ctx.slug, "customers")
        return (L(f"Done ✅ Summary: {item.get('title', '')} — {item.get('source', '')}. {item.get('summary', '')}\n\n"
                  f"{who.capitalize()} ke liye WhatsApp draft: \"Naya research ({item.get('source', '')}) bata raha hai ki sahi interval pe follow-up se results better rehte hain. Aapke liye kya sahi hai, yeh hum next visit pe check kar lenge — slot ke liye reply karein. — {ctx.mname}\"",
                  f"Done ✅ Summary: {item.get('title', '')} — {item.get('source', '')}. {item.get('summary', '')}\n\n"
                  f"WhatsApp draft for your {who}: \"New research ({item.get('source', '')}) shows the right follow-up interval makes a real difference. We'll check what's right for you at your next visit — reply to grab a slot. — {ctx.mname}\""),
                L("Next: reply GO aur main ise kal subah 10 baje Google post bhi bana ke schedule kar dungi.",
                  "Next: reply GO and I'll also schedule it as a Google post for 10am tomorrow."))
    if k in ("regulation_change", "compliance_alert"):
        item = ctx.digest_item(p.get("top_item_id"), kinds=("compliance",)) or {}
        return (L(f"Done ✅ Audit checklist ({item.get('title', '')}):\n1. X-ray unit ka film type / sensor note karein\n2. Exposure settings current limit se match karein\n3. Non-compliant film ho toh replacement order karein\n4. SOP mein compliant setup document karein\n5. Staff ko 5-min briefing",
                  f"Done ✅ Audit checklist ({item.get('title', '')}):\n1. Note your X-ray film type / sensor\n2. Match exposure settings to the new limit\n3. Order replacements for any non-compliant film\n4. Document the compliant setup in your SOP\n5. 5-min staff briefing"),
                L("Next: reply GO aur main SOP ki exact line draft karke bhej dungi.", "Next: reply GO and I'll send the exact SOP wording."))
    if k == "cde_opportunity":
        return (L("Done ✅ Session aapke calendar reminder mein add kar diya — ek din pehle yaad dila dungi. Registration details aapke registered WhatsApp pe aa jayengi.",
                  "Done ✅ Added to your reminders — I'll nudge you the day before. Registration details will come to your registered WhatsApp."),
                L("Next: session ke baad 3 key takeaways ka summary chahiye toh reply GO.", "Next: reply GO if you want a 3-point summary after the session."))
    if k == "supply_alert":
        return (L("Done ✅ Affected-customer WhatsApp draft: \"Namaste, aapki atorvastatin ka ek batch manufacturer ne voluntary recall kiya hai (safety risk nahi, sirf potency issue). Kripya pack le aayein — free replacement turant milega.\"\nReplacement steps: 1) batch check 2) distributor return 3) customer ko naya pack.",
                  "Done ✅ Affected-customer WhatsApp draft: \"A batch of your atorvastatin has been voluntarily recalled by the manufacturer (potency issue, not a safety risk). Please bring the pack in for a free replacement.\"\nReplacement steps: 1) batch check 2) distributor return 3) hand over new pack."),
                L("Next: reply GO aur main dispensing records se filtered list bana ke bhej dungi.", "Next: reply GO and I'll send the filtered list from dispensing records."))
    if k == "active_planning_intent":
        return (L("Done ✅ WhatsApp pitch draft: \"Namaste! " + ctx.mname + " ab offices ke liye bulk orders le raha hai — fixed menu, time pe delivery, simple billing. Is hafte ek free tasting box bhejein?\"",
                  "Done ✅ WhatsApp pitch draft: \"Hi! " + ctx.mname + " now takes bulk orders for offices — fixed menu, on-time delivery, simple billing. Shall we send a free tasting box this week?\""),
                L("Next: reply GO aur iska GBP post bhi live kar deti hoon.", "Next: reply GO and I'll put the GBP post live too."))
    if k in ("renewal_due", "winback_eligible"):
        return (L("Done ✅ Renewal link aapke registered number pe bhej diya hai. Payment hote hi profile maintenance + posts turant resume ho jayenge.",
                  "Done ✅ Renewal link sent to your registered number. As soon as it's paid, profile upkeep + posts resume."),
                L("Next: renewal ke baad pehla Google post main same din live kar dungi.", "Next: once renewed, I'll put your first Google post live the same day."))
    if k == "gbp_unverified":
        return (L("Done ✅ Verification steps: 1) Google Business Profile app kholo 2) 'Get verified' pe tap 3) phone call ya postcard chuno 4) code aate hi mujhe bhej do — baaki main kar dungi.",
                  "Done ✅ Verification steps: 1) open the Google Business Profile app 2) tap 'Get verified' 3) pick phone call or postcard 4) send me the code when it arrives — I'll finish the rest."),
                L("Next: code aate hi yahin forward kar dijiye.", "Next: just forward the code here when it arrives."))
    if k in ("customer_lapsed_soft", "customer_lapsed_hard", "dormant_with_vera"):
        lapsed = _g(ctx.m, "customer_aggregate", "lapsed_90d_plus") or _g(ctx.m, "customer_aggregate", "lapsed_180d_plus")
        return (L(f"Done ✅ Draft: \"Namaste! {ctx.mname} mein aapki kami mehsoos hui. Is hafte aaiye" + (f" — {_offer(ctx)}" if _offer(ctx) else "") + ". Slot ke liye reply karein.\"",
                  f"Done ✅ Draft: \"Hi! We've missed you at {ctx.mname}. Drop by this week" + (f" — {_offer(ctx)}" if _offer(ctx) else "") + ". Reply to grab a slot.\""),
                L(f"Next: reply GO aur main ise {num(lapsed) + ' ' if lapsed else ''}lapsed customers ko aapke naam se bhej dungi.",
                  f"Next: reply GO and I'll send it to the {num(lapsed) + ' ' if lapsed else ''}lapsed customers in your name."))
    # default: a Google post built from the trigger angle
    angle = {
        "competitor_opened": "Trusted care, explained patiently" if ctx.slug == "dentists" else "The neighbourhood favourite",
        "festival_upcoming": f"{p.get('festival') or 'Festive'} specials",
        "ipl_match_today": "Match night = delivery night",
        "perf_dip": "Now open for bookings",
        "perf_spike": "Thank you for the love this week",
        "milestone_reached": "Thank you for the reviews",
        "review_theme_emerged": "We listened",
        "curious_ask_due": "This week's most-loved service",
        "category_seasonal": "Summer essentials in stock",
        "seasonal_perf_dip": "Summer attendance challenge",
    }.get(k, "Now taking bookings this week")
    ask = ""
    if k == "generic":
        hist = [h for h in (ctx.m.get("conversation_history") or []) if h.get("from") == "merchant" and h.get("body")]
        if hist:
            last = hist[-1]["body"]
            ask = L(f"Aapke last message (\"{last}\") ke hisaab se — ", f"Based on your last message (\"{last}\") — ")
            words = re.findall(r"[a-z]+", last.lower())
            focus = [w for w in words if w in {"whitening", "aligners", "cleaning", "haircut", "bridal", "keratin", "thali",
                                               "biryani", "delivery", "yoga", "pt", "membership", "refill", "offers"}]
            if focus:
                angle = " & ".join(f.capitalize() for f in focus[:2]) + " — book a consult"
    return (L(f"Done ✅ {ask}Google post draft: {_google_post(ctx, angle)}", f"Done ✅ {ask}Google post draft: {_google_post(ctx, angle)}"),
            L("Next: reply GO aur yeh aaj hi live ho jayega (Google pe dikhne mein 24-48 ghante lag sakte hain).",
              "Next: reply GO and it goes live today (Google can take 24-48 hours to show it)."))


# --------------------------------------------------------------------------------------
# Main entry
# --------------------------------------------------------------------------------------

# Merchant-level memory: an auto-responder repeats across conversation ids too.
_MERCHANT_AUTO: dict[str, int] = {}
_MERCHANT_MSGS: dict[str, list] = {}


def reset_memory() -> None:
    _MERCHANT_AUTO.clear()
    _MERCHANT_MSGS.clear()


QUALIFYING = ["do you", "would you", "can you tell", "what if", "how about"]


def _ctx(state: ConversationState, hinglish: Optional[bool]) -> Ctx:
    ctx = Ctx(state.category, state.merchant, state.trigger or {"kind": state.kind or "generic"}, state.customer)
    if hinglish is not None:
        ctx.__dict__["_force_lang"] = hinglish
    return ctx


def _send(state: ConversationState, body: str, cta: str, rationale: str) -> dict:
    # anti-repetition: never send the same body twice in one conversation
    if body in state.sent_bodies:
        alts = ["Seedha draft dikha deti hoon taaki aap khud dekh lein — reply YES.",
                "Main isse 10 minute mein ready kar sakti hoon. Reply YES to go ahead.",
                "Koi aur sawaal ho toh poochiye; warna YES bhejiye aur kaam shuru."]
        for a in alts:
            if a not in state.sent_bodies:
                body = a
                break
    state.sent_bodies.add(body)
    state.history.append({"role": "bot", "text": body})
    return {"action": "send", "body": body, "cta": cta, "rationale": rationale}


def _llm_context(state: ConversationState) -> dict:
    m = state.merchant or {}
    return {
        "send_as": state.send_as, "trigger_kind": state.kind, "trigger_payload": (state.trigger or {}).get("payload"),
        "merchant": {k: m.get(k) for k in ("identity", "subscription", "performance", "offers", "customer_aggregate",
                                           "signals", "review_themes")},
        "category": {k: (state.category or {}).get(k) for k in ("slug", "voice", "offer_catalog", "peer_stats", "digest")},
        "customer": state.customer,
    }


def respond(state: ConversationState, merchant_message: str) -> dict:
    msg = (merchant_message or "").strip()
    mkey = state.merchant_id or state.conversation_id
    prior = _MERCHANT_MSGS.setdefault(mkey, [])
    saved = state.last_merchant_msgs
    state.last_merchant_msgs = saved + [m for m in prior[-5:] if m not in saved]
    intent = classify(state, msg)
    state.last_merchant_msgs = saved
    state.last_merchant_msgs.append(msg)
    prior.append(msg)
    if intent not in ("auto_reply", "empty"):
        _MERCHANT_AUTO[mkey] = 0  # a human is on the line now
    state.history.append({"role": "merchant", "text": msg})

    base_hi = bool("hi" in [str(x).lower() for x in (_g(state.merchant, "identity", "languages", default=[]) or [])])
    if state.customer:
        base_hi = str(_g(state.customer, "identity", "language_pref", default="en")).lower().startswith("hi")
    hinglish = detect_lang(msg, base_hi)
    ctx = _ctx(state, hinglish)
    ctx.__dict__["_last_msg"] = msg
    L = ctx.L if not state.customer else ctx.CL
    name = ctx.cname if state.customer else ctx.sal

    if state.ended and intent != "accept":
        return {"action": "end", "rationale": "Conversation already closed; not re-engaging."}

    if intent == "empty":
        return {"action": "wait", "wait_seconds": 1800, "rationale": "Empty message; give the merchant time."}

    if intent == "optout":
        state.ended = True
        state.mode = "closed"
        return {"action": "end",
                "rationale": "Merchant asked to stop / not interested — respecting it immediately; suppressing further sends."}

    if intent == "auto_reply":
        state.auto_replies = max(state.auto_replies, _MERCHANT_AUTO.get(mkey, 0)) + 1
        _MERCHANT_AUTO[mkey] = state.auto_replies
        if state.auto_replies == 1 and not state.ended:
            body = L(f"Lagta hai yeh auto-reply hai 🙂 Jab owner/manager free hon, bas YES bhej dijiye — pending kaam 2 minute ka hai.",
                     f"Looks like an auto-reply 🙂 Whenever the owner or manager is free, just send YES — the pending item takes 2 minutes.")
            return _send(state, body, "binary_yes_stop",
                         "Detected WhatsApp-Business canned auto-reply; one owner-directed nudge, no further turns burned.")
        state.ended = True
        return {"action": "end",
                "rationale": f"Auto-reply detected {state.auto_replies}x — owner not reachable on this thread; exiting instead of burning turns."}

    if intent == "thanks":
        if state.mode in ("action", "done", "closed"):
            state.ended = True
            return {"action": "end", "rationale": "Work delivered and merchant thanked us — closing cleanly, no extra nudge."}
        intent = "statement"

    if intent == "preview":
        state.mode = "action"   # the artefact is now on the table; a YES next means "ship it"
        art, nxt = deliverable(ctx)
        art = re.sub(r"^Done ✅\s*", "", art).replace("Confirmed — ", "")
        body = L(f"Yeh raha preview 👇\n\n{art}\n\nReply YES aur main ise final karke live kar deti hoon.",
                 f"Here's the preview 👇\n\n{art}\n\nReply YES and I'll finalise and put it live.")
        for q in QUALIFYING:
            body = re.sub(q, "", body, flags=re.I)
        return _send(state, body, "binary_yes_stop", "Merchant asked what it will look like — showed the actual draft (effort externalised) + single YES.")

    if intent == "accept" and state.mode == "action":
        state.mode = "done"
        body = L(f"Live kar diya ✅ (Google pe dikhne mein 24-48 ghante lag sakte hain.) Main 7 din baad results — views aur calls — yahin share karungi, {name}.",
                 f"Done — it's live ✅ (Google can take 24-48 hours to show it.) I'll share the results — views and calls — here in 7 days, {name}.")
        return _send(state, body, "none", "Second confirmation: executed and reported back; promised a measured follow-up instead of a new pitch.")

    if intent == "accept" and state.mode == "done":
        state.ended = True
        return {"action": "end", "rationale": "Everything requested is done; nothing new to add — avoiding redundant messages."}

    if intent == "accept":
        state.ended = False
        state.mode = "action"
        art, nxt = deliverable(ctx)
        body = f"{art}\n\n{nxt}"
        for q in QUALIFYING:  # never slip back into qualifying questions after a commitment
            body = re.sub(q, "", body, flags=re.I)
        better = llm.reply(_llm_context(state), state.history, msg, body, forbid=QUALIFYING + ["?"],
                           instruction=llm.ACTION_NOTE, min_ratio=0.6)
        if better:
            body = better
        return _send(state, body, "binary_yes_stop",
                     "Merchant committed — switched to action mode: delivered the artefact now, single low-friction next step, no re-qualifying.")

    if intent in ("hostile", "hostile_offtopic"):
        state.hostile += 1
        if state.hostile >= 2:
            state.ended = True
            return {"action": "end", "rationale": "Repeated hostility — exiting politely and suppressing further outreach."}
        body = L(f"Sorry {name}, pareshani ke liye maafi. Main sirf aapke Google profile aur customer messages mein madad karti hoon"
                 + (" — GST/tax jaise kaam mere scope mein nahi hain" if intent == "hostile_offtopic" else "")
                 + ". Agar aap chahte hain ki main messages band kar doon, bas STOP likh dijiye; warna pending kaam ke liye YES.",
                 f"Sorry {name}, didn't mean to bother you. I only help with your Google profile and customer messages"
                 + (" — GST/tax work is outside my scope" if intent == "hostile_offtopic" else "")
                 + ". If you'd like me to stop, just reply STOP; otherwise reply YES for the pending item.")
        return _send(state, body, "binary_yes_stop", "Hostile reply: apologise once, offer a clean opt-out, stay on mission.")

    if intent == "later":
        return {"action": "wait", "wait_seconds": 14400 if "tomorrow" in msg.lower() or "kal" in msg.lower() else 3600,
                "rationale": "Merchant is busy / asked for later — backing off instead of pushing."}

    if intent == "decline":
        state.ended = True
        state.mode = "closed"
        body = L(f"Koi baat nahi {name}, samajh gayi. Jab bhi zarurat ho, bas 'Vera' likh dijiye. All the best! 🙂",
                 f"No problem {name}, understood. Whenever you need anything, just message 'Vera'. All the best! 🙂")
        return _send(state, body, "none", "Merchant declined — graceful one-line close, no further pitching.")

    if intent == "offtopic":
        pend_hi = f"{humanize(state.kind)} wala kaam" if state.kind else "aapki Google listing ka update"
        pend_en = f"the {humanize(state.kind)} item" if state.kind else "your Google listing update"
        topic = "GST/tax" if re.search(r"gst|tax|itr", msg.lower()) else L("yeh", "that")
        fallback = L(f"{name}, {topic} jaise kaam mere scope mein nahi hain — iske liye aapke CA/advisor best rahenge. "
                     f"Main {pend_hi} aage badha sakti hoon: reply YES aur draft aaj hi ready.",
                     f"{name}, {topic} work is outside what I can help with — your CA or advisor is the right person. "
                     f"I can move {pend_en} forward: reply YES and the draft is ready today.")
        body = llm.reply(_llm_context(state), state.history, msg, fallback) or fallback
        return _send(state, body, "binary_yes_stop", "Off-topic ask: polite boundary, steer back to the pending item.")

    if intent == "question":
        fallback = _answer_question(ctx, msg, L, name, next_step(state, L))
        body = llm.reply(_llm_context(state), state.history, msg, fallback) or fallback
        return _send(state, body, "binary_yes_stop", "Merchant question answered from context only, then one next step.")

    # statement / engaged reply
    data = _data_answer(ctx, msg.lower(), L, name)
    fallback = (data + " " if data else L(f"Samajh gayi {name}, isko dhyan mein rakh ke draft tayyar karti hoon. ",
                                          f"Got it {name}, I'll factor that into the draft. ")) + next_step(state, L)
    body = llm.reply(_llm_context(state), state.history, msg, fallback) or fallback
    return _send(state, body, "binary_yes_stop", "Engaged reply acknowledged; advanced one step with a single YES.")


NEXT_HI = ["Reply YES aur main shuru kar deti hoon.", "Bas 'haan' likh dijiye — draft aaj hi aapke paas.",
           "Ek word bhejiye — GO — aur kaam shuru.", "Theek lage toh YES bhej dijiye."]
NEXT_EN = ["Reply YES and I'll get started.", "Just say 'go' and you'll have the draft today.",
           "One word — GO — and it's in motion.", "If that works, send YES."]


def next_step(state: "ConversationState", L) -> str:
    """Single CTA, but phrased differently on each turn so the thread doesn't read like a script."""
    i = sum(1 for h in state.history if h.get("role") == "bot") % 4
    return L(NEXT_HI[i], NEXT_EN[i])


def _data_answer(ctx: Ctx, t: str, L, name: str) -> Optional[str]:
    """Answer 'my numbers' questions straight from the merchant context (works with no LLM budget)."""
    pf, peer = ctx.perf, ctx.peer
    agg = ctx.m.get("customer_aggregate") or {}
    if re.search(r"\bcalls?\b|phone", t) and pf.get("calls") is not None:
        pc = peer.get("avg_calls_30d")
        return L(f"{name}, pichhle 30 din mein {num(pf['calls'])} calls aayi hain" + (f" (peer avg {num(pc)})" if pc else "") + ".",
                 f"{name}, you got {num(pf['calls'])} calls in the last 30 days" + (f" (peer avg {num(pc)})" if pc else "") + ".")
    if re.search(r"\bviews?\b|visib|kitne log", t) and pf.get("views") is not None:
        pv = peer.get("avg_views_30d")
        return L(f"{name}, 30 din mein listing ko {num(pf['views'])} views mile" + (f" (peer avg {num(pv)})" if pv else "") + ".",
                 f"{name}, your listing had {num(pf['views'])} views in 30 days" + (f" (peer avg {num(pv)})" if pv else "") + ".")
    if re.search(r"\bctr\b|click", t) and pf.get("ctr") is not None:
        return L(f"{name}, aapka CTR {pct1(pf['ctr'])} hai" + (f", peer avg {pct1(peer['avg_ctr'])}" if peer.get("avg_ctr") else "") + ".",
                 f"{name}, your CTR is {pct1(pf['ctr'])}" + (f" vs a peer avg of {pct1(peer['avg_ctr'])}" if peer.get("avg_ctr") else "") + ".")
    if re.search(r"direction", t) and pf.get("directions") is not None:
        return L(f"{name}, 30 din mein {num(pf['directions'])} direction requests aaye.", f"{name}, {num(pf['directions'])} direction requests in 30 days.")
    if re.search(r"offer|deal|discount|scheme", t):
        act = ctx.active_offers
        if act:
            return L(f"{name}, abhi live offer(s): {', '.join(act)}.", f"{name}, live offer(s) right now: {', '.join(act)}.")
        cat = ctx.catalog(audience="new_user")
        return L(f"{name}, abhi koi offer live nahi hai" + (f" — '{cat[0]}' jaisa service+price offer sabse achha kaam karta hai." if cat else "."),
                 f"{name}, no offer is live right now" + (f" — a service+price offer like '{cat[0]}' works best." if cat else "."))
    if re.search(r"plan|subscription|renew|expire", t) and ctx.m.get("subscription"):
        sub = ctx.m["subscription"]
        if sub.get("status") == "expired":
            return L(f"{name}, aapka {sub.get('plan', '')} plan expired hai.", f"{name}, your {sub.get('plan', '')} plan has expired.")
        return L(f"{name}, aapka {sub.get('plan', '')} plan active hai — {sub.get('days_remaining')} din baaki.",
                 f"{name}, your {sub.get('plan', '')} plan is active with {sub.get('days_remaining')} days left.")
    if re.search(r"customer|patient|member|lapsed|wapas", t) and agg:
        lapsed = agg.get("lapsed_90d_plus") or agg.get("lapsed_180d_plus")
        tot = agg.get("total_unique_ytd") or agg.get("total_active_members")
        if tot or lapsed:
            return L(f"{name}, is saal {num(tot)} unique customers" + (f", jinme se {num(lapsed)} kaafi time se wapas nahi aaye" if lapsed else "") + ".",
                     f"{name}, {num(tot)} unique customers this year" + (f", {num(lapsed)} of whom haven't returned in a while" if lapsed else "") + ".")
    if re.search(r"review|rating", t):
        th = ctx.m.get("review_themes") or []
        if th:
            top = sorted(th, key=lambda r: -(r.get("occurrences_30d") or 0))[0]
            return L(f"{name}, 30 din ke reviews mein sabse common theme: '{humanize(top.get('theme'))}' ({top.get('occurrences_30d')} reviews).",
                     f"{name}, the most common theme in your last 30 days of reviews: '{humanize(top.get('theme'))}' ({top.get('occurrences_30d')} reviews).")
    return None


def _answer_question(ctx: Ctx, msg: str, L, name: str, nxt: str = "") -> str:
    t = msg.lower()
    data = _data_answer(ctx, t, L, name)
    if data:
        return data + " " + (nxt or L("Isi ko behtar karne ka draft ready hai — reply YES.", "I have a draft ready to improve this — reply YES."))
    if re.search(r"(cost|price|charge|fee|kitna|paise|paisa|free\b)", t):
        return L(f"{name}, draft banana aur aapko bhejna mera kaam hai — aap approve karenge tabhi kuch live hoga. Reply YES aur draft bhejti hoon.",
                 f"{name}, preparing the draft is on me — nothing goes live until you approve it. Reply YES and I'll send it.")
    if re.search(TIMEQ, t):
        return L(f"{name}, draft 10 minute mein ready ho jata hai; Google pe changes dikhne mein 24-48 ghante lag sakte hain. Reply YES aur shuru karti hoon.",
                 f"{name}, the draft is ready in about 10 minutes; Google can take 24-48 hours to show changes. Reply YES and I'll start.")
    if re.search(r"(who are you|kaun|what is (this|vera)|magicpin)", t):
        return L(f"{name}, main Vera hoon — magicpin ki taraf se aapki Google listing aur customer messaging sambhalti hoon. Reply YES aur pending draft bhejti hoon.",
                 f"{name}, I'm Vera — I handle your Google listing and customer messaging on behalf of magicpin. Reply YES and I'll send the pending draft.")
    if re.search(r"(source|proof|kahan se|where.*(data|number)|how do you know)", t):
        item = ctx.digest_item(ctx.p.get("top_item_id") or ctx.p.get("digest_item_id"))
        if item:
            return L(f"{name}, source: {item.get('source')} — \"{item.get('title')}\". Reply YES aur summary bhej deti hoon.",
                     f"{name}, the source is {item.get('source')} — \"{item.get('title')}\". Reply YES and I'll send the summary.")
        return L(f"{name}, yeh numbers aapke Google Business Profile dashboard (pichhle 30 din) se hain. Reply YES aur detail bhejti hoon.",
                 f"{name}, these numbers come from your Google Business Profile dashboard (last 30 days). Reply YES and I'll share the detail.")
    return L(f"Achha sawaal {name} — main check karke exact detail bhejti hoon. Tab tak draft ready rakh doon? Reply YES.",
             f"Good question {name} — I'll check and send the exact detail. Meanwhile, shall I keep the draft ready? Reply YES.")
