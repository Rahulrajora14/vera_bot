"""
Deterministic composer for Vera — the "Layer 1" brain.

compose(category, merchant, trigger, customer) -> dict(body, cta, send_as, suppression_key,
rationale, template_name, template_params)

Design rules (straight from the challenge rubric):
  * Every number in a message comes from the four contexts (or simple arithmetic on them).
  * One "why now" hook from the trigger in the first sentence.
  * One merchant-specific anchor (their numbers, offers, reviews, cohort).
  * Category voice (clinical-peer for dentists, warm-practical for salons, ...).
  * Exactly one CTA, always the last sentence.
  * Hindi-English code-mix when the merchant/customer language allows it.
  * Never invent competitors, research, prices or customers.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Optional

# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------

DEFAULT_REF = datetime(2026, 4, 26, 10, 0, tzinfo=timezone.utc)  # dataset "as-of" date


def _g(d: Any, *path, default=None):
    cur = d
    for p in path:
        if isinstance(cur, dict):
            cur = cur.get(p)
        elif isinstance(cur, list) and isinstance(p, int) and -len(cur) <= p < len(cur):
            cur = cur[p]
        else:
            return default
        if cur is None:
            return default
    return cur


def parse_dt(s: Any) -> Optional[datetime]:
    if not s or not isinstance(s, str):
        return None
    try:
        s2 = s.strip().replace("Z", "+00:00")
        if len(s2) == 10:
            return datetime.fromisoformat(s2).replace(tzinfo=timezone.utc)
        dt = datetime.fromisoformat(s2)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def nice_date(s: Any, with_year: bool = False) -> str:
    dt = parse_dt(s) if not isinstance(s, datetime) else s
    if not dt:
        return str(s)
    out = f"{dt.day} {dt.strftime('%b')}"
    return out + (f" {dt.year}" if with_year else "")


def nice_time(s: Any) -> str:
    dt = parse_dt(s)
    if not dt:
        return ""
    h, m = dt.hour, dt.minute
    suf = "am" if h < 12 else "pm"
    h12 = h % 12 or 12
    return f"{h12}{suf}" if m == 0 else f"{h12}:{m:02d}{suf}"


def num(n: Any) -> str:
    try:
        f = float(n)
    except Exception:
        return str(n)
    if f.is_integer():
        return f"{int(f):,}"
    return f"{f:,.1f}"


def pct(x: Any) -> str:
    try:
        return f"{round(abs(float(x)) * 100)}%"
    except Exception:
        return str(x)


def pct1(x: Any) -> str:
    """CTR style: 0.021 -> 2.1%"""
    try:
        v = float(x) * 100
        return f"{v:.1f}%".replace(".0%", "%")
    except Exception:
        return str(x)


def humanize(slug: Any) -> str:
    return str(slug or "").replace("_", " ").strip()


def rupees(v: Any) -> str:
    try:
        return f"₹{int(float(v)):,}"
    except Exception:
        return f"₹{v}"


def join_sentences(parts: list[str]) -> str:
    out = " ".join(p.strip() for p in parts if p and p.strip())
    out = re.sub(r"\s+", " ", out).strip()
    return out


# --------------------------------------------------------------------------------------
# Context-change tracking (judge injects updated merchant numbers mid-test)
# --------------------------------------------------------------------------------------

_TRACKED = [("performance", "views", "views"), ("performance", "calls", "calls"),
            ("performance", "directions", "direction requests"), ("performance", "ctr", "CTR"),
            ("performance", "leads", "leads"), ("customer_aggregate", "lapsed_180d_plus", "lapsed patients"),
            ("customer_aggregate", "lapsed_90d_plus", "lapsed customers"),
            ("customer_aggregate", "total_active_members", "active members"),
            ("subscription", "days_remaining", "plan days left")]


def describe_changes(old: dict, new: dict) -> list[dict]:
    """Material metric changes between two versions of a merchant context."""
    out = []
    for sec, key, label in _TRACKED:
        a, b = _g(old, sec, key), _g(new, sec, key)
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)) or a == b:
            continue
        rel = (b - a) / a if a else 1.0
        if key == "days_remaining" or abs(rel) >= 0.05:
            out.append({"metric": label, "old": a, "new": b, "rel": rel})
    old_off = {o.get("title"): o.get("status") for o in (old.get("offers") or [])}
    for o in new.get("offers") or []:
        if o.get("title") and old_off.get(o.get("title")) != o.get("status"):
            out.append({"metric": "offer", "old": old_off.get(o.get("title")), "new": o.get("status"), "title": o.get("title")})
    return out


def _fmt_val(label: str, v: Any) -> str:
    return pct1(v) if label == "CTR" else num(v)


# --------------------------------------------------------------------------------------
# Context accessors
# --------------------------------------------------------------------------------------

class Ctx:
    """Convenience wrapper with all derived facts the handlers need."""

    def __init__(self, category: dict, merchant: dict, trigger: dict,
                 customer: Optional[dict], now: Optional[datetime] = None):
        self.cat = category or {}
        self.m = merchant or {}
        self.t = trigger or {}
        self.c = customer
        self.p = self.t.get("payload") or {}
        self.kind = self.t.get("kind") or "generic"
        self.slug = self.cat.get("slug") or self.m.get("category_slug") or "generic"
        self.now = self._ref_now(now)
        self.changes = (self.m.get("_changes") or []) if isinstance(self.m, dict) else []

    # ---- time ------------------------------------------------------------------
    def _ref_now(self, now: Optional[datetime]) -> datetime:
        """Use the judge's clock, unless it is clearly outside the trigger's world
        (e.g. a local simulator ticking with today's wall clock against an April-2026
        dataset). Then anchor to the dataset's own timeline."""
        exp = parse_dt(self.t.get("expires_at"))
        if now is None:
            now = DEFAULT_REF
        if exp and now > exp + timedelta(days=1):
            anchor = DEFAULT_REF
            if anchor > exp:
                anchor = exp - timedelta(days=1)
            return anchor
        return now

    def days_until(self, s: Any) -> Optional[int]:
        dt = parse_dt(s)
        if not dt:
            return None
        return (dt.date() - self.now.date()).days

    def days_since(self, s: Any) -> Optional[int]:
        dt = parse_dt(s)
        if not dt:
            return None
        return (self.now.date() - dt.date()).days

    # ---- merchant identity --------------------------------------------------------
    @property
    def mname(self) -> str:
        return _g(self.m, "identity", "name", default="your business")

    @property
    def first(self) -> str:
        fn = _g(self.m, "identity", "owner_first_name")
        if fn:
            return re.sub(r"^(dr\.?\s+)", "", str(fn), flags=re.I).strip()
        name = self.mname
        name = re.sub(r"^(dr\.?\s+)", "", name, flags=re.I)
        return name.split("'")[0].split()[0] if name else "there"

    @property
    def sal(self) -> str:
        if self.slug == "dentists":
            return f"Dr. {self.first}"
        return self.first

    @property
    def locality(self) -> str:
        return _g(self.m, "identity", "locality", default="") or _g(self.m, "identity", "city", default="")

    @property
    def city(self) -> str:
        return _g(self.m, "identity", "city", default="")

    @property
    def hinglish(self) -> bool:
        if "_force_lang" in self.__dict__:
            return bool(self.__dict__["_force_lang"])
        langs = [str(x).lower() for x in (_g(self.m, "identity", "languages", default=[]) or [])]
        return "hi" in langs

    def L(self, hi: str, en: str) -> str:
        return hi if self.hinglish else en

    # ---- performance -------------------------------------------------------------
    @property
    def perf(self) -> dict:
        return self.m.get("performance") or {}

    @property
    def peer(self) -> dict:
        return self.cat.get("peer_stats") or {}

    @property
    def active_offers(self) -> list[str]:
        return [o.get("title") for o in (self.m.get("offers") or [])
                if o.get("status") == "active" and o.get("title")]

    @property
    def expired_offers(self) -> list[str]:
        return [o.get("title") for o in (self.m.get("offers") or [])
                if o.get("status") in ("expired", "paused") and o.get("title")]

    def catalog(self, audience: Optional[str] = None, kinds=("service_at_price",)) -> list[str]:
        out = []
        for o in self.cat.get("offer_catalog") or []:
            if kinds and o.get("type") not in kinds:
                continue
            if audience and o.get("audience") != audience:
                continue
            out.append(o.get("title"))
        return [x for x in out if x]

    def best_offer(self) -> tuple[Optional[str], bool]:
        """(offer_title, is_merchant_own). Prefer merchant's live service+price offer."""
        act = self.active_offers
        for o in act:
            if "@" in o or "₹" in o:
                return o, True
        if act:
            return act[0], True
        cat = self.catalog()
        if cat:
            return cat[0], False
        return None, False

    def review_theme(self, sentiment: str) -> Optional[dict]:
        th = [r for r in (self.m.get("review_themes") or []) if r.get("sentiment") == sentiment]
        th.sort(key=lambda r: -(r.get("occurrences_30d") or 0))
        return th[0] if th else None

    def peer_gap(self) -> Optional[str]:
        """One crisp merchant-vs-peer comparison, if the data supports it."""
        ctr, pctr = self.perf.get("ctr"), self.peer.get("avg_ctr")
        if ctr is not None and pctr:
            if ctr < pctr * 0.9:
                return self.L(f"aapka CTR {pct1(ctr)} hai vs peer avg {pct1(pctr)}",
                              f"your CTR is {pct1(ctr)} vs peer avg {pct1(pctr)}")
            if ctr > pctr * 1.1:
                return self.L(f"aapka CTR {pct1(ctr)} peer avg {pct1(pctr)} se upar hai",
                              f"your CTR of {pct1(ctr)} beats the peer avg of {pct1(pctr)}")
        return None

    def peer_metric_gap(self) -> Optional[tuple[str, float, float, float]]:
        """Metric where the merchant trails peers the most: (label, mine, peer, rel_gap)."""
        best = None
        for key, pkey, label in (("calls", "avg_calls_30d", "calls"), ("views", "avg_views_30d", "views"),
                                 ("directions", "avg_directions_30d", "direction requests")):
            mine, peer = self.perf.get(key), self.peer.get(pkey)
            if mine is None or not peer:
                continue
            rel = (mine - peer) / peer
            if rel < -0.1 and (best is None or rel < best[3]):
                best = (label, mine, peer, rel)
        return best

    def matched_trend(self) -> Optional[dict]:
        """Trend signal most relevant to this merchant (offers/name/reviews), else the strongest one."""
        words = " ".join((self.active_offers or []) + [self.mname] +
                         [f"{r.get('theme', '')} {r.get('common_quote', '')}" for r in (self.m.get("review_themes") or [])]).lower()
        words = re.sub(r"[_@₹\d,]", " ", words)
        toks = {w for w in words.split() if len(w) > 3}
        scored = []
        cities = {"delhi", "mumbai", "bangalore", "bengaluru", "hyderabad", "chennai", "pune", "kolkata", "jaipur",
                  "lucknow", "chandigarh", "ahmedabad", "noida", "gurgaon"}
        mycity = str(self.city).lower()
        for tr in self.cat.get("trend_signals") or []:
            q = set(str(tr.get("query", "")).lower().split())
            if (q & cities) and mycity not in q:
                continue  # a trend scoped to another city is not evidence for this merchant
            scored.append((len(q & toks), tr.get("delta_yoy") or 0, tr))
        if not scored:
            return None
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return scored[0][2]

    def digest_item(self, item_id: Optional[str] = None, kinds: tuple = ()) -> Optional[dict]:
        dig = self.cat.get("digest") or []
        if item_id:
            for d in dig:
                if d.get("id") == item_id:
                    return d
        if kinds:
            for d in dig:
                if d.get("kind") in kinds:
                    return d
        return None

    def seasonal_beat(self) -> Optional[dict]:
        mon = self.now.strftime("%b")
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        idx = months.index(mon)
        for b in self.cat.get("seasonal_beats") or []:
            rng = str(b.get("month_range", ""))
            parts = re.findall(r"[A-Z][a-z]{2}", rng)
            if not parts:
                continue
            if len(parts) == 1 and parts[0] == mon:
                return b
            if len(parts) >= 2 and parts[0] in months and parts[1] in months:
                a, z = months.index(parts[0]), months.index(parts[1])
                inside = a <= idx <= z if a <= z else (idx >= a or idx <= z)
                if inside:
                    return b
        return None

    def top_trend(self) -> Optional[dict]:
        return self.matched_trend()

    def peer_metric_lead(self) -> Optional[tuple[str, float, float, float]]:
        best = None
        for key, pkey, label in (("views", "avg_views_30d", "views"), ("calls", "avg_calls_30d", "calls"),
                                 ("directions", "avg_directions_30d", "direction requests")):
            mine, peer = self.perf.get(key), self.peer.get(pkey)
            if mine is None or not peer:
                continue
            rel = (mine - peer) / peer
            if rel > 0.15 and (best is None or rel > best[3]):
                best = (label, mine, peer, rel)
        return best

    # ---- customer --------------------------------------------------------------------
    @property
    def cname(self) -> str:
        return _g(self.c, "identity", "name", default="there")

    @property
    def clang(self) -> str:
        lp = str(_g(self.c, "identity", "language_pref", default="en")).lower()
        if lp in ("hi", "hindi"):
            return "hi"
        if "hi" in lp:
            return "mix"
        return "en"

    def CL(self, hi: str, en: str) -> str:
        if "_force_lang" in self.__dict__:
            return hi if self.__dict__["_force_lang"] else en
        return hi if self.clang in ("hi", "mix") else en

    @property
    def cgreet(self) -> str:
        lp = str(_g(self.c, "identity", "language_pref", default="en")).lower()
        name = self.cname
        senior = bool(_g(self.c, "identity", "senior_citizen"))
        if lp.startswith("ta"):
            return f"Vanakkam {name}"
        if lp.startswith("kn"):
            return f"Namaskara {name}"
        if lp.startswith("te"):
            return f"Namaskaram {name}"
        if self.clang == "hi" or senior:
            hon = name if name.lower().startswith(("mr", "mrs", "ms")) else f"{name} ji"
            return f"Namaste {hon}"
        return f"Hi {name}"

    @property
    def from_line(self) -> str:
        """How the merchant signs a customer-facing message."""
        fn = self.first
        if self.slug == "dentists":
            return self.CL(f"Dr. {fn} ke clinic se", f"Dr. {fn}'s clinic here")
        return self.CL(f"{self.mname}, {self.locality} se", f"{self.mname}, {self.locality} here")


# --------------------------------------------------------------------------------------
# Result helper
# --------------------------------------------------------------------------------------

def result(ctx: Ctx, body: str, cta: str, rationale: str, params: list[str],
           send_as: Optional[str] = None) -> dict:
    send_as = send_as or ("merchant_on_behalf" if ctx.c else "vera")
    prefix = "merchant" if send_as == "merchant_on_behalf" else "vera"
    return {
        "body": body,
        "cta": cta,
        "send_as": send_as,
        "suppression_key": ctx.t.get("suppression_key") or f"{ctx.kind}:{ctx.m.get('merchant_id')}",
        "rationale": rationale,
        "template_name": f"{prefix}_{ctx.kind}_v1",
        "template_params": [p for p in params if p],
    }


YES = {"hi": "Reply YES karein, main shuru kar deti hoon.", "en": "Reply YES and I'll get it done."}


def yes(ctx: Ctx) -> str:
    return ctx.L("Reply YES — baaki main sambhal lungi.", "Reply YES and I'll handle the rest.")


# --------------------------------------------------------------------------------------
# Merchant-facing handlers
# --------------------------------------------------------------------------------------

AUDIENCE = {"dentists": ("patient", "patients"), "pharmacies": ("customer", "customers"), "gyms": ("member", "members"),
            "salons": ("client", "clients"), "restaurants": ("guest", "guests")}


def _key_stat(summary: str) -> str:
    m = re.search(r"(\d+(?:\.\d+)?%\s+(?:lower|higher|fewer|more|better|less|reduction|increase|drop|rise)[^.,;]*)", summary or "")
    return m.group(1).strip() if m else ""


def h_research_digest(ctx: Ctx) -> dict:
    item = ctx.digest_item(ctx.p.get("top_item_id") or ctx.p.get("digest_item_id"),
                           kinds=("research", "trend", "tech"))
    if not item:
        return h_generic(ctx)
    title, src = item.get("title", ""), item.get("source", "")
    summary = item.get("summary", "")
    n, seg = item.get("trial_n"), item.get("patient_segment")
    stat = _key_stat(summary)
    who = AUDIENCE.get(ctx.slug, ("customer", "customers"))
    anchor = ""
    agg = ctx.m.get("customer_aggregate") or {}
    if seg and "high_risk" in seg and agg.get("high_risk_adult_count"):
        anchor = ctx.L(f"Aapke roster ke {num(agg['high_risk_adult_count'])} high-risk adult patients pe yeh seedha apply hota hai.",
                       f"This maps directly to the {num(agg['high_risk_adult_count'])} high-risk adults in your roster.")
    elif agg.get("chronic_rx_count") and "chronic" in (title + summary).lower():
        anchor = ctx.L(f"Aapke {num(agg['chronic_rx_count'])} chronic-Rx customers isi segment mein aate hain.",
                       f"Your {num(agg['chronic_rx_count'])} chronic-Rx customers are exactly this segment.")
    elif ctx.peer_gap():
        anchor = ctx.L(f"Context ke liye: {ctx.peer_gap()}.", f"For context: {ctx.peer_gap()}.")
    if n and stat:
        detail = ctx.L(f"{num(n)}-patient trial — {stat}.", f"{num(n)}-patient trial — {stat}.")
    elif stat and stat.split()[0] not in title:
        detail = f"{stat}."
    else:
        detail = ""
    body = join_sentences([
        ctx.L(f"{ctx.sal}, {src} mein ek item aapke kaam ka hai: \"{title}\".",
              f"{ctx.sal}, one item from {src} worth your time: \"{title}\"."),
        detail,
        anchor,
        ctx.L(f"Practical takeaway: {item.get('actionable', '').rstrip('.')}." if item.get("actionable") else "",
              f"Practical takeaway: {item.get('actionable', '').rstrip('.')}." if item.get("actionable") else ""),
        ctx.L(f"Main 2-min summary + {who[1]} ke liye ek share-ready WhatsApp draft bhej doon? Reply YES.",
              f"Want the 2-min summary plus a share-ready WhatsApp for your {who[1]}? Reply YES."),
    ])
    return result(ctx, body, "binary_yes_stop",
                  f"Research/trend digest '{title}' ({src}) tied to this merchant's own cohort/metrics; "
                  "reciprocity (I pull + draft) with a single YES CTA.",
                  [ctx.sal, f"{src}: {title}", "Reply YES for summary + draft"])


def h_regulation_change(ctx: Ctx) -> dict:
    item = ctx.digest_item(ctx.p.get("top_item_id") or ctx.p.get("digest_item_id"),
                           kinds=("compliance",))
    if not item:
        return h_generic(ctx)
    deadline = ctx.p.get("deadline_iso") or ctx.t.get("expires_at")
    dleft = ctx.days_until(deadline)
    when = nice_date(deadline, with_year=True)
    left = ctx.L(f" ({dleft} din baaki)", f" ({dleft} days left)") if dleft is not None and dleft >= 0 else ""
    body = join_sentences([
        ctx.L(f"{ctx.sal}, compliance heads-up: {item.get('title')} — source: {item.get('source')}. Deadline {when}{left}.",
              f"{ctx.sal}, compliance heads-up: {item.get('title')} — source: {item.get('source')}. Deadline {when}{left}."),
        item.get("summary", ""),
        ctx.L(f"Aapko karna yeh hai: {item.get('actionable', '')}.",
              f"What to do: {item.get('actionable', '')}.") if item.get("actionable") else "",
        ctx.L("Main aapke setup ke liye ek 1-page audit checklist + SOP line draft kar doon? Reply YES.",
              "Shall I draft a 1-page audit checklist + the SOP line for your setup? Reply YES."),
    ])
    return result(ctx, body, "binary_yes_stop",
                  f"Regulatory change with hard deadline {when}; loss-aversion via deadline + effort "
                  "externalisation (I draft the checklist). Source cited, no overclaim.",
                  [ctx.sal, item.get("title", ""), when])


def h_cde_opportunity(ctx: Ctx) -> dict:
    item = ctx.digest_item(ctx.p.get("digest_item_id") or ctx.p.get("top_item_id"), kinds=("cde",))
    if not item:
        return h_generic(ctx)
    dt = item.get("date")
    when = f"{nice_date(dt)}, {nice_time(dt)}" if parse_dt(dt) and nice_time(dt) else nice_date(dt)
    credits = ctx.p.get("credits") or item.get("credits")
    fee = item.get("actionable") or humanize(ctx.p.get("fee"))
    body = join_sentences([
        ctx.L(f"{ctx.sal}, {item.get('source')} ka session: \"{item.get('title')}\" — {when}"
              + (f", {credits} CDE credits" if credits else "") + ".",
              f"{ctx.sal}, {item.get('source')} has a session: \"{item.get('title')}\" — {when}"
              + (f", {credits} CDE credits" if credits else "") + "."),
        item.get("summary", ""),
        f"Fee: {fee}." if fee else "",
        ctx.L("Registration link + ek din pehle ka reminder set kar doon? Reply YES.",
              "Want me to send the registration link and set a reminder for the day before? Reply YES."),
    ])
    return result(ctx, body, "binary_yes_stop",
                  "CDE opportunity with date, credits and fee from the digest; low-effort YES to register.",
                  [ctx.sal, item.get("title", ""), when])


def h_competitor_opened(ctx: Ctx) -> dict:
    name = ctx.p.get("competitor_name")
    dist = ctx.p.get("distance_km")
    their = ctx.p.get("their_offer")
    opened = ctx.p.get("opened_date")
    own, is_own = ctx.best_offer()
    pos = ctx.review_theme("pos")
    edge = ""
    if pos:
        edge = ctx.L(f"Aapka edge already clear hai: 30 din mein {pos.get('occurrences_30d')} reviews {humanize(pos.get('theme'))} ki tareef karte hain"
                     + (f" (\"{pos.get('common_quote')}\")" if pos.get("common_quote") else "") + ".",
                     f"Your edge is already visible: {pos.get('occurrences_30d')} reviews in 30 days praise {humanize(pos.get('theme'))}"
                     + (f" (\"{pos.get('common_quote')}\")" if pos.get("common_quote") else "") + ".")
    else:
        views, pv = ctx.perf.get("views"), ctx.peer.get("avg_views_30d")
        if views and pv:
            rel = "upar" if views >= pv else "neeche"
            edge = ctx.L(f"Aapke 30-din views {num(views)} hain (peer avg {num(pv)} se {rel}) — abhi listing ko sharp rakhna zaroori hai.",
                         f"Your 30-day views are {num(views)} vs a peer avg of {num(pv)} — the listing needs to stay sharp now.")
    if name:
        lead = ctx.L(f"{ctx.sal}, {f'{dist} km door ' if dist else 'aapke paas '}'{name}' {(nice_date(opened) + ' ko ') if opened else 'abhi '}khula hai",
                     f"{ctx.sal}, '{name}' opened {f'{dist} km away' if dist else 'near you'}{(' on ' + nice_date(opened)) if opened else ''}")
        price_line = ""
        if their:
            price_line = ctx.L(f" aur woh {their} chala rahe hain", f" and is running {their}")
            m1 = re.search(r"₹\s?([\d,]+)", their or "")
            m2 = re.search(r"₹\s?([\d,]+)", own or "") if is_own else None
            if m1 and m2:
                diff = int(m2.group(1).replace(",", "")) - int(m1.group(1).replace(",", ""))
                if diff > 0:
                    price_line += ctx.L(f" — aapke {own} se ₹{diff} kam", f" — ₹{diff} below your {own}")
        lead += price_line + "."
        advice = ctx.L("Price war mat kijiye.", "Don't get into a price war.") if their else ""
    else:
        noun = SINGULAR.get(ctx.slug, "business")
        adj = "nayi" if ctx.slug == "pharmacies" else "naya"
        lead = ctx.L(f"{ctx.sal}, {ctx.locality} mein ek {adj} {noun} Google pe list hua hai — hamare tracker ne abhi flag kiya.",
                     f"{ctx.sal}, a new {noun} just listed on Google in {ctx.locality} — our tracker flagged it today.")
        advice = ""
    offer_bit = (ctx.L(f" aapke {own} ke saath", f" alongside your {own}") if own and is_own else "")
    cta = ctx.L(f"Main ek GBP post draft kar doon jo yeh edge highlight kare{offer_bit}? Reply YES.",
                f"Shall I draft a GBP post that leads with this edge{offer_bit}? Reply YES.")
    body = join_sentences([lead, advice, edge, cta])
    return result(ctx, body, "binary_yes_stop",
                  "Competitor trigger: facts only from payload (no invented names/prices); counsel against a price war, "
                  "anchor on the merchant's own review strength, single YES to draft a counter-post.",
                  [ctx.sal, name or "new listing nearby", "Reply YES for counter-post"])


def h_curious_ask(ctx: Ctx) -> dict:
    pos = ctx.review_theme("pos")
    trend = ctx.matched_trend()
    guess = ""
    if trend and trend.get("delta_yoy"):
        q = trend.get("query")
        guess = ctx.L(f"Mera guess: '{q}' — yeh search {pct(trend['delta_yoy'])} YoY upar hai",
                      f"My guess: '{q}' — that search is up {pct(trend['delta_yoy'])} YoY")
        if pos and pos.get("occurrences_30d"):
            qt = pos.get("common_quote") or ""
            qbit = f" (\"{qt}\")" if qt and set(str(q).lower().split()) & set(qt.lower().split()) - {"near", "me"} else ""
            guess += ctx.L(f", aur aapke {pos['occurrences_30d']} recent reviews {humanize(pos['theme'])} ki tareef karte hain{qbit}.",
                           f", and {pos['occurrences_30d']} of your recent reviews praise {humanize(pos['theme'])}{qbit}.")
        else:
            guess += "."
    noun = {"restaurants": ctx.L("dish ya combo", "dish or combo"), "pharmacies": ctx.L("product", "product"),
            "dentists": ctx.L("treatment", "treatment"), "gyms": ctx.L("class ya program", "class or program")}.get(
        ctx.slug, ctx.L("service", "service"))
    body = join_sentences([
        ctx.L(f"{ctx.sal}, ek quick sawaal — is hafte {ctx.mname} mein sabse zyada kaunsi {noun} maangi gayi?",
              f"{ctx.sal}, quick one — which {noun} was most asked-for at {ctx.mname} this week?"),
        guess,
        ctx.L("Bas ek line mein bata dijiye — main usse ek Google post + customers ke liye ready price-reply bana dungi.",
              "Just reply with one line — I'll turn it into a Google post plus a ready price-reply for customer queries."),
    ])
    return result(ctx, body, "open_ended",
                  "Weekly curious-ask: asking-the-merchant lever with a data-backed guess (trend + reviews) and "
                  "reciprocity (post + reply drafted from their answer).",
                  [ctx.sal, f"most-asked {noun} this week", "reply in one line"])


def h_dormant(ctx: Ctx) -> dict:
    days = ctx.p.get("days_since_last_merchant_message")
    d = ctx.perf.get("delta_7d") or {}
    agg = ctx.m.get("customer_aggregate") or {}
    facts = []
    if d.get("calls_pct") is not None and d["calls_pct"] < -0.05:
        facts.append(ctx.L(f"pichhle 7 din mein calls {pct(d['calls_pct'])} giri hain", f"calls fell {pct(d['calls_pct'])} in the last 7 days"))
    elif d.get("views_pct") is not None and d["views_pct"] > 0.05:
        facts.append(ctx.L(f"pichhle 7 din mein views {pct(d['views_pct'])} badhe hain", f"views rose {pct(d['views_pct'])} in the last 7 days"))
    lapsed = agg.get("lapsed_90d_plus") or agg.get("lapsed_180d_plus")
    if lapsed:
        facts.append(ctx.L(f"{num(lapsed)} customers kaafi time se wapas nahi aaye", f"{num(lapsed)} customers haven't come back in a while"))
    if len(facts) < 2 and ctx.peer_metric_gap():
        label, mine, peer, rel = ctx.peer_metric_gap()
        facts.append(ctx.L(f"30-din {label} {num(mine)} hain vs peer avg {num(peer)}", f"30-day {label} are {num(mine)} vs a peer avg of {num(peer)}"))
    if not facts and ctx.perf.get("views"):
        facts.append(ctx.L(f"aapki listing ko 30 din mein {num(ctx.perf['views'])} views mile", f"your listing got {num(ctx.perf['views'])} views in 30 days"))
    opener = ctx.L(f"{ctx.sal}, {days} din se baat nahi hui — ek cheez dikhi jo share karni thi:" if days else f"{ctx.sal}, kaafi din se baat nahi hui — ek cheez dikhi jo share karni thi:",
                   f"{ctx.sal}, it's been {days} days — spotted something worth sharing:" if days else f"{ctx.sal}, it's been a while — spotted something worth sharing:")
    sub_note = ""
    if _g(ctx.m, "subscription", "status") == "expired":
        sub_note = ctx.L("(Subscription expired hai, par yeh check free hai.)", "(Your subscription has lapsed, but this check is free.)")
    if lapsed:
        cta = ctx.L(f"Main un {num(lapsed)} ke liye ek 'aapki yaad aayi' WhatsApp draft kar doon — bhejna ya na bhejna aapke haath mein. Reply YES.",
                    f"Want me to draft a 'we miss you' WhatsApp for those {num(lapsed)}? You decide whether it goes out. Reply YES.")
    else:
        off, own = ctx.best_offer()
        cta = ctx.L(f"Main is hafte ke liye ek Google post draft kar doon{(' — ' + off + ' ke saath') if off and own else ''}? Reply YES.",
                    f"Shall I draft this week's Google post{(' featuring ' + off) if off and own else ''}? Reply YES.")
    body = join_sentences([opener, (", ".join(facts) + ".") if facts else "", sub_note, cta])
    return result(ctx, body, "binary_yes_stop",
                  "Dormant merchant: lead with value (their own numbers), not a 'checking in'; zero-effort YES.",
                  [ctx.sal, "; ".join(facts), "Reply YES"])


SINGULAR = {"dentists": "dental clinic", "salons": "salon", "restaurants": "restaurant",
            "gyms": "gym", "pharmacies": "pharmacy"}


# Fixed-date, verifiable events used only when a festival trigger arrives without details.
EVENTS = [
    ((5, 10), "Mother's Day", ("salons", "restaurants")),
    ((5, 31), "World No Tobacco Day", ("dentists", "pharmacies")),
    ((6, 21), "International Yoga Day", ("gyms",)),
    ((6, 21), "Father's Day", ("restaurants", "salons")),
    ((8, 15), "Independence Day", ("restaurants", "gyms", "salons", "pharmacies", "dentists")),
    ((12, 25), "Christmas", ("restaurants", "salons")),
    ((12, 31), "New Year's Eve", ("restaurants", "salons", "gyms")),
    ((1, 1), "New Year", ("gyms", "dentists")),
]


def _next_event(ctx: Ctx) -> Optional[tuple[str, date]]:
    today = ctx.now.date()
    best = None
    for (mo, dy), name, cats in EVENTS:
        if ctx.slug not in cats:
            continue
        d = date(today.year, mo, dy)
        if d < today:
            d = date(today.year + 1, mo, dy)
        if best is None or d < best[1]:
            best = (name, d)
    return best


def h_festival(ctx: Ctx) -> dict:
    fest = ctx.p.get("festival")
    fdate = ctx.p.get("date")
    days = ctx.p.get("days_until")
    if not fest:
        ev = _next_event(ctx)
        if not ev:
            return h_generic(ctx)
        fest, d = ev
        fdate = d.isoformat()
        days = (d - ctx.now.date()).days
    if days is None:
        days = ctx.days_until(fdate)
    off, own = ctx.best_offer()
    beat = None
    for b in ctx.cat.get("seasonal_beats") or []:
        note = str(b.get("note", "")).lower()
        if fest.lower().split()[0] in note or ("festival" in note and fest.lower() in ("diwali", "navratri", "dussehra")):
            beat = b
            break
    lead = ctx.L(f"{ctx.sal}, {fest} {nice_date(fdate)} ko hai" + (f" — {days} din baaki." if days is not None else "."),
                 f"{ctx.sal}, {fest} is on {nice_date(fdate)}" + (f" — {days} days out." if days is not None else "."))
    why = ""
    if beat:
        why = ctx.L(f"Category data: {beat.get('month_range')} mein {beat.get('note')}.",
                    f"Category pattern: {beat.get('month_range')} — {beat.get('note')}.")
    if days is not None and days > 60:
        plan = ctx.L("Itna early isliye bol rahi hoon kyunki peak slots sabse pehle bharte hain — abhi ek pre-booking list shuru karna sabse sasta move hai.",
                     "Flagging this early because peak slots fill first — starting a pre-booking list now is the cheapest move.")
    else:
        plan = ctx.L(f"Abhi ek {fest} post live karne ka sahi time hai" + (f", {off} ko lead pe rakh ke." if off and own else "."),
                     f"This is the right window to put up a {fest} post" + (f", leading with {off}." if off and own else "."))
    if ctx.slug == "gyms" and "yoga" in fest.lower():
        plan = ctx.L("Ek free community session ya 'Yoga Day week' trial batch naye members laane ka low-cost tareeka hai"
                     + (f" — {off} ke saath tie kar sakte hain." if off and own else "."),
                     "A free community session or a 'Yoga Day week' trial batch is a low-cost way to pull new members"
                     + (f" — tie it to {off}." if off and own else "."))
    cta = ctx.L(f"Main {fest} ka post + WhatsApp broadcast draft kar doon? Reply YES.",
                f"Shall I draft the {fest} post + a WhatsApp broadcast? Reply YES.")
    body = join_sentences([lead, why, plan, cta])
    return result(ctx, body, "binary_yes_stop",
                  f"Festival trigger ({fest}, {nice_date(fdate)}): why-now from the date, category seasonal pattern, "
                  "merchant's own live offer as the hook; single YES.",
                  [ctx.sal, f"{fest} on {nice_date(fdate)}", "Reply YES"])


def h_gbp_unverified(ctx: Ctx) -> dict:
    up = ctx.p.get("estimated_uplift_pct")
    path = humanize(ctx.p.get("verification_path") or "postcard or phone call").replace(" or ", " ya " if ctx.hinglish else " or ")
    views = ctx.perf.get("views")
    extra = ""
    if up and views:
        extra = ctx.L(f" — aapke {num(views)} monthly views pe yeh roughly {num(round(views * up))} extra views hain",
                      f" — on your {num(views)} monthly views that's roughly {num(round(views * up))} more")
    body = join_sentences([
        ctx.L(f"{ctx.sal}, {ctx.mname} ka Google profile abhi bhi unverified hai.", f"{ctx.sal}, {ctx.mname}'s Google profile is still unverified."),
        ctx.L(f"Verified listings ko estimated {pct(up)} zyada visibility milti hai{extra}." if up else "Unverified listings Google pe kam dikhti hain aur edits review mein atakte hain.",
              f"Verified listings get an estimated {pct(up)} more visibility{extra}." if up else "Unverified listings rank lower and edits get held for review."),
        ctx.L(f"Verification {path} se hota hai — main steps ready rakh deti hoon, aapka 10 min lagega. Reply YES.",
              f"Verification is via {path} — I'll prep the steps, it takes you about 10 minutes. Reply YES."),
    ])
    return result(ctx, body, "binary_yes_stop",
                  "Unverified GBP: quantified loss (uplift % x their own views), effort externalised, single YES.",
                  [ctx.sal, "Google profile unverified", "Reply YES"])


def h_ipl(ctx: Ctx) -> dict:
    match, venue = ctx.p.get("match", "today's match"), ctx.p.get("venue")
    t = nice_time(ctx.p.get("match_time_iso"))
    weeknight = ctx.p.get("is_weeknight")
    item = ctx.digest_item(kinds=("seasonal",))
    stat = ""
    if item and "ipl" in (item.get("title", "") + item.get("summary", "")).lower():
        stat = item.get("summary", "").split(". ")[0].rstrip(".")
    agg = ctx.m.get("customer_aggregate") or {}
    deliv, dine = agg.get("delivery_orders_30d"), agg.get("dine_in_orders_30d")
    neg = ctx.review_theme("neg")
    own = [o for o in ctx.active_offers]
    lead = ctx.L(f"{ctx.sal}, aaj {match}" + (f" — {venue}" if venue else "") + (f", {t}." if t else "."),
                 f"{ctx.sal}, {match} tonight" + (f" at {venue}" if venue else "") + (f", {t}." if t else "."))
    parts = [lead]
    if weeknight is False:
        if stat:
            parts.append(ctx.L(f"Data point: {stat}.", f"Data point: {stat}."))
        if deliv and dine:
            parts.append(ctx.L(f"Aapke 30 din mein {num(deliv)} delivery vs {num(dine)} dine-in orders hain — toh aaj dine-in promo ki jagah delivery pe focus karein.",
                               f"Your last 30 days: {num(deliv)} delivery vs {num(dine)} dine-in orders — so push delivery tonight, not a dine-in promo."))
        if neg and "deliver" in str(neg.get("theme")):
            parts.append(ctx.L(f"Aur {neg.get('occurrences_30d')} recent reviews late delivery bolte hain — 7-10pm ek extra rider rakhna safe rahega.",
                               f"With {neg.get('occurrences_30d')} recent reviews flagging late delivery, an extra rider for 7-10pm is worth it."))
        if own and any("Tue" in o or "Thu" in o for o in own):
            o = [x for x in own if "Tue" in x or "Thu" in x][0]
            parts.append(ctx.L(f"{o} ko weeknight match dates ke liye bacha ke rakhein.",
                               f"Save {o} for the weeknight match dates."))
        cta = ctx.L("Main aaj shaam ke liye ek delivery-only Insta story + WhatsApp status draft kar doon? Reply YES.",
                    "Shall I draft a delivery-only Insta story + WhatsApp status for tonight? Reply YES.")
    else:
        if stat:
            parts.append(ctx.L(f"Data point: {stat}.", f"Data point: {stat}."))
        combo = own[0] if own else (ctx.catalog(kinds=("service_at_price", "combo")) or [None])[0]
        cta = ctx.L(f"Weeknight match hai — main ek match-night post{(' (' + combo + ')') if combo else ''} draft kar doon? Reply YES.",
                    f"It's a weeknight match — shall I draft a match-night post{(' (' + combo + ')') if combo else ''}? Reply YES.")
    parts.append(cta)
    return result(ctx, join_sentences(parts), "binary_yes_stop",
                  "IPL trigger interpreted with the category digest (Saturday matches cut covers; weeknights lift them) and the "
                  "merchant's own delivery/dine-in split + review themes — a judgment call, not a generic promo.",
                  [ctx.sal, f"{match} {t}", "Reply YES"])


def h_milestone(ctx: Ctx) -> dict:
    metric = ctx.p.get("metric")
    now_v, ms = ctx.p.get("value_now"), ctx.p.get("milestone_value")
    pos = ctx.review_theme("pos")
    if metric and now_v is not None and ms is not None:
        gap = ms - now_v
        label = humanize(metric).replace("review count", "Google reviews")
        if gap > 0:
            lead = ctx.L(f"{ctx.sal}, {ctx.mname} {num(now_v)} {label} pe hai — {num(ms)} ka milestone sirf {num(gap)} door.",
                         f"{ctx.sal}, {ctx.mname} is at {num(now_v)} {label} — just {num(gap)} short of {num(ms)}.")
        else:
            lead = ctx.L(f"{ctx.sal}, badhai! {ctx.mname} ne {num(ms)} {label} cross kar liye ({num(now_v)}).",
                         f"{ctx.sal}, congrats — {ctx.mname} just crossed {num(ms)} {label} ({num(now_v)}).")
        mid = ""
        if pos:
            mid = ctx.L(f"Aapke {pos.get('occurrences_30d')} recent reviews {humanize(pos.get('theme'))} ki tareef karte hain — wahi customers sabse aasaani se review denge.",
                        f"{pos.get('occurrences_30d')} recent reviews praise {humanize(pos.get('theme'))} — those are the guests most likely to post one.")
        cta = ctx.L("Main ek chhota table-card + WhatsApp line draft kar doon jo happy customers se review maange? Reply YES.",
                    "Shall I draft a small table card + WhatsApp line asking happy customers for a review? Reply YES.") if gap > 0 else \
            ctx.L("Main ek 'thank you' Google post draft kar doon? Reply YES.", "Shall I draft a 'thank you' Google post? Reply YES.")
        body = join_sentences([lead, mid, cta])
    else:
        agg = ctx.m.get("customer_aggregate") or {}
        tot = agg.get("total_unique_ytd") or agg.get("total_active_members")
        if tot and tot >= 100:
            step = 1000 if tot >= 1000 else 100
            mark = (tot // step) * step
            label = ctx.L("customers is saal", "customers this year") if agg.get("total_unique_ytd") else ctx.L("active members", "active members")
            lead = ctx.L(f"{ctx.sal}, milestone: {ctx.mname} ne {num(mark)}+ {label} cross kar liye (abhi {num(tot)}).",
                         f"{ctx.sal}, milestone: {ctx.mname} has crossed {num(mark)}+ {label} ({num(tot)} now).")
        else:
            views = ctx.perf.get("views", 0)
            lead = ctx.L(f"{ctx.sal}, milestone: {ctx.mname} ko 30 din mein {num(views)} Google views mile.",
                         f"{ctx.sal}, milestone: {ctx.mname} got {num(views)} Google views in 30 days.")
        cta = ctx.L("Isse celebrate karte hain — main ek 'thank you {city}' Google post draft kar doon? Reply YES.".replace("{city}", ctx.locality or ctx.city),
                    f"Worth celebrating publicly — shall I draft a 'thank you {ctx.locality or ctx.city}' Google post? Reply YES.")
        body = join_sentences([lead, ctx.L("Social proof ke liye yeh number public mein dikhana kaam karta hai.",
                                           "Numbers like this work as social proof when shown publicly."), cta])
    return result(ctx, body, "binary_yes_stop",
                  "Milestone trigger: exact numbers from payload/merchant data, social-proof framing, one YES.",
                  [ctx.sal, "milestone", "Reply YES"])


def _metric_delta(ctx: Ctx, want: str) -> tuple[Optional[str], Optional[float]]:
    d = ctx.perf.get("delta_7d") or {}
    cands = [(k.replace("_pct", ""), v) for k, v in d.items() if isinstance(v, (int, float))]
    if not cands:
        return None, None
    cands.sort(key=lambda kv: kv[1], reverse=(want == "up"))
    k, v = cands[0]
    if (want == "up" and v <= 0) or (want == "down" and v >= 0):
        return None, None
    return k, v


def h_perf_dip(ctx: Ctx) -> dict:
    metric, delta = ctx.p.get("metric"), ctx.p.get("delta_pct")
    base = ctx.p.get("vs_baseline")
    window = ctx.p.get("window", "7d")
    if not metric or delta is None:
        metric, delta = _metric_delta(ctx, "down")
        window = "7d"
    if not metric:
        return _perf_dip_vs_peer(ctx)
    mlabel = {"calls": "calls", "views": "views", "ctr": "CTR", "directions": "direction requests"}.get(metric, humanize(metric))
    base_txt = ""
    if base:
        base_txt = ctx.L(f" (normal ~{num(base)} se ~{num(round(base * (1 + delta)))} pe)", f" (from a ~{num(base)} baseline to ~{num(round(base * (1 + delta)))})")
    lead = ctx.L(f"{ctx.sal}, {ctx.mname} ki {mlabel} pichhle {window.replace('d', ' din')} mein {pct(delta)} giri hain{base_txt}.",
                 f"{ctx.sal}, {ctx.mname}'s {mlabel} dropped {pct(delta)} over the last {window.replace('d', ' days')}{base_txt}.")
    causes, fix = [], None
    if _g(ctx.m, "identity", "verified") is False:
        causes.append(ctx.L("profile unverified hai", "the profile is unverified"))
    if not ctx.active_offers:
        causes.append(ctx.L("koi active offer live nahi hai", "no offer is live"))
        cat = ctx.catalog(audience="new_user")
        if cat:
            fix = ctx.L(f"Sabse fast fix: catalog ka '{cat[0]}' offer live karna", f"Fastest fix: put the catalog '{cat[0]}' offer live")
    gap = ctx.peer_gap()
    if gap and "vs" in gap:
        causes.append(gap)
    sigs = [s for s in (ctx.m.get("signals") or []) if s.startswith("stale_posts")]
    if sigs:
        dd = sigs[0].split(":")[-1].replace("d", "")
        causes.append(ctx.L(f"last Google post {dd} din purana hai", f"the last Google post is {dd} days old"))
    mid = ""
    if causes:
        mid = ctx.L("Jo cheezein isse seedha affect karti hain: " + ", ".join(causes) + ".",
                    "What's directly dragging it: " + ", ".join(causes) + ".")
    if _g(ctx.m, "subscription", "status") == "expired":
        mid += ctx.L(" Subscription bhi expired hai, isliye profile maintenance ruka hua hai.", " Your subscription has also lapsed, so profile upkeep is paused.")
    if fix:
        cta = ctx.L(f"{fix} — main 2 min mein set kar doon? Reply YES.", f"{fix} — shall I set it up in 2 minutes? Reply YES.")
    else:
        off, own = ctx.best_offer()
        cta = ctx.L(f"Main is hafte ek fresh Google post{(' (' + off + ')') if off and own else ''} + 3 review replies draft kar doon? Reply YES.",
                    f"Shall I draft a fresh Google post{(' (' + off + ')') if off and own else ''} + 3 review replies this week? Reply YES.")
    body = join_sentences([lead, mid, cta])
    return result(ctx, body, "binary_yes_stop",
                  f"Perf dip ({mlabel} {pct(delta)}): loss framing with exact delta, likely causes read from the merchant's own "
                  "state (verification, offers, posts), one concrete fix behind a YES.",
                  [ctx.sal, f"{mlabel} -{pct(delta)}", "Reply YES"])


def _perf_dip_vs_peer(ctx: Ctx) -> dict:
    """Perf-dip trigger with no payload and no negative weekly delta: measure against peers instead."""
    gap = ctx.peer_metric_gap()
    if not gap:
        return h_generic(ctx)
    label, mine, peer, rel = gap
    lead = ctx.L(f"{ctx.sal}, {ctx.mname} ki 30-din {label} {num(mine)} hain — {ctx.locality} jaise metro peers ka average {num(peer)} hai ({pct(rel)} kam).",
                 f"{ctx.sal}, {ctx.mname} logged {num(mine)} {label} in 30 days vs a metro peer average of {num(peer)} ({pct(rel)} behind).")
    mid = []
    if _g(ctx.m, "subscription", "status") == "expired":
        dse = _g(ctx.m, "subscription", "days_since_expiry")
        mid.append(ctx.L(f"Subscription {dse} din se expired hai, isliye posts aur profile updates ruke hue hain." if dse else "Subscription expired hai, isliye posts aur profile updates ruke hue hain.",
                         f"Your subscription lapsed {dse} days ago, so posts and profile updates are paused." if dse else "Your subscription has lapsed, so posts and profile updates are paused."))
    if not ctx.active_offers:
        cat = ctx.catalog(audience="new_user")
        if cat:
            mid.append(ctx.L(f"Koi offer live nahi hai — '{cat[0]}' jaisa service+price offer calls laane ka sabse seedha lever hai.",
                             f"No offer is live — a service+price offer like '{cat[0]}' is the most direct lever for calls."))
    cta = ctx.L("Main offer + ek fresh Google post set up kar doon? Reply YES.", "Shall I set up the offer + a fresh Google post? Reply YES.")
    return result(ctx, join_sentences([lead] + mid + [cta]), "binary_yes_stop",
                  f"Perf dip with no payload detail: anchored on the merchant's biggest gap vs category peers ({label}), plus "
                  "the concrete causes visible in their account.", [ctx.sal, f"{label} {num(mine)} vs {num(peer)}", "Reply YES"])


def h_perf_spike(ctx: Ctx) -> dict:
    metric, delta = ctx.p.get("metric"), ctx.p.get("delta_pct")
    base, driver = ctx.p.get("vs_baseline"), ctx.p.get("likely_driver")
    window = ctx.p.get("window", "7d")
    if not metric or delta is None:
        metric, delta = _metric_delta(ctx, "up")
        window = "7d"
    if not metric:
        return _perf_spike_vs_peer(ctx)
    mlabel = {"calls": "calls", "views": "views", "ctr": "CTR", "directions": "direction requests"}.get(metric, humanize(metric))
    lead = ctx.L(f"{ctx.sal}, achhi khabar: {ctx.mname} ki {mlabel} pichhle {window.replace('d', ' din')} mein {pct(delta)} upar hain"
                 + (f" (baseline {num(base)})" if base else "") + ".",
                 f"{ctx.sal}, good news: {ctx.mname}'s {mlabel} are up {pct(delta)} over the last {window.replace('d', ' days')}"
                 + (f" (baseline {num(base)})" if base else "") + ".")
    why = ""
    if driver:
        why = ctx.L(f"Sabse likely driver: aapka {humanize(driver)}.", f"Most likely driver: your {humanize(driver)}.")
    else:
        d = ctx.perf.get("delta_7d") or {}
        other = [f"{k.replace('_pct', '')} {'+' if v > 0 else '-'}{pct(v)}" for k, v in d.items()
                 if isinstance(v, (int, float)) and k.replace("_pct", "") != metric]
        if other:
            why = ctx.L(f"Saath mein {', '.join(other)}.", f"Alongside: {', '.join(other)}.")
    off, own = ctx.best_offer()
    if driver:
        cta = ctx.L(f"Momentum chalte rehne dete hain — main usi ka follow-up post{(' (' + off + ' ke saath)') if off and own else ''} draft kar doon? Reply YES.",
                    f"Let's ride the momentum — shall I draft a follow-up post{(' with ' + off) if off and own else ''}? Reply YES.")
    elif off and own:
        cta = ctx.L(f"Jab log dekh rahe hain tabhi offer post daalna best hai — main {off} ka post draft kar doon? Reply YES.",
                    f"Best time to post an offer is while people are looking — shall I draft a {off} post? Reply YES.")
    elif off:
        cta = ctx.L(f"Abhi aapka koi offer live nahi hai — main catalog ka '{off}' live karke ek post daal doon? Reply YES.",
                    f"You have no live offer right now — shall I put the catalog '{off}' live with a post? Reply YES.")
    else:
        cta = ctx.L("Main is attention ko capture karne ke liye ek post draft kar doon? Reply YES.",
                    "Shall I draft a post to capture this attention? Reply YES.")
    body = join_sentences([lead, why, cta])
    return result(ctx, body, "binary_yes_stop",
                  f"Perf spike ({mlabel} +{pct(delta)}): positive reinforcement + convert attention into a post while it's hot.",
                  [ctx.sal, f"{mlabel} +{pct(delta)}", "Reply YES"])


def _perf_spike_vs_peer(ctx: Ctx) -> dict:
    lead_ = ctx.peer_metric_lead()
    if not lead_:
        return h_generic(ctx)
    label, mine, peer, rel = lead_
    x = mine / peer
    lead = ctx.L(f"{ctx.sal}, achhi khabar: {ctx.mname} ki 30-din {label} {num(mine)} hain — metro peers ka average {num(peer)} hai"
                 + (f" (~{x:.1f}x)." if x >= 1.5 else f" ({pct(rel)} upar)."),
                 f"{ctx.sal}, good news: {ctx.mname} logged {num(mine)} {label} in 30 days vs a metro peer average of {num(peer)}"
                 + (f" (~{x:.1f}x)." if x >= 1.5 else f" ({pct(rel)} ahead)."))
    off, own = ctx.best_offer()
    if off and own:
        cta = ctx.L(f"Is traffic ko bookings mein badalne ke liye main {off} ka post draft kar doon? Reply YES.",
                    f"Shall I draft a {off} post to turn this traffic into bookings? Reply YES.")
    elif off:
        cta = ctx.L(f"Itne traffic pe koi offer live nahi hai — main catalog ka '{off}' live karke post daal doon? Reply YES.",
                    f"With this much traffic and no live offer — shall I put the catalog '{off}' live with a post? Reply YES.")
    else:
        cta = ctx.L("Main ek post draft kar doon jo is traffic ko calls mein badle? Reply YES.", "Shall I draft a post to turn this traffic into calls? Reply YES.")
    return result(ctx, join_sentences([lead, cta]), "binary_yes_stop",
                  f"Perf-spike trigger without payload detail: anchored on the merchant's lead vs category peers ({label}).",
                  [ctx.sal, f"{label} {num(mine)} vs {num(peer)}", "Reply YES"])


def h_seasonal_perf_dip(ctx: Ctx) -> dict:
    metric, delta = ctx.p.get("metric", "views"), ctx.p.get("delta_pct")
    note = humanize(ctx.p.get("season_note"))
    item = ctx.digest_item(kinds=("seasonal",))
    agg = ctx.m.get("customer_aggregate") or {}
    members = agg.get("total_active_members")
    lead = ctx.L(f"{ctx.sal}, {metric} is hafte {pct(delta)} neeche hain — par ghabraane wali baat nahi, yeh expected seasonal dip hai ({note}).",
                 f"{ctx.sal}, {metric} are down {pct(delta)} this week — but this is the expected seasonal dip ({note}), not a problem.")
    mid = ""
    if item:
        mid = ctx.L(f"{item.get('source')}: {item.get('summary', '').split('. ')[0]}. {item.get('actionable', '')}.",
                    f"{item.get('source')}: {item.get('summary', '').split('. ')[0]}. {item.get('actionable', '')}.")
    focus = ctx.L(f"Abhi focus retention pe — aapke {num(members)} active members." if members else "Abhi focus retention pe.",
                  f"Right now the focus is retention — your {num(members)} active members." if members else "Right now the focus is retention.")
    cta = ctx.L("Main members ke liye ek 4-week summer attendance challenge draft kar doon? Reply YES.",
                "Shall I draft a 4-week summer attendance challenge for members? Reply YES.") if ctx.slug == "gyms" else \
        ctx.L("Main regulars ke liye ek retention WhatsApp draft kar doon? Reply YES.", "Shall I draft a retention WhatsApp for your regulars? Reply YES.")
    body = join_sentences([lead, mid, focus, cta])
    return result(ctx, body, "binary_yes_stop",
                  "Seasonal dip reframed with category data (anxiety pre-emption), shift spend to retention, one YES.",
                  [ctx.sal, f"{metric} -{pct(delta)} seasonal", "Reply YES"])


def h_renewal(ctx: Ctx) -> dict:
    days = ctx.p.get("days_remaining")
    if days is None:
        days = _g(ctx.m, "subscription", "days_remaining")
    plan = ctx.p.get("plan") or _g(ctx.m, "subscription", "plan", default="")
    status = _g(ctx.m, "subscription", "status")
    amt = ctx.p.get("renewal_amount")
    pf = ctx.perf
    val = ctx.L(f"Pichhle 30 din ka hisaab: {num(pf.get('views', 0))} views, {num(pf.get('calls', 0))} calls, {num(pf.get('directions', 0))} direction requests.",
                f"Last 30 days: {num(pf.get('views', 0))} views, {num(pf.get('calls', 0))} calls, {num(pf.get('directions', 0))} direction requests.") if pf else ""
    if status == "expired":
        dse = _g(ctx.m, "subscription", "days_since_expiry")
        lead = ctx.L(f"{ctx.sal}, aapka {plan} plan {dse} din pehle expire ho chuka hai." if dse else f"{ctx.sal}, aapka {plan} plan expire ho chuka hai.",
                     f"{ctx.sal}, your {plan} plan expired {dse} days ago." if dse else f"{ctx.sal}, your {plan} plan has expired.")
        tail = ctx.L("Tab se profile maintenance aur posts ruke hue hain.", "Profile upkeep and posts have been paused since.")
        cta = ctx.L("Reactivation link bhej doon? Reply YES.", "Shall I send the reactivation link? Reply YES.")
    elif status == "trial" or str(plan).lower() == "trial":
        lead = ctx.L(f"{ctx.sal}, aapka trial {days} din mein khatam ho raha hai.", f"{ctx.sal}, your trial ends in {days} days.")
        tail = ctx.L("Trial ke baad bhi yeh visibility chalu rakhne ke liye Pro pe shift karna hoga.", "To keep this visibility after the trial, you'd move to Pro.")
        cta = ctx.L("Pro plan ki details + link bhej doon? Reply YES.", "Shall I send the Pro plan details + link? Reply YES.")
    elif days is not None and days <= 0:
        lead = ctx.L(f"{ctx.sal}, aapka {plan} plan aaj renew hona hai" + (f" ({rupees(amt)})." if amt else "."),
                     f"{ctx.sal}, your {plan} plan is due for renewal today" + (f" ({rupees(amt)})." if amt else "."))
        tail = ctx.L("Aaj renew na hua toh kal se profile maintenance aur posts ruk jayenge.", "If it isn't renewed today, profile upkeep and posts pause from tomorrow.")
        cta = ctx.L("Renewal link abhi bhej doon? Reply YES.", "Shall I send the renewal link now? Reply YES.")
    elif days is not None and days > 45:
        lead = ctx.L(f"{ctx.sal}, aapka {plan} plan {days} din aur active hai — renewal ki koi jaldi nahi, bas ek quick value check.",
                     f"{ctx.sal}, your {plan} plan has {days} days left — no rush on renewal, just a quick value check.")
        tail = ""
        cta = ctx.L("Main aapko har mahine aisa 3-line performance summary bhej diya karun? Reply YES.",
                    "Shall I send you a 3-line performance summary like this every month? Reply YES.")
    else:
        lead = ctx.L(f"{ctx.sal}, aapka {plan} plan {days} din mein renew hona hai" + (f" ({rupees(amt)})." if amt else "."),
                     f"{ctx.sal}, your {plan} plan renews in {days} days" + (f" ({rupees(amt)})." if amt else "."))
        tail = ctx.L("Lapse hone pe profile maintenance aur posts ruk jaate hain.", "If it lapses, profile upkeep and posts pause.")
        cta = ctx.L("Renewal link abhi bhej doon? Reply YES.", "Shall I send the renewal link now? Reply YES.")
    body = join_sentences([lead, val, tail, cta])
    return result(ctx, body, "binary_yes_stop",
                  "Renewal: subscription state-aware (expired / trial / due / far-off), their own 30-day value delivered, single YES.",
                  [ctx.sal, f"{plan} plan", "Reply YES"])


def h_review_theme(ctx: Ctx) -> dict:
    theme = ctx.p.get("theme")
    occ, trend, quote = ctx.p.get("occurrences_30d"), ctx.p.get("trend"), ctx.p.get("common_quote")
    if not theme:
        r = ctx.review_theme("neg") or ctx.review_theme("pos")
        if r:
            theme, occ, quote = r.get("theme"), r.get("occurrences_30d"), r.get("common_quote")
    if not theme:
        body = join_sentences([
            ctx.L(f"{ctx.sal}, aapke Google reviews mein ek naya pattern ubhar raha hai — aur 30 din mein {num(ctx.perf.get('views', 0))} log aapki listing dekh chuke hain, jo reviews padhte hi decide karte hain.",
                  f"{ctx.sal}, a new pattern is emerging in your Google reviews — and {num(ctx.perf.get('views', 0))} people viewed your listing in 30 days, reading those reviews before they decide."),
            ctx.L("Pattern-level replies se rating protect hoti hai aur future customers ko dikhta hai ki aap sunte hain.",
                  "Replying at the pattern level protects your rating and shows future customers you listen."),
            ctx.L("Main pichhle 30 din ke reviews ka 3-line summary + reply drafts bhej doon? Reply YES.",
                  "Shall I send a 3-line summary of last 30 days' reviews + reply drafts? Reply YES."),
        ])
        return result(ctx, body, "binary_yes_stop", "Review-theme trigger without detail: offer summary + replies.", [ctx.sal])
    neg = any(w in str(theme) for w in ("late", "wait", "rude", "dirty", "cold", "crowd", "delay", "busy"))
    lead = ctx.L(f"{ctx.sal}, reviews mein ek pattern: 30 din mein {occ} reviews '{humanize(theme)}' ke baare mein hain"
                 + (", aur trend badh raha hai" if trend == "rising" else "") + ".",
                 f"{ctx.sal}, a pattern in your reviews: {occ} in 30 days mention '{humanize(theme)}'"
                 + (", and it's rising" if trend == "rising" else "") + ".")
    q = ctx.L(f"Ek customer ke words: \"{quote}\".", f"One customer put it as: \"{quote}\".") if quote else ""
    if neg:
        cta = ctx.L("Main ek polite public reply template + ek operational fix suggestion draft kar doon? Reply YES.",
                    "Shall I draft a polite public reply template + one operational fix? Reply YES.")
    else:
        cta = ctx.L("Yeh praise ek Google post mein badalte hain — main draft kar doon? Reply YES.",
                    "Let's turn this praise into a Google post — shall I draft it? Reply YES.")
    body = join_sentences([lead, q, cta])
    return result(ctx, body, "binary_yes_stop",
                  "Review theme from payload with count + verbatim quote; fix/reply offered behind one YES.",
                  [ctx.sal, humanize(theme), "Reply YES"])


def h_winback_eligible(ctx: Ctx) -> dict:
    days = ctx.p.get("days_since_expiry") or _g(ctx.m, "subscription", "days_since_expiry")
    dip = ctx.p.get("perf_dip_pct")
    lapsed_new = ctx.p.get("lapsed_customers_added_since_expiry")
    parts = [ctx.L(f"{ctx.sal}, subscription expire hue {days} din ho gaye.", f"{ctx.sal}, it's been {days} days since your subscription expired.")]
    facts = []
    if dip:
        facts.append(ctx.L(f"tab se performance {pct(dip)} neeche hai", f"performance is down {pct(dip)} since then"))
    if lapsed_new:
        facts.append(ctx.L(f"{num(lapsed_new)} aur customers lapsed list mein jud gaye", f"{num(lapsed_new)} more customers have slipped into lapsed"))
    if facts:
        parts.append(ctx.L("Is beech " + " aur ".join(facts) + ".", "Meanwhile " + " and ".join(facts) + "."))
    parts.append(ctx.L(f"Restart karte hi pehla kaam: un {num(lapsed_new)} customers ke liye winback message." if lapsed_new else "Restart karte hi pehla kaam: profile refresh + ek fresh post.",
                       f"First thing on restart: a winback message to those {num(lapsed_new)} customers." if lapsed_new else "First thing on restart: profile refresh + a fresh post."))
    parts.append(ctx.L("Reactivation link bhej doon? Reply YES.", "Shall I send the reactivation link? Reply YES."))
    return result(ctx, join_sentences(parts), "binary_yes_stop",
                  "Winback of a lapsed subscriber: quantified loss since expiry + concrete first action.",
                  [ctx.sal, f"{days} days since expiry", "Reply YES"])


def h_supply_alert(ctx: Ctx) -> dict:
    mol, batches, mfr = ctx.p.get("molecule"), ctx.p.get("affected_batches") or [], ctx.p.get("manufacturer")
    item = ctx.digest_item(ctx.p.get("alert_id"), kinds=("alert", "supply"))
    agg = ctx.m.get("customer_aggregate") or {}
    chronic = agg.get("chronic_rx_count")
    lead = ctx.L(f"{ctx.sal}, urgent: {mol} ke {len(batches)} batches ({', '.join(batches)}) par voluntary recall" + (f" — {mfr}" if mfr else "") + ".",
                 f"{ctx.sal}, urgent: voluntary recall on {len(batches)} {mol} batches ({', '.join(batches)})" + (f" by {mfr}" if mfr else "") + ".")
    detail = ""
    if item:
        detail = f"{item.get('source')}: {item.get('summary', '')}"
    roster = ctx.L(f"Aapke {num(chronic)} chronic-Rx customers mein se jinko yeh batches gaye, unhe inform karna hoga." if chronic else "",
                   f"Among your {num(chronic)} chronic-Rx customers, those dispensed these batches need to be informed." if chronic else "")
    cta = ctx.L("Main dispensing records se affected list filter karke unka WhatsApp note + replacement-pickup steps draft kar doon? Reply YES.",
                "Shall I filter the affected list from dispensing records and draft their WhatsApp note + replacement steps? Reply YES.")
    body = join_sentences([lead, detail, roster, cta])
    return result(ctx, body, "binary_yes_stop",
                  "Supply recall: batch numbers + source, no invented affected-count; end-to-end workflow offered.",
                  [ctx.sal, f"{mol} recall {', '.join(batches)}", "Reply YES"])


def h_category_seasonal(ctx: Ctx) -> dict:
    trends = ctx.p.get("trends") or []
    ups, downs = [], []
    for tr in trends:
        m = re.match(r"(.+?)_demand_([+-]\d+)", str(tr))
        if m:
            name, v = m.group(1).replace("_", " "), int(m.group(2))
            (ups if v > 0 else downs).append(f"{name} {'+' if v > 0 else ''}{v}%")
    season = humanize(ctx.p.get("season")).replace(" 2026", "")
    item = ctx.digest_item(kinds=("seasonal",))
    lead = ctx.L(f"{ctx.sal}, {season} demand shift shuru: " + ", ".join(ups) + (f"; jabki " + ", ".join(downs) if downs else "") + ".",
                 f"{ctx.sal}, the {season} demand shift is here: " + ", ".join(ups) + (f"; while " + ", ".join(downs) if downs else "") + ".")
    src = ctx.L(f"(Source: {item.get('source')}.)", f"(Source: {item.get('source')}.)") if item else ""
    act = ctx.L(f"Shelf action: {item.get('actionable')}." if item and item.get("actionable") else "",
                f"Shelf action: {item.get('actionable')}." if item and item.get("actionable") else "")
    cta = ctx.L("Main ek 'summer essentials' Google post + counter poster text draft kar doon? Reply YES.",
                "Shall I draft a 'summer essentials' Google post + counter poster text? Reply YES.")
    body = join_sentences([lead, src, act, cta])
    return result(ctx, body, "binary_yes_stop",
                  "Seasonal category shift with exact demand deltas from the trigger and shelf action from the digest.",
                  [ctx.sal, season, "Reply YES"])


def h_active_planning(ctx: Ctx) -> dict:
    topic = humanize(ctx.p.get("intent_topic"))
    last = ctx.p.get("merchant_last_message")
    hist = ctx.m.get("conversation_history") or []
    prior = " ".join(h.get("body", "") for h in hist if h.get("from") == "vera")
    off, own = ctx.best_offer()
    t = topic.lower()
    if "thali" in t or "corporate" in t:
        price = None
        mm = re.search(r"₹\s?([\d,]+)", off or "")
        if mm:
            price = int(mm.group(1).replace(",", ""))
        orders = re.search(r"(\d+)\s*orders/day", prior)
        lines = [ctx.L(f"{ctx.sal}, yeh raha starter version — edit kar lijiye:", f"{ctx.sal}, here's a starter version — edit freely:"),
                 f"*{ctx.mname} Corporate Thali — {ctx.locality} offices*"]
        if price:
            t1, t2, t3 = price - 15, price - 25, price - 35
            lines += [f"• 10-24 thalis: ₹{t1} each (retail ₹{price})",
                      f"• 25-49 thalis: ₹{t2} each",
                      f"• 50+: ₹{t3} each + free delivery"]
        lines.append(ctx.L("• Order pichhle din 5pm tak WhatsApp pe; delivery 12:30-1:30pm",
                           "• Order on WhatsApp by 5pm the day before; delivery 12:30-1:30pm"))
        if orders:
            lines.append(ctx.L(f"Aapka weekday thali already ~{orders.group(1)} orders/day kar raha hai, toh kitchen capacity ka pattern pata hai.",
                               f"Your weekday thali already does ~{orders.group(1)} orders/day, so the kitchen rhythm is proven."))
        lines.append(ctx.L("Next step: main ek 3-line WhatsApp pitch + GBP post bana deti hoon jo aap nearby offices ko bhej saken. Reply YES aur main bhej deti hoon.",
                           "Next step: I'll write a 3-line WhatsApp pitch + GBP post you can send to nearby offices. Reply YES and it's yours."))
        body = "\n".join(lines)
    elif "kids" in t or "yoga" in t or "camp" in t:
        weeks = re.search(r"(\d+)-week", prior)
        cpw = re.search(r"(\d+) classes/week", prior)
        age = re.search(r"age (\d+-\d+)", prior)
        price = re.search(r"₹\s?([\d,]+)", prior)
        lines = [ctx.L(f"{ctx.sal}, kids yoga program ka draft structure — jo humne discuss kiya tha usi pe based:",
                       f"{ctx.sal}, here's the kids yoga program draft — built on what we discussed:"),
                 f"*{ctx.mname} — Kids Summer Yoga Camp*",
                 f"• {weeks.group(1) if weeks else 4} weeks, {cpw.group(1) if cpw else 3} classes/week, 45 min",
                 f"• Age {age.group(1) if age else '7-12'}, small batches (max 10)",
                 ctx.L("• Week 1 basics + breathing, Week 2 balance poses, Week 3 partner yoga, Week 4 parents' demo day",
                       "• Week 1 basics + breathing, Week 2 balance poses, Week 3 partner yoga, Week 4 parents' demo day")]
        if price:
            lines.append(f"• Fee: ₹{price.group(1)}")
        if own and off:
            lines.append(ctx.L(f"• Parents ke liye cross-sell: {off}", f"• Cross-sell for parents: {off}"))
        lines.append(ctx.L("Next step: main iska GBP post + Insta carousel text bana deti hoon. Reply YES aur 10 min mein ready.",
                           "Next step: I'll create the GBP post + Insta carousel copy. Reply YES and it's ready in 10 minutes."))
        body = "\n".join(lines)
    else:
        body = join_sentences([
            ctx.L(f"{ctx.sal}, '{topic}' pe aapka plan aage badhate hain." + (f" Aapne kaha tha: \"{last}\"." if last else ""),
                  f"{ctx.sal}, let's move your '{topic}' plan forward." + (f" You said: \"{last}\"." if last else "")),
            ctx.L(f"Main ek 1-page draft (format, pricing{(' — ' + off + ' ko base maan ke') if off and own else ''}, launch post) bana deti hoon.",
                  f"I'll put together a 1-page draft (format, pricing{(' anchored on ' + off) if off and own else ''}, launch post)."),
            ctx.L("Reply YES aur draft aaj hi aapke paas.", "Reply YES and you'll have the draft today."),
        ])
    return result(ctx, body, "binary_yes_stop",
                  f"Merchant already expressed intent ('{last}') on {topic}: switch straight to action mode with a concrete, "
                  "editable draft built from their own offer/history — no re-qualifying.",
                  [ctx.sal, topic, "Reply YES"])


# --------------------------------------------------------------------------------------
# Customer-facing handlers (send_as = merchant_on_behalf)
# --------------------------------------------------------------------------------------

def _since_visit_phrase(ctx: Ctx) -> tuple[str, Optional[int]]:
    lv = _g(ctx.c, "relationship", "last_visit")
    d = ctx.days_since(lv)
    if d is None or d < 0:
        return "", None
    if d >= 60:
        months = round(d / 30)
        return ctx.CL(f"{months} mahine", f"{months} months"), d
    if d >= 14:
        weeks = round(d / 7)
        return ctx.CL(f"{weeks} hafte", f"{weeks} weeks"), d
    return ctx.CL(f"{d} din", f"{d} days"), d


def _cust_offer(ctx: Ctx, hint: str = "") -> Optional[str]:
    act = ctx.active_offers
    for o in act:
        if hint and hint.lower() in o.lower():
            return o
    for o in act:
        if "@" in o or "free" in o.lower():
            return o
    return act[0] if act else None


SERVICE_NOUN = {
    "dentists": ("regular dental check-up", "regular dental check-up"),
    "salons": ("regular grooming appointment", "regular grooming appointment"),
    "gyms": ("practice routine", "practice routine"),
    "restaurants": ("favourite table", "favourite table"),
    "pharmacies": ("regular refill", "regular refill"),
}


def _svc_label(raw: Any) -> str:
    s = humanize(raw)
    s = re.sub(r"^(\d+) (month|week|day)", r"\1-\2", s)
    return s


def h_recall_due(ctx: Ctx) -> dict:
    svc = _svc_label(ctx.p.get("service_due")) or ctx.CL(*SERVICE_NOUN.get(ctx.slug, ("regular visit", "regular visit")))
    slots = ctx.p.get("available_slots") or []
    last_svc, due = ctx.p.get("last_service_date"), ctx.p.get("due_date")
    since, _ = _since_visit_phrase(ctx)
    hint = "clean" if "clean" in svc else ""
    off = _cust_offer(ctx, hint)
    pref = _g(ctx.c, "preferences", "preferred_slots")
    emoji = {"dentists": " 🦷", "gyms": " 🧘" if "yoga" in ctx.mname.lower() else " 💪", "salons": " ✨"}.get(ctx.slug, "")
    lines = [f"{ctx.cgreet}, {ctx.from_line}{emoji}."]
    if last_svc and due:
        lines.append(ctx.CL(f"Aapki last visit {nice_date(last_svc)} ko thi, toh {svc} {nice_date(due)} ko due hai.",
                            f"Your last visit was on {nice_date(last_svc)}, so your {svc} is due on {nice_date(due)}."))
    elif since:
        if ctx.slug == "gyms":
            lines.append(ctx.CL(f"Aapki last class ko {since} ho gaye — {svc} wapas shuru karne ka achha time hai.",
                                f"It's been {since} since your last class — a good time to restart your {svc}."))
        else:
            lines.append(ctx.CL(f"Aapki last visit ko {since} ho gaye — {svc} ka time aa gaya hai.",
                                f"It's been {since} since your last visit — your {svc} is due."))
    else:
        lines.append(ctx.CL(f"Aapka {svc} due hai.", f"Your {svc} is due."))
    if off:
        lines.append(ctx.CL(f"{off} abhi bhi available hai.", f"{off} is still available."))
    if len(slots) >= 2:
        lines.append(ctx.CL(f"Aapke liye 2 slots rakhe hain: 1) {slots[0].get('label')} ya 2) {slots[1].get('label')}"
                            + (" — dono weekday evening, jaisa aapko suit karta hai." if pref == "weekday_evening" else "."),
                            f"Two slots held for you: 1) {slots[0].get('label')} or 2) {slots[1].get('label')}"
                            + (" — both weekday evenings, as you prefer." if pref == "weekday_evening" else ".")))
        lines.append(ctx.CL("Reply 1 ya 2 — ya apna convenient time bata dijiye.", "Reply 1 or 2 — or tell us a time that suits you."))
        cta = "multi_choice_slot"
    elif len(slots) == 1:
        lines.append(ctx.CL(f"{slots[0].get('label')} ka slot aapke liye hold kiya hai. Reply YES to confirm.",
                            f"We've held {slots[0].get('label')} for you. Reply YES to confirm."))
        cta = "binary_yes_stop"
    else:
        lines.append(ctx.CL("Is hafte ka slot book karein? Reply YES, hum time confirm kar denge.",
                            "Shall we book you in this week? Reply YES and we'll confirm a time."))
        cta = "binary_yes_stop"
    return result(ctx, join_sentences(lines), cta,
                  f"Customer recall ({svc}) on the merchant's behalf: name + language pref, real last-visit/due dates, the "
                  "merchant's real offer and slots; easy reply.",
                  [ctx.cname, ctx.mname, svc], send_as="merchant_on_behalf")


APPT = {"restaurants": ("table reservation", "table reservation"), "gyms": ("session", "session"),
        "pharmacies": ("pickup", "pickup"), "dentists": ("appointment", "appointment"), "salons": ("appointment", "appointment")}


def h_appointment_tomorrow(ctx: Ctx) -> dict:
    slot = ctx.p.get("slot_label") or ctx.p.get("appointment_label") or nice_time(ctx.p.get("appointment_iso"))
    svc = humanize(ctx.p.get("service"))
    noun = APPT.get(ctx.slug, ("appointment", "appointment"))[0]
    lines = [f"{ctx.cgreet}, {ctx.from_line}.",
             ctx.CL(f"Kal aapka {noun} hai" + (f" — {svc}" if svc else "") + (f", {slot}" if slot else "") + ". Hum aapka intezaar karenge!",
                    f"A quick reminder: your {noun} is tomorrow" + (f" — {svc}" if svc else "") + (f" at {slot}" if slot else "") + ". See you then!")]
    if ctx.locality:
        lines.append(ctx.CL(f"Address: {ctx.mname}, {ctx.locality}.", f"Address: {ctx.mname}, {ctx.locality}."))
    lines.append(ctx.CL("Reply YES to confirm, ya time badalna ho toh bata dijiye.",
                        "Reply YES to confirm, or let us know if you need to reschedule."))
    return result(ctx, join_sentences(lines), "binary_yes_stop",
                  f"{noun.capitalize()} reminder on the merchant's behalf: no invented time/service (only what the trigger carries), "
                  "language pref honoured, confirm-or-reschedule in one reply.",
                  [ctx.cname, ctx.mname, "tomorrow"], send_as="merchant_on_behalf")


def h_chronic_refill(ctx: Ctx) -> dict:
    mols = ctx.p.get("molecule_list") or []
    runs = ctx.p.get("stock_runs_out_iso")
    saved = ctx.p.get("delivery_address_saved")
    senior = bool(_g(ctx.c, "identity", "senior_citizen"))
    via_son = "son" in str(_g(ctx.c, "preferences", "channel", default=""))
    if not mols:
        # Placeholder trigger with no medicine detail — keep it a generic, honest follow-up.
        since, _ = _since_visit_phrase(ctx)
        svc_word = {"dentists": ctx.CL("follow-up check", "follow-up check"),
                    "pharmacies": ctx.CL("regular medicines ka refill", "regular medicine refill"),
                    "gyms": ctx.CL("next progress check-in", "next progress check-in"),
                    "salons": ctx.CL("regular touch-up", "regular touch-up"),
                    "restaurants": ctx.CL("regular order", "regular order")}.get(ctx.slug, ctx.CL("regular follow-up", "regular follow-up"))
        body = join_sentences([
            ctx.CL(f"{ctx.cgreet}, {ctx.from_line}.", f"{ctx.cgreet}, {ctx.from_line}."),
            ctx.CL(f"Aapka {svc_word} due hai" + (f" — last visit {since} pehle thi." if since else "."),
                   f"Your {svc_word} is due" + (f" — your last visit was {since} ago." if since else ".")),
            ctx.CL("Is hafte ka time book kar dein? Reply YES, hum slot confirm kar denge.",
                   "Shall we book you in this week? Reply YES and we'll confirm a slot."),
        ])
        return result(ctx, body, "binary_yes_stop",
                      "Refill/follow-up due without item detail: honest reminder, no invented medicines or prices.",
                      [ctx.cname, ctx.mname], send_as="merchant_on_behalf")
    name = ctx.cname
    who = f"{name.replace('Mr. ', '')} ji" if name.startswith("Mr.") else name
    offers = ctx.active_offers
    perks = []
    for o in offers:
        lo = o.lower()
        if "senior" in lo and senior:
            perks.append(o)
        elif "delivery" in lo:
            perks.append(o)
    greet = "Namaste" if (ctx.clang in ("hi", "mix") or senior) else "Hi"
    lines = [ctx.CL(f"{greet} — {ctx.mname}, {ctx.locality} se.", f"{greet} — {ctx.mname}, {ctx.locality} here.")]
    lines.append(ctx.CL(f"{who} ki {len(mols)} regular medicines ({', '.join(mols)}) {nice_date(runs)} tak khatam ho jayengi.",
                        f"{who}'s {len(mols)} regular medicines ({', '.join(mols)}) will run out by {nice_date(runs)}."))
    lines.append(ctx.CL("Same dose, same pack ready kar dete hain.", "We can keep the same dose and pack ready."))
    if perks:
        lines.append(ctx.CL("Aapke liye laagu: " + "; ".join(perks) + ".", "Applicable for you: " + "; ".join(perks) + "."))
    if saved:
        lines.append(ctx.CL("Saved address pe delivery ho jayegi.", "Delivery goes to your saved address."))
    lines.append(ctx.CL("Reply CONFIRM to dispatch — dose mein koi badlaav ho toh pehle bata dijiye.",
                        "Reply CONFIRM to dispatch — and tell us first if the dosage has changed."))
    return result(ctx, join_sentences(lines), "binary_yes_stop",
                  "Chronic refill on the pharmacy's behalf: exact molecules + run-out date, merchant's real perks (senior / "
                  "free delivery), respectful address via family channel, single CONFIRM.",
                  [who, ", ".join(mols), nice_date(runs)], send_as="merchant_on_behalf")


def h_customer_lapsed(ctx: Ctx) -> dict:
    days = ctx.p.get("days_since_last_visit")
    focus = humanize(ctx.p.get("previous_focus") or _g(ctx.c, "preferences", "training_focus"))
    months = ctx.p.get("previous_membership_months")
    if days:
        since = ctx.CL(f"lagbhag {round(days / 7)} hafte", f"about {round(days / 7)} weeks")
    else:
        since, _ = _since_visit_phrase(ctx)
    off = _cust_offer(ctx)
    visits = _g(ctx.c, "relationship", "visits_total")
    owner = f"Dr. {ctx.first}" if ctx.slug == "dentists" else ctx.first
    lines = [ctx.CL(f"{ctx.cgreet} 👋 {owner}, {ctx.mname} se.", f"{ctx.cgreet} 👋 {owner} from {ctx.mname} here.")]
    if since:
        if ctx.slug == "gyms":
            lines.append(ctx.CL(f"Aapko aaye {since} ho gaye — ho jaata hai, koi baat nahi.", f"It's been {since} since your last visit — it happens, no judgment."))
        else:
            lines.append(ctx.CL(f"Aapko aaye {since} ho gaye.", f"It's been {since} since your last visit."))
    if focus and months:
        lines.append(ctx.CL(f"Aapne {months} mahine {focus} pe kaam kiya tha — woh progress wapas pakadna mushkil nahi.",
                            f"You put in {months} months on {focus} — picking that back up is easier than starting over."))
    elif visits and visits > 1:
        lines.append(ctx.CL(f"Aap {visits} baar aa chuke hain — aapki history humare paas hai, toh shuru se kuch samjhana nahi padega.",
                            f"You've been in {visits} times — we have your history, so no starting from scratch."))
    if off:
        lines.append(ctx.CL(f"Abhi chal raha hai: {off}.", f"Running now: {off}."))
    pref = _g(ctx.c, "preferences", "preferred_slots")
    slot_txt = ctx.CL(" weekday evening ka", " a weekday-evening") if pref == "weekday_evening" else ""
    if ctx.slug == "pharmacies":
        cta = ctx.CL("Koi medicine reorder karni ho toh list bhej dijiye — hum ghar pe deliver kar denge. Reply YES to start.",
                     "Need anything reordered? Send the list and we'll deliver to your door. Reply YES to start.")
    elif ctx.slug == "restaurants":
        cta = ctx.CL("Is weekend aapke liye table rakhein? Reply YES.", "Shall we save you a table this weekend? Reply YES.")
    elif ctx.slug == "dentists":
        cta = ctx.CL("Routine check-up ke liye is hafte slot hold kar dein? Reply YES — koi commitment nahi.",
                     "Shall we hold a routine check-up slot for you this week? Reply YES — no commitment.")
    else:
        cta = ctx.CL(f"Is hafte{slot_txt} slot hold kar dein? Reply YES — koi commitment nahi.",
                     f"Shall we hold{slot_txt or ' a'} slot for you this week? Reply YES — no commitment.")
    lines.append(cta)
    return result(ctx, join_sentences(lines), "binary_yes_stop",
                  "Lapsed-customer winback on the merchant's behalf: warm, no-guilt, references their real history/goal and "
                  "the merchant's live offer; category-appropriate single YES.",
                  [ctx.cname, ctx.mname, since], send_as="merchant_on_behalf")


TRIAL_NOUN = {"gyms": ("trial class", "next session"), "salons": ("first visit", "next appointment"),
              "dentists": ("first consultation", "next appointment"), "restaurants": ("first visit", "next visit"),
              "pharmacies": ("first visit", "next refill")}


def h_trial_followup(ctx: Ctx) -> dict:
    td = ctx.p.get("trial_date")
    opts = ctx.p.get("next_session_options") or []
    off = _cust_offer(ctx)
    first, nxt = TRIAL_NOUN.get(ctx.slug, ("first visit", "next visit"))
    lines = [f"{ctx.cgreet}, {ctx.from_line}.",
             ctx.CL(f"{nice_date(td)} ki {first} kaisi rahi?" if td else f"Aapki {first} kaisi rahi?",
                    f"Hope you enjoyed your {first} on {nice_date(td)}!" if td else f"Hope you enjoyed your {first}!")]
    if off:
        lines.append(ctx.CL(f"Continue karne ke liye: {off}.", f"To continue: {off}."))
    if opts:
        lines.append(ctx.CL(f"{nxt.capitalize()}: {opts[0].get('label')} — aapke liye hold karein? Reply YES.",
                            f"{nxt.capitalize()}: {opts[0].get('label')} — shall we hold it for you? Reply YES."))
    else:
        lines.append(ctx.CL(f"Is hafte {nxt} book karein? Reply YES.", f"Shall we book your {nxt} this week? Reply YES."))
    return result(ctx, join_sentences(lines), "binary_yes_stop",
                  "Trial follow-up: references the actual trial date + real next slot when present; single YES.",
                  [ctx.cname, ctx.mname], send_as="merchant_on_behalf")


def h_wedding_followup(ctx: Ctx) -> dict:
    wd, days = ctx.p.get("wedding_date"), ctx.p.get("days_to_wedding")
    trial = ctx.p.get("trial_completed")
    step = re.sub(r"(\d+)\s?day", r"\1-day", humanize(ctx.p.get("next_step_window_open")))
    lines = [ctx.CL(f"{ctx.cgreet} 💍 {ctx.first}, {ctx.mname} se.", f"{ctx.cgreet} 💍 {ctx.first} from {ctx.mname} here."),
             ctx.CL(f"{nice_date(trial)} ke bridal trial ke baad ab next step ka time hai — shaadi ({nice_date(wd)}) mein {days} din baaki.",
                    f"Since your bridal trial on {nice_date(trial)}, the next step is due — {days} days to the wedding on {nice_date(wd)}.")]
    if step:
        lines.append(ctx.CL(f"Ab {step} shuru karne ka sahi window hai.", f"Now is the right window to start the {step}."))
    lines.append(ctx.CL("Pehla session agle hafte book kar dein? Reply YES.", "Shall we book your first session next week? Reply YES."))
    return result(ctx, join_sentences(lines), "binary_yes_stop",
                  "Bridal follow-up: wedding date + days-to-go + trial date from payload; no invented package price.",
                  [ctx.cname, ctx.mname], send_as="merchant_on_behalf")


# --------------------------------------------------------------------------------------
# Extra external kinds mentioned in the brief + generic fallback
# --------------------------------------------------------------------------------------

def h_weather(ctx: Ctx) -> dict:
    temp = ctx.p.get("temp_c") or ctx.p.get("temperature_c") or ctx.p.get("temp")
    off, own = ctx.best_offer()
    hook = ctx.L(f"aaj {ctx.city} mein {temp}°C" if temp else f"aaj {ctx.city} mein heatwave alert", f"{temp}°C in {ctx.city} today" if temp else f"heatwave alert in {ctx.city} today")
    adv = {"restaurants": ctx.L("Dopahar ki footfall girti hai, delivery aur cold beverages chadhte hain.", "Afternoon footfall drops while delivery and cold drinks rise."),
           "pharmacies": ctx.L("ORS, sunscreen aur electrolyte demand turant badhti hai — counter pe aage rakhein.", "ORS, sunscreen and electrolytes spike immediately — move them to the counter."),
           "gyms": ctx.L("Afternoon sessions khaali rehte hain; early-morning aur late-evening slots push karein.", "Afternoon sessions empty out; push early-morning and late-evening slots."),
           "salons": ctx.L("Walk-ins shaam ko shift hote hain; cooling facial / hair spa demand badhti hai.", "Walk-ins shift to evenings; cooling facials and hair spas pick up."),
           "dentists": ctx.L("Afternoon appointments miss hote hain — evening slots promote karein.", "Afternoon no-shows rise — promote evening slots.")}.get(ctx.slug, "")
    body = join_sentences([ctx.L(f"{ctx.sal}, {hook}.", f"{ctx.sal}, {hook}."), adv,
                           ctx.L(f"Main ek 'beat the heat' post draft kar doon{(' — ' + off + ' ke saath') if off and own else ''}? Reply YES.",
                                 f"Shall I draft a 'beat the heat' post{(' featuring ' + off) if off and own else ''}? Reply YES.")])
    return result(ctx, body, "binary_yes_stop", "Weather trigger translated into a category-specific operational nudge.",
                  [ctx.sal, hook, "Reply YES"])


def h_trend(ctx: Ctx) -> dict:
    q = ctx.p.get("query")
    delta = ctx.p.get("delta_yoy")
    if not q:
        tr = ctx.top_trend()
        if tr:
            q, delta = tr.get("query"), tr.get("delta_yoy")
    if not q:
        return h_generic(ctx)
    off, own = ctx.best_offer()
    body = join_sentences([
        ctx.L(f"{ctx.sal}, '{q}' searches {pct(delta)} YoY upar hain.", f"{ctx.sal}, '{q}' searches are up {pct(delta)} YoY."),
        ctx.L(f"{ctx.locality} mein jo is demand ko pehle capture karega, wahi calls lega.", f"Whoever captures this demand first in {ctx.locality} gets the calls."),
        ctx.L(f"Main GBP description + ek post update kar doon jo isse target kare{(' (' + off + ')') if off and own else ''}? Reply YES.",
              f"Shall I update your GBP description + a post to target it{(' (' + off + ')') if off and own else ''}? Reply YES."),
    ])
    return result(ctx, body, "binary_yes_stop", "Category trend movement with exact YoY delta; listing update offered.",
                  [ctx.sal, q, "Reply YES"])


def h_local_news(ctx: Ctx) -> dict:
    head = ctx.p.get("headline") or ctx.p.get("title") or ctx.p.get("event") or humanize(ctx.p.get("topic"))
    if not head:
        return h_generic(ctx)
    area = ctx.p.get("area") or ctx.p.get("locality") or ctx.locality
    when = nice_date(ctx.p.get("date") or ctx.p.get("starts_at")) if (ctx.p.get("date") or ctx.p.get("starts_at")) else ""
    impact = {"restaurants": ctx.L("aise din footfall aur delivery pattern dono badalte hain", "days like this shift both footfall and delivery"),
              "salons": ctx.L("appointments reschedule hote hain — waitlist ready rakhein", "appointments get rescheduled — keep a waitlist ready"),
              "gyms": ctx.L("class attendance pe seedha asar padta hai", "class attendance takes a direct hit"),
              "pharmacies": ctx.L("emergency aur home-delivery demand badhti hai", "emergency and home-delivery demand rises"),
              "dentists": ctx.L("appointments miss hone ke chances badhte hain", "no-shows tend to rise")}.get(ctx.slug, "")
    off, own = ctx.best_offer()
    body = join_sentences([
        ctx.L(f"{ctx.sal}, local update: {head}" + (f" ({area}" + (f", {when}" if when else "") + ")" if area else "") + ".",
              f"{ctx.sal}, local update: {head}" + (f" ({area}" + (f", {when}" if when else "") + ")" if area else "") + "."),
        (impact[0].upper() + impact[1:] + ".") if impact else "",
        ctx.L(f"Main customers ke liye ek short heads-up post draft kar doon{(' — ' + off + ' ke saath') if off and own else ''}? Reply YES.",
              f"Shall I draft a short heads-up post for customers{(' featuring ' + off) if off and own else ''}? Reply YES."),
    ])
    return result(ctx, body, "binary_yes_stop", "Local news event mapped to a category-specific operational impact; one YES.",
                  [ctx.sal, head, "Reply YES"])


def h_generic(ctx: Ctx) -> dict:
    """Fallback for unknown kinds: surface the trigger's own facts + one merchant anchor."""
    kind = humanize(ctx.kind)
    facts = []
    for k, v in (ctx.p or {}).items():
        if k in ("placeholder", "merchant_id", "customer_id", "category") or v in (None, "", [], {}):
            continue
        if isinstance(v, (str, int, float)) and len(str(v)) < 80:
            facts.append(f"{humanize(k)}: {v}")
        if len(facts) >= 3:
            break
    if ctx.c:
        since, _ = _since_visit_phrase(ctx)
        off = _cust_offer(ctx)
        body = join_sentences([
            ctx.CL(f"{ctx.cgreet}, {ctx.from_line}.", f"{ctx.cgreet}, {ctx.from_line}."),
            ctx.CL(f"Aapki last visit ko {since} ho gaye." if since else "", f"It's been {since} since your last visit." if since else ""),
            ctx.CL(f"Abhi chal raha hai: {off}." if off else "", f"Running now: {off}." if off else ""),
            ctx.CL("Is hafte slot book karein? Reply YES.", "Shall we book a slot this week? Reply YES."),
        ])
        return result(ctx, body, "binary_yes_stop", f"Customer-facing {kind}: honest reminder from real relationship data.",
                      [ctx.cname, ctx.mname], send_as="merchant_on_behalf")
    anchor = ctx.peer_gap()
    if not anchor and ctx.perf.get("views"):
        anchor = ctx.L(f"aapki listing ko 30 din mein {num(ctx.perf['views'])} views aur {num(ctx.perf.get('calls', 0))} calls mile",
                       f"your listing had {num(ctx.perf['views'])} views and {num(ctx.perf.get('calls', 0))} calls in 30 days")
    off, own = ctx.best_offer()
    gap = ctx.peer_metric_gap()
    if gap and not anchor:
        anchor = ctx.L(f"aapki 30-din {gap[0]} {num(gap[1])} hain vs peer avg {num(gap[2])}",
                       f"your 30-day {gap[0]} are {num(gap[1])} vs a peer avg of {num(gap[2])}")
    body = join_sentences([
        ctx.L(f"{ctx.sal}, ek {kind} signal aaya hai" + (f" — {'; '.join(facts)}." if facts else "."),
              f"{ctx.sal}, a {kind} signal just came in" + (f" — {'; '.join(facts)}." if facts else ".")),
        ctx.L(f"Aapke account ke hisaab se: {anchor}." if anchor else "", f"For your listing: {anchor}." if anchor else ""),
        ctx.L(f"Main iska seedha action — ek Google post{(' (' + off + ')') if off and own else ''} — draft kar doon? Reply YES.",
              f"Shall I turn this into one concrete action — a Google post{(' featuring ' + off) if off and own else ''}? Reply YES."),
    ])
    return result(ctx, body, "binary_yes_stop", f"Unknown trigger kind '{kind}': surfaced payload facts + one merchant anchor.",
                  [ctx.sal, kind, "Reply YES"])


HANDLERS: dict[str, Callable[[Ctx], dict]] = {
    "research_digest": h_research_digest,
    "category_research_digest_release": h_research_digest,
    "research_digest_release": h_research_digest,
    "regulation_change": h_regulation_change,
    "compliance_alert": h_regulation_change,
    "cde_opportunity": h_cde_opportunity,
    "competitor_opened": h_competitor_opened,
    "curious_ask_due": h_curious_ask,
    "scheduled_recurring": h_curious_ask,
    "dormant_with_vera": h_dormant,
    "festival_upcoming": h_festival,
    "gbp_unverified": h_gbp_unverified,
    "ipl_match_today": h_ipl,
    "milestone_reached": h_milestone,
    "perf_dip": h_perf_dip,
    "perf_spike": h_perf_spike,
    "seasonal_perf_dip": h_seasonal_perf_dip,
    "renewal_due": h_renewal,
    "review_theme_emerged": h_review_theme,
    "winback_eligible": h_winback_eligible,
    "supply_alert": h_supply_alert,
    "category_seasonal": h_category_seasonal,
    "active_planning_intent": h_active_planning,
    "recall_due": h_recall_due,
    "appointment_tomorrow": h_appointment_tomorrow,
    "chronic_refill_due": h_chronic_refill,
    "customer_lapsed_soft": h_customer_lapsed,
    "customer_lapsed_hard": h_customer_lapsed,
    "trial_followup": h_trial_followup,
    "wedding_package_followup": h_wedding_followup,
    "bridal_followup": h_wedding_followup,
    "weather_heatwave": h_weather,
    "category_trend_movement": h_trend,
    "local_news_event": h_local_news,
    "local_event": h_local_news,
}

CUSTOMER_KINDS = {"recall_due", "appointment_tomorrow", "chronic_refill_due", "customer_lapsed_soft",
                  "customer_lapsed_hard", "trial_followup", "wedding_package_followup", "bridal_followup"}


def compose_deterministic(category: dict, merchant: dict, trigger: dict, customer: Optional[dict] = None,
                          now: Optional[datetime] = None) -> dict:
    ctx = Ctx(category, merchant, trigger, customer, now)
    kind = ctx.kind
    h = HANDLERS.get(kind)
    if h is None:
        h = h_generic
    if customer is None and kind in CUSTOMER_KINDS:
        # Customer trigger but customer context missing: tell the merchant instead of inventing a customer.
        out = h_generic(ctx)
    else:
        try:
            out = h(ctx)
        except Exception as e:  # never crash the endpoint on odd data
            out = h_generic(ctx)
            out["rationale"] += f" (handler fallback: {type(e).__name__})"
    out["body"] = out["body"].strip()
    line = change_line(ctx)
    if line and customer is None and "\n" not in out["body"]:
        parts = re.split(r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bNo)\. ", out["body"], maxsplit=1)
        out["body"] = (parts[0] + ". " + line + " " + parts[1]) if len(parts) == 2 else (out["body"] + " " + line)
        out["rationale"] += " Adapted to the latest merchant-data update (old -> new numbers cited)."
    return out


def change_line(ctx: Ctx) -> str:
    """One sentence on what moved since the previous merchant snapshot (only metrics not already in the body)."""
    ch = [x for x in ctx.changes if x["metric"] != "offer"][:3]
    if not ch:
        return ""
    bits = [f"{x['metric']} {_fmt_val(x['metric'], x['old'])} → {_fmt_val(x['metric'], x['new'])}" for x in ch]
    return ctx.L(f"Latest update aapke numbers mein: {', '.join(bits)}.", f"Fresh numbers since my last check: {', '.join(bits)}.")
