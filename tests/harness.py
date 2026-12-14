"""Full local harness: warmup with all 255 contexts, 100 triggers over ticks, schema + quality checks, replays."""
import json, glob, sys, re, time, urllib.request, pathlib
BOT = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"
D = pathlib.Path(__file__).parent.parent / "dataset" / "expanded"

def call(method, path, body=None, timeout=30):
    req = urllib.request.Request(BOT + path, data=json.dumps(body).encode() if body is not None else None,
                                 method=method, headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read()), time.time() - t
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), time.time() - t

fails = []
def check(cond, msg):
    if not cond: fails.append(msg); print("  FAIL:", msg)

call("POST", "/v1/teardown", {})
s, h, _ = call("GET", "/v1/healthz"); check(s == 200 and sum(h["contexts_loaded"].values()) == 0, "healthz empty")
cnt = 0
for scope, folder, key in [("category", "categories", "slug"), ("merchant", "merchants", "merchant_id"), ("customer", "customers", "customer_id")]:
    for f in sorted(glob.glob(str(D / folder / "*.json"))):
        p = json.load(open(f)); s, r, _ = call("POST", "/v1/context", {"scope": scope, "context_id": p[key], "version": 1, "payload": p, "delivered_at": "2026-04-26T09:45:00Z"})
        check(s == 200 and r["accepted"], f"push {scope}/{p[key]}"); cnt += 1
s, h, _ = call("GET", "/v1/healthz")
print("healthz after warmup:", h["contexts_loaded"]); check(h["contexts_loaded"] == {"category": 5, "merchant": 50, "customer": 200, "trigger": 0}, "warmup counts")
# idempotency + version bump
m1 = json.load(open(D / "merchants" / "m_001_drmeera_dentist_delhi.json"))
s, r, _ = call("POST", "/v1/context", {"scope": "merchant", "context_id": m1["merchant_id"], "version": 1, "payload": m1, "delivered_at": "x"})
check(s == 409 and r["reason"] == "stale_version", "same version -> 409")
s, r, _ = call("POST", "/v1/context", {"scope": "bogus", "context_id": "x", "version": 1, "payload": {}, "delivered_at": "x"})
check(s == 400 and r["reason"] == "invalid_scope", "bad scope -> 400")
m1b = json.loads(json.dumps(m1)); m1b["performance"]["views"] = 2580
s, r, _ = call("POST", "/v1/context", {"scope": "merchant", "context_id": m1["merchant_id"], "version": 2, "payload": m1b, "delivered_at": "x"})
check(s == 200 and r["accepted"], "version bump accepted")

trigs = [json.load(open(f)) for f in sorted(glob.glob(str(D / "triggers" / "*.json")))]
for t in trigs:
    call("POST", "/v1/context", {"scope": "trigger", "context_id": t["id"], "version": 1, "payload": t, "delivered_at": "x"})
ids = [t["id"] for t in trigs]
all_actions, maxlat = [], 0
for tick in range(12):
    now = f"2026-04-26T{10 + tick // 12:02d}:{(tick * 5) % 60:02d}:00Z"
    s, r, lat = call("POST", "/v1/tick", {"now": now, "available_triggers": ids})
    maxlat = max(maxlat, lat)
    check(s == 200 and len(r["actions"]) <= 20, f"tick {tick}")
    all_actions += r["actions"]
print(f"ticks: {len(all_actions)} actions total, max tick latency {maxlat:.2f}s")
REQ = ["conversation_id", "merchant_id", "customer_id", "send_as", "trigger_id", "template_name", "template_params", "body", "cta", "suppression_key", "rationale"]
seen_keys, seen_conv = set(), set()
for a in all_actions:
    for k in REQ: check(k in a, f"action missing {k}")
    check(a["body"].strip() != "", "empty body")
    check(a["suppression_key"] not in seen_keys, f"dup suppression {a['suppression_key']}"); seen_keys.add(a["suppression_key"])
    check(a["conversation_id"] not in seen_conv, "dup conv id"); seen_conv.add(a["conversation_id"])
    check(not re.search(r"guaranteed|miracle|100% safe|best in city", a["body"], re.I), f"taboo in {a['trigger_id']}")
    check(not re.search(r"I hope you|hope this message", a["body"], re.I), "preamble")
    check(a["send_as"] == ("merchant_on_behalf" if a["customer_id"] else "vera"), f"send_as {a['trigger_id']}")
print("unique triggers acted on:", len({a['trigger_id'] for a in all_actions}), "/", len(ids))
s, r, _ = call("POST", "/v1/tick", {"now": "2026-04-26T12:00:00Z", "available_triggers": ids})
check(r["actions"] == [] or all(a["suppression_key"] not in seen_keys for a in r["actions"]), "no resends after suppression")

def convo(title, conv_id, mid, msgs, cust=None):
    print(f"\n=== {title} ({conv_id})")
    out = []
    for i, m in enumerate(msgs):
        s, r, lat = call("POST", "/v1/reply", {"conversation_id": conv_id, "merchant_id": mid, "customer_id": cust, "from_role": "customer" if cust else "merchant", "message": m, "received_at": "2026-04-26T10:45:00Z", "turn_number": i + 2})
        check(s == 200 and r.get("action") in ("send", "wait", "end"), f"{title} turn {i}")
        print(f"  M: {m}\n  V[{r.get('action')}{', ' + str(r.get('wait_seconds')) if r.get('wait_seconds') else ''}]: {r.get('body', '')}  ({lat*1000:.0f}ms)")
        out.append(r)
        if r.get("action") == "end": break
    return out

byk = {a["trigger_id"]: a for a in all_actions}
a = next(a for a in all_actions if a["trigger_id"] == "trg_001_research_digest_dentists") if "trg_001_research_digest_dentists" in byk else all_actions[0]
print("\nOPENER:", a["body"])
convo("engaged -> question -> commit", a["conversation_id"], a["merchant_id"], ["Interesting. Where is this data from?", "ok send it"])
r = convo("auto-reply hell", "conv_auto_x", "m_003_studio11_salon_hyderabad", ["Thank you for contacting Studio11! Our team will respond shortly."] * 4)
check(r[-1]["action"] == "end" and len(r) <= 3, "auto-reply exits fast")
r = convo("intent transition after qualifying", "conv_int", "m_006_southindiancafe_restaurant_bangalore", ["Hmm how much time will it take?", "What will the post say?", "ok let's do it"])
check(r[-1]["action"] == "send" and not re.search(r"do you|would you|can you tell|what if|how about", r[-1]["body"].lower()), "action mode, no qualifying")
r = convo("hostile then GST", "conv_host", "m_005_pizzajunction_restaurant_delhi", ["You people are useless, total bakwas", "can you also help me file my GST?"])
check(r[0]["action"] == "send" and "sorry" in r[0]["body"].lower(), "hostile apology")
check(r[-1]["action"] in ("send", "end") and ("gst" in r[-1].get("body", "").lower() or r[-1]["action"] == "end"), "gst boundary")
r = convo("decline", "conv_dec", "m_007_powerhouse_gym_bangalore", ["No thanks, not needed right now"])
r = convo("busy", "conv_busy", "m_009_apollo_pharmacy_jaipur", ["busy hoon abhi, kal baat karte hain"])
check(r[0]["action"] == "wait", "busy -> wait")
r = convo("language switch", "conv_lang", "m_001_drmeera_dentist_delhi", ["What exactly will you post?", "theek hai, kar do"])
r = convo("opt-out", "conv_stop", "m_010_sunrisepharm_pharmacy_lucknow", ["Please stop sending these messages"])
check(r[0]["action"] == "end", "stop -> end")
cust_a = next(a for a in all_actions if a["customer_id"])
print("\nCUSTOMER OPENER:", cust_a["body"])
convo("customer books", cust_a["conversation_id"], cust_a["merchant_id"], ["2"], cust=cust_a["customer_id"])
print("\n", "ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILURES")
json.dump(all_actions, open("/tmp/actions.json", "w"), ensure_ascii=False, indent=1)
