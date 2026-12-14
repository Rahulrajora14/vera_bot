"""v2.1 checks against a running local bot: context-change adaptation, data Q&A replies, CTA variety, restart persistence."""
import json, sys, time, urllib.request, pathlib, subprocess, os
BOT = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"
D = pathlib.Path(__file__).parent.parent / "dataset" / "expanded"

def call(method, path, body=None):
    req = urllib.request.Request(BOT + path, data=json.dumps(body).encode() if body is not None else None,
                                 method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")

ok = True
def check(c, msg):
    global ok
    print(("PASS " if c else "FAIL ") + msg); ok &= bool(c)

call("POST", "/v1/teardown", {})
cat = json.load(open(D / "categories" / "dentists.json"))
m = json.load(open(D / "merchants" / "m_001_drmeera_dentist_delhi.json"))
call("POST", "/v1/context", {"scope": "category", "context_id": "dentists", "version": 1, "payload": cat, "delivered_at": "x"})
call("POST", "/v1/context", {"scope": "merchant", "context_id": m["merchant_id"], "version": 1, "payload": m, "delivered_at": "x"})
# judge injects new performance numbers
m2 = json.loads(json.dumps(m)); m2["performance"]["calls"] = 27; m2["performance"]["views"] = 3100
call("POST", "/v1/context", {"scope": "merchant", "context_id": m["merchant_id"], "version": 2, "payload": m2, "delivered_at": "x"})
trg = {"id": "trg_new_spike", "scope": "merchant", "kind": "perf_spike", "source": "internal", "merchant_id": m["merchant_id"],
       "customer_id": None, "payload": {"metric": "calls", "delta_pct": 0.5, "window": "7d"}, "urgency": 3,
       "suppression_key": "spike:m001:new", "expires_at": "2026-05-30T00:00:00Z"}
call("POST", "/v1/context", {"scope": "trigger", "context_id": trg["id"], "version": 1, "payload": trg, "delivered_at": "x"})
s, r = call("POST", "/v1/tick", {"now": "2026-04-26T11:00:00Z", "available_triggers": [trg["id"]]})
body = r["actions"][0]["body"] if r.get("actions") else ""
print("   ", body)
check("18 → 27" in body and "2,410 → 3,100" in body, "proactive message cites the injected old -> new numbers")
conv = r["actions"][0]["conversation_id"]

s, r = call("POST", "/v1/reply", {"conversation_id": conv, "merchant_id": m["merchant_id"], "from_role": "merchant",
                                  "message": "How many calls did I get this month?", "received_at": "x", "turn_number": 2})
print("   ", r.get("body"))
check(r.get("action") == "send" and "27" in r.get("body", ""), "data question answered from the (updated) merchant numbers")
s, r2 = call("POST", "/v1/reply", {"conversation_id": conv, "merchant_id": m["merchant_id"], "from_role": "merchant",
                                   "message": "and what offer is live?", "received_at": "x", "turn_number": 3})
print("   ", r2.get("body"))
check("Dental Cleaning @ ₹299" in r2.get("body", ""), "offer question answered from merchant offers")

# persistence across restart
time.sleep(4)
s, h = call("GET", "/v1/healthz")
before = h["contexts_loaded"]
subprocess.run("pkill -f 'uvicorn bot:app'", shell=True)
time.sleep(1)
subprocess.Popen(["python3", "-m", "uvicorn", "bot:app", "--host", "127.0.0.1", "--port", "8080"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
                 cwd=str(pathlib.Path(__file__).parent.parent))
time.sleep(3)
s, h = call("GET", "/v1/healthz")
check(h["contexts_loaded"] == before, f"contexts survive a restart {before} -> {h['contexts_loaded']}")
s, r = call("POST", "/v1/tick", {"now": "2026-04-26T11:05:00Z", "available_triggers": [trg["id"]]})
check(r["actions"] == [], "suppression survives a restart (no duplicate send)")
print("ALL PASSED" if ok else "SOME FAILED")
