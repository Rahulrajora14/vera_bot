"""Offline tests for the LLM layer (providers mocked): validator, provider fallthrough, budget, tick latency."""
import json, sys, pathlib, glob, time, urllib.error
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
import llm
llm.OPENROUTER_KEY = "test"; llm.GEMINI_KEY = "test"
llm.OR_LIMIT = llm.Limiter(18, 40); llm.GEM_LIMIT = llm.Limiter(9, 100)
llm._models = ["google/gemma-4-31b-it:free", "z-ai/glm-5.3:free"]
import bot
D = pathlib.Path(__file__).parent.parent / "dataset" / "expanded"
cat = json.load(open(D / "categories" / "dentists.json"))
m = json.load(open(D / "merchants" / "m_001_drmeera_dentist_delhi.json"))
t = json.load(open(glob.glob(str(D / "triggers" / "trg_001_*"))[0]))
draft = bot.compose(cat, m, t, None, use_llm=False)
calls = []

def make(reply_text, fail_openrouter=None, delay=0):
    def _http(url, body, headers, timeout):
        calls.append(url.split("/")[2])
        if delay:
            time.sleep(min(delay, timeout))
            if delay > timeout:
                raise TimeoutError("timed out")
        if "openrouter" in url:
            if fail_openrouter:
                raise urllib.error.HTTPError(url, fail_openrouter, "x", {}, None)
            return {"model": body["model"], "choices": [{"message": {"content": json.dumps({"body": reply_text, "rationale": "r"})}}]}
        return {"candidates": [{"content": {"parts": [{"text": json.dumps({"body": reply_text})}]}}]}
    return _http

def run(text, **kw):
    llm._http_json = make(text, **kw); llm._cache.clear(); calls.clear()
    return bot.compose(cat, m, t, None)

good = draft["body"].replace("Practical takeaway:", "Seedhi baat:")
o = run(good); assert o["body"] == good and o["composer"] == "llm"; print("PASS LLM compose accepted via", calls)
o = run(draft["body"].replace("2,100", "5,400")); assert o["body"] == draft["body"]; print("PASS invented number rejected")
o = run(draft["body"].replace("Reply YES.", "Results guaranteed. Reply YES.")); assert o["body"] == draft["body"]; print("PASS taboo rejected")
o = run(draft["body"].replace("Reply YES.", "Let me know.")); assert o["body"] == draft["body"]; print("PASS dropped CTA rejected")
o = run(good, fail_openrouter=429); assert o["body"] == good and "generativelanguage.googleapis.com" in calls; print("PASS OpenRouter 429 -> Gemini fallback", calls)
llm.OR_LIMIT = llm.Limiter(18, 0); llm.GEM_LIMIT = llm.Limiter(9, 0)
o = run(good); assert o["body"] == draft["body"] and not calls; print("PASS budget exhausted -> deterministic, no calls")
llm.OR_LIMIT = llm.Limiter(18, 40); llm.GEM_LIMIT = llm.Limiter(9, 100)
llm._http_json = make(good, delay=30); llm._cache.clear()
t0 = time.time(); o = bot.compose(cat, m, t, None, llm_timeout=4); el = time.time() - t0
assert o["body"] == draft["body"] and el < 6; print(f"PASS slow provider handled ({el:.1f}s)")
print("stats:", {k: v for k, v in llm.stats().items() if k in ("ok", "rejected", "errors", "rate_limited", "budget_skips")})
