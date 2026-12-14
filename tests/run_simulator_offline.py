"""Run magicpin's judge_simulator flows against the local bot with a stub LLM (flow checks only)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import judge_simulator as js
js.DATASET_DIR = pathlib.Path(__file__).parent.parent / "dataset"
js.BOT_URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"
class Stub(js.LLMProvider):
    def name(self): return "stub"
    def complete(self, prompt, system=None): return "{}"
j = js.JudgeSimulator(Stub())
j.client = js.BotClient(js.BOT_URL)
for sc in (sys.argv[2:] or ["all", "phase2_short"]):
    j.run(sc)
