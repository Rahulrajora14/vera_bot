"""
Build submission.jsonl for the 30 canonical test pairs.

    cd dataset && python generate_dataset.py --out ./expanded && cd ..     # once
    python generate_submission.py                                  # writes submission.jsonl

Uses Gemini polish automatically when GEMINI_API_KEY is set (validated; otherwise the deterministic draft).
"""
import glob
import json
import pathlib
import sys

from bot import compose

ROOT = pathlib.Path(__file__).parent
D = ROOT / "dataset" / "expanded"


def load(folder: str, key: str) -> dict:
    out = {}
    for f in glob.glob(str(D / folder / "*.json")):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        out[d[key]] = d
    return out


def main(out_path: str = "submission.jsonl") -> None:
    if not (D / "test_pairs.json").exists():
        sys.exit("Run: cd dataset && python generate_dataset.py --out ./expanded && cd ..")
    cats = load("categories", "slug")
    merchants = load("merchants", "merchant_id")
    customers = load("customers", "customer_id")
    triggers = load("triggers", "id")
    pairs = json.load(open(D / "test_pairs.json", encoding="utf-8"))["pairs"]
    from concurrent.futures import ThreadPoolExecutor

    def one(p):
        m = merchants[p["merchant_id"]]
        t = triggers[p["trigger_id"]]
        c = customers.get(p["customer_id"]) if p.get("customer_id") else None
        return compose(cats[m["category_slug"]], m, t, c, llm_timeout=40)

    with ThreadPoolExecutor(max_workers=3) as ex:
        outs = list(ex.map(one, pairs))
    with open(ROOT / out_path, "w", encoding="utf-8") as fh:
        for p, out in zip(pairs, outs):
            row = {"test_id": p["test_id"], "body": out["body"], "cta": out["cta"], "send_as": out["send_as"],
                   "suppression_key": out["suppression_key"], "rationale": out["rationale"],
                   "trigger_id": p["trigger_id"], "merchant_id": p["merchant_id"], "customer_id": p.get("customer_id"),
                   "template_name": out["template_name"], "template_params": out["template_params"]}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    n_llm = sum(o.get("composer") == "llm" for o in outs)
    print(f"wrote {len(pairs)} rows -> {out_path} ({n_llm} LLM-composed, {len(pairs) - n_llm} deterministic)")


if __name__ == "__main__":
    main(*sys.argv[1:])
