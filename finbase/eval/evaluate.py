import json, sys, time
sys.path.insert(0, ".")
from rag import retrieve, answer

tests = json.load(open("eval/questions.json"))
known = [t for t in tests if t["source"]]
hit = mrr = precision = correct = cited = 0
for t in tests:
    hits = retrieve(t["q"])
    result = answer(t["q"])
    ok = t["must"].lower() in result["answer"].lower()
    correct += ok
    if t["source"]:
        ranks = [i for i, h in enumerate(hits, 1) if h["source"] == t["source"]]
        hit += bool(ranks)
        mrr += 1 / ranks[0] if ranks else 0
        precision += len(ranks) / len(hits) if hits else 0
        cited += any(s["source"] == t["source"] for s in result["sources"])
    print("PASS" if ok else "FAIL", t["q"], "->", result["answer"][:150])
    time.sleep(5)  # stay within free-tier rate limits
n = len(known)
print(f"Hit@4 {hit/n:.2f}  Precision@4 {precision/n:.2f}  MRR {mrr/n:.2f}  "
      f"Citation accuracy {cited/n:.2f}  Keyword correctness {correct/len(tests):.2f}")
