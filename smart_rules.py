import json
import pandas as pd
from metrics import compute_macro_f1
from candidates import extract_candidates, parse_price_value

val = pd.read_csv("data/val.csv", dtype={"chat_id": str})

non_none = val[val["target"] != "NONE"]
hits = 0
for _, row in non_none.iterrows():
    msgs = json.loads(row["payload"])
    found_texts = set()
    for msg in msgs:
        if msg["side"] is False:
            for span, _, _ in extract_candidates(str(msg.get("text", ""))):
                found_texts.add(span)
    if str(row["target"]) in found_texts:
        hits += 1

print(f"Полнота поиска кандидатов (Recall): {hits}/{len(non_none)} ({hits / len(non_none):.2%})")

preds = []
for payload_str in val["payload"]:
    msgs = json.loads(payload_str)
    all_cands = []
    for msg in msgs:
        if msg["side"] is False:
            all_cands.extend(extract_candidates(str(msg.get("text", ""))))

    if not all_cands:
        preds.append("NONE")
    else:
        best = max(all_cands, key=lambda x: parse_price_value(x[0]))
        preds.append(best[0])

macro_f1, by_vertical = compute_macro_f1(val, preds)
print(f"\nУмный поиск без ML (Macro-F1): {macro_f1:.4f}")
for v, score in by_vertical.items():
    print(f"  {v:10s}: {score:.4f}")
