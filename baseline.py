import json
import re
import pandas as pd
from metrics import compute_macro_f1

val = pd.read_csv("data/val.csv", dtype={"chat_id": str})


def baseline_predict_one(payload_str):
    messages = json.loads(payload_str)
    numbers = []

    for msg in messages:
        if msg["side"] is False:
            text = str(msg.get("text", ""))
            clean_text = re.sub(r"<[^>]+>", " ", text)
            found = re.findall(r"\d+", clean_text)
            for num_str in found:
                numbers.append((int(num_str), num_str))

    if not numbers:
        return "NONE"

    best = max(numbers, key=lambda x: x[0])
    return best[1]


val_preds = [baseline_predict_one(p) for p in val["payload"]]
macro_f1, by_vertical = compute_macro_f1(val, val_preds)

print(f"Базовый результат (Macro-F1): {macro_f1:.4f}")
for v, score in by_vertical.items():
    print(f"  {v:10s}: {score:.4f}")

print("\nПервые 5 ошибок:")
val["pred"] = val_preds
errors = val[val["pred"] != val["target"]].head(5)
for _, row in errors.iterrows():
    print(f"  [{row['vertical']}] Эталон: {row['target']!r} | Наш ответ: {row['pred']!r}")