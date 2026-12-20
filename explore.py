import json
import pandas as pd

train = pd.read_csv("data/train.csv", dtype={"chat_id": str})
val = pd.read_csv("data/val.csv", dtype={"chat_id": str})
test = pd.read_csv("data/test.csv", dtype={"chat_id": str})

print(f"Размеры: train={len(train)}, val={len(val)}, test={len(test)}")

sample = train[train["target"] != "NONE"].iloc[0]
print("\nКатегория:", sample["vertical"])
print("Правильный ответ (target):", sample["target"])
print("Переписка:")

messages = json.loads(sample["payload"])
for msg in messages:
    who = "Продавец" if msg["side"] else "Покупатель"
    print(f"  [{who}]: {msg['text']}")