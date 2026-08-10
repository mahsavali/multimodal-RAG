import json
from pathlib import Path

DATA_PATH = Path("data/raw/mp_docvqa/qas/train.json")

with open(DATA_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

print("Top-level type:", type(data))
print()

if isinstance(data, dict):
    print("Top-level keys:")
    print(data.keys())

    for key, value in data.items():
        print(f"\n{key}: {type(value)}")

        if isinstance(value, list):
            print("Number of items:", len(value))

            if len(value) > 0:
                print("\nFirst item:")
                print(json.dumps(value[0], indent=2, ensure_ascii=False))

            break

elif isinstance(data, list):
    print("Number of samples:", len(data))

    if len(data) > 0:
        print("\nFirst sample:")
        print(json.dumps(data[0], indent=2, ensure_ascii=False))