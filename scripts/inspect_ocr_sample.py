import json
from pathlib import Path

OCR_DIR = Path("data/processed/mp_docvqa_dev_ocr")

sample_file = next(OCR_DIR.glob("*.json"))

print("Sample file:", sample_file.name)

with open(sample_file, "r", encoding="utf-8") as f:
    data = json.load(f)

print("\nTop-level type:", type(data))

if isinstance(data, dict):
    print("\nTop-level keys:")
    print(data.keys())

    for key, value in data.items():
        print(f"\n{key}: {type(value)}")

        if isinstance(value, list):
            print("Number of items:", len(value))

            if value:
                print("\nFirst item:")
                print(json.dumps(value[0], indent=2, ensure_ascii=False)[:3000])
            break