import json
import random
from pathlib import Path

INPUT_PATH = Path("data/raw/mp_docvqa/qas/train.json")
OUTPUT_PATH = Path("data/sample/mp_docvqa_dev_100.json")

NUM_SAMPLES = 100
SEED = 42

with open(INPUT_PATH, "r", encoding="utf-8") as f:
    dataset = json.load(f)

samples = dataset["data"]

random.seed(SEED)
dev_samples = random.sample(samples, NUM_SAMPLES)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

output = {
    "dataset_name": dataset["dataset_name"],
    "dataset_version": dataset["dataset_version"],
    "dataset_split": "dev_subset",
    "num_samples": len(dev_samples),
    "data": dev_samples,
}

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2, ensure_ascii=False)

unique_docs = {sample["doc_id"] for sample in dev_samples}
unique_pages = {
    page_id
    for sample in dev_samples
    for page_id in sample["page_ids"]
}

print(f"Created {len(dev_samples)} samples")
print(f"Unique documents: {len(unique_docs)}")
print(f"Unique pages: {len(unique_pages)}")
print(f"Saved to: {OUTPUT_PATH}")