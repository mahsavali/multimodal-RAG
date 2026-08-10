import json
from pathlib import Path


INPUT_PATH = Path("data/sample/mp_docvqa_dev_100.json")
OUTPUT_PATH = Path("data/processed/mp_docvqa_dev_metadata.json")


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    samples = dataset["data"]

    metadata = []

    for sample in samples:
        answer_page_idx = sample["answer_page_idx"]
        page_ids = sample["page_ids"]

        answer_page_id = None
        if 0 <= answer_page_idx < len(page_ids):
            answer_page_id = page_ids[answer_page_idx]

        metadata.append(
            {
                "question_id": sample["questionId"],
                "question": sample["question"],
                "doc_id": sample["doc_id"],
                "page_ids": page_ids,
                "answers": sample["answers"],
                "answer_page_idx": answer_page_idx,
                "answer_page_id": answer_page_id,
                "data_split": sample["data_split"],
            }
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"Processed samples: {len(metadata)}")
    print(f"Saved to: {OUTPUT_PATH}")

    print("\nFirst processed sample:")
    print(json.dumps(metadata[0], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
    