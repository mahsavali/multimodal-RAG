import json
from pathlib import Path

from src.multimodal_rag.retrieval.pipeline import RetrievalPipeline


METADATA_PATH = Path(
    "data/processed/mp_docvqa_dev_metadata.json"
)

PAGE_TEXTS_PATH = Path(
    "data/processed/mp_docvqa_dev_page_texts.json"
)


def main():
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    with open(PAGE_TEXTS_PATH, "r", encoding="utf-8") as f:
        page_texts = json.load(f)

    sample = metadata[0]

    pipeline = RetrievalPipeline(
        page_texts=page_texts
    )

    results = pipeline.retrieve(
        question=sample["question"],
        candidate_page_ids=sample["page_ids"],
        top_k=3,
    )

    print("\nQuestion:")
    print(sample["question"])

    print("\nGround-truth answer page:")
    print(sample["answer_page_id"])

    print("\nRetrieved pages:")

    for result in results:
        print(
            f"\nRank {result['rank']} — "
            f"{result['page_id']}"
        )

        print(
            result["text"][:500]
        )


if __name__ == "__main__":
    main()