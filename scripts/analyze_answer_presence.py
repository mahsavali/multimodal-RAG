import json
import re
from pathlib import Path

from src.multimodal_rag.retrieval.pipeline import RetrievalPipeline


METADATA_PATH = Path(
    "data/processed/mp_docvqa_dev_metadata.json"
)

PAGE_TEXTS_PATH = Path(
    "data/processed/mp_docvqa_dev_page_texts.json"
)


def normalize(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def main():
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    with open(PAGE_TEXTS_PATH, "r", encoding="utf-8") as f:
        page_texts = json.load(f)

    pipeline = RetrievalPipeline(page_texts)

    exact_page_hits = 0
    answer_presence_hits = 0
    alternative_answer_pages = 0

    for idx, sample in enumerate(metadata, start=1):

        results = pipeline.retrieve(
            question=sample["question"],
            candidate_page_ids=sample["page_ids"],
            top_k=1,
        )

        if not results:
            continue

        retrieved_page_id = results[0]["page_id"]
        retrieved_text = normalize(results[0]["text"])

        if retrieved_page_id == sample["answer_page_id"]:
            exact_page_hits += 1

        answer_found = any(
            normalize(answer) in retrieved_text
            for answer in sample["answers"]
        )

        if answer_found:
            answer_presence_hits += 1

            if retrieved_page_id != sample["answer_page_id"]:
                alternative_answer_pages += 1

        if idx % 20 == 0:
            print(f"Processed {idx} questions...")

    total = len(metadata)

    print()
    print(f"Total questions: {total}")

    print(
        f"Exact answer-page Recall@1: "
        f"{exact_page_hits / total:.3f} "
        f"({exact_page_hits}/{total})"
    )

    print(
        f"Answer-presence Recall@1: "
        f"{answer_presence_hits / total:.3f} "
        f"({answer_presence_hits}/{total})"
    )

    print(
        f"Alternative valid pages: "
        f"{alternative_answer_pages}"
    )


if __name__ == "__main__":
    main()