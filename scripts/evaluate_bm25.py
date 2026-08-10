import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


METADATA_PATH = Path(
    "data/processed/mp_docvqa_dev_metadata.json"
)

PAGE_TEXTS_PATH = Path(
    "data/processed/mp_docvqa_dev_page_texts.json"
)


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def main():
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    with open(PAGE_TEXTS_PATH, "r", encoding="utf-8") as f:
        page_texts = json.load(f)

    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_5 = 0

    evaluated = 0

    for sample in metadata:
        question = sample["question"]
        answer_page_id = sample["answer_page_id"]

        candidate_page_ids = [
            page_id
            for page_id in sample["page_ids"]
            if page_id in page_texts
        ]

        if not candidate_page_ids:
            continue

        corpus = [
            tokenize(page_texts[page_id])
            for page_id in candidate_page_ids
        ]

        bm25 = BM25Okapi(corpus)

        query_tokens = tokenize(question)
        scores = bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )

        ranked_page_ids = [
            candidate_page_ids[i]
            for i in ranked_indices
        ]

        evaluated += 1

        if answer_page_id in ranked_page_ids[:1]:
            hits_at_1 += 1

        if answer_page_id in ranked_page_ids[:3]:
            hits_at_3 += 1

        if answer_page_id in ranked_page_ids[:5]:
            hits_at_5 += 1

    print(f"Evaluated questions: {evaluated}")

    print(
        f"Recall@1: {hits_at_1 / evaluated:.3f} "
        f"({hits_at_1}/{evaluated})"
    )

    print(
        f"Recall@3: {hits_at_3 / evaluated:.3f} "
        f"({hits_at_3}/{evaluated})"
    )

    print(
        f"Recall@5: {hits_at_5 / evaluated:.3f} "
        f"({hits_at_5}/{evaluated})"
    )


if __name__ == "__main__":
    main()