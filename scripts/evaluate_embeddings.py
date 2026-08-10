import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

METADATA_PATH = Path("data/processed/mp_docvqa_dev_metadata.json")
PAGE_TEXTS_PATH = Path("data/processed/mp_docvqa_dev_page_texts.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def cosine_similarity(query_embedding, page_embeddings):
    query_embedding = query_embedding / np.linalg.norm(query_embedding)
    page_embeddings = page_embeddings / np.linalg.norm(
        page_embeddings,
        axis=1,
        keepdims=True,
    )

    return page_embeddings @ query_embedding


def main():
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    with open(PAGE_TEXTS_PATH, "r", encoding="utf-8") as f:
        page_texts = json.load(f)

    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_5 = 0
    evaluated = 0

    for idx, sample in enumerate(metadata, start=1):
        question = sample["question"]
        answer_page_id = sample["answer_page_id"]

        candidate_page_ids = [
            page_id
            for page_id in sample["page_ids"]
            if page_id in page_texts
        ]

        if not candidate_page_ids:
            continue

        candidate_texts = [
            page_texts[page_id]
            for page_id in candidate_page_ids
        ]

        page_embeddings = model.encode(
            candidate_texts,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        query_embedding = model.encode(
            question,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        scores = cosine_similarity(
            query_embedding,
            page_embeddings,
        )

        ranked_indices = np.argsort(scores)[::-1]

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

        if idx % 20 == 0:
            print(f"Processed {idx} questions...")

    print()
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