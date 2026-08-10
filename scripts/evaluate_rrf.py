import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


METADATA_PATH = Path("data/processed/mp_docvqa_dev_metadata.json")
PAGE_TEXTS_PATH = Path("data/processed/mp_docvqa_dev_page_texts.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RRF_K = 60


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def get_bm25_ranking(question, candidate_page_ids, page_texts):
    corpus = [tokenize(page_texts[pid]) for pid in candidate_page_ids]
    bm25 = BM25Okapi(corpus)

    scores = bm25.get_scores(tokenize(question))

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )

    return [candidate_page_ids[i] for i in ranked_indices]


def get_embedding_ranking(
    question,
    candidate_page_ids,
    page_texts,
    model,
):
    texts = [page_texts[pid] for pid in candidate_page_ids]

    page_embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    query_embedding = model.encode(
        question,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    scores = page_embeddings @ query_embedding

    ranked_indices = np.argsort(scores)[::-1]

    return [candidate_page_ids[i] for i in ranked_indices]


def reciprocal_rank_fusion(
    bm25_ranking,
    embedding_ranking,
    k=60,
):
    scores = {}

    for rank, page_id in enumerate(bm25_ranking, start=1):
        scores[page_id] = scores.get(page_id, 0.0) + 1 / (k + rank)

    for rank, page_id in enumerate(embedding_ranking, start=1):
        scores[page_id] = scores.get(page_id, 0.0) + 1 / (k + rank)

    ranked_pages = sorted(
        scores,
        key=scores.get,
        reverse=True,
    )

    return ranked_pages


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
            pid
            for pid in sample["page_ids"]
            if pid in page_texts
        ]

        if not candidate_page_ids:
            continue

        bm25_ranking = get_bm25_ranking(
            question,
            candidate_page_ids,
            page_texts,
        )

        embedding_ranking = get_embedding_ranking(
            question,
            candidate_page_ids,
            page_texts,
            model,
        )

        rrf_ranking = reciprocal_rank_fusion(
            bm25_ranking,
            embedding_ranking,
            k=RRF_K,
        )

        evaluated += 1

        if answer_page_id in rrf_ranking[:1]:
            hits_at_1 += 1

        if answer_page_id in rrf_ranking[:3]:
            hits_at_3 += 1

        if answer_page_id in rrf_ranking[:5]:
            hits_at_5 += 1

        if idx % 20 == 0:
            print(f"Processed {idx} questions...")

    print()
    print(f"RRF k = {RRF_K}")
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