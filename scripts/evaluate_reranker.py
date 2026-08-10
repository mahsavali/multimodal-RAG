import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


METADATA_PATH = Path(
    "data/processed/mp_docvqa_dev_metadata.json"
)

PAGE_TEXTS_PATH = Path(
    "data/processed/mp_docvqa_dev_page_texts.json"
)

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

RERANKER_MODEL_NAME = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

RRF_K = 60
RERANK_TOP_K = 5


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def bm25_ranking(
    question,
    candidate_page_ids,
    page_texts,
):
    corpus = [
        tokenize(page_texts[pid])
        for pid in candidate_page_ids
    ]

    bm25 = BM25Okapi(corpus)

    scores = bm25.get_scores(
        tokenize(question)
    )

    indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )

    return [
        candidate_page_ids[i]
        for i in indices
    ]


def embedding_ranking(
    question,
    candidate_page_ids,
    page_texts,
    model,
):
    texts = [
        page_texts[pid]
        for pid in candidate_page_ids
    ]

    page_embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    query_embedding = model.encode(
        question,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    scores = page_embeddings @ query_embedding

    indices = np.argsort(scores)[::-1]

    return [
        candidate_page_ids[i]
        for i in indices
    ]


def rrf(
    ranking_a,
    ranking_b,
    k=60,
):
    scores = {}

    for rank, pid in enumerate(
        ranking_a,
        start=1,
    ):
        scores[pid] = (
            scores.get(pid, 0)
            + 1 / (k + rank)
        )

    for rank, pid in enumerate(
        ranking_b,
        start=1,
    ):
        scores[pid] = (
            scores.get(pid, 0)
            + 1 / (k + rank)
        )

    return sorted(
        scores,
        key=scores.get,
        reverse=True,
    )


def rerank(
    question,
    page_ids,
    page_texts,
    reranker,
):
    pairs = [
        [
            question,
            page_texts[pid],
        ]
        for pid in page_ids
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(page_ids, scores),
        key=lambda x: x[1],
        reverse=True,
    )

    return [
        pid
        for pid, score in ranked
    ]


def main():
    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8",
    ) as f:
        metadata = json.load(f)

    with open(
        PAGE_TEXTS_PATH,
        "r",
        encoding="utf-8",
    ) as f:
        page_texts = json.load(f)

    print("Loading embedding model...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME
    )

    print("Loading reranker...")

    reranker_model = CrossEncoder(
        RERANKER_MODEL_NAME
    )

    hits_1 = 0
    hits_3 = 0
    hits_5 = 0

    evaluated = 0

    for idx, sample in enumerate(
        metadata,
        start=1,
    ):
        question = sample["question"]
        answer_page_id = sample["answer_page_id"]

        candidates = [
            pid
            for pid in sample["page_ids"]
            if pid in page_texts
        ]

        if not candidates:
            continue

        bm25_ranked = bm25_ranking(
            question,
            candidates,
            page_texts,
        )

        embedding_ranked = embedding_ranking(
            question,
            candidates,
            page_texts,
            embedding_model,
        )

        fused = rrf(
            bm25_ranked,
            embedding_ranked,
            RRF_K,
        )

        top_candidates = fused[
            :RERANK_TOP_K
        ]

        reranked = rerank(
            question,
            top_candidates,
            page_texts,
            reranker_model,
        )

        evaluated += 1

        if answer_page_id in reranked[:1]:
            hits_1 += 1

        if answer_page_id in reranked[:3]:
            hits_3 += 1

        if answer_page_id in reranked[:5]:
            hits_5 += 1

        if idx % 20 == 0:
            print(
                f"Processed {idx} questions..."
            )

    print()
    print(
        f"Evaluated questions: {evaluated}"
    )

    print(
        f"Recall@1: "
        f"{hits_1/evaluated:.3f} "
        f"({hits_1}/{evaluated})"
    )

    print(
        f"Recall@3: "
        f"{hits_3/evaluated:.3f} "
        f"({hits_3}/{evaluated})"
    )

    print(
        f"Recall@5: "
        f"{hits_5/evaluated:.3f} "
        f"({hits_5}/{evaluated})"
    )


if __name__ == "__main__":
    main()