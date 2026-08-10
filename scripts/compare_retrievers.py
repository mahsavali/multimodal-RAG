import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


METADATA_PATH = Path("data/processed/mp_docvqa_dev_metadata.json")
PAGE_TEXTS_PATH = Path("data/processed/mp_docvqa_dev_page_texts.json")
OUTPUT_PATH = Path("data/processed/retriever_comparison.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def rank_bm25(question, candidate_page_ids, page_texts):
    corpus = [tokenize(page_texts[pid]) for pid in candidate_page_ids]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(tokenize(question))

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )

    return [candidate_page_ids[i] for i in ranked_indices]


def rank_embeddings(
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


def main():
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    with open(PAGE_TEXTS_PATH, "r", encoding="utf-8") as f:
        page_texts = json.load(f)

    model = SentenceTransformer(MODEL_NAME)

    groups = {
        "both_correct": [],
        "bm25_only": [],
        "embedding_only": [],
        "both_wrong": [],
    }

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

        bm25_ranked = rank_bm25(
            question,
            candidate_page_ids,
            page_texts,
        )

        embedding_ranked = rank_embeddings(
            question,
            candidate_page_ids,
            page_texts,
            model,
        )

        bm25_correct = (
            len(bm25_ranked) > 0
            and bm25_ranked[0] == answer_page_id
        )

        embedding_correct = (
            len(embedding_ranked) > 0
            and embedding_ranked[0] == answer_page_id
        )

        result = {
            "question_id": sample["question_id"],
            "question": question,
            "doc_id": sample["doc_id"],
            "answer_page_id": answer_page_id,
            "answers": sample["answers"],
            "bm25_top1": bm25_ranked[0],
            "embedding_top1": embedding_ranked[0],
            "bm25_top3": bm25_ranked[:3],
            "embedding_top3": embedding_ranked[:3],
        }

        if bm25_correct and embedding_correct:
            groups["both_correct"].append(result)

        elif bm25_correct and not embedding_correct:
            groups["bm25_only"].append(result)

        elif not bm25_correct and embedding_correct:
            groups["embedding_only"].append(result)

        else:
            groups["both_wrong"].append(result)

        if idx % 20 == 0:
            print(f"Processed {idx} questions...")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            groups,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("Top-1 comparison:")
    print(f"Both correct:     {len(groups['both_correct'])}")
    print(f"BM25 only:        {len(groups['bm25_only'])}")
    print(f"Embedding only:   {len(groups['embedding_only'])}")
    print(f"Both wrong:       {len(groups['both_wrong'])}")
    print()
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()