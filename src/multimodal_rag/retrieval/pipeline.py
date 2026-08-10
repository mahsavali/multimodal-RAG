import re
from typing import Dict, List

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer


class RetrievalPipeline:
    def __init__(
        self,
        page_texts: Dict[str, str],
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        rrf_k: int = 60,
        rerank_top_k: int = 5,
    ):
        self.page_texts = page_texts
        self.rrf_k = rrf_k
        self.rerank_top_k = rerank_top_k

        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer(
            embedding_model_name
        )

        print("Loading reranker model...")
        self.reranker = CrossEncoder(
            reranker_model_name
        )

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def _bm25_ranking(
        self,
        question: str,
        candidate_page_ids: List[str],
    ) -> List[str]:
        corpus = [
            self._tokenize(self.page_texts[pid])
            for pid in candidate_page_ids
        ]

        bm25 = BM25Okapi(corpus)
        scores = bm25.get_scores(
            self._tokenize(question)
        )

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )

        return [
            candidate_page_ids[i]
            for i in ranked_indices
        ]

    def _embedding_ranking(
        self,
        question: str,
        candidate_page_ids: List[str],
    ) -> List[str]:
        texts = [
            self.page_texts[pid]
            for pid in candidate_page_ids
        ]

        page_embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        query_embedding = self.embedding_model.encode(
            question,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        scores = page_embeddings @ query_embedding
        ranked_indices = np.argsort(scores)[::-1]

        return [
            candidate_page_ids[i]
            for i in ranked_indices
        ]

    def _rrf(
        self,
        ranking_a: List[str],
        ranking_b: List[str],
    ) -> List[str]:
        scores = {}

        for rank, page_id in enumerate(
            ranking_a,
            start=1,
        ):
            scores[page_id] = (
                scores.get(page_id, 0.0)
                + 1 / (self.rrf_k + rank)
            )

        for rank, page_id in enumerate(
            ranking_b,
            start=1,
        ):
            scores[page_id] = (
                scores.get(page_id, 0.0)
                + 1 / (self.rrf_k + rank)
            )

        return sorted(
            scores,
            key=scores.get,
            reverse=True,
        )

    def _rerank(
        self,
        question: str,
        page_ids: List[str],
    ) -> List[str]:
        pairs = [
            [
                question,
                self.page_texts[pid],
            ]
            for pid in page_ids
        ]

        scores = self.reranker.predict(pairs)

        ranked = sorted(
            zip(page_ids, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        return [
            page_id
            for page_id, _ in ranked
        ]

    def retrieve(
        self,
        question: str,
        candidate_page_ids: List[str],
        top_k: int = 3,
    ) -> List[Dict]:
        valid_page_ids = [
            pid
            for pid in candidate_page_ids
            if pid in self.page_texts
        ]

        if not valid_page_ids:
            return []

        bm25_ranked = self._bm25_ranking(
            question,
            valid_page_ids,
        )

        embedding_ranked = self._embedding_ranking(
            question,
            valid_page_ids,
        )

        fused_ranked = self._rrf(
            bm25_ranked,
            embedding_ranked,
        )

        rerank_candidates = fused_ranked[
            :self.rerank_top_k
        ]

        final_ranking = self._rerank(
            question,
            rerank_candidates,
        )

        results = []

        for rank, page_id in enumerate(
            final_ranking[:top_k],
            start=1,
        ):
            results.append(
                {
                    "rank": rank,
                    "page_id": page_id,
                    "text": self.page_texts[page_id],
                }
            )

        return results