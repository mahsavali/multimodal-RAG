import json
from pathlib import Path

from src.multimodal_rag.generation.openai_generator import (
    OpenAIGenerator,
)
from src.multimodal_rag.generation.pipeline import (
    GenerationPipeline,
)
from src.multimodal_rag.retrieval.pipeline import (
    RetrievalPipeline,
)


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

    retriever = RetrievalPipeline(
        page_texts=page_texts
    )

    generator = OpenAIGenerator()

    generation_pipeline = GenerationPipeline(
        generator=generator
    )

    retrieved_pages = retriever.retrieve(
        question=sample["question"],
        candidate_page_ids=sample["page_ids"],
        top_k=3,
    )

    answer = generation_pipeline.generate(
        question=sample["question"],
        retrieved_pages=retrieved_pages,
    )

    print("\nQuestion:")
    print(sample["question"])

    print("\nGround-truth answers:")
    print(sample["answers"])

    print("\nRetrieved pages:")
    for page in retrieved_pages:
        print(
            f"- Rank {page['rank']}: "
            f"{page['page_id']}"
        )

    print("\nGenerated answer:")
    print(answer)


if __name__ == "__main__":
    main()