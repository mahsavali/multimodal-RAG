import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.multimodal_rag.generation.openai_generator import OpenAIGenerator
from src.multimodal_rag.generation.pipeline import GenerationPipeline
from src.multimodal_rag.retrieval.pipeline import RetrievalPipeline


METADATA_PATH = Path(
    "data/processed/mp_docvqa_dev_metadata.json"
)

PAGE_TEXTS_PATH = Path(
    "data/processed/mp_docvqa_dev_page_texts.json"
)


app = FastAPI(
    title="Multimodal RAG API",
    version="0.1.0",
)


class AskRequest(BaseModel):
    question: str
    doc_id: str


class Source(BaseModel):
    rank: int
    page_id: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

with open(PAGE_TEXTS_PATH, "r", encoding="utf-8") as f:
    page_texts = json.load(f)


doc_pages = {}

for sample in metadata:
    doc_pages[sample["doc_id"]] = sample["page_ids"]


retriever = RetrievalPipeline(
    page_texts=page_texts
)

generator = OpenAIGenerator()

generation_pipeline = GenerationPipeline(
    generator=generator
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "documents": len(doc_pages),
        "pages": len(page_texts),
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    if request.doc_id not in doc_pages:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown document ID: {request.doc_id}",
        )

    retrieved_pages = retriever.retrieve(
        question=request.question,
        candidate_page_ids=doc_pages[request.doc_id],
        top_k=3,
    )

    if not retrieved_pages:
        raise HTTPException(
            status_code=500,
            detail="No pages could be retrieved.",
        )

    answer = generation_pipeline.generate(
        question=request.question,
        retrieved_pages=retrieved_pages,
    )

    sources = [
        Source(
            rank=item["rank"],
            page_id=item["page_id"],
        )
        for item in retrieved_pages
    ]

    return AskResponse(
        answer=answer,
        sources=sources,
    )