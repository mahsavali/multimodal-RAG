from typing import Dict, List


class GenerationPipeline:
    def __init__(self, generator):
        self.generator = generator

    def build_context(self, retrieved_pages: List[Dict]) -> str:
        sections = []

        for item in retrieved_pages:
            sections.append(
                f"[Page: {item['page_id']}]\n"
                f"{item['text']}"
            )

        return "\n\n".join(sections)

    def build_prompt(
        self,
        question: str,
        retrieved_pages: List[Dict],
    ) -> str:
        context = self.build_context(retrieved_pages)

        return f"""
You are a document question-answering assistant.

Answer the question using only the provided document context.

If the answer cannot be determined from the context, say:
"I don't know based on the provided documents."

Return a concise answer and cite the page ID that supports it.

Question:
{question}

Document context:
{context}

Answer:
""".strip()

    def generate(
        self,
        question: str,
        retrieved_pages: List[Dict],
    ) -> str:
        prompt = self.build_prompt(
            question,
            retrieved_pages,
        )

        return self.generator(prompt)