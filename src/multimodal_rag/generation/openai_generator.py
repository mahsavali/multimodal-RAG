import os

from dotenv import load_dotenv
from openai import OpenAI


class OpenAIGenerator:
    def __init__(self, model: str = "gpt-5.5"):
        load_dotenv()

        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY was not found. "
                "Add it to your .env file."
            )

        self.client = OpenAI(api_key=api_key)
        self.model = model

    def __call__(self, prompt: str) -> str:
        response = self.client.responses.create(
            model=self.model,
            input=prompt,
        )

        return response.output_text