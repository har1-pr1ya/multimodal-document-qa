# modules/llm_synthesis.py
from google import genai
from google.genai import types
from PIL import Image
from typing import List
import io


class AnswerSynthesizer:
    """
    Takes the raw page text AND the actual page images retrieved by LayoutLMv3
    and uses a Vision-Language LLM to generate a comprehensive answer.
    """

    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)

    def synthesize(self, question: str, page_text: str, images: List[Image.Image] = None) -> str:
        prompt = f"""
        You are an expert technical assistant capable of reading text and analyzing diagrams, charts, and figures.
        Your job is to answer the user's question using ONLY the provided Document Text and the provided Page Images.
        If the answer is inside a diagram, graph, or image, analyze the visual information to answer.
        Do not use outside knowledge.

        Question: {question}

        Document Text:
        {page_text}

        Structured Answer:
        """

        # Build content parts — start with the text prompt
        content_parts = [prompt]

        # Convert each PIL Image to bytes and add as an inline image part
        if images:
            for img in images:
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="JPEG")
                image_bytes = buf.getvalue()
                content_parts.append(
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")
                )

        try:
            response = self.client.models.generate_content(
                model="gemini-2.5-flash",
                contents=content_parts
            )
            return response.text
        except Exception as e:
            return f"Error during synthesis: {str(e)}"