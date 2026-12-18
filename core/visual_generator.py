import os

from google import genai
from google.genai import types


class VisualGenerator:

    def __init__(self):

        api_key = os.getenv("GOOGLE_API_KEY")

        if not api_key:
            raise ValueError("Google API key not found.")

        self.client = genai.Client(
            api_key=api_key
        )

    def generate_visual(self, topic, explanation):

        prompt = f"""
Create a professional educational infographic
for pharmacy students.

TOPIC:
{topic}

EDUCATIONAL EXPLANATION:
{explanation}

REQUIREMENTS:

1. Make the illustration academically useful.
2. Use a clean educational textbook style.
3. Show important structures and processes.
4. Use clear labels and arrows where appropriate.
5. Use visually distinguishable sections.
6. Avoid unnecessary decorative elements.
7. Make the diagram easy for beginners to understand.
8. Do not invent scientific labels or structures.

Create a high-quality educational illustration.
"""

        response = self.client.models.generate_content(
            model="gemini-2.5-flash-image",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"]
            )
        )

        for part in response.candidates[0].content.parts:

            if part.inline_data:

                return part.as_image()

        raise ValueError(
            "Gemini did not return an image."
        )