import json
import re


class QuizGenerator:

    def __init__(self, llm):
        self.llm = llm

    def generate_quiz(self, context, num_questions=5, difficulty="Medium"):

        prompt = f"""
You are an expert pharmacy education quiz generator.

Create {num_questions} multiple-choice questions
using ONLY the educational material below.

Difficulty: {difficulty}

Return ONLY valid JSON in this format:

{{
    "questions": [
        {{
            "question": "Question text",
            "options": {{
                "A": "Option A",
                "B": "Option B",
                "C": "Option C",
                "D": "Option D"
            }},
            "correct_answer": "A",
            "explanation": "Explain why A is correct.",
            "source": "Page number"
        }}
    ]
}}

Rules:
- Use only the supplied material.
- Provide four options per question.
- Only one answer should be correct.
- Make incorrect options plausible.
- Explanations should be educational.
- Do not invent pharmaceutical information.

MATERIAL:
{context}
"""

        response = self.llm.invoke(prompt)

        content = response.content

        if isinstance(content, list):
            content = "\n".join(
                item.get("text", "")
                for item in content
                if isinstance(item, dict)
                and item.get("type") == "text"
            )

        content = str(content).strip()

        content = re.sub(r"^```json\s*", "", content)
        content = re.sub(r"\s*```$", "", content)

        try:
            quiz = json.loads(content)

        except json.JSONDecodeError:
            raise ValueError(
                "AI returned invalid quiz JSON. Please try again."
            )

        if "questions" not in quiz:
            raise ValueError("Quiz format is incorrect.")

        return quiz