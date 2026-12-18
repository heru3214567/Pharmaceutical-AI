import json
import re


class QuizGenerator:

    def __init__(self, llm):
        self.llm = llm

    def generate_quiz(
        self,
        context,
        num_questions=5,
        difficulty="Medium",
        topic="Pharmacy"
    ):

        if not context or not context.strip():
            raise ValueError(
                "No relevant study material was found for this topic."
            )

        prompt = f"""
You are an educational quiz generator for pharmacy students.

Create a quiz using ONLY the study material provided below.

TOPIC: {topic}
NUMBER OF QUESTIONS: {num_questions}
DIFFICULTY: {difficulty}

STUDY MATERIAL:
{context}

INSTRUCTIONS:

1. Generate exactly {num_questions} questions.
2. Every question must focus on the requested topic.
3. Questions must be based on the supplied study material.
4. Do not invent information that is not supported by the material.
5. Each question must have exactly four options.
6. Only one option must be correct.
7. Include a clear explanation for the correct answer.
8. Make incorrect options realistic and related to the topic.
9. Avoid repeating the same question.
10. Use simple, clear English.

RETURN ONLY VALID JSON.

Use exactly this structure:

{{
    "topic": "{topic}",
    "difficulty": "{difficulty}",
    "questions": [
        {{
            "question": "Write the question here",
            "options": {{
                "A": "First option",
                "B": "Second option",
                "C": "Third option",
                "D": "Fourth option"
            }},
            "correct_answer": "A",
            "explanation": "Explain why option A is correct."
        }}
    ]
}}

Do not include Markdown code fences.
Do not write anything before or after the JSON.
"""

        try:
            response = self.llm.invoke(prompt)

            # Extract response text
            if isinstance(response.content, str):
                response_text = response.content

            elif isinstance(response.content, list):
                response_text = "".join(
                    item.get("text", "")
                    for item in response.content
                    if isinstance(item, dict)
                )

            else:
                raise ValueError("Unexpected response format from Gemini.")

            # Remove Markdown code fences if Gemini adds them
            response_text = re.sub(
                r"```json\s*|```\s*",
                "",
                response_text
            ).strip()

            # Extract JSON if extra text is returned
            start = response_text.find("{")
            end = response_text.rfind("}")

            if start == -1 or end == -1:
                raise ValueError("Gemini did not return valid JSON.")

            json_text = response_text[start:end + 1]

            quiz_data = json.loads(json_text)

            # Validate quiz structure
            if "questions" not in quiz_data:
                raise ValueError("Quiz does not contain questions.")

            questions = quiz_data["questions"]

            if len(questions) != num_questions:
                raise ValueError(
                    f"Expected {num_questions} questions, "
                    f"but received {len(questions)}."
                )

            for index, question in enumerate(questions, start=1):

                required_fields = [
                    "question",
                    "options",
                    "correct_answer",
                    "explanation"
                ]

                for field in required_fields:
                    if field not in question:
                        raise ValueError(
                            f"Question {index} is missing '{field}'."
                        )

                if not isinstance(question["options"], dict):
                    raise ValueError(
                        f"Question {index} has invalid options."
                    )

                if set(question["options"].keys()) != {
                    "A", "B", "C", "D"
                }:
                    raise ValueError(
                        f"Question {index} must have options A, B, C and D."
                    )

                if question["correct_answer"] not in ["A", "B", "C", "D"]:
                    raise ValueError(
                        f"Question {index} has an invalid correct answer."
                    )

            return quiz_data

        except json.JSONDecodeError as error:
            raise ValueError(
                f"Could not read Gemini's quiz response: {error}"
            )

        except Exception as error:
            raise RuntimeError(
                f"Quiz generation failed: {error}"
            )