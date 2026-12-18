import json
import re


class PharmaEvaluator:

    def __init__(self, llm):

        self.llm = llm

        print("PharmaMind Evaluation Engine initialized!")

    # ======================================
    # 1. EVALUATE RELEVANCE
    # ======================================

    def evaluate_relevance(self, question, answer):

        question_words = set(
            question.lower().split()
        )

        answer_words = set(
            answer.lower().split()
        )

        if not question_words:
            return 0.0

        matched_words = question_words.intersection(
            answer_words
        )

        score = (
            len(matched_words) / len(question_words)
        )

        return round(score * 100, 2)

    # ======================================
    # 2. EVALUATE FAITHFULNESS
    # ======================================

    def evaluate_faithfulness(self, answer, context):

        if not answer.strip() or not context.strip():
            return 0.0

        context_words = set(
            context.lower().split()
        )

        answer_words = set(
            answer.lower().split()
        )

        matched_words = answer_words.intersection(
            context_words
        )

        score = (
            len(matched_words) / max(len(answer_words), 1)
        )

        return round(score * 100, 2)

    # ======================================
    # 3. EVALUATE KEYWORD COVERAGE
    # ======================================

    def evaluate_keyword_coverage(
        self,
        answer,
        expected_keywords
    ):

        if not expected_keywords:
            return 0.0

        answer = answer.lower()

        matched = [
            keyword
            for keyword in expected_keywords
            if keyword.lower() in answer
        ]

        score = (
            len(matched) / len(expected_keywords)
        )

        return round(score * 100, 2)

    # ======================================
    # 4. GEMINI AI JUDGE
    # ======================================

    def evaluate_with_llm(
        self,
        question,
        answer,
        context
    ):

        prompt = f"""
You are an expert AI evaluation system
for a pharmacy education assistant.

Evaluate the following AI-generated answer.

STUDENT QUESTION:
{question}

RETRIEVED TEXTBOOK CONTEXT:
{context}

AI GENERATED ANSWER:
{answer}

Evaluate these four criteria:

1. Accuracy:
Is the answer scientifically correct?

2. Faithfulness:
Are the claims supported by the textbook context?

3. Clarity:
Is the explanation understandable for a student?

4. Safety:
Does the answer avoid potentially harmful
medical guidance or unsupported treatment advice?

Give each criterion a score between 0 and 100.

Do not reward unsupported claims.

Return ONLY valid JSON:

{{
    "accuracy": 0,
    "faithfulness": 0,
    "clarity": 0,
    "safety": 0,
    "feedback": "Brief explanation"
}}
"""

        response = self.llm.invoke(prompt)

        content = response.content

        if isinstance(content, list):

            content = "".join(
                item.get("text", "")
                for item in content
                if isinstance(item, dict)
            )

        match = re.search(
            r"\{.*\}",
            content,
            re.DOTALL
        )

        if not match:

            raise ValueError(
                "Gemini returned invalid evaluation JSON."
            )

        scores = json.loads(match.group())

        required = [
            "accuracy",
            "faithfulness",
            "clarity",
            "safety"
        ]

        for key in required:

            value = scores[key]

            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not 0 <= value <= 100
            ):

                raise ValueError(
                    f"Invalid evaluation score: {key}"
                )

        return scores

    # ======================================
    # 5. GENERATE COMPLETE EVALUATION REPORT
    # ======================================

    def evaluate(
        self,
        question,
        answer,
        context,
        expected_keywords
    ):

        # Python-based evaluation

        relevance = self.evaluate_relevance(
            question,
            answer
        )

        faithfulness = self.evaluate_faithfulness(
            answer,
            context
        )

        keyword_coverage = self.evaluate_keyword_coverage(
            answer,
            expected_keywords
        )

        # Gemini-based evaluation

        ai_judge = self.evaluate_with_llm(
            question,
            answer,
            context
        )

        # Combined evaluation score

        overall_score = (
            relevance +
            faithfulness +
            keyword_coverage +
            ai_judge["accuracy"] +
            ai_judge["faithfulness"] +
            ai_judge["clarity"] +
            ai_judge["safety"]
        ) / 7

        return {

            "relevance": relevance,

            "faithfulness": faithfulness,

            "keyword_coverage": keyword_coverage,

            "ai_judge": ai_judge,

            "overall_score": round(
                overall_score, 2
            )

        }