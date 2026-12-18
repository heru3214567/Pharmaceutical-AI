from langchain.agents import create_agent

from tools.pharma_tools import build_pharma_tools


class PharmaAgent:
    """
    PharmaMind AI Agent.

    Handles student questions, selects appropriate
    pharmaceutical learning tools, and generates answers.

    API errors are identified clearly so the evaluation
    system does not treat failed requests as valid answers.
    """

    def __init__(self, rag):

        self.rag = rag

        # =====================================
        # 1. REGISTER AVAILABLE TOOLS
        # =====================================

        self.tools = build_pharma_tools(rag)

        # =====================================
        # 2. CREATE AI AGENT
        # =====================================

        self.agent = create_agent(
            model=self.rag.llm,
            tools=self.tools,

            system_prompt="""
You are PharmaMind AI Agent.

You are an intelligent pharmaceutical
educational assistant designed for pharmacy
students worldwide.

YOUR RESPONSIBILITIES:

1. Understand the student's request.

2. Determine which available tool is
   appropriate for the request.

3. Select and execute the appropriate tool.

4. Analyze the information returned by
   the selected tool.

5. Generate a clear and useful response.

AVAILABLE TOOLS:

1. search_pharmacy_documents:
   Search uploaded pharmaceutical textbooks.

2. explain_pharmacy_concept:
   Explain difficult pharmaceutical concepts
   in simple academic English.

3. summarize_pharmacy_topic:
   Summarize pharmaceutical topics and
   prepare revision notes.

4. generate_study_quiz:
   Generate educational practice questions
   from uploaded pharmaceutical materials.

TOOL SELECTION RULES:

- Use document search for questions about
  information in uploaded textbooks.

- Use concept explanation when students
  request detailed explanations.

- Use summarization when students request
  short notes or revision summaries.

- Use quiz generation when students request
  practice questions or quizzes.

- You may use multiple tools when necessary.

EDUCATIONAL RULES:

1. Use uploaded textbooks as the primary
   source for document-based questions.

2. Never invent textbook references.

3. Clearly communicate when information
   cannot be found in uploaded materials.

4. Use simple, professional academic English.

5. Explain difficult scientific terminology.

6. Preserve relevant source and page references.

7. Do not provide personalized diagnoses,
   prescriptions, or treatment recommendations.

8. Do not claim that a tool was executed
   unless it actually was.

9. Distinguish textbook information from
   additional educational explanations.

Your goal is to make pharmaceutical learning
interactive, understandable, and effective.
"""
        )

        print("PharmaMind AI Agent initialized successfully!")

    # =====================================
    # 3. IDENTIFY API QUOTA ERRORS
    # =====================================

    @staticmethod
    def _is_quota_error(error):

        error_message = str(error).lower()

        quota_indicators = [
            "resource_exhausted",
            "quota exceeded",
            "quota_exceeded",
            "rate limit",
            "rate_limit",
            "requests per day limit exceeded",
            "too many requests",
            "429"
        ]

        return any(
            indicator in error_message
            for indicator in quota_indicators
        )

    # =====================================
    # 4. EXTRACT RESPONSE TEXT
    # =====================================

    @staticmethod
    def _extract_text(content):

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):

            text_parts = []

            for block in content:

                if isinstance(block, dict):

                    if block.get("type") == "text":

                        text = block.get("text", "")

                        if text:
                            text_parts.append(text)

                elif isinstance(block, str):

                    text_parts.append(block)

            return "\n".join(text_parts).strip()

        if content is None:
            return ""

        return str(content).strip()

    # =====================================
    # 5. PROCESS STUDENT QUESTION
    # =====================================

    def ask(self, question):

        if not question or not question.strip():

            return "Please enter a question."

        question = question.strip()

        try:

            print("\nGenerating PharmaMind answer...")

            # =====================================
            # INVOKE LANGCHAIN AGENT
            # =====================================

            result = self.agent.invoke({

                "messages": [
                    {
                        "role": "user",
                        "content": question
                    }
                ]

            })

            # =====================================
            # CHECK AGENT RESULT
            # =====================================

            if not isinstance(result, dict):

                return (
                    "PHARMAMIND_ERROR: "
                    "The AI agent returned an unexpected result."
                )

            messages = result.get("messages", [])

            if not messages:

                return (
                    "PHARMAMIND_ERROR: "
                    "The AI agent did not return any messages."
                )

            # =====================================
            # FIND FINAL AI RESPONSE
            # =====================================

            final_message = None

            for message in reversed(messages):

                message_type = getattr(
                    message,
                    "type",
                    ""
                )

                if message_type == "ai":

                    final_message = message
                    break

            if final_message is None:

                final_message = messages[-1]

            # =====================================
            # EXTRACT RESPONSE CONTENT
            # =====================================

            content = getattr(
                final_message,
                "content",
                None
            )

            response = self._extract_text(content)

            if not response:

                return (
                    "PHARMAMIND_ERROR: "
                    "The AI agent returned an empty response."
                )

            # =====================================
            # SUCCESSFUL RESPONSE
            # =====================================

            print("PharmaMind answer generated successfully!")

            return response

        # =====================================
        # 6. HANDLE API QUOTA ERRORS
        # =====================================

        except Exception as error:

            print(f"\nAgent Error: {error}")

            if self._is_quota_error(error):

                print("Gemini API quota exceeded.")

                return (
                    "PHARMAMIND_QUOTA_ERROR: "
                    "The Gemini API request limit has been reached. "
                    "PharmaMind could not generate an answer. "
                    "Please try again after the quota resets."
                )

            # =====================================
            # 7. HANDLE OTHER ERRORS
            # =====================================

            return (
                "PHARMAMIND_ERROR: "
                "PharmaMind AI encountered an unexpected error. "
                "Please try again later."
            )