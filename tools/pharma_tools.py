from langchain.tools import tool

def build_pharma_tools(rag):

    # =====================================
    # HELPER: RETRIEVE TEXTBOOK INFORMATION
    # =====================================

    def get_context(question, n_results=5):

        if rag.vector_store.collection.count() == 0:
            return "No textbooks have been indexed yet."

        query_embedding = (
            rag.embedding_manager.generate_query_embedding(question)
        )

        results = rag.vector_store.search(
            query_embedding,
            n_results=n_results
        )

        if not results or not results.get("documents"):
            return "No relevant information found."

        documents = results["documents"][0]
        metadata = results.get("metadatas", [[]])[0]

        if not documents:
            return "No relevant information found."

        context = ""

        for index, document in enumerate(documents):

            info = metadata[index] if index < len(metadata) else {}

            context += f"""
Source: {info.get('source', 'Unknown')}
Page: {info.get('page', 'Unknown')}

Content:
{document}

------------------------
"""

        return context

    # =====================================
    # TOOL 1: DOCUMENT SEARCH
    # =====================================

    @tool
    def search_pharmacy_documents(question: str) -> str:
        """
        Search uploaded pharmaceutical textbooks
        using semantic similarity.
        """
        return get_context(question)

    # =====================================
    # TOOL 2: CONCEPT EXPLANATION
    # =====================================

    @tool
    def explain_pharmacy_concept(topic: str) -> str:
        """
        Explain a pharmaceutical concept using
        uploaded textbook content.
        """

        context = get_context(topic)

        prompt = f"""
You are PharmaMind AI.

Explain the following pharmaceutical concept
using the provided textbook information.

TOPIC:
{topic}

TEXTBOOK INFORMATION:
{context}

Instructions:
1. Use simple academic English.
2. Explain difficult terminology.
3. Organize the explanation with headings.
4. Include educational examples.
5. Do not invent textbook facts.
6. Clearly mention if the context is insufficient.
7. Do not provide personalized medical advice.
"""

        response = rag.llm.invoke(prompt)
        return str(response.content)

    # =====================================
    # TOOL 3: TOPIC SUMMARY
    # =====================================

    @tool
    def summarize_pharmacy_topic(topic: str) -> str:
        """
        Summarize a pharmaceutical topic using
        uploaded textbook information.
        """

        context = get_context(topic)

        prompt = f"""
You are PharmaMind AI.

Summarize the following pharmaceutical topic.

TOPIC:
{topic}

TEXTBOOK CONTENT:
{context}

Provide:
1. Brief introduction.
2. Important concepts.
3. Key terminology.
4. Important points to remember.
5. Short revision summary.

Use simple academic English.
Do not invent information.
"""

        response = rag.llm.invoke(prompt)
        return str(response.content)

    # =====================================
    # TOOL 4: QUIZ GENERATION
    # =====================================

    @tool
    def generate_study_quiz(
        topic: str,
        num_questions: int = 5,
        difficulty: str = "Medium"
    ) -> str:
        """
        Generate educational MCQs from indexed
        pharmaceutical textbooks.
        """

        if num_questions < 1 or num_questions > 20:
            return "Please request between 1 and 20 questions."

        if difficulty not in ["Easy", "Medium", "Hard"]:
            return "Difficulty must be Easy, Medium, or Hard."

        try:
            quiz = rag.generate_quiz(
                topic=topic,
                num_questions=num_questions,
                difficulty=difficulty
            )

            return str(quiz)

        except Exception as error:
            return f"Quiz generation failed: {str(error)}"

    # =====================================
    # RETURN ALL TOOLS
    # =====================================

    return [
        search_pharmacy_documents,
        explain_pharmacy_concept,
        summarize_pharmacy_topic,
        generate_study_quiz
    ]