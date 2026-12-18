import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from core.document_loader import load_pdf
from core.chunking import chunk_documents
from core.embeddings import EmbeddingManager
from core.vector_store import VectorStore
from core.quiz_generator import QuizGenerator

from agents.pharma_agent import PharmaAgent


load_dotenv()


class PharmaRAG:

    def __init__(self):

        # ======================================
        # 1. INITIALIZE EMBEDDING SYSTEM
        # ======================================

        self.embedding_manager = EmbeddingManager()

        # ======================================
        # 2. INITIALIZE VECTOR DATABASE
        # ======================================

        self.vector_store = VectorStore()

        # ======================================
        # 3. GET GOOGLE API KEY
        # ======================================

        api_key = os.getenv("GOOGLE_API_KEY")

        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY not found. Check your .env file."
            )

        # ======================================
        # 4. INITIALIZE GEMINI
        # ======================================

        self.llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash",
            google_api_key=api_key,
            temperature=0.3
        )

        # ======================================
        # 5. INITIALIZE QUIZ GENERATOR
        # ======================================

        self.quiz_generator = QuizGenerator(self.llm)

        # ======================================
        # 6. INITIALIZE PHARMAMIND AI AGENT
        # ======================================

        self.pharma_agent = PharmaAgent(self)

        print("PharmaMind AI RAG system initialized!")
        print("PharmaMind AI Agent is ready!")

    # ======================================
    # 1. INDEX PDF DOCUMENT
    # ======================================

    def ingest_pdf(self, file_path):

        documents = load_pdf(file_path)

        if not documents:
            raise ValueError(
                "No text was extracted from the PDF."
            )

        chunks = chunk_documents(documents)

        if not chunks:
            raise ValueError(
                "No chunks were generated."
            )

        texts = [
            chunk["content"] for chunk in chunks
        ]

        embeddings = (
            self.embedding_manager.generate_embeddings(texts)
        )

        source = os.path.basename(file_path)

        self.vector_store.add_documents(
            chunks,
            embeddings,
            source=source
        )

        return f"Successfully indexed {source}!"

    # ======================================
    # 2. RETRIEVE INFORMATION
    # ======================================

    def retrieve(self, question):

        query_embedding = (
            self.embedding_manager.generate_query_embedding(
                question
            )
        )

        return self.vector_store.search(
            query_embedding,
            n_results=5
        )

    # ======================================
    # 3. ASK PHARMAMIND AI AGENT
    # ======================================

    def ask(self, question):

        if not question or not question.strip():
            return "Please enter a question."

        # Check whether textbooks are indexed
        if self.vector_store.collection.count() == 0:
            return (
                "Please upload and index pharmaceutical "
                "textbooks before asking questions."
            )

        # Send the question to the AI Agent
        answer = self.pharma_agent.ask(
            question.strip()
        )

        return answer

    # ======================================
    # 4. GENERATE TOPIC-SPECIFIC QUIZ
    # ======================================

    def generate_quiz(
        self,
        topic,
        num_questions=5,
        difficulty="Medium"
    ):

        # Check whether textbooks are indexed
        if self.vector_store.collection.count() == 0:
            raise ValueError(
                "Please upload and index pharmacy textbooks first."
            )

        if not topic or not topic.strip():
            raise ValueError(
                "Please enter a quiz topic."
            )

        # Validate number of questions
        if not isinstance(num_questions, int):
            raise ValueError(
                "Number of questions must be an integer."
            )

        if num_questions < 1 or num_questions > 20:
            raise ValueError(
                "Please request between 1 and 20 questions."
            )

        # Validate difficulty
        allowed_difficulties = [
            "Easy",
            "Medium",
            "Hard"
        ]

        if difficulty not in allowed_difficulties:
            raise ValueError(
                "Difficulty must be Easy, Medium, or Hard."
            )

        # Generate embedding from requested topic
        query_embedding = (
            self.embedding_manager.generate_query_embedding(
                topic.strip()
            )
        )

        # Search ChromaDB for relevant textbook content
        results = self.vector_store.search(
            query_embedding,
            n_results=10
        )

        if not results or not results.get("documents"):
            raise ValueError(
                f"No textbook information found for: {topic}"
            )

        documents = results["documents"][0]
        metadata = results["metadatas"][0]

        if not documents:
            raise ValueError(
                f"No relevant study material found for: {topic}"
            )

        # Build topic-specific study context
        context = ""

        for document, info in zip(documents, metadata):

            context += f"""
Source: {info.get('source', 'Unknown')}
Page: {info.get('page', 'Unknown')}

{document}

-------------------------
"""

        if not context.strip():
            raise ValueError(
                "No indexed pharmacy materials found."
            )

        # Generate quiz using retrieved textbook content
        quiz = self.quiz_generator.generate_quiz(
            context=context,
            num_questions=num_questions,
            difficulty=difficulty,
            topic=topic
        )

        return quiz