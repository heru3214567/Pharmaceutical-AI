import chromadb
import uuid
from pathlib import Path


# Get the main project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Set the database location
DATABASE_PATH = PROJECT_ROOT / "database"

# Create the folder if it doesn't exist
DATABASE_PATH.mkdir(parents=True, exist_ok=True)


class VectorStore:

    def __init__(self):

        print("Connecting to ChromaDB...")

        self.client = chromadb.PersistentClient(
            path=str(DATABASE_PATH)
        )

        self.collection = self.client.get_or_create_collection(
            name="pharmacy_knowledge"
        )

        print("ChromaDB connected successfully!")

    def add_documents(self, chunks, embeddings, source="unknown"):

        if not chunks:
            raise ValueError("No document chunks provided.")

        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must match.")

        ids = [str(uuid.uuid4()) for _ in chunks]

        self.collection.add(
            ids=ids,
            documents=[chunk["content"] for chunk in chunks],
            embeddings=[embedding.tolist() for embedding in embeddings],
            metadatas=[
                {
                    "page": chunk["page"],
                    "source": source
                }
                for chunk in chunks
            ]
        )

        print(f"Successfully stored {len(chunks)} chunks!")

    def search(self, query_embedding, n_results=5):

        total_documents = self.collection.count()

        if total_documents == 0:
            return {
                "documents": [[]],
                "metadatas": [[]]
            }

        return self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(n_results, total_documents)
        )