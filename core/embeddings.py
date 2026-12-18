from sentence_transformers import SentenceTransformer


class EmbeddingManager:

    def __init__(self):

        print("Loading embedding model...")

        try:
            self.model = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2"
            )

            print("Embedding model loaded successfully!")

        except Exception as error:

            raise RuntimeError(
                f"Could not load the embedding model: {error}"
            ) from error

    # GENERATE DOCUMENT EMBEDDINGS
    def generate_embeddings(self, texts):

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embeddings

    # GENERATE QUESTION EMBEDDING
    def generate_query_embedding(self, question):

        embedding = self.model.encode(
            question,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embedding
