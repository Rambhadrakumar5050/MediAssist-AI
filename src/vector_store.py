import faiss
import numpy as np


class VectorStore:

    def __init__(self, embeddings):

        # FAISS works with float32
        self.embeddings = embeddings.astype(
            "float32"
        )

        # Number of dimensions
        dimension = self.embeddings.shape[1]

        # Inner Product index
        # Since embeddings are normalized,
        # Inner Product = Cosine Similarity
        self.index = faiss.IndexFlatIP(
            dimension
        )

        # Add all embeddings to FAISS
        self.index.add(
            self.embeddings
        )

        print(
            f"FAISS index created with "
            f"{self.index.ntotal} vectors."
        )

    def search(
        self,
        query_embedding,
        k=5
    ):

        # Convert query to float32
        query_embedding = np.array(
            [query_embedding],
            dtype="float32"
        )

        # Search
        scores, indices = self.index.search(
            query_embedding,
            k
        )

        return scores[0], indices[0]