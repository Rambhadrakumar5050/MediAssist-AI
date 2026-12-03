import os
import sys

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

from src.embeddings import EmbeddingModel


def main():

    print("=" * 60)
    print("       TESTING SENTENCE EMBEDDINGS")
    print("=" * 60)

    model = EmbeddingModel()

    sentences = [
        "What are the symptoms of diabetes?",
        "How can I know if I have diabetes?",
        "What is the capital of France?"
    ]

    print("\nCreating embeddings...\n")

    embeddings = model.encode(sentences)

    print("\nEmbedding shape:")
    print(embeddings.shape)

    print("\nFirst embedding:")
    print(embeddings[0])

    print("\nNumber of dimensions:")
    print(embeddings.shape[1])

    print("\n" + "=" * 60)
    print("Embedding test completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()