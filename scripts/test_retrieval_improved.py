import os
import sys


# ============================================================
# Project Root
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

sys.path.append(PROJECT_ROOT)


# ============================================================
# Import
# ============================================================

from src.retriever import MedicalRetriever


# ============================================================
# Configuration
# ============================================================

EMBEDDING_PATH = (
    "data/embeddings/embeddings.npy"
)

METADATA_PATH = (
    "data/embeddings/metadata.pkl"
)


# ============================================================
# Test Questions
# ============================================================

TEST_QUERIES = [

    "how to get relieved from fever",

    "What are the symptoms of diabetes?",

    "What are the symptoms of asthma?",

    "What causes COPD?",

    "What are the treatments for pneumonia?",

    "What is the capital of France?"
]


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)

    print(
        "       TOPIC-AWARE MEDICAL RETRIEVAL TEST"
    )

    print("=" * 70)


    # --------------------------------------------------------
    # Initialize
    # --------------------------------------------------------

    print("\nInitializing retriever...\n")

    retriever = MedicalRetriever(
        embedding_path=EMBEDDING_PATH,
        metadata_path=METADATA_PATH
    )


    # --------------------------------------------------------
    # Run tests
    # --------------------------------------------------------

    for number, query in enumerate(
        TEST_QUERIES,
        start=1
    ):

        print("\n" + "=" * 70)

        print(
            f"TEST {number}/{len(TEST_QUERIES)}"
        )

        print("=" * 70)

        print(
            f"\nUSER QUESTION:\n{query}"
        )


        results = retriever.retrieve(
            query=query,
            k=5,
            threshold=0.50
        )


        # ----------------------------------------------------
        # No results
        # ----------------------------------------------------

        if not results:

            print(
                "\nNO SUFFICIENTLY RELEVANT "
                "MEDICAL RESULTS FOUND."
            )

            continue


        print(
            f"\nRetrieved {len(results)} results:"
        )


        # ----------------------------------------------------
        # Display results
        # ----------------------------------------------------

        for index, result in enumerate(
            results,
            start=1
        ):

            print(
                "\n" + "-" * 70
            )

            print(
                f"RESULT {index}"
            )

            print(
                f"Final Score    : "
                f"{result['score']:.4f}"
            )

            print(
                f"Semantic Score : "
                f"{result['semantic_score']:.4f}"
            )

            print(
                f"Keyword Score  : "
                f"{result['keyword_score']:.4f}"
            )

            print(
                f"Topic Score    : "
                f"{result['topic_score']:.4f}"
            )

            print(
                f"Intent Score   : "
                f"{result['intent_score']:.4f}"
            )

            print(
                f"Focus Score    : "
                f"{result['focus_score']:.4f}"
            )

            print(
                f"Question       : "
                f"{result['question']}"
            )

            print(
                f"Source         : "
                f"{result['source']}"
            )

            print(
                f"URL            : "
                f"{result['url']}"
            )


    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print(
        "TOPIC-AWARE RETRIEVAL TEST COMPLETE"
    )

    print("=" * 70)


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    main()