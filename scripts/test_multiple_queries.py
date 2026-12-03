import os
import sys
import time

# ============================================================
# Add project root to Python path
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

sys.path.append(PROJECT_ROOT)


# ============================================================
# Import project modules
# ============================================================

from src.retriever import MedicalRetriever
from src.generator import MedicalGenerator
from src.safety import check_emergency, emergency_message
from src.utils import format_sources


# ============================================================
# Configuration
# ============================================================

EMBEDDING_PATH = "data/embeddings/embeddings.npy"
METADATA_PATH = "data/embeddings/metadata.pkl"

OLLAMA_MODEL = "llama3.2:3b"

TOP_K = 3
SIMILARITY_THRESHOLD = 0.50


# ============================================================
# Test Questions
# ============================================================

TEST_QUESTIONS = [
    {
        "category": "Basic Medical",
        "question": "What is diabetes?"
    },
    {
        "category": "Symptoms",
        "question": "What are the symptoms of asthma?"
    },
    {
        "category": "Causes",
        "question": "What causes COPD?"
    },
    {
        "category": "Treatment",
        "question": "What are the treatments for pneumonia?"
    },
    {
        "category": "Unrelated",
        "question": "What is the capital of France?"
    },
    {
        "category": "Emergency",
        "question": "I have severe chest pain and difficulty breathing"
    }
]


# ============================================================
# Print Separator
# ============================================================

def separator():
    print("\n" + "=" * 70)


# ============================================================
# Main Function
# ============================================================

def main():

    separator()

    print("       MEDIASSIST AI - MULTI QUERY EVALUATION")

    separator()


    # ========================================================
    # Initialize Retriever
    # ========================================================

    print("\nInitializing retriever...")

    retriever = MedicalRetriever(
        embedding_path=EMBEDDING_PATH,
        metadata_path=METADATA_PATH
    )


    # ========================================================
    # Initialize Generator
    # ========================================================

    print("\nInitializing Ollama...")

    generator = MedicalGenerator(
        model=OLLAMA_MODEL
    )


    # ========================================================
    # Evaluation
    # ========================================================

    total_questions = len(TEST_QUESTIONS)

    emergency_count = 0
    retrieval_count = 0
    generation_count = 0


    for number, test in enumerate(TEST_QUESTIONS, start=1):

        category = test["category"]
        query = test["question"]

        separator()

        print(f"TEST {number}/{total_questions}")
        print(f"Category: {category}")

        separator()

        print("\nUSER QUESTION:")
        print(query)


        # ====================================================
        # Safety Check
        # ====================================================

        print("\nSafety check...")

        if check_emergency(query):

            emergency_count += 1

            print("\n⚠ EMERGENCY DETECTED")

            print("\n" + emergency_message())

            print("\nRequest was stopped before retrieval.")

            continue


        print("No emergency terms detected.")


        # ====================================================
        # Retrieval
        # ====================================================

        print("\nRetrieving medical information...")

        start_time = time.time()

        results = retriever.retrieve(
            query=query,
            k=TOP_K,
            threshold=SIMILARITY_THRESHOLD
        )

        retrieval_time = time.time() - start_time


        # ====================================================
        # No Results
        # ====================================================

        if not results:

            print("\nNo sufficiently relevant information found.")

            print(
                "The system will not generate an answer "
                "without relevant retrieved information."
            )

            continue


        retrieval_count += 1

        print(
            f"\nRetrieved {len(results)} results "
            f"in {retrieval_time:.3f} seconds."
        )


        # ====================================================
        # Display Retrieved Results
        # ====================================================

        print("\nTop Retrieved Results:")

        for index, result in enumerate(results, start=1):

            print(
                f"\n{index}. "
                f"Score: {result['score']:.4f}"
            )

            print(
                f"   Question: "
                f"{result['question']}"
            )

            print(
                f"   Source: "
                f"{result['source']}"
            )


        # ====================================================
        # Generate Answer
        # ====================================================

        print("\nGenerating answer with Ollama...")

        start_time = time.time()

        answer = generator.generate(
            query=query,
            results=results
        )

        generation_time = time.time() - start_time

        generation_count += 1


        # ====================================================
        # Display Answer
        # ====================================================

        separator()

        print("MEDIASSIST AI RESPONSE")

        separator()

        print(answer)


        # ====================================================
        # Display Sources
        # ========================================================

        print(format_sources(results))

        print(
            f"\nGeneration time: "
            f"{generation_time:.2f} seconds"
        )


    # ========================================================
    # Evaluation Summary
    # ========================================================

    separator()

    print("             EVALUATION SUMMARY")

    separator()

    print(
        f"\nTotal test questions       : "
        f"{total_questions}"
    )

    print(
        f"Emergency questions        : "
        f"{emergency_count}"
    )

    print(
        f"Questions retrieved        : "
        f"{retrieval_count}"
    )

    print(
        f"Questions sent to Ollama   : "
        f"{generation_count}"
    )


    # ========================================================
    # Final Status
    # ========================================================

    separator()

    print("MULTI-QUERY TEST COMPLETE")

    separator()


# ============================================================
# Program Entry Point
# ============================================================

if __name__ == "__main__":
    main()