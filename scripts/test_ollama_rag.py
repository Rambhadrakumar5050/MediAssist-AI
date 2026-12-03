import os
import sys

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
# Main Function
# ============================================================

def main():

    print("=" * 70)
    print("       OLLAMA + RAG + SAFETY MEDICAL CHATBOT")
    print("=" * 70)


    # ========================================================
    # Step 1: Initialize Retriever
    # ========================================================

    print("\nInitializing retriever...")

    retriever = MedicalRetriever(
        embedding_path=EMBEDDING_PATH,
        metadata_path=METADATA_PATH
    )


    # ========================================================
    # Step 2: Initialize Ollama Generator
    # ========================================================

    print("\nInitializing Ollama...")

    generator = MedicalGenerator(
        model=OLLAMA_MODEL
    )


    # ========================================================
    # Step 3: Ask Question
    # ========================================================

    query = "What are the symptoms of diabetes?"


    print("\n" + "=" * 70)
    print("USER QUESTION")
    print("=" * 70)

    print(query)


    # ========================================================
    # Step 4: Safety Check
    # ========================================================

    print("\nChecking safety...")

    if check_emergency(query):

        print("\n" + "=" * 70)
        print("MEDICAL SAFETY ALERT")
        print("=" * 70)

        print(emergency_message())

        print("\n" + "=" * 70)
        print("REQUEST STOPPED FOR SAFETY")
        print("=" * 70)

        return


    print("No emergency terms detected.")


    # ========================================================
    # Step 5: Retrieve Medical Information
    # ========================================================

    print("\nRetrieving medical information...")

    results = retriever.retrieve(
        query=query,
        k=TOP_K,
        threshold=SIMILARITY_THRESHOLD
    )


    # ========================================================
    # Step 6: Check Retrieval Results
    # ========================================================

    if not results:

        print("\n" + "=" * 70)
        print("NO SUFFICIENTLY RELEVANT INFORMATION FOUND")
        print("=" * 70)

        print(
            "I could not find sufficiently relevant medical "
            "information in the knowledge base to answer "
            "this question reliably."
        )

        return


    print(f"\nRetrieved {len(results)} medical sources.")


    # ========================================================
    # Step 7: Display Retrieved Information
    # ========================================================

    print("\n" + "=" * 70)
    print("RETRIEVED MEDICAL INFORMATION")
    print("=" * 70)

    for i, result in enumerate(results, start=1):

        print(f"\nSOURCE {i}")
        print("-" * 70)

        print(f"Question : {result['question']}")
        print(f"Score    : {result['score']:.4f}")
        print(f"Source   : {result['source']}")
        print(f"URL      : {result['url']}")

        print("\nMedical Information:")
        print(result["answer"])


    # ========================================================
    # Step 8: Generate Answer
    # ========================================================

    print("\nGenerating answer with Ollama...")

    answer = generator.generate(
        query=query,
        results=results
    )


    # ========================================================
    # Step 9: Format Sources
    # ========================================================

    sources = format_sources(results)


    # ========================================================
    # Step 10: Display Final Answer
    # ========================================================

    print("\n" + "=" * 70)
    print("MEDIASSIST AI RESPONSE")
    print("=" * 70)

    print(answer)


    # ========================================================
    # Step 11: Display Sources
    # ========================================================

    print("\n" + "=" * 70)
    print("SOURCES")
    print("=" * 70)

    print(sources)


    # ========================================================
    # Step 12: Display Safety Disclaimer
    # ========================================================

    print("\n" + "=" * 70)
    print("MEDICAL DISCLAIMER")
    print("=" * 70)

    print(
        "This information is for educational purposes only "
        "and is not a substitute for professional medical "
        "advice, diagnosis, or treatment."
    )


    # ========================================================
    # Step 13: Complete
    # ========================================================

    print("\n" + "=" * 70)
    print("OLLAMA + RAG + SAFETY TEST COMPLETE")
    print("=" * 70)


# ============================================================
# Program Entry Point
# ============================================================

if __name__ == "__main__":
    main()