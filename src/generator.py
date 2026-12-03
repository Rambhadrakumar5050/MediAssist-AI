# ============================================================
# Medical RAG Generator
# Ollama + Grounded Medical Question Answering
# ============================================================

import time
import requests


# ============================================================
# Configuration
# ============================================================

OLLAMA_URL = "http://localhost:11434/api/generate"

DEFAULT_MODEL = "llama3.2:3b"

DISCLAIMER = (
    "This information is for educational purposes only "
    "and is not a substitute for professional medical "
    "advice, diagnosis, or treatment."
)


# ============================================================
# Medical Generator
# ============================================================

class MedicalGenerator:

    def __init__(
        self,
        model=DEFAULT_MODEL,
        ollama_url=OLLAMA_URL,
    ):

        print("\n======================================")
        print("Initializing Medical RAG Generator")
        print("======================================")

        self.model = model
        self.ollama_url = ollama_url

        print(
            f"Ollama model: {self.model}"
        )

        print(
            f"Ollama URL: {self.ollama_url}"
        )

        if not self.check_ollama():

            raise RuntimeError(
                "Ollama is not available or "
                f"model '{self.model}' is not installed."
            )

        print(
            "Medical RAG Generator initialized successfully."
        )


    # ========================================================
    # Check Ollama
    # ========================================================

    def check_ollama(self):

        try:

            response = requests.get(
                "http://localhost:11434/api/tags",
                timeout=10,
            )

            if response.status_code != 200:

                return False

            data = response.json()

            models = data.get(
                "models",
                [],
            )

            available_models = [
                model.get("name", "")
                for model in models
            ]

            for available_model in available_models:

                if (
                    available_model == self.model
                    or available_model.startswith(
                        self.model + ":"
                    )
                ):

                    print(
                        f"Ollama model "
                        f"'{self.model}' is available."
                    )

                    return True

            print(
                f"WARNING: Ollama model "
                f"'{self.model}' was not found."
            )

            return False

        except Exception as error:

            print(
                f"WARNING: Could not connect to Ollama: "
                f"{error}"
            )

            return False


    # ========================================================
    # Clean Text
    # ========================================================

    def clean_text(
        self,
        text,
    ):

        if not isinstance(
            text,
            str,
        ):

            return ""

        return " ".join(
            text.split()
        ).strip()


    # ========================================================
    # Build Medical Context
    # ========================================================

    def build_context(
        self,
        results,
    ):

        if not results:

            return ""

        context_parts = []

        seen_answers = set()

        context_number = 0


        for result in results:

            answer = self.clean_text(
                result.get(
                    "answer",
                    "",
                )
            )

            question = self.clean_text(
                result.get(
                    "question",
                    "",
                )
            )

            source = self.clean_text(
                result.get(
                    "source",
                    "Unknown source",
                )
            )

            url = result.get(
                "url",
                "",
            )

            if not answer:

                continue


            # ------------------------------------------------
            # Avoid duplicate medical information
            # ------------------------------------------------

            answer_key = answer.lower()

            if answer_key in seen_answers:

                continue

            seen_answers.add(
                answer_key
            )


            context_number += 1


            block = (
                f"MEDICAL SOURCE {context_number}\n"
                f"Question: {question}\n"
                f"Medical information: {answer}\n"
                f"Source: {source}\n"
            )

            if url:

                block += (
                    f"Source URL: {url}\n"
                )


            # ------------------------------------------------
            # Knowledge Graph supporting evidence
            # ------------------------------------------------

            kg_support = result.get(
                "kg_support",
                [],
            )

            if kg_support:

                support_count = 0

                for support in kg_support:

                    if support_count >= 2:

                        break

                    support_answer = self.clean_text(
                        support.get(
                            "answer",
                            "",
                        )
                    )

                    if not support_answer:

                        continue

                    support_key = (
                        support_answer.lower()
                    )

                    if support_key in seen_answers:

                        continue

                    seen_answers.add(
                        support_key
                    )

                    support_source = self.clean_text(
                        support.get(
                            "source",
                            "Knowledge Graph",
                        )
                    )

                    block += (
                        "\nSupporting medical information:\n"
                        f"{support_answer}\n"
                        f"Supporting source: "
                        f"{support_source}\n"
                    )

                    support_count += 1


            context_parts.append(
                block
            )


        return "\n\n".join(
            context_parts
        )


    # ========================================================
    # Build Prompt
    # ========================================================

    def build_prompt(
        self,
        query,
        context,
    ):

        prompt = f"""
You are MediAssist AI, a medical information assistant.

Your task is to answer the user's question using ONLY the
medical information supplied in the source material below.

USER QUESTION:
{query}

MEDICAL SOURCE MATERIAL:
{context}

IMPORTANT INSTRUCTIONS:

1. Answer the user's question directly and clearly.

2. Use only information supported by the supplied medical
   source material.

3. Do NOT invent medical facts.

4. Do NOT add information from your own general knowledge
   when it is not supported by the supplied sources.

5. If the supplied sources contain enough information to
   answer the question, give the answer normally.

6. ONLY state that there is insufficient information when
   the supplied sources genuinely contain no adequate
   information for answering the user's question.

7. NEVER say that the information is insufficient after
   already providing a supported answer.

8. Do NOT discuss the retrieval process.

9. Do NOT mention:
   - FAISS
   - Knowledge Graph
   - RAG
   - retrieved context
   - source material
   - internal system
   - prompts
   - embeddings
   - ranking
   - reranking

10. Do not diagnose the user.

11. Do not provide personalized medical treatment.

12. Do not tell the user which medication they personally
    should take.

13. General medical information about diseases, symptoms,
    causes, diagnosis, prevention, and treatments may be
    provided when directly supported by the supplied sources.

14. Keep the answer concise and easy to understand.

15. Use bullet points when they improve readability.

16. Do not repeat the same information unnecessarily.

17. Do not add an unnecessary conclusion.

18. Do not create a separate "insufficient information"
    statement if you have already answered the question.

19. At the end of the response, include exactly this
    disclaimer:

{DISCLAIMER}

Now provide the answer.
"""

        return prompt.strip()


    # ========================================================
    # Generate Answer
    # ========================================================

    def generate(
        self,
        query,
        context,
    ):

        start_time = time.time()


        # ----------------------------------------------------
        # Validate query
        # ----------------------------------------------------

        if not isinstance(
            query,
            str,
        ):

            query = str(
                query
            )

        query = query.strip()


        if not query:

            return {
                "answer": DISCLAIMER,
                "sources": [],
                "generation_time": 0.0,
            }


        # ----------------------------------------------------
        # Handle empty context
        # ----------------------------------------------------

        if not context:

            return {
                "answer": (
                    "I could not find sufficiently "
                    "relevant medical information "
                    "in my knowledge base to answer "
                    "this question reliably.\n\n"
                    + DISCLAIMER
                ),
                "sources": [],
                "generation_time": 0.0,
            }


        # ----------------------------------------------------
        # Build prompt
        # ----------------------------------------------------

        source_records = context if isinstance(context, list) else []
        context_text = self.build_context(context) if isinstance(context, list) else context
        if not context_text.strip():
            return {"answer": "Insufficient medical evidence.\n\n" + DISCLAIMER, "sources": [], "generation_time": 0.0}
        prompt = self.build_prompt(query=query, context=context_text)


        # ----------------------------------------------------
        # Ollama request
        # ----------------------------------------------------

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "top_p": 0.9,
            },
        }


        try:

            response = requests.post(
                self.ollama_url,
                json=payload,
                timeout=120,
            )

            response.raise_for_status()

            data = response.json()

            answer = data.get(
                "response",
                "",
            ).strip()


            # ------------------------------------------------
            # Fallback
            # ------------------------------------------------

            if not answer:

                answer = (
                    "I was unable to generate a "
                    "reliable response from the "
                    "available medical information."
                )


            # ------------------------------------------------
            # Remove accidental repeated disclaimer
            # ------------------------------------------------

            answer = answer.replace(
                DISCLAIMER,
                "",
            ).strip()


            # ------------------------------------------------
            # Remove contradictory insufficiency statements
            # only when an actual answer exists.
            #
            # This is a safety cleanup for the specific
            # failure mode seen with the local model.
            # ------------------------------------------------

            # ------------------------------------------------
            # Guarantee disclaimer
            # ------------------------------------------------

            if DISCLAIMER not in answer:

                answer = (
                    answer
                    + "\n\n"
                    + DISCLAIMER
                )


            generation_time = (
                time.time()
                - start_time
            )


            return {
                "answer": answer,
                "sources": self.extract_sources(source_records),
                "generation_time": generation_time,
            }


        except requests.exceptions.Timeout:

            generation_time = (
                time.time()
                - start_time
            )

            return {
                "answer": (
                    "The medical language model "
                    "took too long to respond. "
                    "Please try again."
                    "\n\n"
                    + DISCLAIMER
                ),
                "sources": self.extract_sources(source_records),
                "generation_time": generation_time,
            }


        except requests.exceptions.RequestException as error:

            generation_time = (
                time.time()
                - start_time
            )

            return {
                "answer": (
                    "I could not connect to the "
                    "medical language model."
                    "\n\n"
                    + DISCLAIMER
                ),
                "sources": self.extract_sources(source_records),
                "generation_time": generation_time,
            }


        except Exception as error:

            generation_time = (
                time.time()
                - start_time
            )

            print(
                f"Generation error: {error}"
            )

            return {
                "answer": (
                    "An unexpected error occurred "
                    "while generating the response."
                    "\n\n"
                    + DISCLAIMER
                ),
                "sources": self.extract_sources(source_records),
                "generation_time": generation_time,
            }


    # ========================================================
    # Backward-Compatible Alias
    # ========================================================

    def generate_answer(
        self,
        query,
        context,
    ):

        return self.generate(
            query,
            context,
        )


    # ========================================================
    # Extract Sources
    # ========================================================

    def extract_sources(
        self,
        context,
    ):

        sources = []

        if not isinstance(
            context,
            list,
        ):

            return sources


        seen = set()


        for result in context:

            if not isinstance(
                result,
                dict,
            ):

                continue


            source = result.get(
                "source",
                "Unknown source",
            )

            url = result.get(
                "url",
                "",
            )


            key = (
                source,
                url,
            )


            if key in seen:

                continue


            seen.add(
                key
            )


            sources.append(
                {
                    "source": source,
                    "url": url,
                }
            )


        return sources


# ============================================================
# Standalone Test
# ============================================================

if __name__ == "__main__":

    print(
        "\n======================================"
    )

    print(
        "Medical Generator Test"
    )

    print(
        "======================================"
    )


    generator = MedicalGenerator(
        model="llama3.2:3b"
    )


    test_context = [
        {
            "question": "What are the symptoms of asthma?",
            "answer": (
                "The symptoms of asthma include "
                "coughing, wheezing, chest tightness, "
                "and shortness of breath."
            ),
            "source": "NHLBI",
            "url": "http://www.nhlbi.nih.gov/",
        }
    ]


    context = generator.build_context(
        test_context
    )


    result = generator.generate(
        "What are the symptoms of asthma?",
        context,
    )


    print(
        "\n======================================"
    )

    print(
        "GENERATED ANSWER"
    )

    print(
        "======================================"
    )

    print(
        result["answer"]
    )


    print(
        "\nGeneration time:"
    )

    print(
        f"{result['generation_time']:.2f} seconds"
    )


    print(
        "\nSources:"
    )

    for source in result["sources"]:

        print(
            f"- {source['source']}: "
            f"{source['url']}"
        )