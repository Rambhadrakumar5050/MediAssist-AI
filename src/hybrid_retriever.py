# ============================================================
# Hybrid Medical Retriever
#
# Combines:
#   1. FAISS + semantic/reranked retrieval
#   2. Medical Knowledge Graph retrieval
#
# FAISS remains the PRIMARY retrieval system.
# Knowledge Graph provides SUPPORTING structured evidence.
#
# Features:
#   - Intent-aware KG filtering
#   - Duplicate evidence removal
#   - FAISS + KG evidence fusion
#   - Medical-topic consistency
#   - Out-of-domain filtering preserved
# ============================================================

import os
import sys
import re


# ============================================================
# Project Path
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)


# ============================================================
# Imports
# ============================================================

from src.retriever import MedicalRetriever, evidence_id, explicit_topic

from src.knowledge_retriever import (
    MedicalKnowledgeGraphRetriever
)


# ============================================================
# Default Paths
# ============================================================

DEFAULT_EMBEDDING_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "embeddings",
    "embeddings.npy"
)

DEFAULT_METADATA_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "embeddings",
    "metadata.pkl"
)

DEFAULT_GRAPH_PATH = os.path.join(
    PROJECT_ROOT,
    "knowledge_graph",
    "medical_graph.pkl"
)


# ============================================================
# Hybrid Retriever
# ============================================================

class HybridMedicalRetriever:

    def __init__(
        self,
        embedding_path=None,
        metadata_path=None,
        graph_path=None
    ):

        print(
            "\n======================================"
        )

        print(
            "Initializing Hybrid Medical Retriever"
        )

        print(
            "======================================"
        )

        if embedding_path is None:
            embedding_path = DEFAULT_EMBEDDING_PATH

        if metadata_path is None:
            metadata_path = DEFAULT_METADATA_PATH

        if graph_path is None:
            graph_path = DEFAULT_GRAPH_PATH

        # ----------------------------------------------------
        # Validate files
        # ----------------------------------------------------

        if not os.path.exists(embedding_path):
            raise FileNotFoundError(
                "Embedding file not found:\n"
                f"{embedding_path}"
            )

        if not os.path.exists(metadata_path):
            raise FileNotFoundError(
                "Metadata file not found:\n"
                f"{metadata_path}"
            )

        if not os.path.exists(graph_path):
            raise FileNotFoundError(
                "Knowledge Graph file not found:\n"
                f"{graph_path}"
            )

        print("\nEmbedding file:")
        print(embedding_path)

        print("\nMetadata file:")
        print(metadata_path)

        print("\nKnowledge Graph:")
        print(graph_path)

        # ----------------------------------------------------
        # FAISS
        # ----------------------------------------------------

        print("\nInitializing FAISS retriever...")

        self.faiss_retriever = MedicalRetriever(
            embedding_path=embedding_path,
            metadata_path=metadata_path
        )

        # ----------------------------------------------------
        # Knowledge Graph
        # ----------------------------------------------------

        print(
            "\nInitializing Knowledge Graph retriever..."
        )

        self.graph_retriever = (
            MedicalKnowledgeGraphRetriever(
                graph_path=graph_path
            )
        )

        print(
            "\nHybrid Medical Retriever initialized "
            "successfully."
        )


    # ========================================================
    # Text Normalization
    # ========================================================

    def normalize_text(self, text):

        if not isinstance(text, str):
            return ""

        text = text.lower()

        text = re.sub(
            r"[^a-z0-9\s]",
            " ",
            text
        )

        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip()


    # ========================================================
    # Tokenization
    # ========================================================

    def tokenize(self, text):

        text = self.normalize_text(text)

        if not text:
            return set()

        return set(text.split())


    # ========================================================
    # Extract Query Intent
    # ========================================================

    def detect_intent(self, query):

        query = self.normalize_text(query)

        # ----------------------------------------------------
        # Symptoms
        # ----------------------------------------------------

        symptom_patterns = [
            "symptom",
            "symptoms",
            "sign",
            "signs",
            "how do i know",
            "what does it feel like",
            "warning signs"
        ]

        for pattern in symptom_patterns:

            if pattern in query:
                return "symptoms"

        # ----------------------------------------------------
        # Causes
        # ----------------------------------------------------

        cause_patterns = [
            "cause",
            "causes",
            "caused by",
            "why does",
            "why do",
            "risk factor",
            "risk factors"
        ]

        for pattern in cause_patterns:

            if pattern in query:
                return "causes"

        # ----------------------------------------------------
        # Treatment
        # ----------------------------------------------------

        treatment_patterns = [
            "treatment",
            "treatments",
            "treat",
            "treated",
            "therapy",
            "therapies",
            "medicine",
            "medicines",
            "medication",
            "medications",
            "how to treat"
        ]

        for pattern in treatment_patterns:

            if pattern in query:
                return "treatment"

        # ----------------------------------------------------
        # Diagnosis
        # ----------------------------------------------------

        diagnosis_patterns = [
            "diagnose",
            "diagnosis",
            "diagnostic",
            "test",
            "tests",
            "testing",
            "how is it diagnosed"
        ]

        for pattern in diagnosis_patterns:

            if pattern in query:
                return "diagnosis"

        # ----------------------------------------------------
        # Prevention
        # ----------------------------------------------------

        prevention_patterns = [
            "prevent",
            "prevention",
            "avoid",
            "reduce risk",
            "how to avoid"
        ]

        for pattern in prevention_patterns:

            if pattern in query:
                return "prevention"

        # ----------------------------------------------------
        # Definition
        # ----------------------------------------------------

        definition_patterns = [
            "what is",
            "what are",
            "define",
            "definition",
            "meaning",
            "tell me about"
        ]

        for pattern in definition_patterns:

            if pattern in query:
                return "definition"

        return "general"


    # ========================================================
    # Check Whether KG Topic Matches Query Intent
    # ========================================================

    def topic_matches_intent(
        self,
        topic,
        intent
    ):

        topic = self.normalize_text(topic)

        if not topic:
            return False

        if intent == "symptoms":

            return any(
                word in topic
                for word in [
                    "symptom",
                    "symptoms",
                    "sign",
                    "signs"
                ]
            )

        if intent == "causes":

            return any(
                word in topic
                for word in [
                    "cause",
                    "causes",
                    "risk factor",
                    "risk factors"
                ]
            )

        if intent == "treatment":

            return any(
                word in topic
                for word in [
                    "treatment",
                    "treatments",
                    "therapy",
                    "therapies",
                    "medication",
                    "medications"
                ]
            )

        if intent == "diagnosis":

            return any(
                word in topic
                for word in [
                    "diagnos",
                    "test",
                    "testing"
                ]
            )

        if intent == "prevention":

            return any(
                word in topic
                for word in [
                    "prevent",
                    "prevention",
                    "avoid"
                ]
            )

        if intent == "definition":

            # A general disease topic is appropriate
            # for a definition question.
            return True

        return True


    # ========================================================
    # Determine Whether KG Result Is Relevant to Intent
    # ========================================================

    def kg_result_is_intent_relevant(
        self,
        kg_result,
        intent
    ):

        topic = kg_result.get(
            "topic",
            ""
        )

        question = kg_result.get(
            "question",
            ""
        )

        answer = kg_result.get(
            "answer",
            ""
        )

        combined_text = (
            f"{topic} "
            f"{question} "
            f"{answer[:500]}"
        )

        combined_text = self.normalize_text(
            combined_text
        )

        # ----------------------------------------------------
        # Definition/general questions
        # ----------------------------------------------------

        if intent in [
            "definition",
            "general"
        ]:

            return True

        # ----------------------------------------------------
        # Intent-specific filtering
        # ----------------------------------------------------

        if self.topic_matches_intent(
            topic,
            intent
        ):

            return True

        # ----------------------------------------------------
        # If topic does not explicitly contain intent,
        # inspect the question.
        # ----------------------------------------------------

        if self.topic_matches_intent(
            question,
            intent
        ):

            return True

        # ----------------------------------------------------
        # Inspect answer text for strong intent terms.
        # ----------------------------------------------------

        intent_terms = {

            "symptoms": [
                "symptom",
                "symptoms",
                "signs",
                "sign"
            ],

            "causes": [
                "cause",
                "causes",
                "risk factor",
                "risk factors"
            ],

            "treatment": [
                "treatment",
                "treatments",
                "therapy",
                "medication",
                "medications"
            ],

            "diagnosis": [
                "diagnosis",
                "diagnose",
                "diagnostic",
                "test",
                "testing"
            ],

            "prevention": [
                "prevent",
                "prevention",
                "avoid"
            ]
        }

        terms = intent_terms.get(
            intent,
            []
        )

        for term in terms:

            if term in combined_text:
                return True

        return False


    # ========================================================
    # Extract Main Medical Topic From Query
    # ========================================================

    def extract_query_topic(self, query):

        query = self.normalize_text(query)

        intent = self.detect_intent(
            query
        )

        topic = query

        # ----------------------------------------------------
        # Remove common question words
        # ----------------------------------------------------

        removable = [
            "what",
            "what is",
            "what are",
            "how",
            "how to",
            "why",
            "which",
            "tell me",
            "can you",
            "please",
            "the",
            "is",
            "are",
            "do",
            "does",
            "of",
            "for"
        ]

        for word in removable:

            topic = re.sub(
                r"\b"
                + re.escape(word)
                + r"\b",
                " ",
                topic
            )

        # ----------------------------------------------------
        # Remove intent words
        # ----------------------------------------------------

        intent_words = {

            "symptoms": [
                "symptom",
                "symptoms",
                "sign",
                "signs"
            ],

            "causes": [
                "cause",
                "causes",
                "caused",
                "risk",
                "factor",
                "factors"
            ],

            "treatment": [
                "treatment",
                "treatments",
                "treat",
                "treated",
                "therapy",
                "therapies",
                "medicine",
                "medicines",
                "medication",
                "medications"
            ],

            "diagnosis": [
                "diagnose",
                "diagnosis",
                "diagnostic",
                "test",
                "tests",
                "testing"
            ],

            "prevention": [
                "prevent",
                "prevention",
                "avoid"
            ]
        }

        for word in intent_words.get(
            intent,
            []
        ):

            topic = re.sub(
                r"\b"
                + re.escape(word)
                + r"\b",
                " ",
                topic
            )

        topic = re.sub(
            r"\s+",
            " ",
            topic
        ).strip()

        return topic


    # ========================================================
    # Answer Similarity
    # ========================================================

    def answer_similarity(
        self,
        answer_a,
        answer_b
    ):

        a = self.normalize_text(
            answer_a
        )[:1200]

        b = self.normalize_text(
            answer_b
        )[:1200]

        if not a or not b:
            return 0.0

        if a == b:
            return 1.0

        if (
            a.startswith(b[:300])
            or b.startswith(a[:300])
        ):
            return 0.95

        tokens_a = set(
            a.split()
        )

        tokens_b = set(
            b.split()
        )

        if not tokens_a or not tokens_b:
            return 0.0

        intersection = (
            tokens_a.intersection(
                tokens_b
            )
        )

        union = (
            tokens_a.union(
                tokens_b
            )
        )

        return (
            len(intersection)
            / len(union)
        )


    # ========================================================
    # Question Similarity
    # ========================================================

    def question_similarity(
        self,
        question_a,
        question_b
    ):

        a = self.tokenize(
            question_a
        )

        b = self.tokenize(
            question_b
        )

        if not a or not b:
            return 0.0

        if a == b:
            return 1.0

        return (
            len(a.intersection(b))
            / len(a.union(b))
        )


    # ========================================================
    # Detect KG Support For FAISS Result
    # ========================================================

    def kg_supports_faiss(
        self,
        faiss_result,
        kg_result
    ):

        faiss_question = faiss_result.get(
            "question",
            ""
        )

        kg_question = kg_result.get(
            "question",
            ""
        )

        faiss_answer = faiss_result.get(
            "answer",
            ""
        )

        kg_answer = kg_result.get(
            "answer",
            ""
        )

        question_score = (
            self.question_similarity(
                faiss_question,
                kg_question
            )
        )

        answer_score = (
            self.answer_similarity(
                faiss_answer,
                kg_answer
            )
        )

        faiss_source = self.normalize_text(
            faiss_result.get(
                "source",
                ""
            )
        )

        kg_source = self.normalize_text(
            kg_result.get(
                "source",
                ""
            )
        )

        same_source = (
            bool(faiss_source)
            and bool(kg_source)
            and faiss_source == kg_source
        )

        faiss_url = (
            faiss_result.get(
                "url",
                ""
            )
            or ""
        ).strip()

        kg_url = (
            kg_result.get(
                "url",
                ""
            )
            or ""
        ).strip()

        same_url = (
            bool(faiss_url)
            and bool(kg_url)
            and faiss_url == kg_url
        )

        if answer_score >= 0.80:
            return True

        if same_url and answer_score >= 0.50:
            return True

        return False


    # ========================================================
    # Attach KG Support To FAISS
    # ========================================================

    def attach_kg_support(
        self,
        faiss_result,
        kg_results
    ):

        supporting_evidence = []

        for kg_result in kg_results:

            if not kg_result.get(
                "intent_relevant",
                True
            ):
                continue

            if self.kg_supports_faiss(
                faiss_result,
                kg_result
            ):

                supporting_evidence.append(
                    {
                        "evidence_id": evidence_id(kg_result.get("answer", "")),
                        "topic": kg_result.get(
                            "topic",
                            ""
                        ),
                        "score": kg_result.get(
                            "score",
                            0.0
                        ),
                        "source": kg_result.get(
                            "source",
                            ""
                        ),
                        "url": kg_result.get(
                            "url",
                            ""
                        ),
                        "answer": kg_result.get(
                            "answer",
                            ""
                        )
                    }
                )

        # ----------------------------------------------------
        # Remove duplicate support
        # ----------------------------------------------------

        unique_support = []

        for item in supporting_evidence:

            duplicate = False

            for existing in unique_support:

                similarity = (
                    self.answer_similarity(
                        item.get(
                            "answer",
                            ""
                        ),
                        existing.get(
                            "answer",
                            ""
                        )
                    )
                )

                if similarity >= 0.80:
                    duplicate = True
                    break

            if not duplicate:
                unique_support.append(
                    item
                )

        # ----------------------------------------------------
        # Create result
        # ----------------------------------------------------

        result = dict(
            faiss_result
        )

        result[
            "retrieval_method"
        ] = "FAISS"

        result[
            "kg_support"
        ] = unique_support

        result[
            "kg_support_count"
        ] = len(
            unique_support
        )

        result[
            "kg_supported"
        ] = bool(
            unique_support
        )

        result[
            "hybrid_score"
        ] = float(
            faiss_result.get(
                "score",
                0.0
            )
        )

        # ----------------------------------------------------
        # Small support bonus.
        #
        # KG never dominates FAISS.
        # ----------------------------------------------------

        if unique_support:

            result[
                "retrieval_method"
            ] = "FAISS + Knowledge Graph"

            result[
                "hybrid_score"
            ] = min(
                float(
                    faiss_result.get(
                        "score",
                        0.0
                    )
                ) + 0.05,
                1.20
            )

        return result


    # ========================================================
    # KG Result Already Represented?
    # ========================================================

    def kg_result_already_represented(
        self,
        kg_result,
        faiss_results
    ):

        for faiss_result in faiss_results:

            if self.kg_supports_faiss(
                faiss_result,
                kg_result
            ):
                return True

        return False


    # ========================================================
    # Prepare Independent KG Result
    # ========================================================

    def prepare_independent_kg_result(
        self,
        kg_result
    ):

        question = kg_result.get(
            "question",
            ""
        )

        answer = kg_result.get(
            "answer",
            ""
        )

        topic = kg_result.get(
            "topic",
            ""
        )

        source = kg_result.get(
            "source",
            ""
        )

        url = kg_result.get(
            "url",
            ""
        )

        graph_score = float(
            kg_result.get(
                "score",
                0.0
            )
        )

        if not question:

            if topic:

                question = (
                    f"Information about {topic}"
                )

            else:

                question = (
                    "Medical information"
                )

        normalized_score = min(
            graph_score / 4.0,
            1.0
        )

        if kg_result.get(
            "intent_topic_match",
            False
        ):

            normalized_score += 0.05

        normalized_score = min(
            normalized_score,
            0.95
        )

        return {
            "evidence_id": evidence_id(answer),
            "question": question,
            "answer": answer,
            "source": source,
            "url": url,
            "score": normalized_score,
            "faiss_score": 0.0,
            "graph_score": graph_score,
            "hybrid_score": normalized_score,
            "retrieval_method": (
                "Knowledge Graph"
            ),
            "kg_supported": True,
            "kg_support": [],
            "kg_support_count": 0,
            "topic": topic,
            "intent_topic_match": kg_result.get(
                "intent_topic_match",
                False
            )
        }


    # ========================================================
    # Remove Duplicate Final Results
    # ========================================================

    def remove_duplicate_results(
        self,
        results
    ):

        unique_results = []

        for result in results:

            duplicate = False

            for existing in unique_results:

                answer_score = (
                    self.answer_similarity(
                        result.get(
                            "answer",
                            ""
                        ),
                        existing.get(
                            "answer",
                            ""
                        )
                    )
                )

                if answer_score >= 0.80:

                    duplicate = True
                    break

            if not duplicate:

                unique_results.append(
                    result
                )

        return unique_results


    # ========================================================
    # Filter KG Results By Intent
    # ========================================================

    def filter_kg_results(
        self,
        query,
        graph_results
    ):

        intent = self.detect_intent(
            query
        )

        filtered = []

        topic = explicit_topic(query)
        exact_focus = topic in self.faiss_retriever.focus_index
        for result in graph_results:
            if exact_focus:
                if topic not in self.faiss_retriever.answer_focus.get(evidence_id(result.get("answer", "")), set()):
                    continue
                # Require intent-specific QA evidence for specific requests.
                if intent not in ("definition", "general"):
                    from src.reranker import detect_intents
                    if intent not in detect_intents(result.get("question", "")):
                        continue

            relevant = (
                self.kg_result_is_intent_relevant(
                    result,
                    intent
                )
            )

            result = dict(
                result
            )

            result[
                "intent_relevant"
            ] = relevant

            # ------------------------------------------------
            # For specific intents, remove generic KG topics.
            # ------------------------------------------------

            if (
                intent not in [
                    "definition",
                    "general"
                ]
                and not relevant
            ):
                continue

            filtered.append(
                result
            )

        return filtered


    # ========================================================
    # Merge Results
    # ========================================================

    def merge_results(
        self,
        faiss_results,
        graph_results,
        max_results=5,
        query=""
    ):

        combined = []

        # ----------------------------------------------------
        # Filter KG by query intent
        # ----------------------------------------------------

        filtered_graph_results = (
            self.filter_kg_results(
                query=query,
                graph_results=graph_results
            )
        )

        # ====================================================
        # STEP 1
        # Add FAISS results.
        # ====================================================

        for faiss_result in faiss_results:

            enriched_result = (
                self.attach_kg_support(
                    faiss_result,
                    filtered_graph_results
                )
            )

            combined.append(
                enriched_result
            )

        # ====================================================
        # STEP 2
        # Add only useful independent KG results.
        # ====================================================

        for kg_result in filtered_graph_results:

            if self.kg_result_already_represented(
                kg_result,
                faiss_results
            ):
                continue

            independent_result = (
                self.prepare_independent_kg_result(
                    kg_result
                )
            )

            combined.append(
                independent_result
            )

        # ====================================================
        # STEP 3
        # Remove duplicates.
        # ====================================================

        combined = (
            self.remove_duplicate_results(
                combined
            )
        )

        # ====================================================
        # STEP 4
        # Rank.
        # ====================================================

        combined.sort(
            key=lambda item:
                float(
                    item.get(
                        "hybrid_score",
                        0.0
                    )
                ),
            reverse=True
        )

        # ====================================================
        # STEP 5
        # Top K
        # ====================================================

        return combined[:max_results]


    # ========================================================
    # Main Retrieval
    # ========================================================

    def retrieve(
        self,
        query,
        k=5,
        threshold=0.35
    ):

        # ----------------------------------------------------
        # Store current query for intent-aware merging.
        # ----------------------------------------------------

        # Query remains local to this request.

        # ----------------------------------------------------
        # FAISS
        # ----------------------------------------------------

        faiss_results = (
            self.faiss_retriever.retrieve(
                query=query,
                k=k,
                threshold=threshold
            )
        )

        # ----------------------------------------------------
        # Knowledge Graph
        # ----------------------------------------------------

        graph_results = (
            self.graph_retriever.retrieve(
                query=query,
                max_topics=3,
                max_results_per_topic=2
            )
        )

        # ----------------------------------------------------
        # Evidence Fusion
        # ----------------------------------------------------

        combined_results = (
            self.merge_results(
                faiss_results=faiss_results,
                graph_results=graph_results,
                max_results=k,
                query=query
            )
        )

        return combined_results


    # ========================================================
    # Statistics
    # ========================================================

    def statistics(self):

        return {
            "faiss": {
                "type":
                    "FAISS semantic retrieval"
            },

            "knowledge_graph":
                self.graph_retriever.statistics(),

            "retrieval_type":
                "Hybrid FAISS + Knowledge Graph",

            "fusion_strategy":
                "FAISS primary + intent-aware KG supporting evidence",

            "duplicate_removal":
                True,

            "intent_filtering":
                True
        }