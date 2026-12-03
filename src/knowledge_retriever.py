# ============================================================
# Medical Knowledge Graph Retriever
# ============================================================

import os
import sys
import re


# ============================================================
# Project Root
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
# Import Knowledge Graph
# ============================================================

from knowledge_graph.graph_builder import (
    MedicalKnowledgeGraph
)


# ============================================================
# Stop Words
# ============================================================

STOP_WORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "what",
    "which",
    "who",
    "how",
    "why",
    "when",
    "where",
    "can",
    "could",
    "would",
    "should",
    "do",
    "does",
    "did",
    "i",
    "me",
    "my",
    "we",
    "our",
    "you",
    "your",
    "they",
    "their",
    "to",
    "of",
    "for",
    "in",
    "on",
    "with",
    "from",
    "about",
    "please",
    "tell",
    "give",
    "get",
    "be",
    "it",
    "its",
    "they",
    "them",
}


# ============================================================
# Intent Keywords
# ============================================================

INTENT_KEYWORDS = {

    "symptoms": {
        "symptom",
        "symptoms",
        "sign",
        "signs",
        "indication",
        "indications",
        "manifestation",
        "manifestations",
    },

    "causes": {
        "cause",
        "causes",
        "caused",
        "reason",
        "reasons",
        "risk",
        "risks",
        "factor",
        "factors",
    },

    "treatment": {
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
        "relief",
        "relieve",
        "relieved",
        "management",
        "manage",
        "cure",
        "cured",
        "remedy",
        "remedies",
    },

    "diagnosis": {
        "diagnosis",
        "diagnose",
        "diagnosed",
        "diagnostic",
        "test",
        "tests",
        "testing",
        "detect",
        "detected",
    },

    "prevention": {
        "prevent",
        "prevention",
        "preventing",
        "avoid",
        "avoiding",
        "protection",
        "protect",
    },

    "definition": {
        "meaning",
        "define",
        "definition",
    },
}


# ============================================================
# Intent Words
# ============================================================

INTENT_WORDS = set()

for keywords in INTENT_KEYWORDS.values():
    INTENT_WORDS.update(keywords)


# ============================================================
# Text Normalization
# ============================================================

def normalize_text(text):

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


# ============================================================
# Tokenization
# ============================================================

def tokenize(text):

    text = normalize_text(text)

    if not text:
        return set()

    words = text.split()

    tokens = set()

    for word in words:

        if word in STOP_WORDS:
            continue

        if len(word) <= 2:
            continue

        # Basic singular normalization
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"

        elif word.endswith("es") and len(word) > 4:
            word = word[:-2]

        elif word.endswith("s") and len(word) > 3:
            word = word[:-1]

        tokens.add(word)

    return tokens


# ============================================================
# Detect Query Intent
# ============================================================

def detect_intents(query):

    normalized = normalize_text(query)

    tokens = tokenize(query)

    intents = set()

    for intent, keywords in INTENT_KEYWORDS.items():

        normalized_keywords = set()

        for keyword in keywords:
            normalized_keywords.update(
                tokenize(keyword)
            )

        if tokens.intersection(
            normalized_keywords
        ):
            intents.add(intent)

    # --------------------------------------------------------
    # Treatment phrases
    # --------------------------------------------------------

    treatment_phrases = [
        "get relief",
        "get relieved",
        "relief from",
        "how to treat",
        "how can i treat",
        "how is it treated",
        "how can it be treated",
        "what can i take",
        "what should i take",
        "how to manage",
        "how can i manage",
    ]

    for phrase in treatment_phrases:

        if phrase in normalized:
            intents.add("treatment")

    # --------------------------------------------------------
    # Prevention phrases
    # --------------------------------------------------------

    prevention_phrases = [
        "how to prevent",
        "how can i prevent",
        "ways to prevent",
        "how to avoid",
        "how can i avoid",
    ]

    for phrase in prevention_phrases:

        if phrase in normalized:
            intents.add("prevention")

    return intents


# ============================================================
# Extract Topic From Query
# ============================================================

def get_topic_tokens(query):

    tokens = tokenize(query)

    return {
        token
        for token in tokens
        if token not in INTENT_WORDS
    }


# ============================================================
# Detect Intent From Medical Question
# ============================================================

def detect_question_intents(question):

    return detect_intents(
        question
    )


# ============================================================
# Determine Whether Topic Is Specialized
# ============================================================

def is_specialized_topic(
    topic,
    query
):

    topic_tokens = tokenize(topic)

    query_topic_tokens = get_topic_tokens(
        query
    )

    if not query_topic_tokens:
        return False

    # Exact topic
    if topic_tokens == query_topic_tokens:
        return False

    # Topic contains requested topic + additional words
    if query_topic_tokens.issubset(
        topic_tokens
    ):

        extra_tokens = (
            topic_tokens
            - query_topic_tokens
        )

        if extra_tokens:
            return True

    return False


# ============================================================
# Determine Whether Topic Matches Intent
# ============================================================

def topic_matches_intent(
    topic,
    query_intents
):

    if not query_intents:
        return False

    topic_normalized = normalize_text(
        topic
    )

    topic_intents = set()

    # --------------------------------------------------------
    # Direct intent words in topic label
    # --------------------------------------------------------

    for intent, keywords in INTENT_KEYWORDS.items():

        for keyword in keywords:

            keyword_normalized = normalize_text(
                keyword
            )

            if (
                keyword_normalized
                in topic_normalized
            ):
                topic_intents.add(intent)

    return bool(
        topic_intents.intersection(
            query_intents
        )
    )


# ============================================================
# Medical Knowledge Graph Retriever
# ============================================================

class MedicalKnowledgeGraphRetriever:

    def __init__(
        self,
        graph_path=None
    ):

        if graph_path is None:

            graph_path = os.path.join(
                PROJECT_ROOT,
                "knowledge_graph",
                "medical_graph.pkl"
            )

        self.graph_path = graph_path

        print(
            "Loading Medical Knowledge Graph..."
        )

        self.graph = (
            MedicalKnowledgeGraph.load(
                self.graph_path
            )
        )

        print(
            "Medical Knowledge Graph loaded "
            "successfully."
        )

        print(
            f"Nodes: "
            f"{self.graph.number_of_nodes()}"
        )

        print(
            f"Edges: "
            f"{self.graph.number_of_edges()}"
        )


    # ========================================================
    # Find Medical Topic Nodes
    # ========================================================

    def find_topic_nodes(
        self,
        query,
        max_candidates=10
    ):

        query_normalized = normalize_text(
            query
        )

        query_topic_tokens = get_topic_tokens(
            query
        )

        query_intents = detect_intents(
            query
        )

        if not query_topic_tokens:
            return []


        candidates = []


        for node_id, data in self.graph.nodes(
            data=True
        ):

            if data.get(
                "type"
            ) != "medical_topic":

                continue


            label = str(
                data.get(
                    "label",
                    ""
                )
            )


            label_normalized = normalize_text(
                label
            )

            label_tokens = tokenize(
                label
            )


            if not label_tokens:
                continue


            # ------------------------------------------------
            # Exact full query match
            # ------------------------------------------------

            exact_full_match = (
                label_normalized
                == query_normalized
            )


            # ------------------------------------------------
            # Exact topic match
            # ------------------------------------------------

            exact_topic_match = (
                label_tokens
                == query_topic_tokens
            )


            # ------------------------------------------------
            # Intent-specific topic match
            #
            # Example:
            # "symptoms of diabetes"
            #       ↓
            # "the symptoms of diabetes"
            # ------------------------------------------------

            intent_topic_match = False

            if query_intents:

                topic_intent = (
                    topic_matches_intent(
                        label,
                        query_intents
                    )
                )

                if topic_intent:

                    label_without_intent = (
                        label_tokens
                        - INTENT_WORDS
                    )

                    if (
                        label_without_intent
                        == query_topic_tokens
                    ):

                        intent_topic_match = True


            # ------------------------------------------------
            # Topic overlap
            # ------------------------------------------------

            overlap = (
                query_topic_tokens
                .intersection(
                    label_tokens
                )
            )


            if not overlap:
                continue


            query_coverage = (
                len(overlap)
                / len(query_topic_tokens)
            )


            label_coverage = (
                len(overlap)
                / len(label_tokens)
            )


            # ------------------------------------------------
            # Base score
            # ------------------------------------------------

            score = (
                0.40
                * query_coverage
            )

            score += (
                0.20
                * label_coverage
            )


            # ------------------------------------------------
            # Exact topic bonuses
            # ------------------------------------------------

            if exact_full_match:

                score += 3.00

            elif exact_topic_match:

                score += 2.50


            # ------------------------------------------------
            # INTENT-SPECIFIC BONUS
            # ------------------------------------------------

            if intent_topic_match:

                score += 3.00


            # ------------------------------------------------
            # Intent mismatch penalty
            #
            # Example:
            #
            # Query:
            # causes of COPD
            #
            # Candidate:
            # Causes of Diabetes
            #
            # The topic intent matches, but the disease
            # topic does not, so topic overlap controls it.
            # ------------------------------------------------

            if (
                query_intents
                and topic_matches_intent(
                    label,
                    query_intents
                )
                and not exact_topic_match
                and not intent_topic_match
            ):

                score -= 0.15


            # ------------------------------------------------
            # Specialized topic penalty
            # ------------------------------------------------

            if is_specialized_topic(
                topic=label,
                query=query
            ):

                score -= 1.00


            # ------------------------------------------------
            # Extra-token penalty
            # ------------------------------------------------

            extra_tokens = (
                label_tokens
                - query_topic_tokens
            )


            if (
                extra_tokens
                and not exact_topic_match
                and not intent_topic_match
            ):

                penalty = min(
                    len(extra_tokens)
                    * 0.15,
                    0.90
                )

                score -= penalty


            # ------------------------------------------------
            # Store candidate
            # ------------------------------------------------

            if score > 0:

                candidates.append(
                    {
                        "node_id": node_id,
                        "label": label,
                        "score": score,
                        "exact_match":
                            exact_full_match,
                        "exact_topic":
                            exact_topic_match,
                        "intent_topic_match":
                            intent_topic_match,
                        "query_coverage":
                            query_coverage,
                        "label_coverage":
                            label_coverage,
                    }
                )


        # ----------------------------------------------------
        # Sort:
        #
        # 1. Intent-specific exact topic
        # 2. Exact topic
        # 3. Exact full match
        # 4. Score
        # ----------------------------------------------------

        candidates.sort(
            key=lambda item: (
                item["intent_topic_match"],
                item["exact_topic"],
                item["exact_match"],
                item["score"]
            ),
            reverse=True
        )


        return candidates[
            :max_candidates
        ]


    # ========================================================
    # Retrieve Topic Information
    # ========================================================

    def retrieve_topic_information(
        self,
        topic_node_id,
        max_results=5
    ):

        if (
            topic_node_id
            not in self.graph
        ):

            return []


        results = []


        for _, target, edge_data in (
            self.graph.out_edges(
                topic_node_id,
                data=True
            )
        ):

            relation = edge_data.get(
                "relation",
                ""
            )


            if relation != "has_information":
                continue


            answer_data = (
                self.graph.nodes[
                    target
                ]
            )


            answer = answer_data.get(
                "label",
                ""
            )


            source = answer_data.get(
                "source",
                ""
            )


            url = answer_data.get(
                "url",
                ""
            )


            results.append(
                {
                    "answer": answer,
                    "source": source,
                    "url": url,
                    "topic_node":
                        topic_node_id,
                }
            )


        return results[
            :max_results
        ]


    # ========================================================
    # Retrieve Related Questions
    # ========================================================

    def retrieve_related_questions(
        self,
        topic_node_id,
        max_results=5
    ):

        if (
            topic_node_id
            not in self.graph
        ):

            return []


        questions = []


        for source, _, edge_data in (
            self.graph.in_edges(
                topic_node_id,
                data=True
            )
        ):

            relation = edge_data.get(
                "relation",
                ""
            )


            if relation != "about":
                continue


            question_data = (
                self.graph.nodes[
                    source
                ]
            )


            questions.append(
                {
                    "question":
                        question_data.get(
                            "label",
                            ""
                        ),

                    "answer":
                        question_data.get(
                            "answer",
                            ""
                        ),

                    "source":
                        question_data.get(
                            "source",
                            ""
                        ),

                    "url":
                        question_data.get(
                            "url",
                            ""
                        ),

                    "topic_node":
                        topic_node_id
                }
            )


        return questions[
            :max_results
        ]


    # ========================================================
    # Main Knowledge Graph Retrieval
    # ========================================================

    def retrieve(
        self,
        query,
        max_topics=3,
        max_results_per_topic=3
    ):

        query_intents = detect_intents(
            query
        )


        topic_candidates = (
            self.find_topic_nodes(
                query=query,
                max_candidates=20
            )
        )


        if not topic_candidates:
            return []


        # ----------------------------------------------------
        # Intent-aware filtering
        #
        # If the query has an intent such as "symptoms",
        # prefer topic nodes explicitly representing that
        # intent when they exist.
        # ----------------------------------------------------

        intent_candidates = [
            candidate
            for candidate in topic_candidates
            if candidate[
                "intent_topic_match"
            ]
        ]


        exact_topic_candidates = [
            candidate
            for candidate in topic_candidates
            if candidate[
                "exact_topic"
            ]
        ]


        selected_candidates = []


        # ----------------------------------------------------
        # For intent queries, use intent-specific topics first.
        # ----------------------------------------------------

        if (
            query_intents
            and intent_candidates
        ):

            selected_candidates.extend(
                intent_candidates
            )


            # Add exact disease topic only if there are
            # not enough intent-specific results.
            for candidate in exact_topic_candidates:

                if candidate not in selected_candidates:

                    selected_candidates.append(
                        candidate
                    )


        else:

            selected_candidates = (
                topic_candidates
            )


        # ----------------------------------------------------
        # Remove duplicate topic nodes
        # ----------------------------------------------------

        unique_candidates = []

        seen_nodes = set()


        for candidate in selected_candidates:

            node_id = candidate[
                "node_id"
            ]


            if node_id in seen_nodes:
                continue


            seen_nodes.add(
                node_id
            )

            unique_candidates.append(
                candidate
            )


        # ----------------------------------------------------
        # Limit number of topics
        # ----------------------------------------------------

        selected_candidates = (
            unique_candidates[
                :max_topics
            ]
        )


        final_results = []


        for topic in selected_candidates:

            topic_results = (
                self.retrieve_topic_information(
                    topic["node_id"],
                    max_results=max_results_per_topic
                )
            )


            for result in topic_results:

                result["topic"] = (
                    topic["label"]
                )

                result["topic_score"] = (
                    topic["score"]
                )

                result["score"] = (
                    topic["score"]
                )

                result["exact_topic"] = (
                    topic["exact_topic"]
                )

                result["intent_topic_match"] = (
                    topic[
                        "intent_topic_match"
                    ]
                )


                final_results.append(
                    result
                )


        # ----------------------------------------------------
        # Sort final results
        # ----------------------------------------------------

        final_results.sort(
            key=lambda item: (
                item[
                    "intent_topic_match"
                ],
                item[
                    "exact_topic"
                ],
                item[
                    "score"
                ]
            ),
            reverse=True
        )


        return final_results


    # ========================================================
    # Direct Question Search
    # ========================================================

    def search_questions(
        self,
        query,
        max_results=5
    ):

        query_normalized = normalize_text(
            query
        )

        query_tokens = tokenize(
            query
        )

        query_topics = get_topic_tokens(
            query
        )

        query_intents = detect_intents(
            query
        )


        if not query_tokens:
            return []


        candidates = []


        for node_id, data in (
            self.graph.nodes(
                data=True
            )
        ):

            if data.get(
                "type"
            ) != "question":

                continue


            question = str(
                data.get(
                    "label",
                    ""
                )
            )


            question_normalized = (
                normalize_text(
                    question
                )
            )


            question_tokens = tokenize(
                question
            )


            if not question_tokens:
                continue


            # ------------------------------------------------
            # Exact question
            # ------------------------------------------------

            exact_match = (
                query_normalized
                == question_normalized
            )


            # ------------------------------------------------
            # Topic tokens
            # ------------------------------------------------

            question_topics = (
                get_topic_tokens(
                    question
                )
            )


            topic_overlap = (
                query_topics
                .intersection(
                    question_topics
                )
            )


            topic_score = 0.0


            if query_topics:

                topic_score = (
                    len(topic_overlap)
                    / len(query_topics)
                )


            # ------------------------------------------------
            # Intent matching
            # ------------------------------------------------

            question_intents = (
                detect_intents(
                    question
                )
            )


            intent_score = 0.0


            if query_intents:

                if query_intents.intersection(
                    question_intents
                ):

                    intent_score = 1.0


            # ------------------------------------------------
            # Token overlap
            # ------------------------------------------------

            token_overlap = (
                query_tokens
                .intersection(
                    question_tokens
                )
            )


            if not token_overlap:
                continue


            token_score = (
                len(token_overlap)
                / len(query_tokens)
            )


            # ------------------------------------------------
            # Base score
            # ------------------------------------------------

            score = (

                0.25
                * token_score

                + 0.35
                * topic_score

                + 0.40
                * intent_score
            )


            # ------------------------------------------------
            # Exact question bonus
            # ------------------------------------------------

            if exact_match:

                score += 4.00


            # ------------------------------------------------
            # Exact topic bonus
            # ------------------------------------------------

            if (
                query_topics
                and question_topics
                and query_topics
                == question_topics
            ):

                score += 1.00


            # ------------------------------------------------
            # Intent + exact topic combination
            #
            # Example:
            # symptoms of diabetes
            #
            # What are the symptoms of Diabetes?
            # ------------------------------------------------

            if (
                query_intents
                and question_intents
                and query_intents.intersection(
                    question_intents
                )
                and query_topics
                == question_topics
            ):

                score += 1.50


            # ------------------------------------------------
            # Penalize unrelated extra topics
            # ------------------------------------------------

            extra_topics = (
                question_topics
                - query_topics
            )


            if (
                query_topics
                and extra_topics
            ):

                score -= min(
                    len(extra_topics)
                    * 0.20,
                    1.20
                )


            candidates.append(
                {
                    "question":
                        question,

                    "answer":
                        data.get(
                            "answer",
                            ""
                        ),

                    "source":
                        data.get(
                            "source",
                            ""
                        ),

                    "url":
                        data.get(
                            "url",
                            ""
                        ),

                    "score":
                        score,

                    "exact_match":
                        exact_match,

                    "topic_score":
                        topic_score,

                    "intent_score":
                        intent_score,
                }
            )


        # ----------------------------------------------------
        # Sort
        # ----------------------------------------------------

        candidates.sort(
            key=lambda item: (
                item["exact_match"],
                item["intent_score"],
                item["topic_score"],
                item["score"]
            ),
            reverse=True
        )


        # ----------------------------------------------------
        # Remove duplicate questions
        # ----------------------------------------------------

        final_results = []

        seen_questions = set()


        for candidate in candidates:

            normalized_question = (
                normalize_text(
                    candidate[
                        "question"
                    ]
                )
            )


            if normalized_question in (
                seen_questions
            ):

                continue


            seen_questions.add(
                normalized_question
            )


            final_results.append(
                candidate
            )


            if len(final_results) >= max_results:
                break


        return final_results


    # ========================================================
    # Graph Statistics
    # ========================================================

    def statistics(self):

        node_types = {}


        for _, data in self.graph.nodes(
            data=True
        ):

            node_type = data.get(
                "type",
                "unknown"
            )


            node_types[node_type] = (
                node_types.get(
                    node_type,
                    0
                )
                + 1
            )


        relation_types = {}


        for _, _, data in self.graph.edges(
            data=True
        ):

            relation = data.get(
                "relation",
                "unknown"
            )


            relation_types[relation] = (
                relation_types.get(
                    relation,
                    0
                )
                + 1
            )


        return {
            "nodes":
                self.graph.number_of_nodes(),

            "edges":
                self.graph.number_of_edges(),

            "node_types":
                node_types,

            "relationship_types":
                relation_types
        }