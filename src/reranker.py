# ============================================================
# Medical Reranker
# ============================================================

import re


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
    "what's",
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
    "and",
    "or",
    "about",
    "please",
    "tell",
    "give",
    "get",
    "have",
    "has",
    "had",
    "be",
    "been",
    "being",
    "it",
    "this",
    "that",
    "these",
    "those",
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
        "feel",
        "feeling",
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
        "develop",
        "developing",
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
        "relieve",
        "relieved",
        "relief",
        "manage",
        "management",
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
        "identify",
        "identified",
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
        "what",
        "meaning",
        "define",
        "definition",
    },
}


# ============================================================
# Intent Word Set
# ============================================================

INTENT_WORDS = set()

for keywords in INTENT_KEYWORDS.values():
    INTENT_WORDS.update(keywords)


# ============================================================
# Tokenization
# ============================================================

def tokenize(text):
    """
    Convert text into normalized words.
    """

    if not isinstance(text, str):
        return set()

    text = text.lower()

    words = re.findall(
        r"[a-z]+",
        text
    )

    normalized = set()

    for word in words:

        if word in STOP_WORDS:
            continue

        if len(word) <= 2:
            continue

        # Simple plural normalization
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"

        elif word.endswith("es") and len(word) > 4:
            word = word[:-2]

        elif word.endswith("s") and len(word) > 3:
            word = word[:-1]

        normalized.add(word)

    return normalized


# ============================================================
# Topic Extraction
# ============================================================

def get_topic_tokens(text):
    """
    Extract the main topic words from a question.

    Example:

    "how to get relieved from fever"

    becomes approximately:

    {"fever"}
    """

    tokens = tokenize(text)

    topic_tokens = {
        token
        for token in tokens
        if token not in INTENT_WORDS
    }

    return topic_tokens


# ============================================================
# Intent Detection
# ============================================================

def detect_intents(text):
    """
    Detect the intent of the user's question.
    """

    text_lower = text.lower()

    tokens = tokenize(text)

    detected = set()


    # --------------------------------------------------------
    # Keyword-based intent detection
    # --------------------------------------------------------

    for intent, keywords in INTENT_KEYWORDS.items():

        normalized_keywords = set()

        for keyword in keywords:

            normalized_keywords.update(
                tokenize(keyword)
            )

        if tokens.intersection(
            normalized_keywords
        ):

            detected.add(intent)


    # --------------------------------------------------------
    # Treatment phrases
    # --------------------------------------------------------

    treatment_phrases = [
        "get relief",
        "get relieved",
        "relieve",
        "relieved",
        "relief from",
        "how to treat",
        "how can i treat",
        "how can it be treated",
        "what can i take",
        "what should i take",
        "how to manage",
        "how can i manage",
    ]

    for phrase in treatment_phrases:

        if phrase in text_lower:

            detected.add("treatment")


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

        if phrase in text_lower:

            detected.add("prevention")


    return detected


# ============================================================
# Keyword Similarity
# ============================================================

def keyword_similarity(
    query_tokens,
    document_tokens
):
    """
    Calculate keyword overlap between query and document.
    """

    if not query_tokens or not document_tokens:
        return 0.0

    intersection = (
        query_tokens.intersection(
            document_tokens
        )
    )

    return min(
        len(intersection)
        / len(query_tokens),
        1.0
    )


# ============================================================
# Topic Similarity
# ============================================================

def topic_similarity(
    query_topics,
    document_topics
):
    """
    Calculate similarity between the actual medical topics.
    """

    if not query_topics or not document_topics:
        return 0.0

    overlap = (
        query_topics.intersection(
            document_topics
        )
    )

    if not overlap:
        return 0.0

    return (
        len(overlap)
        / len(document_topics)
    )


# ============================================================
# Intent Similarity
# ============================================================

def intent_similarity(
    query_intents,
    document_text
):
    """
    Determine whether query and candidate have
    the same medical intent.
    """

    if not query_intents:
        return 0.0

    document_intents = detect_intents(
        document_text
    )

    if not document_intents:
        return 0.0

    if query_intents.intersection(
        document_intents
    ):

        return 1.0

    return 0.0


# ============================================================
# Specialized Medical Topic Detection
# ============================================================

def is_specialized_fever(question):
    """
    Detect fever-related specialized conditions.

    This prevents a generic fever question from being
    dominated by conditions such as Q Fever or
    Rheumatic Fever.
    """

    question_lower = question.lower()

    specialized_patterns = [
        r"\bq fever\b",
        r"\brheumatic fever\b",
        r"\bperiodic fever\b",
        r"\bhemorrhagic fever\b",
        r"\bmarburg fever\b",
        r"\blassa fever\b",
        r"\blujo fever\b",
        r"\bchapare fever\b",
    ]

    for pattern in specialized_patterns:

        if re.search(
            pattern,
            question_lower
        ):

            return True

    return False


# ============================================================
# Generic Fever Detection
# ============================================================

def is_generic_fever_question(question):
    """
    Detect whether a candidate refers to general fever
    rather than a specialized fever condition.
    """

    question_lower = question.lower()

    if not re.search(
        r"\bfever\b",
        question_lower
    ):
        return False

    if is_specialized_fever(question):
        return False

    return True


# ============================================================
# Medical Reranker
# ============================================================

class MedicalReranker:

    def __init__(self, metadata):

        self.metadata = metadata

        print(
            "Preparing lexical search information "
            "for reranking..."
        )

        self.question_tokens = []

        self.question_topics = []

        for question in metadata["question"]:

            question_text = str(
                question
            )

            self.question_tokens.append(
                tokenize(question_text)
            )

            self.question_topics.append(
                get_topic_tokens(question_text)
            )

        print(
            f"Prepared lexical information for "
            f"{len(self.question_tokens)} questions."
        )


    # ========================================================
    # Lexical Candidate Search
    # ========================================================

    def get_lexical_candidates(
        self,
        query,
        max_candidates=50
    ):

        query_tokens = tokenize(
            query
        )

        if not query_tokens:
            return []

        scored_candidates = []

        for index, document_tokens in enumerate(
            self.question_tokens
        ):

            score = keyword_similarity(
                query_tokens,
                document_tokens
            )

            if score > 0:

                scored_candidates.append(
                    (
                        score,
                        index
                    )
                )

        scored_candidates.sort(
            key=lambda item: item[0],
            reverse=True
        )

        return scored_candidates[
            :max_candidates
        ]


    # ========================================================
    # Reranking
    # ========================================================

    def rerank(
        self,
        query,
        semantic_results,
        top_k=5
    ):

        query_tokens = tokenize(
            query
        )

        query_topics = get_topic_tokens(
            query
        )

        query_intents = detect_intents(
            query
        )


        # ----------------------------------------------------
        # Candidate dictionary
        # ----------------------------------------------------

        candidates = {}


        # ----------------------------------------------------
        # Add semantic candidates
        # ----------------------------------------------------

        for result in semantic_results:

            index = result["index"]

            candidates[index] = {
                "index": index,
                "semantic_score": float(
                    result["score"]
                )
            }


        # ----------------------------------------------------
        # Add lexical candidates
        # ----------------------------------------------------

        lexical_candidates = (
            self.get_lexical_candidates(
                query=query,
                max_candidates=50
            )
        )

        for lexical_score, index in lexical_candidates:

            if index not in candidates:

                candidates[index] = {
                    "index": index,
                    "semantic_score": 0.0
                }


        # ----------------------------------------------------
        # Score every candidate
        # ----------------------------------------------------

        reranked = []

        for index, candidate in candidates.items():

            row = self.metadata.iloc[
                index
            ]

            question = str(
                row["question"]
            )

            focus = str(
                row.get(
                    "focus",
                    ""
                )
            )


            document_tokens = (
                self.question_tokens[index]
            )

            document_topics = (
                self.question_topics[index]
            )


            # ------------------------------------------------
            # Individual scores
            # ------------------------------------------------

            semantic_score = float(
                candidate["semantic_score"]
            )

            keyword_score = keyword_similarity(
                query_tokens,
                document_tokens
            )

            topic_score = topic_similarity(
                query_topics,
                document_topics
            )

            intent_score = intent_similarity(
                query_intents,
                question
            )


            # ------------------------------------------------
            # Focus score
            # ------------------------------------------------

            focus_topics = get_topic_tokens(
                focus
            )

            focus_score = keyword_similarity(
                query_topics,
                focus_topics
            )


            # ------------------------------------------------
            # Exact topic bonus
            # ------------------------------------------------

            exact_topic_bonus = 0.0

            if (
                query_topics
                and query_topics == document_topics
            ):

                exact_topic_bonus = 0.15


            # ------------------------------------------------
            # Generic fever bonus
            # ------------------------------------------------

            generic_fever_bonus = 0.0

            if (
                "fever" in query_topics
                and is_generic_fever_question(
                    question
                )
            ):

                generic_fever_bonus = 0.25


            # ------------------------------------------------
            # Specialized fever penalty
            # ------------------------------------------------

            specialized_fever_penalty = 0.0

            if (
                "fever" in query_topics
                and is_specialized_fever(
                    question
                )
            ):

                specialized_fever_penalty = 0.30


            # ------------------------------------------------
            # Extra topic penalty
            # ------------------------------------------------

            extra_topics = (
                document_topics
                - query_topics
            )

            topic_penalty = min(
                len(extra_topics) * 0.04,
                0.20
            )


            # ------------------------------------------------
            # Exact question bonus
            # ------------------------------------------------

            exact_question_bonus = 0.0

            if (
                query.lower().strip()
                == question.lower().strip()
            ):

                exact_question_bonus = 0.20


            # ------------------------------------------------
            # Final score
            # ------------------------------------------------

            final_score = (

                0.50 * semantic_score

                + 0.20 * keyword_score

                + 0.15 * topic_score

                + 0.10 * intent_score

                + 0.05 * focus_score

                + exact_topic_bonus

                + generic_fever_bonus

                + exact_question_bonus

                - topic_penalty

                - specialized_fever_penalty
            )


            reranked.append(
                {
                    "index": index,

                    "semantic_score":
                        semantic_score,

                    "keyword_score":
                        keyword_score,

                    "topic_score":
                        topic_score,

                    "intent_score":
                        intent_score,

                    "focus_score":
                        focus_score,

                    "final_score":
                        final_score,
                }
            )


        # ----------------------------------------------------
        # Sort candidates
        # ----------------------------------------------------

        reranked.sort(
            key=lambda item:
                item["final_score"],
            reverse=True
        )


        return reranked[
            :top_k
        ]