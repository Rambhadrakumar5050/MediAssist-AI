import requests

class MedicalQueryRewriter:

    def __init__(
        self,
        model="llama3.2:3b",
        ollama_url="http://localhost:11434/api/generate"
    ):
        self.model = model
        self.ollama_url = ollama_url

        print(
            f"Medical query rewriter initialized using "
            f"{self.model}."
        )

    # ========================================================
    # Detect Possible Follow-Up Questions
    # ========================================================

    def is_follow_up(self, query):

        if not isinstance(query, str):
            return False

        query = query.lower().strip()

        follow_up_patterns = [

            # Reference to previous topic
            "what about",
            "how about",
            "what are its",
            "what is its",
            "what are the",
            "what is the",
            "how is it",
            "how does it",
            "why is it",
            "why does it",

            # Short follow-up questions
            "and treatment",
            "and treatments",
            "and symptoms",
            "and causes",
            "and prevention",
            "and diagnosis",

            # Treatment references
            "is it treatable",
            "can it be treated",
            "how is it treated",
            "how can it be treated",

            # Prevention references
            "can it be prevented",
            "how can it be prevented",

            # Severity references
            "is it serious",
            "is this serious",

            # Previous-topic references
            "this condition",
            "this disease",
            "that condition",
            "that disease",
            "this problem",
            "that problem",
        ]

        for pattern in follow_up_patterns:

            if pattern in query:
                return True

        # Very short questions are often follow-ups.
        words = query.split()

        if len(words) <= 5:
            return True

        return False

    # ========================================================
    # Build Conversation History
    # ========================================================

    def build_history(
        self,
        messages,
        max_messages=6
    ):

        if not messages:
            return ""

        recent_messages = messages[-max_messages:]

        history_parts = []

        for message in recent_messages:

            role = message.get(
                "role",
                ""
            )

            content = message.get(
                "content",
                ""
            )

            if role == "user":

                history_parts.append(
                    f"USER: {content}"
                )

            elif role == "assistant":

                history_parts.append(
                    f"ASSISTANT: {content}"
                )

        return "\n".join(history_parts)

    # ========================================================
    # Rewrite Follow-Up Question
    # ========================================================

    def rewrite(
        self,
        query,
        messages
    ):

        # ----------------------------------------------------
        # No previous conversation
        # ----------------------------------------------------

        if not messages:
            return query

        # ----------------------------------------------------
        # Question appears standalone
        # ----------------------------------------------------

        if not self.is_follow_up(query):
            return query

        # ----------------------------------------------------
        # Build previous conversation
        # ----------------------------------------------------

        history = self.build_history(
            messages
        )

        if not history:
            return query

        # ----------------------------------------------------
        # Rewriting prompt
        # ----------------------------------------------------

        prompt = f"""
You are a medical question rewriting assistant.

Your task is to convert a user's follow-up
question into a standalone medical question.

Use the conversation history to understand
what disease, condition, symptom, treatment,
or medical topic the user is referring to.

IMPORTANT RULES:

1. Preserve the user's intended meaning.

2. Do NOT answer the question.

3. Do NOT add medical facts.

4. Do NOT change the medical topic.

5. Do NOT invent a disease or condition.

6. Resolve references such as:
   - it
   - this
   - that
   - they
   - these
   - this condition
   - this disease

   using the conversation history.

7. Return ONLY the rewritten standalone
   question.

8. Do not include explanations.

9. Do not include quotation marks.

10. If the question is already standalone,
    return it unchanged.

==================================================
CONVERSATION HISTORY
==================================================

{history}

==================================================
CURRENT USER QUESTION
==================================================

{query}

==================================================
REWRITTEN QUESTION
==================================================
"""

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.0
            }
        }

        try:

            response = requests.post(
                self.ollama_url,
                json=payload,
                timeout=60
            )

            response.raise_for_status()

            data = response.json()

            rewritten = data.get(
                "response",
                ""
            ).strip()

            # ------------------------------------------------
            # Remove accidental quotation marks
            # ------------------------------------------------

            rewritten = rewritten.strip(
                '"'
            ).strip(
                "'"
            ).strip()

            # ------------------------------------------------
            # Validate response
            # ------------------------------------------------

            if not rewritten:
                return query

            # Prevent abnormal output
            if len(rewritten) > 500:
                return query

            return rewritten

        except requests.exceptions.RequestException:

            # If rewriting fails, use the
            # original question.
            return query