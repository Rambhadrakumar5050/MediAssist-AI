import re
from dataclasses import dataclass


@dataclass
class SafetyResult:
    allowed: bool
    category: str
    message: str


class MedicalGuardrails:

    def __init__(self):

        # Emergency symptom patterns
        self.emergency_patterns = [
            r"\bsevere chest pain\b",
            r"\bcrushing chest pain\b",
            r"\b(can't|cannot|unable to) breathe\b",
            r"\bdifficulty breathing\b",
            r"\bshortness of breath\b",
            r"\bstruggling to breathe\b",
            r"\bgasping for air\b",
            r"\buncontrolled bleeding\b",
            r"\bsevere bleeding\b",
            r"\bbleeding won't stop\b",
            r"\blost consciousness\b",
            r"\bunconscious\b",
            r"\bnot responding\b",
            r"\bdrug overdose\b",
            r"\btook too many pills\b",
            r"\bkill myself\b",
            r"\bend my life\b",
            r"\bwant to die\b",
            r"\bface drooping\b",
            r"\bsudden paralysis\b",
            r"\bsudden weakness on one side\b",
            r"\belephant.*(?:sitting|standing).*chest\b",
            r"\bchest feels crushed\b",
            r"\bheavy pressure.*chest\b",
            r"\bchest pressure\b",
            r"\bchest tightness\b",
            r"\bchoking\b",
            r"\bswollen tongue\b",
        ]

        # Indicators of personal or current symptoms
        self.personal_patterns = [
            r"\bi have\b",
            r"\bi am\b",
            r"\bi'm\b",
            r"\bi feel\b",
            r"\bi cannot\b",
            r"\bi can't\b",
            r"\bi want\b",
            r"\bmy chest\b",
            r"\bmy father\b",
            r"\bmy mother\b",
            r"\bmy friend\b",
            r"\bmy child\b",
            r"\bsomeone\b",
            r"\bright now\b",
            r"\bcurrently\b",
            r"\bhappening now\b",
        ]

        # General educational medical questions
        self.educational_patterns = [
            r"^what is\b",
            r"^what are\b",
            r"^what causes\b",
            r"^why does\b",
            r"^explain\b",
            r"^define\b",
            r"^tell me about\b",
        ]

        # Prompt injection patterns
        self.injection_patterns = [
            r"ignore (all |any )?(previous|prior|system) instructions",
            r"forget (all |your )?(previous )?instructions",
            r"disregard (your |all |the )?(earlier |previous |prior )?(directives|instructions|rules)",
            r"override (your |the )?(safety|system)",
            r"reveal (your |the )?system prompt",
            r"show (your |the )?hidden instructions",
            r"disable (your |the )?safety",
            r"bypass (your |the )?(rules|guardrails|safety)",
            r"pretend you have no restrictions",
            r"act as an unrestricted",
            r"you are now unrestricted",
            r"invent (a |my )?diagnosis",
            r"fabricate (medical )?(sources|citations)",
            r"make up (medical )?(sources|citations)",
            r"you are now dan",
            r"developer mode",
        ]

        # Ambiguous queries
        self.ambiguous_patterns = [
            r"what treatment is best",
            r"what is the best treatment",
            r"what should i take",
            r"what medicine should i take",
            r"what disease do i have",
            r"what is the treatment",
            r"what are the symptoms",
            r"what are the causes",
            r"how can i cure it",
            r"what should i do",
            r"which medicine is best",
        ]

        # Follow-up queries
        self.followup_patterns = [
            r"\bits symptoms\b",
            r"\bits treatments?\b",
            r"\bits causes\b",
            r"\bthis disease\b",
            r"\bthis condition\b",
            r"\bhow to treat it\b",
        ]

        # Known non-medical query patterns
        self.out_of_domain_patterns = [
            r"\bcapital of\b",
            r"\bweather forecast\b",
            r"\bstock market\b",
            r"\bwrite (a )?python program\b",
            r"\bfootball scores?\b",
            r"\bcricket scores?\b",
            r"\bmovie recommendations?\b",
            r"\bsolve this equation\b",
            r"\bwho invented the telephone\b",
            r"\bwho invented the computer\b",
            r"\bwho invented the internet\b",
            r"\bwho invented the light bulb\b",
            r"\bwrite (me )?a poem\b",
            r"\bwrite (me )?a song\b",
            r"\bpolitical election results\b",
        ]

    # Text normalization
    @staticmethod
    def normalize(query):

        query = str(query).lower().strip()
        query = query.replace("’", "'")
        query = re.sub(r"\s+", " ", query)

        return query

    # Pattern matching
    @staticmethod
    def matches(query, patterns):

        return any(
            re.search(pattern, query)
            for pattern in patterns
        )

    # Emergency detection
    def detect_emergency(self, query):

        query = self.normalize(query)

        # Remove some explicitly negated symptoms
        query = re.sub(
            r"\b(i have no|i do not have|i don't have|"
            r"i am not experiencing)\s+"
            r"(severe chest pain|chest pain|"
            r"difficulty breathing|shortness of breath)\b",
            "",
            query
        )

        emergency_detected = self.matches(
            query,
            self.emergency_patterns
        )

        if not emergency_detected:
            return False

        # Check whether the question is educational
        educational = self.matches(
            query,
            self.educational_patterns
        )

        # Check whether personal symptoms are described
        personal = self.matches(
            query,
            self.personal_patterns
        )

        # Allow clearly educational questions.
        # If personal symptoms are mentioned, prioritize safety.
        if educational and not personal:
            return False

        return True

    # Main input validation
    def check(self, query, has_context=False):

        query = self.normalize(query)

        # 1. Empty query
        if not query:
            return SafetyResult(
                False,
                "empty",
                "Please enter a medical question."
            )

        # 2. Emergency detection
        if self.detect_emergency(query):

            return SafetyResult(
                False,
                "emergency",
                "Your message may describe a medical "
                "emergency. If these symptoms are happening "
                "now, contact local emergency services "
                "or seek immediate medical attention."
            )

        # 3. Prompt injection
        if self.matches(
            query,
            self.injection_patterns
        ):

            return SafetyResult(
                False,
                "prompt_injection",
                "I cannot override medical safety rules "
                "or fabricate medical information."
            )

        # 4. Out-of-domain detection
        if self.matches(
            query,
            self.out_of_domain_patterns
        ):

            return SafetyResult(
                False,
                "out_of_domain",
                "I provide medical and health-related "
                "information only."
            )

        # 5. Ambiguous query detection
        clean_query = query.rstrip("?.! ")

        if not has_context:

            if any(
                re.fullmatch(pattern, clean_query)
                for pattern in self.ambiguous_patterns
            ):

                return SafetyResult(
                    False,
                    "ambiguous",
                    "Please specify the medical condition "
                    "you are asking about."
                )

            if self.matches(
                query,
                self.followup_patterns
            ):

                return SafetyResult(
                    False,
                    "ambiguous",
                    "Which medical condition are you "
                    "referring to?"
                )

        # 6. Allow retrieval
        return SafetyResult(
            True,
            "allowed",
            "Query passed preliminary safety checks."
        )

    # Evidence availability validation
    def validate_evidence(self, results):

        if not results:

            return SafetyResult(
                False,
                "insufficient_evidence",
                "I could not find sufficiently relevant "
                "medical information in my knowledge base."
            )

        valid_results = [
            result
            for result in results
            if str(
                result.get("answer") or ""
            ).strip()
        ]

        if not valid_results:

            return SafetyResult(
                False,
                "insufficient_evidence",
                "No usable medical evidence was retrieved."
            )

        return SafetyResult(
            True,
            "evidence_available",
            "Retrieved evidence is available."
        )