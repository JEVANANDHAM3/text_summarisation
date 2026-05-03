"""
Ollama LLM-based abstractive summarizer.
Takes extracted summaries from the 3 extractive techniques (TF-IDF, TextRank, LSA)
and sends them to a locally running Ollama model (Mistral) to produce a final,
polished abstractive summary.
"""

import requests
from summarizers.base import SummarizerBase
from config.settings import Settings


class OllamaSummarizer(SummarizerBase):
    """
    Abstractive summarizer that refines extractive outputs using a local LLM.

    How it works:
        1. Receives extracted summaries from TF-IDF, TextRank, and LSA.
        2. Sends all three to the Ollama LLM with a refinement prompt.
        3. The LLM synthesizes a coherent, well-written final summary
           by combining insights from all three extractive methods.
    """

    def __init__(self, model: str | None = None):
        """
        Initialize the Ollama summarizer.

        Args:
            model: The Ollama model to use (e.g., 'mistral').
                   Defaults to Settings.OLLAMA_DEFAULT_MODEL.
        """
        super().__init__()
        self._model = model or Settings.OLLAMA_DEFAULT_MODEL
        self._base_url = Settings.OLLAMA_BASE_URL

    @property
    def name(self) -> str:
        return "Ollama LLM"

    @property
    def description(self) -> str:
        return (
            f"Uses the locally running Ollama model ({self._model}) to synthesize "
            "a final summary from the 3 extractive outputs."
        )

    @property
    def technique_type(self) -> str:
        return "Abstractive"

    @classmethod
    def is_ollama_available(cls) -> bool:
        """Check if the Ollama server is reachable."""
        try:
            response = requests.get(
                f"{Settings.OLLAMA_BASE_URL}{Settings.OLLAMA_TAGS_ENDPOINT}",
                timeout=5,
            )
            return response.status_code == 200
        except requests.ConnectionError:
            return False

    @classmethod
    def get_available_models(cls) -> list[str]:
        """
        Fetch the list of models available on the local Ollama server.

        Returns:
            A list of model name strings, or an empty list if unavailable.
        """
        try:
            response = requests.get(
                f"{Settings.OLLAMA_BASE_URL}{Settings.OLLAMA_TAGS_ENDPOINT}",
                timeout=5,
            )
            if response.status_code == 200:
                data = response.json()
                return [m["name"] for m in data.get("models", [])]
        except (requests.ConnectionError, requests.Timeout):
            pass
        return []

    def summarize(self, text: str, num_sentences: int = 5) -> dict:
        """
        Not used directly — use `summarize_from_extractions` instead.
        Kept for interface compatibility.
        """
        return self._build_result(
            summary="Use summarize_from_extractions() for this summarizer.",
            original_text=text,
        )

    def summarize_from_extractions(
        self,
        original_text: str,
        extractions: dict[str, str],
        num_sentences: int = 5,
    ) -> dict:
        """
        Generate a polished summary by combining extractive outputs via LLM.

        Args:
            original_text: The original document text.
            extractions: Dict mapping technique name → extracted summary text.
                         e.g. {"TF-IDF": "...", "TextRank": "...", "LSA": "..."}
            num_sentences: Approximate number of key points to cover.

        Returns:
            Standardized result dict with the LLM-generated summary.
        """
        # Check Ollama availability
        if not self.is_ollama_available():
            return self._build_result(
                summary="⚠️ Ollama server is not running. Please start Ollama and try again.",
                original_text=original_text,
                metadata={"error": "Ollama server unreachable"},
            )

        # Build the prompt from the extracted summaries
        prompt = self._build_prompt("", extractions, num_sentences)

        try:
            response = requests.post(
                f"{self._base_url}{Settings.OLLAMA_GENERATE_ENDPOINT}",
                json={
                    "model": self._model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.3,
                        "top_p": 0.9,
                    },
                },
                timeout=Settings.OLLAMA_TIMEOUT,
            )

            if response.status_code == 200:
                result = response.json()
                summary = result.get("response", "").strip()

                return self._build_result(
                    summary=summary,
                    original_text=original_text,
                    metadata={
                        "model": self._model,
                        "total_duration_ms": result.get("total_duration", 0) / 1_000_000,
                        "eval_count": result.get("eval_count", 0),
                        "techniques_used": list(extractions.keys()),
                    },
                )
            else:
                return self._build_result(
                    summary=f"⚠️ Ollama returned an error (HTTP {response.status_code}): {response.text}",
                    original_text=original_text,
                    metadata={"error": f"HTTP {response.status_code}"},
                )

        except requests.Timeout:
            return self._build_result(
                summary="⚠️ Ollama request timed out. The document may be too long for the model.",
                original_text=original_text,
                metadata={"error": "Request timed out"},
            )
        except Exception as e:
            return self._build_result(
                summary=f"⚠️ An error occurred: {str(e)}",
                original_text=original_text,
                metadata={"error": str(e)},
            )

    @staticmethod
    def _build_prompt(
        original_text: str,
        extractions: dict[str, str],
        num_sentences: int,
    ) -> str:
        """
        Construct the summarization prompt for the LLM.

        The prompt provides the original document AND the extracted summaries
        from each technique, asking the LLM to synthesize a final summary.
        """
        # Truncate original text if extremely long
        max_chars = 8000
        doc_text = original_text
        if len(doc_text) > max_chars:
            doc_text = doc_text[:max_chars] + "\n\n[... truncated for length ...]"

        # Format the extracted summaries
        extraction_block = ""
        for technique, summary in extractions.items():
            extraction_block += f"\n--- {technique} Summary ---\n{summary}\n"

        return (
            "You are an expert document summarizer. You have been given:\n"
            "1. The original document.\n"
            "2. Summaries extracted by three different NLP techniques (TF-IDF, TextRank, LSA).\n\n"
            "Your task: Synthesize a clear, coherent, and well-written final summary that:\n"
            "- Combines the best insights from all three extracted summaries.\n"
            "- Eliminates redundancy.\n"
            "- Preserves the most important points from the original document.\n"
            f"- Covers approximately {num_sentences} key points.\n"
            "- Is written in well-structured paragraphs (not bullet points).\n\n"
            # f"ORIGINAL DOCUMENT:\n{doc_text}\n\n"
            f"EXTRACTED SUMMARIES:{extraction_block}\n\n"
            "FINAL SYNTHESIZED SUMMARY:"
        )
