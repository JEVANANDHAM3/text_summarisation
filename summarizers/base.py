"""
Abstract base class for all summarizers.
Defines the interface that every summarization technique must implement.
"""

from abc import ABC, abstractmethod
from utils.text_preprocessor import TextPreprocessor


class SummarizerBase(ABC):
    """
    Abstract base class for document summarizers.

    Every summarizer must implement the `summarize()` method and provide
    a `name` and `description` property.

    Pipeline:
        1. Document → chunk into groups of sentences.
        2. Preprocess each chunk (remove punctuation, stopwords, lowercase).
        3. Score/rank using PREPROCESSED chunks.
        4. Return the ORIGINAL (non-preprocessed) top-K chunks as the summary.
    """

    def __init__(self):
        """Initialize with a shared text preprocessor."""
        self._preprocessor = TextPreprocessor()

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of the summarization technique."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Short description of how the technique works."""
        ...

    @property
    def technique_type(self) -> str:
        """Return whether this is an extractive or abstractive technique."""
        return "Extractive"

    @abstractmethod
    def summarize(self, text: str, num_chunks: int = 5, chunk_size: int = 3, overlap: int = 1) -> dict:
        """
        Generate a summary of the given text.

        Args:
            text: The document text to summarize.
            num_chunks: Number of top-K chunks to extract.
            chunk_size: Number of sentences per chunk.

        Returns:
            A dictionary containing:
                - "summary": The generated summary text (original chunks).
                - "method": Name of the technique used.
                - "type": "Extractive" or "Abstractive".
                - "scores": Dict of original_chunk -> score.
                - "metadata": Optional dict with extra info.
        """
        ...

    def _build_result(
        self,
        summary: str,
        original_text: str,
        scores: dict | None = None,
        metadata: dict | None = None,
    ) -> dict:
        """
        Build a standardized result dictionary.

        Args:
            summary: The generated summary (original chunks joined).
            original_text: The original document text.
            scores: Optional chunk scores (original_chunk -> score).
            metadata: Optional extra metadata.

        Returns:
            Standardized result dict.
        """
        original_words = len(original_text.split())
        summary_words = len(summary.split())
        compression = (
            round((1 - summary_words / original_words) * 100, 1)
            if original_words > 0
            else 0
        )

        return {
            "summary": summary,
            "method": self.name,
            "type": self.technique_type,
            "original_word_count": original_words,
            "summary_word_count": summary_words,
            "compression_ratio": compression,
            "scores": scores or {},
            "metadata": metadata or {},
        }
