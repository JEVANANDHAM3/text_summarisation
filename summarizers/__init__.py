"""
Summarizers package.
Exports all available summarizer classes.
"""

from summarizers.tfidf_summarizer import TFIDFSummarizer
from summarizers.textrank_summarizer import TextRankSummarizer
from summarizers.lsa_summarizer import LSASummarizer
from summarizers.ollama_summarizer import OllamaSummarizer

# Registry of all available summarizers
SUMMARIZER_REGISTRY = {
    "TF-IDF": TFIDFSummarizer,
    "TextRank": TextRankSummarizer,
    "LSA": LSASummarizer,
    "Ollama LLM": OllamaSummarizer,
}

__all__ = [
    "TFIDFSummarizer",
    "TextRankSummarizer",
    "LSASummarizer",
    "OllamaSummarizer",
    "SUMMARIZER_REGISTRY",
]
