"""
TF-IDF based extractive summarizer.
Scores chunks by their average TF-IDF weight (using preprocessed text)
and returns the top-ranked original chunks.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from summarizers.base import SummarizerBase


class TFIDFSummarizer(SummarizerBase):
    """
    Extractive summarizer using Term Frequency-Inverse Document Frequency.

    How it works:
        1. Chunk the document into groups of sentences.
        2. Preprocess each chunk (remove punctuation, stopwords, lowercase).
        3. Build a TF-IDF matrix from the PREPROCESSED chunks.
        4. Score each chunk by the mean of its TF-IDF values.
        5. Select the top-K scoring ORIGINAL chunks in their original order.
    """

    @property
    def name(self) -> str:
        return "TF-IDF"

    @property
    def description(self) -> str:
        return (
            "Scores chunks using TF-IDF weights on preprocessed text. "
            "Chunks containing rare, important words receive higher scores."
        )

    def summarize(self, text: str, num_chunks: int = 5, chunk_size: int = 3, overlap: int = 1) -> dict:
        """
        Summarize text using TF-IDF scoring on preprocessed chunks.

        Args:
            text: Document text to summarize.
            num_chunks: Number of top-K chunks to extract.
            chunk_size: Number of sentences per chunk.
            overlap: Number of overlapping sentences between chunks.

        Returns:
            Standardized result dict with summary, scores, and metadata.
        """
        # Build (original, preprocessed) chunk pairs
        chunk_pairs = self._preprocessor.build_chunk_pairs(
            text, chunk_size=chunk_size, overlap=overlap
        )

        if len(chunk_pairs) <= num_chunks:
            return self._build_result(
                summary=text,
                original_text=text,
                metadata={"note": "Document has fewer chunks than requested."},
            )

        original_chunks = [pair[0] for pair in chunk_pairs]
        preprocessed_chunks = [pair[1] for pair in chunk_pairs]

        # Build TF-IDF matrix from PREPROCESSED chunks
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(preprocessed_chunks)

        # Score each chunk: mean TF-IDF value across all terms
        chunk_scores = np.array(tfidf_matrix.mean(axis=1)).flatten()

        # Build score mapping using ORIGINAL chunks as keys
        scores = {
            original_chunks[i]: float(chunk_scores[i])
            for i in range(len(original_chunks))
        }

        # Get indices of top-K chunks, then sort by original order
        top_indices = np.argsort(chunk_scores)[-num_chunks:]
        top_indices = sorted(top_indices)

        # Join the ORIGINAL (non-preprocessed) chunks
        summary = "\n\n".join([original_chunks[i] for i in top_indices])

        # Collect preprocessed versions of top-K chunks for display
        preprocessed_top = {
            original_chunks[i]: preprocessed_chunks[i] for i in top_indices
        }

        result = self._build_result(
            summary=summary,
            original_text=text,
            scores=scores,
            metadata={
                "num_features": len(vectorizer.get_feature_names_out()),
                "total_chunks": len(chunk_pairs),
                "chunk_size": chunk_size,
            },
        )
        result["preprocessed_chunks"] = preprocessed_top
        return result
