"""
LSA (Latent Semantic Analysis) based extractive summarizer.
Uses SVD on preprocessed chunks to discover latent topics and
returns the top-ranked original chunks.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from summarizers.base import SummarizerBase


class LSASummarizer(SummarizerBase):
    """
    Extractive summarizer using Latent Semantic Analysis.

    How it works:
        1. Chunk the document into groups of sentences.
        2. Preprocess each chunk (remove punctuation, stopwords, lowercase).
        3. Build a TF-IDF matrix from PREPROCESSED chunks.
        4. Apply Truncated SVD to discover latent topic dimensions.
        5. Score each chunk by its contribution across top concepts.
        6. Select the top-K scoring ORIGINAL chunks in their original order.
    """

    @property
    def name(self) -> str:
        return "LSA"

    @property
    def description(self) -> str:
        return (
            "Uses Latent Semantic Analysis (SVD) on preprocessed chunks to "
            "discover hidden topics and extract the most representative chunks."
        )

    def summarize(self, text: str, num_chunks: int = 5, chunk_size: int = 3, overlap: int = 1) -> dict:
        """
        Summarize text using LSA on preprocessed chunks.

        Args:
            text: Document text to summarize.
            num_chunks: Number of top-K chunks to extract.
            chunk_size: Number of sentences per chunk.
            overlap: Number of overlapping sentences between chunks.

        Returns:
            Standardized result dict with summary, scores, and metadata.
        """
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

        # Determine number of SVD components
        n_components = min(num_chunks, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1])
        n_components = max(1, n_components)

        # Apply Truncated SVD
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        svd_matrix = svd.fit_transform(tfidf_matrix)

        # Score each chunk: L2 norm across all concept dimensions
        chunk_scores = np.sqrt(np.sum(svd_matrix ** 2, axis=1))

        # Build score mapping using ORIGINAL chunks as keys
        scores = {
            original_chunks[i]: float(chunk_scores[i])
            for i in range(len(original_chunks))
        }

        # Get top-K chunk indices, sorted by original position
        top_indices = np.argsort(chunk_scores)[-num_chunks:]
        top_indices = sorted(top_indices)

        # Join ORIGINAL chunks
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
                "n_components": n_components,
                "explained_variance_ratio": svd.explained_variance_ratio_.tolist(),
                "total_chunks": len(chunk_pairs),
                "chunk_size": chunk_size,
            },
        )
        result["preprocessed_chunks"] = preprocessed_top
        return result
