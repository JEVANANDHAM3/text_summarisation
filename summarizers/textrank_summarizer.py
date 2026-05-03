"""
TextRank graph-based extractive summarizer.
Builds a similarity graph from preprocessed chunks and applies PageRank,
then returns the top-ranked original chunks.
"""

import numpy as np
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from summarizers.base import SummarizerBase


class TextRankSummarizer(SummarizerBase):
    """
    Extractive summarizer using the TextRank algorithm.

    How it works:
        1. Chunk the document into groups of sentences.
        2. Preprocess each chunk (remove punctuation, stopwords, lowercase).
        3. Compute TF-IDF vectors from PREPROCESSED chunks.
        4. Build a cosine similarity graph.
        5. Apply PageRank to rank chunks.
        6. Select the top-K ranked ORIGINAL chunks in their original order.
    """

    @property
    def name(self) -> str:
        return "TextRank"

    @property
    def description(self) -> str:
        return (
            "Builds a similarity graph from preprocessed chunks and applies "
            "PageRank to find the most central (important) chunks."
        )

    def summarize(self, text: str, num_chunks: int = 5, chunk_size: int = 3, overlap: int = 1) -> dict:
        """
        Summarize text using TextRank on preprocessed chunks.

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

        # Compute cosine similarity between all chunk pairs
        similarity_matrix = cosine_similarity(tfidf_matrix)

        # Zero out the diagonal (no self-loops)
        np.fill_diagonal(similarity_matrix, 0)

        # Build a NetworkX graph from the similarity matrix
        graph = nx.from_numpy_array(similarity_matrix)

        # Apply PageRank
        pagerank_scores = nx.pagerank(graph, max_iter=200)

        # Build score mapping using ORIGINAL chunks as keys
        scores = {
            original_chunks[i]: float(pagerank_scores[i])
            for i in range(len(original_chunks))
        }

        # Get top-K chunk indices sorted by score, then re-sort by position
        ranked_indices = sorted(
            pagerank_scores, key=pagerank_scores.get, reverse=True
        )[:num_chunks]
        ranked_indices = sorted(ranked_indices)

        # Join ORIGINAL chunks
        summary = "\n\n".join([original_chunks[i] for i in ranked_indices])

        # Collect preprocessed versions of top-K chunks for display
        preprocessed_top = {
            original_chunks[i]: preprocessed_chunks[i] for i in ranked_indices
        }

        result = self._build_result(
            summary=summary,
            original_text=text,
            scores=scores,
            metadata={
                "graph_nodes": graph.number_of_nodes(),
                "graph_edges": graph.number_of_edges(),
                "total_chunks": len(chunk_pairs),
                "chunk_size": chunk_size,
            },
        )
        result["preprocessed_chunks"] = preprocessed_top
        return result
