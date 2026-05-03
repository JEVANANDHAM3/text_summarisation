"""
Text preprocessing utilities for the summarization pipeline.
Handles document chunking, text preprocessing, and tokenization.
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import WordNetLemmatizer


class TextPreprocessor:
    """Handles all text preprocessing operations."""

    def __init__(self):
        """Initialize the preprocessor and ensure NLTK data is available."""
        self._ensure_nltk_data()
        self._stop_words = set(stopwords.words("english"))
        self._lemmatizer = WordNetLemmatizer()
        self._punctuation = set(string.punctuation)

    @staticmethod
    def _ensure_nltk_data():
        """Download required NLTK datasets if not already present."""
        resources = {
            "punkt": "tokenizers/punkt",
            "punkt_tab": "tokenizers/punkt_tab",
            "stopwords": "corpora/stopwords",
            "wordnet": "corpora/wordnet",
            "omw-1.4": "corpora/omw-1.4",
        }
        for name, path in resources.items():
            try:
                nltk.data.find(path)
            except LookupError:
                nltk.download(name, quiet=True)

    # ------------------------------------------------------------------
    # Chunking
    # ------------------------------------------------------------------

    def chunk_document(
        self, text: str, chunk_size: int = 3, overlap: int = 1
    ) -> list[str]:
        """
        Split document into overlapping chunks (sliding window of sentences).

        Each chunk is a group of `chunk_size` consecutive sentences.
        Consecutive chunks share `overlap` sentences for context continuity.

        Args:
            text: The input document text.
            chunk_size: Number of sentences per chunk.
            overlap: Number of overlapping sentences between consecutive chunks.
                     Must be less than chunk_size.

        Returns:
            A list of original-text chunks.
        """
        sentences = self.split_sentences(text)

        # Ensure overlap is valid
        overlap = max(0, min(overlap, chunk_size - 1))
        step = max(1, chunk_size - overlap)

        chunks = []
        for i in range(0, len(sentences), step):
            chunk_sentences = sentences[i : i + chunk_size]
            if chunk_sentences:  # skip empty slices
                chunk = " ".join(chunk_sentences)
                chunks.append(chunk)

        return chunks

    def preprocess_chunk(self, chunk: str) -> str:
        """
        Full NLP preprocessing pipeline for a single chunk.

        Steps:
            1. Lowercase the text.
            2. Remove URLs and email addresses.
            3. Remove numbers and special characters.
            4. Tokenize using NLTK word_tokenize.
            5. Remove punctuation tokens.
            6. Remove stopwords.
            7. Lemmatize each token (WordNet lemmatizer).
            8. Remove very short tokens (len <= 2).

        Args:
            chunk: Original text chunk.

        Returns:
            Preprocessed chunk as a single string of clean, lemmatized tokens.
        """
        text = chunk

        # 1. Lowercase
        text = text.lower()

        # 2. Remove URLs and emails
        text = re.sub(r"http\S+|www\S+|\S+@\S+", "", text)

        # 3. Remove numbers (standalone and mixed)
        text = re.sub(r"\b\d+\b", "", text)
        text = re.sub(r"[^a-z\s]", " ", text)

        # 4. Tokenize with NLTK
        tokens = word_tokenize(text)

        # 5. Remove punctuation tokens
        tokens = [t for t in tokens if t not in self._punctuation]

        # 6. Remove stopwords
        tokens = [t for t in tokens if t not in self._stop_words]

        # 7. Lemmatize (try verb first, then noun)
        lemmatized = []
        for token in tokens:
            lemma = self._lemmatizer.lemmatize(token, pos="v")  # verb
            if lemma == token:
                lemma = self._lemmatizer.lemmatize(token, pos="n")  # noun
            lemmatized.append(lemma)

        # 8. Remove very short tokens
        lemmatized = [t for t in lemmatized if len(t) > 2]

        return " ".join(lemmatized)

    def build_chunk_pairs(
        self, text: str, chunk_size: int = 3, overlap: int = 1
    ) -> list[tuple[str, str]]:
        """
        Build pairs of (original_chunk, preprocessed_chunk).

        The preprocessed version is used for vectorization/scoring.
        The original version is returned for the final summary.

        Args:
            text: The input document text.
            chunk_size: Number of sentences per chunk.
            overlap: Number of overlapping sentences between chunks.

        Returns:
            A list of (original_chunk, preprocessed_chunk) tuples.
        """
        chunks = self.chunk_document(text, chunk_size=chunk_size, overlap=overlap)
        pairs = []
        for chunk in chunks:
            preprocessed = self.preprocess_chunk(chunk)
            # Only include chunks that have meaningful content after preprocessing
            if preprocessed.strip():
                pairs.append((chunk, preprocessed))
        return pairs

    # ------------------------------------------------------------------
    # Sentence-level (kept for compatibility / sentence counting)
    # ------------------------------------------------------------------

    def split_sentences(self, text: str) -> list[str]:
        """
        Split text into sentences using NLTK tokenizer.

        Args:
            text: The input document text.

        Returns:
            A list of sentence strings.
        """
        sentences = sent_tokenize(text)
        # Filter out very short sentences (likely artifacts)
        sentences = [s.strip() for s in sentences if len(s.strip().split()) >= 3]
        return sentences

    def tokenize_words(self, text: str, remove_stopwords: bool = True) -> list[str]:
        """
        Tokenize text into words, optionally removing stopwords.

        Args:
            text: Input text to tokenize.
            remove_stopwords: Whether to filter out stopwords.

        Returns:
            A list of word tokens (lowercased, alphabetic only).
        """
        words = word_tokenize(text.lower())
        words = [w for w in words if w.isalpha()]

        if remove_stopwords:
            words = [w for w in words if w not in self._stop_words]

        return words

    def clean_text(self, text: str) -> str:
        """
        Clean raw text by removing extra whitespace and special characters.

        Args:
            text: Raw input text.

        Returns:
            Cleaned text string.
        """
        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text)
        # Remove special characters but keep basic punctuation
        text = re.sub(r"[^\w\s.,!?;:'\"-]", "", text)
        return text.strip()

    @property
    def stop_words(self) -> set:
        """Return the set of stopwords."""
        return self._stop_words
