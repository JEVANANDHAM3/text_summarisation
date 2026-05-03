"""
Application-wide configuration settings.
"""


class Settings:
    """Centralized configuration for the Document Summarizer app."""

    # --- App Metadata ---
    APP_TITLE = "📄 Document Summarizer"
    APP_SUBTITLE = "Compare multiple summarization techniques side-by-side"
    PAGE_ICON = "📄"
    LAYOUT = "wide"

    # --- Summarization Defaults (percentage-based) ---
    DEFAULT_EXTRACTION_PCT = 35   # default 35% of sentences
    MIN_EXTRACTION_PCT = 10
    MAX_EXTRACTION_PCT = 70
    EXTRACTION_PCT_STEP = 5

    # --- Chunk Settings ---
    DEFAULT_CHUNK_SIZE = 3     # sentences per chunk
    MIN_CHUNK_SIZE = 1
    MAX_CHUNK_SIZE = 10
    DEFAULT_OVERLAP = 1        # overlapping sentences between chunks
    MIN_OVERLAP = 0
    MAX_OVERLAP = 5

    # --- Supported File Types ---
    SUPPORTED_FILE_TYPES = ["txt", "pdf", "docx"]

    # --- Ollama Configuration ---
    OLLAMA_BASE_URL = "http://localhost:11434"
    OLLAMA_DEFAULT_MODEL = "mistral"
    OLLAMA_GENERATE_ENDPOINT = "/api/generate"
    OLLAMA_TAGS_ENDPOINT = "/api/tags"
    OLLAMA_TIMEOUT = 120  # seconds

    # --- UI Strings ---
    TECHNIQUE_DESCRIPTIONS = {
        "TF-IDF": "Scores sentences using Term Frequency-Inverse Document Frequency weights. "
                  "Sentences with rare, important words get higher scores.",
        "TextRank": "Builds a graph of sentence similarities and applies the PageRank algorithm "
                    "to find the most central (important) sentences.",
        "LSA": "Uses Latent Semantic Analysis (SVD decomposition) to discover hidden topic "
               "dimensions and extract sentences that best represent them.",
        "Ollama LLM": "Takes the top-K extracted sentences from the chosen technique and uses "
                      "a locally running Mistral model to synthesize a polished, coherent final summary.",
    }

    # --- Colors for each technique (for charts/UI) ---
    TECHNIQUE_COLORS = {
        "TF-IDF": "#6C5CE7",
        "TextRank": "#00B894",
        "LSA": "#E17055",
        "Ollama LLM": "#0984E3",
    }
