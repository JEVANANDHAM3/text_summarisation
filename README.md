# 📄 Document Summarizer — Project Documentation

## 1. Project Overview

This is a **Streamlit-based NLP document summarization application** that implements a two-stage **Extractive → Abstractive** pipeline. Users upload a document (TXT, PDF, or DOCX), choose one of three extractive NLP techniques, and the system:

1. **Extracts** the most important chunks using the chosen technique (TF-IDF, TextRank, or LSA).
2. **Refines** those chunks into a polished final summary using a locally running **Ollama LLM** (Mistral).

### Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend / UI | Streamlit |
| NLP Preprocessing | NLTK (tokenization, stopwords, lemmatization) |
| Vectorization | scikit-learn (`TfidfVectorizer`) |
| Graph Analysis | NetworkX (PageRank) |
| Dimensionality Reduction | scikit-learn (`TruncatedSVD`) |
| LLM Backend | Ollama (local Mistral model) |
| Document Parsing | PyPDF2, python-docx |

---

## 2. Architecture & Data Flow

```mermaid
flowchart TD
    A["📁 Upload Document\n(TXT / PDF / DOCX)"] --> B["DocumentLoader\nExtract raw text"]
    B --> C["TextPreprocessor\nSentence splitting → Chunking → NLP cleanup"]
    C --> D{"Choose Extractive Method"}
    D -->|TF-IDF| E["TFIDFSummarizer\nScore chunks by avg TF-IDF weight"]
    D -->|TextRank| F["TextRankSummarizer\nPageRank on similarity graph"]
    D -->|LSA| G["LSASummarizer\nSVD topic decomposition"]
    E --> H["Top-K Original Chunks\n(extractive summary)"]
    F --> H
    G --> H
    H --> I["OllamaSummarizer\nLLM refines into coherent summary"]
    I --> J["✅ Final Polished Summary"]
```

### Key Design Principle: Dual-Track Chunks

Every extractive summarizer works with **chunk pairs** — `(original_chunk, preprocessed_chunk)`:

- **Preprocessed chunks** → used for mathematical scoring (TF-IDF vectors, graph edges, SVD).
- **Original chunks** → returned in the final summary so the output reads naturally.

This separation ensures the NLP math operates on clean tokens while the user sees readable text.

---

## 3. Project Structure

```
nlp/
├── app.py                          # Main Streamlit entry point & pipeline orchestration
├── requirements.txt                # Python dependencies
├── config/
│   └── settings.py                 # Centralized configuration constants
├── utils/
│   ├── document_loader.py          # File parsing (TXT, PDF, DOCX)
│   └── text_preprocessor.py        # Chunking + NLP preprocessing
├── summarizers/
│   ├── __init__.py                 # Registry of all summarizers
│   ├── base.py                     # Abstract base class (SummarizerBase)
│   ├── tfidf_summarizer.py         # TF-IDF extractive summarizer
│   ├── textrank_summarizer.py      # TextRank extractive summarizer
│   ├── lsa_summarizer.py           # LSA extractive summarizer
│   └── ollama_summarizer.py        # Ollama LLM abstractive summarizer
└── components/
    ├── sidebar.py                  # Sidebar UI (upload, settings, controls)
    └── summary_display.py          # Results display (metrics, chunks, final summary)
```

---

## 4. Module-by-Module Breakdown

---

### 4.1 `config/settings.py` — Configuration

A single `Settings` class holding all application constants:

| Setting Group | Examples |
|---|---|
| App metadata | Title, icon, layout |
| Extraction defaults | 35% top-K, range 10–70% |
| Chunk settings | Default 3 sentences/chunk, 1 sentence overlap |
| Ollama config | `localhost:11434`, model `mistral`, 120s timeout |
| UI strings | Technique descriptions and color codes |

> [!TIP]
> All magic numbers are centralized here — no hardcoded values in other modules.

---

### 4.2 `utils/document_loader.py` — File Parsing

**Purpose:** Extract raw text from uploaded files.

| Format | Library | Method |
|--------|---------|--------|
| `.txt` | Built-in | UTF-8 decode, latin-1 fallback |
| `.pdf` | PyPDF2 | `PdfReader` → iterate pages → `extract_text()` |
| `.docx` | python-docx | `Document` → iterate paragraphs |

Returns a single string of the full document text.

---

### 4.3 `utils/text_preprocessor.py` — Chunking & NLP Preprocessing

This is the **core NLP engine** that prepares text for all summarizers.

#### 4.3.1 Sentence Splitting

Uses NLTK's `sent_tokenize` (Punkt tokenizer) to split text into sentences, filtering out fragments with fewer than 3 words.

#### 4.3.2 Chunking (Sliding Window)

Groups sentences into overlapping chunks using a sliding window:

```
Parameters: chunk_size=3, overlap=1
Sentences: [S1, S2, S3, S4, S5, S6, S7]

Chunk 1: [S1, S2, S3]    ← window starts at index 0
Chunk 2: [S3, S4, S5]    ← slides by (chunk_size - overlap) = 2
Chunk 3: [S5, S6, S7]    ← slides by 2 again
```

- **`chunk_size`**: How many sentences per chunk (default: 3)
- **`overlap`**: Shared sentences between consecutive chunks (default: 1)
- **`step`** = `chunk_size - overlap` (how far the window slides)

> [!NOTE]
> Overlap provides **context continuity** — a sentence at a chunk boundary is included in both adjacent chunks, preventing information loss at boundaries.

#### 4.3.3 NLP Preprocessing Pipeline

Each chunk goes through an 8-step cleanup for vectorization:

| Step | Operation | Example |
|------|-----------|---------|
| 1 | Lowercase | `"The Quick Fox"` → `"the quick fox"` |
| 2 | Remove URLs/emails | `"visit http://x.com"` → `"visit"` |
| 3 | Remove numbers & special chars | `"item 42!"` → `"item"` |
| 4 | NLTK word tokenization | `"don't stop"` → `["do", "n't", "stop"]` |
| 5 | Remove punctuation tokens | Filters out `.`, `,`, `!`, etc. |
| 6 | Remove stopwords | Filters out `"the"`, `"is"`, `"and"`, etc. |
| 7 | Lemmatization | `"running"` → `"run"`, `"studies"` → `"study"` |
| 8 | Remove short tokens (≤2 chars) | Filters out `"is"`, `"an"`, etc. |

#### 4.3.4 `build_chunk_pairs()`

The key method that ties it together — returns `list[tuple[original, preprocessed]]`. Empty preprocessed chunks are discarded.

---

### 4.4 `summarizers/base.py` — Abstract Base Class

`SummarizerBase` defines the contract for all summarizers:

- **Abstract properties**: `name`, `description`
- **Abstract method**: `summarize(text, num_chunks, chunk_size, overlap) → dict`
- **`_build_result()`**: Standardized output format containing:
  - `summary`, `method`, `type` (Extractive/Abstractive)
  - `original_word_count`, `summary_word_count`, `compression_ratio`
  - `scores` (chunk → score mapping), `metadata`

Every summarizer inherits this and shares a `TextPreprocessor` instance.

---

### 4.5 `summarizers/tfidf_summarizer.py` — TF-IDF Extractive

#### Underlying Principle: Term Frequency–Inverse Document Frequency

TF-IDF measures how **important** a word is to a chunk relative to the entire document.

```
TF(t, chunk) = (count of term t in chunk) / (total terms in chunk)
IDF(t) = log(N / df(t))     where N = total chunks, df(t) = chunks containing t
TF-IDF(t, chunk) = TF × IDF
```

- **High TF-IDF** → a word appears frequently in *this* chunk but rarely across *all* chunks → it's **distinctive and important**.
- **Low TF-IDF** → common word appearing everywhere (e.g., "document") → less informative.

#### Algorithm Steps

1. Build chunk pairs via `TextPreprocessor.build_chunk_pairs()`
2. Fit `TfidfVectorizer` on **preprocessed** chunks → sparse TF-IDF matrix
3. **Score each chunk** = mean of its TF-IDF row values (average importance of all its terms)
4. Select **top-K** chunks by score
5. Re-sort selected chunks by **original document order** (preserves narrative flow)
6. Join **original** (not preprocessed) chunks as the summary

> [!IMPORTANT]
> The chunk score is the **mean TF-IDF value** across all terms. Chunks with many rare, informative words score highest.

---

### 4.6 `summarizers/textrank_summarizer.py` — TextRank Extractive

#### Underlying Principle: Graph-Based Ranking (PageRank)

TextRank applies Google's **PageRank** algorithm to text. Instead of web pages linked by hyperlinks, we have **chunks linked by semantic similarity**.

The core idea: **A chunk is important if it is similar to many other important chunks.** This is a recursive definition resolved by iterative convergence.

#### Algorithm Steps

1. Build chunk pairs via `TextPreprocessor.build_chunk_pairs()`
2. Compute TF-IDF vectors for all **preprocessed** chunks
3. Build a **cosine similarity matrix** (how similar each pair of chunks is)
4. Zero the diagonal (no self-loops)
5. Construct a **NetworkX graph** from the similarity matrix (chunks = nodes, similarity = edge weights)
6. Run **PageRank** (iterative, max 200 iterations) → assigns an importance score to each node
7. Select **top-K** chunks by PageRank score, re-sorted by position

```mermaid
graph LR
    C1["Chunk 1"] -- "0.7" --> C2["Chunk 2"]
    C1 -- "0.3" --> C3["Chunk 3"]
    C2 -- "0.8" --> C3
    C2 -- "0.5" --> C4["Chunk 4"]
    C3 -- "0.6" --> C4
    style C2 fill:#00B894,color:#fff
    style C3 fill:#00B894,color:#fff
```

> [!NOTE]
> Chunks that are highly connected (similar to many others) act as "hubs" and get higher PageRank scores — they represent the document's central themes.

#### Cosine Similarity

Measures the angle between two TF-IDF vectors:

```
cos(A, B) = (A · B) / (||A|| × ||B||)
```

Value ranges from 0 (completely different) to 1 (identical content).

---

### 4.7 `summarizers/lsa_summarizer.py` — LSA Extractive

#### Underlying Principle: Latent Semantic Analysis (SVD)

LSA discovers **hidden (latent) topics** in the document by decomposing the TF-IDF matrix using **Singular Value Decomposition (SVD)**.

```
TF-IDF Matrix (chunks × terms) ≈ U × Σ × Vᵀ

U  = chunk-to-topic matrix (how much each chunk relates to each topic)
Σ  = diagonal matrix of singular values (topic importance)
Vᵀ = topic-to-term matrix (which words define each topic)
```

#### Algorithm Steps

1. Build chunk pairs via `TextPreprocessor.build_chunk_pairs()`
2. Compute TF-IDF matrix from **preprocessed** chunks
3. Apply **Truncated SVD** with `n_components = min(num_chunks, chunks-1, features)`
4. **Score each chunk** = L2 norm (Euclidean length) of its row in the U×Σ matrix
5. Select **top-K** chunks by score, re-sorted by position

```
chunk_score = √(u₁² + u₂² + ... + uₖ²)
```

A chunk that strongly participates in **multiple latent topics** gets a high score — it's a good representative of the document's diverse themes.

> [!TIP]
> LSA also reports **explained variance ratio** per component, showing how much of the document's information each latent topic captures.

---

### 4.8 `summarizers/ollama_summarizer.py` — LLM Abstractive

#### Underlying Principle: Large Language Model Abstractive Summarization

Unlike extractive methods (which copy chunks verbatim), abstractive summarization **generates new text** that paraphrases and synthesizes the input.

#### How It Works

1. Receives the **extracted summary** from the chosen technique (original chunks)
2. Constructs a **prompt** instructing the LLM to:
   - Combine insights from the extractive output
   - Eliminate redundancy
   - Preserve the most important points
   - Write in well-structured paragraphs
3. Sends the prompt to the local Ollama API (`POST /api/generate`)
4. Returns the LLM-generated summary with metadata (generation time, token count)

#### LLM Configuration

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `temperature` | 0.3 | Low randomness → factual, consistent output |
| `top_p` | 0.9 | Nucleus sampling → considers top 90% probability tokens |
| `stream` | false | Wait for complete response |
| `timeout` | 120s | Max wait time |

#### Utility Methods

- `is_ollama_available()` — pings the server's `/api/tags` endpoint
- `get_available_models()` — fetches installed model names from Ollama

---

### 4.9 `components/sidebar.py` — Sidebar UI

Renders all user controls and returns a dictionary of selections:

| Control | Type | Purpose |
|---------|------|---------|
| File uploader | `st.file_uploader` | Upload TXT/PDF/DOCX |
| Pipeline radio | `st.radio` | Choose TF-IDF→LLM, TextRank→LLM, or LSA→LLM |
| Chunk size slider | `st.slider` (1–10) | Sentences per chunk |
| Overlap slider | `st.slider` (0–5) | Overlapping sentences between chunks |
| Extraction % slider | `st.slider` (10–70%) | Percentage of chunks to extract |
| Model selector | `st.selectbox` | Choose from installed Ollama models |
| Summarize button | `st.button` | Triggers the pipeline |

Also shows Ollama server status (🟢 running / 🔴 not running).

---

### 4.10 `components/summary_display.py` — Results Display

Renders the two-step pipeline output:

**Step 1 — Extractive Results:**
- Metrics: total chunks, top-K count, word counts, compression ratio
- Expandable views: original extracted chunks, preprocessed chunks side-by-side
- Chunk score visualization (progress bars for top 10)
- Technical metadata (graph nodes/edges, SVD variance, feature count)

**Step 2 — LLM Results:**
- Metrics: generation time, model name, final word count, compression
- Final summary in a styled box
- LLM metadata (duration, token count)

---

### 4.11 `app.py` — Main Application

The orchestrator that ties everything together:

1. **`configure_page()`** — Sets Streamlit config and injects custom CSS (gradients, glassmorphism, animations)
2. **`render_header()`** — App title with gradient text
3. **`render_pipeline_overview()`** — Landing page showing the 3 pipeline options
4. **`run_pipeline()`** — Executes the two-step pipeline:
   - Calculates `num_chunks` from the extraction percentage
   - Runs the extractive summarizer
   - Feeds result to Ollama LLM
   - Shows progress bar through both steps
5. **`main()`** — Entry point: renders sidebar → loads document → runs pipeline → displays results

---

## 5. Comparison of Extractive Techniques

| Aspect | TF-IDF | TextRank | LSA |
|--------|--------|----------|-----|
| **Approach** | Statistical word importance | Graph-based centrality | Topic decomposition |
| **Core Math** | Term frequency × inverse doc frequency | PageRank on similarity graph | Singular Value Decomposition |
| **Chunk Score** | Mean TF-IDF value | PageRank score | L2 norm in topic space |
| **Strength** | Finds chunks with rare, distinctive words | Finds thematically central chunks | Finds chunks covering diverse topics |
| **Best For** | Technical docs with specialized vocabulary | Narrative texts with interconnected themes | Multi-topic documents |
| **Dependencies** | scikit-learn | scikit-learn + NetworkX | scikit-learn |

---

## 6. Running the Application

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start Ollama (in a separate terminal)
ollama serve

# 3. Pull a model (first time only)
ollama pull mistral

# 4. Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`. Upload a document, choose a pipeline, adjust chunk settings, and click **🚀 Summarize**.
