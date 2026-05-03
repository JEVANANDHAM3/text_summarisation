"""
Document Summarizer — Main Streamlit Application.

Pipeline: Upload Document → Pick one extractive method (TF-IDF / TextRank / LSA)
          → Extract key sentences → Feed to Ollama LLM → Final summary.
"""

import streamlit as st
import time
import math

from config.settings import Settings
from utils.document_loader import DocumentLoader
from components.sidebar import Sidebar
from components.summary_display import SummaryDisplay
from summarizers import SUMMARIZER_REGISTRY
from summarizers.ollama_summarizer import OllamaSummarizer


def configure_page():
    """Set up the Streamlit page configuration and custom styles."""
    st.set_page_config(
        page_title=Settings.APP_TITLE,
        page_icon=Settings.PAGE_ICON,
        layout=Settings.LAYOUT,
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

            .stApp { font-family: 'Inter', sans-serif; }

            .main-header { text-align: center; padding: 2rem 0 1rem 0; }
            .main-header h1 {
                font-size: 2.5rem; font-weight: 700;
                background: linear-gradient(135deg, #6C5CE7, #0984E3, #00B894);
                -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                margin-bottom: 0.3rem;
            }
            .main-header p { color: #888; font-size: 1.1rem; font-weight: 300; }

            .technique-card {
                background: linear-gradient(135deg, rgba(108,92,231,0.08), rgba(9,132,227,0.05));
                border: 1px solid rgba(108,92,231,0.15);
                border-radius: 12px; padding: 1.2rem; margin: 0.5rem 0;
                transition: transform 0.2s, box-shadow 0.2s;
            }
            .technique-card:hover {
                transform: translateY(-2px);
                box-shadow: 0 8px 25px rgba(108,92,231,0.15);
            }
            .technique-card h4 { margin: 0 0 0.4rem 0; font-weight: 600; }
            .technique-card p { margin: 0; font-size: 0.85rem; color: #999; line-height: 1.5; }

            [data-testid="stMetric"] {
                background: linear-gradient(135deg, rgba(108,92,231,0.06), rgba(9,132,227,0.03));
                border: 1px solid rgba(108,92,231,0.1);
                border-radius: 10px; padding: 0.8rem 1rem;
            }

            .stTabs [data-baseweb="tab-list"] { gap: 8px; }
            .stTabs [data-baseweb="tab"] { border-radius: 8px; padding: 8px 20px; font-weight: 500; }

            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #0e1117 0%, #1a1d23 100%);
            }

            .stButton > button[kind="primary"] {
                background: linear-gradient(135deg, #6C5CE7, #0984E3);
                border: none; border-radius: 10px; padding: 0.6rem 1.5rem; font-weight: 600;
                transition: transform 0.2s, box-shadow 0.2s;
            }
            .stButton > button[kind="primary"]:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 20px rgba(108,92,231,0.4);
            }

            .stProgress > div > div {
                background: linear-gradient(90deg, #6C5CE7, #0984E3);
                border-radius: 10px;
            }

            .final-summary-box {
                background: linear-gradient(135deg, rgba(9,132,227,0.12), rgba(0,184,148,0.08));
                border: 2px solid rgba(9,132,227,0.3);
                border-radius: 14px; padding: 1.5rem 2rem; margin: 1rem 0;
                line-height: 1.8; font-size: 1rem;
            }

            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header():
    """Render the main app header."""
    st.markdown(
        f"""
        <div class="main-header">
            <h1>{Settings.APP_TITLE}</h1>
            <p>{Settings.APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline_overview():
    """Show the 3 pipeline options visually when no file is uploaded."""
    st.markdown("### 🔄 Choose a Summarization Pipeline")
    st.markdown(
        """
        <p style="color: #888; font-size: 0.95rem; margin-bottom: 1.5rem;">
            Pick one of three extractive techniques. Its output is then refined by a local LLM.
        </p>
        """,
        unsafe_allow_html=True,
    )

    pipelines = [
        ("TF-IDF", "📊", Settings.TECHNIQUE_DESCRIPTIONS["TF-IDF"]),
        ("TextRank", "🕸️", Settings.TECHNIQUE_DESCRIPTIONS["TextRank"]),
        ("LSA", "🔬", Settings.TECHNIQUE_DESCRIPTIONS["LSA"]),
    ]

    cols = st.columns(3)
    for col, (name, icon, desc) in zip(cols, pipelines):
        color = Settings.TECHNIQUE_COLORS[name]
        with col:
            st.markdown(
                f"""
                <div class="technique-card">
                    <h4 style="color: {color};">{icon} {name}</h4>
                    <p>{desc}</p>
                    <div style="text-align:center; color:#0984E3; font-size:1.2rem; padding:0.5rem 0;">↓</div>
                    <p style="text-align:center; color:#0984E3; font-weight:600;">🤖 Ollama LLM</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; padding: 2rem; color: #666;">
            <p style="font-size: 1.3rem;">👆 Upload a document from the sidebar to get started</p>
            <p style="font-size: 0.9rem; margin-top: 0.5rem;">
                Supports <strong>TXT</strong>, <strong>PDF</strong>, and <strong>DOCX</strong> files
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def run_pipeline(
    text: str,
    extractive_method: str,
    extraction_pct: int,
    chunk_size: int,
    overlap: int,
    ollama_model: str,
) -> dict:
    """
    Run a single extractive → LLM pipeline.

    Args:
        text: Document text.
        extractive_method: Name of the extractive technique.
        extraction_pct: Percentage of chunks to extract (top-K %).
        chunk_size: Number of sentences per chunk.
        overlap: Number of overlapping sentences between chunks.
        ollama_model: Ollama model name.

    Returns:
        Dict with 'extractive_result' and 'llm_result'.
    """
    # Build chunk pairs and calculate top-K from percentage
    from utils.text_preprocessor import TextPreprocessor
    preprocessor = TextPreprocessor()
    chunk_pairs = preprocessor.build_chunk_pairs(
        text, chunk_size=chunk_size, overlap=overlap
    )
    total_chunks = len(chunk_pairs)
    num_chunks = max(1, math.ceil(total_chunks * extraction_pct / 100))

    progress = st.progress(0, text=f"⚙️ Step 1/2: Extracting with {extractive_method}...")
    st.caption(
        f"📊 Document → **{total_chunks}** chunks "
        f"({chunk_size} sent/chunk, {overlap} overlap) → "
        f"extracting top **{num_chunks}** ({extraction_pct}%)"
    )

    # --- Step 1: Extractive (uses preprocessed chunks for scoring) ---
    summarizer_class = SUMMARIZER_REGISTRY[extractive_method]
    summarizer = summarizer_class()

    start = time.time()
    extractive_result = summarizer.summarize(
        text, num_chunks=num_chunks, chunk_size=chunk_size, overlap=overlap
    )
    extractive_result["elapsed_time"] = round(time.time() - start, 2)
    extractive_result["total_chunks"] = total_chunks
    extractive_result["extracted_count"] = num_chunks
    extractive_result["extraction_pct"] = extraction_pct
    extractive_result["chunk_size"] = chunk_size
    extractive_result["overlap"] = overlap

    progress.progress(0.5, text=f"🤖 Step 2/2: Ollama LLM is refining the summary...")

    # --- Step 2: LLM Refinement (receives ORIGINAL chunks, not preprocessed) ---
    ollama = OllamaSummarizer(model=ollama_model)
    start = time.time()
    llm_result = ollama.summarize_from_extractions(
        original_text=text,
        extractions={extractive_method: extractive_result["summary"]},
        num_sentences=num_chunks * chunk_size,
    )
    llm_result["elapsed_time"] = round(time.time() - start, 2)

    progress.progress(1.0, text="✅ Done!")
    time.sleep(0.5)
    progress.empty()

    return {
        "extractive_result": extractive_result,
        "llm_result": llm_result,
        "pipeline": f"{extractive_method} → LLM",
    }


def main():
    """Main application entry point."""
    configure_page()
    render_header()

    # --- Sidebar ---
    sidebar = Sidebar()
    user_input = sidebar.render()

    uploaded_file = user_input["uploaded_file"]

    if uploaded_file is None:
        render_pipeline_overview()
        return

    # --- Load Document ---
    loader = DocumentLoader()
    try:
        text = loader.load(uploaded_file)
    except ValueError as e:
        st.error(f"❌ {str(e)}")
        return
    except Exception as e:
        st.error(f"❌ Failed to read document: {str(e)}")
        return

    if not text or len(text.strip()) < 50:
        st.warning("⚠️ The document appears to be empty or too short to summarize.")
        return

    # --- Document Preview ---
    display = SummaryDisplay()
    display.render_document_preview(text)

    # --- Run Pipeline ---
    if user_input["summarize_clicked"]:
        st.session_state["pipeline_result"] = run_pipeline(
            text=text,
            extractive_method=user_input["extractive_method"],
            extraction_pct=user_input["extraction_pct"],
            chunk_size=user_input["chunk_size"],
            overlap=user_input["overlap"],
            ollama_model=user_input["ollama_model"],
        )

    # --- Display Results ---
    if "pipeline_result" in st.session_state and st.session_state["pipeline_result"]:
        result = st.session_state["pipeline_result"]
        display.render_pipeline_result(
            extractive_result=result["extractive_result"],
            llm_result=result["llm_result"],
            pipeline_name=result["pipeline"],
        )


if __name__ == "__main__":
    main()
