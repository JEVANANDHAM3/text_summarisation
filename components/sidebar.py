"""
Sidebar UI component for the Streamlit app.
Handles file upload, pipeline selection, Ollama model, and summary length.
"""

import streamlit as st
from config.settings import Settings
from summarizers.ollama_summarizer import OllamaSummarizer


class Sidebar:
    """Renders the sidebar with all user controls."""

    PIPELINE_OPTIONS = {
        "TF-IDF → LLM": "TF-IDF",
        "TextRank → LLM": "TextRank",
        "LSA → LLM": "LSA",
    }

    def render(self) -> dict:
        """
        Render the sidebar and return user selections.

        Returns:
            Dictionary with keys:
                - 'uploaded_file': The uploaded file object (or None).
                - 'pipeline': The selected pipeline label (e.g. "TF-IDF → LLM").
                - 'extractive_method': The extractive technique name (e.g. "TF-IDF").
                - 'extraction_pct': Percentage of chunks to extract (10-70%).
                - 'chunk_size': Number of sentences per chunk.
                - 'ollama_model': Selected Ollama model name.
                - 'summarize_clicked': Whether the summarize button was clicked.
        """
        with st.sidebar:
            # --- Branding ---
            st.markdown(
                """
                <div style="text-align: center; padding: 1rem 0;">
                    <h1 style="
                        font-size: 1.8rem;
                        background: linear-gradient(135deg, #6C5CE7, #0984E3);
                        -webkit-background-clip: text;
                        -webkit-text-fill-color: transparent;
                        margin-bottom: 0.2rem;
                    ">📄 Doc Summarizer</h1>
                    <p style="color: #888; font-size: 0.85rem;">
                        Extractive → LLM Pipeline
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.divider()

            # --- File Upload ---
            st.markdown("### 📁 Upload Document")
            uploaded_file = st.file_uploader(
                "Choose a file",
                type=Settings.SUPPORTED_FILE_TYPES,
                help="Supported formats: TXT, PDF, DOCX",
                label_visibility="collapsed",
            )

            st.divider()

            # --- Pipeline Selection ---
            st.markdown("### 🔄 Choose Pipeline")

            pipeline_labels = list(self.PIPELINE_OPTIONS.keys())
            selected_pipeline = st.radio(
                "Select a summarization pipeline",
                options=pipeline_labels,
                index=0,
                label_visibility="collapsed",
                key="pipeline_radio",
            )

            extractive_method = self.PIPELINE_OPTIONS[selected_pipeline]
            color = Settings.TECHNIQUE_COLORS.get(extractive_method, "#888")

            # Show pipeline description
            st.markdown(
                f"""
                <div style="
                    background: linear-gradient(135deg, {color}18, {color}06);
                    border-left: 3px solid {color};
                    border-radius: 6px;
                    padding: 0.8rem 1rem;
                    margin-top: 0.5rem;
                    font-size: 0.82rem;
                    color: #bbb;
                    line-height: 1.6;
                ">
                    <strong style="color: {color};">{extractive_method}</strong> extracts key chunks
                    → <strong style="color: #0984E3;">Ollama LLM</strong> refines into a polished summary
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.divider()

            # --- Chunk Size ---
            st.markdown("### 🧩 Chunk Size")
            chunk_size = st.slider(
                "Sentences per chunk",
                min_value=Settings.MIN_CHUNK_SIZE,
                max_value=Settings.MAX_CHUNK_SIZE,
                value=Settings.DEFAULT_CHUNK_SIZE,
                step=1,
                help="Each chunk groups this many consecutive sentences together. "
                     "Larger chunks = more context per unit, fewer total chunks.",
                label_visibility="collapsed",
            )
            st.caption(f"**{chunk_size}** sentences per chunk")

            # --- Overlap ---
            max_overlap = min(Settings.MAX_OVERLAP, chunk_size - 1)
            overlap = st.slider(
                "Overlap between chunks",
                min_value=Settings.MIN_OVERLAP,
                max_value=max(0, max_overlap),
                value=min(Settings.DEFAULT_OVERLAP, max(0, max_overlap)),
                step=1,
                help="Number of sentences shared between consecutive chunks. "
                     "Overlap provides context continuity across chunk boundaries.",
                label_visibility="collapsed",
                disabled=chunk_size <= 1,
            )
            if overlap > 0:
                st.caption(f"**{overlap}** sentence{'s' if overlap > 1 else ''} overlap")
            else:
                st.caption("No overlap")

            st.divider()

            # --- Extraction Percentage Dial ---
            st.markdown("### 🎯 Top-K Extraction %")
            extraction_pct = st.slider(
                "Percentage of chunks to extract",
                min_value=Settings.MIN_EXTRACTION_PCT,
                max_value=Settings.MAX_EXTRACTION_PCT,
                value=Settings.DEFAULT_EXTRACTION_PCT,
                step=Settings.EXTRACTION_PCT_STEP,
                format="%d%%",
                help="The top-K% of chunks (by score) are selected and sent to the LLM.",
                label_visibility="collapsed",
            )
            st.caption(f"Extracting top **{extraction_pct}%** of chunks")

            st.divider()

            # --- Ollama Settings ---
            st.markdown("### 🤖 Ollama Model")

            ollama_available = OllamaSummarizer.is_ollama_available()

            if ollama_available:
                st.success("Ollama is running", icon="🟢")
                available_models = OllamaSummarizer.get_available_models()

                if available_models:
                    ollama_model = st.selectbox(
                        "Select Model",
                        options=available_models,
                        index=(
                            available_models.index(Settings.OLLAMA_DEFAULT_MODEL)
                            if Settings.OLLAMA_DEFAULT_MODEL in available_models
                            else 0
                        ),
                        label_visibility="collapsed",
                    )
                else:
                    st.warning("No models found. Run: `ollama pull mistral`")
                    ollama_model = Settings.OLLAMA_DEFAULT_MODEL
            else:
                st.error("Ollama is not running", icon="🔴")
                st.caption("Start with: `ollama serve`")
                ollama_model = Settings.OLLAMA_DEFAULT_MODEL

            st.divider()

            # --- Summarize Button ---
            can_summarize = uploaded_file is not None and ollama_available
            summarize_clicked = st.button(
                "🚀 Summarize",
                type="primary",
                use_container_width=True,
                disabled=not can_summarize,
            )

            if uploaded_file is None:
                st.info("Upload a document to get started", icon="💡")
            elif not ollama_available:
                st.warning("Start Ollama to enable summarization", icon="⚠️")

        return {
            "uploaded_file": uploaded_file,
            "pipeline": selected_pipeline,
            "extractive_method": extractive_method,
            "extraction_pct": extraction_pct,
            "chunk_size": chunk_size,
            "overlap": overlap,
            "ollama_model": ollama_model,
            "summarize_clicked": summarize_clicked,
        }
