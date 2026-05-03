"""
Summary display UI component.
Renders the two-step pipeline result: extractive output + LLM final summary.
"""

import streamlit as st
from config.settings import Settings
from utils.text_preprocessor import TextPreprocessor


class SummaryDisplay:
    """Renders pipeline results: extractive step, then LLM refinement."""

    @staticmethod
    def render_pipeline_result(
        extractive_result: dict,
        llm_result: dict,
        pipeline_name: str,
    ):
        """
        Render the complete pipeline output (1 extractive + 1 LLM).

        Args:
            extractive_result: Result dict from the extractive method.
            llm_result: Result dict from the Ollama LLM refinement.
            pipeline_name: Display name like "TF-IDF → LLM".
        """
        method = extractive_result["method"]
        color = Settings.TECHNIQUE_COLORS.get(method, "#888")

        # ========== Pipeline Header ==========
        st.markdown("---")
        st.markdown(
            f"""
            <h2 style="
                background: linear-gradient(135deg, {color}, #0984E3);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin-bottom: 0.3rem;
            ">🔄 Pipeline: {pipeline_name}</h2>
            """,
            unsafe_allow_html=True,
        )

        # ========== Step 1: Extractive ==========
        st.markdown(
            f"""
            <h3 style="color: {color}; margin-top: 1.5rem;">
                ⚙️ Step 1 — {method} Extraction
            </h3>
            <p style="color: #888; font-size: 0.85rem;">
                Top-K chunks extracted from the document using {method}.
            </p>
            """,
            unsafe_allow_html=True,
        )

        # Metrics
        total_chunks = extractive_result.get("total_chunks", "?")
        extracted_n = extractive_result.get("extracted_count", "?")
        ext_pct = extractive_result.get("extraction_pct", "?")
        chunk_sz = extractive_result.get("chunk_size", "?")

        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("⚙️ Chunks", f"{total_chunks} ({chunk_sz} sent/chunk)")
        with col2:
            st.metric("🎯 Top-K", f"{extracted_n} / {total_chunks} ({ext_pct}%)")
        with col3:
            st.metric("📝 Original", f"{extractive_result['original_word_count']:,} words")
        with col4:
            st.metric("📋 Extracted", f"{extractive_result['summary_word_count']:,} words")
        with col5:
            st.metric("📉 Compression", f"{extractive_result['compression_ratio']}%")

        # Extracted chunks — show original + preprocessed side by side
        preprocessed_map = extractive_result.get("preprocessed_chunks", {})

        with st.expander(f"📄 Extracted Chunks — Original ({extracted_n} chunks)", expanded=False):
            st.text(extractive_result['summary'])

        if preprocessed_map:
            with st.expander(f"🔬 Preprocessed Chunks (used for scoring)", expanded=False):
                for i, (original, preprocessed) in enumerate(preprocessed_map.items(), 1):
                    st.markdown(f"**Chunk {i}**")
                    col_orig, col_prep = st.columns(2)
                    with col_orig:
                        st.markdown("**Original:**")
                        st.caption(original[:300] + ("..." if len(original) > 300 else ""))
                    with col_prep:
                        st.markdown("**After NLP Preprocessing:**")
                        st.caption(preprocessed[:300] + ("..." if len(preprocessed) > 300 else ""))
                    st.divider()

        # Chunk scores
        scores = extractive_result.get("scores", {})
        if scores:
            with st.expander("📈 Chunk Scores (Top 10)"):
                sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
                max_score = max(scores.values()) if scores.values() else 1
                for i, (sentence, score) in enumerate(sorted_scores[:10]):
                    truncated = sentence[:120] + "..." if len(sentence) > 120 else sentence
                    st.progress(
                        min(score / max_score, 1.0) if max_score > 0 else 0,
                        text=f"**#{i + 1}** ({score:.4f}) — {truncated}",
                    )

        # Technical metadata
        metadata = extractive_result.get("metadata", {})
        if metadata:
            with st.expander("🔧 Technical Details"):
                for key, value in metadata.items():
                    if key == "explained_variance_ratio":
                        st.markdown("**Explained Variance Ratio:**")
                        for j, v in enumerate(value):
                            st.progress(min(float(v), 1.0), text=f"Component {j + 1}: {v:.4f}")
                    else:
                        st.markdown(f"**{key.replace('_', ' ').title()}:** `{value}`")

        # ========== Arrow ==========
        st.markdown(
            """
            <div style="text-align: center; font-size: 2rem; color: #0984E3; padding: 0.5rem 0;">
                ⬇️
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ========== Step 2: LLM ==========
        st.markdown(
            """
            <h3 style="color: #0984E3; margin-top: 0.5rem;">
                🤖 Step 2 — LLM Refined Summary
            </h3>
            <p style="color: #888; font-size: 0.85rem;">
                The extracted sentences were sent to Ollama LLM for a polished, coherent summary.
            </p>
            """,
            unsafe_allow_html=True,
        )

        # LLM Metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("⏱️ Generation Time", f"{llm_result.get('elapsed_time', 0)}s")
        with col2:
            model = llm_result.get("metadata", {}).get("model", "N/A")
            st.metric("🤖 Model", model)
        with col3:
            st.metric("📋 Final Summary", f"{llm_result['summary_word_count']:,} words")
        with col4:
            st.metric("📉 Compression", f"{llm_result['compression_ratio']}%")

        # Final summary
        st.markdown(
            f"""
            <div class="final-summary-box">
                {llm_result['summary']}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # LLM metadata
        llm_meta = llm_result.get("metadata", {})
        if llm_meta:
            with st.expander("🔧 LLM Details"):
                if "total_duration_ms" in llm_meta:
                    st.markdown(f"**Generation Time:** `{llm_meta['total_duration_ms']:.0f} ms`")
                if "eval_count" in llm_meta:
                    st.markdown(f"**Tokens Generated:** `{llm_meta['eval_count']}`")
                if "techniques_used" in llm_meta:
                    st.markdown(f"**Input Technique:** {', '.join(llm_meta['techniques_used'])}")

    @staticmethod
    def render_document_preview(text: str):
        """Show a collapsible preview of the uploaded document."""
        word_count = len(text.split())

        # Use NLTK tokenizer for accurate sentence count
        preprocessor = TextPreprocessor()
        sentences = preprocessor.split_sentences(text)
        sentence_count = len(sentences)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("📝 Words", f"{word_count:,}")
        with col2:
            st.metric("📃 Sentences", f"{sentence_count:,}")
        with col3:
            st.metric("🔤 Characters", f"{len(text):,}")

        with st.expander("📖 Document Preview", expanded=False):
            st.text(text[:3000] + ("..." if len(text) > 3000 else ""))
