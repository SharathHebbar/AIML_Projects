import pandas as pd
import streamlit as st

from llm_auditor import (
    DEFAULT_MODELS,
    generate_audit,
    summary_to_flat_dict,
    summary_to_markdown,
)
from pdf_utils import extract_text_from_pdf
from pubmed_client import search_pubmed

st.set_page_config(
    page_title="PubMed Clinical Auditor",
    page_icon="🧬",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "articles" not in st.session_state:
    st.session_state.articles = []
if "audits" not in st.session_state:
    st.session_state.audits = []

# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")

    provider = st.selectbox("LLM Provider", options=list(DEFAULT_MODELS.keys()))
    api_key = st.text_input(
        f"{provider} API Key",
        type="password",
        help="Your key is used only for this session and is never stored.",
    )
    model_name = st.text_input("Model Name", value=DEFAULT_MODELS[provider])

    st.divider()
    st.header("🔎 PubMed Search")

    PRESET_TERMS = [
        "noninvasive prenatal testing",
        "single-gene cfDNA",
        "fetal RhD",
        "cell-free DNA screening",
    ]
    selected_presets = st.multiselect(
        "Preset Keywords",
        options=PRESET_TERMS,
        default=["noninvasive prenatal testing"],
    )
    custom_query = st.text_input(
        "Additional / Custom Query",
        placeholder="e.g., microdeletion OR aneuploidy",
    )

    days_back = st.selectbox("Publication Date Range", options=[30, 90, 180, 365], index=1)
    max_results = st.slider("Max Articles", min_value=3, max_value=25, value=10)

    if st.button("Search PubMed", type="primary", use_container_width=True):
        parts = [f'"{term}"' for term in selected_presets]
        if custom_query.strip():
            parts.append(f"({custom_query.strip()})")
        combined_query = " OR ".join(parts)

        if not combined_query:
            st.warning("Select at least one keyword or enter a custom query.")
        else:
            with st.spinner("Querying PubMed..."):
                try:
                    results = search_pubmed(
                        query=combined_query,
                        days_back=days_back,
                        max_results=max_results,
                    )
                    st.session_state.articles = results
                    if not results:
                        st.info("No articles found for this query and date range.")
                except Exception as exc:
                    st.error(f"PubMed search failed: {exc}")

# ---------------------------------------------------------------------------
# Main Interface
# ---------------------------------------------------------------------------
st.title("🧬 PubMed Clinical & Statistical Auditor")
st.caption(
    "Search recent biomedical literature or upload a PDF manuscript to generate "
    "structured clinical summaries using your own LLM API key."
)

tab_pubmed, tab_pdf, tab_exports = st.tabs(
    ["📚 PubMed Finder", "📄 Upload PDF Manuscript", "📋 Generated Audits & Export"]
)

# --- Tab 1: PubMed Finder ---
with tab_pubmed:
    articles = st.session_state.articles
    if not articles:
        st.info("Use the sidebar to search PubMed and fetch recent manuscripts.")
    else:
        st.write(f"Found **{len(articles)}** articles:")
        for idx, art in enumerate(articles):
            with st.expander(f"{art['title']}  —  *{art['journal']} ({art['pub_date']})*", expanded=(idx == 0)):
                st.markdown(f"**Authors:** {art['authors']}")
                st.markdown(f"**PubMed Link:** [{art['url']}]({art['url']})")
                st.markdown("**Abstract:**")
                st.write(art["abstract"])

                if st.button("Audit This Article", key=f"audit_btn_{art['pmid']}_{idx}"):
                    with st.spinner(f"Auditing with {provider} ({model_name})..."):
                        try:
                            audit = generate_audit(
                                text=art["abstract"],
                                provider=provider,
                                api_key=api_key,
                                model_name=model_name,
                                title=art["title"],
                            )
                            st.session_state.audits.insert(
                                0,
                                {
                                    "title": art["title"],
                                    "meta": art,
                                    "audit": audit,
                                    "markdown": summary_to_markdown(art["title"], art, audit),
                                    "flat": summary_to_flat_dict(art["title"], art, audit),
                                },
                            )
                            st.success("Audit complete! View it in the 'Generated Audits & Export' tab.")
                        except Exception as exc:
                            st.error(f"Audit failed: {exc}")

# --- Tab 2: PDF Upload ---
with tab_pdf:
    uploaded_pdf = st.file_uploader("Upload a biomedical manuscript (PDF)", type=["pdf"])
    pdf_title = st.text_input("Optional Manuscript Title", placeholder="Leave blank to use filename")

    if uploaded_pdf and st.button("Extract & Audit PDF", type="primary"):
        title = pdf_title.strip() or uploaded_pdf.name
        with st.spinner("Extracting PDF text and generating clinical audit..."):
            try:
                pdf_text = extract_text_from_pdf(uploaded_pdf)
                if not pdf_text:
                    st.warning("No readable text found in this PDF (it may be a scanned image).")
                else:
                    meta = {
                        "authors": "Uploaded PDF",
                        "journal": "Local File",
                        "pub_date": "N/A",
                        "url": uploaded_pdf.name,
                    }
                    audit = generate_audit(
                        text=pdf_text,
                        provider=provider,
                        api_key=api_key,
                        model_name=model_name,
                        title=title,
                    )
                    st.session_state.audits.insert(
                        0,
                        {
                            "title": title,
                            "meta": meta,
                            "audit": audit,
                            "markdown": summary_to_markdown(title, meta, audit),
                            "flat": summary_to_flat_dict(title, meta, audit),
                        },
                    )
                    st.success("PDF audit complete! View it in the 'Generated Audits & Export' tab.")
            except Exception as exc:
                st.error(f"PDF audit failed: {exc}")

# --- Tab 3: Audits & Export ---
with tab_exports:
    audits = st.session_state.audits
    if not audits:
        st.info("No audits generated yet. Audit a PubMed article or upload a PDF to get started.")
    else:
        col1, col2, col3 = st.columns([2, 2, 1])

        full_md = "\n\n".join(item["markdown"] for item in audits)
        df = pd.DataFrame([item["flat"] for item in audits])
        csv_data = df.to_csv(index=False).encode("utf-8")

        with col1:
            st.download_button(
                "⬇️ Export All to Markdown (.md)",
                data=full_md,
                file_name="pubmed_clinical_audits.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with col2:
            st.download_button(
                "⬇️ Export All to CSV (.csv)",
                data=csv_data,
                file_name="pubmed_clinical_audits.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with col3:
            if st.button("🗑️ Clear All", use_container_width=True):
                st.session_state.audits = []
                st.rerun()

        st.divider()
        for item in audits:
            st.markdown(item["markdown"])