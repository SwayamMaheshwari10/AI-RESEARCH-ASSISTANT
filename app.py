import os
import tempfile

import streamlit as st

from src.data_loader import load_all_pdfs
from src.search import RAGSearch

st.set_page_config(page_title="Research Assistant (RAG)", layout="wide")
st.title("📄 AI Research Assistant")
st.write("Upload research papers (PDFs) and ask questions grounded in their content.")

if "rag" not in st.session_state:
    st.session_state.rag = None

# ----------------------------
# Sidebar – PDF upload
# ----------------------------
st.sidebar.header("📤 Upload PDFs")
uploaded_files = st.sidebar.file_uploader(
    "Upload one or more research papers", type=["pdf"], accept_multiple_files=True
)

if st.sidebar.button("🔍 Submit & Process Documents"):
    if not uploaded_files:
        st.sidebar.warning("Please upload at least one PDF.")
    else:
        with st.spinner("Processing documents..."):
            temp_dir = tempfile.mkdtemp()
            for file in uploaded_files:
                with open(os.path.join(temp_dir, file.name), "wb") as f:
                    f.write(file.read())

            rag = RAGSearch()
            rag.index_documents(load_all_pdfs(temp_dir))  # chunk, embed, store, build BM25
            st.session_state.rag = rag
        st.sidebar.success("✅ Documents processed successfully!")

# ----------------------------
# Main – Question Answering
# ----------------------------
st.header("❓ Ask a Question")

if st.session_state.rag is None:
    st.info("Upload and index PDFs to start asking questions.")
else:
    query = st.text_input(
        "Enter your question about the uploaded papers:",
        placeholder="e.g. What is the main contribution of this paper?",
    )

    if st.button("💡 Get Answer"):
        if not query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Generating answer..."):
                answer = st.session_state.rag.search_and_summarize(query)

            st.subheader("📌 Answer")
            answer_text, _, sources_text = answer.partition("\n\nSources:\n")
            st.write(answer_text)

            if sources_text:
                st.markdown("### 📚 Sources")
                for line in sources_text.split("\n"):
                    st.markdown(f"- {line}")
