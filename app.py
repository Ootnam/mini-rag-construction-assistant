import streamlit as st
from rag import MiniRAG
from utils import load_documents, chunk_documents

st.set_page_config(page_title="Mini RAG Assistant", layout="wide")

st.title("🏗️ Construction AI Assistant")

@st.cache_resource
def load_rag():
    docs = load_documents()
    chunks = chunk_documents(docs)
    return MiniRAG(chunks)

rag = load_rag()

query = st.chat_input("Ask your question...")

if query:
    with st.chat_message("user"):
        st.write(query)

    retrieved, answer = rag.query(query)

    with st.chat_message("assistant"):
        st.markdown("### 📄 Retrieved Context")

        for r in retrieved:
            st.write(f"📄 Source: {r[0]['source']}")
            st.info(r[0]["text"])

        st.markdown("---")
        st.markdown("### 🤖 Final Answer")
        st.success(answer)