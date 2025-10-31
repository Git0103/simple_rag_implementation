import os
import streamlit as st
from chunk_n_emb import build_vectorstore
from retriever import get_retriever
from augment import augment_query
from generator import generate_answer

st.set_page_config(page_title="📄 PDF Chatbot", layout="wide")
st.title("🧠 Chat with Your PDFs")

# --- Upload & Store Files Locally ---
uploaded_files = st.file_uploader(
    "Upload your PDF or text files",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

if uploaded_files:
    os.makedirs("docs", exist_ok=True)
    for uploaded_file in uploaded_files:
        with open(os.path.join("docs", uploaded_file.name), "wb") as f:
            f.write(uploaded_file.getbuffer())
    st.success(f"✅ Uploaded {len(uploaded_files)} file(s) to /docs/")

# --- Build/Refresh Index ---
if st.button("🧱 Build / Refresh Index"):
    if not os.listdir("docs"):
        st.error("Upload at least one document first.")
    else:
        with st.spinner("🔍 Embedding and building FAISS index..."):
            vectordb = build_vectorstore("docs")
        st.session_state.vectordb = vectordb
        st.success("🎯 Index built successfully!")

# --- Chat Interface ---
st.divider()
st.subheader("💬 Chat with your documents")


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

query = st.chat_input("Ask something about your PDFs...")

if query:
    if "vectordb" not in st.session_state or st.session_state.vectordb is None:
        if not os.path.exists("faiss_index"):
            st.error("⚠️ Please build the index first.")
        else:
            st.session_state.vectordb = get_retriever()
    retriever = st.session_state.vectordb.as_retriever(search_kwargs={"k": 4})
    context = augment_query(query, retriever)
    with st.spinner("🤖 Thinking..."):
        answer = generate_answer(query, context)

    st.session_state.chat_history.append({"user": query, "bot": answer})

# --- Display Chat History ---
for chat in st.session_state.chat_history:
    st.chat_message("user").write(chat["user"])
    st.chat_message("assistant").write(chat["bot"])
