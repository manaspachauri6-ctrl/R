
import streamlit as st
import tempfile
import os
import hashlib

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# PAGE CONFIGURATION
st.set_page_config(
    page_title="My RAG PDF Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 My RAG PDF Chatbot")
st.write("Upload your PDF and ask questions about its content.")


# SESSION STATE
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "processed_hash" not in st.session_state:
    st.session_state.processed_hash = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# LOAD EMBEDDING MODEL
@st.cache_resource
def load_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# PDF UPLOAD
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


# PROCESS PDF
if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    current_hash = hashlib.sha256(
        pdf_bytes
    ).hexdigest()

    if current_hash != st.session_state.processed_hash:

        with st.spinner("Processing PDF..."):

            temp_path = None

            try:

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(pdf_bytes)
                    temp_path = temp_file.name

                # LOAD PDF
                loader = PyPDFLoader(temp_path)
                documents = loader.load()

                if not documents:
                    st.error("No pages found in PDF.")
                    st.stop()

                # SPLIT PDF TEXT
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500,
                    chunk_overlap=50
                )

                chunks = splitter.split_documents(documents)

                if not chunks:
                    st.error(
                        "No readable text found. "
                        "Scanned PDFs need OCR."
                    )
                    st.stop()

                # CREATE EMBEDDINGS
                embeddings = load_embeddings()

                # CREATE FAISS DATABASE
                vectorstore = FAISS.from_documents(
                    chunks,
                    embeddings
                )

                # SAVE IN SESSION
                st.session_state.vectorstore = vectorstore

                st.session_state.processed_hash = current_hash

                st.session_state.messages = []

                st.success("PDF processed successfully!")

                st.write("Total pages:", len(documents))
                st.write("Total chunks:", len(chunks))

            except Exception as e:

                st.error(f"PDF processing error: {e}")

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)


# CHATBOT SECTION
if st.session_state.vectorstore is not None:

    st.divider()

    st.subheader("💬 Chat with your PDF")

    st.success("Your PDF is ready!")

    # DISPLAY CHAT HISTORY
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # USER QUESTION
    question = st.chat_input(
        "Ask a question about your PDF..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching PDF..."):

                try:

                    # SEARCH RELEVANT CHUNKS
                    results = (
                        st.session_state.vectorstore
                        .similarity_search_with_score(
                            question,
                            k=4
                        )
                    )

                    if not results:

                        answer = "No relevant information found."

                    else:

                        answer = (
                            "### Information found in your PDF\n\n"
                        )

                        for index, (doc, score) in enumerate(
                            results, start=1
                        ):

                            page = doc.metadata.get(
                                "page", "Unknown"
                            )

                            answer += (
                                f"**Result {index} "
                                f"(Page {page + 1 if isinstance(page, int) else page})**\n\n"
                            )

                            answer += doc.page_content.strip()

                            answer += "\n\n---\n\n"

                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:

                    st.error(f"Chatbot error: {e}")

else:

    st.info(
        "Please upload a PDF to activate your RAG chatbot."
    )


# SIDEBAR
with st.sidebar:

    st.header("About Project")

    st.write("RAG PDF Chatbot")

    st.write("Features:")

    st.write("- PDF Upload")
    st.write("- Text Extraction")
    st.write("- Text Chunking")
    st.write("- Hugging Face Embeddings")
    st.write("- FAISS Vector Database")
    st.write("- Semantic Search")
    st.write("- Chat History")

    if st.button("Clear Chat"):

        st.session_state.messages = []
        st.rerun()
        
