import streamlit as st
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Medical AI Assistant",
    page_icon="🏥",
    layout="wide"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #eef2ff, #e0f2fe, #f5f3ff);
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    text-align: center;
    color: #4338ca;
    padding: 15px;
}

.subtitle {
    text-align: center;
    font-size: 17px;
    color: #475569;
}

.stButton > button {
    background: linear-gradient(90deg, #6366f1, #2563eb);
    color: white;
    border-radius: 12px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# APPLICATION HEADER
# ==========================================

st.markdown("""
<div class="main-title">
    🏥 MEDICAL AI ASSISTANT
</div>

<div class="subtitle">
    Intelligent Medical Document Analysis & AI Question Answering
</div>
""", unsafe_allow_html=True)

st.divider()


# ==========================================
# WELCOME BANNER
# ==========================================

st.markdown("""
<div style="
background:linear-gradient(120deg,#4f46e5,#2563eb);
padding:30px;
border-radius:20px;
color:white;
text-align:center;">

<h2>Welcome to Medical AI Assistant 💙</h2>

<p>Upload your medical documents and ask questions.
Get intelligent answers powered by Generative AI.</p>

</div>
""", unsafe_allow_html=True)

st.write("")


# ==========================================
# INTERACTIVE FEATURE CARDS
# ==========================================

if "active_feature" not in st.session_state:
    st.session_state.active_feature = "AI Assistant"

col1, col2, col3 = st.columns(3)

with col1:
    st.info("📄 PDF Analysis\n\nUpload medical documents.")

    if st.button("Open PDF Analysis", use_container_width=True):
        st.session_state.active_feature = "PDF Analysis"

with col2:
    st.success("🤖 AI Assistant\n\nAsk questions using AI.")

    if st.button("Open AI Assistant", use_container_width=True):
        st.session_state.active_feature = "AI Assistant"

with col3:
    st.warning("🔍 Smart Search\n\nFind relevant information.")

    if st.button("Open Smart Search", use_container_width=True):
        st.session_state.active_feature = "Smart Search"

st.divider()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🏥 Medical AI")
st.sidebar.write("Your AI Document Assistant")

uploaded_files = st.sidebar.file_uploader(
    "Upload Medical PDFs",
    type=["pdf"],
    accept_multiple_files=True
)


# ==========================================
# LOAD MODELS
# ==========================================

@st.cache_resource
def load_models():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    llm = OllamaLLM(
        model="llama3.1:8b"
    )

    return embeddings, llm


embeddings, llm = load_models()


# ==========================================
# INITIALIZE SESSION STATE
# ==========================================

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# PROCESS MULTIPLE PDFs
# ==========================================

if st.sidebar.button("Process Documents"):

    if uploaded_files:

        try:

            chunks = []
            metadatas = []

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=100
            )

            for uploaded_file in uploaded_files:

                reader = PdfReader(uploaded_file)

                for page_number, page in enumerate(reader.pages):

                    text = page.extract_text()

                    if text:

                        page_chunks = splitter.split_text(text)

                        for chunk in page_chunks:

                            chunks.append(chunk)

                            metadatas.append({
                                "source": uploaded_file.name,
                                "page": page_number + 1
                            })

            if chunks:

                vector_db = FAISS.from_texts(
                    chunks,
                    embeddings,
                    metadatas=metadatas
                )

                st.session_state.vector_db = vector_db
                st.session_state.messages = []

                st.sidebar.success(
                    "All PDFs processed successfully!"
                )

                st.sidebar.info(
                    f"Total PDFs: {len(uploaded_files)}"
                )

                st.sidebar.info(
                    f"Total chunks: {len(chunks)}"
                )

            else:

                st.sidebar.error(
                    "No readable text found."
                )

        except Exception as e:

            st.sidebar.error(
                f"Processing error: {e}"
            )

    else:

        st.sidebar.warning(
            "Please upload PDFs."
        )


# ==========================================
# CHAT SECTION
# ==========================================
if st.session_state.active_feature == "AI Assistant":
    st.header("💬 Chat with Your Documents")


# DISPLAY PREVIOUS CHAT HISTORY

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            if "sources" in message:

                st.markdown("📚 **Sources**")

                for source in message["sources"]:
                    st.write(source)

# ==========================================
# PDF ANALYSIS
# ==========================================

if st.session_state.active_feature == "PDF Analysis":

    st.header("📄 PDF Analysis")

    if uploaded_files:

        st.success(f"{len(uploaded_files)} PDF files uploaded.")

        for file in uploaded_files:
            st.write("📄", file.name)

        if st.session_state.vector_db is not None:
            st.success("Documents processed successfully!")
        else:
            st.warning("Please click Process Documents in the sidebar.")

    else:
        st.info("Please upload PDF documents using the sidebar.")

# ==========================================
# CHAT INPUT
# ==========================================

question = st.chat_input(
    "Ask your medical question..."
)


if question and question.strip():

    question = question.strip()

    if st.session_state.vector_db is None:

        st.warning(
            "Please upload and process PDFs first."
        )

    else:

        # ==================================
        # STORE USER QUESTION
        # ==================================

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        try:

            # ==================================
            # RETRIEVE DOCUMENTS
            # ==================================

            results_with_scores = (
                st.session_state.vector_db
                .similarity_search_with_score(
                    question,
                    k=5
                )
            )

            # ==================================
            # KEEP TOP 5 RESULTS
            # ==================================

            results = []

            for document, score in results_with_scores:
                results.append(document)

            # ==================================
            # DISPLAY RETRIEVAL RESULTS
            # ==================================

            with st.expander("🔍 View Retrieval Results"):

                for document, score in results_with_scores:

                    st.write(
                        "File:",
                        document.metadata.get("source")
                    )

                    st.write(
                        "Page:",
                        document.metadata.get("page")
                    )

                    st.write(
                        "Distance:",
                        round(float(score), 4)
                    )

                    st.write("---")

            # ==================================
            # CHECK RESULTS
            # ==================================

            if not results:

                response = (
                    "Sorry, no readable information "
                    "was found in the uploaded documents."
                )

                sources = []

            else:

                # ==================================
                # EXTRACT CONTEXT
                # ==================================

                context = "\n\n".join(
                    result.page_content
                    for result in results
                )

                # ==================================
                # PREPARE PROMPT
                # ==================================

                prompt = f"""
You are a Medical AI Document Assistant.

Answer the user's question using ONLY the information
provided in the document context.

Instructions:

1. Read the context carefully.
2. Find the exact information related to the question.
3. Give a clear and simple answer.
4. Do not invent or assume medical information.
5. If the answer is not present in the context,
   say that the information is not available
   in the uploaded documents.
6. Do not provide a medical diagnosis.

Document Context:

{context}

User Question:

{question}

Answer:
"""

                # ==================================
                # GENERATE AI RESPONSE
                # ==================================

                response = llm.invoke(prompt)

                # ==================================
                # COLLECT SOURCES
                # ==================================

                sources = []

                for result in results:

                    source_info = (
                        f"📄 {result.metadata['source']} "
                        f"| Page {result.metadata['page']}"
                    )

                    if source_info not in sources:
                        sources.append(source_info)

            # ==================================
            # DISPLAY AI RESPONSE
            # ==================================

            with st.chat_message("assistant"):

                st.markdown(response)

                if sources:

                    st.markdown("📚 **Sources**")

                    for source in sources:
                        st.write(source)

            # ==================================
            # STORE CHAT HISTORY
            # ==================================

            st.session_state.messages.append({
                "role": "assistant",
                "content": response,
                "sources": sources
            })

        except Exception as e:

            st.error(
                f"AI response error: {e}"
            )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    "<center>🏥 Medical AI Assistant | Powered by RAG & Generative AI</center>",
    unsafe_allow_html=True
)