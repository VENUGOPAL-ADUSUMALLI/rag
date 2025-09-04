import streamlit as st
import os
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import Chroma

# Load env variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ChromaDB persistence directory
PERSIST_DIR = "chroma_db"

# Streamlit page config
st.set_page_config(page_title="📄 RAG App", page_icon="🤖", layout="wide")

# Sidebar configuration
st.sidebar.title("⚙️ Settings")

# Chunk settings
chunk_size = st.sidebar.slider("Chunk Size", min_value=500, max_value=2000, value=1000, step=100)
chunk_overlap = st.sidebar.slider("Chunk Overlap", min_value=0, max_value=500, value=200, step=50)

# Model settings
temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1)
st.sidebar.markdown("---")
st.sidebar.info("Upload a document (PDF/TXT) and ask questions about it.")

st.title("📄 Retrieval Augmented Generation App")
st.caption("Ask questions directly from your documents using OpenAI + ChromaDB")

# Embeddings
embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
vectorstore = None

if os.path.exists(PERSIST_DIR):
    vectorstore = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)

# File uploader
uploaded_file = st.file_uploader("📂 Upload your document", type=["pdf", "txt"])

if uploaded_file:
    st.success(f"✅ {uploaded_file.name} uploaded successfully!")

    # Extract text
    text = ""
    if uploaded_file.type == "application/pdf":
        pdf_reader = PdfReader(uploaded_file)
        for page in pdf_reader.pages:
            if page.extract_text():
                text += page.extract_text()
    else:
        text = uploaded_file.read().decode("utf-8")

    # Split text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = text_splitter.split_text(text)

    # Store into Chroma
    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR
    )
    vectorstore.persist()

# Run Q&A if vectorstore available
if vectorstore:
    retriever = vectorstore.as_retriever()
    llm = ChatOpenAI(
        openai_api_key=OPENAI_API_KEY,
        model="gpt-4o-mini",
        temperature=temperature
    )
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

    st.subheader("💬 Ask a Question")
    query = st.text_input("Type your question about the document:")

    if query:
        with st.spinner("🔍 Thinking..."):
            answer = qa_chain.run(query)

        with st.container():
            st.markdown("### 📌 Answer")
            st.success(answer)
else:
    st.warning("⚠️ No documents loaded yet. Please upload a PDF or TXT.")

# Footer
st.markdown("---")
st.markdown(
    "<center>🚀 Built with Streamlit + LangChain + ChromaDB + OpenAI</center>",
    unsafe_allow_html=True
)
