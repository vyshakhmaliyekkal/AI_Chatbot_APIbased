import streamlit as st
import os
from dotenv import load_dotenv
from groq import Groq

# LangChain Updated Imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# ==============================
# 🔐 Load Environment Variables
# ==============================
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("❌ GROQ_API_KEY not found in .env file")
    st.stop()

client = Groq(api_key=GROQ_API_KEY)

# ==============================
# 🖥️ Streamlit UI Setup
# ==============================
st.set_page_config(page_title="RAG Chatbot", layout="wide")
st.title("📄 RAG Document Chatbot (Groq + FAISS)")

# Session state
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ==============================
# 📂 Upload Section
# ==============================
uploaded_file = st.file_uploader("Upload a PDF Document", type=["pdf"])

if uploaded_file:
    with st.spinner("Processing document..."):

        # Save uploaded file temporarily
        with open("temp.pdf", "wb") as f:
            f.write(uploaded_file.read())

        # Load PDF
        loader = PyPDFLoader("temp.pdf")
        documents = loader.load()

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        docs = splitter.split_documents(documents)

        # Create embeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )

        # Create FAISS vector store
        vectorstore = FAISS.from_documents(docs, embeddings)

        st.session_state.vectorstore = vectorstore

    st.success("✅ Document processed successfully!")

# ==============================
# 💬 Chat Section
# ==============================
if st.session_state.vectorstore:

    user_question = st.chat_input("Ask a question about the document")

    if user_question:

        st.session_state.chat_history.append(
            {"role": "user", "content": user_question}
        )

        with st.spinner("Thinking..."):

            # Retrieve relevant chunks
            similar_docs = st.session_state.vectorstore.similarity_search(
                user_question, k=3
            )

            context = "\n\n".join(
                [doc.page_content for doc in similar_docs]
            )

            prompt = f"""
            You are a helpful assistant.
            Answer ONLY using the context below.
            If the answer is not found in the context,
            say: "Answer not found in document."

            Context:
            {context}

            Question:
            {user_question}
            """

            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3
            )

            answer = response.choices[0].message.content

        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer}
        )

# ==============================
# 🧾 Display Chat History
# ==============================
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])