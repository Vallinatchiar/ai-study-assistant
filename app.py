import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Load API key
load_dotenv()

def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def split_into_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_text(text)

def create_vector_store(chunks):
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    return vector_store

def build_chain(vector_store, mode):
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3,
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )

    if mode == "Answer Question":
        template = """
        You are a helpful study assistant.
        Use the context below to answer the question clearly.
        If the answer is not in the context, say "I couldn't find this in the document."

        Context: {context}
        Question: {question}

        Answer:
        """
    else:
        template = """
        You are a helpful study assistant.
        Summarize the context in simple bullet points for quick revision.

        Context: {context}
        Question: {question}

        Summary:
        """

    prompt = PromptTemplate.from_template(template)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain

st.set_page_config(page_title="AI Study Assistant", page_icon="📚")
st.title("📚 AI Study Assistant")
st.caption("Upload your notes PDF → Ask questions or get a summary")

with st.sidebar:
    st.header("⚙️ Settings")
    mode = st.radio(
        "What do you want to do?",
        ["Answer Question", "Summarize Topic"]
    )
    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("1. Upload PDF → text extracted")
    st.markdown("2. Text split into chunks (RAG)")
    st.markdown("3. Chunks embedded into vectors")
    st.markdown("4. Your query retrieves top chunks")
    st.markdown("5. Gemini answers using those chunks")

pdf = st.file_uploader("Upload your PDF notes", type="pdf")

if pdf:
    with st.spinner("Reading and indexing your PDF..."):
        text = extract_text(pdf)
        chunks = split_into_chunks(text)
        vector_store = create_vector_store(chunks)
        chain = build_chain(vector_store, mode)

    st.success(f"✅ PDF indexed! {len(chunks)} chunks created.")

    if mode == "Answer Question":
        query = st.text_input("Ask a question from your notes:")
    else:
        query = st.text_input("Enter a topic to summarize:")

    if query:
        with st.spinner("Thinking..."):
            answer = chain.invoke(query)

        st.markdown("### 💡 Response")
        st.markdown(answer)

        with st.expander("📄 Source chunks used"):
            retriever = vector_store.as_retriever(search_kwargs={"k": 3})
            docs = retriever.invoke(query)
            for i, doc in enumerate(docs):
                st.markdown(f"**Chunk {i+1}:**")
                st.caption(doc.page_content[:300] + "...")
else:
    st.info("👆 Upload a PDF to get started")