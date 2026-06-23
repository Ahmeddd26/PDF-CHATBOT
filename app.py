import streamlit as st
import chromadb
import pypdf
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# --- SETUP ---
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY", ""))
chroma = chromadb.EphemeralClient()

# --- FUNCTIONS ---

def extract_text(pdf_file):
    """Extract raw text from an uploaded PDF file."""
    reader = pypdf.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def chunk_text(text, chunk_size=500, overlap=50):
    """
    Split text into overlapping chunks.
    Header (first line) is attached to every chunk so the model
    always knows whose document it is reading.
    """
    lines = text.strip().split('\n')
    # First non-empty line is treated as the document header
    header = next((l.strip() for l in lines if l.strip()), "")

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            # Prepend header to every chunk for context awareness
            chunks.append(f"[Document: {header}]\n{chunk}")
        start += chunk_size - overlap

    return chunks

def ingest_pdf(pdf_file, collection_name="pdf_docs"):
    """
    Full ingestion pipeline:
    Load PDF -> Extract text -> Chunk (with header) -> Store in vector DB.
    ChromaDB handles embeddings automatically.
    """
    try:
        chroma.delete_collection(collection_name)
    except Exception:
        pass

    collection = chroma.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    text = extract_text(pdf_file)
    chunks = chunk_text(text)

    st.info(f"Document split into {len(chunks)} chunks. Indexing...")

    collection.add(
        documents=chunks,
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )

    return collection, len(chunks)

def retrieve(query, collection, n=5):
    """Find the top-n most relevant chunks for a given user query."""
    results = collection.query(
        query_texts=[query],
        n_results=n
    )
    return results["documents"][0]

def ask(question, collection):
    """Retrieve relevant context and generate a grounded answer using Groq."""
    chunks = retrieve(question, collection)
    context = "\n\n---\n\n".join(chunks)

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise document assistant. "
                    "The context provided comes from the user's own uploaded document. "
                    "When the user refers to a person by name, treat it as referring to "
                    "the person described in the document. "
                    "Answer strictly based on the context provided. "
                    "Do not fabricate or infer anything beyond what is explicitly stated. "
                    "If the answer is genuinely not in the context, say: "
                    "'This information was not found in the uploaded document.'"
                    "If the answer is genuinely not in the context, say: "
                    "'This information was not found in the uploaded document.' "
                    "Important: This is a personal document (resume/CV). "
                    "All information in the document belongs to the person named at the top. "
                    "If a name appears at the top and education/CGPA appears below, "
                    "they belong to the same person."    
                    "Do not assume gender. If the document does not explicitly mention "
                    "gender pronouns, use 'they/them' or refer to the person by name only."                
                )
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}"
            }
        ]
    )
    return response.choices[0].message.content, chunks


# --- UI ---

st.set_page_config(page_title="PDF Chatbot", page_icon="📄")
st.markdown("""
<style>
    /* Dark navy background */
    .stApp { background: #070b12; }
    
    /* Sidebar */
    [data-testid="stSidebar"] { background: #0d1117; border-right: 0.5px solid rgba(255,255,255,0.08); }
    [data-testid="stSidebar"] * { color: rgba(255,255,255,0.85) !important; }
    
    /* Buttons */
    .stButton button { 
        background: linear-gradient(135deg, #4f8ef7, #a78bfa) !important;
        color: white !important; border: none !important;
        border-radius: 10px !important; font-weight: 500 !important;
    }
    
    /* Chat input */
    .stChatInput textarea {
        background: rgba(255,255,255,0.05) !important;
        border: 0.5px solid rgba(255,255,255,0.1) !important;
        border-radius: 16px !important; color: white !important;
    }
    
    /* Chat messages */
    [data-testid="stChatMessage"] { 
        background: rgba(255,255,255,0.03) !important;
        border: 0.5px solid rgba(255,255,255,0.07) !important;
        border-radius: 16px !important;
    }
    
    /* Success/info boxes */
    .stSuccess { background: rgba(79,142,247,0.1) !important; border-color: rgba(79,142,247,0.3) !important; }
    .stInfo { background: rgba(167,139,250,0.1) !important; }
    
    /* General text */
    .stApp p, .stApp label, .stApp span { color: rgba(255,255,255,0.8) !important; }
</style>
""", unsafe_allow_html=True)

st.title("📄 PDF Chatbot")
st.caption("Upload any PDF and ask questions about its content.")

with st.sidebar:
    st.header("Document Upload")
    uploaded_file = st.file_uploader("Select a PDF file", type="pdf")

    if uploaded_file:
        if st.button("Process Document", type="primary"):
            with st.spinner("Reading and indexing your document..."):
                collection, num_chunks = ingest_pdf(uploaded_file)
                st.session_state.collection = collection
                st.session_state.pdf_name = uploaded_file.name
                st.success(f"✅ Ready — {num_chunks} chunks indexed.")

if "collection" not in st.session_state:
    st.info("👈 Please upload and process a PDF from the sidebar to get started.")
else:
    st.success(f"📖 Active document: {st.session_state.pdf_name}")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if question := st.chat_input("Ask anything about your document..."):

        with st.chat_message("user"):
            st.write(question)
        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("assistant"):
            with st.spinner("Searching document and generating answer..."):
                answer, source_chunks = ask(question, st.session_state.collection)
                st.write(answer)

                with st.expander("📎 Source passages used to generate this answer"):
                    for i, chunk in enumerate(source_chunks):
                        st.caption(f"Passage {i + 1}:")
                        st.text(chunk[:300] + "...")

        st.session_state.messages.append({"role": "assistant", "content": answer})