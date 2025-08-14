import streamlit as st
import fitz
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# --- Page Config ---
st.set_page_config(page_title="StudyMate", layout="wide")

# --- CSS for alignment and styling ---
st.markdown("""
<style>
/* App background & font */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #1b1b1b, #e50914);
    color: #ffffff;
    font-family: 'Helvetica', sans-serif;
}

/* Header */
header { 
    position: sticky; 
    top: 0; 
    background-color: rgba(27,27,27,0.95); 
    padding: 20px 40px; 
    z-index: 999;
    box-shadow: 0 4px 15px rgba(0,0,0,0.5);
    border-bottom: 2px solid #e50914;
}

/* Main Title */
h1 {
    color: #e50914;
    text-align: center;
    font-family: 'Arial Black', sans-serif;
    font-size: 48px;
    margin-bottom: 5px;
}

/* Subtitle */
h2, h3, p {
    color: #ffffff;
}

/* Centered content container */
.centered {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}

/* Q&A Card */
.qa-card {
    background-color: rgba(30, 30, 30, 0.85);
    padding: 20px 25px;
    border-radius: 15px;
    margin: 15px auto;
    max-width: 900px;
    border-left: 6px solid #e50914;
    box-shadow: 0 6px 20px rgba(0,0,0,0.6);
    transition: transform 0.3s, box-shadow 0.3s;
}
.qa-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 12px 30px rgba(0,0,0,0.8);
}

/* Input fields */
.css-1r6slb0.egzxvld2, .css-1kyxreq.edgvbvh3 {
    background-color: rgba(255,255,255,0.1);
    color: #ffffff;
    border-radius: 25px;
    padding: 12px 20px;
    border: 1px solid #e50914;
    transition: all 0.3s;
}
.css-1kyxreq.edgvbvh3:focus {
    background-color: rgba(255,255,255,0.2);
    outline: none;
    box-shadow: 0 0 10px #e50914;
}

/* Buttons */
.stButton>button, .stDownloadButton>button {
    background-color: #e50914;
    color: #ffffff;
    font-weight: bold;
    border-radius: 15px;
    padding: 10px 25px;
    font-size: 16px;
    transition: all 0.3s;
}
.stButton>button:hover, .stDownloadButton>button:hover {
    transform: scale(1.05);
    box-shadow: 0 6px 20px rgba(255,21,21,0.5);
}
</style>
""", unsafe_allow_html=True)

# --- Header ---
st.title("StudyMate - AI PDF Q&A")
st.markdown('<div class="centered"><p>Upload PDFs and get concise, accurate answers grounded in your study material.</p></div>', unsafe_allow_html=True)

# --- Session State ---
if 'faiss_index' not in st.session_state:
    st.session_state['faiss_index'] = None
    st.session_state['all_chunks'] = []
    st.session_state['chunk_metadata'] = []
if 'qa_history' not in st.session_state:
    st.session_state['qa_history'] = []

# --- Cache embedding model ---
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer('all-MiniLM-L6-v2')
embedding_model = load_embedding_model()

# --- Cache LLM model ---
@st.cache_resource
def load_llm_model():
    model_name = "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    generator = pipeline("text2text-generation", model=model, tokenizer=tokenizer)
    return generator
generator = load_llm_model()

# --- PDF Uploader ---
uploaded_files = st.file_uploader("Choose PDF files", type="pdf", accept_multiple_files=True)

if uploaded_files:
    all_chunks = []
    chunk_metadata = []

    for pdf_file in uploaded_files:
        st.markdown(f'<div class="centered"><p><b>File:</b> {pdf_file.name}</p></div>', unsafe_allow_html=True)
        doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
        text = ""
        for page in doc:
            text += page.get_text()

        # Chunking
        words = text.split()
        chunk_size = 300
        overlap = 50
        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i:i+chunk_size])
            all_chunks.append(chunk)
            chunk_metadata.append({"file": pdf_file.name, "start_word": i})

    st.success(f"Total chunks created: {len(all_chunks)}")

    # Embeddings + FAISS
    if not st.session_state['faiss_index']:
        with st.spinner("Creating embeddings and indexing..."):
            embeddings = embedding_model.encode(all_chunks, show_progress_bar=True)
            dimension = embeddings.shape[1]
            index = faiss.IndexFlatL2(dimension)
            index.add(np.array(embeddings))
            st.session_state['faiss_index'] = index
            st.session_state['all_chunks'] = all_chunks
            st.session_state['chunk_metadata'] = chunk_metadata
        st.success("Embeddings created and indexed successfully!")
    else:
        st.info("Using existing embeddings.")

# --- Query Section ---
query = st.text_input("Ask a question about your PDFs:")

if query and st.session_state['faiss_index']:
    with st.spinner("Retrieving relevant content..."):
        query_embedding = embedding_model.encode([query])
        k = 1
        distances, indices = st.session_state['faiss_index'].search(np.array(query_embedding), k)
        retrieved_chunk = st.session_state['all_chunks'][indices[0][0]]

    prompt = f"""
Answer ONLY using the provided context. Maximum ONE sentence. If unknown, reply "I don't know".

Context:
{retrieved_chunk}

Question: {query}
Answer:
"""

    with st.spinner("Generating answer..."):
        result = generator(prompt, max_new_tokens=60, do_sample=False)
        answer = result[0]['generated_text'].strip().replace(prompt, "").strip()

    # Show answer
    st.markdown(f'<div class="qa-card"><h3>Answer:</h3><p>{answer}</p></div>', unsafe_allow_html=True)

    # Show source
    file_name = st.session_state['chunk_metadata'][indices[0][0]]['file']
    st.markdown(f'<div class="qa-card"><h3>Source Paragraph:</h3><p><b>From {file_name}:</b> {retrieved_chunk}</p></div>', unsafe_allow_html=True)

    st.session_state['qa_history'].append({"question": query, "answer": answer})

# --- Download Q&A History ---
if st.session_state['qa_history']:
    st.write("---")
    st.markdown('<div class="centered"><h3>Download Q&A History</h3></div>', unsafe_allow_html=True)
    qa_text = "\n\n".join([f"Q: {item['question']}\nA: {item['answer']}" for item in st.session_state['qa_history']])
    st.download_button("Download as TXT", qa_text, file_name="StudyMate_QA_History.txt")
