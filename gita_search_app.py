import streamlit as st
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Bhagavad Gita AI Search",
    page_icon="🕉",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

/* Main Background */
.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: white;
}

/* Title Styling */
.main-title {
    font-size: 42px;
    font-weight: bold;
    text-align: center;
    background: -webkit-linear-gradient(#FFD700, #FFA500);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 10px;
}

/* Subtitle */
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #ddd;
    margin-bottom: 30px;
}

/* Search Box */
.stTextInput > div > div > input {
    background-color: #1e1e1e;
    color: white;
    border-radius: 10px;
    padding: 10px;
}

/* Result Card */
.result-card {
    background: rgba(255, 255, 255, 0.08);
    padding: 20px;
    border-radius: 15px;
    margin-bottom: 20px;
    backdrop-filter: blur(8px);
}

/* Similarity Badge */
.similarity {
    background: #FFD700;
    color: black;
    padding: 5px 10px;
    border-radius: 20px;
    font-size: 12px;
    float: right;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    df = pd.read_csv("gita_dataset.csv")
    embeddings = np.load("gita_embeddings.npy")
    return df, embeddings

df, embeddings = load_data()

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# ---------------- HEADER ----------------
st.markdown('<div class="main-title">🕉 Bhagavad Gita AI Semantic Search</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Ask your question. Discover divine wisdom.</div>', unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("⚙️ Settings")
    top_k = st.slider("Number of Results", 1, 10, 3)
    st.markdown("---")
    st.markdown("Built with ❤️ using NLP & Transformers")

# ---------------- SEARCH INPUT ----------------
query = st.text_input("✨ What guidance are you seeking today?")

# ---------------- SEARCH LOGIC ----------------
if query:
    with st.spinner("Searching divine wisdom..."):
        query_embedding = model.encode([query])
        similarities = cosine_similarity(query_embedding, embeddings)[0]
        top_indices = similarities.argsort()[-top_k:][::-1]

    st.markdown("## 🔍 Top Matching Verses")

    chapter_col = next((col for col in df.columns if "chap" in col.lower()), None)
    verse_col = next((col for col in df.columns if "vers" in col.lower()), None)
    text_col = next((col for col in df.columns if "text" in col.lower()), None)

    for idx in top_indices:
        row = df.iloc[idx]
        similarity_score = f"{similarities[idx]:.3f}"

        st.markdown(f"""
        <div class="result-card">
            <span class="similarity">Similarity: {similarity_score}</span>
        """, unsafe_allow_html=True)

        if chapter_col and verse_col:
            st.markdown(f"### Chapter {row[chapter_col]} | Verse {row[verse_col]}")

        if text_col:
            st.markdown(f"{row[text_col]}")
        else:
            st.markdown(f"{row}")

        st.markdown("</div>", unsafe_allow_html=True)
