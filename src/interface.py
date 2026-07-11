import os
import re
from collections import Counter
import streamlit as st

# === BASE FOLDER ===
FOLDER_PATH = "articles"

# ------------------------------------------------------------
# === N-gram Processing ===
# ------------------------------------------------------------
@st.cache_data(show_spinner=False)
def build_ngram_models(folder_path=FOLDER_PATH):
    all_text = ""
    for root, dirs, files in os.walk(folder_path):
        for filename in files:
            if filename.endswith(".txt"):
                file_path = os.path.join(root, filename)
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        all_text += f.read().lower() + " "
                except Exception as e:
                    print(f"⚠️ Error reading {file_path}: {e}")

    # Tokenization
    tokens = re.findall(r"\b\w+\b", all_text)

    # Build n-grams
    unigrammes = tokens
    bigrammes = [(tokens[i], tokens[i+1]) for i in range(len(tokens)-1)]
    trigrammes = [(tokens[i], tokens[i+1], tokens[i+2]) for i in range(len(tokens)-2)]

    # Frequencies
    freq_uni = Counter(unigrammes)
    freq_bi = Counter(bigrammes)
    freq_tri = Counter(trigrammes)

    N = sum(freq_uni.values())

    # Probabilities
    P_uni = {mot: c / N for mot, c in freq_uni.items()}
    P_bi = {(w1, w2): c / freq_uni[w1] for (w1, w2), c in freq_bi.items() if freq_uni[w1] > 0}
    P_tri = {(w1, w2, w3): c / freq_bi[(w1, w2)] for (w1, w2, w3), c in freq_tri.items() if (w1, w2) in freq_bi and freq_bi[(w1, w2)] > 0}

    return freq_uni, freq_bi, freq_tri, P_uni, P_bi, P_tri, N


# === Prediction functions (your code) ===
def next_word_one_word(context_word, P_bi, top_n=10):
    candidates = {w2: p for (w1, w2), p in P_bi.items() if w1 == context_word}
    if not candidates:
        return []
    sorted_candidates = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
    return sorted_candidates[:top_n]


def next_word_two_words(w1, w2, P_bi, P_tri, lambda1=0.4, lambda2=0.6, top_n=10):
    candidates = {}
    vocab = set([w for (_, w) in P_bi.keys()])
    for w in vocab:
        p_bi = P_bi.get((w2, w), 0)
        p_tri = P_tri.get((w1, w2, w), 0)
        p_interp = lambda1 * p_bi + lambda2 * p_tri
        candidates[w] = p_interp
    sorted_candidates = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
    return sorted_candidates[:top_n]


# ------------------------------------------------------------
# === Streamlit Interface ===
# ------------------------------------------------------------
st.set_page_config(page_title="N-gram Explorer", layout="wide")

st.title("📊 N-gram Language Model Explorer")
st.markdown("""
Explore your N-gram model (Unigram, Bigram, Trigram) built from your article collection.
""")

# Load models
with st.spinner("Building N-gram models..."):
    freq_uni, freq_bi, freq_tri, P_uni, P_bi, P_tri, N = build_ngram_models()

# Sidebar – model selection
st.sidebar.header("⚙️ Settings")
model_type = st.sidebar.radio("Select Model", ["Unigram", "Bigram", "Trigram"])

st.sidebar.markdown("---")
top_n = st.sidebar.slider("Number of Top Results", 5, 30, 10)

st.sidebar.markdown("---")
st.sidebar.write("📘 Total Tokens:", N)
st.sidebar.write("🔹 Unique Unigrams:", len(freq_uni))
st.sidebar.write("🔹 Unique Bigrams:", len(freq_bi))
st.sidebar.write("🔹 Unique Trigrams:", len(freq_tri))

# ------------------------------------------------------------
# === Display Section
# ------------------------------------------------------------
st.subheader(f"🔍 Top {top_n} {model_type}s")

if model_type == "Unigram":
    sorted_items = sorted(freq_uni.items(), key=lambda x: x[1], reverse=True)[:top_n]
    for word, count in sorted_items:
        st.write(f"**{word}** — freq: {count} | P = {P_uni[word]:.6f}")

elif model_type == "Bigram":
    sorted_items = sorted(freq_bi.items(), key=lambda x: x[1], reverse=True)[:top_n]
    for (w1, w2), count in sorted_items:
        st.write(f"**{w1} {w2}** — freq: {count} | P = {P_bi[(w1, w2)]:.6f}")

else:
    sorted_items = sorted(freq_tri.items(), key=lambda x: x[1], reverse=True)[:top_n]
    for (w1, w2, w3), count in sorted_items:
        st.write(f"**{w1} {w2} {w3}** — freq: {count} | P = {P_tri[(w1, w2, w3)]:.6f}")

st.markdown("---")

# ------------------------------------------------------------
# === Next Word Prediction
# ------------------------------------------------------------
st.subheader("💬 Next Word Prediction")

if model_type == "Bigram":
    context = st.text_input("Enter one word (context):", "")
    if st.button("Predict"):
        if context.strip():
            predictions = next_word_one_word(context.strip().lower(), P_bi, top_n=top_n)
            if predictions:
                for w, p in predictions:
                    st.write(f"**{context} → {w}** | P = {p:.6f}")
            else:
                st.warning("No predictions found for that word.")
        else:
            st.info("Enter a context word to start prediction.")

elif model_type == "Trigram":
    col1, col2 = st.columns(2)
    with col1:
        w1 = st.text_input("First context word:", "")
    with col2:
        w2 = st.text_input("Second context word:", "")
    if st.button("Predict Next Word"):
        if w1 and w2:
            predictions = next_word_two_words(w1.lower(), w2.lower(), P_bi, P_tri, top_n=top_n)
            for w, p in predictions:
                st.write(f"**{w1} {w2} → {w}** | P = {p:.6f}")
        else:
            st.warning("Please enter two words for context.")

else:
    st.info("Unigram model doesn’t predict next words — choose Bigram or Trigram.")

st.markdown("---")
st.caption("Built with ❤️ for your NLP Lab exploration.")

