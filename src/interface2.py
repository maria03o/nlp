import os
import re
import math
import string
from collections import Counter, defaultdict

import streamlit as st
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
from nltk.stem import SnowballStemmer

# Ensure NLTK resources
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)

# ------------ Configuration -------------
ARTICLES_FOLDER_DEFAULT = "All-in-many"
LABELS_FOLDER_DEFAULT = "All-in-many_classification"

tokenizer = RegexpTokenizer(
    r'(?:[A-Za-z]\.)+|[A-Za-z]+[-@]\d+(?:\.\d+)?|\d+[A-Za-z]+|\d+(?:[.,-]\d+)?%?|\w+(?:[-/]\w+)*|[.!?]+'
)
stemmer = SnowballStemmer("english")
stop_words = set(stopwords.words("english"))

# ------------ Preprocessing -------------
def preprocess(text):
    text = text.lower()
    text = re.sub(r"<\/?s>", "", text)  # remove <s> and </s>
    tokens = tokenizer.tokenize(text)

    tokens = [
        w for w in tokens
        if w not in stop_words and w not in string.punctuation and not w.isdigit()
    ]

    tokens = [stemmer.stem(w) for w in tokens]
    return tokens


# ------------ Load Data -------------
@st.cache_data(show_spinner=False)
def load_data(articles_folder, labels_folder):

    class_mapping = {
        "1": "Metaheuristics",
        "2": "Machine & Deep Learning",
        "3": "Combination of Metaheuristics & Machine/Deep Learning",
        "4": "Others"
    }

    class_docs = defaultdict(list)
    all_docs = []
    all_labels = []
    loaded_count = 0

    if not os.path.exists(articles_folder) or not os.path.exists(labels_folder):
        return class_docs, all_docs, all_labels, f"Folders not found: {articles_folder} or {labels_folder}"

    for label_file in os.listdir(labels_folder):

        if label_file.startswith("."):
            continue

        label_path = os.path.join(labels_folder, label_file)
        if not os.path.isfile(label_path):
            continue

        with open(label_path, "r", encoding="utf-8") as f:
            label_content = f.read().strip()

        match = re.search(r"[1-4]", label_content)
        if not match:
            continue

        class_id = match.group(0)
        class_name = class_mapping[class_id]

        # match article file name → SAME NAME
        article_path = os.path.join(articles_folder, label_file)
        if not os.path.isfile(article_path):
            continue

        try:
            with open(article_path, "r", encoding="utf-8") as f:
                text = f.read()
                tokens = preprocess(text)

                class_docs[class_name].append(tokens)
                all_docs.append(tokens)
                all_labels.append(class_name)
                loaded_count += 1

        except:
            continue

    if loaded_count == 0:
        msg = f"No documents loaded from {articles_folder} / {labels_folder}."
    else:
        msg = f"Loaded {loaded_count} documents from {len(class_docs)} classes."

    return class_docs, all_docs, all_labels, msg


# ------------ Compute Probabilities -------------
@st.cache_data(show_spinner=False)
def compute_probabilities(class_docs):

    class_priors = {}
    word_probs = {}
    vocab = set()
    class_word_counts = {}

    total_docs = sum(len(docs) for docs in class_docs.values())
    if total_docs == 0:
        return class_priors, word_probs, vocab, class_word_counts

    # Priors
    for c in class_docs:
        class_priors[c] = len(class_docs[c]) / total_docs

    # Build vocabulary across classes
    for c, docs in class_docs.items():
        for doc in docs:
            vocab.update(doc)

    V = len(vocab) if len(vocab) > 0 else 1

    # Conditional probabilities
    for c, docs in class_docs.items():
        all_words = [w for doc in docs for w in doc]
        counts = Counter(all_words)
        total_words = sum(counts.values())

        class_word_counts[c] = total_words
        denom = total_words + V  # Laplace smoothing denominator

        probs = {w: (counts.get(w, 0) + 1) / denom for w in vocab}
        probs["_UNSEEN_"] = 1 / denom

        word_probs[c] = probs

    return class_priors, word_probs, vocab, class_word_counts


# ------------ Classify Text -------------
def classify_text(text, class_priors, word_probs, vocab):

    tokens = preprocess(text)
    scores = {}

    for c in class_priors:

        scores[c] = math.log(class_priors[c]) if class_priors[c] > 0 else float("-inf")

        for w in tokens:
            if w in word_probs[c]:
                scores[c] += math.log(word_probs[c][w])
            else:
                scores[c] += math.log(word_probs[c]["_UNSEEN_"])

    # Softmax normalization
    max_score = max(scores.values())
    exps = {c: math.exp(scores[c] - max_score) for c in scores}
    probs = {c: exps[c] / sum(exps.values()) for c in exps}

    predicted = max(scores, key=scores.get)
    return predicted, scores, probs


# ------------ Streamlit App -------------
st.set_page_config(page_title="Naive Bayes Text Classifier", layout="wide")
st.title("Naive Bayes Text Classifier (Laplace smoothing)")

# Sidebar
st.sidebar.header("Data folders")
articles_folder = st.sidebar.text_input("Articles folder", ARTICLES_FOLDER_DEFAULT)
labels_folder = st.sidebar.text_input("Labels folder", LABELS_FOLDER_DEFAULT)

# Load data
with st.spinner("Loading documents..."):
    class_docs, all_docs, all_labels, load_msg = load_data(articles_folder, labels_folder)

st.sidebar.write(load_msg)

if not class_docs:
    st.warning("No documents found. Check folder structure and file names.")
    st.stop()

# Dataset summary
st.subheader("Dataset Summary")

doc_counts = {cls: len(docs) for cls, docs in class_docs.items()}
total_docs = sum(doc_counts.values())

col1, col2 = st.columns(2)
with col1:
    st.write(pd.DataFrame.from_dict(doc_counts, orient="index", columns=["count"]))
with col2:
    st.write("Total documents:", total_docs)
    st.write("Classes:", list(class_docs.keys()))

# Compute probabilities
if st.button("Compute Priors & Probabilities"):
    compute_probabilities.clear()

class_priors, word_probs, vocab, class_word_counts = compute_probabilities(class_docs)

# Priors
st.subheader("Class Priors")
st.dataframe(pd.DataFrame.from_dict(class_priors, orient="index", columns=["P(c)"]))

# Top words per class
st.subheader("Top Words per Class")
top_n = st.slider("Top N words", 5, 50, 15)
cols = st.columns(len(class_docs))

for i, (c, docs) in enumerate(class_docs.items()):
    words = [w for doc in docs for w in doc]
    freq = Counter(words).most_common(top_n)

    df = pd.DataFrame([
        {"word": w, "count": cnt, "P(w|c)": word_probs[c].get(w, word_probs[c]["_UNSEEN_"])}
        for w, cnt in freq
    ])

    with cols[i]:
        st.write(f"Class: {c}")
        st.dataframe(df)

# Word lookup
st.subheader("Lookup P(w|c)")
query_word = st.text_input("Word to lookup:")
if query_word:

    q = preprocess(query_word)
    if not q:
        st.warning("No valid tokens after preprocessing")
    else:
        q = q[0]
        rows = []
        for c in class_priors:
            rows.append({
                "Class": c,
                "P(w|c)": word_probs[c].get(q, word_probs[c]["_UNSEEN_"])
            })
        st.dataframe(pd.DataFrame(rows))

# Predict custom text
st.subheader("Classify Custom Text")
sample_text = st.text_area("Enter text:", height=200)

if st.button("Predict"):
    predicted, log_scores, probs = classify_text(sample_text, class_priors, word_probs, vocab)

    st.success(f"Predicted Class: {predicted}")

    df = pd.DataFrame([
        {"Class": c, "Log Score": log_scores[c], "P(c|text)": probs[c]}
        for c in class_priors
    ])

    st.dataframe(df)
