"""
╔══════════════════════════════════════════════════════════════════╗
║   TALN — TP N°2 : N-Gram Language Model  (Part 1)               ║
║   USTHB · Master 2 SII · 2024/2025                              ║
║   Instructor: I. KHENNAK                                        ║
╚══════════════════════════════════════════════════════════════════╝

Sections:
  I.   N-Gram Generation     — Unigram, Bigram, Trigram (± normalization)
  II.  MLE Probabilities     — Markov Hypothesis + Chain Rule
  III. Next-Word Prediction  — 1-word (bigram), 2-word (interpolated),
                               3-word (all possible next words)
  IV.  Sentence Probability  — raw and log probability of a test sentence

Run:
    python tp2_ngram_language_model.py
"""

import os
import re
import math
from collections import Counter
from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer
from nltk.tokenize import sent_tokenize
import nltk

nltk.download('punkt',     quiet=True)
nltk.download('punkt_tab', quiet=True)


# ==============================================================================
# CONSTANTS
# ==============================================================================

ARTICLES_DIR = "articles"
BOS          = "<s>"     # begin-of-sentence
EOS          = "</s>"    # end-of-sentence  (. ? ! per the TP)

STEMMERS = {
    "none":      None,
    "porter":    PorterStemmer(),
    "lancaster": LancasterStemmer(),
    "snowball":  SnowballStemmer("english"),
}


# ==============================================================================
# CORPUS LOADING
# ==============================================================================

def _demo_corpus():
    """Built-in fallback corpus (mirrors TP example topics)."""
    return (
        "Particle swarm optimization is a computational method. "
        "The algorithm explores the search space efficiently. "
        "Feature extraction is an important step in machine learning. "
        "Artificial intelligence and machine learning are related fields. "
        "The exploration and exploitation trade-off is fundamental. "
        "Particle swarm optimization algorithm solves complex problems. "
        "Neural networks are used for feature learning and representation. "
        "The problem of optimization requires exploration of the search space. "
        "Deep learning models learn features automatically from data. "
        "Swarm intelligence algorithms solve optimization problems effectively. "
        "Artificial bee colony is a swarm intelligence algorithm. "
        "Feature selection improves the performance of machine learning models. "
        "The algorithm converges to the optimal solution quickly. "
        "Exploration and exploitation are key concepts in reinforcement learning."
    )


def load_corpus(source="all"):
    """
    Load raw text from the articles directory.

    source : 'all' | 'V18' | 'V18/I5' | 'V18/I5/D1'
    """
    if not os.path.exists(ARTICLES_DIR):
        print("  ⚠ articles/ folder not found — using demo corpus.")
        return _demo_corpus()

    if source == "all":
        target = ARTICLES_DIR
    elif "/" in source:
        parts = source.split("/")
        if len(parts) == 2:
            vol, iss = parts
            target = os.path.join(ARTICLES_DIR,
                                  "Volume_" + vol[1:],
                                  "Issue_"  + iss[1:])
        else:
            vol, iss, doc = parts
            fname  = doc if doc.endswith(".txt") else doc + ".txt"
            target = os.path.join(ARTICLES_DIR,
                                  "Volume_" + vol[1:],
                                  "Issue_"  + iss[1:], fname)
    else:
        target = os.path.join(ARTICLES_DIR, "Volume_" + source[1:])

    texts = []
    for root, _, files in os.walk(target):
        for fname in sorted(files):
            if fname.endswith(".txt"):
                path = os.path.join(root, fname)
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        texts.append(f.read().lower())
                except Exception as e:
                    print("  ⚠ Cannot read %s: %s" % (path, e))

    if not texts:
        print("  ⚠ No .txt files at '%s' — using demo corpus." % target)
        return _demo_corpus()

    print("  ✓ Loaded %d document(s) from '%s'" % (len(texts), target))
    return "\n".join(texts)


# ==============================================================================
# TOKENIZATION  (with <s> / </s> markers as required by the TP)
# ==============================================================================

def tokenize(text, stemmer_name="none"):
    """
    Tokenize text into a flat list of words with BOS/EOS sentence markers.

    Steps:
      1. Sentence segmentation  (. ? ! → </s>)
      2. Word tokenization via regex
      3. Lowercase
      4. Optional stemming (porter / lancaster / snowball)
    """
    stemmer = STEMMERS.get(stemmer_name)
    word_re = re.compile(
        r"(?:[A-Za-z]\.)+|[A-Za-z]+[\-@]\d+(?:\.\d+)?|[A-Za-z]+"
    )
    sentences  = sent_tokenize(text)
    all_tokens = []

    for sent in sentences:
        words = word_re.findall(sent.lower())
        if stemmer:
            words = [stemmer.stem(w) for w in words]
        if words:
            all_tokens += [BOS] + words + [EOS]

    return all_tokens


# ==============================================================================
# SECTION I — N-GRAM GENERATION
# ==============================================================================

def build_ngrams(tokens):
    """
    Build unigram, bigram, and trigram frequency tables.

    Returns
    -------
    freq_uni : Counter   {word: count}
    freq_bi  : Counter   {(w1,w2): count}
    freq_tri : Counter   {(w1,w2,w3): count}
    N        : int       total number of tokens
    """
    n        = len(tokens)
    freq_uni = Counter(tokens)
    freq_bi  = Counter((tokens[i], tokens[i+1])
                       for i in range(n - 1))
    freq_tri = Counter((tokens[i], tokens[i+1], tokens[i+2])
                       for i in range(n - 2))
    N        = sum(freq_uni.values())
    return freq_uni, freq_bi, freq_tri, N


# ==============================================================================
# SECTION II — MLE PROBABILITIES  (Markov + Chain Rule)
# ==============================================================================

def compute_probabilities(freq_uni, freq_bi, freq_tri, N):
    """
    Compute Maximum Likelihood Estimate (MLE) probabilities.

    Unigram : P(wi)          = C(wi) / N
    Bigram  : P(wi|wi-1)     = C(wi-1 wi) / C(wi-1)
    Trigram : P(wi|wi-2,wi-1) = C(wi-2 wi-1 wi) / C(wi-2 wi-1)
    """
    P_uni = {w:  c / N
             for w, c in freq_uni.items()}

    P_bi  = {(w1, w2): c / freq_uni[w1]
             for (w1, w2), c in freq_bi.items()
             if freq_uni[w1] > 0}

    P_tri = {(w1, w2, w3): c / freq_bi[(w1, w2)]
             for (w1, w2, w3), c in freq_tri.items()
             if freq_bi.get((w1, w2), 0) > 0}

    return P_uni, P_bi, P_tri


# ==============================================================================
# SECTION III — NEXT-WORD PREDICTION
# ==============================================================================

def next_word_one_word(context_word, P_bi, top_n=10):
    """
    Top-N most probable next words after a single context word.
    Uses the bigram model: P(w | context_word)
    """
    candidates = {
        w2: p
        for (w1, w2), p in P_bi.items()
        if w1 == context_word
    }
    if not candidates:
        print("  ⚠ No bigram candidates for '%s'." % context_word)
        return []
    return sorted(candidates.items(), key=lambda x: x[1], reverse=True)[:top_n]


def next_word_two_words(w1, w2, P_bi, P_tri, lambda1=0.4, lambda2=0.6, top_n=10):
    """
    Top-N most probable next words after two context words.
    Linear interpolation: P(w|w1,w2) = lambda1*P(w|w2) + lambda2*P(w|w1,w2)
    """
    vocab      = {w for (_, w) in P_bi.keys()}
    candidates = {}
    for w in vocab:
        p_bi     = P_bi.get((w2, w), 0)
        p_tri    = P_tri.get((w1, w2, w), 0)
        p_interp = lambda1 * p_bi + lambda2 * p_tri
        if p_interp > 0:
            candidates[w] = p_interp
    return sorted(candidates.items(), key=lambda x: x[1], reverse=True)[:top_n]


def next_all_possible_words(w1, w2, w3, P_bi, P_tri, lambda1=0.4, lambda2=0.6):
    """
    ALL possible next words after a 3-word sequence.
    Interpolates bigram P(w|w3) with trigram P(w3|w1,w2).
    """
    vocab      = {w for (_, w) in P_bi.keys()}
    candidates = {}
    for w in vocab:
        p_bi     = P_bi.get((w3, w), 0)
        p_tri    = P_tri.get((w1, w2, w3), 0)
        p_interp = lambda1 * p_bi + lambda2 * p_tri
        if p_interp > 0:
            candidates[w] = p_interp
    return sorted(candidates.items(), key=lambda x: x[1], reverse=True)


# ==============================================================================
# SECTION IV — SENTENCE PROBABILITY
# ==============================================================================

def sentence_probability(sentence, P_uni, P_bi, P_tri,
                         order=2, stemmer_name="none", log=False):
    """
    P(sentence) via Chain Rule + Markov assumption.

    order : 1=unigram, 2=bigram, 3=trigram
    log   : if True return log10 probability
    """
    tokens = tokenize(sentence, stemmer_name)
    words  = [t for t in tokens if t not in (BOS, EOS)]
    if not words:
        return float('-inf') if log else 0.0

    log_prob = 0.0
    for i, w in enumerate(words):
        if order == 1:
            p = P_uni.get(w, 0)
        elif order == 2:
            ctx = words[i-1] if i > 0 else BOS
            p   = P_bi.get((ctx, w), 0)
        else:
            w_2 = words[i-2] if i > 1 else BOS
            w_1 = words[i-1] if i > 0 else BOS
            p   = P_tri.get((w_2, w_1, w), 0)
        log_prob += math.log10(p) if p > 0 else math.log10(1e-10)

    return log_prob if log else 10 ** log_prob


# ==============================================================================
# DISPLAY HELPERS
# ==============================================================================

def _fmt(gram):
    return " ".join(gram) if isinstance(gram, tuple) else str(gram)


def display_ngram_table(freq_dict, prob_dict, top_n=20, label="Unigrams"):
    total  = sum(freq_dict.values())
    unique = len(freq_dict)
    top    = sorted(freq_dict.items(), key=lambda x: x[1], reverse=True)[:top_n]

    print("\n  +%s+" % ("-" * 64))
    print("  |  %-62s|" % ("Top %d %s" % (top_n, label)))
    print("  +%s+%s+%s+" % ("-"*28, "-"*12, "-"*22))
    print("  |  %-26s| %10s | %20s |" % ("N-Gram", "Frequency", "P(Wn|W...)"))
    print("  +%s+%s+%s+" % ("-"*28, "-"*12, "-"*22))
    for gram, count in top:
        name = _fmt(gram)[:25]
        p    = prob_dict.get(gram, 0)
        print("  |  %-26s| %10s | %20.6f |" % (name, "{:,}".format(count), p))
    print("  +%s+%s+%s+" % ("-"*28, "-"*12, "-"*22))
    print("  %s %s with %s unique %s" % (
        "{:,}".format(total), label, "{:,}".format(unique), label))


def display_prediction_one(context_word, results, top_n=10):
    if not results:
        return
    print("\n  +%s+" % ("-" * 52))
    print("  |  Next words after: '%s'" % context_word)
    print("  +%s+%s+%s+" % ("-"*4, "-"*24, "-"*22))
    print("  | %2s | %-22s | %20s |" % ("#", "Next word", "P"))
    print("  +%s+%s+%s+" % ("-"*4, "-"*24, "-"*22))
    for rank, (word, prob) in enumerate(results[:top_n], 1):
        display = "%s -> %s" % (context_word, word)
        print("  | %2d | %-22s | %20.6f |" % (rank, display, prob))
    print("  +%s+%s+%s+" % ("-"*4, "-"*24, "-"*22))


def display_prediction_two(w1, w2, results, top_n=10, l1=0.4, l2=0.6):
    if not results:
        return
    print("\n  +%s+" % ("-" * 56))
    print("  |  Next words after: '%s %s'  (l1=%.1f, l2=%.1f)" % (w1, w2, l1, l2))
    print("  +%s+%s+%s+" % ("-"*4, "-"*28, "-"*22))
    print("  | %2s | %-26s | %20s |" % ("#", "Next word", "P(interp)"))
    print("  +%s+%s+%s+" % ("-"*4, "-"*28, "-"*22))
    for rank, (word, prob) in enumerate(results[:top_n], 1):
        display = "%s %s -> %s" % (w1, w2, word)
        print("  | %2d | %-26s | %20.6f |" % (rank, display, prob))
    print("  +%s+%s+%s+" % ("-"*4, "-"*28, "-"*22))


def display_prediction_all(w1, w2, w3, results, top_n=20, l1=0.4, l2=0.6):
    if not results:
        return
    print("\n  +%s+" % ("-" * 60))
    print("  |  All possible next words after: '%s %s %s'" % (w1, w2, w3))
    print("  |  l1=%.1f (bigram)  l2=%.1f (trigram)" % (l1, l2))
    print("  +%s+%s+%s+" % ("-"*4, "-"*30, "-"*22))
    print("  | %2s | %-28s | %20s |" % ("#", "Next word", "P(interp)"))
    print("  +%s+%s+%s+" % ("-"*4, "-"*30, "-"*22))
    for rank, (word, prob) in enumerate(results[:top_n], 1):
        print("  | %2d | %-28s | %20.6f |" % (rank, word, prob))
    print("  +%s+%s+%s+" % ("-"*4, "-"*30, "-"*22))
    print("  Total candidates with P > 0: %d" % len(results))


def display_sentence_probabilities(sentence, P_uni, P_bi, P_tri, stemmer_name="none"):
    print("\n  Sentence : \"%s\"" % sentence)
    print("  " + "-" * 58)
    print("  %-12s  %22s  %18s" % ("Model", "P(sentence)", "log10 P"))
    print("  " + "-" * 58)
    for order, name in [(1, "Unigram"), (2, "Bigram"), (3, "Trigram")]:
        p    = sentence_probability(sentence, P_uni, P_bi, P_tri,
                                    order, stemmer_name, log=False)
        logp = sentence_probability(sentence, P_uni, P_bi, P_tri,
                                    order, stemmer_name, log=True)
        print("  %-12s  %22.6e  %18.4f" % (name, p, logp))
    print("  " + "-" * 58)


def display_summary(freq_uni, freq_bi, freq_tri, N, stemmer_name):
    print("\n  +%s+" % ("-" * 46))
    print("  |  Corpus Statistics   stemmer: %-14s|" % stemmer_name)
    print("  +%s+%s+" % ("-"*32, "-"*12))
    print("  |  %-30s| %10s |" % ("Total tokens",    "{:,}".format(N)))
    print("  |  %-30s| %10s |" % ("Unique unigrams", "{:,}".format(len(freq_uni))))
    print("  |  %-30s| %10s |" % ("Total bigrams",   "{:,}".format(sum(freq_bi.values()))))
    print("  |  %-30s| %10s |" % ("Unique bigrams",  "{:,}".format(len(freq_bi))))
    print("  |  %-30s| %10s |" % ("Total trigrams",  "{:,}".format(sum(freq_tri.values()))))
    print("  |  %-30s| %10s |" % ("Unique trigrams", "{:,}".format(len(freq_tri))))
    print("  +%s+%s+" % ("-"*32, "-"*12))


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    SEP = "=" * 62

    # Configuration
    SOURCE  = "V18"    # 'all' | 'V18' | 'V18/I5' | 'V18/I5/D1'
    STEMMER = "none"   # 'none' | 'porter' | 'lancaster' | 'snowball'
    TOP_N   = 20
    L1, L2  = 0.4, 0.6

    # == I. Load & build n-grams ==
    print("\n" + SEP)
    print("  SECTION I — N-Gram Generation")
    print(SEP)
    print("  Source  : %s" % SOURCE)
    print("  Stemmer : %s" % STEMMER)

    raw_text = load_corpus(SOURCE)
    tokens   = tokenize(raw_text, STEMMER)
    freq_uni, freq_bi, freq_tri, N = build_ngrams(tokens)

    print("  Tokenized: %s tokens (incl. BOS/EOS markers)" % "{:,}".format(len(tokens)))
    display_summary(freq_uni, freq_bi, freq_tri, N, STEMMER)

    # == II. MLE probabilities ==
    print("\n" + SEP)
    print("  SECTION II — MLE Probabilities  (Markov + Chain Rule)")
    print(SEP)

    P_uni, P_bi, P_tri = compute_probabilities(freq_uni, freq_bi, freq_tri, N)

    display_ngram_table(freq_uni, P_uni, top_n=TOP_N, label="Unigrams")
    display_ngram_table(freq_bi,  P_bi,  top_n=TOP_N, label="Bigrams")
    display_ngram_table(freq_tri, P_tri, top_n=TOP_N, label="Trigrams")

    # Stemmer comparison
    print("\n" + SEP)
    print("  STEMMER COMPARISON — Vocabulary reduction")
    print(SEP)
    print("\n  %-14s  %10s  %10s  %10s" % ("Stemmer", "Unigrams", "Bigrams", "Trigrams"))
    print("  " + "-" * 52)
    for sname in STEMMERS:
        toks = tokenize(raw_text, sname)
        fu, fb, ft, _ = build_ngrams(toks)
        print("  %-14s  %10s  %10s  %10s" % (
            sname,
            "{:,}".format(len(fu)),
            "{:,}".format(len(fb)),
            "{:,}".format(len(ft)),
        ))

    # == III. Next-word prediction ==
    print("\n" + SEP)
    print("  SECTION III — Next-Word Prediction")
    print(SEP)

    # 1-word context (bigram)
    for word in ["feature", "optimization", "algorithm"]:
        res = next_word_one_word(word, P_bi, top_n=10)
        display_prediction_one(word, res)

    # 2-word context (interpolation)
    for w1, w2 in [("artificial", "bee"),
                   ("particle",   "swarm"),
                   ("machine",    "learning")]:
        res = next_word_two_words(w1, w2, P_bi, P_tri, L1, L2, top_n=10)
        display_prediction_two(w1, w2, res, top_n=10, l1=L1, l2=L2)

    # 3-word context — all possible next words
    for w1, w2, w3 in [("particle",    "optimization", "swarm"),
                       ("exploration", "and",          "exploitation")]:
        res = next_all_possible_words(w1, w2, w3, P_bi, P_tri, L1, L2)
        display_prediction_all(w1, w2, w3, res, top_n=20, l1=L1, l2=L2)

    # == IV. Sentence probability ==
    print("\n" + SEP)
    print("  SECTION IV — Sentence Probability (Chain Rule)")
    print(SEP)

    test_sentences = [
        "particle swarm optimization",
        "feature extraction is important",
        "deep learning models learn features",
        "exploration and exploitation",
        "artificial bee colony algorithm",
    ]
    for sent in test_sentences:
        display_sentence_probabilities(sent, P_uni, P_bi, P_tri, STEMMER)

    print("\n  Done.\n")


if __name__ == "__main__":
    main()



