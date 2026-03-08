"""
╔══════════════════════════════════════════════════════════════════╗
║   TALN — TP N°3 : N-Gram Language Model  (Part 2)               ║
║   USTHB · Master 2 SII · 2025/2026                              ║
║   Instructor: I. KHENNAK                                        ║
╚══════════════════════════════════════════════════════════════════╝

Sections:
  I.  Next-Word Estimation
        Case 1 — 1 input word  → Bigram model
        Case 2 — 2+ input words → Interpolated Bigram + Trigram

  II. Full-Sequence Estimation
        Generate all permutations of provided words,
        score each with Bigram Chain Rule,
        return the most probable sequence.

Builds on the n-gram tables from TP2.
Run:
    python tp3_ngram_part2.py
"""

import os
import re
import math
import itertools
from collections import Counter
from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer
from nltk.tokenize import sent_tokenize
import nltk

nltk.download('punkt',     quiet=True)
nltk.download('punkt_tab', quiet=True)


# ==============================================================================
# CONSTANTS  (reused from TP2)
# ==============================================================================

ARTICLES_DIR = "articles"
BOS          = "<s>"
EOS          = "</s>"

STEMMERS = {
    "none":      None,
    "porter":    PorterStemmer(),
    "lancaster": LancasterStemmer(),
    "snowball":  SnowballStemmer("english"),
}


# ==============================================================================
# CORPUS  (same loader as TP2)
# ==============================================================================

def _demo_corpus():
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
        "Exploration and exploitation are key concepts in reinforcement learning. "
        "Particle while elimination swarm optimization intelligence."
    )


def load_corpus(source="all"):
    if not os.path.exists(ARTICLES_DIR):
        print("  ⚠ articles/ not found — using demo corpus.")
        return _demo_corpus()

    if source == "all":
        target = ARTICLES_DIR
    elif "/" in source:
        parts = source.split("/")
        if len(parts) == 2:
            vol, iss = parts
            target = os.path.join(ARTICLES_DIR, "Volume_" + vol[1:], "Issue_" + iss[1:])
        else:
            vol, iss, doc = parts
            fname  = doc if doc.endswith(".txt") else doc + ".txt"
            target = os.path.join(ARTICLES_DIR, "Volume_" + vol[1:], "Issue_" + iss[1:], fname)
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
        print("  ⚠ No .txt at '%s' — using demo corpus." % target)
        return _demo_corpus()

    print("  ✓ Loaded %d document(s) from '%s'" % (len(texts), target))
    return "\n".join(texts)


# ==============================================================================
# TOKENIZATION  (same as TP2)
# ==============================================================================

def tokenize(text, stemmer_name="none"):
    stemmer = STEMMERS.get(stemmer_name)
    word_re = re.compile(r"(?:[A-Za-z]\.)+|[A-Za-z]+")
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
# N-GRAM TABLES  (same as TP2)
# ==============================================================================

def build_ngrams(tokens):
    n        = len(tokens)
    freq_uni = Counter(tokens)
    freq_bi  = Counter((tokens[i], tokens[i+1]) for i in range(n - 1))
    freq_tri = Counter((tokens[i], tokens[i+1], tokens[i+2]) for i in range(n - 2))
    N        = sum(freq_uni.values())
    return freq_uni, freq_bi, freq_tri, N


def compute_probabilities(freq_uni, freq_bi, freq_tri, N):
    P_uni = {w:  c / N for w, c in freq_uni.items()}
    P_bi  = {(w1, w2): c / freq_uni[w1]
             for (w1, w2), c in freq_bi.items() if freq_uni[w1] > 0}
    P_tri = {(w1, w2, w3): c / freq_bi[(w1, w2)]
             for (w1, w2, w3), c in freq_tri.items()
             if freq_bi.get((w1, w2), 0) > 0}
    return P_uni, P_bi, P_tri


# ==============================================================================
# SECTION I — NEXT-WORD ESTIMATION
# ==============================================================================

def estimate_next_word(input_words, P_bi, P_tri,
                       lambda1=0.4, lambda2=0.6,
                       top_n=10, stemmer_name="none"):
    """
    Estimate the most probable next word given an input sequence.

    Case 1 — 1 input word:
        Uses Bigram:  P(w | w_{n-1})

    Case 2 — 2+ input words:
        Uses interpolation:
            P(w | w_{n-2}, w_{n-1}) = λ₁·P(w|w_{n-1}) + λ₂·P(w|w_{n-2},w_{n-1})
        with λ₁ + λ₂ = 1

    Parameters
    ----------
    input_words  : list[str]   already preprocessed / lowercased
    P_bi, P_tri  : probability dicts from compute_probabilities()
    lambda1      : float  weight for bigram   (default 0.4)
    lambda2      : float  weight for trigram  (default 0.6)
    top_n        : int    number of candidates to return

    Returns
    -------
    list[tuple]  [(next_word, probability), …] sorted descending
    int          case number (1 or 2)
    """
    # Apply stemmer if needed
    stemmer = STEMMERS.get(stemmer_name)
    if stemmer:
        input_words = [stemmer.stem(w) for w in input_words]

    vocab = {w2 for (_, w2) in P_bi.keys()}

    if len(input_words) == 1:
        # ── Case 1: Bigram only ───────────────────────────────────────────────
        w_prev = input_words[-1]
        candidates = {
            w: P_bi.get((w_prev, w), 0)
            for w in vocab
            if P_bi.get((w_prev, w), 0) > 0
        }
        case = 1

    else:
        # ── Case 2: Bigram + Trigram interpolation ────────────────────────────
        w_prev2 = input_words[-2]
        w_prev1 = input_words[-1]
        candidates = {}
        for w in vocab:
            p_bi  = P_bi.get((w_prev1, w), 0)
            p_tri = P_tri.get((w_prev2, w_prev1, w), 0)
            p     = lambda1 * p_bi + lambda2 * p_tri
            if p > 0:
                candidates[w] = p
        case = 2

    ranked = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_n], case


# ==============================================================================
# SECTION II — FULL-SEQUENCE ESTIMATION
# ==============================================================================

def bigram_sequence_probability(words, P_bi):
    """
    Compute P(w₁, w₂, …, wₙ) = ∏ P(wₖ | wₖ₋₁)  for k=1..n

    NOTE: per the TP, <s> and </s> are NOT included.
          The first word has no left context → P(w₁) treated as P(w₁|<s>)
          using the bigram (BOS, w₁) if available, else 1e-10.

    Returns log-probability to avoid underflow.
    """
    if not words:
        return float('-inf')

    log_p = 0.0
    # First word: use P(w₁ | <s>)
    p0 = P_bi.get((BOS, words[0]), 1e-10)
    log_p += math.log10(p0)

    # Remaining words: P(wₖ | wₖ₋₁)
    for i in range(1, len(words)):
        p = P_bi.get((words[i-1], words[i]), 1e-10)
        log_p += math.log10(p)

    return log_p


def estimate_best_sequence(word_list, P_bi, top_n=10, stemmer_name="none"):
    """
    Given a list of words, generate ALL permutations, score each with
    Bigram Chain Rule, and return the ranked sequences.

    Parameters
    ----------
    word_list    : list[str]  words to permute (max ~7 for performance)
    P_bi         : dict       bigram probability table
    top_n        : int        number of sequences to return
    stemmer_name : str        optional normalization

    Returns
    -------
    list[tuple]  [([w1,w2,...], log_prob, prob), …] sorted descending
    """
    stemmer = STEMMERS.get(stemmer_name)
    if stemmer:
        word_list = [stemmer.stem(w) for w in word_list]
    else:
        word_list = [w.lower() for w in word_list]

    # Warn if too many permutations
    n_perms = math.factorial(len(word_list))
    if n_perms > 5040:   # 7!
        print("  ⚠ Warning: %d permutations — may be slow." % n_perms)

    results = []
    for perm in itertools.permutations(word_list):
        seq   = list(perm)
        log_p = bigram_sequence_probability(seq, P_bi)
        results.append((seq, log_p, 10 ** log_p))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_n]


# ==============================================================================
# DISPLAY HELPERS
# ==============================================================================

def display_next_word(input_words, results, case, lambda1=0.4, lambda2=0.6):
    context = " ".join(input_words)
    method  = ("Bigram  P(w | '%s')" % input_words[-1]
               if case == 1
               else "Interpolation  λ₁=%.1f·Bigram + λ₂=%.1f·Trigram" % (lambda1, lambda2))

    print("\n  +%s+" % ("-" * 60))
    print("  |  Input    : %-56s|" % ('"%s"' % context))
    print("  |  Case     : %-56s|" % ("Case %d — %s" % (case, method)))
    print("  +%s+%s+%s+" % ("-"*4, "-"*30, "-"*22))
    print("  | %2s | %-28s | %20s |" % ("#", "Next word", "P"))
    print("  +%s+%s+%s+" % ("-"*4, "-"*30, "-"*22))
    for rank, (word, prob) in enumerate(results, 1):
        display = "%s %s" % (context, word)
        print("  | %2d | %-28s | %20.6f |" % (rank, display, prob))
    print("  +%s+%s+%s+" % ("-"*4, "-"*30, "-"*22))
    if results:
        best = results[0][0]
        print("  ✓ Best next word: \"%s %s\"" % (context, best))


def display_best_sequence(word_list, results):
    print("\n  +%s+" % ("-" * 66))
    print("  |  Words    : %-62s|" % str(word_list))
    print("  |  Permutations evaluated: %-38s|" % ("{:,}".format(math.factorial(len(word_list)))))
    print("  +%s+%s+%s+" % ("-"*4, "-"*36, "-"*24))
    print("  | %2s | %-34s | %22s |" % ("#", "Sequence", "log₁₀ P"))
    print("  +%s+%s+%s+" % ("-"*4, "-"*36, "-"*24))
    for rank, (seq, log_p, _) in enumerate(results, 1):
        seq_str = " ".join(seq)
        marker  = " ◀ best" if rank == 1 else ""
        print("  | %2d | %-34s | %22.6f |%s" % (rank, seq_str, log_p, marker))
    print("  +%s+%s+%s+" % ("-"*4, "-"*36, "-"*24))
    if results:
        best_seq = " ".join(results[0][0])
        print("  ✓ Most probable sequence: \"%s\"" % best_seq)


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    SEP = "=" * 62

    # ── Configuration ─────────────────────────────────────────────
    SOURCE   = "V18"    # change to 'all' for full corpus
    STEMMER  = "none"
    L1, L2   = 0.4, 0.6

    # ── Build model (same pipeline as TP2) ────────────────────────
    print("\n" + SEP)
    print("  Loading corpus and building N-Gram model...")
    print(SEP)

    raw_text              = load_corpus(SOURCE)
    tokens                = tokenize(raw_text, STEMMER)
    freq_uni, freq_bi, freq_tri, N = build_ngrams(tokens)
    P_uni, P_bi, P_tri    = compute_probabilities(freq_uni, freq_bi, freq_tri, N)

    print("  Tokens   : %s" % "{:,}".format(N))
    print("  Unigrams : %s unique" % "{:,}".format(len(freq_uni)))
    print("  Bigrams  : %s unique" % "{:,}".format(len(freq_bi)))
    print("  Trigrams : %s unique" % "{:,}".format(len(freq_tri)))

    # ══════════════════════════════════════════════════════════════
    # SECTION I — NEXT-WORD ESTIMATION
    # ══════════════════════════════════════════════════════════════
    print("\n" + SEP)
    print("  SECTION I — Next-Word Estimation")
    print(SEP)

    # Case 1 — single word inputs
    print("\n  -- Case 1: Single-word input (Bigram) --")
    for word in ["particle", "feature", "optimization", "algorithm"]:
        results, case = estimate_next_word(
            [word], P_bi, P_tri, L1, L2, top_n=5, stemmer_name=STEMMER
        )
        display_next_word([word], results, case, L1, L2)

    # Case 2 — two-word inputs
    print("\n  -- Case 2: Two-word input (Bigram + Trigram interpolation) --")
    for words in [["particle", "swarm"],
                  ["artificial", "bee"],
                  ["machine",    "learning"],
                  ["feature",    "selection"]]:
        results, case = estimate_next_word(
            words, P_bi, P_tri, L1, L2, top_n=5, stemmer_name=STEMMER
        )
        display_next_word(words, results, case, L1, L2)

    # Case 2 — three-word inputs (uses last 2 words)
    print("\n  -- Case 2: Three-word input (uses last 2 words) --")
    for words in [["of", "particle", "swarm"],
                  ["in", "machine",  "learning"]]:
        results, case = estimate_next_word(
            words, P_bi, P_tri, L1, L2, top_n=5, stemmer_name=STEMMER
        )
        display_next_word(words, results, case, L1, L2)

    # ══════════════════════════════════════════════════════════════
    # SECTION II — FULL-SEQUENCE ESTIMATION
    # ══════════════════════════════════════════════════════════════
    print("\n" + SEP)
    print("  SECTION II — Full-Sequence Estimation (Bigram Chain Rule)")
    print(SEP)
    print("  Formula: P(w₁,...,wₙ) = ∏ P(wₖ | wₖ₋₁)   (no <s>/</s>)")

    # TP example: particle optimization swarm → best = particle swarm optimization
    for word_set in [
        ["particle", "optimization", "swarm"],
        ["feature",  "selection",    "is"],
        ["machine",  "learning",     "algorithm"],
        ["swarm",    "intelligence", "optimization", "algorithm"],
    ]:
        results = estimate_best_sequence(word_set, P_bi, top_n=10, stemmer_name=STEMMER)
        display_best_sequence(word_set, results)

    print("\n  Done.\n")


if __name__ == "__main__":
    main()